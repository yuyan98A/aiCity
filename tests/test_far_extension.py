"""远景动态路宽 + 截面铰接扩展的单元测试。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from lane_regions import (
    Boundary,
    LaneRegionConfig,
    detect_lane_regions,
    sutherland_hodgman,
)
from lane_regions.far_extension import (
    FarExtensionResult,
    FarTrack,
    SelectedFarTracks,
    compute_effective_line,
    compute_far_extension,
    select_far_core_tracks_guided,
)
from lane_regions.pipeline import build_clean_image_full

VIDEO = Path("数据/2ff115755a10c2c17b7e0ea7fc6c8d12.mp4")


class EffectiveLineTest(unittest.TestCase):
    def test_width_anchor(self) -> None:
        boundaries = {
            "left_outer": Boundary("left_outer", "left", "outer", 0, 1, (0.0, 0.0), True, ()),
            "left_inner": Boundary("left_inner", "left", "inner", 0, 1, (-60.0, 0.5), True, ()),
            "right_inner": Boundary("right_inner", "right", "inner", 0, 1, (0.0, 0.0), True, ()),
            "right_outer": Boundary("right_outer", "right", "outer", 0, 1, (-60.0, 0.5), True, ()),
        }
        config = LaneRegionConfig(effective_main_width_px=40)
        y_eff = compute_effective_line(boundaries, (720, 1280), config)
        # width(y) = 0.5y - 60 → 40px 在 y=200。
        self.assertAlmostEqual(y_eff, 200.0, delta=1.5)

    def test_high_horizon_never_yields_negative_y_far_top(self) -> None:
        """高天际线/小分辨率下 VP2_y < 0 时，y_far_top 必须钳制在 >= 0 的画面范围内。"""
        height, width = 340, 640
        image = np.full((height, width, 3), (122, 124, 126), dtype=np.uint8)
        boundaries = {
            "pavement_left": Boundary("pavement_left", "left", "pavement", 0, 1, (15.0, 0.10), True, ()),
            "left_outer": Boundary("left_outer", "left", "outer", 0, 1, (35.0, 0.20), True, ()),
            "left_inner": Boundary("left_inner", "left", "inner", 0, 1, (65.0, 1.10), True, ()),
            "right_inner": Boundary("right_inner", "right", "inner", 0, 1, (90.0, 1.35), True, ()),
            "right_outer": Boundary("right_outer", "right", "outer", 0, 1, (120.0, 1.95), True, ()),
            "pavement_right": Boundary("pavement_right", "right", "pavement", 0, 1, (135.0, 2.05), True, ()),
        }
        config = LaneRegionConfig(reference_width=1280)
        far = compute_far_extension(image, boundaries, (20.0, 8.0), (height, width), config)
        self.assertGreaterEqual(far.y_far_top, 0)
        # 平坦纯色图无远景轨迹拟合出真实 VP2 时，不应硬编假爬坡 VP2 强行折弯。
        self.assertEqual(far.model, "none")
        self.assertIsNone(far.vp2)


class ClipTest(unittest.TestCase):
    def test_polygon_is_clipped_to_image(self) -> None:
        polygon = np.array(
            [[-120.0, 80.0], [400.0, 80.0], [400.0, 900.0], [-120.0, 900.0]],
            dtype=np.float32,
        )
        clipped = sutherland_hodgman(polygon, (720, 1280))
        self.assertGreaterEqual(len(clipped), 3)
        self.assertGreaterEqual(float(clipped[:, 0].min()), 0.0)
        self.assertLessEqual(float(clipped[:, 0].max()), 1279.0)
        self.assertGreaterEqual(float(clipped[:, 1].min()), 0.0)
        self.assertLessEqual(float(clipped[:, 1].max()), 719.0)


@unittest.skipUnless(VIDEO.is_file(), "样例视频不在仓库中")
class FarExtensionIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        clean = build_clean_image_full(VIDEO, frame_step=10)
        cls.image = clean.image
        cls.result = detect_lane_regions(cls.image)

    def test_far_extension_fills_above_vanishing_point(self) -> None:
        result = self.result
        far = result.far_extension
        self.assertTrue(far.triggered)
        self.assertIn(far.model, {"section", "hinge"})
        self.assertLess(far.y_far_top, result.vanishing_point[1])
        self.assertIsNotNone(far.vp2)
        assert far.vp2 is not None
        self.assertLess(far.vp2[1], result.vanishing_point[1])
        self.assertEqual(result.y_top, int(round(far.y_eff)))
        self.assertGreater(far.y_far_top, 0)
        for region in result.regions.values():
            self.assertLessEqual(region.top_y, far.y_far_top + 2)
            self.assertGreater(region.effective_area_px, 0)
            self.assertLessEqual(region.effective_area_px, region.area_px)
            self.assertGreater(region.effective_width_px, 0)
        full = sum(region.area_px for region in result.regions.values())
        effective = sum(region.effective_area_px for region in result.regions.values())
        self.assertGreater(full, effective)

    def test_disabling_far_extension_gives_flat_top(self) -> None:
        config = self.result.config.with_overrides(far_extension_enabled=False)
        result = detect_lane_regions(self.image, config)
        far = result.far_extension
        self.assertFalse(far.triggered)
        self.assertEqual(far.model, "none")
        self.assertEqual(far.y_far_top, int(round(far.y_eff)))
        for region in result.regions.values():
            self.assertEqual(region.top_y, far.y_far_top)
            self.assertEqual(region.area_px, region.effective_area_px)

    def test_sample_far_widths_converge_monotonically(self) -> None:
        """远景顶宽必须收敛（不能比 y_eff 更宽或偏出路面）。"""
        for key in ("left_main_road", "right_main_road"):
            region = self.result.regions[key]
            self.assertLess(region.top_width_px, region.effective_width_px)


class GuidedFarTrackingUnitTest(unittest.TestCase):
    def _track(self, x_mid: float, slope: float, y_mid: float = 142.0) -> FarTrack:
        pts = tuple((x_mid + slope * (y - y_mid), y) for y in range(132, 153))
        return FarTrack(
            x_ref=x_mid,
            slope=slope,
            y_min=132,
            y_max=152,
            length=21,
            points=pts,
            y_ref=y_mid,
        )

    def test_guided_selection_rejects_wider_bogus_poles(self) -> None:
        near = {
            "left_outer": Boundary("left_outer", "left", "outer", 0, 1, (707.0, -0.91), True, ()),
            "left_inner": Boundary("left_inner", "left", "inner", 0, 1, (546.0, 0.05), True, ()),
            "right_inner": Boundary("right_inner", "right", "inner", 0, 1, (433.0, 0.72), True, ()),
            "right_outer": Boundary("right_outer", "right", "outer", 0, 1, (276.0, 1.66), True, ()),
        }
        # 真车道在 530/556/573/598，假立柱在 432/501/640。
        tracks = [
            self._track(432.0, 0.30),
            self._track(501.0, -0.01),
            self._track(530.0, -0.16),
            self._track(556.0, 0.02),
            self._track(573.0, 0.22),
            self._track(598.0, 0.48),
            self._track(640.0, 0.01),
        ]
        selected = select_far_core_tracks_guided(
            tracks, near, vp1=(554.0, 166.0), y_eff=210.0, y_knee=218, far_band=(132, 152)
        )
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertAlmostEqual(selected.left_outer.x_ref, 530.0, delta=1.0)
        self.assertAlmostEqual(selected.left_inner.x_ref, 556.0, delta=1.0)
        self.assertAlmostEqual(selected.right_inner.x_ref, 573.0, delta=1.0)
        self.assertAlmostEqual(selected.right_outer.x_ref, 598.0, delta=1.0)

    def test_hermite_transition_is_c1_continuous(self) -> None:
        t_lo = self._track(530.0, -0.16)
        t_li = self._track(556.0, 0.02)
        t_ri = self._track(573.0, 0.22)
        t_ro = self._track(598.0, 0.48)
        far = FarExtensionResult(
            triggered=True,
            model="section",
            y_eff=210.0,
            y_knee=218,
            y_far_top=132,
            y_far_bottom=152,
            y_near_top=208,
            vp2=(554.0, 93.0),
            selected=SelectedFarTracks(t_lo, t_li, t_ri, t_ro),
            tracks=(t_lo, t_li, t_ri, t_ro),
            row_metrics=(),
            occluded_ranges=(),
            clean_bands=(),
            far_band=(132, 152),
            far_asphalt_ratio=0.8,
            alpha_left=0.16,
            alpha_right=0.17,
            hinge_lines=None,
            diagnostics={},
            hermite_blend=True,
        )
        near = Boundary("right_outer", "right", "outer", 0, 1, (445.0, 0.90), True, ())
        xs = [far.extended_core_x("right_outer", float(y), near) for y in range(150, 212)]
        diffs = np.diff(xs)
        # 相邻行平滑单调递增，无折线拐点。
        self.assertTrue(np.all(diffs > 0.0))
        self.assertLess(float(np.max(np.abs(np.diff(diffs)))), 0.2)


if __name__ == "__main__":
    unittest.main()
