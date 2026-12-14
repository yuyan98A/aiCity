"""车道区域检测五步法的单元测试。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from lane_regions import (
    Boundary,
    LaneRegionConfig,
    Segment,
    build_region_polygons,
    detect_lane_regions,
    result_to_dict,
)
from lane_regions.detection import (
    MarkingComponent,
    PolarPeak,
    build_road_mask,
    enhance_markings,
    fit_boundary,
    polar_clusters,
    ransac_vanishing_point,
)
from lane_regions.pipeline import build_clean_image_full

VIDEO = Path("数据/2ff115755a10c2c17b7e0ea7fc6c8d12.mp4")


class ConfigTest(unittest.TestCase):
    def test_roundtrip_and_override(self) -> None:
        config = LaneRegionConfig.from_dict({"tophat_threshold": 30})
        self.assertEqual(config.tophat_threshold, 30)
        data = config.to_dict()
        restored = LaneRegionConfig.from_dict(data)
        self.assertEqual(restored, config)
        overridden = config.with_overrides(top_margin_ratio=0.1)
        self.assertAlmostEqual(overridden.top_margin_ratio, 0.1)

    def test_invalid_kernels_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LaneRegionConfig.from_dict({"tophat_kernels": [31, 17, 9]})


class EnhancementTest(unittest.TestCase):
    def test_three_strip_tophat_and_yellow(self) -> None:
        height, width = 400, 500
        image = np.full((height, width, 3), (80, 80, 80), dtype=np.uint8)
        config = LaneRegionConfig()
        # 远/中/近三条不同线宽的白色竖线。
        for ratio, line_width in zip(config.strip_splits[:-1], (3, 9, 17)):
            y = int((ratio + 0.08) * height)
            cv2.line(image, (250, y), (250, min(height - 1, y + 40)), (255, 255, 255), line_width)
        # 近带加一条黄色竖线。
        cv2.line(image, (350, 300), (350, 380), (0, 220, 255), 11)

        result = enhance_markings(image, config)
        for index in range(3):
            y0, y1 = result.strip_bounds[index], result.strip_bounds[index + 1]
            self.assertGreater(np.count_nonzero(result.tophat_mask[y0:y1]), 0)
        self.assertGreater(np.count_nonzero(result.yellow_mask), 0)


class RoadMaskTest(unittest.TestCase):
    def test_two_carriageways_kept(self) -> None:
        height, width = 480, 640
        image = np.full((height, width, 3), (200, 180, 150), dtype=np.uint8)  # 天空
        image[height // 2 :] = (50, 100, 60)  # 草地
        left = np.array([[40, height - 1], [200, 200], [300, 200], [320, height - 1]], np.int32)
        right = np.array([[380, height - 1], [360, 200], [460, 200], [620, height - 1]], np.int32)
        cv2.fillPoly(image, [left], (130, 132, 138))
        cv2.fillPoly(image, [right], (125, 130, 140))

        config = LaneRegionConfig(road_close_kernel=31, road_open_kernel=5)
        result = build_road_mask(image, config)
        self.assertEqual(len(result.runs_at_ref), 2)
        left_run, right_run = result.runs_at_ref
        self.assertGreater(left_run[1] - left_run[0], 100)
        self.assertGreater(right_run[1] - right_run[0], 100)
        self.assertLess(left_run[1], right_run[0])

    def test_left_edge_points_do_not_jump_across_median(self) -> None:
        """左幅比右幅更早截止时，edge_points_left 不能跨过中分带跳到右幅。"""
        height, width = 480, 640
        image = np.full((height, width, 3), (200, 180, 150), dtype=np.uint8)
        image[height // 2 :] = (50, 100, 60)
        # 左幅只到 y=280，右幅延伸到 y=180。
        left = np.array([[40, height - 1], [140, 280], [230, 280], [280, height - 1]], np.int32)
        right = np.array([[360, height - 1], [350, 180], [430, 180], [600, height - 1]], np.int32)
        cv2.fillPoly(image, [left], (130, 132, 138))
        cv2.fillPoly(image, [right], (125, 130, 140))

        config = LaneRegionConfig(road_close_kernel=21, road_open_kernel=5)
        result = build_road_mask(image, config)
        self.assertEqual(len(result.runs_at_ref), 2)
        self.assertLess(float(result.edge_points_left[:, 0].max()), 290.0)

    def test_single_carriageway_supported(self) -> None:
        """单幅路面在允许单幅模式下应正常返回 1 段路面与主行车道。"""
        height, width = 480, 640
        image = np.full((height, width, 3), (200, 180, 150), dtype=np.uint8)
        image[height // 3 :] = (50, 100, 60)
        road = np.array([[80, height - 1], [240, 160], [400, 160], [560, height - 1]], np.int32)
        cv2.fillPoly(image, [road], (120, 122, 126))
        # 画左右实线与中间虚线。
        cv2.line(image, (130, height - 1), (260, 160), (245, 245, 245), 6)
        cv2.line(image, (510, height - 1), (380, 160), (245, 245, 245), 6)
        for y0, y1 in ((200, 240), (280, 330), (380, 440)):
            x0 = int(round(320 + (y0 - 160) * 0.0))
            cv2.line(image, (x0, y0), (x0, y1), (245, 245, 245), 5)

        config = LaneRegionConfig(road_close_kernel=21, road_open_kernel=5, reference_width=640)
        res = detect_lane_regions(image, config)
        self.assertIn("main_road", res.regions)
        self.assertEqual(res.regions["main_road"].lane_count, 2)

    def test_emergency_lane_fills_full_shoulder_with_projective_consistency(self) -> None:
        """应急车道应填满至真实沥青-草地交界，且远近与主路保持一致的透视比例。"""
        height, width = 480, 640
        vp = (320.0, 100.0)
        image = np.full((height, width, 3), (45, 110, 55), dtype=np.uint8)  # 草地
        image[:120] = (210, 190, 165)  # 天空

        def ray_pt(slope: float, y: int) -> list[int]:
            return [int(round(vp[0] + slope * (y - vp[1]))), y]

        # 左幅：路缘 slope=-0.72，外实线 -0.52，内实线 -0.14 → 真 beta = 0.20 / 0.38 ≈ 0.526
        left_pave = np.array([ray_pt(-0.72, 160), ray_pt(-0.08, 160), ray_pt(-0.08, height - 1), ray_pt(-0.72, height - 1)], np.int32)
        right_pave = np.array([ray_pt(0.08, 160), ray_pt(0.72, 160), ray_pt(0.72, height - 1), ray_pt(0.08, height - 1)], np.int32)
        cv2.fillPoly(image, [left_pave], (128, 130, 134))
        cv2.fillPoly(image, [right_pave], (128, 130, 134))
        for s in (-0.52, -0.14, 0.14, 0.52):
            cv2.line(image, tuple(ray_pt(s, 175)), tuple(ray_pt(s, height - 1)), (245, 245, 245), 4)

        config = LaneRegionConfig(
            road_close_kernel=15,
            road_open_kernel=5,
            reference_width=640,
            far_extension_enabled=False,
        )
        res = detect_lane_regions(image, config)
        for y_check in (220.0, 340.0, 440.0):
            lo = res.boundaries["left_outer"].x_at(y_check)
            li = res.boundaries["left_inner"].x_at(y_check)
            pl = res.boundaries["pavement_left"].x_at(y_check)
            ratio = (lo - pl) / (li - lo)
            # 理论比例约 0.526，不能因 9×9 纹理腐蚀跌到 0.35 以下。
            self.assertGreater(ratio, 0.45)
            self.assertLess(ratio, 0.58)

    def test_dusk_blue_color_cast_auto_white_balance(self) -> None:
        """傍晚冷蓝偏色且路面直达顶边的大俯角画面应自动白平衡恢复路面并检出全车道。"""
        height, width = 480, 640
        vp = (320.0, -120.0)
        # 冷蓝色调沥青：B=165, G=126, R=96（|R-B|=69, S≈107，常规中性灰阈值下为 0 种子）。
        image = np.full((height, width, 3), (165, 126, 96), dtype=np.uint8)
        rng = np.random.default_rng(7)
        wall_noise = rng.integers(25, 195, size=(height, width), dtype=np.uint8)

        def rx(slope: float, y: int) -> int:
            return int(round(vp[0] + slope * (y - vp[1])))

        # 两侧高纹理挡墙。
        for y in range(height):
            xl = max(0, min(width, rx(-0.56, y)))
            xr = max(0, min(width, rx(0.56, y)))
            if xl > 0:
                image[y, :xl, 0] = wall_noise[y, :xl]
                image[y, :xl, 1] = wall_noise[y, :xl]
                image[y, :xl, 2] = wall_noise[y, :xl]
            if xr < width:
                image[y, xr:, 0] = wall_noise[y, xr:]
                image[y, xr:, 1] = wall_noise[y, xr:]
                image[y, xr:, 2] = wall_noise[y, xr:]

        # 左右边缘实线 + 2 条车道虚线（共 3 车道）。
        for s in (-0.52, 0.52):
            cv2.line(image, (rx(s, 0), 0), (rx(s, height - 1), height - 1), (242, 238, 230), 5)
        for s in (-0.17, 0.17):
            for y0 in range(15, height - 30, 85):
                y1 = min(height - 1, y0 + 42)
                cv2.line(image, (rx(s, y0), y0), (rx(s, y1), y1), (240, 235, 228), 4)

        config = LaneRegionConfig(road_close_kernel=21, road_open_kernel=5, reference_width=640)
        res = detect_lane_regions(image, config)
        self.assertIn("main_road", res.regions)
        self.assertEqual(res.regions["main_road"].lane_count, 3)
        self.assertEqual(res.y_top, 0)

    def test_walled_dual_carriageway_without_outer_solid_infers_lanes(self) -> None:
        """无外侧实线与应急车道的下沉式挡墙双幅路应保留全部虚线车道，不把虚线误升格为外边界。"""
        height, width = 540, 960
        vp = (480.0, -40.0)
        image = np.full((height, width, 3), (126, 128, 130), dtype=np.uint8)
        rng = np.random.default_rng(11)
        wall = rng.integers(35, 115, size=(height, width), dtype=np.uint8)

        def rx(slope: float, y: int) -> int:
            return int(round(vp[0] + slope * (y - vp[1])))

        # 中央绿化隔离带 + 两侧挡墙（挡墙灰度不高于沥青，无外侧白实线）。
        med_poly = np.array(
            [[rx(-0.05, 0), 0], [rx(0.05, 0), 0], [rx(0.05, height - 1), height - 1], [rx(-0.05, height - 1), height - 1]],
            np.int32,
        )
        cv2.fillPoly(image, [med_poly], (45, 120, 65))
        for y in range(height):
            xl = max(0, min(width, rx(-0.98, y)))
            xr = max(0, min(width, rx(0.98, y)))
            if xl > 0:
                image[y, :xl] = np.stack([wall[y, :xl]] * 3, axis=-1)
            if xr < width:
                image[y, xr:] = np.stack([wall[y, xr:]] * 3, axis=-1)

        # 仅画内侧实线 + 每侧 2 条车道虚线（每侧 3 车道，无外侧实线）。
        for s in (-0.11, 0.11):
            cv2.line(image, (rx(s, 0), 0), (rx(s, height - 1), height - 1), (245, 245, 245), 5)
        for s in (-0.38, -0.68, 0.38, 0.68):
            for y0 in range(20, height - 25, 90):
                y1 = min(height - 1, y0 + 44)
                cv2.line(image, (rx(s, y0), y0), (rx(s, y1), y1), (242, 242, 242), 4)

        config = LaneRegionConfig(road_close_kernel=21, road_open_kernel=5, reference_width=960)
        res = detect_lane_regions(image, config)
        self.assertEqual(set(res.regions), {"left_main_road", "right_main_road"})
        self.assertEqual(res.regions["left_main_road"].lane_count, 3)
        self.assertEqual(res.regions["right_main_road"].lane_count, 3)


class VanishingPointTest(unittest.TestCase):
    def test_ransac_recovers_known_vp(self) -> None:
        height, width = 720, 1280
        vp = (600.0, 180.0)
        segments = []
        for theta in (-40, -25, -10, 0, 12, 25, 38):
            slope = math.tan(math.radians(theta))
            y1, y2 = 260.0, 680.0
            x1 = vp[0] + slope * (y1 - vp[1])
            x2 = vp[0] + slope * (y2 - vp[1])
            segments.append(Segment(p1=(x1, y1), p2=(x2, y2), length=math.hypot(x2 - x1, y2 - y1), source="test"))
        # 两条明显不指向 VP 的杂线。
        segments.append(Segment(p1=(100, 300), p2=(400, 650), length=430, source="outlier"))
        segments.append(Segment(p1=(1100, 300), p2=(850, 680), length=470, source="outlier"))

        result = ransac_vanishing_point(segments, (height, width), LaneRegionConfig())
        self.assertLess(abs(result.point[0] - vp[0]), 2.5)
        self.assertLess(abs(result.point[1] - vp[1]), 2.5)
        self.assertGreater(len(result.inlier_indices), 5)


class PolarTest(unittest.TestCase):
    def _component(self, center: tuple[float, float], area: int, label: int) -> MarkingComponent:
        cx, cy = center
        pixels = np.array([[cx - 2, cy - 20], [cx + 2, cy + 20]], dtype=np.float32)
        return MarkingComponent(
            label=label,
            area=area,
            bbox=(int(cx - 2), int(cy - 20), 4, 40),
            center=center,
            p1=(cx - 2, cy - 20),
            p2=(cx + 2, cy + 20),
            length=40.0,
            width=area / 40.0,
            angle_from_vertical=3.0,
            aspect=area / 40.0 / 4.0,
            pixels=pixels,
        )

    def test_peaks_at_ray_angles(self) -> None:
        vp = (500.0, 100.0)
        components = tuple(
            self._component(center, 200, index)
            for index, center in enumerate(
                [
                    (300, 300),
                    (302, 320),
                    (500, 300),
                    (502, 320),
                    (700, 300),
                    (702, 320),
                ]
            )
        )
        peaks = polar_clusters(components, vp, ref_row=200, config=LaneRegionConfig())
        angles = sorted(peak.theta for peak in peaks)
        self.assertTrue(any(abs(angle - (-45.0)) < 2.0 for angle in angles))
        self.assertTrue(any(abs(angle - 0.0) < 2.0 for angle in angles))
        self.assertTrue(any(abs(angle - 45.0) < 2.0 for angle in angles))

    def test_oblique_closely_spaced_peaks_not_merged(self) -> None:
        """大斜角（68°~72°）下相邻车道线极角差 < 2° 时，自适应合并容差应保留全部独立峰。"""
        vp = (20.0, 8.0)
        coords = []
        for theta_deg in (68.1, 70.4, 72.2):
            slope = math.tan(math.radians(theta_deg))
            for y in (125.0, 165.0, 210.0):
                coords.append((vp[0] + slope * (y - vp[1]), y))
        components = tuple(
            self._component(pt, 90, idx + 1) for idx, pt in enumerate(coords)
        )
        peaks = polar_clusters(components, vp, ref_row=220, config=LaneRegionConfig())
        angles = sorted(peak.theta for peak in peaks)
        self.assertEqual(len(angles), 3)
        for expected in (68.1, 70.4, 72.2):
            self.assertTrue(any(abs(a - expected) < 0.6 for a in angles))


class FarCurveCorrectionTest(unittest.TestCase):
    def test_quadratic_correction_when_far_strip_deviates(self) -> None:
        vp = (500.0, 100.0)
        components = []
        for index, y_center in enumerate((260, 300, 360, 450, 560, 680)):
            ys = np.linspace(y_center - 18, y_center + 18, 24)
            # 远带明显向右弯，近带基本沿 x=500。
            xs = 500.0 + np.where(ys < 400.0, 0.0016 * (400.0 - ys) ** 2, 0.0)
            pixels = np.column_stack([xs, ys]).astype(np.float64)
            direction = np.array([xs[-1] - xs[0], ys[-1] - ys[0]], dtype=np.float64)
            direction /= np.linalg.norm(direction)
            center = pixels.mean(axis=0)
            components.append(
                MarkingComponent(
                    label=index + 1,
                    area=200,
                    bbox=(int(xs.min()), int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1),
                    center=(float(center[0]), float(center[1])),
                    p1=(float(xs[0]), float(ys[0])),
                    p2=(float(xs[-1]), float(ys[-1])),
                    length=float(ys[-1] - ys[0]),
                    width=2.0,
                    angle_from_vertical=math.degrees(math.atan2(abs(direction[0]), abs(direction[1]))),
                    aspect=9.0,
                    pixels=pixels,
                )
            )
        peak = PolarPeak(
            theta=3.0,
            weight=10.0,
            x_ref=500.0,
            component_labels=tuple(component.label for component in components),
            occupancy=1.0,
            valid_y_count=400,
            is_solid=True,
            side="left",
        )
        config = LaneRegionConfig(
            polar_peak_window_deg=10.0,
            far_deviation_px=3.0,
            far_fit_min_points=4,
        )
        boundary = fit_boundary(
            peak,
            tuple(components),
            vp,
            y_top=250,
            name="test",
            kind="outer",
            image_height=720,
            config=config,
        )
        self.assertTrue(boundary.corrected)
        self.assertEqual(len(boundary.coefficients), 3)


class RegionPolygonTest(unittest.TestCase):
    def test_flat_top_and_bottom_closure(self) -> None:
        height, width = 400, 900
        boundaries = {
            "pavement_left": Boundary("pavement_left", "left", "pavement", 0, 1, (10, 0.05), True, ()),
            "left_outer": Boundary("left_outer", "left", "outer", 0, 1, (50, 0.2), True, ()),
            "left_inner": Boundary("left_inner", "left", "inner", 0, 1, (300, 0.1), True, ()),
            "right_inner": Boundary("right_inner", "right", "inner", 0, 1, (400, 0.1), True, ()),
            "right_outer": Boundary("right_outer", "right", "outer", 0, 1, (700, 0.3), True, ()),
            "pavement_right": Boundary("pavement_right", "right", "pavement", 0, 1, (780, 0.3), True, ()),
        }
        regions = build_region_polygons(
            boundaries,
            y_top=100,
            image_shape=(height, width),
            lane_counts={"left": 2, "right": 2},
            config=LaneRegionConfig(),
        )
        self.assertEqual(
            set(regions),
            {"left_main_road", "left_emergency_lane", "right_main_road", "right_emergency_lane"},
        )
        for region in regions.values():
            ys = region.polygon[:, 1]
            self.assertEqual(float(ys.min()), 100.0)
            self.assertEqual(float(ys.max()), float(height - 1))
            self.assertGreater(region.area_px, 1000)
        self.assertEqual(regions["left_main_road"].lane_count, 2)


@unittest.skipUnless(VIDEO.is_file(), "样例视频不在仓库中")
class SampleVideoIntegrationTest(unittest.TestCase):
    def test_sample_video_detects_four_regions(self) -> None:
        clean = build_clean_image_full(VIDEO, frame_step=10)
        result = detect_lane_regions(clean.image)
        self.assertLess(abs(result.vanishing_point[0] - 556.0), 15.0)
        self.assertLess(abs(result.vanishing_point[1] - 167.0), 15.0)
        self.assertEqual(
            set(result.regions),
            {"left_main_road", "left_emergency_lane", "right_main_road", "right_emergency_lane"},
        )
        self.assertEqual(result.regions["left_main_road"].lane_count, 2)
        self.assertEqual(result.regions["right_main_road"].lane_count, 2)
        for region in result.regions.values():
            self.assertGreater(region.area_px, 5000)
        self.assertGreater(result.y_top, result.vanishing_point[1])
        data = result_to_dict(result, video=str(VIDEO))
        self.assertIn("left_main_road", data["regions"])
        self.assertIn("vanishing_point", data)


if __name__ == "__main__":
    unittest.main()
