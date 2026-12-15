"""基于 SAM 3 语义融合的道路范围与逐条标线提取单元测试（纯离线合成概率图）。"""

from __future__ import annotations

import unittest

import numpy as np

from lane_regions.sam3_road_lines import (
    CH_GORE,
    CH_VEHICLE,
    DEFAULT_SAM3_CONFIG,
    Sam3RoadLineConfig,
    detect_roads_and_lines_from_sam3_fused,
    detect_roads_and_lines_sam3_from_frames,
    fuse_multiframe_sam3_semantics,
    render_m2f_vs_sam3_panel,
    render_sam3_three_panel,
)
from tests.test_m2f_road_lines import _make_ok_quality, _synth_dual_highway_probs


class _MockSam3Segmenter:
    """不依赖 GPU 与权重的 7 通道离线模拟分割器。"""

    def __init__(self, probs7_seq: list[np.ndarray], presence: dict[str, float] | None = None) -> None:
        self.device = "cpu"
        self._seq = probs7_seq
        self._idx = 0
        self._presence = presence or {
            "asphalt road": 0.99,
            "road lane line": 0.98,
            "white lane marking": 0.99,
            "guardrail": 0.95,
            "trees and grass": 0.80,
            "overpass bridge": 0.02,
            "vehicle": 0.96,
            "chevron road marking": 0.92,
        }

    def predict_group_probs(
        self,
        img_bgr: np.ndarray,
        out_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        arr = self._seq[self._idx % len(self._seq)]
        self._idx += 1
        return arr.copy(), dict(self._presence)


class TestSam3RoadLines(unittest.TestCase):
    def test_semantic_gore_decoupling_and_line_extraction(self) -> None:
        """验证 SAM 3 的第 7 通道语义导流带可干净剥离鱼骨区，同时保留双幅全部正常标线。"""
        base6, bgr = _synth_dual_highway_probs(h=360, w=640, with_gore=True)
        h, w = bgr.shape[:2]
        probs7 = np.zeros((7, h, w), dtype=np.float32)
        probs7[:6] = base6

        # 在右幅构造语义导流带通道（与合成图中的宽导流带重合）
        ys = np.arange(150, h)
        t = (ys - 80.0) / max(1.0, float(h - 80))
        bend = 22.0 * (1.0 - t) ** 2
        r_xl = np.clip(332.0 + 20.0 * t + bend, 4, w - 5)
        r_xr = np.clip(370.0 + 220.0 * t + bend, 4, w - 5)
        for idx, y in enumerate(ys):
            rw = max(1.0, float(r_xr[idx] - r_xl[idx]))
            gx0 = int(round(r_xl[idx] + 0.65 * rw))
            gx1 = int(round(r_xl[idx] + 0.80 * rw))
            probs7[CH_GORE, y, gx0 : gx1 + 1] = 0.92

        fused, gore_prob = fuse_multiframe_sam3_semantics([bgr], [probs7], device="cpu")
        res = detect_roads_and_lines_from_sam3_fused(
            fused,
            _make_ok_quality(),
            gore_prob=gore_prob,
            config=Sam3RoadLineConfig(gore_min_area_px=300),
        )

        self.assertEqual(res.status, "ok")
        self.assertEqual(len(res.roads), 2)
        self.assertEqual(len(res.roads[0].gore_patches), 0)
        self.assertGreaterEqual(len(res.roads[1].gore_patches), 1)
        self.assertGreaterEqual(len(res.roads[0].lines), 3)
        self.assertGreaterEqual(len(res.roads[1].lines), 3)

    def test_multiframe_vehicle_masking_with_mock_segmenter(self) -> None:
        """验证多帧抽样调用 Mock Sam3Segmenter 时可自动挖除移动车辆并输出完整对比面板。"""
        base6, base_bgr = _synth_dual_highway_probs(h=360, w=640, with_bridge=True)
        h, w = base_bgr.shape[:2]
        frames: list[np.ndarray] = []
        seq7: list[np.ndarray] = []
        for t in range(4):
            p7 = np.zeros((7, h, w), dtype=np.float32)
            p7[:6] = base6
            f = base_bgr.copy()
            # 每帧在不同位置放一辆遮挡车道线的车
            y0 = 190 + t * 32
            y1 = min(h - 2, y0 + 28)
            p7[:5, y0:y1, 175:215] = 0.0
            p7[CH_VEHICLE, y0:y1, 175:215] = 0.95
            f[y0:y1, 175:215] = (30, 30, 210)
            frames.append(f)
            seq7.append(p7)

        mock_seg = _MockSam3Segmenter(seq7)
        cfg = Sam3RoadLineConfig(align=False, bypass_weather_reject=True, work_width=640)
        out = detect_roads_and_lines_sam3_from_frames(frames, config=cfg, segmenter=mock_seg)

        self.assertEqual(out.result.status, "ok")
        self.assertEqual(len(out.result.roads), 2)
        self.assertGreaterEqual(sum(len(r.lines) for r in out.result.roads), 6)
        self.assertIn("asphalt road", out.prompt_presence)

        panel3 = render_sam3_three_panel(out, title="unit_test")
        panel4 = render_m2f_vs_sam3_panel(out, base_bgr, title="unit_test")
        self.assertEqual(panel3.shape[1], 640 * 3)
        self.assertEqual(panel4.shape[1], 560 * 4)

    def test_enclosed_concrete_island_splits_main_road_and_ramp(self) -> None:
        """验证仅两侧有护栏、中间为空心的水泥分流岛会被自动补齐阻隔并切分主路与匝道。"""
        h, w = 360, 640
        probs7 = np.zeros((7, h, w), dtype=np.float32)
        bgr = np.full((h, w, 3), (80, 80, 80), dtype=np.uint8)
        # 上半段汇合主路 (y=60..169)
        probs7[0, 60:170, 120:480] = 0.92
        # 下半段主路 (x=80..320) + 宽水泥岛 (x=321..439) + 右侧窄匝道 (x=440..560)
        probs7[0, 170:355, 80:320] = 0.92
        probs7[0, 170:355, 440:560] = 0.92
        # 仅在水泥岛左右两缘有细护栏（岛芯 barrier=0）
        probs7[2, 170:355, 321:330] = 0.92
        probs7[2, 170:355, 431:440] = 0.92

        fused, gore_prob = fuse_multiframe_sam3_semantics([bgr], [probs7], device="cpu")
        res = detect_roads_and_lines_from_sam3_fused(
            fused, _make_ok_quality(), gore_prob=gore_prob
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(res.roads), 2)

    def test_elevated_viaduct_overhead_overlap_does_not_erase_road(self) -> None:
        """验证高架桥路面同时获得较低 overhead 响应时，物理互斥保护不会扣空真实路面。"""
        base6, bgr = _synth_dual_highway_probs(h=360, w=640)
        probs7 = np.zeros((7, 360, 640), dtype=np.float32)
        probs7[:6] = base6
        # 模拟高架路面被误判为 overpass bridge (0.60 < road_prob 0.92)
        probs7[4] = np.where(probs7[0] >= 0.5, 0.60, 0.0)

        fused, gore_prob = fuse_multiframe_sam3_semantics([bgr], [probs7], device="cpu")
        res = detect_roads_and_lines_from_sam3_fused(
            fused, _make_ok_quality(), gore_prob=gore_prob
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(res.roads), 2)


if __name__ == "__main__":
    unittest.main()
