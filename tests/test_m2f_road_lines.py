"""基于 Mask2Former 语义融合的道路范围与逐条标线提取单元测试（纯离线合成概率图）。"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from lane_regions.m2f_road_lines import (
    DEFAULT_M2F_CONFIG,
    FusedSemantics,
    M2FRoadLineConfig,
    detect_roads_and_lines_from_fused,
    fuse_multiframe_semantics,
    render_three_panel_comparison,
)
from lane_regions.weather import QualityReport


def _make_ok_quality() -> QualityReport:
    return QualityReport(
        status="ok",
        should_reject=False,
        needs_dehaze=False,
        mean_v=120.0,
        dark_ratio=0.02,
        glare_ratio=0.0,
        non_glare_median_v=120.0,
        contrast_std=45.0,
        dynamic_range=170.0,
        dark_channel_median=30.0,
        dark_channel_ratio=0.25,
        laplacian_std=40.0,
        fog_score=0.1,
        reason="synthetic",
    )


def _synth_dual_highway_probs(
    h: int = 360,
    w: int = 640,
    *,
    with_bridge: bool = False,
    with_gore: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """合成双幅透视高速 6 通道概率图 (6, H, W) 和 BGR 底图。"""
    probs = np.zeros((6, h, w), dtype=np.float32)
    bgr = np.full((h, w, 3), (65, 95, 55), dtype=np.uint8)
    probs[3] = 0.85  # 默认背景为植被

    ys = np.arange(80, h)
    # 透视比例 t ∈ [0, 1]（从远到近）
    t = (ys - 80.0) / max(1.0, float(h - 80))

    # 左幅边界、中央隔离带、右幅边界（带轻微右弯）
    bend = 22.0 * (1.0 - t) ** 2
    l_xl = np.clip(275.0 - 220.0 * t + bend, 4, w - 5)
    l_xr = np.clip(312.0 - 20.0 * t + bend, 4, w - 5)
    r_xl = np.clip(332.0 + 20.0 * t + bend, 4, w - 5)
    r_xr = np.clip(370.0 + 220.0 * t + bend, 4, w - 5)

    for idx, y in enumerate(ys):
        lx0, lx1 = int(round(l_xl[idx])), int(round(l_xr[idx]))
        rx0, rx1 = int(round(r_xl[idx])), int(round(r_xr[idx]))
        # 路面
        probs[0, y, lx0 : lx1 + 1] = 0.92
        probs[3, y, lx0 : lx1 + 1] = 0.02
        probs[0, y, rx0 : rx1 + 1] = 0.92
        probs[3, y, rx0 : rx1 + 1] = 0.02
        bgr[y, lx0 : lx1 + 1] = (90, 90, 95)
        bgr[y, rx0 : rx1 + 1] = (90, 90, 95)

        # 中央护栏/隔离带
        if rx0 > lx1 + 1:
            probs[2, y, lx1 + 1 : rx0] = 0.88
            probs[3, y, lx1 + 1 : rx0] = 0.05

        # 左幅 3 条标线：左实线(u=0.06)、中虚线(u=0.50)、右实线(u=0.94)
        lw = max(1.0, float(lx1 - lx0))
        for u_val, dashed in ((0.06, False), (0.50, True), (0.94, False)):
            if dashed and ((y // 16) % 2 == 1):
                continue
            cx = int(round(lx0 + u_val * lw))
            half_w = max(1, int(round(1.0 + 2.5 * t[idx])))
            x0, x1 = max(lx0, cx - half_w), min(lx1, cx + half_w)
            probs[1, y, x0 : x1 + 1] = 0.90
            bgr[y, x0 : x1 + 1] = (235, 235, 235)

        # 右幅 3 条标线：左实线(u=0.06)、中虚线(u=0.50)、右实线(u=0.94)
        rw = max(1.0, float(rx1 - rx0))
        for u_val, dashed in ((0.06, False), (0.50, True), (0.94, False)):
            if dashed and ((y // 16) % 2 == 1):
                continue
            cx = int(round(rx0 + u_val * rw))
            half_w = max(1, int(round(1.0 + 2.5 * t[idx])))
            x0, x1 = max(rx0, cx - half_w), min(rx1, cx + half_w)
            probs[1, y, x0 : x1 + 1] = 0.90
            bgr[y, x0 : x1 + 1] = (235, 235, 235)

        # 可选：在右幅中偏右位置加一条宽导流带（占路宽 12%）
        if with_gore and y >= 150:
            gx0 = int(round(rx0 + 0.66 * rw))
            gx1 = int(round(rx0 + 0.79 * rw))
            probs[1, y, gx0 : gx1 + 1] = 0.92
            bgr[y, gx0 : gx1 + 1] = (230, 230, 230)

    # 可选：横跨双幅的龙门架/跨线桥遮挡带
    if with_bridge:
        probs[:, 145:175, :] = 0.0
        probs[4, 145:175, :] = 0.95
        bgr[145:175, :] = (130, 120, 140)

    return probs, bgr


class TestM2FRoadLines(unittest.TestCase):
    def test_multiframe_vehicle_masking_erases_moving_car(self) -> None:
        base_probs, base_bgr = _synth_dual_highway_probs()
        frames = []
        probs_list = []
        # 4 帧中有一辆移动车从下往上跑，并伴随一帧假标线噪点
        for idx, car_y in enumerate((290, 240, 190, 140)):
            p = base_probs.copy()
            f = base_bgr.copy()
            p[:, car_y - 16 : car_y + 16, 400:460] = 0.0
            p[5, car_y - 16 : car_y + 16, 400:460] = 0.95
            f[car_y - 16 : car_y + 16, 400:460] = (30, 30, 220)
            if idx == 1:
                # 仅单帧出现的假标线斑块
                p[1, 220:240, 140:165] = 0.85
            frames.append(f)
            probs_list.append(p)

        fused = fuse_multiframe_semantics(frames, probs_list, vehicle_dilate_px=5)
        # 移动车经过的位置应被非车帧完整恢复为路面，不存在持续遮挡
        self.assertEqual(int(np.count_nonzero(fused.persistent_vehicle)), 0)
        self.assertGreater(float(fused.road_prob[240, 430]), 0.80)
        # 单帧假标线在中值融合后应被彻底抹除
        self.assertLess(float(fused.marking_prob[230, 152]), 0.20)

    def test_dual_highway_with_bridge_and_gore(self) -> None:
        probs, bgr = _synth_dual_highway_probs(with_bridge=True, with_gore=True)
        fused = fuse_multiframe_semantics([bgr], [probs], vehicle_dilate_px=3)
        cfg = M2FRoadLineConfig(work_width=640, gore_min_area_px=150)
        res = detect_roads_and_lines_from_fused(fused, _make_ok_quality(), cfg)

        self.assertEqual(res.status, "ok")
        # 道路范围本身跨越 145~175 的跨线桥无断裂，准确切出左右 2 块独立道路
        self.assertEqual(len(res.roads), 2)
        for r in res.roads:
            self.assertLess(r.y_min, 120.0)
            self.assertGreater(r.y_max, 340.0)
            # 标线实事求是：不跨桥臆测画线，所有识别到的标线段均位于非桥区
            self.assertGreaterEqual(len(r.lines), 4)
            for ln in r.lines:
                ys_ln = ln.points[:, 1]
                # 桥区 (148..172) 内不应强行画出标线点
                self.assertEqual(int(np.count_nonzero((ys_ln >= 148.0) & (ys_ln <= 172.0))), 0)

        # 右幅应把宽导流块单独剥离出来，不混成细标线
        self.assertGreaterEqual(len(res.roads[1].gore_patches), 1)

        # 可视化与序列化可正常产出
        panel = render_three_panel_comparison(res, title="synthetic")
        self.assertEqual(panel.ndim, 3)
        data = res.to_dict()
        self.assertEqual(len(data["roads"]), 2)

    def test_persistent_vehicle_filled_inside_road_only(self) -> None:
        probs, bgr = _synth_dual_highway_probs()
        # 在右幅道路中间放一辆 4 帧不动的死堵货车 + 在右幅外侧树林旁放一辆贴边货车
        probs[:, 230:275, 420:470] = 0.0
        probs[5, 230:275, 420:470] = 0.96
        fused = fuse_multiframe_semantics([bgr, bgr], [probs, probs], vehicle_dilate_px=3)
        self.assertGreater(int(np.count_nonzero(fused.persistent_vehicle)), 500)

        cfg = M2FRoadLineConfig(work_width=640)
        res = detect_roads_and_lines_from_fused(fused, _make_ok_quality(), cfg)
        # 死堵车辆不应把右幅切裂，仍应保持完整的 2 块独立道路
        self.assertEqual(len(res.roads), 2)
        self.assertGreater(res.roads[1].area_px, 15000.0)


if __name__ == "__main__":
    unittest.main()
