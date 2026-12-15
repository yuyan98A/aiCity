"""Stage 1 单元测试：画质门控/去雾、YOLO 掩码中值去车、导流线解耦、B-Spline 走廊重建。"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from lane_regions.semantic import (
    CS_ROAD,
    CS_VEGETATION,
    analyze_scene_semantics,
    detect_gore_mask,
)
from lane_regions.stage1 import (
    Stage1Config,
    detect_stage1_regions_from_image,
    fit_bspline_curve,
    stage1_result_to_dict,
)
from lane_regions.weather import (
    assess_image_quality,
    dehaze_image,
    prepare_image_with_quality_gate,
)
from vehicle_removal import (
    VehicleDetection,
    detections_to_foreground_mask,
    masked_temporal_median,
    temporal_median,
)


class WeatherGateTest(unittest.TestCase):
    def test_normal_daytime_scene_is_ok(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(70, 175, size=(360, 640, 3), dtype=np.uint8)
        # 构造清晰高对比度条纹模拟正常白天纹理
        img[100:, ::16] = 220
        img[100:, 8::16] = 55
        rep = assess_image_quality(img)
        self.assertEqual(rep.status, "ok")
        self.assertFalse(rep.should_reject)
        self.assertFalse(rep.needs_dehaze)

    def test_pitch_dark_night_rejected(self) -> None:
        img = np.full((360, 640, 3), 15, dtype=np.uint8)
        rep = assess_image_quality(img)
        self.assertEqual(rep.status, "low_light_reject")
        self.assertTrue(rep.should_reject)

    def test_night_headlight_glare_rejected(self) -> None:
        img = np.full((360, 640, 3), 45, dtype=np.uint8)
        # 模拟对向大灯强白晕过曝（占画面 > 8% 且非眩光区偏暗平滑）
        cv2.circle(img, (480, 180), 95, (255, 255, 255), -1)
        img = cv2.GaussianBlur(img, (21, 21), 0)
        rep = assess_image_quality(img)
        self.assertEqual(rep.status, "glare_reject")
        self.assertTrue(rep.should_reject)

    def test_foggy_scene_triggers_dehaze_and_boosts_contrast(self) -> None:
        # 构造低对比度高暗通道雾天图
        base = np.full((360, 640, 3), 120, dtype=np.uint8)
        cv2.rectangle(base, (0, 140), (640, 360), (95, 95, 95), -1)
        cv2.line(base, (220, 359), (300, 150), (165, 165, 165), 6)
        cv2.line(base, (420, 359), (350, 150), (165, 165, 165), 6)
        fogged = np.clip(0.35 * base + 0.65 * 145.0, 0, 255).astype(np.uint8)

        enhanced, rep = prepare_image_with_quality_gate(fogged)
        self.assertEqual(rep.status, "foggy")
        self.assertFalse(rep.should_reject)
        self.assertTrue(rep.needs_dehaze)
        self.assertGreater(
            float(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY).std()),
            float(cv2.cvtColor(fogged, cv2.COLOR_BGR2GRAY).std()) * 1.15,
        )

    def test_dehaze_preserves_shape_and_dtype(self) -> None:
        img = np.full((240, 320, 3), 130, dtype=np.uint8)
        out = dehaze_image(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)


class MaskedMedianTest(unittest.TestCase):
    def test_breaks_50_percent_occlusion_limit(self) -> None:
        # 10 帧中 8 帧（80%）被红色慢车遮挡，仅 2 帧露出灰度路面 (90, 95, 100)
        h, w = 80, 120
        bg = np.full((h, w, 3), (90, 95, 100), dtype=np.uint8)
        frames = []
        masks = []
        for idx in range(10):
            frame = bg.copy()
            mask = np.zeros((h, w), dtype=np.uint8)
            if idx < 8:
                frame[20:60, 30:90] = (20, 20, 230)
                mask[20:60, 30:90] = 255
            frames.append(frame)
            masks.append(mask)

        # 普通中值在 80% 遮挡下必然保留红车
        naive = temporal_median(frames)
        self.assertGreater(int(naive[40, 60, 2]), 200)

        # 掩码中值精确恢复真实路面背景
        clean, occ, valid_cnt = masked_temporal_median(frames, masks, tile_height=32)
        np.testing.assert_array_equal(clean[40, 60], np.array([90, 95, 100], dtype=np.uint8))
        self.assertEqual(int(occ[40, 60]), 0)
        self.assertEqual(int(valid_cnt[40, 60]), 2)

    def test_100_percent_occluded_flagged_and_255_valid_preserved(self) -> None:
        h, w = 40, 60
        frames = [np.full((h, w, 3), 255, dtype=np.uint8) for _ in range(5)]
        masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(5)]
        # (10, 10) 全部 5 帧被遮挡；(20, 20) 仅 2 帧有效且真实值恰为 255（哨兵边界测试）
        for idx in range(5):
            frames[idx][10, 10] = (40, 50, 60)
            masks[idx][10, 10] = 255
            if idx < 3:
                frames[idx][20, 20] = (10, 10, 10)
                masks[idx][20, 20] = 255

        clean, occ, valid_cnt = masked_temporal_median(frames, masks)
        self.assertEqual(int(occ[10, 10]), 255)
        self.assertEqual(int(valid_cnt[10, 10]), 0)
        np.testing.assert_array_equal(clean[10, 10], np.array([40, 50, 60], dtype=np.uint8))
        # 验证真实值为 255 的白线像素不受 255 哨兵干扰
        self.assertEqual(int(occ[20, 20]), 0)
        self.assertEqual(int(valid_cnt[20, 20]), 2)
        np.testing.assert_array_equal(clean[20, 20], np.array([255, 255, 255], dtype=np.uint8))

    def test_detections_to_foreground_mask(self) -> None:
        det = VehicleDetection(x1=50, y1=40, x2=100, y2=80, confidence=0.9, class_id=2)
        mask = detections_to_foreground_mask((120, 160), [det], pad_px=4, pad_ratio=0.05)
        self.assertEqual(int(mask[60, 75]), 255)
        self.assertEqual(int(mask[5, 5]), 0)


class SemanticAndGoreTest(unittest.TestCase):
    def test_detect_gore_mask_separates_chevron_from_single_solid_line(self) -> None:
        h, w = 360, 640
        road = np.full((h, w), 255, dtype=np.uint8)
        raw_mark = np.zeros((h, w), dtype=np.uint8)
        # 左侧画一条普通白实线
        cv2.line(raw_mark, (120, 80), (120, 320), 255, 5)
        # 右侧画一段密集周期斑马/鱼骨导流线（640p 下间距 8px，宽 55px，等效 1080p 间距 24px）
        for y in range(120, 300, 8):
            cv2.line(raw_mark, (360, y), (415, y - 6), 255, 3)

        gore = detect_gore_mask(raw_mark, road)
        # 导流区应被检出，普通单条白实线处应为 0
        self.assertGreater(int(np.count_nonzero(gore[130:290, 355:425])), 1500)
        self.assertEqual(int(np.count_nonzero(gore[100:300, 105:135])), 0)


class BSplineAndStage1IntegrationTest(unittest.TestCase):
    def test_bspline_interpolates_curved_road_across_gantry_gap(self) -> None:
        ys = np.arange(100, 500, 2, dtype=np.float64)
        # 真实二次弯道
        xs_true = 300.0 + 0.0012 * (ys - 250.0) ** 2 - 0.35 * (ys - 250.0)
        # 模拟龙门架遮挡 [200, 260] 行缺失
        keep = (ys < 200) | (ys > 260)
        curve = fit_bspline_curve(ys[keep], xs_true[keep], 100.0, 498.0, num_knots=7, smoothness=2.0)
        pred = curve.x_at(ys)
        max_err = float(np.max(np.abs(pred - xs_true)))
        self.assertLess(max_err, 2.0)

    def test_stage1_dual_curved_carriageway_with_median_and_shoulders(self) -> None:
        """合成带弯道 + 窄中央绿化带 + 两侧实线应急车道的双幅高速，验证 Stage 1 完整四区输出。"""
        h, w = 540, 960
        img = np.full((h, w, 3), (75, 115, 65), dtype=np.uint8)  # 绿色植被背景
        cls_map = np.full((h, w), CS_VEGETATION, dtype=np.uint8)
        road_prob = np.zeros((h, w), dtype=np.float32)
        barrier_prob = np.ones((h, w), dtype=np.float32)
        vehicle_prob = np.zeros((h, w), dtype=np.float32)

        # 构造从 y=110 到 y=539 的温和弯道双幅路面（中间由窄绿化带分隔）
        for y in range(110, h):
            t = (y - 110) / float(h - 110)  # 0 (far) -> 1 (near)
            bend = 45.0 * (1.0 - t) ** 2
            center = 480.0 + bend
            med_half = 8.0 + 18.0 * t  # 窄中央绿化带
            road_w = 55.0 + 300.0 * t

            l_out = max(0, int(round(center - med_half - road_w)))
            l_in = max(0, int(round(center - med_half)))
            r_in = min(w - 1, int(round(center + med_half)))
            r_out = min(w - 1, int(round(center + med_half + road_w)))

            # 填充沥青与语义概率
            img[y, l_out:l_in] = (95, 95, 95)
            img[y, r_in:r_out] = (95, 95, 95)
            cls_map[y, l_out:l_in] = CS_ROAD
            cls_map[y, r_in:r_out] = CS_ROAD
            road_prob[y, l_out:l_in] = 0.95
            road_prob[y, r_in:r_out] = 0.95
            barrier_prob[y, l_out:l_in] = 0.02
            barrier_prob[y, r_in:r_out] = 0.02

            # 画外侧应急车道白实线（各占外侧 22%）与中间虚线
            lw = max(2, int(round(2 + 4 * t)))
            x_l_sh = int(round(l_out + 0.22 * (l_in - l_out)))
            x_l_div = int(round(l_out + 0.60 * (l_in - l_out)))
            x_r_div = int(round(r_in + 0.40 * (r_out - r_in)))
            x_r_sh = int(round(r_in + 0.78 * (r_out - r_in)))
            img[y, max(0, x_l_sh - lw // 2) : x_l_sh + lw // 2 + 1] = (235, 235, 235)
            img[y, max(0, x_r_sh - lw // 2) : x_r_sh + lw // 2 + 1] = (235, 235, 235)
            if (y // 18) % 2 == 0:
                img[y, max(0, x_l_div - lw // 2) : x_l_div + lw // 2 + 1] = (235, 235, 235)
                img[y, max(0, x_r_div - lw // 2) : x_r_div + lw // 2 + 1] = (235, 235, 235)

        def mock_seg(_im: np.ndarray):
            return cls_map, road_prob, barrier_prob, vehicle_prob

        res = detect_stage1_regions_from_image(
            img,
            config=Stage1Config(bypass_weather_reject=True),
            segmenter=mock_seg,
        )
        self.assertEqual(res.status, "ready")
        self.assertEqual(res.region_version, 1)
        for key in (
            "left_main_road",
            "left_emergency_lane",
            "right_main_road",
            "right_emergency_lane",
        ):
            self.assertIn(key, res.regions)
            reg = res.regions[key]
            # 透视单调：顶宽 <= 底宽 + 小容差
            self.assertLessEqual(reg.top_width_px, reg.bottom_width_px + 5.0)

        # 中央绿化带像素绝不能落入任何行车道区域
        median_mask = (cls_map == CS_VEGETATION) & (np.arange(h)[:, None] >= 180)
        for reg in res.regions.values():
            overlap = int(np.count_nonzero((reg.mask > 0) & median_mask))
            self.assertLess(overlap / float(max(1, reg.area_px)), 0.03)

        payload = stage1_result_to_dict(res)
        self.assertEqual(payload["stage"], "stage1")
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["region_version"], 1)

    def test_stage1_rejects_dark_night_cleanly(self) -> None:
        night = np.full((360, 640, 3), 12, dtype=np.uint8)
        res = detect_stage1_regions_from_image(night)
        self.assertEqual(res.status, "rejected_weather")
        self.assertEqual(res.region_version, 0)
        self.assertEqual(len(res.regions), 0)


if __name__ == "__main__":
    unittest.main()
