"""帧时域去车模块单元测试。

运行方式（在项目根目录）：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vehicle_removal import (
    align_frames,
    estimate_jitter_px,
    read_sampled_frames,
    remove_vehicles,
    save_image,
    temporal_median,
)


def _static_road(height: int = 60, width: int = 80) -> np.ndarray:
    """构造一张带静态车道线的纯色路面图。"""
    image = np.full((height, width, 3), 100, dtype=np.uint8)
    image[30:32, :] = 230  # 静态车道线，应在中值结果中保留
    return image


def _write_frame_index_video(
    path: Path,
    *,
    frame_count: int = 80,
    fps: float = 25.0,
    size: tuple[int, int] = (64, 48),
) -> bool:
    """写入灰度值等于帧号的测试视频，返回是否成功。"""
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        size,
    )
    if not writer.isOpened():
        return False
    for index in range(frame_count):
        frame = np.full((size[1], size[0], 3), index % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return True


class TemporalMedianCoreTest(unittest.TestCase):
    def test_moving_object_is_removed(self) -> None:
        background = _static_road()
        frames = []
        for index in range(9):
            frame = background.copy()
            x = 5 + index * 6
            frame[10:20, x : x + 10] = 250  # 移动的白色车辆
            frames.append(frame)

        result = temporal_median(frames)
        np.testing.assert_array_equal(result, background)

    def test_large_fast_object_is_removed(self) -> None:
        background = _static_road(height=80, width=120)
        frames = []
        for index in range(9):
            frame = background.copy()
            x = 2 + index * 12
            frame[5:45, x : x + 18] = 250  # 大目标，每帧位移 12 像素
            frames.append(frame)

        result = temporal_median(frames)
        np.testing.assert_array_equal(result, background)

    def test_even_frame_count_removes_minority_object(self) -> None:
        background = np.full((20, 20, 3), 50, dtype=np.uint8)
        frames = []
        for index in range(6):
            frame = background.copy()
            if index < 2:
                frame[5:10, 5:10] = 220  # 只在 2/6 帧出现
            frames.append(frame)

        result = temporal_median(frames)
        np.testing.assert_array_equal(result, background)

    def test_single_frame_returns_copy(self) -> None:
        frame = _static_road()
        result = temporal_median([frame])
        np.testing.assert_array_equal(result, frame)
        self.assertIsNot(result, frame)
        result[0, 0] = 0
        self.assertEqual(int(frame[0, 0, 0]), 100)

    def test_tiling_matches_direct_median(self) -> None:
        rng = np.random.default_rng(7)
        frames = rng.integers(0, 256, size=(7, 41, 53, 3), dtype=np.uint8)
        expected = np.rint(np.median(frames, axis=0)).astype(np.uint8)
        actual = temporal_median(frames, tile_height=1)
        np.testing.assert_array_equal(actual, expected)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            temporal_median([])
        with self.assertRaises(ValueError):
            temporal_median([np.zeros((10, 10, 3), np.uint8)] * 2 + [np.zeros((11, 10, 3), np.uint8)])
        with self.assertRaises(ValueError):
            temporal_median([np.zeros((10, 10, 3), np.float32)] * 3)
        with self.assertRaises(ValueError):
            temporal_median(np.zeros((10, 10, 3), np.uint8))


class VideoSamplingTest(unittest.TestCase):
    def test_sampled_frame_indices(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "index.avi"
            if not _write_frame_index_video(video_path):
                self.skipTest("当前 OpenCV 构建不支持 MJPG VideoWriter")

            frames, info = read_sampled_frames(
                video_path,
                start_time_s=0.4,
                duration_s=0.8,
                frame_step=3,
            )

            self.assertEqual(list(info.frame_indices), [10, 13, 16, 19, 22, 25, 28])
            self.assertEqual(info.frame_count, 7)
            self.assertEqual(info.fps, 25.0)
            self.assertAlmostEqual(info.window_span_s, 0.8, places=6)
            self.assertAlmostEqual(info.sampled_span_s, 0.72, places=6)

            for frame, frame_index in zip(frames, info.frame_indices, strict=True):
                self.assertEqual(frame.shape, (48, 64, 3))
                # MJPG 有压缩误差，允许少量灰度偏移。
                self.assertLess(abs(float(frame.mean()) - frame_index), 8.0)

    def test_remove_vehicles_end_to_end(self) -> None:
        height, width = 48, 64
        background = np.full((height, width, 3), 90, dtype=np.uint8)
        background[20:22, :] = 220

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "road.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                25.0,
                (width, height),
            )
            if not writer.isOpened():
                self.skipTest("当前 OpenCV 构建不支持 MJPG VideoWriter")

            for index in range(25):
                frame = background.copy()
                x = (index * 3) % (width - 12)
                frame[12:18, x : x + 12] = 245
                writer.write(frame)
            writer.release()

            result = remove_vehicles(video_path, duration_s=1.0, frame_step=1)

            self.assertEqual(result.sampling.frame_count, 25)
            self.assertEqual(result.image.shape, (height, width, 3))
            difference = np.abs(
                result.image.astype(np.int16) - background.astype(np.int16)
            )
            self.assertLess(float(difference.mean()), 6.0)


class AlignmentTest(unittest.TestCase):
    def test_translation_alignment(self) -> None:
        rng = np.random.default_rng(11)
        base = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (0, 0), 2)

        shifted_one = cv2.warpAffine(
            base,
            np.array([[1, 0, 6], [0, 1, -4]], dtype=np.float32),
            (base.shape[1], base.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )
        shifted_two = cv2.warpAffine(
            base,
            np.array([[1, 0, -5], [0, 1, 3]], dtype=np.float32),
            (base.shape[1], base.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )

        frames = [base, shifted_one, base.copy(), shifted_two, base.copy()]
        aligned = align_frames(frames)

        before = float(np.abs(shifted_one.astype(np.float32) - base).mean())
        after = float(np.abs(aligned[1].astype(np.float32) - base).mean())
        self.assertLess(after, before * 0.5)
        self.assertLess(after, 3.0)

        before_two = float(np.abs(shifted_two.astype(np.float32) - base).mean())
        after_two = float(np.abs(aligned[3].astype(np.float32) - base).mean())
        self.assertLess(after_two, before_two * 0.5)

    def test_feature_alignment_handles_large_drift_with_moving_cars(self) -> None:
        """存在大幅镜头漂移与路面运动车辆时，特征稳像应抗车流干扰并显著恢复清晰度。"""
        rng = np.random.default_rng(23)
        height, width = 240, 320
        base = rng.integers(70, 130, size=(height, width, 3), dtype=np.uint8)
        # 在两侧添加静态建筑/挡墙纹理与清晰车道白线。
        for y in range(10, height - 10, 24):
            cv2.rectangle(base, (12, y), (46, y + 14), (170, 175, 180), -1)
            cv2.rectangle(base, (width - 48, y), (width - 14, y + 14), (170, 175, 180), -1)
        cv2.line(base, (120, 0), (100, height - 1), (245, 245, 245), 4)
        cv2.line(base, (200, 0), (220, height - 1), (245, 245, 245), 4)

        shifts = [(-2.0, -10.0), (-1.0, -5.0), (0.0, 0.0), (1.5, 6.0), (2.5, 11.0)]
        frames = []
        for idx, (dx, dy) in enumerate(shifts):
            frame = base.copy()
            # 画面中央加入高速移动亮车，测试稳像不受车辆牵引。
            car_y = 20 + idx * 44
            cv2.rectangle(frame, (140, car_y), (182, min(height - 1, car_y + 32)), (250, 250, 250), -1)
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            warped = cv2.warpAffine(frame, mat, (width, height), borderMode=cv2.BORDER_REPLICATE)
            frames.append(warped)

        jitter = estimate_jitter_px(frames)
        self.assertGreater(jitter, 8.0)

        raw_med = temporal_median(frames)
        aln_med = temporal_median(align_frames(frames))
        # 在未越界的中心区域比对还原精度。
        roi = (slice(25, height - 25), slice(20, width - 20))
        raw_err = float(np.abs(raw_med[roi].astype(np.float32) - base[roi]).mean())
        aln_err = float(np.abs(aln_med[roi].astype(np.float32) - base[roi]).mean())
        self.assertLess(aln_err, raw_err * 0.5)
        self.assertLess(aln_err, 5.0)


class SaveImageTest(unittest.TestCase):
    def test_unicode_path(self) -> None:
        image = _static_road()
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "中文目录" / "去车结果"
            saved_path = save_image(output_path, image)

            self.assertEqual(saved_path.suffix, ".png")
            self.assertTrue(saved_path.is_file())

            loaded = cv2.imdecode(
                np.fromfile(str(saved_path), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            np.testing.assert_array_equal(loaded, image)

    def test_rejects_float_image(self) -> None:
        with self.assertRaises(ValueError):
            save_image("unused.png", np.zeros((10, 10, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
