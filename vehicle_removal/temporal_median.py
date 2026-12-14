"""固定视角帧时域中值去车模块。

输入固定视角下连续 3~4 秒的视频流（1.5~2.0 秒也可运行，但慢速大车更容易留残影），
每隔若干帧抽取一帧，对同一像素在时间轴上取中值，把运动中的车辆从画面中擦除，
输出一张纯净路面静态图。

核心公式（对每个像素 (x, y)）：
    clean(x, y) = median(F_1(x, y), F_2(x, y), ..., F_N(x, y))

适用条件：
- 相机固定，窗口内背景基本不变；
- 任一像素被路面/背景覆盖的采样帧数超过一半；
- 车辆在窗口内发生足够位移，不会长时间停留在同一像素。

当大型车辆对某像素的遮挡超过窗口的一半时，中值会保留车体，
形成残影。这时应延长采样窗口、错开大车经过的时刻，或对残影区域二次处理。
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 默认采样窗口与抽帧间隔。4 秒窗口比 2 秒更能压掉慢速大车残影。
DEFAULT_DURATION_S = 4.0
DEFAULT_FRAME_STEP = 3

# 中值计算默认允许的临时内存上限（MB）。超过后自动按行分块。
DEFAULT_MAX_WORKING_MEMORY_MB = 512.0

# 运动像素占比统计参数：降采样后，灰度峰峰值超过该阈值即视为“发生运动”。
_MOTION_THRESHOLD = 30
_MOTION_ANALYSIS_SCALE = 0.25

# 平移/稳像对齐参数。
_ALIGN_MAX_ESTIMATE_SIZE = 960
_ALIGN_MAX_SHIFT_RATIO = 0.08
_ALIGN_AUTO_JITTER_MIN_PX = 0.70

_SUPPORTED_SAVE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SamplingInfo:
    """抽帧参数与实际采样结果。"""

    video_path: str
    fps: float
    total_frames: int
    start_frame: int
    end_frame: int
    frame_step: int
    frame_indices: tuple[int, ...]

    @property
    def frame_count(self) -> int:
        """实际读取到的采样帧数。"""
        return len(self.frame_indices)

    @property
    def window_span_s(self) -> float:
        """计划采样窗口的时长（秒）。"""
        if self.fps <= 0:
            return 0.0
        return (self.end_frame - self.start_frame) / self.fps

    @property
    def sampled_span_s(self) -> float:
        """首帧到末帧之间的时间跨度（秒）。"""
        if self.fps <= 0 or len(self.frame_indices) < 2:
            return 0.0
        return (self.frame_indices[-1] - self.frame_indices[0]) / self.fps


@dataclass(frozen=True)
class RemovalResult:
    """一次去车处理的完整结果。"""

    image: np.ndarray
    """去车后的 BGR/灰度 uint8 图像。"""

    sampling: SamplingInfo
    """抽帧信息。"""

    motion_ratio: float
    """画面中发生明显灰度变化的像素占比，仅用于诊断，不作为质量分数。"""

    elapsed_s: float
    """读取视频、对齐和中值滤波的总耗时（秒）。"""

    aligned: bool
    """是否执行了帧间平移对齐。"""


def _validate_sampling_params(start_time_s: float, duration_s: float, frame_step: int) -> None:
    if not np.isfinite(start_time_s) or start_time_s < 0:
        raise ValueError(f"start_time_s 必须是非负有限数，当前为 {start_time_s!r}")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"duration_s 必须是正有限数，当前为 {duration_s!r}")
    if not isinstance(frame_step, (int, np.integer)) or frame_step < 1:
        raise ValueError(f"frame_step 必须是大于等于 1 的整数，当前为 {frame_step!r}")


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """把单通道/BGR/BGRA 图像转为灰度图。"""
    if frame.ndim == 2:
        return frame
    if frame.ndim != 3:
        raise ValueError(f"不支持的图像维度：{frame.ndim}，应为 2 或 3")
    channels = frame.shape[2]
    if channels == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"不支持的通道数：{channels}，仅支持 1、3、4 通道")


def _validate_frames(frames: Sequence[np.ndarray]) -> list[np.ndarray]:
    """校验帧序列的形状、类型和尺寸一致性。"""
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        raise ValueError(
            "传入单个 3 维数组时无法区分“单张彩色图”和“多张灰度图”；"
            "视频帧序列请使用 4 维数组（N, H, W, C）或帧列表"
        )
    frame_list = [np.asarray(frame) for frame in frames]
    if not frame_list:
        raise ValueError("帧序列为空，至少需要 1 帧")

    first = frame_list[0]
    if first.ndim not in (2, 3):
        raise ValueError(f"帧维度必须为 2 或 3，当前为 {first.ndim}")
    if first.dtype != np.uint8:
        raise ValueError(f"帧数据类型必须为 uint8，当前为 {first.dtype}")
    if first.size == 0:
        raise ValueError("帧尺寸不能为 0")

    for index, frame in enumerate(frame_list[1:], start=1):
        if frame.shape != first.shape:
            raise ValueError(
                f"第 {index} 帧尺寸/通道与首帧不一致：{frame.shape} != {first.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"第 {index} 帧数据类型必须为 uint8，当前为 {frame.dtype}")
    return frame_list


def _as_frame_stack(frames: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """把帧序列转成 (N, H, W[, C]) 的 uint8 连续数组。"""
    if isinstance(frames, np.ndarray):
        if frames.ndim != 4:
            raise ValueError(
                f"4 维数组形式的帧序列应为 (N, H, W, C)，当前维度为 {frames.ndim}"
            )
        if frames.dtype != np.uint8:
            raise ValueError(f"帧数据类型必须为 uint8，当前为 {frames.dtype}")
        if frames.shape[0] == 0:
            raise ValueError("帧序列为空，至少需要 1 帧")
        if frames.shape[1] == 0 or frames.shape[2] == 0:
            raise ValueError("帧尺寸不能为 0")
        return frames

    frame_list = _validate_frames(frames)
    return np.stack(frame_list, axis=0)


def read_sampled_frames(
    video_path: str | Path,
    *,
    start_time_s: float = 0.0,
    duration_s: float = DEFAULT_DURATION_S,
    frame_step: int = DEFAULT_FRAME_STEP,
) -> tuple[list[np.ndarray], SamplingInfo]:
    """从视频中按时间窗口等间隔抽取帧。

    Args:
        video_path: 视频文件路径。
        start_time_s: 采样起始时间（秒）。
        duration_s: 采样窗口时长（秒）。推荐 3~4 秒；1.5~2.0 秒可用于低时延场景。
        frame_step: 抽帧间隔，每 frame_step 帧取 1 帧。

    Returns:
        (frames, info)：BGR 帧列表与抽帧信息。

    Raises:
        FileNotFoundError: 视频文件不存在。
        IOError: 无法打开视频。
        ValueError: 参数非法、读不到帧或帧尺寸不一致。
    """
    _validate_sampling_params(start_time_s, duration_s, frame_step)

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"视频文件不存在：{path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"无法打开视频：{path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法获得有效帧率：{fps!r}，请检查视频编码信息")

        total_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if total_frames < 0:
            total_frames = 0

        start_frame = int(round(start_time_s * fps))
        if total_frames > 0:
            video_duration_s = total_frames / fps
            if start_time_s >= video_duration_s:
                raise ValueError(
                    f"起始时间 {start_time_s:.3f}s 超出视频长度 {video_duration_s:.3f}s"
                )
            # 允许从最后一帧之前的时间点起采，帧号夹到最后一帧。
            start_frame = min(start_frame, total_frames - 1)

        frame_span = max(1, int(round(duration_s * fps)))
        end_frame = start_frame + frame_span
        if total_frames > 0:
            end_frame = min(end_frame, total_frames)

        # 定位到起始帧；部分后端会返回 False，但仍可能定位成功，因此不强制报错。
        capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

        frames: list[np.ndarray] = []
        frame_indices: list[int] = []
        position = start_frame

        while position < end_frame:
            ok, frame = capture.read()
            if not ok:
                break

            frames.append(frame)
            frame_indices.append(position)

            # 中间帧只 grab 不解码，降低 I/O 与解码开销。
            remaining_skip = frame_step - 1
            while remaining_skip > 0 and position + 1 < end_frame:
                if not capture.grab():
                    position = end_frame
                    break
                position += 1
                remaining_skip -= 1
            position += 1

        if not frames:
            raise ValueError(
                f"未读取到任何帧：start_time_s={start_time_s:.3f}, "
                f"duration_s={duration_s:.3f}, fps={fps:.3f}"
            )

        frames = _validate_frames(frames)
    finally:
        capture.release()

    info = SamplingInfo(
        video_path=str(path),
        fps=fps,
        total_frames=total_frames,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_step=int(frame_step),
        frame_indices=tuple(frame_indices),
    )
    return frames, info


def temporal_median(
    frames: Sequence[np.ndarray] | np.ndarray,
    *,
    max_working_memory_mb: float = DEFAULT_MAX_WORKING_MEMORY_MB,
    tile_height: int | None = None,
) -> np.ndarray:
    """对帧序列做逐像素时域中值滤波。

    Args:
        frames: (N, H, W[, C]) uint8 帧序列。N 为采样帧数。
        max_working_memory_mb: 单次中值计算允许的临时内存上限（MB）。
            大分辨率视频会自动按行分块，避免 float64 中间结果占满内存。
        tile_height: 强制指定分块行数，主要用于测试；为 None 时按内存上限自动计算。

    Returns:
        (H, W[, C]) uint8 中值图像。

    Raises:
        ValueError: 帧序列为空、尺寸不一致或参数非法。
    """
    stack = _as_frame_stack(frames)
    frame_count, height, width = stack.shape[:3]
    channels = stack.shape[3] if stack.ndim == 4 else 1

    if frame_count == 1:
        return stack[0].copy()

    if tile_height is not None:
        if not isinstance(tile_height, (int, np.integer)) or tile_height < 1:
            raise ValueError(f"tile_height 必须是大于等于 1 的整数，当前为 {tile_height!r}")
        block_height = min(int(tile_height), height)
    else:
        if not np.isfinite(max_working_memory_mb) or max_working_memory_mb <= 0:
            raise ValueError(
                f"max_working_memory_mb 必须是正有限数，当前为 {max_working_memory_mb!r}"
            )
        # np.median 会把 uint8 分块转成 float64：输入块 + 输出块约 2 倍。
        bytes_per_row = max(1, 2 * frame_count * width * channels * 8)
        block_height = max(1, int(max_working_memory_mb * 1024 * 1024 / bytes_per_row))
        block_height = min(block_height, height)

    result = np.empty(stack.shape[1:], dtype=np.uint8)
    for y0 in range(0, height, block_height):
        y1 = min(height, y0 + block_height)
        median_block = np.median(stack[:, y0:y1], axis=0)
        # 奇数帧时中值必为原值；偶数帧可能为 .5，四舍五入到最近整数。
        result[y0:y1] = np.rint(median_block).astype(np.uint8)
    return result


def _create_feature_matcher() -> tuple[cv2.Feature2D, cv2.BFMatcher]:
    """创建对运动车辆免疫的局部特征提取与匹配器（优先 SIFT，缺失时回退 ORB）。"""
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(1200), cv2.BFMatcher(cv2.NORM_L2)
    return cv2.ORB_create(1800), cv2.BFMatcher(cv2.NORM_HAMMING)


def _estimate_affine_from_features(
    ref_gray: np.ndarray,
    gray: np.ndarray,
    detector: cv2.Feature2D,
    matcher: cv2.BFMatcher,
    ref_kp: Sequence[cv2.KeyPoint],
    ref_des: np.ndarray | None,
) -> tuple[np.ndarray | None, int]:
    """用 SIFT/ORB + RANSAC 相似变换估计 frame → ref 的对齐矩阵，自动剔除运动车辆外点。"""
    if ref_des is None or len(ref_kp) < 12:
        return None, 0
    kp, des = detector.detectAndCompute(gray, None)
    if des is None or len(kp) < 12:
        return None, 0
    raw_matches = matcher.knnMatch(des, ref_des, k=2)
    good: list[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 12:
        return None, 0
    pts_src = np.float32([kp[m.queryIdx].pt for m in good])
    pts_dst = np.float32([ref_kp[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        pts_src,
        pts_dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=2000,
        confidence=0.995,
    )
    if matrix is None or inliers is None:
        return None, 0
    inlier_count = int(inliers.sum())
    if inlier_count < 12:
        return None, inlier_count
    scale_est = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    rot_deg = abs(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
    if not (0.95 <= scale_est <= 1.05 and rot_deg <= 4.0):
        return None, 0
    return matrix.astype(np.float32), inlier_count


def estimate_jitter_px(
    frames: Sequence[np.ndarray] | np.ndarray,
    *,
    max_probes: int = 7,
    max_estimate_size: int = 640,
) -> float:
    """快速抽检帧间最大抖动幅度（像素），用于决定是否需要自动防抖稳像。"""
    frame_list = _validate_frames(frames)
    if len(frame_list) < 2:
        return 0.0
    ref_index = len(frame_list) // 2
    ref = frame_list[ref_index]
    height, width = ref.shape[:2]
    scale = min(1.0, float(max_estimate_size) / max(height, width))
    ref_gray = _to_gray(ref)
    if scale < 1.0:
        ref_gray = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    detector, matcher = _create_feature_matcher()
    ref_kp, ref_des = detector.detectAndCompute(ref_gray, None)
    probe_indices = sorted(
        {
            int(i)
            for i in np.linspace(0, len(frame_list) - 1, min(max_probes, len(frame_list)))
            if int(i) != ref_index
        }
    )
    hanning = cv2.createHanningWindow((ref_gray.shape[1], ref_gray.shape[0]), cv2.CV_32F)
    ref_f = ref_gray.astype(np.float32)

    max_shift = 0.0
    for idx in probe_indices:
        gray = _to_gray(frame_list[idx])
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mat, inliers = _estimate_affine_from_features(
            ref_gray, gray, detector, matcher, ref_kp, ref_des
        )
        if mat is not None and inliers >= 12:
            # 衡量画面四角因平移+微小旋转产生的最大位移，而非仅看左上角平移分量。
            corners = np.array(
                [[0.0, 0.0], [ref_gray.shape[1], 0.0], [0.0, ref_gray.shape[0]], [ref_gray.shape[1], ref_gray.shape[0]]],
                dtype=np.float32,
            )
            transformed = corners @ mat[:, :2].T + mat[:, 2]
            disp = np.hypot(transformed[:, 0] - corners[:, 0], transformed[:, 1] - corners[:, 1]) / scale
            shift = float(np.max(disp))
        else:
            (dx, dy), _ = cv2.phaseCorrelate(ref_f, gray.astype(np.float32), hanning)
            shift = float(np.hypot(dx, dy) / scale)
        if np.isfinite(shift) and shift <= max(width, height) * _ALIGN_MAX_SHIFT_RATIO:
            max_shift = max(max_shift, shift)
    return max_shift


def align_frames(
    frames: Sequence[np.ndarray] | np.ndarray,
    *,
    max_estimate_size: int = _ALIGN_MAX_ESTIMATE_SIZE,
    max_shift_ratio: float = _ALIGN_MAX_SHIFT_RATIO,
) -> list[np.ndarray]:
    """以中间帧为参考，对存在抖动/漂移的帧序列做抗车流防抖对齐。

    优先使用 SIFT/ORB + RANSAC 相似变换（平移+微小旋转/缩放），天然免疫路面运动车辆与
    车灯干扰；若画面为低特征合成图，则回退到相位相关初始化 + ECC 平移精修。
    对几乎无抖动的静止帧跳过重采样，避免引入插值模糊；有偏移帧采用 INTER_CUBIC 锐利重采样。

    Args:
        frames: 帧序列。
        max_estimate_size: 估计运动时使用的最大边长；大图会先缩小以加速。
        max_shift_ratio: 允许的最大位移占画面宽/高的比例，超过则认为估计失败。

    Returns:
        对齐后的帧列表；参考帧与近似静止帧保持原图，估计失败的帧返回原图副本。
    """
    frame_list = _validate_frames(frames)
    if len(frame_list) < 2:
        return [frame.copy() for frame in frame_list]
    if max_estimate_size < 16:
        raise ValueError("max_estimate_size 不能小于 16")
    if not (0 < max_shift_ratio < 0.5):
        raise ValueError("max_shift_ratio 必须在 (0, 0.5) 内")

    reference_index = len(frame_list) // 2
    reference = frame_list[reference_index]
    height, width = reference.shape[:2]

    scale = min(1.0, float(max_estimate_size) / max(height, width))
    reference_gray = _to_gray(reference)
    if scale < 1.0:
        reference_gray = cv2.resize(
            reference_gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    detector, matcher = _create_feature_matcher()
    ref_kp, ref_des = detector.detectAndCompute(reference_gray, None)
    hanning = cv2.createHanningWindow((reference_gray.shape[1], reference_gray.shape[0]), cv2.CV_32F)
    ref_f = reference_gray.astype(np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        50,
        1e-5,
    )

    aligned_frames: list[np.ndarray] = []
    for index, frame in enumerate(frame_list):
        if index == reference_index:
            aligned_frames.append(frame.copy())
            continue

        gray = _to_gray(frame)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # 路径 A：局部特征 + RANSAC 相似变换（抗车流、抗大位移与微小晃动旋转）。
        affine, inliers = _estimate_affine_from_features(
            reference_gray, gray, detector, matcher, ref_kp, ref_des
        )
        if affine is not None and inliers >= 12:
            full_mat = affine.copy()
            full_mat[0, 2] /= scale
            full_mat[1, 2] /= scale
            dx = float(full_mat[0, 2])
            dy = float(full_mat[1, 2])
            rot_deg = abs(float(np.degrees(np.arctan2(full_mat[1, 0], full_mat[0, 0]))))
            scale_est = float(np.hypot(full_mat[0, 0], full_mat[1, 0]))
            if (
                np.isfinite(dx)
                and np.isfinite(dy)
                and abs(dx) <= width * max_shift_ratio
                and abs(dy) <= height * max_shift_ratio
            ):
                if (
                    float(np.hypot(dx, dy)) < 0.35
                    and rot_deg < 0.03
                    and abs(scale_est - 1.0) < 0.0008
                ):
                    aligned_frames.append(frame.copy())
                else:
                    aligned_frames.append(
                        cv2.warpAffine(
                            frame,
                            full_mat,
                            (width, height),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                    )
                continue

        # 路径 B：低特征纹理回退——相位相关粗对齐 + ECC 平移精修。
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            (pdx, pdy), _ = cv2.phaseCorrelate(ref_f, gray.astype(np.float32), hanning)
            if (
                np.isfinite(pdx)
                and np.isfinite(pdy)
                and abs(pdx) <= reference_gray.shape[1] * max_shift_ratio
                and abs(pdy) <= reference_gray.shape[0] * max_shift_ratio
            ):
                warp[0, 2] = float(pdx)
                warp[1, 2] = float(pdy)
        except cv2.error:
            pass
        try:
            _, warp = cv2.findTransformECC(
                reference_gray,
                gray,
                warp,
                cv2.MOTION_TRANSLATION,
                criteria,
                None,
                5,
            )
        except cv2.error:
            pass

        dx = float(warp[0, 2]) / scale
        dy = float(warp[1, 2]) / scale
        if (
            not np.isfinite(dx)
            or not np.isfinite(dy)
            or abs(dx) > width * max_shift_ratio
            or abs(dy) > height * max_shift_ratio
        ):
            aligned_frames.append(frame.copy())
            continue
        if float(np.hypot(dx, dy)) < 0.35:
            aligned_frames.append(frame.copy())
            continue

        translation = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        aligned_frames.append(
            cv2.warpAffine(
                frame,
                translation,
                (width, height),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )

    return aligned_frames


def _compute_motion_ratio(
    frames: Sequence[np.ndarray],
    *,
    threshold: int = _MOTION_THRESHOLD,
    analysis_scale: float = _MOTION_ANALYSIS_SCALE,
) -> float:
    """统计画面中发生明显灰度变化的像素占比（诊断用）。"""
    if len(frames) < 2:
        return 0.0
    if not (0 < analysis_scale <= 1):
        raise ValueError("analysis_scale 必须在 (0, 1] 内")

    min_image: np.ndarray | None = None
    max_image: np.ndarray | None = None
    for frame in frames:
        gray = _to_gray(frame)
        if analysis_scale < 1.0:
            gray = cv2.resize(
                gray,
                None,
                fx=analysis_scale,
                fy=analysis_scale,
                interpolation=cv2.INTER_AREA,
            )
        gray = gray.astype(np.int16)
        if min_image is None:
            min_image = gray.copy()
            max_image = gray.copy()
        else:
            np.minimum(min_image, gray, out=min_image)
            np.maximum(max_image, gray, out=max_image)

    assert min_image is not None and max_image is not None
    peak_to_peak = max_image - min_image
    return float(np.mean(peak_to_peak > threshold))


def remove_vehicles(
    video_path: str | Path,
    *,
    start_time_s: float = 0.0,
    duration_s: float = DEFAULT_DURATION_S,
    frame_step: int = DEFAULT_FRAME_STEP,
    align: bool | str = False,
    max_working_memory_mb: float = DEFAULT_MAX_WORKING_MEMORY_MB,
) -> RemovalResult:
    """从视频窗口生成一张去车后的纯净路面图。

    Args:
        video_path: 视频文件路径。
        start_time_s: 采样起始时间（秒）。
        duration_s: 采样窗口时长（秒），推荐 3~4 秒。
            4 秒比 2 秒更能压掉慢速大车/阴影残影，但会增加延迟和帧数。
        frame_step: 抽帧间隔，默认每 3 帧取 1 帧。
        align: 是否做帧间平移对齐，固定视角通常关闭。
        max_working_memory_mb: 中值计算的分块内存上限（MB）。

    Returns:
        RemovalResult，其中 image 为 BGR uint8 去车结果。

    Example:
        >>> result = remove_vehicles("input.mp4", start_time_s=0.0, duration_s=4.0)
        >>> save_image("clean_road.png", result.image)
    """
    if duration_s < 1.0 or duration_s > 6.0:
        warnings.warn(
            f"推荐采样时长 3~4 秒；当前为 {duration_s:.2f} 秒；"
            "窗口过短容易留残影，过长会增加延迟和内存占用",
            RuntimeWarning,
            stacklevel=2,
        )

    started_at = time.perf_counter()
    frames, info = read_sampled_frames(
        video_path,
        start_time_s=start_time_s,
        duration_s=duration_s,
        frame_step=frame_step,
    )

    if info.frame_count < 3:
        warnings.warn(
            f"仅采样到 {info.frame_count} 帧，时域中值去车效果可能不稳定；"
            "建议使用 3~4 秒窗口（低时延至少 1.5~2 秒）",
            RuntimeWarning,
            stacklevel=2,
        )

    if align == "auto":
        do_align = estimate_jitter_px(frames) >= _ALIGN_AUTO_JITTER_MIN_PX
    else:
        do_align = bool(align)
    processed_frames: Sequence[np.ndarray] = align_frames(frames) if do_align else frames
    image = temporal_median(
        processed_frames,
        max_working_memory_mb=max_working_memory_mb,
    )
    motion_ratio = _compute_motion_ratio(processed_frames)

    return RemovalResult(
        image=image,
        sampling=info,
        motion_ratio=motion_ratio,
        elapsed_s=time.perf_counter() - started_at,
        aligned=do_align,
    )


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """保存图像，兼容 Windows 中文路径。

    OpenCV 的 imwrite 在部分 Windows 版本上无法写入非 ASCII 路径，
    因此这里先用 imencode 编码，再用 Python 文件接口写盘。

    Args:
        path: 输出路径；没有扩展名时自动补 .png。
        image: uint8 图像（BGR 或灰度）。

    Returns:
        实际写入的路径。
    """
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError(f"image 必须是 uint8，当前为 {array.dtype}")
    if array.ndim not in (2, 3):
        raise ValueError(f"image 维度必须为 2 或 3，当前为 {array.ndim}")

    output_path = Path(path)
    if output_path.suffix == "":
        output_path = output_path.with_suffix(".png")
    suffix = output_path.suffix.lower()
    if suffix not in _SUPPORTED_SAVE_SUFFIXES:
        supported = "、".join(sorted(_SUPPORTED_SAVE_SUFFIXES))
        raise ValueError(f"不支持的图片扩展名 {suffix!r}，支持：{supported}")

    encode_suffix = ".jpg" if suffix == ".jpeg" else suffix
    params: list[int] = []
    if encode_suffix == ".jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif encode_suffix == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    ok, buffer = cv2.imencode(encode_suffix, array, params)
    if not ok:
        raise OSError(f"图像编码失败：{output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buffer.tobytes())
    return output_path


__all__ = [
    "DEFAULT_DURATION_S",
    "DEFAULT_FRAME_STEP",
    "DEFAULT_MAX_WORKING_MEMORY_MB",
    "RemovalResult",
    "SamplingInfo",
    "align_frames",
    "estimate_jitter_px",
    "read_sampled_frames",
    "remove_vehicles",
    "save_image",
    "temporal_median",
]
