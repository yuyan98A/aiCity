"""基于前景车辆掩码的时域中值去车模块（Stage 1）。

针对拥堵/缓行路段普通时域中值受限于“>50% 帧露出裸路面”的问题：
1. 对采样帧运行轻量 YOLO11n ONNX 车辆检测，得到每帧车辆框并适度外扩以覆盖车影；
2. 逐像素仅在“未被车辆掩码覆盖”的帧集合上求精确中值（uint8 哨兵 255 排序法，
   无需 float64 nanmedian，1080p×16 帧耗时 < 60ms）；
3. 若某像素在窗口内 100% 被滞留车遮挡，将其显式记录在 ``occluded_mask`` 中，
   供下游语义分割与轨迹精化感知“该处仍被静态车体遮挡”，避免误将车顶当作路面标线。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .temporal_median import (
    DEFAULT_DURATION_S,
    DEFAULT_MAX_WORKING_MEMORY_MB,
    SamplingInfo,
    _as_frame_stack,
    align_frames,
    estimate_jitter_px,
    read_sampled_frames,
)

# COCO 机动车类别：car(2), motorcycle(3), bus(5), truck(7)
DEFAULT_VEHICLE_CLASS_IDS: frozenset[int] = frozenset({2, 3, 5, 7})
DEFAULT_YOLO_REPO_ID = "webnn/yolo11n"
DEFAULT_YOLO_FILENAME = "onnx/yolo11n.onnx"


@dataclass(frozen=True)
class VehicleDetection:
    """单个车辆检测框（原图坐标）。"""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class MaskedRemovalResult:
    """前景掩码去车处理结果。"""

    image: np.ndarray
    """去车后的 BGR/灰度 uint8 图像。"""

    occluded_mask: np.ndarray
    """(H, W) uint8 掩码：255 表示窗口内 100% 被车辆遮挡（无有效裸路面像素）。"""

    valid_count: np.ndarray
    """(H, W) uint16 计数：每个像素有多少帧未被车辆遮挡。"""

    occluded_ratio: float
    """全图 100% 被车辆持续遮挡的像素占比。"""

    total_detections: int
    """窗口所有采样帧检出的车辆框总数。"""

    sampling: SamplingInfo
    """抽帧元信息。"""

    elapsed_s: float
    """读帧、稳像、车辆检测与掩码中值的总耗时（秒）。"""

    aligned: bool
    """是否触发了自动防抖稳像。"""

    first_frame_detections: tuple[VehicleDetection, ...] = ()
    """首帧检出的车辆框，便于分步可视化展示。"""


def resolve_yolo_onnx_path(
    model_path: str | Path | None = None,
    *,
    repo_id: str = DEFAULT_YOLO_REPO_ID,
    filename: str = DEFAULT_YOLO_FILENAME,
) -> Path:
    """解析本地 YOLO ONNX 路径；未指定时通过 huggingface_hub 自动下载缓存。"""
    if model_path is not None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YOLO ONNX 模型文件不存在：{path}")
        return path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "未安装 huggingface_hub，无法自动下载 YOLO11n ONNX；"
            "请安装 huggingface_hub 或通过 model_path 指定本地 .onnx 文件"
        ) from exc

    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(downloaded)


class YoloOnnxVehicleDetector:
    """基于 ONNX Runtime 的轻量 YOLO11n 车辆检测器（支持 CPU / CUDA / DirectML）。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        conf_threshold: float = 0.16,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        vehicle_class_ids: frozenset[int] = DEFAULT_VEHICLE_CLASS_IDS,
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "需要 onnxruntime 才能运行 YOLO11n ONNX 车辆检测，请执行 pip install onnxruntime"
            ) from exc

        resolved = resolve_yolo_onnx_path(model_path)
        self.model_path = resolved
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self.vehicle_class_ids = np.asarray(sorted(vehicle_class_ids), dtype=np.int64)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if providers is None:
            available = set(ort.get_available_providers())
            chosen: list[str] = []
            for candidate in (
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ):
                if candidate in available:
                    chosen.append(candidate)
            if not chosen:
                chosen = ["CPUExecutionProvider"]
        else:
            chosen = list(providers)

        self.session = ort.InferenceSession(
            str(resolved),
            sess_options=sess_options,
            providers=chosen,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.providers = list(self.session.get_providers())

    def detect(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
        """检测单帧 BGR 图像中的全部机动车。"""
        h0, w0 = frame_bgr.shape[:2]
        inp = self.input_size
        scale = min(inp / float(w0), inp / float(h0))
        nw = int(round(w0 * scale))
        nh = int(round(h0 * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((inp, inp, 3), 114, dtype=np.uint8)
        pad_x = (inp - nw) // 2
        pad_y = (inp - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])

        raw_out = self.session.run(None, {self.input_name: blob})[0]
        preds = raw_out[0].T  # (8400, 4 + num_classes)
        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(cls_ids.shape[0]), cls_ids]
        keep = (confs >= self.conf_threshold) & np.isin(cls_ids, self.vehicle_class_ids)
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5 - pad_x) / scale
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5 - pad_y) / scale
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5 - pad_x) / scale
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5 - pad_y) / scale
        x1 = np.clip(x1, 0.0, float(w0 - 1))
        y1 = np.clip(y1, 0.0, float(h0 - 1))
        x2 = np.clip(x2, 0.0, float(w0 - 1))
        y2 = np.clip(y2, 0.0, float(h0 - 1))

        nms_boxes = [
            [float(a), float(b), float(c - a), float(d - b)]
            for a, b, c, d in zip(x1, y1, x2, y2)
        ]
        keep_indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confs.astype(float).tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )
        if len(keep_indices) == 0:
            return []

        results: list[VehicleDetection] = []
        for idx in np.asarray(keep_indices).reshape(-1):
            i = int(idx)
            results.append(
                VehicleDetection(
                    x1=float(x1[i]),
                    y1=float(y1[i]),
                    x2=float(x2[i]),
                    y2=float(y2[i]),
                    confidence=float(confs[i]),
                    class_id=int(cls_ids[i]),
                )
            )
        return results

    def __call__(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
        return self.detect(frame_bgr)


_CACHED_YOLO_DETECTOR: YoloOnnxVehicleDetector | None = None


def get_default_yolo_detector() -> YoloOnnxVehicleDetector:
    """获取进程级缓存的默认 YOLO11n 检测器，避免重复加载 ONNX 会话。"""
    global _CACHED_YOLO_DETECTOR
    if _CACHED_YOLO_DETECTOR is None:
        _CACHED_YOLO_DETECTOR = YoloOnnxVehicleDetector()
    return _CACHED_YOLO_DETECTOR


def detections_to_foreground_mask(
    image_shape: tuple[int, int],
    detections: Sequence[VehicleDetection],
    *,
    pad_px: int = 4,
    pad_ratio: float = 0.04,
) -> np.ndarray:
    """把车辆检测框栅格化为 (H, W) uint8 前景掩码（255=车体及周边阴影）。"""
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for det in detections:
        px = max(int(pad_px), int(round(det.width * pad_ratio)))
        py = max(int(pad_px), int(round(det.height * pad_ratio)))
        # 底部阴影常略微向下外延，略增加下边界 padding
        x1 = max(0, int(math.floor(det.x1)) - px)
        y1 = max(0, int(math.floor(det.y1)) - py)
        x2 = min(width, int(math.ceil(det.x2)) + px)
        y2 = min(height, int(math.ceil(det.y2)) + int(round(py * 1.25)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    return mask


def masked_temporal_median(
    frames: Sequence[np.ndarray] | np.ndarray,
    foreground_masks: Sequence[np.ndarray] | np.ndarray,
    *,
    max_working_memory_mb: float = DEFAULT_MAX_WORKING_MEMORY_MB,
    tile_height: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """仅对非前景像素求逐像素精确时域中值。

    采用 uint8 哨兵 255 排序法：因任意合法 uint8 像素值均 <= 255，
    将被掩码屏蔽的像素临时赋为 255 后沿时间轴排序，前 ``valid_count`` 个元素
    严格等于全部有效背景像素的升序排列，速度较 float64 ``nanmedian`` 快一个数量级。

    Returns:
        ``(clean_image, occluded_mask, valid_count)``：
        - ``clean_image``: (H, W[, C]) uint8 去车图；100% 被遮挡像素用原始全帧中值回退填充。
        - ``occluded_mask``: (H, W) uint8，255 表示该像素所有采样帧都被前景覆盖。
        - ``valid_count``: (H, W) uint16，每个像素有效非车帧数。
    """
    stack = _as_frame_stack(frames)
    mask_stack = np.asarray(foreground_masks)
    if mask_stack.ndim != 3:
        raise ValueError(f"foreground_masks 维度应为 (N, H, W)，当前为 {mask_stack.shape}")

    frame_count, height, width = stack.shape[:3]
    if mask_stack.shape != (frame_count, height, width):
        raise ValueError(
            f"foreground_masks 尺寸 {mask_stack.shape} 与 frames {(frame_count, height, width)} 不一致"
        )

    is_color = stack.ndim == 4
    channels = stack.shape[3] if is_color else 1
    valid_all = mask_stack == 0  # (N, H, W) bool

    if tile_height is not None:
        block_height = max(1, min(int(tile_height), height))
    else:
        # 每行排序缓冲约 2 * N * W * C 字节（uint8 + 索引开销）
        bytes_per_row = max(1, 4 * frame_count * width * channels)
        block_height = max(16, int(max_working_memory_mb * 1024 * 1024 / bytes_per_row))
        block_height = min(block_height, height)

    result = np.empty(stack.shape[1:], dtype=np.uint8)
    occluded_mask = np.zeros((height, width), dtype=np.uint8)
    valid_count_map = np.zeros((height, width), dtype=np.uint16)

    for y0 in range(0, height, block_height):
        y1 = min(height, y0 + block_height)
        valid_tile = valid_all[:, y0:y1, :]  # (N, th, W)
        cnt = np.sum(valid_tile, axis=0, dtype=np.int32)  # (th, W)
        valid_count_map[y0:y1] = cnt.astype(np.uint16)

        vals = stack[:, y0:y1].copy()
        if is_color:
            vals[~valid_tile] = 255
        else:
            vals[~valid_tile] = 255
        vals.sort(axis=0)

        safe_cnt = np.maximum(cnt, 1)
        lo_idx = (safe_cnt - 1) // 2
        hi_idx = safe_cnt // 2

        if is_color:
            lo_idx_e = lo_idx[None, :, :, None]
            hi_idx_e = hi_idx[None, :, :, None]
        else:
            lo_idx_e = lo_idx[None, :, :]
            hi_idx_e = hi_idx[None, :, :]

        lo_val = np.take_along_axis(vals, lo_idx_e, axis=0)[0].astype(np.uint16)
        hi_val = np.take_along_axis(vals, hi_idx_e, axis=0)[0].astype(np.uint16)
        tile_med = ((lo_val + hi_val + 1) // 2).astype(np.uint8)

        zero_mask = cnt == 0
        if np.any(zero_mask):
            occluded_mask[y0:y1][zero_mask] = 255
            # 100% 被遮挡的像素回退到原始帧堆栈中值，保证图像观感完整
            raw_tile = stack[:, y0:y1]
            if is_color:
                fallback = np.median(raw_tile[:, zero_mask], axis=0)
                tile_med[zero_mask] = np.clip(np.rint(fallback), 0, 255).astype(np.uint8)
            else:
                fallback = np.median(raw_tile[:, zero_mask], axis=0)
                tile_med[zero_mask] = np.clip(np.rint(fallback), 0, 255).astype(np.uint8)

        result[y0:y1] = tile_med

    return result, occluded_mask, valid_count_map


def remove_vehicles_masked(
    video_path: str | Path,
    *,
    start_time_s: float = 0.0,
    duration_s: float = DEFAULT_DURATION_S,
    frame_step: int = 6,
    max_frames: int = 18,
    detector: Callable[[np.ndarray], list[VehicleDetection]] | None = None,
    align: bool | str = "auto",
    pad_px: int = 4,
    pad_ratio: float = 0.04,
    max_working_memory_mb: float = DEFAULT_MAX_WORKING_MEMORY_MB,
) -> MaskedRemovalResult:
    """从视频窗口抽帧，结合 YOLO 车辆前景掩码执行掩码时域中值去车。"""
    started = time.perf_counter()

    # 若窗口较长，自动调大步长将推理帧数控制在 max_frames 以内，保住 5 秒冷启动时效
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"无法打开视频：{path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    cap.release()

    planned_span = max(1, int(round(duration_s * fps)))
    effective_step = max(
        int(frame_step),
        int(math.ceil(planned_span / float(max(3, int(max_frames))))),
    )

    frames, sampling = read_sampled_frames(
        path,
        start_time_s=start_time_s,
        duration_s=duration_s,
        frame_step=effective_step,
    )

    aligned = False
    if align == "auto":
        if len(frames) >= 2 and estimate_jitter_px(frames) >= 0.70:
            frames = align_frames(frames)
            aligned = True
    elif align:
        frames = align_frames(frames)
        aligned = True

    det_fn = detector if detector is not None else get_default_yolo_detector()
    height, width = frames[0].shape[:2]
    fg_masks: list[np.ndarray] = []
    total_dets = 0
    first_dets: tuple[VehicleDetection, ...] = ()
    for idx, frame in enumerate(frames):
        dets = det_fn(frame)
        if idx == 0:
            first_dets = tuple(dets)
        total_dets += len(dets)
        fg_masks.append(
            detections_to_foreground_mask(
                (height, width), dets, pad_px=pad_px, pad_ratio=pad_ratio
            )
        )

    clean_img, occluded_mask, valid_count = masked_temporal_median(
        frames,
        np.stack(fg_masks, axis=0),
        max_working_memory_mb=max_working_memory_mb,
    )
    occluded_ratio = float(np.count_nonzero(occluded_mask)) / float(max(1, height * width))
    return MaskedRemovalResult(
        image=clean_img,
        occluded_mask=occluded_mask,
        valid_count=valid_count,
        occluded_ratio=occluded_ratio,
        total_detections=total_dets,
        sampling=sampling,
        elapsed_s=time.perf_counter() - started,
        aligned=aligned,
        first_frame_detections=first_dets,
    )


__all__ = [
    "DEFAULT_VEHICLE_CLASS_IDS",
    "DEFAULT_YOLO_FILENAME",
    "DEFAULT_YOLO_REPO_ID",
    "MaskedRemovalResult",
    "VehicleDetection",
    "YoloOnnxVehicleDetector",
    "detections_to_foreground_mask",
    "get_default_yolo_detector",
    "masked_temporal_median",
    "remove_vehicles_masked",
    "resolve_yolo_onnx_path",
]
