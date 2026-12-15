"""Stage 1 轻量语义分割与标线/导流线解耦模块。

基于 Cityscapes 预训练的 SegFormer ONNX（默认 SegFormer-B2 量化版，可选 B0）
对去车（及去雾增强）后的路面图执行单次推理，输出：
- ``road_mask``：可行驶沥青路面；
- ``barrier_mask``：绿化带、树冠、护栏、墙体、桥梁、天空等硬阻断掩码（绝不被闭运算跨越）；
- ``vehicle_mask``：残余滞留车辆掩码；
- ``gore_mask``：鱼骨导流线/斑马线密集斜纹区域（与普通车道实线解耦，防止导流线误判为外边界）；
- ``marking_mask``：剔除导流线与持续遮挡区后的干净白/黄车道标线掩码。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Cityscapes 19 类语义索引
CS_ROAD = 0
CS_SIDEWALK = 1
CS_BUILDING = 2
CS_WALL = 3
CS_FENCE = 4
CS_POLE = 5
CS_TRAFFIC_LIGHT = 6
CS_TRAFFIC_SIGN = 7
CS_VEGETATION = 8
CS_TERRAIN = 9
CS_SKY = 10
CS_PERSON = 11
CS_RIDER = 12
CS_VEHICLE_IDS = (13, 14, 15, 16, 17, 18)
CS_BARRIER_IDS = (
    CS_SIDEWALK,
    CS_BUILDING,
    CS_WALL,
    CS_FENCE,
    CS_POLE,
    CS_TRAFFIC_LIGHT,
    CS_TRAFFIC_SIGN,
    CS_VEGETATION,
    CS_TERRAIN,
    CS_SKY,
)

SEGFORMER_VARIANTS: dict[str, tuple[str, str]] = {
    "b2_quantized": (
        "Xenova/segformer-b2-finetuned-cityscapes-1024-1024",
        "onnx/model_quantized.onnx",
    ),
    "b0": (
        "Xenova/segformer-b0-finetuned-cityscapes-640-1280",
        "onnx/model.onnx",
    ),
    "b0_quantized": (
        "Xenova/segformer-b0-finetuned-cityscapes-640-1280",
        "onnx/model_quantized.onnx",
    ),
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class SemanticMap:
    """Stage 1 语义分割与标线解耦产物。"""

    class_map: np.ndarray
    """(H, W) uint8 Cityscapes 类别索引图。"""

    road_prob: np.ndarray
    """(H, W) float32 沥青路面概率图。"""

    barrier_prob: np.ndarray
    """(H, W) float32 非路面硬阻断概率图（植被/护栏/墙体/天空/桥梁）。"""

    road_mask: np.ndarray
    """(H, W) uint8 干净路面掩码（严格剔除绿化带与硬阻断）。"""

    barrier_mask: np.ndarray
    """(H, W) uint8 硬阻断掩码。"""

    vehicle_mask: np.ndarray
    """(H, W) uint8 语义模型检出的残余静止/滞留车辆掩码。"""

    drivable_mask: np.ndarray
    """(H, W) uint8 可行驶走廊掩码（在路幅内部桥接滞留车洞，但绝不跨越 barrier_mask）。"""

    gore_mask: np.ndarray
    """(H, W) uint8 导流线/鱼骨线/斑马线密集条纹区域。"""

    marking_mask: np.ndarray
    """(H, W) uint8 干净白/黄车道标线掩码（已剔除导流线与持续遮挡区）。"""

    white_mask: np.ndarray
    """(H, W) uint8 白色顶帽标线掩码。"""

    yellow_mask: np.ndarray
    """(H, W) uint8 黄色标线掩码。"""

    tophat: np.ndarray
    """(H, W) uint8 分带水平顶帽响应图。"""

    elapsed_s: float
    """语义推理与标线解耦总耗时（秒）。"""

    variant: str
    """所使用的语义模型变体标识。"""


def resolve_segformer_onnx_path(
    model_path: str | Path | None = None,
    *,
    variant: str = "b2_quantized",
) -> Path:
    """解析本地 SegFormer ONNX 路径；未指定时通过 huggingface_hub 自动下载缓存。"""
    if model_path is not None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"SegFormer ONNX 模型文件不存在：{path}")
        return path

    if variant not in SEGFORMER_VARIANTS:
        raise ValueError(
            f"未知 SegFormer 变体：{variant!r}，可选 {sorted(SEGFORMER_VARIANTS)}"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "未安装 huggingface_hub，无法自动下载 SegFormer ONNX；"
            "请安装 huggingface_hub 或通过 model_path 指定本地 .onnx 文件"
        ) from exc

    repo_id, filename = SEGFORMER_VARIANTS[variant]
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def _softmax_channels(logits: np.ndarray) -> np.ndarray:
    """对 (C, H, W) float32 logits 沿通道维做数值稳定 softmax。"""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.maximum(np.sum(exp_v, axis=0, keepdims=True), 1e-8)


class SegFormerOnnxSegmenter:
    """基于 ONNX Runtime 的轻量 SegFormer 道路语义分割器。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        variant: str = "b2_quantized",
        input_size_hw: tuple[int, int] = (512, 896),
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "需要 onnxruntime 才能运行 SegFormer ONNX 语义分割，请执行 pip install onnxruntime"
            ) from exc

        self.variant = variant
        self.model_path = resolve_segformer_onnx_path(model_path, variant=variant)
        self.input_size_hw = (int(input_size_hw[0]), int(input_size_hw[1]))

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
            str(self.model_path),
            sess_options=sess_options,
            providers=chosen,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.providers = list(self.session.get_providers())

    def predict_probs(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """推理单帧 BGR 图像，返回全分辨率 (class_map, road_prob, barrier_prob, vehicle_prob)。"""
        h0, w0 = image_bgr.shape[:2]
        in_h, in_w = self.input_size_hw
        resized = cv2.resize(image_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        blob = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...])

        logits = self.session.run(None, {self.input_name: blob})[0][0]  # (19, h/4, w/4)
        probs = _softmax_channels(logits.astype(np.float32))
        cls_small = np.argmax(logits, axis=0).astype(np.uint8)

        road_p_small = probs[CS_ROAD]
        barrier_p_small = np.sum(probs[list(CS_BARRIER_IDS)], axis=0)
        vehicle_p_small = np.sum(probs[list(CS_VEHICLE_IDS)], axis=0)

        # 双线性上采样概率图，消除 1/4 特征图直接最近邻放大产生的阶梯锯齿
        cls_full = cv2.resize(cls_small, (w0, h0), interpolation=cv2.INTER_NEAREST)
        road_prob = cv2.resize(road_p_small, (w0, h0), interpolation=cv2.INTER_LINEAR)
        barrier_prob = cv2.resize(barrier_p_small, (w0, h0), interpolation=cv2.INTER_LINEAR)
        vehicle_prob = cv2.resize(vehicle_p_small, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return cls_full, road_prob, barrier_prob, vehicle_prob

    def __call__(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.predict_probs(image_bgr)


_CACHED_SEGMENTERS: dict[str, SegFormerOnnxSegmenter] = {}


def get_default_segmenter(variant: str = "b2_quantized") -> SegFormerOnnxSegmenter:
    """获取进程级缓存的默认 SegFormer 分割器。"""
    if variant not in _CACHED_SEGMENTERS:
        _CACHED_SEGMENTERS[variant] = SegFormerOnnxSegmenter(variant=variant)
    return _CACHED_SEGMENTERS[variant]


def _scaled_odd(size: int, width: int, ref_width: int = 1280) -> int:
    scaled = max(3, int(round(size * width / float(max(160, ref_width)))))
    return scaled + 1 if scaled % 2 == 0 else scaled


def _build_tophat_and_yellow(
    image_bgr: np.ndarray,
    road_mask: np.ndarray,
    *,
    tophat_threshold: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在语义路面掩码内做透视分带白顶帽 + 黄线补检。"""
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    splits = (
        int(round(0.22 * height)),
        int(round(0.45 * height)),
        int(round(0.68 * height)),
        height,
    )
    kernels = (
        _scaled_odd(9, width),
        _scaled_odd(17, width),
        _scaled_odd(31, width),
    )

    tophat = np.zeros((height, width), dtype=np.uint8)
    # 极远带（0 ~ splits[0]）同样用最细核做顶帽，覆盖高远景白线
    k_far = cv2.getStructuringElement(cv2.MORPH_RECT, (kernels[0], 1))
    if splits[0] > 0:
        tophat[: splits[0]] = cv2.morphologyEx(gray[: splits[0]], cv2.MORPH_TOPHAT, k_far)

    for idx, k_w in enumerate(kernels):
        y0, y1 = splits[idx], splits[idx + 1]
        if y1 <= y0:
            continue
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
        tophat[y0:y1] = cv2.morphologyEx(gray[y0:y1], cv2.MORPH_TOPHAT, kernel)

    # 结合全局阈值与局部自适应阈值，兼顾明亮沥青与雾天暗沥青
    white_mask = ((tophat >= tophat_threshold) & (road_mask > 0)).astype(np.uint8) * 255
    yellow_mask = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 65)
        & (hsv[:, :, 2] >= 65)
        & (lab[:, :, 2] >= 148)
        & (road_mask > 0)
    ).astype(np.uint8) * 255
    return tophat, white_mask, yellow_mask


def detect_gore_mask(
    raw_marking_mask: np.ndarray,
    road_mask: np.ndarray,
    barrier_mask: np.ndarray | None = None,
) -> np.ndarray:
    """检测鱼骨导流线/斑马线等高频周期性斜纹区域。

    普通车道实线或虚线在局部窗口内沿垂直/水平方向至多出现 1~2 次黑白跳变；
    而鱼骨导流线（如 mix_s2）与分流斑马线（如 9、mix_s1）在远离护栏边缘的路面内部
    呈现密集周期性排布的斜纹/横纹（多个独立白条 + 高局部标线填充密度）。
    """
    height, width = raw_marking_mask.shape[:2]
    # 1) 远离硬阻断边缘（护栏反光/水泥路缘），避免把路边金属护栏误判为导流线
    if barrier_mask is not None and barrier_mask.shape == (height, width):
        margin_k = _scaled_odd(19, width)
        near_barrier = cv2.dilate(
            barrier_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_k, margin_k)),
        )
        inner_road = cv2.bitwise_and(road_mask, cv2.bitwise_not(near_barrier))
    else:
        erode_k = _scaled_odd(13, width)
        inner_road = cv2.erode(
            road_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
        )

    binary = ((raw_marking_mask > 0) & (inner_road > 0)).astype(np.uint8)
    if np.count_nonzero(binary) == 0:
        return np.zeros((height, width), dtype=np.uint8)

    # 2) 先剔除 1~2px 椒盐噪点与上下角 OSD 字幕条，防止制造假周期跳变
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    # 屏蔽典型高速监控角落文字 OSD 区域（顶部 14% 与左下角 8%×38%）
    binary[: int(0.14 * height), :] = 0
    binary[int(0.92 * height) :, : int(0.38 * width)] = 0

    c_num, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_speck = max(12, int(round(12 * (width / 1280.0) ** 2)))
    keep_lut = np.zeros(c_num, dtype=np.uint8)
    if c_num > 1:
        keep_lut[1:] = (c_stats[1:, cv2.CC_STAT_AREA] >= min_speck).astype(np.uint8)
    clean_bin = keep_lut[c_labels]
    if np.count_nonzero(clean_bin) == 0:
        return np.zeros((height, width), dtype=np.uint8)

    # 3) 统计局部 1D 周期上升沿（至少 3 条以上等距白纹）+ 高局部亮像素填充率
    rise_y = np.zeros_like(clean_bin, dtype=np.float32)
    rise_y[1:, :] = ((clean_bin[1:, :] > 0) & (clean_bin[:-1, :] == 0)).astype(np.float32)

    rise_x = np.zeros_like(clean_bin, dtype=np.float32)
    rise_x[:, 1:] = ((clean_bin[:, 1:] > 0) & (clean_bin[:, :-1] == 0)).astype(np.float32)

    win_y = _scaled_odd(59, width)
    win_x = _scaled_odd(69, width)
    thin = _scaled_odd(9, width)

    vert_count = cv2.boxFilter(rise_y, cv2.CV_32F, (1, win_y), normalize=False)
    vert_count = cv2.boxFilter(vert_count, cv2.CV_32F, (thin, 1), normalize=True)

    horiz_count = cv2.boxFilter(rise_x, cv2.CV_32F, (win_x, 1), normalize=False)
    horiz_count = cv2.boxFilter(horiz_count, cv2.CV_32F, (1, thin), normalize=True)

    box_s = _scaled_odd(41, width)
    density = cv2.boxFilter(
        clean_bin.astype(np.float32), cv2.CV_32F, (box_s, box_s), normalize=True
    )

    # 要求既有多条周期纹（>=3.0），又有高局部占空密度（>=0.19），避开单列普通虚线/方格线
    cand = (
        ((vert_count >= 3.0) | (horiz_count >= 3.0))
        & (density >= 0.19)
        & (inner_road > 0)
    ).astype(np.uint8) * 255

    if np.count_nonzero(cand) == 0:
        return cand

    close_k = _scaled_odd(21, width)
    cand = cv2.morphologyEx(
        cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    )
    cand = cv2.bitwise_and(cand, inner_road)

    min_area = max(500, int(0.0008 * height * width))
    min_span = _scaled_odd(32, width)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    gore_lut = np.zeros(count, dtype=np.uint8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        spans = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
        gore_lut[1:] = ((areas >= min_area) & (spans >= min_span)).astype(np.uint8) * 255
    gore_mask = gore_lut[labels]
    return gore_mask


def analyze_scene_semantics(
    image_bgr: np.ndarray,
    *,
    segmenter: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]
    | None = None,
    variant: str = "b2_quantized",
    occluded_mask: np.ndarray | None = None,
    road_prob_threshold: float = 0.42,
    barrier_prob_threshold: float = 0.35,
    tophat_threshold: int = 22,
) -> SemanticMap:
    """运行轻量语义分割并完成路面、硬阻断、导流线与车道标线解耦。"""
    started = time.perf_counter()
    height, width = image_bgr.shape[:2]

    seg_fn = segmenter if segmenter is not None else get_default_segmenter(variant)
    class_map, road_prob, barrier_prob, vehicle_prob = seg_fn(image_bgr)

    # 1) 显式绿色植被强化：保护远景极细中央绿化带不被低分辨率特征图抹平
    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    exg = 2 * g - r - b
    green_guard = (
        (exg >= 24)
        & (g >= r + 6)
        & (g >= b + 6)
        & ((barrier_prob >= 0.12) | (exg >= 36))
    )

    barrier_bool = (barrier_prob >= barrier_prob_threshold) | green_guard
    barrier_mask = barrier_bool.astype(np.uint8) * 255

    # 路面严格扣除硬阻断（绝不做 61×61 方形闭运算跨越绿化带！）
    road_bool = (road_prob >= road_prob_threshold) & (~barrier_bool)
    road_mask = road_bool.astype(np.uint8) * 255

    # 仅做极小核去噪（5~7px），不桥接任何隔离带
    small_k = _scaled_odd(5, width)
    small_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_k, small_k))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, small_el)
    road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(barrier_mask))

    vehicle_bool = (vehicle_prob >= 0.45) & (~barrier_bool)
    vehicle_mask = vehicle_bool.astype(np.uint8) * 255

    # 2) 构建可行驶走廊掩码：在路幅内部允许桥接滞留车辆（如 9.mp4 拥堵车队），
    # 但只吸收与 road_mask 直接相邻且不碰触 barrier_mask 的车体像素
    veh_union = vehicle_mask.copy()
    if occluded_mask is not None and occluded_mask.shape == (height, width):
        veh_union = cv2.bitwise_or(
            veh_union,
            cv2.bitwise_and(occluded_mask, cv2.bitwise_not(barrier_mask)),
        )

    # 只把“紧贴路面且自身不在非路面孤立区”的滞留车并入可行驶走廊
    drivable_cand = cv2.bitwise_or(road_mask, veh_union)
    drivable_cand = cv2.bitwise_and(drivable_cand, cv2.bitwise_not(barrier_mask))
    # 剔除与真实路面零接触的孤立停放车辆块（如服务区远端卡车）
    c_num, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(
        drivable_cand, connectivity=8
    )
    drivable_mask = np.zeros_like(road_mask)
    min_comp_area = int(0.004 * height * width)
    for idx in range(1, c_num):
        if c_stats[idx, cv2.CC_STAT_AREA] < min_comp_area:
            continue
        comp = c_labels == idx
        road_overlap = np.count_nonzero(road_mask[comp])
        if road_overlap >= max(200, int(0.25 * c_stats[idx, cv2.CC_STAT_AREA])):
            drivable_mask[comp] = 255

    # 3) 路面内部标线增强 + 导流线检测与剥离
    tophat, white_mask, yellow_mask = _build_tophat_and_yellow(
        image_bgr, road_mask, tophat_threshold=tophat_threshold
    )
    raw_mark = cv2.bitwise_or(white_mask, yellow_mask)

    # 屏蔽残余滞留车辆像素（防止车顶高光进入标线或导流线）
    if occluded_mask is not None and occluded_mask.shape == (height, width):
        valid_mark_zone = cv2.bitwise_not(cv2.bitwise_or(vehicle_mask, occluded_mask))
    else:
        valid_mark_zone = cv2.bitwise_not(vehicle_mask)
    raw_mark_clean = cv2.bitwise_and(raw_mark, valid_mark_zone)

    gore_mask = detect_gore_mask(raw_mark_clean, road_mask, barrier_mask=barrier_mask)
    # 导流线像素与紧贴护栏/绿化带边缘 5px 内的金属反光从普通车道标线中剔除
    gore_dilated = cv2.dilate(
        gore_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_scaled_odd(7, width), _scaled_odd(7, width))),
    )
    barrier_edge = cv2.dilate(
        barrier_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_scaled_odd(9, width), _scaled_odd(9, width))),
    )
    marking_mask = cv2.bitwise_and(
        raw_mark_clean,
        cv2.bitwise_not(cv2.bitwise_or(gore_dilated, barrier_edge)),
    )

    return SemanticMap(
        class_map=class_map,
        road_prob=road_prob,
        barrier_prob=barrier_prob,
        road_mask=road_mask,
        barrier_mask=barrier_mask,
        vehicle_mask=vehicle_mask,
        drivable_mask=drivable_mask,
        gore_mask=gore_mask,
        marking_mask=marking_mask,
        white_mask=white_mask,
        yellow_mask=yellow_mask,
        tophat=tophat,
        elapsed_s=time.perf_counter() - started,
        variant=variant,
    )


__all__ = [
    "CS_BARRIER_IDS",
    "CS_ROAD",
    "CS_VEHICLE_IDS",
    "SEGFORMER_VARIANTS",
    "SegFormerOnnxSegmenter",
    "SemanticMap",
    "analyze_scene_semantics",
    "detect_gore_mask",
    "get_default_segmenter",
    "resolve_segformer_onnx_path",
]
