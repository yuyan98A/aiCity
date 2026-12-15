"""基于 SAM 3 (Promptable Concept Segmentation) 的道路范围与逐条标线识别。

与 Mask2Former (Mapillary Vistas 65类固定词表) 对比，本模块利用 SAM 3 的开放词汇
概念分割能力 + `presence_logits` 存在性门控 + 视觉/文本特征复用：
1. 识别每一个独立的道路范围（物理路幅多边形，自动跨过跨线桥/龙门架并处理车辆遮挡）；
2. 识别并拟合每条道路内部的所有可见标线段，并直接用语义提示词分离宽导流带（鱼骨带/三角分流区）；
3. 输出与 ``m2f_road_lines`` 完全一致的数据结构（``RoadAndLinesResult``），便于同口径对比与下游接入。
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vehicle_removal import (
    align_frames,
    estimate_jitter_px,
    read_sampled_frames,
    temporal_median,
)

from .m2f_road_lines import (
    DEFAULT_M2F_CONFIG,
    DetectedLine,
    FusedSemantics,
    GorePatch,
    M2FRoadLineConfig,
    RoadAndLinesResult,
    RoadRegion,
    _dedup_overlapping_tracks,
    _extract_gore_mask_in_road,
    _fit_smooth_line_segment,
    _horizontal_runs,
    _LineTrack,
    extract_road_regions,
    fuse_multiframe_semantics,
    render_fused_semantics_view,
    render_roads_and_lines_overlay,
)
from .visualization import _draw_texts
from .weather import (
    DEFAULT_WEATHER_CONFIG,
    QualityReport,
    WeatherQualityConfig,
    dehaze_image,
    prepare_image_with_quality_gate,
)

# ---------------------------------------------------------------------------
# 默认模型路径与概念提示词定义
# ---------------------------------------------------------------------------

DEFAULT_SAM3_REPO_ID = "facebook/sam3"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_SAM3_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT / "_temp" / "models" / "facebook-sam3",
    _REPO_ROOT / "models" / "facebook-sam3",
)

# 7 通道顺序：[road, marking, barrier, veg, overhead, vehicle, gore]
# 前 6 个通道与 m2f_road_lines.FusedSemantics 完全对齐，第 7 通道为 SAM 3 原生语义导流带概率。
CH_ROAD = 0
CH_MARKING = 1
CH_BARRIER = 2
CH_VEG = 3
CH_OVERHEAD = 4
CH_VEHICLE = 5
CH_GORE = 6


def resolve_sam3_model_path(model_path: str | Path | None = None) -> str:
    """解析 SAM 3 模型路径：显式传入 > 环境变量 SAM3_MODEL_PATH > 仓库本地缓存 > HF repo id。"""
    if model_path is not None and str(model_path).strip():
        return str(model_path)
    env_path = os.environ.get("SAM3_MODEL_PATH", "").strip()
    if env_path:
        return env_path
    for cand in _LOCAL_SAM3_CANDIDATES:
        if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
            return str(cand)
    return DEFAULT_SAM3_REPO_ID


@dataclass(frozen=True)
class Sam3PromptSpec:
    """单个概念提示词的通道归属与存在性门控参数。"""

    prompt: str
    channel: int
    min_presence: float = 0.25
    weight: float = 1.0


DEFAULT_SAM3_PROMPTS: tuple[Sam3PromptSpec, ...] = (
    Sam3PromptSpec("asphalt road", CH_ROAD, min_presence=0.25, weight=1.0),
    Sam3PromptSpec("road lane line", CH_MARKING, min_presence=0.20, weight=1.0),
    Sam3PromptSpec("white lane marking", CH_MARKING, min_presence=0.20, weight=1.0),
    Sam3PromptSpec("guardrail", CH_BARRIER, min_presence=0.25, weight=1.0),
    Sam3PromptSpec("trees and grass", CH_VEG, min_presence=0.35, weight=1.0),
    Sam3PromptSpec("overpass bridge", CH_OVERHEAD, min_presence=0.70, weight=1.0),
    Sam3PromptSpec("vehicle", CH_VEHICLE, min_presence=0.25, weight=1.0),
    Sam3PromptSpec("chevron road marking", CH_GORE, min_presence=0.30, weight=1.0),
)


@dataclass(frozen=True)
class Sam3RoadLineConfig:
    """SAM 3 道路范围与逐条标线识别参数。"""

    model_path: str | None = None
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"
    prompt_batch_size: int = 1
    prompts: tuple[Sam3PromptSpec, ...] = DEFAULT_SAM3_PROMPTS

    # 输入策略：
    # - "multiframe"：抽 K 帧原图逐帧跑 SAM 3 并按车辆掩码融合（与 M2F 同口径，抗拥堵残影）
    # - "clean_median"：先用 4s 时域中值去车生成单张干净底图，再单次 SAM 3 推理（极限速度）
    input_mode: str = "multiframe"
    duration_s: float = 4.0
    num_frames: int = 4
    median_frame_step: int = 3
    align: bool | str = "auto"

    # 前置画质门控
    weather: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG
    force_dehaze: bool = False
    bypass_weather_reject: bool = False

    # 工作分辨率与通道阈值
    work_width: int = 1280
    road_prob_thresh: float = 0.42
    barrier_prob_thresh: float = 0.35
    veg_prob_thresh: float = 0.42
    overhead_prob_thresh: float = 0.40
    vehicle_prob_thresh: float = 0.30
    vehicle_dilate_px: int = 9
    gore_prob_thresh: float = 0.38

    # 道路范围与标线几何参数
    road_min_area_ratio: float = 0.008
    road_min_height_ratio: float = 0.08
    road_max_overhead_gap_ratio: float = 0.26
    road_island_min_height_ratio: float = 0.12
    road_fit_curvature_reg: float = 2.0
    road_fit_step_jump_px: float = 36.0
    road_horiz_aspect_ratio: float = 2.1

    # 标线提取参数（SAM 3 标线本身极细极锐利，几何导流块回退阈值更克制，优先信任语义导流带）
    marking_strong_thresh: float = 0.38
    marking_weak_thresh: float = 0.20
    gore_min_area_px: int = 1200
    gore_geom_fallback: bool = True
    line_scan_step: int = 2
    line_max_pinhole_gap_px: int = 14
    line_min_points: int = 3
    line_min_arc_px: float = 16.0
    line_min_mean_prob: float = 0.34
    line_quad_min_arc_px: float = 85.0

    # 可选：对已检出道路 ROI 做高分辨率局部标线补检（面向极细远景虚线）
    enable_roi_line_refine: bool = False
    roi_refine_min_road_area_ratio: float = 0.03

    def to_m2f_geom_config(self) -> M2FRoadLineConfig:
        """转换为共享几何模块所需的配置结构。"""
        return M2FRoadLineConfig(
            weather=self.weather,
            force_dehaze=self.force_dehaze,
            bypass_weather_reject=self.bypass_weather_reject,
            duration_s=self.duration_s,
            num_frames=self.num_frames,
            align=self.align,
            work_width=self.work_width,
            road_prob_thresh=self.road_prob_thresh,
            barrier_prob_thresh=self.barrier_prob_thresh,
            veg_prob_thresh=self.veg_prob_thresh,
            overhead_prob_thresh=self.overhead_prob_thresh,
            vehicle_prob_thresh=self.vehicle_prob_thresh,
            vehicle_dilate_px=self.vehicle_dilate_px,
            road_min_area_ratio=self.road_min_area_ratio,
            road_min_height_ratio=self.road_min_height_ratio,
            road_max_overhead_gap_ratio=self.road_max_overhead_gap_ratio,
            road_island_min_height_ratio=self.road_island_min_height_ratio,
            road_fit_curvature_reg=self.road_fit_curvature_reg,
            road_fit_step_jump_px=self.road_fit_step_jump_px,
            road_horiz_aspect_ratio=self.road_horiz_aspect_ratio,
            marking_strong_thresh=self.marking_strong_thresh,
            marking_weak_thresh=self.marking_weak_thresh,
            gore_min_area_px=max(2200, int(self.gore_min_area_px * 1.6)),
            line_scan_step=self.line_scan_step,
            line_max_pinhole_gap_px=self.line_max_pinhole_gap_px,
            line_min_points=self.line_min_points,
            line_min_arc_px=self.line_min_arc_px,
            line_min_mean_prob=self.line_min_mean_prob,
            line_quad_min_arc_px=self.line_quad_min_arc_px,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_SAM3_CONFIG = Sam3RoadLineConfig()


class Sam3SegmenterProtocol(Protocol):
    """便于离线单测注入 mock 分割器的轻量协议。"""

    device: str

    def predict_group_probs(
        self,
        img_bgr: np.ndarray,
        out_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """返回 (probs_7ch, presence_by_prompt)，其中 probs_7ch 形状为 (7, H, W) float32。"""
        ...


@dataclass
class Sam3RoadAndLinesOutput:
    """扩展输出：包含标准 RoadAndLinesResult 及 SAM 3 特有的语义导流图、presence 与显存指标。"""

    result: RoadAndLinesResult
    gore_prob: np.ndarray | None = None
    prompt_presence: dict[str, float] = field(default_factory=dict)
    peak_vram_gb: float = 0.0
    input_mode: str = "multiframe"


# ---------------------------------------------------------------------------
# 模块 1：SAM 3 GPU 单例推理（text_embeds 预计算 + vision_embeds 复用分批解码）
# ---------------------------------------------------------------------------

_SAM3_CACHE: dict[tuple[str, str, str, int, tuple[Sam3PromptSpec, ...]], Sam3Segmenter] = {}


def _repeat_vision_embeds(vision_embeds: Any, batch_size: int) -> Any:
    """将 batch=1 的 Sam3VisionEncoderOutput 沿 batch 维连续复制（避免 stride=0 触发 CUDA 内核异常）。"""
    import torch

    if batch_size == 1:
        return vision_embeds

    def _rep(t: Any) -> Any:
        if isinstance(t, torch.Tensor):
            reps = [batch_size] + [1] * (t.ndim - 1)
            return t.repeat(*reps).contiguous()
        return t

    expanded: dict[str, Any] = {}
    for k, v in vision_embeds.items():
        if isinstance(v, torch.Tensor):
            expanded[k] = _rep(v)
        elif isinstance(v, list):
            expanded[k] = [_rep(x) for x in v]
        elif isinstance(v, tuple):
            expanded[k] = tuple(_rep(x) for x in v)
        else:
            expanded[k] = v
    return type(vision_embeds)(**expanded)


class Sam3Segmenter:
    """基于 Hugging Face `Sam3Model` 的多概念道路/标线分割器。

    核心优化：
    - 模型初始化时一次性编码所有文本提示词并缓存 `text_embeds`；
    - 每帧仅做一次 `get_vision_features()`，再按 `prompt_batch_size` 分批共享 `vision_embeds` 解码；
    - 所有通道严格执行 `presence_logits` 存在性门控，避免无目标概念时 `semantic_seg` 产生假阳性。
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        device: str = "auto",
        dtype: str = "bfloat16",
        prompt_batch_size: int = 1,
        prompts: tuple[Sam3PromptSpec, ...] = DEFAULT_SAM3_PROMPTS,
    ) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.model_path = resolve_sam3_model_path(model_path)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.device == "cpu":
            self._dtype = torch.float32
        elif dtype == "bfloat16":
            self._dtype = torch.bfloat16
        elif dtype == "float16":
            self._dtype = torch.float16
        else:
            self._dtype = torch.float32

        self._torch = torch
        self.prompts = tuple(prompts)
        self.prompt_batch_size = max(1, int(prompt_batch_size))

        self.processor = Sam3Processor.from_pretrained(self.model_path)
        self.model = (
            Sam3Model.from_pretrained(self.model_path, dtype=self._dtype)
            .to(self.device)
            .eval()
        )

        # 为每个提示词预计算独立的文本嵌入（batch=1 时零切片零拷贝，彻底规避跨版本对象构造差异）
        self._prompt_input_ids: list[Any] = []
        self._prompt_attention_masks: list[Any] = []
        self._prompt_text_embeds: list[Any] = []
        with torch.inference_mode():
            for spec in self.prompts:
                ti = self.processor(text=spec.prompt, return_tensors="pt")
                ids = ti["input_ids"].to(self.device)
                mask = ti["attention_mask"].to(self.device)
                t_emb = self.model.get_text_features(
                    input_ids=ids, attention_mask=mask, return_dict=True
                )
                self._prompt_input_ids.append(ids)
                self._prompt_attention_masks.append(mask)
                self._prompt_text_embeds.append(t_emb)

    def predict_group_probs(
        self,
        img_bgr: np.ndarray,
        out_size: tuple[int, int] | None = None,
        *,
        only_channels: set[int] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """预测单帧 BGR 图像的 7 通道归一化概率图，返回 `(probs, presence_dict)`。

        通道顺序：`[road, marking, barrier, veg, overhead, vehicle, gore]`，shape=(7, H, W) float32。
        """
        from PIL import Image
        import torch.nn.functional as F

        h, w = img_bgr.shape[:2]
        target_h, target_w = (h, w) if out_size is None else out_size
        pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        img_inputs = self.processor(images=pil_rgb, return_tensors="pt")
        pixel_values = img_inputs["pixel_values"].to(device=self.device, dtype=self._dtype)

        active_indices = [
            idx
            for idx, spec in enumerate(self.prompts)
            if only_channels is None or spec.channel in only_channels
        ]
        if not active_indices:
            return np.zeros((7, target_h, target_w), dtype=np.float32), {}

        presence_map: dict[str, float] = {}
        with self._torch.inference_mode():
            vision_embeds = self.model.get_vision_features(pixel_values=pixel_values)
            out_probs = self._torch.zeros(
                (7, target_h, target_w), dtype=self._torch.float32, device=self.device
            )

            # 按 prompt_batch_size 分批解码，默认 batch=1 复用缓存的 text_embeds 显存最低且最稳
            for pos in range(0, len(active_indices), self.prompt_batch_size):
                batch_idxs = active_indices[pos : pos + self.prompt_batch_size]
                bsz = len(batch_idxs)
                ve_rep = _repeat_vision_embeds(vision_embeds, bsz)
                if bsz == 1:
                    g_idx = batch_idxs[0]
                    outputs = self.model(
                        vision_embeds=ve_rep,
                        text_embeds=self._prompt_text_embeds[g_idx],
                        attention_mask=self._prompt_attention_masks[g_idx],
                    )
                else:
                    sub_texts = [self.prompts[i].prompt for i in batch_idxs]
                    sub_ti = self.processor(text=sub_texts, return_tensors="pt", padding=True)
                    outputs = self.model(
                        vision_embeds=ve_rep,
                        input_ids=sub_ti["input_ids"].to(self.device),
                        attention_mask=sub_ti["attention_mask"].to(self.device),
                    )

                # outputs.semantic_seg: (B, 1, Hs, Ws), presence_logits: (B, 1)
                sem_sig = outputs.semantic_seg[:, 0].float().sigmoid()  # (B, Hs, Ws)
                pres_vals = outputs.presence_logits.float().sigmoid().reshape(-1)  # (B,)

                # 上采样至目标分辨率，并执行存在性门控
                sem_up = F.interpolate(
                    sem_sig.unsqueeze(1),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

                for local_i, global_i in enumerate(batch_idxs):
                    spec = self.prompts[global_i]
                    pres = float(pres_vals[local_i].item())
                    presence_map[spec.prompt] = pres
                    if pres < spec.min_presence:
                        continue
                    gated = (sem_up[local_i] * (pres * spec.weight)).clamp(0.0, 1.0)
                    # 同通道多提示词取逐像素最大值（如 road lane line 与 white lane marking 互补）
                    out_probs[spec.channel] = self._torch.maximum(out_probs[spec.channel], gated)

            arr = out_probs.cpu().numpy().astype(np.float32)

        return arr, presence_map


def get_default_sam3_segmenter(
    config: Sam3RoadLineConfig = DEFAULT_SAM3_CONFIG,
) -> Sam3Segmenter:
    """获取进程级缓存的 SAM 3 单例。"""
    resolved = resolve_sam3_model_path(config.model_path)
    key = (resolved, config.device, config.dtype, config.prompt_batch_size, config.prompts)
    seg = _SAM3_CACHE.get(key)
    if seg is None:
        seg = Sam3Segmenter(
            model_path=resolved,
            device=config.device,
            dtype=config.dtype,
            prompt_batch_size=config.prompt_batch_size,
            prompts=config.prompts,
        )
        _SAM3_CACHE[key] = seg
    return seg


# ---------------------------------------------------------------------------
# 模块 2：多帧 7 通道融合 + 语义导流带辅助的标线提取
# ---------------------------------------------------------------------------


def fuse_multiframe_sam3_semantics(
    frames_bgr: list[np.ndarray],
    probs7_list: list[np.ndarray],
    *,
    vehicle_prob_thresh: float = 0.30,
    vehicle_dilate_px: int = 9,
    device: str = "cuda",
    elapsed_s: float = 0.0,
) -> tuple[FusedSemantics, np.ndarray]:
    """融合多帧 SAM 3 的 7 通道概率图，返回 `(FusedSemantics, gore_prob)`。"""
    if not frames_bgr or len(frames_bgr) != len(probs7_list):
        raise ValueError("frames_bgr 与 probs7_list 长度必须一致且非空")

    probs6_list = [p[:6] for p in probs7_list]
    fused = fuse_multiframe_semantics(
        frames_bgr,
        probs6_list,
        vehicle_prob_thresh=vehicle_prob_thresh,
        vehicle_dilate_px=vehicle_dilate_px,
        device=device,
        elapsed_s=elapsed_s,
    )

    # 同步按非车帧融合第 7 通道（语义导流带 gore_prob）
    k = len(probs7_list)
    h, w = probs7_list[0].shape[1], probs7_list[0].shape[2]
    ksize = max(1, int(vehicle_dilate_px) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    valid_stack = np.empty((k, h, w), dtype=bool)
    gore_stack = np.empty((k, h, w), dtype=np.float32)
    for t in range(k):
        veh = (probs7_list[t][CH_VEHICLE] >= vehicle_prob_thresh).astype(np.uint8)
        if ksize > 1:
            veh = cv2.dilate(veh, kernel, iterations=1)
        valid_stack[t] = veh == 0
        gore_stack[t] = probs7_list[t][CH_GORE] if probs7_list[t].shape[0] > CH_GORE else 0.0

    valid_f = valid_stack.astype(np.float32)
    denom = np.maximum(valid_f.sum(axis=0), 1.0)
    gore_prob = ((gore_stack * valid_f).sum(axis=0) / denom).astype(np.float32)
    return fused, gore_prob


def _build_semantic_gore_mask(
    gore_prob: np.ndarray | None,
    search_mask: np.ndarray,
    config: Sam3RoadLineConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """利用 SAM 3 的 `chevron road marking` 概率图直接生成干净的语义导流块多边形。"""
    h, w = search_mask.shape
    if gore_prob is None or not np.any(gore_prob >= config.gore_prob_thresh):
        return np.zeros((h, w), dtype=bool), []

    raw = ((gore_prob >= config.gore_prob_thresh) & search_mask).astype(np.uint8) * 255
    if not np.any(raw):
        return np.zeros((h, w), dtype=bool), []

    # 轻度闭运算合并鱼骨带相邻斜纹成一个整体区域（不外扩吞噬邻近正常车道线）
    scale_w = float(w) / 1280.0
    k_close = max(5, int(round(15 * scale_w)) | 1)
    k_open = max(3, int(round(5 * scale_w)) | 1)
    closed = cv2.morphologyEx(
        raw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
    )
    closed = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
    )
    closed = cv2.bitwise_and(closed, (search_mask.astype(np.uint8) * 255))

    min_area = max(150, int(round(config.gore_min_area_px * scale_w * scale_w)))
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    gore_mask = np.zeros((h, w), dtype=bool)
    contours: list[np.ndarray] = []
    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = labels == cid
        gore_mask[comp] = True
        cnts, _ = cv2.findContours(
            (comp.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if cnts:
            biggest = max(cnts, key=cv2.contourArea)
            approx = cv2.approxPolyDP(biggest, 3.0, True).reshape(-1, 2)
            if approx.shape[0] >= 3:
                contours.append(approx)

    return gore_mask, contours


def extract_lines_for_road_sam3(
    road: RoadRegion,
    road_mask_w: np.ndarray,
    road_id_map_w: np.ndarray,
    fused: FusedSemantics,
    gore_prob: np.ndarray | None,
    config: Sam3RoadLineConfig = DEFAULT_SAM3_CONFIG,
) -> tuple[list[DetectedLine], list[GorePatch]]:
    """在单条道路的 2D 范围内结合 SAM 3 语义导流带与中心线追踪提取每段真实标线。"""
    geom_cfg = config.to_m2f_geom_config()
    h_w, w_w = fused.marking_prob.shape
    h_orig, w_orig = fused.clean_bgr.shape[:2]
    sx = float(w_orig) / float(w_w)
    sy = float(h_orig) / float(h_w)

    ys_mask = np.flatnonzero(np.any(road_mask_w, axis=1))
    if ys_mask.size == 0:
        return [], []
    y_top, y_bot = int(ys_mask[0]), int(ys_mask[-1])

    x_left_arr = np.zeros(h_w, dtype=np.float64)
    x_right_arr = np.full(h_w, float(w_w - 1), dtype=np.float64)
    for yy in range(y_top, y_bot + 1):
        xs = np.flatnonzero(road_mask_w[yy])
        if xs.size:
            x_left_arr[yy] = float(xs[0])
            x_right_arr[yy] = float(xs[-1])
        elif yy > y_top:
            x_left_arr[yy] = x_left_arr[yy - 1]
            x_right_arr[yy] = x_right_arr[yy - 1]

    own_u8 = road_mask_w.astype(np.uint8)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3))
    own_dil = cv2.dilate(own_u8, dil_k, iterations=1) > 0
    other_road = (road_id_map_w >= 0) & (road_id_map_w != road.order_index)
    barrier_mask = (fused.barrier_prob >= config.barrier_prob_thresh) | (
        fused.veg_prob >= config.veg_prob_thresh
    )
    search_mask = own_dil & (~other_road) & (~barrier_mask)

    mark_prob = fused.marking_prob
    mark_strong = (mark_prob >= config.marking_strong_thresh) & search_mask

    # 1) 优先用 SAM 3 语义导流带解耦；若语义未检出且开启回退，再检查极宽几何导流块
    sem_gore_mask, sem_gore_cnts = _build_semantic_gore_mask(gore_prob, search_mask, config)
    gore_mask = sem_gore_mask
    gore_cnts_w = list(sem_gore_cnts)
    if (not np.any(gore_mask)) and config.gore_geom_fallback:
        geom_gore_mask, geom_gore_cnts = _extract_gore_mask_in_road(
            mark_strong, x_left_arr, x_right_arr, y_top, y_bot, geom_cfg
        )
        gore_mask = geom_gore_mask
        gore_cnts_w = geom_gore_cnts

    gore_patches: list[GorePatch] = []
    for g_idx, cnt_w in enumerate(gore_cnts_w):
        poly_orig = np.column_stack(
            [np.round(cnt_w[:, 0] * sx), np.round(cnt_w[:, 1] * sy)]
        ).astype(np.int32)
        gore_patches.append(
            GorePatch(
                gore_id=f"{road.road_id}_G{g_idx}",
                road_id=road.road_id,
                polygon=poly_orig,
                area_px=float(cv2.contourArea(poly_orig)),
            )
        )

    # 略微膨胀语义导流带 3px，彻底屏蔽鱼骨带内部的锯齿斜纹残角
    if np.any(gore_mask):
        g_pad = (
            cv2.dilate(
                gore_mask.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                iterations=1,
            )
            > 0
        )
    else:
        g_pad = gore_mask

    thin_strong = mark_strong & (~g_pad)
    thin_prob = np.where(search_mask & (~g_pad), mark_prob, 0.0).astype(np.float32)

    # 2) 自底向上逐行提取真实中心点（与 M2F 相同追踪原则：实事求是，不跨大空档硬拼）
    step = max(1, int(config.line_scan_step))
    max_gap_y = max(step * 2, int(config.line_max_pinhole_gap_px))
    tracks: list[_LineTrack] = []
    next_lid = 0

    for y in range(y_bot, y_top - 1, -step):
        xl = float(x_left_arr[y])
        xr = float(x_right_arr[y])
        rw = max(1.0, xr - xl)

        runs = _horizontal_runs(thin_strong[y], min_len=2)
        strong_dets: list[tuple[float, float, float]] = []
        for s, e in runs:
            probs = thin_prob[y, s : e + 1]
            p_sum = float(probs.sum())
            if p_sum <= 1e-6:
                continue
            xs_idx = np.arange(s, e + 1, dtype=np.float64)
            xc = float((xs_idx * probs).sum() / p_sum)
            p_max = float(probs.max())
            u = (xc - xl) / rw
            strong_dets.append((xc, u, p_max))

        active = [t for t in tracks if (t.pts[-1][0] - y) <= max_gap_y]
        preds = {t.track_id: t.predict(y, xl, rw) for t in active}

        tol_perp = max(6.5, min(14.0, 0.025 * rw))
        pairs: list[tuple[float, int, int]] = []
        for t in active:
            x_pred, u_ref, slope = preds[t.track_id]
            scale = float(np.hypot(1.0, slope))
            for di, (xc, u, _) in enumerate(strong_dets):
                dx_perp = abs(xc - x_pred) / scale
                if dx_perp <= tol_perp and abs(u - u_ref) <= 0.09:
                    pairs.append((dx_perp, t.track_id, di))
        pairs.sort(key=lambda item: item[0])

        matched_tids: set[int] = set()
        matched_dets: set[int] = set()
        for _, tid, di in pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            t = next(tr for tr in active if tr.track_id == tid)
            xc, u, prob = strong_dets[di]
            t.pts.append((y, xc, u, prob))
            matched_tids.add(tid)
            matched_dets.add(di)

        for di, (xc, u, prob) in enumerate(strong_dets):
            if di in matched_dets:
                continue
            too_close = any(
                abs(preds[t.track_id][0] - xc) / float(np.hypot(1.0, preds[t.track_id][2])) < 5.5
                for t in active
            )
            if not too_close:
                tracks.append(_LineTrack(track_id=next_lid, pts=[(y, xc, u, prob)]))
                next_lid += 1

    tracks = _dedup_overlapping_tracks(tracks)

    scale_w = float(w_w) / 1280.0
    min_arc = max(10.0, config.line_min_arc_px * scale_w)
    valid_tracks: list[_LineTrack] = []
    for t in tracks:
        if len(t.pts) < config.line_min_points:
            continue
        ys = [p[0] for p in t.pts]
        xs = [p[1] for p in t.pts]
        arc_len = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        if arc_len < min_arc:
            continue
        mean_p = float(np.mean([p[3] for p in t.pts]))
        if mean_p < config.line_min_mean_prob:
            continue
        valid_tracks.append(t)

    valid_tracks.sort(
        key=lambda t: (float(np.median([p[2] for p in t.pts])), float(min(p[0] for p in t.pts)))
    )

    detected_lines: list[DetectedLine] = []
    for l_idx, t in enumerate(valid_tracks):
        by_y: dict[int, list[tuple[float, float, float]]] = {}
        for py, px, pu, pp in t.pts:
            by_y.setdefault(py, []).append((px, pu, pp))
        ys_obs = np.array(sorted(by_y.keys()), dtype=np.float64)
        xs_obs = np.empty_like(ys_obs)
        us_obs = np.empty_like(ys_obs)
        ws_obs = np.empty_like(ys_obs)
        for i_y, yy in enumerate(ys_obs.astype(int)):
            vals = by_y[int(yy)]
            ps = np.array([v[2] for v in vals], dtype=np.float64)
            p_tot = float(ps.sum())
            xs_obs[i_y] = float(sum(v[0] * v[2] for v in vals) / p_tot)
            us_obs[i_y] = float(sum(v[1] * v[2] for v in vals) / p_tot)
            ws_obs[i_y] = float(ps.max())

        pts_w = _fit_smooth_line_segment(
            xs_obs,
            ys_obs,
            ws_obs,
            quad_min_arc_px=config.line_quad_min_arc_px * scale_w,
        )
        pts_orig = np.column_stack([pts_w[:, 0] * sx, pts_w[:, 1] * sy])
        y_obs_min = float(ys_obs[0])
        y_obs_max = float(ys_obs[-1])
        detected_lines.append(
            DetectedLine(
                line_id=f"{road.road_id}_L{l_idx}",
                road_id=road.road_id,
                order_index=l_idx,
                points=pts_orig,
                observed_y_min=y_obs_min * sy,
                observed_y_max=y_obs_max * sy,
                y_min=y_obs_min * sy,
                y_max=y_obs_max * sy,
                mean_u=float(np.median(us_obs)),
                mean_prob=float(np.mean(ws_obs)),
                observed_points=int(ys_obs.size),
            )
        )

    return detected_lines, gore_patches


# ---------------------------------------------------------------------------
# 模块 3：高层入口（支持 FusedSemantics / 多帧列表 / 视频）
# ---------------------------------------------------------------------------


def _fill_enclosed_divider_barrier(
    fused: FusedSemantics,
    config: Sam3RoadLineConfig,
) -> FusedSemantics:
    """补齐两侧护栏所包夹的水泥分流岛/中分带内部阻隔概率。

    SAM 3 的 `guardrail` 仅勾勒护栏线条，对于宽水泥分流岛（如双幅+匝道分流岛）内部水泥面
    既无 `road_prob` 也无 `guardrail`。逐行将“左右两端紧邻护栏、且内部非路面/非车/非桥”的
    空腔视为物理隔离带内部，使 `_split_island_merged_component` 能在岛尖处干净切分主路与匝道。
    """
    h, w = fused.barrier_prob.shape
    bar = fused.barrier_prob >= config.barrier_prob_thresh
    if not np.any(bar):
        return fused

    non_road = (
        (fused.road_prob < 0.25)
        & (fused.vehicle_prob < 0.25)
        & (fused.overhead_prob < 0.25)
        & (fused.persistent_vehicle == 0)
        & (~bar)
    )
    if not np.any(non_road):
        return fused

    filled = fused.barrier_prob.copy()
    pad = max(4, int(round(8.0 * w / 1280.0)))
    for y in range(h):
        if not np.any(bar[y]):
            continue
        runs = _horizontal_runs(non_road[y], min_len=4)
        for s, e in runs:
            l0 = max(0, s - pad)
            r1 = min(w, e + 1 + pad)
            if np.any(bar[y, l0:s]) and np.any(bar[y, e + 1 : r1]):
                filled[y, s : e + 1] = np.maximum(filled[y, s : e + 1], 0.85)

    # 物理互斥保护：若 SAM 3 将高架路本身误判为 overpass bridge，不得覆盖高置信度沥青路面
    overhead_clean = np.where(
        (fused.road_prob >= 0.55) & (fused.road_prob >= fused.overhead_prob),
        0.0,
        fused.overhead_prob,
    ).astype(np.float32)

    return FusedSemantics(
        road_prob=fused.road_prob,
        marking_prob=fused.marking_prob,
        barrier_prob=filled,
        veg_prob=fused.veg_prob,
        overhead_prob=overhead_clean,
        vehicle_prob=fused.vehicle_prob,
        valid_count=fused.valid_count,
        persistent_vehicle=fused.persistent_vehicle,
        clean_bgr=fused.clean_bgr,
        frames_used=fused.frames_used,
        device=fused.device,
        elapsed_s=fused.elapsed_s,
    )


def detect_roads_and_lines_from_sam3_fused(
    fused: FusedSemantics,
    quality: QualityReport,
    *,
    gore_prob: np.ndarray | None = None,
    config: Sam3RoadLineConfig = DEFAULT_SAM3_CONFIG,
    t0: float | None = None,
) -> RoadAndLinesResult:
    """给定融合后的 SAM 3 语义概率图与可选语义导流带图，执行纯几何道路切分与标线提取。"""
    start_t = time.perf_counter() if t0 is None else t0
    h_orig, w_orig = fused.clean_bgr.shape[:2]
    geom_cfg = config.to_m2f_geom_config()

    fused_for_geom = _fill_enclosed_divider_barrier(fused, config)
    roads, road_masks_w, road_id_map_w = extract_road_regions(fused_for_geom, geom_cfg)
    for road, r_mask_w in zip(roads, road_masks_w):
        lines, gores = extract_lines_for_road_sam3(
            road, r_mask_w, road_id_map_w, fused_for_geom, gore_prob, config
        )
        road.lines = lines
        road.gore_patches = gores

    total_lines = sum(len(r.lines) for r in roads)
    total_gores = sum(len(r.gore_patches) for r in roads)
    notes = [
        f"[SAM3] 识别出 {len(roads)} 块独立道路范围、{total_lines} 条标线"
        + (f"、{total_gores} 处导流块" if total_gores else ""),
    ]
    return RoadAndLinesResult(
        width=w_orig,
        height=h_orig,
        status="ok",
        quality=quality,
        roads=roads,
        fused=fused_for_geom,
        elapsed_s=time.perf_counter() - start_t,
        notes=notes,
    )


def _refine_markings_on_road_roi(
    clean_bgr: np.ndarray,
    road_prob: np.ndarray,
    marking_prob: np.ndarray,
    segmenter: Sam3Segmenter,
    config: Sam3RoadLineConfig,
) -> np.ndarray:
    """可选：对检出道路区域做高分辨率裁切重推理，补强极细远景标线。"""
    h_w, w_w = marking_prob.shape
    h_orig, w_orig = clean_bgr.shape[:2]
    road_bin = road_prob >= config.road_prob_thresh
    if float(np.count_nonzero(road_bin)) / float(h_w * w_w) < config.roi_refine_min_road_area_ratio:
        return marking_prob

    ys = np.flatnonzero(np.any(road_bin, axis=1))
    xs = np.flatnonzero(np.any(road_bin, axis=0))
    if ys.size == 0 or xs.size == 0:
        return marking_prob

    # 重点放大道路上半段（中远景极细虚线最易衰减的区域）
    y0_w = int(ys[0])
    y1_w = int(ys[0] + 0.65 * (ys[-1] - ys[0]))
    x0_w, x1_w = int(xs[0]), int(xs[-1])
    if (y1_w - y0_w) < 48 or (x1_w - x0_w) < 96:
        return marking_prob

    sx = float(w_orig) / float(w_w)
    sy = float(h_orig) / float(h_w)
    cx0 = max(0, int(round(x0_w * sx)))
    cx1 = min(w_orig, int(round((x1_w + 1) * sx)))
    cy0 = max(0, int(round(y0_w * sy)))
    cy1 = min(h_orig, int(round((y1_w + 1) * sy)))
    crop = clean_bgr[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return marking_prob

    roi_probs, _ = segmenter.predict_group_probs(
        crop,
        out_size=(y1_w - y0_w + 1, x1_w - x0_w + 1),
        only_channels={CH_MARKING},
    )
    refined = marking_prob.copy()
    patch = refined[y0_w : y1_w + 1, x0_w : x1_w + 1]
    refined[y0_w : y1_w + 1, x0_w : x1_w + 1] = np.maximum(patch, roi_probs[CH_MARKING])
    return refined


def detect_roads_and_lines_sam3_from_frames(
    frames_bgr: list[np.ndarray],
    config: Sam3RoadLineConfig = DEFAULT_SAM3_CONFIG,
    segmenter: Sam3SegmenterProtocol | None = None,
) -> Sam3RoadAndLinesOutput:
    """从单帧或多帧 BGR 图像中用 SAM 3 识别道路范围与逐条标线。"""
    if not frames_bgr:
        raise ValueError("frames_bgr 不能为空")
    t0 = time.perf_counter()
    h_orig, w_orig = frames_bgr[0].shape[:2]

    # 1) 画质门控与雾天去雾
    proc0, qrep = prepare_image_with_quality_gate(
        frames_bgr[0],
        config=config.weather,
        force_dehaze=config.force_dehaze,
    )
    if qrep.should_reject and not config.bypass_weather_reject:
        res = RoadAndLinesResult(
            width=w_orig,
            height=h_orig,
            status="rejected",
            quality=qrep,
            roads=[],
            fused=None,
            elapsed_s=time.perf_counter() - t0,
            notes=[f"画质门控拦截：{qrep.reason}"],
        )
        return Sam3RoadAndLinesOutput(result=res, input_mode=config.input_mode)

    proc_frames = [proc0]
    for f in frames_bgr[1:]:
        if qrep.needs_dehaze or config.force_dehaze:
            proc_frames.append(dehaze_image(f, config.weather))
        else:
            proc_frames.append(f)

    # 2) 多帧轻微抖动对齐
    if len(proc_frames) > 1 and config.align:
        do_align = config.align is True or (
            config.align == "auto" and estimate_jitter_px(proc_frames) >= 1.5
        )
        if do_align:
            proc_frames = align_frames(proc_frames)

    # 3) 计算工作分辨率
    if w_orig > config.work_width:
        w_w = int(config.work_width)
        h_w = max(64, int(round(h_orig * w_w / float(w_orig))))
    else:
        w_w, h_w = w_orig, h_orig

    seg = segmenter or get_default_sam3_segmenter(config)

    peak_vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available() and seg.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None  # type: ignore[assignment]

    t_seg = time.perf_counter()
    probs7_list: list[np.ndarray] = []
    pres_agg: dict[str, list[float]] = {}
    for f in proc_frames:
        p7, pres = seg.predict_group_probs(f, out_size=(h_w, w_w))
        probs7_list.append(p7)
        for k_p, v_p in pres.items():
            pres_agg.setdefault(k_p, []).append(v_p)
    dt_seg = time.perf_counter() - t_seg

    fused, gore_prob = fuse_multiframe_sam3_semantics(
        proc_frames,
        probs7_list,
        vehicle_prob_thresh=config.vehicle_prob_thresh,
        vehicle_dilate_px=config.vehicle_dilate_px,
        device=seg.device,
        elapsed_s=dt_seg,
    )

    # 可选：对远景道路 ROI 做高分辨率标线补检
    if config.enable_roi_line_refine and isinstance(seg, Sam3Segmenter):
        t_roi = time.perf_counter()
        fused.marking_prob = _refine_markings_on_road_roi(
            fused.clean_bgr, fused.road_prob, fused.marking_prob, seg, config
        )
        fused.elapsed_s += time.perf_counter() - t_roi

    if torch is not None and torch.cuda.is_available() and seg.device.startswith("cuda"):
        peak_vram_gb = float(torch.cuda.max_memory_allocated()) / 1e9

    res = detect_roads_and_lines_from_sam3_fused(
        fused, qrep, gore_prob=gore_prob, config=config, t0=t0
    )
    prompt_presence = {k_p: round(float(np.mean(vs)), 3) for k_p, vs in pres_agg.items()}
    return Sam3RoadAndLinesOutput(
        result=res,
        gore_prob=gore_prob,
        prompt_presence=prompt_presence,
        peak_vram_gb=round(peak_vram_gb, 2),
        input_mode=config.input_mode,
    )


def detect_roads_and_lines_sam3_from_video(
    video_path: str | Path,
    start_s: float = 0.0,
    config: Sam3RoadLineConfig = DEFAULT_SAM3_CONFIG,
    segmenter: Sam3SegmenterProtocol | None = None,
) -> Sam3RoadAndLinesOutput:
    """从视频指定时间点抽帧并运行 SAM 3 道路范围与标线识别。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()

    if config.input_mode == "clean_median":
        # 先做 4s 时域中值去车，再单帧跑 SAM 3（极速模式）
        raw_frames, _ = read_sampled_frames(
            str(video_path),
            start_time_s=start_s,
            duration_s=config.duration_s,
            frame_step=max(1, int(config.median_frame_step)),
        )
        if not raw_frames:
            raise RuntimeError(f"视频 {video_path} 在 t={start_s}s 处未能读取到帧")
        if len(raw_frames) > 1 and config.align:
            do_align = config.align is True or (
                config.align == "auto" and estimate_jitter_px(raw_frames) >= 1.5
            )
            if do_align:
                raw_frames = align_frames(raw_frames)
        clean_frame = temporal_median(raw_frames)
        return detect_roads_and_lines_sam3_from_frames(
            [clean_frame], config=config, segmenter=segmenter
        )

    # 默认 multiframe 模式：与 Mask2Former 完全同口径抽取 K 帧原图
    k = max(1, int(config.num_frames))
    total_frames = max(1, int(round(config.duration_s * fps)))
    frame_step = max(1, total_frames // max(1, k))
    frames, _ = read_sampled_frames(
        str(video_path),
        start_time_s=start_s,
        duration_s=config.duration_s,
        frame_step=frame_step,
    )
    if not frames:
        raise RuntimeError(f"视频 {video_path} 在 t={start_s}s 处未能读取到帧")
    if len(frames) > k:
        idxs = np.linspace(0, len(frames) - 1, k).round().astype(int).tolist()
        frames = [frames[i] for i in idxs]
    return detect_roads_and_lines_sam3_from_frames(
        frames, config=config, segmenter=segmenter
    )


# ---------------------------------------------------------------------------
# 模块 4：SAM 3 语义视图与 M2F vs SAM 3 对比渲染
# ---------------------------------------------------------------------------


def render_sam3_semantics_view(output: Sam3RoadAndLinesOutput) -> np.ndarray:
    """渲染 SAM 3 融合语义底图（在标准 6 通道基础上高亮品红语义导流带）。"""
    vis = render_fused_semantics_view(output.result)
    if output.gore_prob is not None and output.result.fused is not None:
        h, w = output.result.height, output.result.width
        gp = (
            output.gore_prob
            if output.gore_prob.shape[:2] == (h, w)
            else cv2.resize(output.gore_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        )
        vis[gp >= 0.38] = (230, 50, 245)
    return vis


def render_sam3_three_panel(
    output: Sam3RoadAndLinesOutput,
    title: str = "",
    tile_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """生成 SAM 3 三联对比图：[融合底图] | [SAM 3 融合语义] | [SAM 3 最终道路+标线]。"""
    res = output.result
    tw, th = tile_size
    base = (
        res.fused.clean_bgr
        if res.fused is not None
        else np.zeros((res.height, res.width, 3), dtype=np.uint8)
    )
    sem_vis = render_sam3_semantics_view(output)
    res_vis = render_roads_and_lines_overlay(res, base_bgr=base)

    def _tile(img: np.ndarray, text: str) -> np.ndarray:
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        bar_h = 34
        panel = np.zeros((th + bar_h, tw, 3), dtype=np.uint8)
        panel[:bar_h] = (24, 28, 36)
        panel[bar_h:] = resized
        return _draw_texts(
            panel,
            [{"text": text, "x": 10, "y": 6, "size": 16, "color": (245, 248, 255)}],
        )

    n_roads = len(res.roads)
    n_segs = sum(len(r.lines) for r in res.roads)
    n_gores = sum(len(r.gore_patches) for r in res.roads)
    frames_used = res.fused.frames_used if res.fused is not None else 0
    sam_s = res.fused.elapsed_s if res.fused is not None else 0.0

    t1 = _tile(base, f"{title} | {output.input_mode} ({frames_used}帧)")
    t2 = _tile(
        sem_vis,
        f"SAM 3 融合语义 (GPU {sam_s:.2f}s, {output.peak_vram_gb:.1f}GB) 蓝路/黄线/品红导流/橙护栏",
    )
    t3 = _tile(
        res_vis,
        f"SAM 3 结果: {n_roads}块道路 + {n_segs}段标线"
        + (f" + {n_gores}导流块" if n_gores else "")
        + f" ({res.elapsed_s:.2f}s)",
    )
    return np.hstack([t1, t2, t3])


def render_m2f_vs_sam3_panel(
    sam3_output: Sam3RoadAndLinesOutput,
    m2f_result_bgr: np.ndarray | None,
    *,
    title: str = "",
    m2f_summary_text: str = "",
    tile_size: tuple[int, int] = (560, 315),
) -> np.ndarray:
    """生成四联 A/B 验收对比图：[原底图] | [Mask2Former 结果] | [SAM 3 融合语义] | [SAM 3 结果]。"""
    res = sam3_output.result
    tw, th = tile_size
    base = (
        res.fused.clean_bgr
        if res.fused is not None
        else np.zeros((res.height, res.width, 3), dtype=np.uint8)
    )
    sem_vis = render_sam3_semantics_view(sam3_output)
    sam_vis = render_roads_and_lines_overlay(res, base_bgr=base)
    m2f_vis = m2f_result_bgr if m2f_result_bgr is not None else base

    def _tile(img: np.ndarray, text: str) -> np.ndarray:
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        bar_h = 34
        panel = np.zeros((th + bar_h, tw, 3), dtype=np.uint8)
        panel[:bar_h] = (24, 28, 36)
        panel[bar_h:] = resized
        return _draw_texts(
            panel,
            [{"text": text, "x": 8, "y": 7, "size": 15, "color": (245, 248, 255)}],
        )

    n_roads = len(res.roads)
    n_segs = sum(len(r.lines) for r in res.roads)
    n_gores = sum(len(r.gore_patches) for r in res.roads)
    sam_s = res.fused.elapsed_s if res.fused is not None else 0.0

    t1 = _tile(base, f"{title} | 底图")
    t2 = _tile(m2f_vis, m2f_summary_text or "Mask2Former 基线结果")
    t3 = _tile(sem_vis, f"SAM 3 融合语义 (GPU {sam_s:.2f}s)")
    t4 = _tile(
        sam_vis,
        f"SAM 3: {n_roads}道路 / {n_segs}标线"
        + (f" / {n_gores}导流" if n_gores else "")
        + f" ({res.elapsed_s:.2f}s)",
    )
    return np.hstack([t1, t2, t3, t4])


__all__ = [
    "CH_BARRIER",
    "CH_GORE",
    "CH_MARKING",
    "CH_OVERHEAD",
    "CH_ROAD",
    "CH_VEG",
    "CH_VEHICLE",
    "DEFAULT_SAM3_CONFIG",
    "DEFAULT_SAM3_PROMPTS",
    "DEFAULT_SAM3_REPO_ID",
    "Sam3PromptSpec",
    "Sam3RoadAndLinesOutput",
    "Sam3RoadLineConfig",
    "Sam3Segmenter",
    "Sam3SegmenterProtocol",
    "detect_roads_and_lines_from_sam3_fused",
    "detect_roads_and_lines_sam3_from_frames",
    "detect_roads_and_lines_sam3_from_video",
    "extract_lines_for_road_sam3",
    "fuse_multiframe_sam3_semantics",
    "get_default_sam3_segmenter",
    "render_m2f_vs_sam3_panel",
    "render_sam3_semantics_view",
    "render_sam3_three_panel",
    "resolve_sam3_model_path",
]
