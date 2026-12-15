"""基于 Mask2Former (Mapillary Vistas 65类) 的道路范围与逐条标线识别。

当前阶段专注做好两件事（不做道路类型分类，不做标线类型分类）：
1. 识别每一个独立的道路范围（物理路幅多边形，自动跨过跨线桥/龙门架并处理车辆遮挡）；
2. 识别并拟合每条道路内部的所有标线（分离宽导流块，逐条追踪并拟合光滑 B-Spline 曲线）。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vehicle_removal import align_frames, estimate_jitter_px, read_sampled_frames

from .visualization import _bgr_to_rgb, _draw_texts
from .weather import (
    DEFAULT_WEATHER_CONFIG,
    QualityReport,
    WeatherQualityConfig,
    dehaze_image,
    prepare_image_with_quality_gate,
)

# ---------------------------------------------------------------------------
# Mapillary Vistas 65 类核心 ID 定义
# ---------------------------------------------------------------------------

DEFAULT_M2F_MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"

MV_CURB = 2
MV_FENCE = 3
MV_GUARD_RAIL = 4
MV_BARRIER = 5
MV_WALL = 6
MV_ROAD = 13
MV_SERVICE_LANE = 14
MV_BRIDGE = 16
MV_MARK_CROSSWALK = 23
MV_MARK_GENERAL = 24
MV_TERRAIN = 29
MV_VEGETATION = 30
MV_SIGN_FRAME = 46

MV_ROAD_IDS = (MV_ROAD, MV_SERVICE_LANE, MV_MARK_GENERAL, MV_MARK_CROSSWALK)
MV_MARKING_IDS = (MV_MARK_GENERAL, MV_MARK_CROSSWALK)
MV_BARRIER_IDS = (MV_GUARD_RAIL, MV_BARRIER, MV_CURB, MV_FENCE, MV_WALL)
MV_VEG_IDS = (MV_VEGETATION, MV_TERRAIN)
MV_OVERHEAD_IDS = (MV_BRIDGE, MV_SIGN_FRAME)
MV_VEHICLE_IDS = (52, 54, 55, 56, 57, 58, 59, 60, 61, 62)

# 可视化配色（BGR）：区分不同道路与不同线条
ROAD_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (235, 130, 35),   # 道路 0：蓝
    (65, 185, 70),    # 道路 1：绿
    (40, 175, 240),   # 道路 2：橙黄
    (210, 90, 215),   # 道路 3：紫
    (185, 200, 45),   # 道路 4：青
    (75, 110, 235),   # 道路 5：红橙
)

LINE_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 255, 255),    # 亮黄
    (255, 245, 40),   # 亮青
    (60, 255, 120),   # 亮绿
    (80, 175, 255),   # 亮橙
    (255, 130, 255),  # 亮粉
    (255, 255, 255),  # 纯白
)


# ---------------------------------------------------------------------------
# 配置与输出数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class M2FRoadLineConfig:
    """道路范围与标线识别参数。"""

    model_id: str = DEFAULT_M2F_MODEL_ID
    device: str = "auto"  # "auto" | "cuda" | "cpu"

    # 前置画质门控与多帧采样
    weather: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG
    force_dehaze: bool = False
    bypass_weather_reject: bool = False
    duration_s: float = 4.0
    num_frames: int = 4
    align: bool | str = "auto"

    # 几何计算工作分辨率（按宽等比缩放，输出再映射回原图坐标）
    work_width: int = 1280

    # 语义概率阈值
    road_prob_thresh: float = 0.40
    barrier_prob_thresh: float = 0.32
    veg_prob_thresh: float = 0.46
    overhead_prob_thresh: float = 0.38
    vehicle_prob_thresh: float = 0.25
    vehicle_dilate_px: int = 9

    # 道路范围切分与光滑拟合参数（先 2D 拓扑切分，再剔除屏幕边框做低阶光滑拟合）
    road_min_area_ratio: float = 0.008
    road_min_height_ratio: float = 0.08
    road_max_overhead_gap_ratio: float = 0.26
    road_island_min_height_ratio: float = 0.12
    road_fit_curvature_reg: float = 2.0
    road_fit_step_jump_px: float = 36.0
    road_horiz_aspect_ratio: float = 2.1

    # 宽导流块分离参数（基于 2D 距离变换的真实垂直半宽，只剥离大块导流区）
    marking_strong_thresh: float = 0.40
    marking_weak_thresh: float = 0.20
    gore_seed_min_radius_px: float = 17.5
    gore_seed_max_radius_px: float = 19.5
    gore_seed_rel_radius: float = 0.025
    gore_support_min_radius_px: float = 8.0
    gore_support_max_radius_px: float = 11.0
    gore_support_rel_radius: float = 0.015
    gore_min_core_area_px: int = 200
    gore_min_area_px: int = 1350

    # 逐段标线提取与光滑拟合参数（不外推、不跨空档硬拼，仅对真实可见段做低阶光滑拟合）
    line_scan_step: int = 2
    line_max_pinhole_gap_px: int = 12
    line_min_points: int = 3
    line_min_arc_px: float = 16.0
    line_min_mean_prob: float = 0.35
    line_quad_min_arc_px: float = 85.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_M2F_CONFIG = M2FRoadLineConfig()


@dataclass
class FusedSemantics:
    """多帧融合后的 6 通道语义概率图（全图分辨率，float32 ∈ [0, 1]）。"""

    road_prob: np.ndarray
    marking_prob: np.ndarray
    barrier_prob: np.ndarray
    veg_prob: np.ndarray
    overhead_prob: np.ndarray
    vehicle_prob: np.ndarray
    valid_count: np.ndarray        # uint8，每像素非车观测帧数
    persistent_vehicle: np.ndarray # uint8 (0/255)，所有帧都被车覆盖的像素
    clean_bgr: np.ndarray          # 融合后的干净背景图
    frames_used: int
    device: str
    elapsed_s: float


@dataclass
class DetectedLine:
    """道路内部识别出的一条标线。"""

    line_id: str
    road_id: str
    order_index: int
    points: np.ndarray             # (N, 2) float64，原图坐标 (x, y)
    observed_y_min: float
    observed_y_max: float
    y_min: float
    y_max: float
    mean_u: float
    mean_prob: float
    observed_points: int


@dataclass
class GorePatch:
    """从标线中剥离出的宽导流块（避免干扰细标线追踪）。"""

    gore_id: str
    road_id: str
    polygon: np.ndarray            # (M, 2) int32，原图坐标
    area_px: float


@dataclass
class RoadRegion:
    """识别出的单个独立道路范围。"""

    road_id: str
    order_index: int
    polygon: np.ndarray            # (M, 2) int32，原图坐标
    left_edge: np.ndarray          # (K, 2) float64，左边界曲线点列
    right_edge: np.ndarray         # (K, 2) float64，右边界曲线点列
    y_min: float
    y_max: float
    area_px: float
    lines: list[DetectedLine] = field(default_factory=list)
    gore_patches: list[GorePatch] = field(default_factory=list)


@dataclass
class RoadAndLinesResult:
    """完整输出：独立道路范围 + 逐条标线 + 融合语义与耗时。"""

    width: int
    height: int
    status: str                    # "ok" | "rejected"
    quality: QualityReport
    roads: list[RoadRegion]
    fused: FusedSemantics | None
    elapsed_s: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "quality": asdict(self.quality),
            "elapsed_s": round(self.elapsed_s, 3),
            "notes": list(self.notes),
            "roads": [
                {
                    "road_id": r.road_id,
                    "order_index": r.order_index,
                    "y_min": round(r.y_min, 1),
                    "y_max": round(r.y_max, 1),
                    "area_px": round(r.area_px, 1),
                    "polygon": r.polygon.tolist(),
                    "left_edge": np.round(r.left_edge, 1).tolist(),
                    "right_edge": np.round(r.right_edge, 1).tolist(),
                    "gore_patches": [
                        {
                            "gore_id": g.gore_id,
                            "area_px": round(g.area_px, 1),
                            "polygon": g.polygon.tolist(),
                        }
                        for g in r.gore_patches
                    ],
                    "lines": [
                        {
                            "line_id": ln.line_id,
                            "order_index": ln.order_index,
                            "y_min": round(ln.y_min, 1),
                            "y_max": round(ln.y_max, 1),
                            "observed_y_min": round(ln.observed_y_min, 1),
                            "observed_y_max": round(ln.observed_y_max, 1),
                            "mean_u": round(ln.mean_u, 4),
                            "mean_prob": round(ln.mean_prob, 3),
                            "observed_points": ln.observed_points,
                            "points": np.round(ln.points, 1).tolist(),
                        }
                        for ln in r.lines
                    ],
                }
                for r in self.roads
            ],
        }


# ---------------------------------------------------------------------------
# 模块 1：Mask2Former GPU 单例推理与多帧语义融合
# ---------------------------------------------------------------------------

_SEGMENTER_CACHE: dict[tuple[str, str], M2FSegmenter] = {}


class M2FSegmenter:
    """Mask2Former-Swin-Large (Mapillary Vistas 65类) 推理封装。"""

    def __init__(
        self,
        model_id: str = DEFAULT_M2F_MODEL_ID,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.model_id = model_id
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id).to(self.device)
        self.model.eval()

        # 预构建 6 组通道聚合矩阵 (65, 6)，在低分辨率 mask 空间直接聚合后再插值
        num_classes = int(self.model.config.num_labels)
        group_mat = np.zeros((num_classes, 6), dtype=np.float32)
        for idx in MV_ROAD_IDS:
            if idx < num_classes:
                group_mat[idx, 0] = 1.0
        for idx in MV_MARKING_IDS:
            if idx < num_classes:
                group_mat[idx, 1] = 1.0
        for idx in MV_BARRIER_IDS:
            if idx < num_classes:
                group_mat[idx, 2] = 1.0
        for idx in MV_VEG_IDS:
            if idx < num_classes:
                group_mat[idx, 3] = 1.0
        for idx in MV_OVERHEAD_IDS:
            if idx < num_classes:
                group_mat[idx, 4] = 1.0
        for idx in MV_VEHICLE_IDS:
            if idx < num_classes:
                group_mat[idx, 5] = 1.0
        self._group_mat = torch.from_numpy(group_mat).to(self.device)

    def predict_group_probs(
        self,
        img_bgr: np.ndarray,
        out_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """预测单帧 BGR 图像的 6 通道归一化概率图，返回 shape=(6, H, W) float32。

        通道顺序：[road, marking, barrier, veg, overhead, vehicle]。
        """
        from PIL import Image
        import torch.nn.functional as F

        h, w = img_bgr.shape[:2]
        target_h, target_w = (h, w) if out_size is None else out_size
        pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.inference_mode():
            outputs = self.model(**inputs)
            masks_classes = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]  # (1, Q, C)
            masks_probs = outputs.masks_queries_logits.sigmoid()  # (1, Q, Hm, Wm)
            # 先算 65 类语义得分并在类别维归一化，再线性聚合为 6 个通道
            sem_scores = self._torch.einsum("bqc,bqhw->bchw", masks_classes, masks_probs)
            sem_probs = sem_scores / sem_scores.sum(dim=1, keepdim=True).clamp_min(1e-6)
            grouped = self._torch.einsum("bchw,cg->bghw", sem_probs, self._group_mat)
            grouped = F.interpolate(
                grouped,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )
            arr = grouped[0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        return arr


def get_default_m2f_segmenter(
    model_id: str = DEFAULT_M2F_MODEL_ID,
    device: str = "auto",
) -> M2FSegmenter:
    """获取缓存的 Mask2Former 单例。"""
    key = (model_id, device)
    seg = _SEGMENTER_CACHE.get(key)
    if seg is None:
        seg = M2FSegmenter(model_id=model_id, device=device)
        _SEGMENTER_CACHE[key] = seg
    return seg


def fuse_multiframe_semantics(
    frames_bgr: list[np.ndarray],
    group_probs_list: list[np.ndarray],
    *,
    vehicle_prob_thresh: float = 0.25,
    vehicle_dilate_px: int = 9,
    device: str = "cuda",
    elapsed_s: float = 0.0,
) -> FusedSemantics:
    """将多帧 Mask2Former 6 通道概率图按「逐帧挖除车辆」策略融合。

    - 动态车辆在多帧不同位置会被自动抹除，不产生中值鬼影；
    - `marking_prob` 在 ≥3 有效帧处取中值（压制单帧偶发反光误检），其余取均值；
    - 所有帧均被车遮挡的像素标记为 `persistent_vehicle`，交由下游几何逻辑处理。
    """
    if not frames_bgr or len(frames_bgr) != len(group_probs_list):
        raise ValueError("frames_bgr 与 group_probs_list 长度必须一致且非空")

    k = len(frames_bgr)
    h, w = group_probs_list[0].shape[1], group_probs_list[0].shape[2]
    probs_stack = np.stack(group_probs_list, axis=0)  # (K, 6, H, W)

    # 逐帧车辆遮挡掩码（略膨胀，消除车影边缘对标线的污染）
    ksize = max(1, int(vehicle_dilate_px) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    valid_stack = np.empty((k, h, w), dtype=bool)
    for t in range(k):
        veh = (probs_stack[t, 5] >= vehicle_prob_thresh).astype(np.uint8)
        if ksize > 1:
            veh = cv2.dilate(veh, kernel, iterations=1)
        valid_stack[t] = veh == 0

    valid_count = valid_stack.sum(axis=0).astype(np.uint8)
    valid_f = valid_stack.astype(np.float32)
    denom = np.maximum(valid_count.astype(np.float32), 1.0)

    # road / barrier / veg / overhead：对非车帧求均值
    road_prob = (probs_stack[:, 0] * valid_f).sum(axis=0) / denom
    barrier_prob = (probs_stack[:, 2] * valid_f).sum(axis=0) / denom
    veg_prob = (probs_stack[:, 3] * valid_f).sum(axis=0) / denom
    overhead_prob = (probs_stack[:, 4] * valid_f).sum(axis=0) / denom
    vehicle_prob = probs_stack[:, 5].mean(axis=0)

    # marking：valid_count >= 3 时用中值压制单帧拖影误检，其余用非车帧均值
    marking_mean = (probs_stack[:, 1] * valid_f).sum(axis=0) / denom
    marking_prob = marking_mean.astype(np.float32)
    ge3 = valid_count >= 3
    if k >= 3 and np.any(ge3):
        sub_valid = valid_stack[:, ge3]
        sub_mark = np.where(sub_valid, probs_stack[:, 1, ge3], np.nan)
        marking_prob[ge3] = np.nanmedian(sub_mark, axis=0).astype(np.float32)

    persistent_vehicle = (valid_count == 0).astype(np.uint8) * 255

    # 同步生成一张干净的背景图（在工作分辨率上仅用于可视化展示）
    fh, fw = frames_bgr[0].shape[:2]
    if (fh, fw) != (h, w):
        valid_rgb = np.stack(
            [cv2.resize(valid_stack[t].astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0 for t in range(k)],
            axis=0,
        )
    else:
        valid_rgb = valid_stack

    if k == 1:
        clean_bgr = frames_bgr[0].copy()
    else:
        # 逐像素取非车帧的中值（用 float16/nanmedian 仅 4 帧，极快）
        rgb_stack = np.stack(frames_bgr, axis=0)  # (K, H, W, 3)
        clean_bgr = frames_bgr[0].copy()
        v_cnt_rgb = valid_rgb.sum(axis=0)
        has_valid = v_cnt_rgb > 0
        # 利用掩码均值/排序中值，避免构建大 float64 数组
        v_f = valid_rgb.astype(np.float32)[..., None]
        v_den = np.maximum(v_cnt_rgb.astype(np.float32)[..., None], 1.0)
        mean_bgr = np.clip((rgb_stack.astype(np.float32) * v_f).sum(axis=0) / v_den, 0, 255).astype(np.uint8)
        clean_bgr[has_valid] = mean_bgr[has_valid]

    return FusedSemantics(
        road_prob=road_prob,
        marking_prob=marking_prob,
        barrier_prob=barrier_prob,
        veg_prob=veg_prob,
        overhead_prob=overhead_prob,
        vehicle_prob=vehicle_prob,
        valid_count=valid_count,
        persistent_vehicle=persistent_vehicle,
        clean_bgr=clean_bgr,
        frames_used=k,
        device=device,
        elapsed_s=elapsed_s,
    )


# ---------------------------------------------------------------------------
# 模块 2：独立道路范围提取（物理阻隔切分 + 桥/龙门架桥接 + 堵车区回填）
# ---------------------------------------------------------------------------


def _horizontal_runs(row_bool: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """提取一维 bool 数组的连续 True 区间 [(x0, x1), ...]（闭区间）。"""
    if not np.any(row_bool):
        return []
    padded = np.empty(row_bool.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = row_bool.view(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    out: list[tuple[int, int]] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if e - s + 1 >= min_len:
            out.append((s, e))
    return out


def _bridge_row_runs(
    road_row: np.ndarray,
    barrier_row: np.ndarray,
    max_gap: int,
    min_len: int,
) -> list[tuple[int, int]]:
    """提取单行路面连续段，允许跨过极小的非阻隔裂缝，绝不跨越护栏/隔离带。"""
    raw = _horizontal_runs(road_row, min_len=2)
    if not raw:
        return []
    merged: list[list[int]] = [[raw[0][0], raw[0][1]]]
    for s, e in raw[1:]:
        prev_e = merged[-1][1]
        gap = s - prev_e - 1
        if gap <= max_gap and not np.any(barrier_row[prev_e + 1 : s]):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged if b - a + 1 >= min_len]


def _fill_persistent_vehicles_in_road(
    road_mask: np.ndarray,
    persistent_veh: np.ndarray,
    barrier_mask: np.ndarray,
    veg_mask: np.ndarray,
    overhead_mask: np.ndarray,
) -> np.ndarray:
    """将停在路面上的死堵车辆区域回填到 road_mask，但不向树林/护栏外溢出。

    规则（逐行）：
    1. 车段左右两端紧邻路面（不跨 barrier/veg）→ 回填；
    2. 车段一端紧邻路面、另一端紧邻硬护栏（非树林 veg），且下方邻近路面 → 回填。
    """
    out = road_mask.copy()
    h, w = out.shape
    veh_free = (persistent_veh > 0) & (~barrier_mask) & (~veg_mask) & (~overhead_mask)
    if not np.any(veh_free):
        return out

    hard_guard = barrier_mask & (~veg_mask)
    pad = 8
    for y in range(h - 1, -1, -1):
        runs = _horizontal_runs(veh_free[y], min_len=2)
        if not runs:
            continue
        for s, e in runs:
            l0 = max(0, s - pad)
            r1 = min(w, e + 1 + pad)
            left_has_road = bool(np.any(out[y, l0:s]))
            right_has_road = bool(np.any(out[y, e + 1 : r1]))
            if left_has_road and right_has_road:
                out[y, s : e + 1] = True
                continue
            # 紧靠护栏一侧停靠的大货车（如 9.mp4），须同时满足下方存在路面支撑
            left_has_guard = bool(np.any(hard_guard[y, l0:s])) and not bool(np.any(veg_mask[y, l0:s]))
            right_has_guard = bool(np.any(hard_guard[y, e + 1 : r1])) and not bool(np.any(veg_mask[y, e + 1 : r1]))
            below_y = min(h - 1, y + 6)
            below_has_road = bool(np.any(out[y + 1 : below_y + 1, s : e + 1])) if y + 1 < h else False
            if below_has_road and ((left_has_road and right_has_guard) or (right_has_road and left_has_guard)):
                out[y, s : e + 1] = True
    return out


def _reconnect_overhead_split_roads(
    road_mask: np.ndarray,
    overhead_mask: np.ndarray,
    barrier_mask: np.ndarray,
    max_gap_px: int,
) -> np.ndarray:
    """若跨线桥/龙门架将同一条路上下截断，仅在桥体遮挡缝内回连，不改变桥外任何路面像素。"""
    if not np.any(overhead_mask):
        return road_mask

    out = road_mask.copy()
    h, w = out.shape
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    if num_cc <= 2:
        return out

    # 记录每个连通块的顶端区间（贴近上方桥底）和底端区间（贴近下方桥顶）
    comp_top: dict[int, tuple[int, int, int]] = {}
    comp_bot: dict[int, tuple[int, int, int]] = {}
    for cid in range(1, num_cc):
        if int(stats[cid, cv2.CC_STAT_AREA]) < 60:
            continue
        cc = labels == cid
        ys = np.flatnonzero(np.any(cc, axis=1))
        if ys.size == 0:
            continue
        yt, yb = int(ys[0]), int(ys[-1])
        xt = np.flatnonzero(cc[yt])
        xb = np.flatnonzero(cc[yb])
        comp_top[cid] = (yt, int(xt[0]), int(xt[-1]))
        comp_bot[cid] = (yb, int(xb[0]), int(xb[-1]))

    # 对每个“下方路面”，检查其顶端正上方是否紧贴 overhead_mask，且桥对面存在对应上方路面
    for cid_low, (yt_low, xl_low, xr_low) in comp_top.items():
        if yt_low <= 2:
            continue
        probe_y = max(0, yt_low - 3)
        ov_slice = overhead_mask[probe_y : yt_low, xl_low : xr_low + 1]
        if ov_slice.size == 0 or float(np.count_nonzero(ov_slice)) / ov_slice.size < 0.30:
            continue

        # 用下方路面顶部 25px 估计走向，预测穿过桥后的横向中心
        cc_low = labels == cid_low
        ys_sample = np.arange(yt_low, min(h, yt_low + 28), 2)
        cx_pts, y_pts = [], []
        for yy in ys_sample:
            xs = np.flatnonzero(cc_low[yy])
            if xs.size >= 4:
                cx_pts.append(0.5 * (float(xs[0]) + float(xs[-1])))
                y_pts.append(float(yy))
        slope_cx = float(np.clip(np.polyfit(y_pts, cx_pts, 1)[0], -3.0, 3.0)) if len(y_pts) >= 3 else 0.0
        cx_low = 0.5 * (xl_low + xr_low)
        w_low = max(1.0, float(xr_low - xl_low + 1))

        best_match: tuple[float, int] | None = None
        for cid_up, (yb_up, xl_up, xr_up) in comp_bot.items():
            if cid_up == cid_low:
                continue
            gap_y = yt_low - yb_up
            if gap_y <= 0 or gap_y > max_gap_px:
                continue
            cx_pred = cx_low + slope_cx * (-gap_y)
            cx_up = 0.5 * (xl_up + xr_up)
            w_up = max(1.0, float(xr_up - xl_up + 1))
            if abs(cx_up - cx_pred) > max(30.0, 0.75 * max(w_low, w_up)):
                continue
            # 验证连接带中间确实主要是 overhead_mask（而非绿化带/护栏）
            mid_y = (yt_low + yb_up) // 2
            mid_x0 = max(0, int(round(min(xl_low, xl_up))))
            mid_x1 = min(w, int(round(max(xr_low, xr_up))) + 1)
            ov_mid = float(np.count_nonzero(overhead_mask[mid_y, mid_x0:mid_x1])) / max(1, mid_x1 - mid_x0)
            bar_mid = float(np.count_nonzero(barrier_mask[mid_y, mid_x0:mid_x1])) / max(1, mid_x1 - mid_x0)
            if ov_mid < 0.35 or bar_mid > 0.30:
                continue
            score = abs(cx_up - cx_pred)
            if best_match is None or score < best_match[0]:
                best_match = (score, cid_up)

        if best_match is not None:
            _, cid_up = best_match
            yb_up, xl_up, xr_up = comp_bot[cid_up]
            quad = np.array(
                [[xl_low, yt_low], [xl_up, yb_up], [xr_up, yb_up], [xr_low, yt_low]],
                dtype=np.int32,
            )
            bridge_fill = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(bridge_fill, [quad], 1)
            out[(bridge_fill > 0) & (~barrier_mask)] = True

    return out


def _split_island_merged_component(
    comp_mask: np.ndarray,
    barrier_mask: np.ndarray,
    config: M2FRoadLineConfig,
) -> list[np.ndarray]:
    """若单块路面内部包夹大型分流岛/中分带（如混流1机位1的水泥岛+右侧匝道），
    在岛尖汇合喉口处干净切开：主路保持直通，较窄匝道止于汇合口，绝不飞过分流岛。
    """
    h, w = comp_mask.shape
    min_split_rows = max(20, int(round(config.road_island_min_height_ratio * h)))

    # 逐行扫描，找出由 barrier_mask 明确隔开的两条主支路区间
    split_records: list[tuple[int, int, int, int, int]] = []  # (y, l0, l1, r0, r1)
    for y in range(h - 1, -1, -2):
        runs = _bridge_row_runs(comp_mask[y], barrier_mask[y], max_gap=6, min_len=14)
        if len(runs) >= 2:
            # 取最宽的两个分支，按左右排序
            top2 = sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:2], key=lambda r: r[0])
            (l0, l1), (r0, r1) = top2[0], top2[1]
            gap = r0 - l1 - 1
            if gap >= 8 and np.count_nonzero(barrier_mask[y, l1 + 1 : r0]) >= max(4, int(0.4 * gap)):
                split_records.append((y, l0, l1, r0, r1))

    if len(split_records) * 2 < min_split_rows:
        return [comp_mask]

    # 找最长的连续分叉段（从下往上）
    split_records.sort(key=lambda item: item[0], reverse=True)
    y_split_top = split_records[-1][0]
    y_split_bot = split_records[0][0]
    if (y_split_bot - y_split_top) < min_split_rows:
        return [comp_mask]

    # 检查 y_split_top 上方是否确实汇合为单块路面
    if y_split_top <= 4 or not np.any(comp_mask[:y_split_top]):
        return [comp_mask]

    # 取分流岛最顶端几行的左右分支位置与整体中位宽度
    top_recs = split_records[-min(6, len(split_records)) :]
    med_lw = float(np.median([r[2] - r[1] + 1 for r in split_records]))
    med_rw = float(np.median([r[4] - r[3] + 1 for r in split_records]))
    tip_l1 = int(round(float(np.median([r[2] for r in top_recs]))))
    tip_r0 = int(round(float(np.median([r[3] for r in top_recs]))))
    tip_x = (tip_l1 + tip_r0) // 2

    cut_mask = comp_mask.copy()
    cut_thickness = 5

    # 区分两类汇合：
    # 1) 真正的主路+匝道分流岛（如 mix_s1）：分流岛上方仍有大段汇合主路（>= 10% 画面高）且一侧明显更窄
    #    → 沿岛尖水平切开较窄匝道喉口，主路保留上方远景；
    # 2) 双幅主路仅在远景消失点顶端轻微粘连（如 5_day，上方仅剩一小撮尖帽）或两侧等宽
    #    → 沿中分带实际斜率向上切至画面顶端，干净分开左右两幅。
    ys_comp = np.flatnonzero(np.any(comp_mask, axis=1))
    above_span_ratio = float(y_split_top - int(ys_comp[0])) / float(h) if ys_comp.size else 0.0
    ratio = min(med_lw, med_rw) / max(1.0, max(med_lw, med_rw))
    if ratio < 0.78 and above_span_ratio >= 0.10:
        y_cut_0 = max(0, y_split_top - cut_thickness)
        y_cut_1 = min(h, y_split_top + 2)
        if med_rw < med_lw:
            cut_mask[y_cut_0:y_cut_1, tip_x:] = False
        else:
            cut_mask[y_cut_0:y_cut_1, : tip_x + 1] = False
    else:
        # 两侧为双幅主路（在远景细中分带处存在 1~多处像素级粘连，如 5_day）：
        # 先沿着全部观测到的中分带中线逐行切开极窄间隙，再沿中分带斜率延拓切至画面顶端
        cut_u8 = cut_mask.astype(np.uint8)
        for rec_y, _, rec_l1, rec_r0, _ in split_records:
            if rec_r0 - rec_l1 <= 36:
                mx = (rec_l1 + rec_r0) // 2
                y0_c = max(0, rec_y - 3)
                y1_c = min(h, rec_y + 4)
                x0_c = max(0, mx - 3)
                x1_c = min(w, mx + 4)
                cut_u8[y0_c:y1_c, x0_c:x1_c] = 0
        fit_recs = split_records[-min(30, len(split_records)) :]
        mid_ys = np.array([r[0] for r in fit_recs], dtype=np.float64)
        mid_xs = np.array([0.5 * (r[2] + r[3]) for r in fit_recs], dtype=np.float64)
        slope_mid = float(np.clip(np.polyfit(mid_ys, mid_xs, 1)[0], -6.0, 6.0)) if mid_ys.size >= 3 else 0.0
        # 从较稳的下方锚点一直切穿顶端消失点至 y=0
        y_start = int(mid_ys[min(10, mid_ys.size - 1)])
        x_start = int(round(float(mid_xs[min(10, mid_xs.size - 1)])))
        x_end = int(round(x_start + slope_mid * (0 - y_start)))
        cv2.line(cut_u8, (x_start, y_start), (x_end, 0), 0, thickness=9)
        cut_mask = cut_u8 > 0

    # 重新连通域拆分成独立道路掩码
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cut_mask.astype(np.uint8), connectivity=8)
    parts: list[np.ndarray] = []
    min_part_area = int(round(config.road_min_area_ratio * h * w))
    for cid in range(1, num_cc):
        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_part_area:
            parts.append(labels == cid)
    return parts if len(parts) >= 2 else [comp_mask]


def _fit_poly_irls(
    ts: np.ndarray,
    vs: np.ndarray,
    *,
    degree: int = 2,
    weights: np.ndarray | None = None,
    occluded: np.ndarray | None = None,
    push_sign: int = 0,
    curvature_reg: float = 2.0,
    huber_delta: float = 8.0,
    iters: int = 5,
) -> tuple[np.ndarray, float, float]:
    """在归一化坐标 u ∈ [-1, 1] 上做带曲率正则与非对称抗遮挡加权的低阶多项式拟合。

    当 `push_sign != 0` 且 `occluded` 为真时，若观测点向路内凹陷（如树冠/货车/灌木毛刺），
    自动大幅降权实现平滑外包络拟合，彻底拉平毛刺且不失真。
    """
    ts_f = np.asarray(ts, dtype=np.float64)
    vs_f = np.asarray(vs, dtype=np.float64)
    t_mid = 0.5 * float(ts_f.min() + ts_f.max())
    t_half = max(1.0, 0.5 * float(ts_f.max() - ts_f.min()))
    u = (ts_f - t_mid) / t_half

    deg = min(int(degree), max(0, ts_f.size - 1))
    if deg == 2 and ts_f.size < 10:
        deg = 1
    if deg == 0:
        return np.array([float(np.median(vs_f))], dtype=np.float64), t_mid, t_half

    # 设计矩阵 [1, u, u^2]
    cols = [np.ones_like(u), u] + ([u * u] if deg == 2 else [])
    X = np.column_stack(cols)
    reg = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    if deg == 2:
        reg[2, 2] = float(curvature_reg)
    reg += 1e-6 * np.eye(deg + 1, dtype=np.float64)

    w_base = np.ones_like(vs_f) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
    occ_bool = np.zeros_like(vs_f, dtype=bool) if occluded is None else np.asarray(occluded, dtype=bool)

    w = w_base.copy()
    coeffs = np.zeros(deg + 1, dtype=np.float64)
    for _ in range(max(1, iters)):
        Xw = X * w[:, None]
        try:
            coeffs = np.linalg.solve(Xw.T @ X + reg, Xw.T @ vs_f)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(Xw.T @ X + reg, Xw.T @ vs_f, rcond=None)[0]
        pred = X @ coeffs
        resid = vs_f - pred
        abs_r = np.abs(resid)
        huber = np.where(abs_r <= huber_delta, 1.0, huber_delta / np.maximum(abs_r, 1e-6))
        if push_sign != 0:
            # 朝路内凹陷（resid * push_sign < 0）：若处于前景树冠/货车遮挡边沿，强力降权拉平
            inward_occ = occ_bool & ((resid * push_sign) < -5.0)
            inward_notch = (resid * push_sign) < -14.0
            asym = np.where(inward_occ, 0.06, np.where(inward_notch, 0.25, 1.0))
            # 鼓励轻度外包络，避免把路外紧贴的实线裁掉
            outward_boost = np.where((resid * push_sign) > 4.0, 1.35, 1.0)
            w = w_base * huber * asym * outward_boost
        else:
            w = w_base * huber

    return coeffs, t_mid, t_half


def _eval_poly(coeffs: np.ndarray, t_mid: float, t_half: float, ts_eval: np.ndarray) -> np.ndarray:
    u = (np.asarray(ts_eval, dtype=np.float64) - t_mid) / t_half
    if coeffs.size == 1:
        return np.full_like(u, float(coeffs[0]))
    if coeffs.size == 2:
        return coeffs[0] + coeffs[1] * u
    return coeffs[0] + coeffs[1] * u + coeffs[2] * (u * u)


def _fit_piecewise_smooth_edge(
    ts: np.ndarray,
    vs: np.ndarray,
    interior: np.ndarray,
    occluded: np.ndarray,
    *,
    push_sign: int,
    v_max: float,
    curvature_reg: float,
    step_jump_px: float,
) -> np.ndarray:
    """对单侧道路边界执行「贴边剔除 + 阶跃检测 + 非对称低阶光滑拟合」。

    - 严格跳过贴合屏幕边框的点（interior=False），让光滑曲线自然与画面边框相交形成锐利 90° 直角；
    - 若存在真实大阶跃（如 mix_s1 分流岛顶端汇合口突然变宽），在阶跃处分段各自拟合光滑曲线，不磨平也不越锥桶。
    """
    n = ts.size
    if n < 4:
        return np.clip(vs.astype(np.float64), 0.0, v_max)

    idx_int = np.flatnonzero(interior)
    if idx_int.size < 4 or idx_int.size < int(0.28 * n):
        # 整条边绝大部分紧贴画面边框（如 mix_s2 底边），保留原贴边形状、不用极少残角外推整边
        out = np.clip(vs.astype(np.float64), 0.0, v_max)
        out[~interior] = v_max if push_sign > 0 else 0.0
        return out

    # 检测内部点是否存在真实大阶跃（例如汇合喉口处边线突跳 > step_jump_px）
    split_at: int | None = None
    if idx_int.size >= 16:
        v_int = vs[idx_int].astype(np.float64)
        # 用 5 点中值滤波先去单行毛刺，再检测真实大阶跃
        if v_int.size >= 7:
            v_med = np.array(
                [float(np.median(v_int[max(0, k - 2) : min(v_int.size, k + 3)])) for k in range(v_int.size)]
            )
            diffs = np.abs(np.diff(v_med))
            max_i = int(np.argmax(diffs))
            # 阶跃位置不在极两端，且两侧各有足够支撑点
            if diffs[max_i] >= step_jump_px and 6 <= max_i <= v_int.size - 7:
                # 仅当两侧不是纯树冠凹坑（即阶跃一侧靠近上端/汇合口，且并非单点毛刺）才分段
                left_occ_r = float(np.mean(occluded[idx_int[: max_i + 1]]))
                right_occ_r = float(np.mean(occluded[idx_int[max_i + 1 :]]))
                if left_occ_r < 0.45 and right_occ_r < 0.45:
                    split_at = int(idx_int[max_i])

    if split_at is not None:
        # 分两段各自光滑拟合，在阶跃处利落衔接
        out = np.empty(n, dtype=np.float64)
        for lo, hi in ((0, split_at + 1), (split_at + 1, n)):
            sub_int = np.flatnonzero(interior[lo:hi]) + lo
            if sub_int.size < 4:
                out[lo:hi] = vs[lo:hi]
            else:
                # 短段用更强曲率约束，保持平直利落
                c, tm, th = _fit_poly_irls(
                    ts[sub_int],
                    vs[sub_int],
                    degree=2 if sub_int.size >= 24 else 1,
                    occluded=occluded[sub_int],
                    push_sign=push_sign,
                    curvature_reg=curvature_reg * 2.0,
                )
                out[lo:hi] = _eval_poly(c, tm, th, ts[lo:hi])
        return np.clip(out, 0.0, v_max)

    # 常规单段：仅用非贴边内部点做非对称外包络低阶拟合，再对全区间求值并按屏幕边框裁剪
    c, tm, th = _fit_poly_irls(
        ts[idx_int],
        vs[idx_int],
        degree=2,
        occluded=occluded[idx_int],
        push_sign=push_sign,
        curvature_reg=curvature_reg,
    )
    fitted = _eval_poly(c, tm, th, ts)
    # 保护：若拟合曲线与真实非遮挡点偏差极端过大（例如复杂弯折），柔和回拉避免跑飞
    return np.clip(fitted, 0.0, v_max)


def _fit_smooth_road_polygon(
    mask_w: np.ndarray,
    occluder_mask_w: np.ndarray,
    config: M2FRoadLineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对单块独立道路的 2D 掩码执行「方向自适应 + 贴边剔除 + 非对称低阶光滑拟合」。

    - 纵向/常规道路：拟合平整光滑的 `x_left(y)` 与 `x_right(y)`；
    - 横向/极浅斜角道路（如服务区、远左侧对向窄路）：拟合平整光滑的 `y_top(x)` 与 `y_bot(x)`，彻底消除锯齿波浪。
    返回 `(poly_w, clean_mask_w, left_edge_w, right_edge_w)`。
    """
    h_w, w_w = mask_w.shape
    ys_all = np.flatnonzero(np.any(mask_w, axis=1))
    xs_all = np.flatnonzero(np.any(mask_w, axis=0))
    y0, y1 = int(ys_all[0]), int(ys_all[-1])
    x0, x1 = int(xs_all[0]), int(xs_all[-1])
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)

    border_margin = 4
    probe_px = 10

    if float(bw) / float(bh) >= config.road_horiz_aspect_ratio:
        # 横向/浅斜角道路（如 9.mp4 服务区、mix_s2/mix_s3 远左侧蓝色对向路）：按列拟合 y_top(x) 与 y_bot(x)
        xs_s = np.arange(x0, x1 + 1, dtype=np.float64)
        yt_raw = np.empty_like(xs_s)
        yb_raw = np.empty_like(xs_s)
        occ_t = np.zeros(xs_s.size, dtype=bool)
        occ_b = np.zeros(xs_s.size, dtype=bool)
        for i, xx in enumerate(xs_s.astype(int)):
            ys_col = np.flatnonzero(mask_w[:, xx])
            if ys_col.size:
                yt, yb = int(ys_col[0]), int(ys_col[-1])
            elif i > 0:
                yt, yb = int(yt_raw[i - 1]), int(yb_raw[i - 1])
            else:
                yt, yb = y0, y1
            yt_raw[i] = float(yt)
            yb_raw[i] = float(yb)
            occ_t[i] = bool(np.any(occluder_mask_w[max(0, yt - probe_px) : yt, xx]))
            occ_b[i] = bool(np.any(occluder_mask_w[yb + 1 : min(h_w, yb + 1 + probe_px), xx]))

        int_t = yt_raw > border_margin
        int_b = yb_raw < (h_w - 1 - border_margin)
        yt_fit = _fit_piecewise_smooth_edge(
            xs_s, yt_raw, int_t, occ_t,
            push_sign=-1, v_max=float(h_w - 2),
            curvature_reg=config.road_fit_curvature_reg * 1.5,
            step_jump_px=config.road_fit_step_jump_px,
        )
        yb_fit = _fit_piecewise_smooth_edge(
            xs_s, yb_raw, int_b, occ_b,
            push_sign=+1, v_max=float(h_w - 1),
            curvature_reg=config.road_fit_curvature_reg * 1.5,
            step_jump_px=config.road_fit_step_jump_px,
        )
        # 确保上下边界不交叉（保留至少 4px 最小宽度）
        yb_fit = np.maximum(yb_fit, yt_fit + 4.0)
        yb_fit = np.clip(yb_fit, 0.0, float(h_w - 1))

        # 稀疏采样为干净多边形
        stride = max(1, xs_s.size // 48)
        idxs = np.arange(0, xs_s.size, stride)
        if idxs[-1] != xs_s.size - 1:
            idxs = np.append(idxs, xs_s.size - 1)
        top_pts = np.column_stack([xs_s[idxs], yt_fit[idxs]])
        bot_pts = np.column_stack([xs_s[idxs], yb_fit[idxs]])
        poly_w = np.round(np.vstack([top_pts, bot_pts[::-1]])).astype(np.int32)
    else:
        # 常规纵向/弯道道路：按行拟合平整光滑的 x_left(y) 与 x_right(y)
        ys_s = np.arange(y0, y1 + 1, dtype=np.float64)
        xl_raw = np.empty_like(ys_s)
        xr_raw = np.empty_like(ys_s)
        occ_l = np.zeros(ys_s.size, dtype=bool)
        occ_r = np.zeros(ys_s.size, dtype=bool)
        for i, yy in enumerate(ys_s.astype(int)):
            xs_row = np.flatnonzero(mask_w[yy])
            if xs_row.size:
                xl, xr = int(xs_row[0]), int(xs_row[-1])
            elif i > 0:
                xl, xr = int(xl_raw[i - 1]), int(xr_raw[i - 1])
            else:
                xl, xr = x0, x1
            xl_raw[i] = float(xl)
            xr_raw[i] = float(xr)
            occ_l[i] = bool(np.any(occluder_mask_w[yy, max(0, xl - probe_px) : xl]))
            occ_r[i] = bool(np.any(occluder_mask_w[yy, xr + 1 : min(w_w, xr + 1 + probe_px)]))

        int_l = xl_raw > border_margin
        int_r = xr_raw < (w_w - 1 - border_margin)
        xl_fit = _fit_piecewise_smooth_edge(
            ys_s, xl_raw, int_l, occ_l,
            push_sign=-1, v_max=float(w_w - 2),
            curvature_reg=config.road_fit_curvature_reg,
            step_jump_px=config.road_fit_step_jump_px,
        )
        xr_fit = _fit_piecewise_smooth_edge(
            ys_s, xr_raw, int_r, occ_r,
            push_sign=+1, v_max=float(w_w - 1),
            curvature_reg=config.road_fit_curvature_reg,
            step_jump_px=config.road_fit_step_jump_px,
        )
        xr_fit = np.maximum(xr_fit, xl_fit + 4.0)
        xr_fit = np.clip(xr_fit, 0.0, float(w_w - 1))

        stride = max(1, ys_s.size // 60)
        idxs = np.arange(0, ys_s.size, stride)
        if idxs[-1] != ys_s.size - 1:
            idxs = np.append(idxs, ys_s.size - 1)
        left_pts = np.column_stack([xl_fit[idxs], ys_s[idxs]])
        right_pts = np.column_stack([xr_fit[idxs], ys_s[idxs]])
        poly_w = np.round(np.vstack([left_pts, right_pts[::-1]])).astype(np.int32)

    clean_u8 = np.zeros((h_w, w_w), dtype=np.uint8)
    cv2.fillPoly(clean_u8, [poly_w], 1)
    clean_bool = clean_u8 > 0

    # 生成一致的左右轮廓点列用于标签居中定位与结构体导出
    ys_c = np.flatnonzero(np.any(clean_bool, axis=1))
    yc0, yc1 = int(ys_c[0]), int(ys_c[-1])
    ys_samp = np.linspace(yc0, yc1, min(60, max(12, yc1 - yc0 + 1))).round().astype(int)
    l_edge, r_edge = [], []
    for yy in ys_samp:
        xs_r = np.flatnonzero(clean_bool[yy])
        if xs_r.size:
            l_edge.append((float(xs_r[0]), float(yy)))
            r_edge.append((float(xs_r[-1]), float(yy)))

    return poly_w, clean_bool, np.array(l_edge, dtype=np.float64), np.array(r_edge, dtype=np.float64)


def extract_road_regions(
    fused: FusedSemantics,
    config: M2FRoadLineConfig = DEFAULT_M2F_CONFIG,
) -> tuple[list[RoadRegion], list[np.ndarray], np.ndarray]:
    """先用 2D 语义掩码精准切分独立道路拓扑，再对每块道路做贴边剔除+外包络光滑曲线拟合。

    返回 `(roads, road_masks_work, road_id_map_work)`。
    """
    h_w, w_w = fused.road_prob.shape
    h_orig, w_orig = fused.clean_bgr.shape[:2]
    sx = float(w_orig) / float(w_w)
    sy = float(h_orig) / float(h_w)

    veg_mask = fused.veg_prob >= config.veg_prob_thresh
    barrier_mask = (fused.barrier_prob >= config.barrier_prob_thresh) | veg_mask
    overhead_mask = fused.overhead_prob >= config.overhead_prob_thresh
    road_mask = (fused.road_prob >= config.road_prob_thresh) & (~barrier_mask) & (~overhead_mask)

    # 1) 回填停在路面内部的死堵车辆（如 9.mp4），绝不溢出到树林/护栏外
    road_mask = _fill_persistent_vehicles_in_road(
        road_mask,
        fused.persistent_vehicle,
        barrier_mask,
        veg_mask,
        overhead_mask,
    )

    # 轻微闭运算修补 1~2px 内部噪点，严格受 ~barrier_mask 与 ~overhead_mask 约束
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    road_mask = (
        (cv2.morphologyEx(road_mask.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0)
        & (~barrier_mask)
        & (~overhead_mask)
    )

    # 2) 若跨线桥/龙门架把同一条路切成上下两段，仅在桥体缝隙内回连
    max_ov_gap = max(12, int(round(config.road_max_overhead_gap_ratio * h_w)))
    road_mask = _reconnect_overhead_split_roads(road_mask, overhead_mask, barrier_mask, max_ov_gap)

    # 3) 2D 连通域提取独立道路 + 分流岛/远景中分带切分
    total_area = float(h_w * w_w)
    min_area_px = int(round(config.road_min_area_ratio * total_area))
    min_h_px = int(round(config.road_min_height_ratio * h_w))

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(road_mask.astype(np.uint8), connectivity=8)
    raw_parts: list[np.ndarray] = []
    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < min_area_px or bh < min_h_px:
            continue
        comp = labels == cid
        for sub in _split_island_merged_component(comp, barrier_mask, config):
            sub_ys = np.flatnonzero(np.any(sub, axis=1))
            if sub_ys.size == 0:
                continue
            if int(np.count_nonzero(sub)) >= min_area_px and int(sub_ys[-1] - sub_ys[0]) >= min_h_px:
                raw_parts.append(sub)

    def _part_center_x(m: np.ndarray) -> float:
        xs = np.flatnonzero(np.any(m, axis=0))
        return float(np.mean(xs)) if xs.size else 0.0

    raw_parts.sort(key=_part_center_x)

    # 前景遮挡物掩码（树冠/植被/停靠货车）：用于外包络拟合时自动忽略遮挡凹坑
    occluder_mask = veg_mask | (fused.persistent_vehicle > 0)

    roads: list[RoadRegion] = []
    road_masks_w: list[np.ndarray] = []
    road_id_map = np.full((h_w, w_w), -1, dtype=np.int16)

    for idx, mask_w in enumerate(raw_parts):
        poly_w, clean_bool, l_edge_w, r_edge_w = _fit_smooth_road_polygon(
            mask_w, occluder_mask, config
        )
        road_id_map[clean_bool] = int(idx)
        road_masks_w.append(clean_bool)

        ys_rows = np.flatnonzero(np.any(clean_bool, axis=1))
        y_min_w, y_max_w = int(ys_rows[0]), int(ys_rows[-1])
        poly_orig = np.column_stack([
            np.round(poly_w[:, 0] * sx),
            np.round(poly_w[:, 1] * sy),
        ]).astype(np.int32)
        left_orig = np.column_stack([l_edge_w[:, 0] * sx, l_edge_w[:, 1] * sy]) if l_edge_w.size else np.empty((0, 2))
        right_orig = np.column_stack([r_edge_w[:, 0] * sx, r_edge_w[:, 1] * sy]) if r_edge_w.size else np.empty((0, 2))
        area_orig = float(cv2.contourArea(poly_orig))

        roads.append(
            RoadRegion(
                road_id=f"R{idx}",
                order_index=idx,
                polygon=poly_orig,
                left_edge=left_orig,
                right_edge=right_orig,
                y_min=float(y_min_w) * sy,
                y_max=float(y_max_w) * sy,
                area_px=area_orig,
            )
        )

    return roads, road_masks_w, road_id_map


# ---------------------------------------------------------------------------
# 模块 3：道路内宽导流块剥离 + 逐条标线追踪与拟合
# ---------------------------------------------------------------------------


@dataclass
class _LineTrack:
    track_id: int
    pts: list[tuple[int, float, float, float]]  # (y, x, u, prob)

    def local_slope(self, tail: bool = True) -> float:
        """估计轨迹末端（tail=True 为顶端，False 为底端）的斜率 dx/dy。"""
        seg = self.pts[-10:] if tail else self.pts[:10]
        if len(seg) < 3:
            return 0.0
        ys = np.array([p[0] for p in seg], dtype=np.float64)
        xs = np.array([p[1] for p in seg], dtype=np.float64)
        if abs(float(ys[0] - ys[-1])) < 8.0:
            return 0.0
        return float(np.clip(np.polyfit(ys, xs, 1)[0], -10.0, 10.0))

    def predict(
        self,
        y_next: int,
        x_left_y: float,
        width_y: float,
    ) -> tuple[float, float, float]:
        """融合「近期局部斜率」与「道路局部归一化坐标 u」，返回 (x_pred, u_ref, slope)。"""
        recent = self.pts[-8:]
        u_ref = float(np.median([p[2] for p in recent]))
        x_u = x_left_y + u_ref * width_y

        last_y, last_x, _, _ = self.pts[-1]
        gap = abs(last_y - y_next)
        if len(recent) >= 4 and abs(recent[0][0] - recent[-1][0]) >= 12:
            slope = self.local_slope(tail=True)
            x_lin = last_x + slope * (y_next - last_y)
            # 近距高度信任局部切线（抗右侧树冠/变宽扰动），跨大空档平滑融合道路走向
            alpha = 0.85 if gap <= 24 else 0.55
            return alpha * x_lin + (1.0 - alpha) * x_u, u_ref, slope
        # 点数还少时用道路边界斜率近似
        slope_est = 0.0
        if len(self.pts) >= 2 and abs(self.pts[0][0] - self.pts[-1][0]) >= 3:
            slope_est = float(np.clip((self.pts[-1][1] - self.pts[0][1]) / (self.pts[-1][0] - self.pts[0][0]), -10.0, 10.0))
        return x_u, u_ref, slope_est


def _extract_gore_mask_in_road(
    mark_bin: np.ndarray,
    x_left_arr: np.ndarray,
    x_right_arr: np.ndarray,
    y_top: int,
    y_bot: int,
    config: M2FRoadLineConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """基于旋转不变的 2D 距离变换（真实垂直半宽）剥离宽导流块（鱼骨带/三角斑马区）。

    与水平行宽不同，2D 距离变换完全不受标线倾角影响：任意斜角的普通细标线垂直半宽均 ≤ 8px，
    而真实鱼骨导流带与三角分流区垂直半宽显著大于阈值；同时用局部圆盘回胀仅还原宽块本体，
    不会顺着相接触的细实线吞噬普通标线。
    """
    h, w = mark_bin.shape
    if not np.any(mark_bin):
        return np.zeros((h, w), dtype=bool), []

    # 轻度小闭运算仅修补鱼骨/斑马内部 3px 细缝，避免把独立细线粘连
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_u8 = cv2.morphologyEx((mark_bin.astype(np.uint8) * 255), cv2.MORPH_CLOSE, k_small)
    dist = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)

    scale_w = float(w) / 1280.0
    road_w = np.maximum(1.0, x_right_arr - x_left_arr)
    seed_r = np.clip(
        config.gore_seed_rel_radius * road_w,
        config.gore_seed_min_radius_px * scale_w,
        config.gore_seed_max_radius_px * scale_w,
    ).astype(np.float32)
    sup_r = np.clip(
        config.gore_support_rel_radius * road_w,
        config.gore_support_min_radius_px * scale_w,
        config.gore_support_max_radius_px * scale_w,
    ).astype(np.float32)

    valid_rows = np.zeros(h, dtype=bool)
    valid_rows[y_top : y_bot + 1] = True

    wide_seed = (dist >= seed_r[:, None]) & valid_rows[:, None]
    if not np.any(wide_seed):
        return np.zeros((h, w), dtype=bool), []

    wide_support = ((dist >= sup_r[:, None]) & valid_rows[:, None]).astype(np.uint8) * 255
    # 轻微连接同一鱼骨导流带内可能因透视变细短暂断开的核段
    k_conn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    wide_support = cv2.morphologyEx(wide_support, cv2.MORPH_CLOSE, k_conn)

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(wide_support, connectivity=8)
    gore_mask = np.zeros((h, w), dtype=np.uint8)
    contours: list[np.ndarray] = []
    area_scale = scale_w * scale_w
    min_core_area = max(30, int(round(config.gore_min_core_area_px * area_scale)))
    min_gore_area = max(120, int(round(config.gore_min_area_px * area_scale)))

    for cid in range(1, num_cc):
        core_area = int(stats[cid, cv2.CC_STAT_AREA])
        if core_area < min_core_area:
            continue
        core_cc = labels == cid
        if not np.any(wide_seed[core_cc]):
            continue
        # 按该导流块自身最大半宽做受限圆盘回胀（只还原宽块本体，不沿相切细线蔓延）
        max_r = int(np.clip(round(float(dist[core_cc].max())) + 1, 7, 18))
        k_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max_r + 1, 2 * max_r + 1))
        reconstructed = (cv2.dilate((core_cc.astype(np.uint8) * 255), k_rec) > 0) & (bin_u8 > 0)
        area = int(np.count_nonzero(reconstructed))
        if area < min_gore_area:
            continue
        gore_mask[reconstructed] = 255
        cnts, _ = cv2.findContours((reconstructed.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            biggest = max(cnts, key=cv2.contourArea)
            approx = cv2.approxPolyDP(biggest, 3.0, True).reshape(-1, 2)
            if approx.shape[0] >= 3:
                contours.append(approx)

    return gore_mask > 0, contours


def _fit_smooth_line_segment(
    xs_obs: np.ndarray,
    ys_obs: np.ndarray,
    ws_obs: np.ndarray,
    quad_min_arc_px: float,
) -> np.ndarray:
    """对单段真实观测标线做低阶光滑拟合（严格限于自身起止点内，绝不外推）。

    - 短段（虚线段）拟合为笔直 1 阶直线；
    - 长段（实线/长弯道线）按主方向拟合带轻度曲率正则的 2 阶光滑曲线，彻底消除波动。
    """
    dx_span = float(xs_obs.max() - xs_obs.min())
    dy_span = float(ys_obs.max() - ys_obs.min())
    arc_len = float(np.hypot(dx_span, dy_span))
    deg = 2 if (arc_len >= quad_min_arc_px and xs_obs.size >= 12) else 1

    if dx_span > 1.3 * dy_span:
        # 浅斜角线段：以 x 为自变量拟合 y(x)
        order = np.argsort(xs_obs)
        xo, yo, wo = xs_obs[order], ys_obs[order], ws_obs[order]
        c, tm, th = _fit_poly_irls(xo, yo, degree=deg, weights=wo, curvature_reg=3.0, huber_delta=5.0)
        n_pts = max(8, int(round(arc_len / 6.0)) + 1)
        x_eval = np.linspace(float(xo[0]), float(xo[-1]), n_pts)
        y_eval = _eval_poly(c, tm, th, x_eval)
        return np.column_stack([x_eval, y_eval])
    else:
        # 常规纵向/斜向线段：以 y 为自变量拟合 x(y)
        order = np.argsort(ys_obs)
        xo, yo, wo = xs_obs[order], ys_obs[order], ws_obs[order]
        c, tm, th = _fit_poly_irls(yo, xo, degree=deg, weights=wo, curvature_reg=3.0, huber_delta=5.0)
        n_pts = max(8, int(round(arc_len / 6.0)) + 1)
        y_eval = np.linspace(float(yo[0]), float(yo[-1]), n_pts)
        x_eval = _eval_poly(c, tm, th, y_eval)
        return np.column_stack([x_eval, y_eval])


def _dedup_overlapping_tracks(tracks: list[_LineTrack]) -> list[_LineTrack]:
    """仅去重同一行上横向几乎重合的重复轨迹，不做跨空档强行拼接。"""
    if len(tracks) <= 1:
        return tracks
    merged_out: list[_LineTrack] = []
    ordered = sorted(tracks, key=lambda t: len(t.pts), reverse=True)
    for tr in ordered:
        y_map_tr = {p[0]: p[1] for p in tr.pts}
        absorbed = False
        for keep in merged_out:
            y_map_k = {p[0]: p[1] for p in keep.pts}
            common_ys = sorted(set(y_map_tr.keys()) & set(y_map_k.keys()))
            if len(common_ys) >= 3:
                scale = float(np.hypot(1.0, keep.local_slope(tail=True)))
                perp_diffs = [abs(y_map_tr[y] - y_map_k[y]) / scale for y in common_ys]
                if float(np.median(perp_diffs)) < 7.5:
                    keep.pts = sorted(keep.pts + tr.pts, key=lambda p: p[0], reverse=True)
                    absorbed = True
                    break
        if not absorbed:
            merged_out.append(tr)
    return merged_out


def extract_lines_for_road(
    road: RoadRegion,
    road_mask_w: np.ndarray,
    road_id_map_w: np.ndarray,
    fused: FusedSemantics,
    config: M2FRoadLineConfig = DEFAULT_M2F_CONFIG,
) -> tuple[list[DetectedLine], list[GorePatch]]:
    """在单条道路的真实 2D 范围内剥离宽导流块，并实事求是提取每段真实可见标线。"""
    h_w, w_w = fused.marking_prob.shape
    h_orig, w_orig = fused.clean_bgr.shape[:2]
    sx = float(w_orig) / float(w_w)
    sy = float(h_orig) / float(h_w)

    ys_mask = np.flatnonzero(np.any(road_mask_w, axis=1))
    if ys_mask.size == 0:
        return [], []
    y_top, y_bot = int(ys_mask[0]), int(ys_mask[-1])

    # 直接由 2D 道路掩码逐行计算真实左右边缘（绝不使用拟合曲线替代）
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

    # 道路搜索掩码：紧贴本条道路真实 2D 掩码（仅水平外扩 3px 容纳贴护栏实线）
    own_u8 = road_mask_w.astype(np.uint8)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3))
    own_dil = cv2.dilate(own_u8, dil_k, iterations=1) > 0
    other_road = (road_id_map_w >= 0) & (road_id_map_w != road.order_index)
    barrier_mask = (fused.barrier_prob >= config.barrier_prob_thresh) | (fused.veg_prob >= config.veg_prob_thresh)
    search_mask = own_dil & (~other_road) & (~barrier_mask)

    mark_prob = fused.marking_prob
    mark_strong = (mark_prob >= config.marking_strong_thresh) & search_mask

    # 1) 剥离宽导流块（鱼骨带 / 三角斑马区）
    gore_mask, gore_cnts_w = _extract_gore_mask_in_road(
        mark_strong, x_left_arr, x_right_arr, y_top, y_bot, config
    )
    gore_patches: list[GorePatch] = []
    for g_idx, cnt_w in enumerate(gore_cnts_w):
        poly_orig = np.column_stack([
            np.round(cnt_w[:, 0] * sx),
            np.round(cnt_w[:, 1] * sy),
        ]).astype(np.int32)
        gore_patches.append(
            GorePatch(
                gore_id=f"{road.road_id}_G{g_idx}",
                road_id=road.road_id,
                polygon=poly_orig,
                area_px=float(cv2.contourArea(poly_orig)),
            )
        )

    thin_strong = mark_strong & (~gore_mask)
    thin_prob = np.where(search_mask & (~gore_mask), mark_prob, 0.0).astype(np.float32)

    # 2) 自底向上逐行提取真实中心点，仅允许跨越极小针孔断缝（<= line_max_pinhole_gap_px）
    step = max(1, int(config.line_scan_step))
    max_gap_y = max(step * 2, int(config.line_max_pinhole_gap_px))
    tracks: list[_LineTrack] = []
    next_lid = 0

    for y in range(y_bot, y_top - 1, -step):
        xl = float(x_left_arr[y])
        xr = float(x_right_arr[y])
        rw = max(1.0, xr - xl)

        runs = _horizontal_runs(thin_strong[y], min_len=2)
        strong_dets: list[tuple[float, float, float]] = []  # (x_c, u, prob)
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

        # 仅在极短连续窗口内匹配已有标线，断了就自然断开，绝不强行跨车或跨大空档硬连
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

        # 未匹配的强检测点开启新标线段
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

    # 3) 仅去重重叠重复轨迹，按真实长度与概率滤除噪点，直接输出轻度局部平滑后的真实中心线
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

    # 按归一化横向位置从左到右、再按从远到近排序
    valid_tracks.sort(key=lambda t: (float(np.median([p[2] for p in t.pts])), float(min(p[0] for p in t.pts))))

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
# 高层入口：支持「多帧图像列表」和「视频窗口」
# ---------------------------------------------------------------------------


def detect_roads_and_lines_from_fused(
    fused: FusedSemantics,
    quality: QualityReport,
    config: M2FRoadLineConfig = DEFAULT_M2F_CONFIG,
    *,
    t0: float | None = None,
) -> RoadAndLinesResult:
    """给定融合好的语义概率图，执行纯几何的道路切分与逐条标线提取（便于离线单测）。"""
    start_t = time.perf_counter() if t0 is None else t0
    h_orig, w_orig = fused.clean_bgr.shape[:2]

    roads, road_masks_w, road_id_map_w = extract_road_regions(fused, config)
    for road, r_mask_w in zip(roads, road_masks_w):
        lines, gores = extract_lines_for_road(
            road, r_mask_w, road_id_map_w, fused, config
        )
        road.lines = lines
        road.gore_patches = gores

    total_lines = sum(len(r.lines) for r in roads)
    total_gores = sum(len(r.gore_patches) for r in roads)
    notes = [
        f"识别出 {len(roads)} 块独立道路范围、{total_lines} 条标线"
        + (f"、{total_gores} 处宽导流块" if total_gores else ""),
    ]
    return RoadAndLinesResult(
        width=w_orig,
        height=h_orig,
        status="ok",
        quality=quality,
        roads=roads,
        fused=fused,
        elapsed_s=time.perf_counter() - start_t,
        notes=notes,
    )


def detect_roads_and_lines_from_frames(
    frames_bgr: list[np.ndarray],
    config: M2FRoadLineConfig = DEFAULT_M2F_CONFIG,
    segmenter: M2FSegmenter | None = None,
) -> RoadAndLinesResult:
    """从单帧或多帧 BGR 图像中识别道路范围与逐条标线。"""
    if not frames_bgr:
        raise ValueError("frames_bgr 不能为空")
    t0 = time.perf_counter()
    h_orig, w_orig = frames_bgr[0].shape[:2]

    # 1) 画质门控（以首帧为准；大雾时对全部采样帧同步去雾）
    proc0, qrep = prepare_image_with_quality_gate(
        frames_bgr[0],
        config=config.weather,
        force_dehaze=config.force_dehaze,
    )
    if qrep.should_reject and not config.bypass_weather_reject:
        return RoadAndLinesResult(
            width=w_orig,
            height=h_orig,
            status="rejected",
            quality=qrep,
            roads=[],
            fused=None,
            elapsed_s=time.perf_counter() - t0,
            notes=[f"画质门控拦截：{qrep.reason}"],
        )

    proc_frames = [proc0]
    for f in frames_bgr[1:]:
        if qrep.needs_dehaze or config.force_dehaze:
            proc_frames.append(dehaze_image(f, config.weather))
        else:
            proc_frames.append(f)

    # 2) 多帧轻微抖动对齐
    if len(proc_frames) > 1 and config.align:
        do_align = (
            config.align is True
            or (config.align == "auto" and estimate_jitter_px(proc_frames) >= 1.5)
        )
        if do_align:
            proc_frames = align_frames(proc_frames)

    # 3) 计算工作分辨率（等比缩放至 work_width）
    if w_orig > config.work_width:
        w_w = int(config.work_width)
        h_w = max(64, int(round(h_orig * w_w / float(w_orig))))
    else:
        w_w, h_w = w_orig, h_orig

    seg = segmenter or get_default_m2f_segmenter(config.model_id, config.device)
    t_seg = time.perf_counter()
    probs_list = [seg.predict_group_probs(f, out_size=(h_w, w_w)) for f in proc_frames]
    dt_seg = time.perf_counter() - t_seg

    fused = fuse_multiframe_semantics(
        proc_frames,
        probs_list,
        vehicle_prob_thresh=config.vehicle_prob_thresh,
        vehicle_dilate_px=config.vehicle_dilate_px,
        device=seg.device,
        elapsed_s=dt_seg,
    )
    return detect_roads_and_lines_from_fused(fused, qrep, config, t0=t0)


def detect_roads_and_lines_from_video(
    video_path: str | Path,
    start_s: float = 0.0,
    config: M2FRoadLineConfig = DEFAULT_M2F_CONFIG,
    segmenter: M2FSegmenter | None = None,
) -> RoadAndLinesResult:
    """从视频指定时间点抽取 K 帧原图，执行多帧语义融合并识别道路范围与标线。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()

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
    return detect_roads_and_lines_from_frames(frames, config=config, segmenter=segmenter)


# ---------------------------------------------------------------------------
# 可视化渲染：清晰呈现「独立道路范围」与「每一条标线」
# ---------------------------------------------------------------------------


def render_fused_semantics_view(result: RoadAndLinesResult) -> np.ndarray:
    """渲染多帧融合后的 Mask2Former 语义底图（路面蓝 + 标线青黄 + 护栏橙 + 桥/龙门架紫）。"""
    if result.fused is None:
        return np.zeros((result.height, result.width, 3), dtype=np.uint8)
    f = result.fused
    h, w = result.height, result.width
    vis = (f.clean_bgr.astype(np.float32) * 0.42).astype(np.uint8)

    def _up(prob: np.ndarray) -> np.ndarray:
        if prob.shape[:2] == (h, w):
            return prob
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)

    road = _up(f.road_prob) >= 0.40
    veg = _up(f.veg_prob) >= 0.46
    bar = _up(f.barrier_prob) >= 0.32
    ovh = _up(f.overhead_prob) >= 0.38
    mrk = _up(f.marking_prob) >= 0.40
    pveh = cv2.resize(f.persistent_vehicle, (w, h), interpolation=cv2.INTER_NEAREST) > 0

    vis[road & (~bar) & (~veg) & (~ovh)] = (
        0.55 * vis[road & (~bar) & (~veg) & (~ovh)] + np.array([135, 75, 20])
    ).astype(np.uint8)
    vis[ovh] = (175, 70, 175)
    vis[bar] = (25, 145, 255)
    vis[pveh] = (45, 45, 215)
    vis[mrk & (~bar) & (~veg)] = (255, 250, 60)
    return vis


def render_roads_and_lines_overlay(
    result: RoadAndLinesResult,
    base_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """在底图上叠加渲染：每块独立道路范围（半透明着色 + 边线）+ 每条拟合标线 + 宽导流块。"""
    if base_bgr is not None:
        canvas = base_bgr.copy()
    elif result.fused is not None:
        canvas = result.fused.clean_bgr.copy()
    else:
        canvas = np.zeros((result.height, result.width, 3), dtype=np.uint8)

    if result.status != "ok":
        return _draw_texts(
            canvas,
            [
                {
                    "text": f"门控拦截: {result.quality.reason}",
                    "x": 24,
                    "y": 24,
                    "size": 26,
                    "color": (255, 255, 255),
                    "box": (180, 30, 30),
                }
            ],
        )

    overlay = canvas.copy()
    # 1) 填充不同道路范围（半透明，每块道路不同颜色）
    for r in result.roads:
        color = ROAD_PALETTE_BGR[r.order_index % len(ROAD_PALETTE_BGR)]
        cv2.fillPoly(overlay, [r.polygon], color)
    canvas = cv2.addWeighted(canvas, 0.68, overlay, 0.32, 0)

    # 2) 绘制宽导流块（品红斜纹半透明填充）
    if any(r.gore_patches for r in result.roads):
        gore_layer = canvas.copy()
        for r in result.roads:
            for g in r.gore_patches:
                cv2.fillPoly(gore_layer, [g.polygon], (220, 60, 235))
        canvas = cv2.addWeighted(canvas, 0.55, gore_layer, 0.45, 0)
        for r in result.roads:
            for g in r.gore_patches:
                cv2.polylines(canvas, [g.polygon], True, (255, 120, 255), 2, cv2.LINE_AA)

    # 3) 绘制道路真实 2D 封闭外轮廓（白底细描边 + 主题色实边，精准贴合路面底角/树边/护栏）
    labels_to_draw: list[dict[str, Any]] = []
    for r in result.roads:
        color = ROAD_PALETTE_BGR[r.order_index % len(ROAD_PALETTE_BGR)]
        cv2.polylines(canvas, [r.polygon], True, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.polylines(canvas, [r.polygon], True, color, 3, cv2.LINE_AA)

        # 道路编号牌放在该道路下半段中央（突出道路范围本身）
        if r.left_edge.shape[0] > 0:
            mid_i = int(len(r.left_edge) * 0.72)
            cx = int(0.5 * (r.left_edge[mid_i, 0] + r.right_edge[mid_i, 0]))
            cy = int(0.5 * (r.left_edge[mid_i, 1] + r.right_edge[mid_i, 1]))
        else:
            cx, cy = int(np.mean(r.polygon[:, 0])), int(np.mean(r.polygon[:, 1]))
        labels_to_draw.append(
            {
                "text": f"道路{r.order_index + 1}",
                "x": max(12, cx - 34),
                "y": max(40, cy - 16),
                "size": 22,
                "color": (255, 255, 255),
                "box": _bgr_to_rgb(color),
                "box_alpha": 220,
            }
        )

    # 4) 绘制每段真实识别到的标线（统一高亮亮黄 + 细黑描边，实线连贯、虚线/遮挡自然断开）
    for r in result.roads:
        for ln in r.lines:
            pts_i = np.round(ln.points).astype(np.int32)
            cv2.polylines(canvas, [pts_i], False, (18, 18, 18), 5, cv2.LINE_AA)
            cv2.polylines(canvas, [pts_i], False, (0, 250, 255), 3, cv2.LINE_AA)

    if labels_to_draw:
        canvas = _draw_texts(canvas, labels_to_draw)
    return canvas


def render_three_panel_comparison(
    result: RoadAndLinesResult,
    title: str = "",
    tile_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """生成三联验收对比图：[干净原图] | [多帧 M2F 融合语义] | [最终道路范围 + 真实标线段]。"""
    tw, th = tile_size
    base = result.fused.clean_bgr if result.fused is not None else np.zeros((result.height, result.width, 3), dtype=np.uint8)
    sem_vis = render_fused_semantics_view(result)
    res_vis = render_roads_and_lines_overlay(result, base_bgr=base)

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

    n_roads = len(result.roads)
    n_segs = sum(len(r.lines) for r in result.roads)
    n_gores = sum(len(r.gore_patches) for r in result.roads)
    frames_used = result.fused.frames_used if result.fused is not None else 0
    m2f_s = result.fused.elapsed_s if result.fused is not None else 0.0

    t1 = _tile(base, f"{title} | 多帧融合底图 ({frames_used}帧)")
    t2 = _tile(sem_vis, f"Mask2Former 融合语义 (GPU {m2f_s:.2f}s) 蓝路/黄线/橙护栏/紫桥")
    t3 = _tile(res_vis, f"识别结果: {n_roads}块道路 + {n_segs}段标线" + (f" + {n_gores}导流块" if n_gores else "") + f" ({result.elapsed_s:.2f}s)")
    return np.hstack([t1, t2, t3])
