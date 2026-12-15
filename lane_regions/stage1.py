"""Stage 1：5 秒快速冷启动车道区域标定流水线。

核心流程（摆脱单消失点直线射线与硬颜色阈值限制）：
1. 天气/画质门控 + 雾天暗通道去雾增强（weather.py）；
2. YOLO11n 前景掩码时域中值去车（vehicle_removal/masked_median.py）；
3. 轻量 SegFormer 道路/绿化带/护栏语义分割 + 导流线/鱼骨线解耦（semantic.py）；
4. 逐行扫描走廊追踪 + 惩罚三次 B-Spline 曲线拟合 + 归一化横向坐标 u∈[0,1]
   车道线/应急车道/匝道切分 + 透视单调保序约束 → 输出 v1 区域配置与诊断图。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vehicle_removal import (
    DEFAULT_DURATION_S,
    MaskedRemovalResult,
    VehicleDetection,
    detections_to_foreground_mask,
    remove_vehicles_masked,
    save_image,
)

from .semantic import (
    CS_SIDEWALK,
    CS_VEGETATION,
    SemanticMap,
    analyze_scene_semantics,
)
from .visualization import _draw_texts
from .weather import (
    DEFAULT_WEATHER_CONFIG,
    QualityReport,
    WeatherQualityConfig,
    assess_image_quality,
    prepare_image_with_quality_gate,
)

# 区域配色（BGR），与 classic 模块保持一致并新增匝道配色
STAGE1_REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "main_road": (235, 125, 35),
    "left_main_road": (235, 125, 35),
    "left_emergency_lane": (40, 170, 245),
    "right_main_road": (75, 185, 65),
    "right_emergency_lane": (205, 85, 225),
    "left_ramp": (180, 200, 45),
    "right_ramp": (180, 200, 45),
}

STAGE1_REGION_NAMES: dict[str, str] = {
    "main_road": "主行车道",
    "left_main_road": "左幅行车道",
    "left_emergency_lane": "左幅应急车道",
    "right_main_road": "右幅行车道",
    "right_emergency_lane": "右幅应急车道",
    "left_ramp": "左侧匝道",
    "right_ramp": "右侧匝道",
}


@dataclass(frozen=True)
class Stage1Config:
    """Stage 1 冷启动标定参数。"""

    # 1) 天气与去雾门控
    weather: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG
    force_dehaze: bool = False
    bypass_weather_reject: bool = False

    # 2) 前景掩码去车
    duration_s: float = DEFAULT_DURATION_S
    frame_step: int = 6
    max_frames: int = 16
    use_masked_removal: bool = True
    align: bool | str = "auto"

    # 3) 轻量语义分割与导流线解耦
    segformer_variant: str = "b2_quantized"
    road_prob_threshold: float = 0.42
    barrier_prob_threshold: float = 0.35
    tophat_threshold: int = 22

    # 4) 逐行扫描与 B-Spline 走廊重建
    reference_width: int = 1280
    scan_row_step: int = 2
    scan_top_ratio: float = 0.06
    corridor_min_area_ratio: float = 0.015
    corridor_min_height_ratio: float = 0.14
    gore_split_min_area_ratio: float = 0.004
    max_gantry_gap_ratio: float = 0.12
    bspline_num_knots: int = 7
    bspline_smoothness: float = 15.0
    effective_main_width_px: float = 40.0
    far_min_width_px: float = 18.0
    polygon_simplify_px: float = 1.5

    # 5) 归一化横向坐标 u∈[0,1] 车道线与应急车道切分
    u_bins: int = 160
    u_peak_min_sep: float = 0.115
    u_solid_occupancy_min: float = 0.42
    u_dashed_occupancy_min: float = 0.12
    shoulder_u_min: float = 0.06
    shoulder_u_max: float = 0.38
    shoulder_width_min_lane_ratio: float = 0.22
    shoulder_width_max_lane_ratio: float = 1.45
    emergency_min_area_ratio: float = 0.015

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_STAGE1_CONFIG = Stage1Config()


# ---------------------------------------------------------------------------
# 纯 NumPy 惩罚三次 B-Spline 与单调保序约束
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BSplineCurve:
    """一维三次 B-Spline 曲线 x(y)，支持任意 y 序列求值。"""

    y_min: float
    y_max: float
    knots: np.ndarray
    coeffs: np.ndarray
    degree: int = 3

    def x_at(self, y: float | np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        scalar = y_arr.ndim == 0
        y_flat = np.clip(y_arr.reshape(-1), self.y_min, self.y_max)
        basis = _bspline_basis_matrix(y_flat, self.knots, self.degree)
        vals = basis @ self.coeffs
        if scalar:
            return float(vals[0])  # type: ignore[return-value]
        return vals.reshape(y_arr.shape)


def _bspline_basis_matrix(
    ys: np.ndarray,
    knots: np.ndarray,
    degree: int = 3,
) -> np.ndarray:
    """用 Cox-de Boor 递推计算钳位 B-Spline 基矩阵 (N, M)。"""
    n_pts = ys.shape[0]
    n_basis = knots.shape[0] - degree - 1
    y_max = knots[-1]

    # 0 阶基
    b = np.zeros((n_pts, knots.shape[0] - 1), dtype=np.float64)
    for i in range(knots.shape[0] - 1):
        left, right = knots[i], knots[i + 1]
        if right > left:
            if right == y_max:
                b[:, i] = ((ys >= left) & (ys <= right)).astype(np.float64)
            else:
                b[:, i] = ((ys >= left) & (ys < right)).astype(np.float64)

    # 递推至 degree 阶
    for k in range(1, degree + 1):
        b_next = np.zeros((n_pts, knots.shape[0] - 1 - k), dtype=np.float64)
        for i in range(b_next.shape[1]):
            denom1 = knots[i + k] - knots[i]
            denom2 = knots[i + k + 1] - knots[i + 1]
            term1 = ((ys - knots[i]) / denom1) * b[:, i] if denom1 > 1e-12 else 0.0
            term2 = (
                ((knots[i + k + 1] - ys) / denom2) * b[:, i + 1]
                if denom2 > 1e-12
                else 0.0
            )
            b_next[:, i] = term1 + term2
        b = b_next

    return b[:, :n_basis]


def fit_bspline_curve(
    ys: np.ndarray,
    xs: np.ndarray,
    y_min: float,
    y_max: float,
    *,
    weights: np.ndarray | None = None,
    num_knots: int = 7,
    smoothness: float = 60.0,
    irls_iters: int = 2,
    huber_delta: float = 12.0,
) -> BSplineCurve:
    """拟合带二阶差分平滑惩罚与 Huber 鲁棒加权的三次 B-Spline 曲线 x(y)。"""
    ys_f = np.asarray(ys, dtype=np.float64).reshape(-1)
    xs_f = np.asarray(xs, dtype=np.float64).reshape(-1)
    if ys_f.size == 0 or y_max <= y_min + 1.0:
        c_val = float(np.median(xs_f)) if xs_f.size else 0.0
        knots = np.array([y_min, y_min, y_min, y_min, y_max, y_max, y_max, y_max], dtype=np.float64)
        return BSplineCurve(y_min, y_max, knots, np.full(4, c_val, dtype=np.float64))

    w_base = (
        np.ones_like(ys_f, dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 1e-4)
    )

    # 样本极少时自动降低内部节点数，退化为稳定低阶曲线
    eff_knots = max(1, min(int(num_knots), max(1, ys_f.size // 8)))
    interior = np.linspace(y_min, y_max, eff_knots + 2)[1:-1]
    knots = np.concatenate(
        [
            np.full(4, y_min, dtype=np.float64),
            interior,
            np.full(4, y_max, dtype=np.float64),
        ]
    )
    m = knots.shape[0] - 4

    b = _bspline_basis_matrix(np.clip(ys_f, y_min, y_max), knots, degree=3)
    # 基于 Greville 节点坐标的精确二阶差商平滑矩阵：
    # 对任意直线零惩罚（彻底消除钳位节点端点内拉偏移），同时平滑弯道高阶抖动
    if m >= 3:
        greville = np.array(
            [(knots[i + 1] + knots[i + 2] + knots[i + 3]) / 3.0 for i in range(m)],
            dtype=np.float64,
        )
        scale_g = max(1.0, (y_max - y_min) / float(max(1, eff_knots + 1)))
        d2 = np.zeros((m - 2, m), dtype=np.float64)
        for i in range(m - 2):
            h0 = max(1e-6, (greville[i + 1] - greville[i]) / scale_g)
            h1 = max(1e-6, (greville[i + 2] - greville[i + 1]) / scale_g)
            d2[i, i] = 1.0 / h0
            d2[i, i + 1] = -(1.0 / h0 + 1.0 / h1)
            d2[i, i + 2] = 1.0 / h1
        reg = float(smoothness) * (d2.T @ d2) + 1e-6 * np.eye(m, dtype=np.float64)
    else:
        reg = 1e-6 * np.eye(m, dtype=np.float64)

    w = w_base.copy()
    coeffs = np.zeros(m, dtype=np.float64)
    for _ in range(max(1, int(irls_iters))):
        bw = b * w[:, None]
        lhs = bw.T @ b + reg
        rhs = bw.T @ xs_f
        try:
            coeffs = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        pred = b @ coeffs
        resid = np.abs(xs_f - pred)
        huber = np.where(resid <= huber_delta, 1.0, huber_delta / np.maximum(resid, 1e-6))
        w = w_base * huber

    return BSplineCurve(y_min=float(y_min), y_max=float(y_max), knots=knots, coeffs=coeffs)


def _isotonic_non_decreasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Pool Adjacent Violators (PAVA) 一维非递减保序回归，保证远→近路宽单调不倒挂。"""
    n = len(values)
    if n <= 1:
        return values.copy()
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    # 块列表：[sum_wy, sum_w, count]
    blocks: list[list[float]] = []
    for i in range(n):
        blocks.append([float(values[i]) * float(w[i]), float(w[i]), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / max(blocks[-2][1], 1e-9)
            curr_mean = blocks[-1][0] / max(blocks[-1][1], 1e-9)
            if prev_mean > curr_mean:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks[-2][2] += blocks[-1][2]
                blocks.pop()
            else:
                break
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for sum_wy, sum_w, cnt in blocks:
        c = int(cnt)
        out[pos : pos + c] = sum_wy / max(sum_w, 1e-9)
        pos += c
    return out


# ---------------------------------------------------------------------------
# 逐行走廊追踪与多路幅分类
# ---------------------------------------------------------------------------


@dataclass
class RawCorridorTrack:
    """逐行扫描追踪得到的单条物理道路走廊。"""

    track_id: int
    rows: list[int] = field(default_factory=list)
    x_lefts: list[float] = field(default_factory=list)
    x_rights: list[float] = field(default_factory=list)
    role: str = "unknown"  # left / right / single / left_ramp / right_ramp

    @property
    def y_top(self) -> int:
        return min(self.rows)

    @property
    def y_bottom(self) -> int:
        return max(self.rows)

    @property
    def area_estimate(self) -> float:
        if len(self.rows) < 2:
            return 0.0
        ys = np.asarray(self.rows, dtype=np.float64)
        ws = np.asarray(self.x_rights, dtype=np.float64) - np.asarray(self.x_lefts, dtype=np.float64)
        order = np.argsort(ys)
        ys = ys[order]
        ws = ws[order]
        dy = np.diff(ys)
        return float(np.sum(0.5 * (ws[:-1] + ws[1:]) * dy))

    @property
    def lower_center_x(self) -> float:
        ys = np.asarray(self.rows, dtype=np.float64)
        cs = 0.5 * (np.asarray(self.x_lefts) + np.asarray(self.x_rights))
        y_cut = float(np.percentile(ys, 65))
        sel = cs[ys >= y_cut]
        return float(np.median(sel)) if sel.size else float(np.median(cs))

    def predict_at(self, y: int) -> tuple[float, float]:
        """用最近若干行闭式线性外推在 y 处的 (x_l, x_r)，零 polyfit 开销。"""
        k = min(len(self.rows), 10)
        if k < 3:
            return float(self.x_lefts[-1]), float(self.x_rights[-1])
        y0 = float(self.rows[-k])
        y1 = float(self.rows[-1])
        dy = y1 - y0
        if abs(dy) < 2.0:
            return float(self.x_lefts[-1]), float(self.x_rights[-1])
        sl_l = (float(self.x_lefts[-1]) - float(self.x_lefts[-k])) / dy
        sl_r = (float(self.x_rights[-1]) - float(self.x_rights[-k])) / dy
        step = float(y) - y1
        return float(self.x_lefts[-1]) + sl_l * step, float(self.x_rights[-1]) + sl_r * step


def _runs_1d(
    binary_row: np.ndarray,
    min_width: int,
    barrier_row: np.ndarray | None = None,
    max_non_barrier_gap: int = 18,
) -> list[tuple[int, int]]:
    xs = np.flatnonzero(binary_row)
    if xs.size == 0:
        return []
    breaks = np.where(np.diff(xs) > 3)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [xs.size - 1]))
    raw_runs = [(int(xs[s]), int(xs[e])) for s, e in zip(starts, ends)]

    # 合并路幅内部不含任何硬阻断/导流线的微小空洞（如滞留车影缺口），防止同幅被意外切碎
    if len(raw_runs) >= 2 and barrier_row is not None:
        merged: list[tuple[int, int]] = [raw_runs[0]]
        for rx0, rx1 in raw_runs[1:]:
            prev_x0, prev_x1 = merged[-1]
            gap = rx0 - prev_x1 - 1
            if gap <= max_non_barrier_gap and not np.any(barrier_row[prev_x1 + 1 : rx0]):
                merged[-1] = (prev_x0, rx1)
            else:
                merged.append((rx0, rx1))
        raw_runs = merged

    return [(x0, x1) for x0, x1 in raw_runs if x1 - x0 + 1 >= min_width]


def _separator_type_between(
    track_a: RawCorridorTrack,
    track_b: RawCorridorTrack,
    sem: SemanticMap,
) -> dict[str, float]:
    """分析左右相邻两条走廊之间隔离带的语义组成（植被绿化带 vs 导流线/水泥岛）。"""
    # 确保 a 在左、b 在右
    if track_a.lower_center_x > track_b.lower_center_x:
        track_a, track_b = track_b, track_a
    map_a = {r: (xl, xr) for r, xl, xr in zip(track_a.rows, track_a.x_lefts, track_a.x_rights)}
    map_b = {r: (xl, xr) for r, xl, xr in zip(track_b.rows, track_b.x_lefts, track_b.x_rights)}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"veg_ratio": 0.0, "gore_ratio": 0.0, "sidewalk_ratio": 0.0, "gap_px": 0.0}

    veg_hits = 0
    gore_hits = 0
    sw_hits = 0
    total_px = 0
    gaps: list[float] = []
    for y in common[::2]:
        x0 = int(round(map_a[y][1]))
        x1 = int(round(map_b[y][0]))
        if x1 <= x0 + 2:
            continue
        gaps.append(float(x1 - x0))
        sl_cls = sem.class_map[y, x0:x1]
        sl_gore = sem.gore_mask[y, x0:x1]
        n = x1 - x0
        total_px += n
        veg_hits += int(np.count_nonzero(sl_cls == CS_VEGETATION))
        sw_hits += int(np.count_nonzero(sl_cls == CS_SIDEWALK))
        gore_hits += int(np.count_nonzero(sl_gore > 0))

    denom = float(max(1, total_px))
    return {
        "veg_ratio": veg_hits / denom,
        "gore_ratio": gore_hits / denom,
        "sidewalk_ratio": sw_hits / denom,
        "gap_px": float(np.median(gaps)) if gaps else 0.0,
    }


def extract_road_corridors(
    sem: SemanticMap,
    config: Stage1Config = DEFAULT_STAGE1_CONFIG,
) -> list[RawCorridorTrack]:
    """自底向上逐行扫描追踪所有物理分离的道路走廊，并区分主路双幅与匝道。"""
    height, width = sem.drivable_mask.shape[:2]
    corridor_mask = sem.drivable_mask.copy()

    # 1) 仅扣除位于路面“内部”的大块导流带/鱼骨线（左右两侧均有真实沥青路面），
    # 避免路侧边缘护栏触发的红条啃噬外侧应急车道（如 6.mp4 左护栏）
    gore_min_area = int(config.gore_split_min_area_ratio * height * width)
    gore_split = np.zeros_like(corridor_mask)
    if np.count_nonzero(sem.gore_mask) > 0:
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(
            sem.gore_mask, connectivity=8
        )
        probe_dx = max(18, int(round(0.025 * width)))
        for idx in range(1, g_num):
            if int(g_stats[idx, cv2.CC_STAT_AREA]) < gore_min_area:
                continue
            gx = int(g_stats[idx, cv2.CC_STAT_LEFT])
            gy = int(g_stats[idx, cv2.CC_STAT_TOP])
            gw = int(g_stats[idx, cv2.CC_STAT_WIDTH])
            gh = int(g_stats[idx, cv2.CC_STAT_HEIGHT])
            comp = g_labels == idx
            # 抽样检查该导流带左侧和右侧是否均存在真实可行驶路面（内部分隔物）
            sample_ys = np.linspace(gy + 2, gy + gh - 3, min(15, max(3, gh // 8))).astype(int)
            left_road_hits = 0
            right_road_hits = 0
            for sy in sample_ys:
                cxs = np.flatnonzero(comp[sy])
                if cxs.size == 0:
                    continue
                lx0, lx1 = max(0, int(cxs[0]) - probe_dx), int(cxs[0])
                rx0, rx1 = int(cxs[-1]) + 1, min(width, int(cxs[-1]) + 1 + probe_dx)
                if lx1 > lx0 and np.count_nonzero(sem.drivable_mask[sy, lx0:lx1]) >= 4:
                    left_road_hits += 1
                if rx1 > rx0 and np.count_nonzero(sem.drivable_mask[sy, rx0:rx1]) >= 4:
                    right_road_hits += 1
            if left_road_hits >= 3 and right_road_hits >= 3:
                gore_split[comp] = 255

        if np.count_nonzero(gore_split) > 0:
            corridor_mask = cv2.bitwise_and(corridor_mask, cv2.bitwise_not(gore_split))

    hard_split_mask = cv2.bitwise_or(sem.barrier_mask, gore_split)
    corridor_mask = cv2.bitwise_and(corridor_mask, cv2.bitwise_not(sem.barrier_mask))

    min_run_w = max(14, int(round(0.012 * width)))
    max_gap_px = max(12, int(round(config.max_gantry_gap_ratio * height)))
    max_inner_gap = max(14, int(round(0.016 * width)))
    y_stop = max(4, int(round(config.scan_top_ratio * height)))
    mature_rows_min = max(22, int(round(0.055 * height / max(1, int(config.scan_row_step)))))

    active: list[RawCorridorTrack] = []
    finished: list[RawCorridorTrack] = []
    next_id = 1

    for y in range(height - 1, y_stop - 1, -max(1, int(config.scan_row_step))):
        still_active: list[RawCorridorTrack] = []
        for tr in active:
            if tr.rows[-1] - y <= max_gap_px:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

        runs = _runs_1d(
            corridor_mask[y] > 0,
            min_run_w,
            barrier_row=hard_split_mask[y] > 0,
            max_non_barrier_gap=max_inner_gap,
        )
        if not runs:
            continue

        # 仅当两条“已经稳定追踪足够高度（mature）”且此前之间存在真实隔离带的走廊
        # 在远端地平线附近短暂粘连时才按预测边界劈分；绝不因路边小缺口新生短轨迹把主路劈成两半！
        split_runs: list[tuple[int, int]] = []
        for rx0, rx1 in runs:
            mature_overlaps: list[tuple[float, RawCorridorTrack]] = []
            for tr in active:
                if tr.rows[-1] - y > 14 or len(tr.rows) < mature_rows_min:
                    continue
                px0, px1 = tr.predict_at(y)
                ov = min(rx1, px1) - max(rx0, px0)
                if ov > max(6.0, 0.25 * min(rx1 - rx0, max(1.0, px1 - px0))):
                    mature_overlaps.append((0.5 * (px0 + px1), tr))
            if len(mature_overlaps) >= 2:
                mature_overlaps.sort(key=lambda item: item[0])
                cuts = [rx0]
                for idx_t in range(len(mature_overlaps) - 1):
                    _, tr_l = mature_overlaps[idx_t]
                    _, tr_r = mature_overlaps[idx_t + 1]
                    _, pl_r = tr_l.predict_at(y)
                    pr_l, _ = tr_r.predict_at(y)
                    cut_x = int(round(0.5 * (pl_r + pr_l)))
                    cut_x = max(cuts[-1] + 2, min(rx1 - 2, cut_x))
                    cuts.append(cut_x)
                cuts.append(rx1)
                for idx_c in range(len(cuts) - 1):
                    if cuts[idx_c + 1] - cuts[idx_c] >= min_run_w:
                        split_runs.append((cuts[idx_c], cuts[idx_c + 1]))
            else:
                split_runs.append((rx0, rx1))

        # 贪心按重叠度（优先保留已成熟主轨迹）把 split_runs 匹配到 active 走廊
        matched_tracks: set[int] = set()
        used_runs: set[int] = set()
        candidates: list[tuple[float, int, int]] = []
        for r_idx, (rx0, rx1) in enumerate(split_runs):
            rw = float(rx1 - rx0 + 1)
            for t_idx, tr in enumerate(active):
                dy = tr.rows[-1] - y
                px0, px1 = tr.predict_at(y)
                last_w = max(1.0, tr.x_rights[-1] - tr.x_lefts[-1])
                ov = min(rx1, px1) - max(rx0, px0)
                if dy <= 12:
                    if ov <= 0:
                        continue
                    if rw > 2.2 * last_w and len(tr.rows) >= 12 and last_w >= 40.0:
                        continue
                    iou = ov / max(1.0, max(rx1, px1) - min(rx0, px0))
                    # 优先让历史更长的稳定轨迹延续，防止短小支岔抢走主路 run
                    bonus = 0.25 if len(tr.rows) >= mature_rows_min else 0.0
                    candidates.append((iou + bonus, t_idx, r_idx))
                else:
                    if ov <= 0:
                        continue
                    if rw > 1.18 * last_w:
                        continue
                    rc = 0.5 * (rx0 + rx1)
                    pc = 0.5 * (px0 + px1)
                    if abs(rc - pc) > max(24.0, 0.75 * last_w):
                        continue
                    iou = ov / max(1.0, max(rx1, px1) - min(rx0, px0))
                    candidates.append((iou * 0.85, t_idx, r_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, t_idx, r_idx in candidates:
            if t_idx in matched_tracks or r_idx in used_runs:
                continue
            matched_tracks.add(t_idx)
            used_runs.add(r_idx)
            rx0, rx1 = split_runs[r_idx]
            tr = active[t_idx]
            tr.rows.append(y)
            tr.x_lefts.append(float(rx0))
            tr.x_rights.append(float(rx1))

        # 未匹配的 run 开启新走廊
        for r_idx, (rx0, rx1) in enumerate(split_runs):
            if r_idx in used_runs:
                continue
            tr = RawCorridorTrack(track_id=next_id)
            next_id += 1
            tr.rows.append(y)
            tr.x_lefts.append(float(rx0))
            tr.x_rights.append(float(rx1))
            active.append(tr)

    all_tracks = finished + active
    min_area = config.corridor_min_area_ratio * height * width
    min_span = config.corridor_min_height_ratio * height

    valid_tracks: list[RawCorridorTrack] = []
    for tr in all_tracks:
        if len(tr.rows) < 8:
            continue
        if (tr.y_bottom - tr.y_top) < min_span:
            continue
        if tr.area_estimate < min_area:
            continue
        valid_tracks.append(tr)

    # 若严格阈值过滤后为空，降级保留面积最大的那条走廊
    if not valid_tracks and all_tracks:
        best = max(all_tracks, key=lambda t: t.area_estimate)
        if best.area_estimate >= 0.005 * height * width:
            valid_tracks = [best]

    valid_tracks.sort(key=lambda t: t.lower_center_x)

    # 分配走廊角色：单幅 / 双幅 / 单幅+匝道 / 双幅+匝道
    if len(valid_tracks) == 1:
        valid_tracks[0].role = "single"
        return valid_tracks
    if len(valid_tracks) == 2:
        sep = _separator_type_between(valid_tracks[0], valid_tracks[1], sem)
        area0 = valid_tracks[0].area_estimate
        area1 = valid_tracks[1].area_estimate
        # 若两条走廊之间是鱼骨导流线（无植被隔离）且面积悬殊（>2.5倍），则为“主路 + 匝道”（如 mix_s2）
        if sep["gore_ratio"] >= 0.35 and sep["veg_ratio"] < 0.08 and max(area0, area1) >= 2.5 * min(area0, area1):
            if area0 >= area1:
                valid_tracks[0].role = "single"
                valid_tracks[1].role = "right_ramp"
            else:
                valid_tracks[0].role = "left_ramp"
                valid_tracks[1].role = "single"
        else:
            valid_tracks[0].role = "left"
            valid_tracks[1].role = "right"
        return valid_tracks

    # >=3 条走廊时：取面积前三按从左到右排列，利用“绿化带隔离 vs 导流线/水泥岛隔离”区分主路双幅与匝道
    top3 = sorted(
        sorted(valid_tracks, key=lambda t: t.area_estimate, reverse=True)[:3],
        key=lambda t: t.lower_center_x,
    )
    sep_01 = _separator_type_between(top3[0], top3[1], sem)
    sep_12 = _separator_type_between(top3[1], top3[2], sem)

    # 判断哪一对之间是“导流线/水泥岛”（匝道分隔），哪一对之间是“中央绿化带”（双幅主路分隔）
    score_01_ramp = sep_01["gore_ratio"] * 2.5 + sep_01["sidewalk_ratio"] - sep_01["veg_ratio"] * 1.5
    score_12_ramp = sep_12["gore_ratio"] * 2.5 + sep_12["sidewalk_ratio"] - sep_12["veg_ratio"] * 1.5

    if score_12_ramp >= score_01_ramp:
        # 若第三条浮在半空且与主路之间既无明显导流线也无水泥岛（例如被静止大货车截断的远端碎片），不误报为匝道
        if (
            top3[2].y_bottom < int(0.88 * height)
            and sep_12["gore_ratio"] < 0.20
            and sep_12["sidewalk_ratio"] < 0.15
        ):
            top3[0].role = "left"
            top3[1].role = "right"
            return [top3[0], top3[1]]
        top3[0].role = "left"
        top3[1].role = "right"
        top3[2].role = "right_ramp"
    else:
        if (
            top3[0].y_bottom < int(0.88 * height)
            and sep_01["gore_ratio"] < 0.20
            and sep_01["sidewalk_ratio"] < 0.15
        ):
            top3[1].role = "left"
            top3[2].role = "right"
            return [top3[1], top3[2]]
        top3[0].role = "left_ramp"
        top3[1].role = "left"
        top3[2].role = "right"

    return top3


# ---------------------------------------------------------------------------
# 单走廊 B-Spline 拟合 + 归一化 u∈[0,1] 车道线/应急车道提取
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorridorGeometry:
    """单条道路走廊的平滑曲线边界与车道切分结果。"""

    role: str
    y_top: int
    y_bottom: int
    y_eff: int
    ys: np.ndarray
    x_road_left: np.ndarray
    x_road_right: np.ndarray
    x_main_left: np.ndarray
    x_main_right: np.ndarray
    dividers: tuple[np.ndarray, ...]
    lane_count: int
    has_left_emergency: bool
    has_right_emergency: bool
    u_hist: np.ndarray
    u_peaks: tuple[dict[str, Any], ...]


def _extrapolate_clipped_edge(
    ys_all: np.ndarray,
    xs_raw: np.ndarray,
    is_clipped: np.ndarray,
    y_min: float,
    y_max: float,
    config: Stage1Config,
) -> np.ndarray:
    """对存在图像左右边裁剪的斜向路边，先仅在未裁剪段拟合 B-Spline，再沿末端切线平滑外延。"""
    unclipped = ~is_clipped
    if np.count_nonzero(unclipped) < 6:
        curve = fit_bspline_curve(
            ys_all,
            xs_raw,
            y_min,
            y_max,
            num_knots=config.bspline_num_knots,
            smoothness=config.bspline_smoothness,
        )
        return curve.x_at(ys_all)

    u_ys = ys_all[unclipped]
    u_xs = xs_raw[unclipped]
    uy_min, uy_max = float(u_ys.min()), float(u_ys.max())
    curve = fit_bspline_curve(
        u_ys,
        u_xs,
        uy_min,
        uy_max,
        num_knots=config.bspline_num_knots,
        smoothness=config.bspline_smoothness,
    )
    out = curve.x_at(np.clip(ys_all, uy_min, uy_max))

    # 对下方被左右画边裁掉的行，用未裁剪底端局部斜率线性外延（保留真实未裁剪路宽，使 u 坐标恒定！）
    below = ys_all > uy_max
    if np.any(below):
        y_tail = np.linspace(max(uy_min, uy_max - 40.0), uy_max, 10)
        x_tail = curve.x_at(y_tail)
        slope = float(np.polyfit(y_tail, x_tail, 1)[0])
        x_end = float(curve.x_at(uy_max))
        out[below] = x_end + slope * (ys_all[below] - uy_max)

    above = ys_all < uy_min
    if np.any(above):
        y_head = np.linspace(uy_min, min(uy_max, uy_min + 40.0), 10)
        x_head = curve.x_at(y_head)
        slope = float(np.polyfit(y_head, x_head, 1)[0])
        x_start = float(curve.x_at(uy_min))
        out[above] = x_start + slope * (ys_all[above] - uy_min)

    return out


def _detect_u_peaks(
    u_hist: np.ndarray,
    *,
    min_sep_bins: int,
    min_ratio: float = 0.16,
) -> list[int]:
    """在平滑后的 1D 归一化横向直方图上提取局部峰索引。"""
    max_val = float(u_hist.max())
    if max_val <= 1e-6:
        return []
    thr = max_val * min_ratio
    raw_peaks: list[tuple[float, int]] = []
    n = len(u_hist)
    for i in range(1, n - 1):
        if u_hist[i] >= thr and u_hist[i] >= u_hist[i - 1] and u_hist[i] >= u_hist[i + 1]:
            raw_peaks.append((float(u_hist[i]), i))
    raw_peaks.sort(key=lambda item: item[0], reverse=True)
    selected: list[int] = []
    for _, idx in raw_peaks:
        if all(abs(idx - prev) >= min_sep_bins for prev in selected):
            selected.append(idx)
    selected.sort()
    return selected


def _refine_line_bspline(
    ys: np.ndarray,
    x_unclipped_l: np.ndarray,
    w_unclipped: np.ndarray,
    u_target: float,
    marking_mask: np.ndarray,
    occluded_mask: np.ndarray | None,
    config: Stage1Config,
) -> np.ndarray:
    """围绕归一化候选线 u_target 收集真实标线质心，拟合平滑 B-Spline；缺标线处平滑跟随走廊比例。"""
    height, width = marking_mask.shape[:2]
    x_prior = x_unclipped_l + u_target * w_unclipped
    sample_ys: list[float] = []
    sample_xs: list[float] = []
    sample_ws: list[float] = []

    for idx in range(0, len(ys), 2):
        y = int(ys[idx])
        xp = float(x_prior[idx])
        if xp < 4 or xp >= width - 4:
            continue
        if occluded_mask is not None and occluded_mask[y, int(round(xp))] > 0:
            continue
        half = max(5, int(round(0.035 * w_unclipped[idx])))
        x0 = max(0, int(round(xp)) - half)
        x1 = min(width, int(round(xp)) + half + 1)
        hits = np.flatnonzero(marking_mask[y, x0:x1] > 0)
        if hits.size > 0:
            cx = float(x0 + np.mean(hits))
            sample_ys.append(float(y))
            sample_xs.append(cx)
            sample_ws.append(1.5)

    # 若标线命中太少，直接采用平滑比例轨迹
    if len(sample_ys) < 10:
        return x_prior

    # 把标线偏移量 delta(y) = x_mark(y) - x_prior(y) 用强平滑 B-Spline 拟合，
    # 既紧贴真实白线，又在无标线/远景段自动平滑回落到走廊比例，永不飞出路面！
    s_ys = np.asarray(sample_ys, dtype=np.float64)
    s_prior = np.interp(s_ys, ys, x_prior)
    s_delta = np.asarray(sample_xs, dtype=np.float64) - s_prior
    delta_curve = fit_bspline_curve(
        s_ys,
        s_delta,
        float(ys[0]),
        float(ys[-1]),
        weights=np.asarray(sample_ws, dtype=np.float64),
        num_knots=max(3, config.bspline_num_knots - 2),
        smoothness=config.bspline_smoothness * 2.5,
    )
    delta_eval = delta_curve.x_at(ys)
    # 限制修正量不超过当前路宽的 ±7%，防止远景外推失控
    max_shift = np.maximum(6.0, 0.07 * w_unclipped)
    delta_eval = np.clip(delta_eval, -max_shift, max_shift)
    return x_prior + delta_eval


def fit_corridor_geometry(
    track: RawCorridorTrack,
    sem: SemanticMap,
    occluded_mask: np.ndarray | None,
    config: Stage1Config = DEFAULT_STAGE1_CONFIG,
) -> CorridorGeometry | None:
    """对单条走廊执行 B-Spline 边界拟合、单调路宽约束与归一化 u 车道切分。"""
    height, width = sem.drivable_mask.shape[:2]
    scale_w = width / float(max(160, config.reference_width))
    far_min_w = config.far_min_width_px * scale_w
    eff_min_w = config.effective_main_width_px * scale_w

    order = np.argsort(track.rows)
    ys_raw = np.asarray(track.rows, dtype=np.float64)[order]
    xl_raw = np.asarray(track.x_lefts, dtype=np.float64)[order]
    xr_raw = np.asarray(track.x_rights, dtype=np.float64)[order]

    # 1) 剔除顶部极窄噪声尾巴（路宽 < far_min_w）
    w_raw = xr_raw - xl_raw
    valid_w = w_raw >= far_min_w
    if np.count_nonzero(valid_w) < 6:
        return None
    first_valid = int(np.flatnonzero(valid_w)[0])
    ys_raw = ys_raw[first_valid:]
    xl_raw = xl_raw[first_valid:]
    xr_raw = xr_raw[first_valid:]

    y_top = int(round(ys_raw[0]))
    y_bot = int(round(ys_raw[-1]))
    if y_bot - y_top < 16:
        return None

    # 2) 对左右边分别执行去裁剪 B-Spline 拟合，得到连续致密行坐标 ys
    ys_dense = np.arange(y_top, y_bot + 1, dtype=np.float64)
    left_clipped = xl_raw <= 5.0
    right_clipped = xr_raw >= float(width - 6)

    xl_unclip_raw = _extrapolate_clipped_edge(
        ys_raw, xl_raw, left_clipped, float(y_top), float(y_bot), config
    )
    xr_unclip_raw = _extrapolate_clipped_edge(
        ys_raw, xr_raw, right_clipped, float(y_top), float(y_bot), config
    )

    # 用中心线 + 保序单调路宽重建未裁剪边界：保证远→近严格不交叉、不倒挂！
    cx_raw = 0.5 * (xl_unclip_raw + xr_unclip_raw)
    w_unclip_raw = np.maximum(far_min_w, xr_unclip_raw - xl_unclip_raw)
    w_mono_raw = _isotonic_non_decreasing(w_unclip_raw)

    cx_curve = fit_bspline_curve(
        ys_raw,
        cx_raw,
        float(y_top),
        float(y_bot),
        num_knots=config.bspline_num_knots,
        smoothness=config.bspline_smoothness,
    )
    w_curve = fit_bspline_curve(
        ys_raw,
        w_mono_raw,
        float(y_top),
        float(y_bot),
        num_knots=config.bspline_num_knots,
        smoothness=config.bspline_smoothness * 1.5,
    )

    cx_dense = cx_curve.x_at(ys_dense)
    w_dense = np.maximum(far_min_w, _isotonic_non_decreasing(w_curve.x_at(ys_dense)))
    x_unclip_l = cx_dense - 0.5 * w_dense
    x_unclip_r = cx_dense + 0.5 * w_dense

    # 画面裁剪版路缘边界
    x_road_l = np.clip(x_unclip_l, 0.0, float(width - 1))
    x_road_r = np.clip(x_unclip_r, 0.0, float(width - 1))

    # 3) 归一化横向坐标 u ∈ [0, 1] 标线投影直方图
    u_bins = int(config.u_bins)
    u_hist = np.zeros(u_bins, dtype=np.float64)
    row_step = 2
    for idx in range(0, len(ys_dense), row_step):
        y = int(ys_dense[idx])
        xl_u = float(x_unclip_l[idx])
        wu = float(w_dense[idx])
        if wu < max(30.0, far_min_w * 1.5):
            continue
        x0 = max(0, int(math.floor(x_road_l[idx])))
        x1 = min(width, int(math.ceil(x_road_r[idx])) + 1)
        if x1 <= x0 + 4:
            continue
        mark_xs = np.flatnonzero(sem.marking_mask[y, x0:x1] > 0)
        if mark_xs.size == 0:
            continue
        xs_abs = mark_xs.astype(np.float64) + x0
        us = (xs_abs - xl_u) / wu
        valid_u = (us >= 0.0) & (us < 1.0)
        if not np.any(valid_u):
            continue
        bin_idx = np.clip((us[valid_u] * u_bins).astype(np.int32), 0, u_bins - 1)
        # 按顶帽强度轻微加权，远近行等权避免近景单条线垄断直方图
        vals = sem.tophat[y, xs_abs[valid_u].astype(np.int32)].astype(np.float64) / 255.0 + 0.2
        np.add.at(u_hist, bin_idx, vals)

    # 1D 高斯平滑
    k_g = max(3, int(round(u_bins * 0.025)) | 1)
    u_hist_smooth = cv2.GaussianBlur(
        u_hist.reshape(1, -1).astype(np.float32), (k_g, 1), 0
    ).reshape(-1).astype(np.float64)

    min_sep_bins = max(5, int(round(config.u_peak_min_sep * u_bins)))
    peak_bins = _detect_u_peaks(u_hist_smooth, min_sep_bins=min_sep_bins, min_ratio=0.22)

    # 计算每个峰的纵向占空比（排除持续被车辆遮挡的行与紧贴护栏极端边沿 u<0.04 / u>0.96）
    peak_infos: list[dict[str, Any]] = []
    for pb in peak_bins:
        u_val = (pb + 0.5) / float(u_bins)
        if u_val < 0.04 or u_val > 0.96:
            continue
        hits = 0
        total = 0
        for idx in range(0, len(ys_dense), 3):
            y = int(ys_dense[idx])
            xp = float(x_unclip_l[idx] + u_val * w_dense[idx])
            if xp < 4 or xp >= width - 4:
                continue
            if occluded_mask is not None and occluded_mask[y, int(round(xp))] > 0:
                continue
            total += 1
            half = max(5, int(round(0.042 * w_dense[idx])))
            xa = max(0, int(round(xp)) - half)
            xb = min(width, int(round(xp)) + half + 1)
            if np.any(sem.marking_mask[y, xa:xb] > 0):
                hits += 1
        occ = hits / float(max(1, total))
        if occ < config.u_dashed_occupancy_min or total < 8:
            continue
        peak_infos.append(
            {
                "u": round(u_val, 4),
                "occupancy": round(occ, 4),
                "is_solid": bool(occ >= config.u_solid_occupancy_min),
                "strength": round(float(u_hist_smooth[pb]), 2),
            }
        )

    # 4) 切分外侧应急车道（仅限主路路侧边缘，不切中央隔离带侧，也不对匝道切应急车道）
    u_main_l = 0.0
    u_main_r = 1.0
    has_left_em = False
    has_right_em = False

    solid_peaks = [p for p in peak_infos if p["is_solid"]]
    all_u = [p["u"] for p in peak_infos]

    # 估计单车道归一化宽度（用于校验应急车道宽度是否物理合理）
    if len(all_u) >= 2:
        gaps = [b - a for a, b in zip(all_u[:-1], all_u[1:]) if b - a >= 0.08]
        est_lane_u = float(np.median(gaps)) if gaps else 0.30
    else:
        est_lane_u = 0.35

    check_left_shoulder = track.role in ("left", "single")
    check_right_shoulder = track.role in ("right", "single")

    # 在 single 模式下，若左侧/右侧紧邻带对向车道的中央绿化带，禁止把中分带窄内路缘误判成应急车道
    if track.role == "single":
        mid_rows = ys_dense[len(ys_dense) // 4 : (3 * len(ys_dense)) // 4 : 4]
        probe_far = max(60, int(round(0.12 * width)))
        left_opp_hits = 0
        right_opp_hits = 0
        for y_f in mid_rows:
            yi = int(y_f)
            xl_i = int(round(x_road_l[int(y_f - y_top)]))
            xr_i = int(round(x_road_r[int(y_f - y_top)]))
            if xl_i > 20:
                la = max(0, xl_i - probe_far)
                seg_bar = sem.barrier_mask[yi, la:xl_i]
                seg_rd = sem.road_mask[yi, la:xl_i]
                if np.count_nonzero(seg_bar) >= 10 and np.count_nonzero(seg_rd) >= 6:
                    left_opp_hits += 1
            if xr_i < width - 20:
                rb = min(width, xr_i + probe_far)
                seg_bar = sem.barrier_mask[yi, xr_i:rb]
                seg_rd = sem.road_mask[yi, xr_i:rb]
                if np.count_nonzero(seg_bar) >= 10 and np.count_nonzero(seg_rd) >= 6:
                    right_opp_hits += 1
        if left_opp_hits >= max(3, len(mid_rows) // 5):
            check_left_shoulder = False
        if right_opp_hits >= max(3, len(mid_rows) // 5):
            check_right_shoulder = False

    if check_left_shoulder:
        # 寻找最靠近左侧护栏且外侧没有虚线的白实线
        left_cands = [
            p for p in solid_peaks
            if config.shoulder_u_min <= p["u"] <= config.shoulder_u_max
        ]
        if left_cands:
            cand = min(left_cands, key=lambda p: p["u"])
            outside_dashed = [
                p for p in peak_infos if p["u"] < cand["u"] - 0.06 and not p["is_solid"]
            ]
            sh_u = cand["u"]
            if (
                not outside_dashed
                and config.shoulder_width_min_lane_ratio * est_lane_u
                <= sh_u
                <= config.shoulder_width_max_lane_ratio * est_lane_u
            ):
                u_main_l = sh_u
                has_left_em = True

    if check_right_shoulder:
        right_cands = [
            p for p in solid_peaks
            if (1.0 - config.shoulder_u_max) <= p["u"] <= (1.0 - config.shoulder_u_min)
        ]
        if right_cands:
            cand = max(right_cands, key=lambda p: p["u"])
            outside_dashed = [
                p for p in peak_infos if p["u"] > cand["u"] + 0.06 and not p["is_solid"]
            ]
            sh_u = 1.0 - cand["u"]
            if (
                not outside_dashed
                and config.shoulder_width_min_lane_ratio * est_lane_u
                <= sh_u
                <= config.shoulder_width_max_lane_ratio * est_lane_u
            ):
                u_main_r = cand["u"]
                has_right_em = True

    # 5) 精化主路左右边界与内部车道分隔线 B-Spline，并强制严格保序不交叉
    if has_left_em:
        x_main_l = _refine_line_bspline(
            ys_dense, x_unclip_l, w_dense, u_main_l, sem.marking_mask, occluded_mask, config
        )
    else:
        x_main_l = x_unclip_l.copy()

    if has_right_em:
        x_main_r = _refine_line_bspline(
            ys_dense, x_unclip_l, w_dense, u_main_r, sem.marking_mask, occluded_mask, config
        )
    else:
        x_main_r = x_unclip_r.copy()

    # 保证主路严格夹在路缘内部且不交叉
    x_main_l = np.maximum(x_unclip_l, np.minimum(x_main_l, x_unclip_r - 12.0))
    x_main_r = np.minimum(x_unclip_r, np.maximum(x_main_r, x_main_l + 12.0))

    # 内部车道分隔线（用于估算车道数与可视化）
    interior_peaks = [
        p for p in peak_infos
        if (u_main_l + 0.07) <= p["u"] <= (u_main_r - 0.07)
    ]
    dividers: list[np.ndarray] = []
    for ip in interior_peaks:
        x_div = _refine_line_bspline(
            ys_dense, x_unclip_l, w_dense, ip["u"], sem.marking_mask, occluded_mask, config
        )
        x_div = np.clip(x_div, x_main_l + 4.0, x_main_r - 4.0)
        dividers.append(np.clip(x_div, 0.0, float(width - 1)))

    lane_count = max(1, min(6, len(interior_peaks) + 1))

    # 计算动态有效分母线 y_eff（主路宽度 >= eff_min_w 的最远一行）
    main_widths = np.clip(x_main_r, 0.0, float(width - 1)) - np.clip(
        x_main_l, 0.0, float(width - 1)
    )
    eff_rows = np.flatnonzero(main_widths >= eff_min_w)
    y_eff = int(ys_dense[eff_rows[0]]) if eff_rows.size > 0 else y_top

    return CorridorGeometry(
        role=track.role,
        y_top=y_top,
        y_bottom=y_bot,
        y_eff=y_eff,
        ys=ys_dense,
        x_road_left=x_road_l,
        x_road_right=x_road_r,
        x_main_left=np.clip(x_main_l, 0.0, float(width - 1)),
        x_main_right=np.clip(x_main_r, 0.0, float(width - 1)),
        dividers=tuple(dividers),
        lane_count=lane_count,
        has_left_emergency=has_left_em,
        has_right_emergency=has_right_em,
        u_hist=u_hist_smooth,
        u_peaks=tuple(peak_infos),
    )


# ---------------------------------------------------------------------------
# Stage 1 结果数据结构与多边形构建
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage1Region:
    """Stage 1 产出的单个车道区域多边形及统计指标。"""

    key: str
    name: str
    side: str
    kind: str  # main_road / emergency_lane / ramp
    polygon: np.ndarray  # (N, 2) float32
    mask: np.ndarray  # (H, W) uint8
    area_px: int
    area_ratio: float
    effective_area_px: int
    effective_area_ratio: float
    lane_count: int | None
    top_width_px: float
    effective_width_px: float
    bottom_width_px: float
    top_y: int
    effective_y: int
    color_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class Stage1Result:
    """Stage 1 冷启动标定完整结果。"""

    status: str  # ready / rejected_weather / failed
    region_version: int
    image_shape: tuple[int, int]
    quality: QualityReport
    corridors: tuple[CorridorGeometry, ...]
    regions: dict[str, Stage1Region]
    y_eff: int
    y_far_top: int
    occluded_ratio: float
    config: Stage1Config
    semantic: SemanticMap | None
    occluded_mask: np.ndarray | None
    timing_s: dict[str, float]
    raw_tracks: tuple[RawCorridorTrack, ...] = ()


def _build_region_from_curves(
    key: str,
    side: str,
    kind: str,
    ys: np.ndarray,
    x_left: np.ndarray,
    x_right: np.ndarray,
    image_shape: tuple[int, int],
    y_eff: int,
    lane_count: int | None,
    simplify_px: float,
) -> Stage1Region | None:
    height, width = image_shape
    valid = (x_right - x_left) >= 1.5
    if np.count_nonzero(valid) < 4:
        return None
    ys_v = ys[valid]
    xl_v = np.clip(x_left[valid], 0.0, float(width - 1))
    xr_v = np.clip(x_right[valid], 0.0, float(width - 1))

    # 下采样步长 4px 构造光滑闭合多边形，再用 Douglas-Peucker 简化
    idx = np.unique(np.concatenate([np.arange(0, len(ys_v), 4), [len(ys_v) - 1]]))
    left_pts = np.stack([xl_v[idx], ys_v[idx]], axis=1)
    right_pts = np.stack([xr_v[idx[::-1]], ys_v[idx[::-1]]], axis=1)
    poly = np.vstack([left_pts, right_pts]).astype(np.float32)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    area_px = int(np.count_nonzero(mask))
    min_ratio = 0.015 if kind == "emergency_lane" else 0.004
    if area_px < int(min_ratio * height * width):
        return None

    eff_mask = mask.copy()
    eff_mask[: max(0, min(height, y_eff))] = 0
    eff_area_px = int(np.count_nonzero(eff_mask))
    if eff_area_px <= 0:
        eff_area_px = area_px

    simplified = cv2.approxPolyDP(poly, float(simplify_px), True).reshape(-1, 2)
    top_w = float(xr_v[0] - xl_v[0])
    bot_w = float(xr_v[-1] - xl_v[-1])
    eff_idx = int(np.argmin(np.abs(ys_v - y_eff)))
    eff_w = float(xr_v[eff_idx] - xl_v[eff_idx])

    total_px = float(max(1, height * width))
    return Stage1Region(
        key=key,
        name=STAGE1_REGION_NAMES[key],
        side=side,
        kind=kind,
        polygon=simplified,
        mask=mask,
        area_px=area_px,
        area_ratio=area_px / total_px,
        effective_area_px=eff_area_px,
        effective_area_ratio=eff_area_px / total_px,
        lane_count=lane_count,
        top_width_px=top_w,
        effective_width_px=eff_w,
        bottom_width_px=bot_w,
        top_y=int(round(ys_v[0])),
        effective_y=int(y_eff),
        color_bgr=STAGE1_REGION_COLORS[key],
    )


def detect_stage1_regions_from_image(
    clean_image: np.ndarray,
    *,
    occluded_mask: np.ndarray | None = None,
    config: Stage1Config = DEFAULT_STAGE1_CONFIG,
    segmenter: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]
    | None = None,
    region_version: int = 1,
) -> Stage1Result:
    """对单张去车图执行 Stage 1（画质门控 + 去雾 + 语义分割 + 逐行样条区域重建）。"""
    t_all = time.perf_counter()
    height, width = clean_image.shape[:2]

    t0 = time.perf_counter()
    proc_img, quality = prepare_image_with_quality_gate(
        clean_image, config.weather, force_dehaze=config.force_dehaze
    )
    t_weather = time.perf_counter() - t0

    occ_ratio = (
        float(np.count_nonzero(occluded_mask)) / float(max(1, height * width))
        if occluded_mask is not None
        else 0.0
    )

    if quality.should_reject and not config.bypass_weather_reject:
        return Stage1Result(
            status="rejected_weather",
            region_version=0,
            image_shape=(height, width),
            quality=quality,
            corridors=(),
            regions={},
            y_eff=0,
            y_far_top=0,
            occluded_ratio=occ_ratio,
            config=config,
            semantic=None,
            occluded_mask=occluded_mask,
            timing_s={
                "weather_gate": round(t_weather, 3),
                "total": round(time.perf_counter() - t_all, 3),
            },
        )

    sem = analyze_scene_semantics(
        proc_img,
        segmenter=segmenter,
        variant=config.segformer_variant,
        occluded_mask=occluded_mask,
        road_prob_threshold=config.road_prob_threshold,
        barrier_prob_threshold=config.barrier_prob_threshold,
        tophat_threshold=config.tophat_threshold,
    )

    t_geo_start = time.perf_counter()
    raw_tracks = extract_road_corridors(sem, config)
    corridors: list[CorridorGeometry] = []
    for tr in raw_tracks:
        geom = fit_corridor_geometry(tr, sem, occluded_mask, config)
        if geom is not None:
            corridors.append(geom)

    regions: dict[str, Stage1Region] = {}
    for geom in corridors:
        if geom.role == "single":
            reg_main = _build_region_from_curves(
                "main_road",
                "single",
                "main_road",
                geom.ys,
                geom.x_main_left,
                geom.x_main_right,
                (height, width),
                geom.y_eff,
                geom.lane_count,
                config.polygon_simplify_px,
            )
            if reg_main is not None:
                regions["main_road"] = reg_main
            if geom.has_left_emergency:
                reg_em = _build_region_from_curves(
                    "left_emergency_lane",
                    "left",
                    "emergency_lane",
                    geom.ys,
                    geom.x_road_left,
                    geom.x_main_left,
                    (height, width),
                    geom.y_eff,
                    None,
                    config.polygon_simplify_px,
                )
                if reg_em is not None:
                    regions["left_emergency_lane"] = reg_em
            if geom.has_right_emergency:
                reg_em = _build_region_from_curves(
                    "right_emergency_lane",
                    "right",
                    "emergency_lane",
                    geom.ys,
                    geom.x_main_right,
                    geom.x_road_right,
                    (height, width),
                    geom.y_eff,
                    None,
                    config.polygon_simplify_px,
                )
                if reg_em is not None:
                    regions["right_emergency_lane"] = reg_em
        elif geom.role in ("left", "right"):
            side = geom.role
            main_key = f"{side}_main_road"
            reg_main = _build_region_from_curves(
                main_key,
                side,
                "main_road",
                geom.ys,
                geom.x_main_left,
                geom.x_main_right,
                (height, width),
                geom.y_eff,
                geom.lane_count,
                config.polygon_simplify_px,
            )
            if reg_main is not None:
                regions[main_key] = reg_main
            if side == "left" and geom.has_left_emergency:
                reg_em = _build_region_from_curves(
                    "left_emergency_lane",
                    "left",
                    "emergency_lane",
                    geom.ys,
                    geom.x_road_left,
                    geom.x_main_left,
                    (height, width),
                    geom.y_eff,
                    None,
                    config.polygon_simplify_px,
                )
                if reg_em is not None:
                    regions["left_emergency_lane"] = reg_em
            if side == "right" and geom.has_right_emergency:
                reg_em = _build_region_from_curves(
                    "right_emergency_lane",
                    "right",
                    "emergency_lane",
                    geom.ys,
                    geom.x_main_right,
                    geom.x_road_right,
                    (height, width),
                    geom.y_eff,
                    None,
                    config.polygon_simplify_px,
                )
                if reg_em is not None:
                    regions["right_emergency_lane"] = reg_em
        elif geom.role in ("left_ramp", "right_ramp"):
            side = "left" if geom.role == "left_ramp" else "right"
            reg_ramp = _build_region_from_curves(
                geom.role,
                side,
                "ramp",
                geom.ys,
                geom.x_road_left,
                geom.x_road_right,
                (height, width),
                geom.y_eff,
                geom.lane_count,
                config.polygon_simplify_px,
            )
            if reg_ramp is not None:
                regions[geom.role] = reg_ramp

    t_geo = time.perf_counter() - t_geo_start
    status = "ready" if any(r.kind == "main_road" for r in regions.values()) else "failed"
    y_eff = min((r.effective_y for r in regions.values()), default=0)
    y_far_top = min((r.top_y for r in regions.values()), default=0)

    return Stage1Result(
        status=status,
        region_version=region_version if status == "ready" else 0,
        image_shape=(height, width),
        quality=quality,
        corridors=tuple(corridors),
        regions=regions,
        y_eff=y_eff,
        y_far_top=y_far_top,
        occluded_ratio=occ_ratio,
        config=config,
        semantic=sem,
        occluded_mask=occluded_mask,
        timing_s={
            "weather_gate": round(t_weather, 3),
            "semantic": round(sem.elapsed_s, 3),
            "geometry_bspline": round(t_geo, 3),
            "total": round(time.perf_counter() - t_all, 3),
        },
        raw_tracks=tuple(raw_tracks),
    )


# ---------------------------------------------------------------------------
# 可视化与 JSON 序列化
# ---------------------------------------------------------------------------


def render_stage1_overlay(
    image: np.ndarray,
    result: Stage1Result,
    *,
    font_path: str | None = None,
) -> np.ndarray:
    """把 Stage 1 B-Spline 车道区域、分隔线、y_eff 与状态图例叠加到图像上。"""
    height, width = image.shape[:2]
    canvas = image.copy()

    if result.status != "ready":
        dark = (canvas.astype(np.float32) * 0.38).astype(np.uint8)
        return _draw_texts(
            dark,
            [
                {
                    "text": f"Stage 1 门控拦截：{result.status} (region_version={result.region_version})",
                    "x": 40,
                    "y": height // 2 - 48,
                    "size": max(24, int(round(height * 0.032))),
                    "color": (255, 110, 110),
                    "stroke_width": 2,
                    "stroke_fill": (0, 0, 0),
                },
                {
                    "text": result.quality.reason,
                    "x": 40,
                    "y": height // 2 + 8,
                    "size": max(18, int(round(height * 0.022))),
                    "color": (255, 235, 200),
                    "stroke_width": 2,
                    "stroke_fill": (0, 0, 0),
                },
            ],
            font_path=font_path,
        )

    fill_layer = np.zeros_like(canvas)
    for reg in result.regions.values():
        pts = np.round(reg.polygon).astype(np.int32)
        cv2.fillPoly(fill_layer, [pts], reg.color_bgr)
    blended = cv2.addWeighted(canvas, 0.64, fill_layer, 0.36, 0)

    # 轮廓线与内部 B-Spline 分隔虚线
    for reg in result.regions.values():
        pts = np.round(reg.polygon).astype(np.int32)
        cv2.polylines(blended, [pts], True, reg.color_bgr, 2, cv2.LINE_AA)

    for geom in result.corridors:
        for div_xs in geom.dividers:
            # 每 16px 画一段 8px 虚线
            for i in range(0, len(geom.ys) - 8, 16):
                p0 = (int(round(div_xs[i])), int(round(geom.ys[i])))
                p1 = (int(round(div_xs[i + 8])), int(round(geom.ys[i + 8])))
                cv2.line(blended, p0, p1, (255, 255, 160), 2, cv2.LINE_AA)

    if result.y_eff > 0:
        cv2.line(blended, (0, result.y_eff), (width - 1, result.y_eff), (0, 230, 255), 2, cv2.LINE_AA)

    # 区域文字标注与右上角图例
    text_specs: list[dict[str, Any]] = []
    label_size = max(16, int(round(height * 0.020)))
    for reg in result.regions.values():
        ys_r, xs_r = np.nonzero(reg.mask)
        if ys_r.size == 0:
            continue
        cx = int(np.median(xs_r))
        cy = int(np.median(ys_r))
        lane_str = f"·{reg.lane_count}车道" if reg.lane_count else ""
        text_specs.append(
            {
                "text": f"{reg.name}{lane_str} ({reg.effective_area_ratio*100:.1f}%)",
                "x": max(12, min(width - 260, cx - 70)),
                "y": max(12, min(height - 36, cy - 12)),
                "size": label_size,
                "color": (255, 255, 255),
                "stroke_width": 2,
                "stroke_fill": (0, 0, 0),
                "box": (20, 24, 32),
                "box_alpha": 165,
                "padding": 4,
            }
        )

    # 顶部状态条
    total_eff = sum(r.effective_area_ratio for r in result.regions.values()) * 100.0
    total_t = result.timing_s.get("total", 0.0)
    text_specs.append(
        {
            "text": (
                f"Stage 1 v{result.region_version} | 天气:{result.quality.status} | "
                f"y_eff={result.y_eff} | 合计有效:{total_eff:.1f}% | 耗时:{total_t:.2f}s"
            ),
            "x": 14,
            "y": 12,
            "size": max(16, int(round(height * 0.019))),
            "color": (245, 250, 255),
            "box": (16, 20, 28),
            "box_alpha": 205,
            "padding": 6,
        }
    )
    return _draw_texts(blended, text_specs, font_path=font_path)


def render_stage1_masks(result: Stage1Result) -> np.ndarray:
    """生成纯色区域掩码图。"""
    height, width = result.image_shape
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for reg in result.regions.values():
        canvas[reg.mask > 0] = reg.color_bgr
    return canvas


def render_stage1_diagnostics(
    raw_frame: np.ndarray,
    clean_image: np.ndarray,
    result: Stage1Result,
    *,
    font_path: str | None = None,
) -> np.ndarray:
    """生成 6 面板 Stage 1 诊断总图（2×3 网格）。"""
    tile_w, tile_h = 640, 360

    def _tile(img: np.ndarray, title: str) -> np.ndarray:
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        return _draw_texts(
            resized,
            [
                {
                    "text": title,
                    "x": 10,
                    "y": 8,
                    "size": 17,
                    "color": (255, 255, 255),
                    "box": (18, 22, 30),
                    "box_alpha": 210,
                    "padding": 5,
                }
            ],
            font_path=font_path,
        )

    p1 = _tile(
        raw_frame,
        f"① 原始帧 + 画质门控（{result.quality.status}, fog={result.quality.fog_score:.2f}）",
    )

    clean_occ = clean_image.copy()
    if result.occluded_mask is not None and np.any(result.occluded_mask > 0):
        occ_sel = result.occluded_mask > 0
        clean_occ[occ_sel] = (
            0.45 * clean_occ[occ_sel] + np.array([0, 0, 140], dtype=np.float32)
        ).astype(np.uint8)
    p2 = _tile(
        clean_occ,
        f"② YOLO 掩码去车图（红=100%滞留遮挡 {result.occluded_ratio*100:.1f}%）",
    )

    if result.semantic is not None:
        sem = result.semantic
        sem_vis = clean_image.copy()
        sem_vis[sem.drivable_mask > 0] = (
            0.55 * sem_vis[sem.drivable_mask > 0] + np.array([120, 60, 10])
        ).astype(np.uint8)
        sem_vis[sem.barrier_mask > 0] = (
            0.65 * sem_vis[sem.barrier_mask > 0] + np.array([15, 95, 15])
        ).astype(np.uint8)
        p3 = _tile(sem_vis, f"③ SegFormer 语义分割（蓝=路面 绿=硬阻断 {sem.elapsed_s:.2f}s）")

        mg_vis = (clean_image.astype(np.float32) * 0.42).astype(np.uint8)
        mg_vis[sem.marking_mask > 0] = (255, 245, 90)
        mg_vis[sem.gore_mask > 0] = (40, 40, 255)
        p4 = _tile(mg_vis, "④ 车道标线（青）与导流线/鱼骨线（红）解耦")
    else:
        blank = (clean_image.astype(np.float32) * 0.3).astype(np.uint8)
        p3 = _tile(blank, "③ 语义分割（画质门控拦截，已跳过）")
        p4 = _tile(blank, "④ 标线与导流线解耦（已跳过）")

    overlay_clean = render_stage1_overlay(clean_image, result, font_path=font_path)
    p5 = _tile(overlay_clean, "⑤ 逐行 B-Spline 曲线标定结果（去车图叠加）")

    overlay_live = render_stage1_overlay(raw_frame, result, font_path=font_path)
    p6 = _tile(overlay_live, "⑥ 实车原始帧叠加效果（验证车流贴合度）")

    row1 = np.hstack([p1, p2, p3])
    row2 = np.hstack([p4, p5, p6])
    return np.vstack([row1, row2])


def stage1_result_to_dict(
    result: Stage1Result,
    *,
    video: str | None = None,
    clean_image: str | None = None,
    clean_source: str | None = None,
) -> dict[str, Any]:
    """序列化 Stage 1 结果为与下游兼容的 regions.json 字典。"""
    regions_dict: dict[str, Any] = {}
    for key, reg in result.regions.items():
        regions_dict[key] = {
            "name": reg.name,
            "side": reg.side,
            "kind": reg.kind,
            "lane_count": reg.lane_count,
            "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in reg.polygon],
            "area_px": reg.area_px,
            "area_ratio": round(reg.area_ratio, 6),
            "effective_area_px": reg.effective_area_px,
            "effective_area_ratio": round(reg.effective_area_ratio, 6),
            "top_width_px": round(reg.top_width_px, 2),
            "effective_width_px": round(reg.effective_width_px, 2),
            "bottom_width_px": round(reg.bottom_width_px, 2),
            "top_y": reg.top_y,
            "effective_y": reg.effective_y,
            "color_bgr": list(reg.color_bgr),
        }

    return {
        "stage": "stage1",
        "status": result.status,
        "region_version": result.region_version,
        "video": video,
        "clean_image": clean_image,
        "clean_source": clean_source,
        "image_shape": list(result.image_shape),
        "y_eff": result.y_eff,
        "y_far_top": result.y_far_top,
        "occluded_ratio": round(result.occluded_ratio, 6),
        "quality_report": result.quality.to_dict(),
        "timing_s": result.timing_s,
        "direction_note": (
            "Stage 1 按画面左右幅与匝道命名；上行/下行属性由 Stage 2 车流轨迹方向场自动赋值。"
        ),
        "regions": regions_dict,
        "corridor_peaks": {
            geom.role: list(geom.u_peaks) for geom in result.corridors
        },
        "config": result.config.to_dict(),
    }


# ---------------------------------------------------------------------------
# 端到端视频 Stage 1 流水线与 CLI
# ---------------------------------------------------------------------------


def render_u_histogram_chart(
    corridors: tuple[CorridorGeometry, ...],
    config: Stage1Config = DEFAULT_STAGE1_CONFIG,
    *,
    width: int = 1280,
    height: int = 440,
    font_path: str | None = None,
) -> np.ndarray:
    """绘制各路幅归一化横向坐标 u∈[0,1] 标线投影直方图与实/虚线占空比判定图。"""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    if not corridors:
        return _draw_texts(
            canvas,
            [
                {
                    "text": "无有效道路走廊（未生成归一化横向直方图）",
                    "x": 40,
                    "y": height // 2 - 14,
                    "size": 22,
                    "color": (80, 80, 80),
                }
            ],
            font_path=font_path,
        )

    role_labels = {
        "single": "主行车道走廊",
        "left": "左幅走廊",
        "right": "右幅走廊",
        "left_ramp": "左侧匝道走廊",
        "right_ramp": "右侧匝道走廊",
    }
    role_colors = {
        "single": (224, 125, 37),
        "left": (224, 125, 37),
        "right": (65, 165, 65),
        "left_ramp": (160, 175, 45),
        "right_ramp": (160, 175, 45),
    }

    n_sub = len(corridors)
    top_title_h = 54
    pad_x = 52
    gap_x = 34
    sub_w = (width - 2 * pad_x - gap_x * (n_sub - 1)) // n_sub
    plot_y0 = top_title_h + 44
    plot_y1 = height - 62
    plot_h = max(80, plot_y1 - plot_y0)

    texts: list[dict[str, Any]] = [
        {
            "text": "Step 7：各路幅归一化横向坐标 u∈[0,1] 标线投影直方图与实/虚线占空比判定",
            "x": 24,
            "y": 14,
            "size": 21,
            "color": (25, 25, 25),
        },
        {
            "text": "实心点 = 实线（占空比 ≥ 42%） · 空心圈 = 虚线分隔线 · 浅黄底带 = 外侧应急车道候选区",
            "x": 24,
            "y": 42,
            "size": 14,
            "color": (95, 95, 95),
        },
    ]

    for idx, geom in enumerate(corridors):
        x0 = pad_x + idx * (sub_w + gap_x)
        x1 = x0 + sub_w
        color = role_colors.get(geom.role, (224, 125, 37))

        # 浅黄标出应急车道候选区
        if geom.role in ("left", "single"):
            sx0 = x0 + int(round(config.shoulder_u_min * sub_w))
            sx1 = x0 + int(round(config.shoulder_u_max * sub_w))
            cv2.rectangle(canvas, (sx0, plot_y0), (sx1, plot_y1), (225, 245, 255), -1)
        if geom.role in ("right", "single"):
            sx0 = x0 + int(round((1.0 - config.shoulder_u_max) * sub_w))
            sx1 = x0 + int(round((1.0 - config.shoulder_u_min) * sub_w))
            cv2.rectangle(canvas, (sx0, plot_y0), (sx1, plot_y1), (225, 245, 255), -1)

        # 网格线与边框
        for frac in (0.25, 0.5, 0.75):
            gy = int(round(plot_y1 - frac * plot_h))
            cv2.line(canvas, (x0, gy), (x1, gy), (232, 232, 232), 1)
        for u_tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = int(round(x0 + u_tick * sub_w))
            cv2.line(canvas, (gx, plot_y0), (gx, plot_y1), (236, 236, 236), 1)
            texts.append(
                {
                    "text": f"{u_tick:.2f}",
                    "x": gx - 14,
                    "y": plot_y1 + 8,
                    "size": 13,
                    "color": (90, 90, 90),
                }
            )
        cv2.rectangle(canvas, (x0, plot_y0), (x1, plot_y1), (170, 170, 170), 1)

        # 绘制平滑直方图曲线
        hist = geom.u_hist
        max_v = max(float(hist.max()), 1e-6)
        pts = []
        n_bins = len(hist)
        for b_i, val in enumerate(hist):
            px = int(round(x0 + (b_i + 0.5) / float(n_bins) * sub_w))
            py = int(round(plot_y1 - (float(val) / max_v) * (plot_h - 14)))
            pts.append((px, py))
        if len(pts) >= 2:
            poly_fill = np.array([(x0, plot_y1)] + pts + [(x1, plot_y1)], dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly_fill], color)
            canvas = cv2.addWeighted(canvas, 0.80, overlay, 0.20, 0)
            cv2.polylines(
                canvas, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA
            )

        # 标注实线/虚线峰及占空比
        for p_idx, peak in enumerate(geom.u_peaks):
            u_val = float(peak["u"])
            occ = float(peak["occupancy"])
            is_solid = bool(peak["is_solid"])
            b_idx = min(n_bins - 1, max(0, int(round(u_val * n_bins))))
            px = int(round(x0 + u_val * sub_w))
            py = int(round(plot_y1 - (float(hist[b_idx]) / max_v) * (plot_h - 14)))
            cv2.line(canvas, (px, py), (px, plot_y1), (180, 180, 180), 1, cv2.LINE_AA)
            if is_solid:
                cv2.circle(canvas, (px, py), 6, (30, 75, 220), -1, cv2.LINE_AA)
                tag = f"实 {occ*100:.0f}%"
            else:
                cv2.circle(canvas, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 6, (40, 130, 220), 2, cv2.LINE_AA)
                tag = f"虚 {occ*100:.0f}%"
            ty = max(plot_y0 + 4, py - 24 - (p_idx % 2) * 18)
            texts.append(
                {
                    "text": tag,
                    "x": max(x0 + 2, min(x1 - 54, px - 22)),
                    "y": ty,
                    "size": 12,
                    "color": (180, 45, 30) if is_solid else (40, 95, 165),
                }
            )

        em_note = []
        if geom.has_left_emergency:
            em_note.append("含左应急")
        if geom.has_right_emergency:
            em_note.append("含右应急")
        em_str = f" · {'/'.join(em_note)}" if em_note else ""
        texts.append(
            {
                "text": f"{role_labels.get(geom.role, geom.role)}（{geom.lane_count}车道{em_str}）",
                "x": x0,
                "y": top_title_h + 14,
                "size": 16,
                "color": (30, 30, 30),
            }
        )

    return _draw_texts(canvas, texts, font_path=font_path)


def _colorize_cityscapes_map(image_bgr: np.ndarray, class_map: np.ndarray) -> np.ndarray:
    """用清晰分类色渲染 Cityscapes 语义分割图（叠加原图 45%）。"""
    palette = np.full((20, 3), (75, 75, 85), dtype=np.uint8)
    palette[0] = (225, 130, 45)   # road: 蓝
    palette[1] = (205, 195, 70)   # sidewalk/水泥岛: 青
    palette[3] = (95, 125, 185)   # wall: 棕蓝
    palette[4] = (35, 165, 255)   # fence/护栏: 橙
    palette[5] = (175, 175, 185)  # pole
    palette[8] = (45, 185, 50)    # vegetation/绿化带树冠: 绿
    palette[9] = (65, 145, 105)   # terrain: 暗绿
    palette[10] = (155, 130, 115) # sky: 灰蓝
    for vc in (13, 14, 15, 16, 17, 18):
        palette[vc] = (45, 45, 235)  # vehicles: 红
    color = palette[np.clip(class_map, 0, 19)]
    return cv2.addWeighted(image_bgr, 0.45, color, 0.55, 0)


def _pair_canvas(
    left_img: np.ndarray,
    left_title: str,
    right_img: np.ndarray,
    right_title: str,
    *,
    panel_w: int = 720,
    panel_h: int = 405,
    font_path: str | None = None,
) -> np.ndarray:
    bar_h = 36

    def _box(im: np.ndarray, title: str) -> np.ndarray:
        resized = cv2.resize(im, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        out = np.zeros((panel_h + bar_h, panel_w, 3), dtype=np.uint8)
        out[:bar_h] = (22, 26, 34)
        out[bar_h:] = resized
        return _draw_texts(
            out,
            [
                {
                    "text": title,
                    "x": 12,
                    "y": 7,
                    "size": 17,
                    "color": (245, 248, 255),
                }
            ],
            font_path=font_path,
        )

    return np.hstack([_box(left_img, left_title), _box(right_img, right_title)])


def save_stage1_step_visuals(
    steps_dir: Path,
    *,
    raw_frame: np.ndarray,
    clean_img: np.ndarray,
    display_clean: np.ndarray,
    result: Stage1Result,
    vr_res: MaskedRemovalResult | None = None,
    font_path: str | None = None,
) -> dict[str, Path]:
    """把 Stage 1 的每一步独立输出为高清过程图，存入 steps/ 目录。"""
    steps_dir.mkdir(parents=True, exist_ok=True)
    height, width = raw_frame.shape[:2]
    saved: dict[str, Path] = {}

    # Step 1：天气/画质门控 + 去雾增强对比
    q = result.quality
    if q.needs_dehaze or result.config.force_dehaze:
        right_s1 = display_clean
        right_t1 = f"Step 1b：自动暗通道去雾 + CLAHE 增强（fog={q.fog_score:.2f}）"
    else:
        # 展示暗通道与眩光体检图
        min_ch = np.min(raw_frame, axis=2)
        dc_vis = cv2.applyColorMap(min_ch, cv2.COLORMAP_INFERNO)
        hsv = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2HSV)
        glare = (hsv[:, :, 2] >= result.config.weather.glare_v_min) & (
            hsv[:, :, 1] <= result.config.weather.glare_s_max
        )
        dc_vis[glare] = (255, 255, 255)
        right_s1 = cv2.addWeighted(raw_frame, 0.35, dc_vis, 0.65, 0)
        right_t1 = (
            f"Step 1b：画质门控体检（{q.status} | glare={q.glare_ratio*100:.1f}% | "
            f"fog={q.fog_score:.2f} | lap={q.laplacian_std:.1f}）"
        )
    s1_img = _pair_canvas(
        raw_frame,
        f"Step 1a：原始监控帧（{width}×{height}，meanV={q.mean_v:.1f}）",
        right_s1,
        right_t1,
        font_path=font_path,
    )
    saved["step01_weather_gate"] = save_image(steps_dir / "step01_weather_gate.jpg", s1_img)

    # 若被画质门控拒识，后面步骤输出清晰拒识说明图后直接返回
    if result.status == "rejected_weather" or vr_res is None:
        rej_overlay = render_stage1_overlay(raw_frame, result, font_path=font_path)
        s8_img = _pair_canvas(
            raw_frame,
            "Step 8a：原始帧（门控拦截，跳过 YOLO / SegFormer 推理）",
            rej_overlay,
            f"Step 8b：优雅拒识输出（status={result.status}, version=0）",
            font_path=font_path,
        )
        saved["step08_final_overlay"] = save_image(steps_dir / "step08_final_overlay.jpg", s8_img)
        return saved

    # Step 2：YOLO11n 首帧车辆检测框 + 前景掩码
    yolo_box_vis = raw_frame.copy()
    for det in vr_res.first_frame_detections:
        p1 = (int(round(det.x1)), int(round(det.y1)))
        p2 = (int(round(det.x2)), int(round(det.y2)))
        cv2.rectangle(yolo_box_vis, p1, p2, (40, 235, 90), 2)
        cv2.putText(
            yolo_box_vis,
            f"{det.confidence:.2f}",
            (p1[0], max(16, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 235, 90),
            2,
            cv2.LINE_AA,
        )
    fg_mask0 = detections_to_foreground_mask((height, width), vr_res.first_frame_detections)
    mask_vis = (raw_frame.astype(np.float32) * 0.45).astype(np.uint8)
    mask_vis[fg_mask0 > 0] = (
        0.35 * raw_frame[fg_mask0 > 0] + np.array([20, 40, 220], dtype=np.float32)
    ).astype(np.uint8)
    s2_img = _pair_canvas(
        yolo_box_vis,
        f"Step 2a：YOLO11n 首帧车辆检测（检出 {len(vr_res.first_frame_detections)} 辆，全窗 {vr_res.total_detections} 框）",
        mask_vis,
        "Step 2b：外扩前景车辆掩码（红色区域在时域中值计算中被屏蔽）",
        font_path=font_path,
    )
    saved["step02_yolo_mask"] = save_image(steps_dir / "step02_yolo_mask.jpg", s2_img)

    # Step 3：掩码去车净图 + 有效背景帧数热力图 & 100% 持续遮挡标红
    n_frames = max(1, vr_res.sampling.frame_count)
    ratio_u8 = np.clip(
        np.round(vr_res.valid_count.astype(np.float32) / float(n_frames) * 255.0), 0, 255
    ).astype(np.uint8)
    heat = cv2.applyColorMap(ratio_u8, cv2.COLORMAP_VIRIDIS)
    heat_vis = cv2.addWeighted(clean_img, 0.35, heat, 0.65, 0)
    heat_vis[vr_res.occluded_mask > 0] = (30, 30, 240)
    align_tag = "已稳像" if vr_res.aligned else "固定无抖动"
    s3_img = _pair_canvas(
        clean_img,
        f"Step 3a：YOLO 掩码中值去车图（{n_frames} 帧，{align_tag}，耗时 {vr_res.elapsed_s:.2f}s）",
        heat_vis,
        f"Step 3b：有效裸路面帧数热力图（亮黄=全帧可见，鲜红=100%滞留遮挡 {vr_res.occluded_ratio*100:.1f}%）",
        font_path=font_path,
    )
    saved["step03_masked_median"] = save_image(steps_dir / "step03_masked_median.jpg", s3_img)

    # Step 4：SegFormer 19类语义分割 + 硬阻断与干净可行驶走廊
    if result.semantic is not None:
        sem = result.semantic
        cs_vis = _colorize_cityscapes_map(display_clean, sem.class_map)
        corr_vis = display_clean.copy()
        corr_vis[sem.drivable_mask > 0] = (
            0.52 * corr_vis[sem.drivable_mask > 0] + np.array([125, 65, 10])
        ).astype(np.uint8)
        corr_vis[sem.barrier_mask > 0] = (
            0.60 * corr_vis[sem.barrier_mask > 0] + np.array([15, 110, 20])
        ).astype(np.uint8)
        s4_img = _pair_canvas(
            cs_vis,
            f"Step 4a：SegFormer 语义类别（蓝=路面 绿=植被 橙=护栏 青=水泥岛 红=滞留车 | {sem.elapsed_s:.2f}s）",
            corr_vis,
            "Step 4b：干净可行驶走廊（蓝）与硬阻断墙（绿：绿化带/树冠/护栏绝不桥接）",
            font_path=font_path,
        )
        saved["step04_segformer_semantic"] = save_image(
            steps_dir / "step04_segformer_semantic.jpg", s4_img
        )

        # Step 5：分带白顶帽 + 车道标线 vs 导流线/鱼骨线解耦
        th_boost = np.clip(sem.tophat.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
        th_bgr = cv2.cvtColor(th_boost, cv2.COLOR_GRAY2BGR)
        mg_vis = (display_clean.astype(np.float32) * 0.42).astype(np.uint8)
        mg_vis[sem.marking_mask > 0] = (255, 245, 90)
        mg_vis[sem.gore_mask > 0] = (40, 40, 255)
        gore_pct = np.count_nonzero(sem.gore_mask) / float(max(1, sem.gore_mask.size)) * 100.0
        s5_img = _pair_canvas(
            th_bgr,
            "Step 5a：透视分带水平白顶帽响应（仅在语义路面掩码内计算）",
            mg_vis,
            f"Step 5b：标线解耦（青=干净车道白/黄线，红=鱼骨/斑马导流线 {gore_pct:.2f}%，已剥离）",
            font_path=font_path,
        )
        saved["step05_markings_gore"] = save_image(
            steps_dir / "step05_markings_gore.jpg", s5_img
        )

    # Step 6：逐行扫描原始走廊切片 vs Greville 无偏 B-Spline 平滑拟合曲线
    raw_scan_vis = (display_clean.astype(np.float32) * 0.65).astype(np.uint8)
    track_palette = [(255, 160, 40), (70, 220, 90), (60, 220, 235), (220, 90, 240)]
    for idx, tr in enumerate(result.raw_tracks):
        col = track_palette[idx % len(track_palette)]
        for r_y, xl, xr in zip(tr.rows[::3], tr.x_lefts[::3], tr.x_rights[::3]):
            cv2.circle(raw_scan_vis, (int(round(xl)), int(r_y)), 2, col, -1)
            cv2.circle(raw_scan_vis, (int(round(xr)), int(r_y)), 2, col, -1)

    spline_vis = (display_clean.astype(np.float32) * 0.65).astype(np.uint8)
    for idx, geom in enumerate(result.corridors):
        col = track_palette[idx % len(track_palette)]
        pts_l = np.stack([geom.x_road_left, geom.ys], axis=1).astype(np.int32)
        pts_r = np.stack([geom.x_road_right, geom.ys], axis=1).astype(np.int32)
        pts_ml = np.stack([geom.x_main_left, geom.ys], axis=1).astype(np.int32)
        pts_mr = np.stack([geom.x_main_right, geom.ys], axis=1).astype(np.int32)
        cv2.polylines(spline_vis, [pts_l], False, col, 2, cv2.LINE_AA)
        cv2.polylines(spline_vis, [pts_r], False, col, 2, cv2.LINE_AA)
        if geom.has_left_emergency:
            cv2.polylines(spline_vis, [pts_ml], False, (0, 220, 255), 3, cv2.LINE_AA)
        if geom.has_right_emergency:
            cv2.polylines(spline_vis, [pts_mr], False, (0, 220, 255), 3, cv2.LINE_AA)
        for div_xs in geom.dividers:
            pts_d = np.stack([div_xs, geom.ys], axis=1).astype(np.int32)
            cv2.polylines(spline_vis, [pts_d], False, (255, 255, 190), 1, cv2.LINE_AA)
    if result.y_eff > 0:
        cv2.line(spline_vis, (0, result.y_eff), (width - 1, result.y_eff), (0, 230, 255), 2)

    s6_img = _pair_canvas(
        raw_scan_vis,
        f"Step 6a：逐行扫描原始走廊轮廓点（检出 {len(result.raw_tracks)} 条独立走廊）",
        spline_vis,
        f"Step 6b：Greville B-Spline 保序平滑曲线 + 实线/虚线边界（y_eff={result.y_eff}）",
        font_path=font_path,
    )
    saved["step06_corridors_bspline"] = save_image(
        steps_dir / "step06_corridors_bspline.jpg", s6_img
    )

    # Step 7：归一化横向坐标 u∈[0,1] 标线直方图
    u_chart = render_u_histogram_chart(result.corridors, result.config, font_path=font_path)
    saved["step07_u_histogram"] = save_image(steps_dir / "step07_u_histogram.jpg", u_chart)

    # Step 8：最终区域叠加（去车图叠加 vs 实车原始帧叠加）
    ov_clean = render_stage1_overlay(display_clean, result, font_path=font_path)
    ov_live = render_stage1_overlay(raw_frame, result, font_path=font_path)
    s8_img = _pair_canvas(
        ov_clean,
        f"Step 8a：最终区域多边形叠加（去车图，共 {len(result.regions)} 区）",
        ov_live,
        f"Step 8b：最终区域多边形叠加（实车原始帧，总耗时 {result.timing_s.get('total', 0):.2f}s）",
        font_path=font_path,
    )
    saved["step08_final_overlay"] = save_image(steps_dir / "step08_final_overlay.jpg", s8_img)
    return saved


@dataclass(frozen=True)
class Stage1PipelineOutput:
    """Stage 1 端到端流水线输出路径与检测对象。"""

    output_dir: Path
    raw_frame_path: Path
    clean_image_path: Path
    overlay_image_path: Path
    live_overlay_path: Path
    region_masks_path: Path
    diagnostics_path: Path
    regions_json_path: Path
    result: Stage1Result
    steps_dir: Path | None = None
    step_paths: dict[str, Path] = field(default_factory=dict)


def _read_single_frame(video_path: Path, time_s: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"无法打开视频：{video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        idx = int(round(max(0.0, time_s) * fps))
        if total > 0:
            idx = min(idx, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise OSError(f"无法从视频读取 t={time_s}s 处的帧：{video_path}")
    return frame


def run_stage1_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    start_time_s: float = 0.0,
    config: Stage1Config = DEFAULT_STAGE1_CONFIG,
    detector: Callable[[np.ndarray], list[VehicleDetection]] | None = None,
    segmenter: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]
    | None = None,
    save_steps: bool = True,
    font_path: str | None = None,
) -> Stage1PipelineOutput:
    """执行完整 Stage 1 视频冷启动流水线并保存全部可视化与 JSON 产物。"""
    t_pipeline = time.perf_counter()
    video = Path(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not video.is_file():
        raise FileNotFoundError(f"视频文件不存在：{video}")

    # 1) 抽取原始帧并先跑快速画质门控（极端夜间/强眩光在 10ms 内直接拒识，不浪费 YOLO/SegFormer 算力）
    raw_frame = _read_single_frame(video, start_time_s)
    raw_path = save_image(out / "raw_frame.jpg", raw_frame)
    pre_quality = assess_image_quality(raw_frame, config.weather)

    if pre_quality.should_reject and not config.bypass_weather_reject:
        result = Stage1Result(
            status="rejected_weather",
            region_version=0,
            image_shape=raw_frame.shape[:2],
            quality=pre_quality,
            corridors=(),
            regions={},
            y_eff=0,
            y_far_top=0,
            occluded_ratio=0.0,
            config=config,
            semantic=None,
            occluded_mask=None,
            timing_s={
                "weather_gate": round(time.perf_counter() - t_pipeline, 3),
                "total": round(time.perf_counter() - t_pipeline, 3),
            },
        )
        clean_path = save_image(out / "clean_road.png", raw_frame)
        overlay_path = save_image(
            out / "regions_overlay.png",
            render_stage1_overlay(raw_frame, result, font_path=font_path),
        )
        live_path = save_image(
            out / "live_overlay.jpg",
            render_stage1_overlay(raw_frame, result, font_path=font_path),
        )
        masks_path = save_image(out / "regions_masks.png", render_stage1_masks(result))
        diag_path = save_image(
            out / "stage1_diagnostics.jpg",
            render_stage1_diagnostics(raw_frame, raw_frame, result, font_path=font_path),
        )
        json_path = out / "regions.json"
        json_path.write_text(
            json.dumps(
                stage1_result_to_dict(
                    result,
                    video=str(video),
                    clean_image=str(clean_path),
                    clean_source="画质门控拒识，未执行去车",
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        step_paths: dict[str, Path] = {}
        steps_dir: Path | None = None
        if save_steps:
            steps_dir = out / "steps"
            step_paths = save_stage1_step_visuals(
                steps_dir,
                raw_frame=raw_frame,
                clean_img=raw_frame,
                display_clean=raw_frame,
                result=result,
                vr_res=None,
                font_path=font_path,
            )
        return Stage1PipelineOutput(
            output_dir=out,
            raw_frame_path=raw_path,
            clean_image_path=clean_path,
            overlay_image_path=overlay_path,
            live_overlay_path=live_path,
            region_masks_path=masks_path,
            diagnostics_path=diag_path,
            regions_json_path=json_path,
            result=result,
            steps_dir=steps_dir,
            step_paths=step_paths,
        )

    # 2) 前景掩码去车（YOLO11n 屏蔽车体后取精确中值）
    vr_res = remove_vehicles_masked(
        video,
        start_time_s=start_time_s,
        duration_s=config.duration_s,
        frame_step=config.frame_step,
        max_frames=config.max_frames,
        detector=detector,
        align=config.align,
    )
    clean_img = vr_res.image
    clean_path = save_image(out / "clean_road.png", clean_img)

    # 3) 画质门控去雾 + 语义分割 + 逐行 B-Spline 区域重建
    result = detect_stage1_regions_from_image(
        clean_img,
        occluded_mask=vr_res.occluded_mask,
        config=config,
        segmenter=segmenter,
    )
    # 合并端到端耗时统计
    merged_timing = dict(result.timing_s)
    merged_timing["vehicle_removal_masked"] = round(vr_res.elapsed_s, 3)
    merged_timing["total"] = round(time.perf_counter() - t_pipeline, 3)
    result = Stage1Result(
        status=result.status,
        region_version=result.region_version,
        image_shape=result.image_shape,
        quality=result.quality,
        corridors=result.corridors,
        regions=result.regions,
        y_eff=result.y_eff,
        y_far_top=result.y_far_top,
        occluded_ratio=result.occluded_ratio,
        config=result.config,
        semantic=result.semantic,
        occluded_mask=result.occluded_mask,
        timing_s=merged_timing,
        raw_tracks=result.raw_tracks,
    )

    # 若触发雾天去雾，用于可视化展示的底图采用增强后版本便于肉眼核对
    display_clean, _ = prepare_image_with_quality_gate(
        clean_img, config.weather, force_dehaze=config.force_dehaze
    )
    if result.quality.needs_dehaze or config.force_dehaze:
        save_image(out / "clean_road_dehazed.png", display_clean)

    overlay_path = save_image(
        out / "regions_overlay.png",
        render_stage1_overlay(display_clean, result, font_path=font_path),
    )
    live_path = save_image(
        out / "live_overlay.jpg",
        render_stage1_overlay(raw_frame, result, font_path=font_path),
    )
    masks_path = save_image(out / "regions_masks.png", render_stage1_masks(result))
    diag_path = save_image(
        out / "stage1_diagnostics.jpg",
        render_stage1_diagnostics(raw_frame, display_clean, result, font_path=font_path),
    )

    align_note = "，自动稳像" if vr_res.aligned else ""
    clean_source = (
        f"YOLO 掩码中值 {start_time_s:g}s~{start_time_s + config.duration_s:g}s"
        f"（采样 {vr_res.sampling.frame_count} 帧，检车 {vr_res.total_detections} 框{align_note}）"
    )
    json_path = out / "regions.json"
    json_path.write_text(
        json.dumps(
            stage1_result_to_dict(
                result,
                video=str(video),
                clean_image=str(clean_path),
                clean_source=clean_source,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    step_paths = {}
    steps_dir = None
    if save_steps:
        steps_dir = out / "steps"
        step_paths = save_stage1_step_visuals(
            steps_dir,
            raw_frame=raw_frame,
            clean_img=clean_img,
            display_clean=display_clean,
            result=result,
            vr_res=vr_res,
            font_path=font_path,
        )

    return Stage1PipelineOutput(
        output_dir=out,
        raw_frame_path=raw_path,
        clean_image_path=clean_path,
        overlay_image_path=overlay_path,
        live_overlay_path=live_path,
        region_masks_path=masks_path,
        diagnostics_path=diag_path,
        regions_json_path=json_path,
        result=result,
        steps_dir=steps_dir,
        step_paths=step_paths,
    )


def build_stage1_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lane_regions.stage1",
        description="Stage 1 快速冷启动标定：画质门控/去雾 → YOLO 掩码去车 → SegFormer 语义分割 → 逐行 B-Spline 区域重建",
    )
    parser.add_argument("video", type=Path, help="输入视频路径")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="输出目录")
    parser.add_argument("--start", type=float, default=0.0, help="起始秒（默认 0）")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help="去车窗口时长秒（默认 4）")
    parser.add_argument("--step", type=int, default=6, help="抽帧步长（默认 6）")
    parser.add_argument("--max-frames", type=int, default=16, help="最大推理帧数（默认 16）")
    parser.add_argument(
        "--seg-variant",
        choices=("b2_quantized", "b0", "b0_quantized"),
        default="b2_quantized",
        help="SegFormer ONNX 变体（默认 b2_quantized）",
    )
    parser.add_argument("--force-dehaze", action="store_true", help="强制开启去雾增强")
    parser.add_argument("--bypass-weather-reject", action="store_true", help="跳过极端暗光/眩光门控拒识")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_stage1_parser().parse_args(argv)
    cfg = Stage1Config(
        duration_s=args.duration,
        frame_step=args.step,
        max_frames=args.max_frames,
        segformer_variant=args.seg_variant,
        force_dehaze=args.force_dehaze,
        bypass_weather_reject=args.bypass_weather_reject,
    )
    output = run_stage1_pipeline(args.video, args.output_dir, start_time_s=args.start, config=cfg)
    res = output.result
    print(f"状态：{res.status} | region_version={res.region_version} | 天气：{res.quality.status}")
    print(f"耗时：{res.timing_s}")
    if res.status == "ready":
        total_eff = 0.0
        for key, reg in res.regions.items():
            total_eff += reg.effective_area_ratio
            lc = f"，{reg.lane_count} 车道" if reg.lane_count else ""
            print(
                f"  {reg.name:<8s} 全 {reg.area_ratio*100:5.1f}% / 有效 {reg.effective_area_ratio*100:5.1f}%  "
                f"顶宽 {reg.top_width_px:6.1f}px / 底宽 {reg.bottom_width_px:6.1f}px{lc}"
            )
        print(f"  区域合计（{len(res.regions)} 区）：有效 {total_eff*100:.1f}%")
    else:
        print(f"说明：{res.quality.reason}")
    print(f"输出目录：{output.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BSplineCurve",
    "CorridorGeometry",
    "DEFAULT_STAGE1_CONFIG",
    "RawCorridorTrack",
    "STAGE1_REGION_COLORS",
    "STAGE1_REGION_NAMES",
    "Stage1Config",
    "Stage1PipelineOutput",
    "Stage1Region",
    "Stage1Result",
    "detect_stage1_regions_from_image",
    "extract_road_corridors",
    "fit_bspline_curve",
    "fit_corridor_geometry",
    "render_stage1_diagnostics",
    "render_stage1_masks",
    "render_stage1_overlay",
    "render_u_histogram_chart",
    "run_stage1_pipeline",
    "save_stage1_step_visuals",
    "stage1_result_to_dict",
]
