"""高速固定视角车道区域检测（五步法核心实现）。

流程：
1. 按透视分带的水平结构元素顶帽增强 + 黄/白双通道；
2. 双层连通域：先 HSV/纹理圈路基面，再对顶帽标线做几何过滤；
3. LSD / 概率霍夫 / 连通域主轴提取线段，RANSAC 锁定主消失点；
4. 以消失点为极点做极角直方图聚类，选出四条主边界和车道分隔线；
5. 上下封口：y_top = y_vp + Δh 平顶截断，近端延伸至画面底边与左右边界。

坐标约定：x 向右，y 向下，单位为像素。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG, LaneRegionConfig
from .far_extension import FarExtensionResult, compute_far_extension, sutherland_hodgman


class LaneRegionError(RuntimeError):
    """车道区域检测失败。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnhancementResult:
    """第 1 步输出。"""

    gray: np.ndarray
    tophat: np.ndarray
    tophat_mask: np.ndarray
    yellow_mask: np.ndarray
    raw_mask: np.ndarray
    strip_bounds: tuple[int, ...]


@dataclass(frozen=True)
class RoadMaskResult:
    """第 2 步路基面输出。"""

    mask: np.ndarray
    candidate: np.ndarray
    component_labels: tuple[int, ...]
    runs_at_ref: tuple[tuple[int, int], ...]
    ref_row: int
    edge_points_left: np.ndarray
    edge_points_right: np.ndarray


@dataclass(frozen=True)
class MarkingComponent:
    """一个通过几何过滤的标线连通域。"""

    label: int
    area: int
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    length: float
    width: float
    angle_from_vertical: float
    aspect: float
    pixels: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class FilteredMarkings:
    """第 2 步标线输出。"""

    mask: np.ndarray
    components: tuple[MarkingComponent, ...]


@dataclass(frozen=True)
class Segment:
    """一条参与消失点估计的线段。"""

    p1: tuple[float, float]
    p2: tuple[float, float]
    length: float
    source: str
    support: float = 1.0

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.p1[0] + self.p2[0]) / 2.0, (self.p1[1] + self.p2[1]) / 2.0)

    @property
    def direction(self) -> tuple[float, float]:
        dx = self.p2[0] - self.p1[0]
        dy = self.p2[1] - self.p1[1]
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            return (0.0, 0.0)
        return (dx / norm, dy / norm)

    @property
    def angle_from_vertical(self) -> float:
        dx, dy = self.direction
        return math.degrees(math.atan2(abs(dx), abs(dy)))


@dataclass(frozen=True)
class VanishingPointResult:
    """第 3 步消失点输出。"""

    point: tuple[float, float]
    inlier_indices: tuple[int, ...]
    score: float
    iterations: int


@dataclass(frozen=True)
class PolarPeak:
    """极角直方图上的一个峰。"""

    theta: float
    weight: float
    x_ref: float
    component_labels: tuple[int, ...]
    occupancy: float = 0.0
    valid_y_count: int = 0
    is_solid: bool = False
    side: str = ""


@dataclass(frozen=True)
class Boundary:
    """一条边界曲线 x(y) = c0 + c1*y [+ c2*y^2]。"""

    name: str
    side: str
    kind: str
    theta: float
    occupancy: float
    coefficients: tuple[float, ...]
    is_solid: bool
    support_labels: tuple[int, ...]
    far_residual_px: float = 0.0
    corrected: bool = False

    def x_at(self, y: float) -> float:
        value = 0.0
        for power, coefficient in enumerate(self.coefficients):
            value += coefficient * (y**power)
        return float(value)


@dataclass(frozen=True)
class LaneRegion:
    """一个可独立使用的多边形区域。"""

    key: str
    name: str
    side: str
    kind: str
    polygon: np.ndarray
    mask: np.ndarray
    area_px: int
    area_ratio: float
    lane_count: int | None
    top_width_px: float
    bottom_width_px: float
    color_bgr: tuple[int, int, int]
    effective_area_px: int = 0
    effective_area_ratio: float = 0.0
    effective_width_px: float = 0.0
    top_y: int = 0
    far_top_y: int = 0


@dataclass(frozen=True)
class LaneRegionResult:
    """一次完整检测的全部结果。"""

    image_shape: tuple[int, int]
    config: LaneRegionConfig
    enhancement: EnhancementResult
    road_mask: RoadMaskResult
    markings: FilteredMarkings
    segments: tuple[Segment, ...]
    vp_segments: tuple[Segment, ...]
    vp_result: VanishingPointResult
    peaks: tuple[PolarPeak, ...]
    y_top: int
    far_extension: FarExtensionResult
    boundaries: dict[str, Boundary]
    regions: dict[str, LaneRegion]
    diagnostics: dict[str, Any]

    @property
    def vanishing_point(self) -> tuple[float, float]:
        return self.vp_result.point

    @property
    def width(self) -> int:
        return self.image_shape[1]

    @property
    def height(self) -> int:
        return self.image_shape[0]


# ---------------------------------------------------------------------------
# 通用图像工具
# ---------------------------------------------------------------------------


def _scaled_odd(size: int, width: int, ref_width: int = 1280) -> int:
    """按图像宽度等比缩放形态学核尺寸，并保证为不小于 3 的奇数。"""
    scaled = int(round(size * (width / float(max(160, ref_width)))))
    scaled = max(3, scaled)
    if scaled % 2 == 0:
        scaled += 1
    return scaled


def _validate_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("输入必须是 BGR 三通道图像")
    if array.dtype != np.uint8:
        raise ValueError(f"输入图像必须是 uint8，当前为 {array.dtype}")
    if array.shape[0] < 120 or array.shape[1] < 160:
        raise ValueError("输入图像太小，至少需要 160×120")
    return array


def _local_std(gray: np.ndarray, window: int) -> np.ndarray:
    """用盒式滤波计算局部灰度标准差。"""
    if window < 3:
        raise ValueError("window 必须不小于 3")
    mean = cv2.blur(gray, (window, window)).astype(np.float32)
    mean_sq = cv2.blur(gray.astype(np.float32) ** 2, (window, window))
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(variance)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    for contour in contours:
        cv2.drawContours(filled, [contour], -1, 255, -1)
    return filled


def _runs_1d(binary_row: np.ndarray, gap: int = 3) -> list[tuple[int, int]]:
    xs = np.flatnonzero(binary_row)
    if xs.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x - previous <= gap:
            previous = x
        else:
            runs.append((start, previous))
            start = previous = x
    runs.append((start, previous))
    return runs


def _polar_angle(point: tuple[float, float] | np.ndarray, vp: tuple[float, float] | np.ndarray) -> float:
    """点相对消失点的极角（度）。画面下方为正，左侧为负。"""
    dx = float(point[0]) - float(vp[0])
    dy = float(point[1]) - float(vp[1])
    return math.degrees(math.atan2(dx, dy))


def _line_from_ray(vp: tuple[float, float], theta_deg: float) -> tuple[float, float]:
    """把过消失点、极角为 theta 的射线写成 x = c0 + c1*y。"""
    slope = math.tan(math.radians(theta_deg))
    return (float(vp[0]) - slope * float(vp[1]), slope)


def _ray_x(vp: tuple[float, float], theta_deg: float, y: float) -> float:
    return float(vp[0]) + math.tan(math.radians(theta_deg)) * (y - float(vp[1]))


# ---------------------------------------------------------------------------
# 第 1 步：分带顶帽 + 黄白双通道
# ---------------------------------------------------------------------------


def enhance_markings(
    image: np.ndarray,
    config: LaneRegionConfig = DEFAULT_CONFIG,
    *,
    road_mask: RoadMaskResult | None = None,
) -> EnhancementResult:
    """按近/中/远三个水平带做白顶帽，并补检黄色标线。"""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    strip_bounds = tuple(int(round(ratio * height)) for ratio in config.strip_splits)
    tophat = np.zeros_like(gray)
    tophat_mask = np.zeros_like(gray)
    yellow_tophat = np.zeros_like(gray)

    raw_sky_cut = int(config.road_y_min_ratio * height)
    if road_mask is not None:
        top_has_sky = not bool(road_mask.mask[: max(4, int(0.06 * height))].any())
    elif raw_sky_cut > 4:
        top_v = float(np.median(hsv[:raw_sky_cut, :, 2]))
        top_p85 = float(np.percentile(hsv[:raw_sky_cut, :, 2], 85))
        top_has_sky = top_v >= 168.0 or (top_p85 >= 195.0 and top_v >= 145.0)
    else:
        top_has_sky = False

    # 大俯角监控（画面顶边无天空，路面直通 y=0）：补齐 0~strip_bounds[0] 顶带顶帽，并适度放宽远带核宽与阈值。
    if not top_has_sky and strip_bounds[0] >= 4:
        y_top_end = min(height, strip_bounds[0])
        k_top = _scaled_odd(max(15, int(config.tophat_kernels[1])), width, config.reference_width)
        se_top = cv2.getStructuringElement(cv2.MORPH_RECT, (k_top, 1))
        th_top = cv2.morphologyEx(gray[:y_top_end], cv2.MORPH_TOPHAT, se_top)
        tophat[:y_top_end] = th_top
        th_top_val = max(14, int(round(config.tophat_threshold * 0.76)))
        bg_top = gray[:y_top_end].astype(np.float32) - th_top.astype(np.float32)
        local_th_top = np.clip(th_top_val * (255.0 - bg_top) / 120.0, 9.5, float(th_top_val))
        tophat_mask[:y_top_end] = (th_top.astype(np.float32) > local_th_top).astype(np.uint8) * 255
        yellow_tophat[:y_top_end] = cv2.morphologyEx(lab[:y_top_end, :, 2], cv2.MORPH_TOPHAT, se_top)

    strip_thresh_factors = (1.0, 1.0, 1.0) if top_has_sky else (0.80, 0.90, 1.0)
    for index, kernel_width in enumerate(config.tophat_kernels):
        y0 = max(0, min(height, strip_bounds[index]))
        y1 = max(0, min(height, strip_bounds[index + 1]))
        if y1 - y0 < 2:
            continue
        eff_kw = int(kernel_width) if top_has_sky else max(int(kernel_width), 15 if index == 0 else int(kernel_width))
        k_w = _scaled_odd(eff_kw, width, config.reference_width)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
        strip_th = cv2.morphologyEx(gray[y0:y1], cv2.MORPH_TOPHAT, kernel)
        tophat[y0:y1] = strip_th
        factor = strip_thresh_factors[index] if index < len(strip_thresh_factors) else 1.0
        th_val = max(14, int(round(config.tophat_threshold * factor)))
        bg_strip = gray[y0:y1].astype(np.float32) - strip_th.astype(np.float32)
        local_th = np.clip(th_val * (255.0 - bg_strip) / 120.0, 9.5, float(th_val))
        tophat_mask[y0:y1] = (strip_th.astype(np.float32) > local_th).astype(np.uint8) * 255
        yellow_tophat[y0:y1] = cv2.morphologyEx(lab[y0:y1, :, 2], cv2.MORPH_TOPHAT, kernel)

    # 黄线不仅要求颜色在黄区，还必须是细窄顶帽亮条，防止整片黄绿草坪/中分带被误判为黄线。
    yellow_hsv = (
        (hsv[:, :, 0] >= config.yellow_hue_min)
        & (hsv[:, :, 0] <= min(config.yellow_hue_max, 36))
        & (hsv[:, :, 1] >= config.yellow_s_min)
        & (hsv[:, :, 2] >= config.yellow_v_min)
        & (lab[:, :, 2] >= config.yellow_lab_b_min)
        & (yellow_tophat > 10)
    )
    yellow_mask = yellow_hsv.astype(np.uint8) * 255

    raw_mask = cv2.bitwise_or(tophat_mask, yellow_mask)
    raw_mask = cv2.morphologyEx(
        raw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    return EnhancementResult(
        gray=gray,
        tophat=tophat,
        tophat_mask=tophat_mask,
        yellow_mask=yellow_mask,
        raw_mask=raw_mask,
        strip_bounds=strip_bounds,
    )


# ---------------------------------------------------------------------------
# 第 2 步：双层连通域
# ---------------------------------------------------------------------------


def build_road_mask(image: np.ndarray, config: LaneRegionConfig = DEFAULT_CONFIG) -> RoadMaskResult:
    """用 HSV/纹理先圈铺装路面，再填补标线裂缝。

    先保留“触底”或“触左右侧边”的低饱和低纹理连通域，再做闭运算；
    这样不会像先闭运算那样把远处植被、山坡和路面粘成一片。
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    texture = _local_std(gray, config.road_texture_window)

    # 若画面顶部 15% 并非高亮度天空（例如大俯角监控路面直通顶边 y=0），不再一刀切掉顶部路面。
    raw_sky_cut = int(config.road_y_min_ratio * height)
    if raw_sky_cut > 4:
        top_hsv = cv2.cvtColor(image[:raw_sky_cut], cv2.COLOR_BGR2HSV)
        top_patch_v = float(np.median(top_hsv[:, :, 2]))
        top_patch_s = float(np.median(top_hsv[:, :, 1]))
        top_p85_v = float(np.percentile(top_hsv[:, :, 2], 85))
        # 天空通常整体高明度（V>=170）或含高亮度低饱和天际线（P85>=200, S<60）；大俯角纯路面顶边无天空。
        y_sky_cut = raw_sky_cut if (top_patch_v >= 170.0 or (top_p85_v >= 200.0 and top_patch_s < 60.0)) else 0
    else:
        y_sky_cut = 0

    def _extract_seed(src_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray, np.ndarray]:
        src_hsv = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2HSV)
        sat = src_hsv[:, :, 1]
        val = src_hsv[:, :, 2]
        rb_gap = np.abs(src_bgr[:, :, 2].astype(np.int16) - src_bgr[:, :, 0].astype(np.int16))
        cand = (
            (sat < config.road_s_max)
            & (val > config.road_v_min)
            & (val < config.road_v_max)
            & (texture < config.road_texture_max)
            & (rb_gap < config.road_rb_max)
        ).astype(np.uint8) * 255
        if y_sky_cut > 0:
            cand[:y_sky_cut] = 0

        c_cnt, c_lbl, c_stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        k_mask = np.zeros_like(cand)
        k_ids: list[int] = []
        min_a = max(int(config.road_min_area), int(config.road_min_area_ratio * height * width))
        for lbl in range(1, c_cnt):
            lx, ly, lw, lh, area = (int(v) for v in c_stats[lbl])
            if area < min_a:
                continue
            touches_bottom = ly + lh >= 0.90 * height
            touches_side = (lx <= 2 or lx + lw >= width - 2) and ly + lh > 0.30 * height and lh > 0.12 * height
            if touches_bottom or touches_side:
                k_mask[c_lbl == lbl] = 255
                k_ids.append(lbl)
        return cand, k_mask, k_ids, sat, val, rb_gap

    road_bgr = image
    candidate, kept, kept_labels, saturation, value, red_blue_gap = _extract_seed(road_bgr)

    # 傍晚冷色调/暖黄路灯偏色自适应白平衡回退：若常规中性灰种子过少，基于下方低纹理区域自动纠偏色温。
    if not kept_labels or np.count_nonzero(kept) < int(0.035 * height * width):
        y_bot0 = int(0.52 * height)
        v_raw = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
        smooth_bottom = (
            (texture[y_bot0:] < config.road_texture_max * 1.25)
            & (v_raw[y_bot0:] > 32)
            & (v_raw[y_bot0:] < 210)
        )
        if np.count_nonzero(smooth_bottom) >= int(0.03 * height * width):
            patch_pixels = image[y_bot0:][smooth_bottom].astype(np.float32)
            med_bgr = np.median(patch_pixels, axis=0)
            lum = float(np.mean(med_bgr))
            gains = np.clip(lum / np.maximum(med_bgr, 15.0), 0.50, 1.90)
            wb_bgr = np.clip(image.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)
            cand_wb, kept_wb, labels_wb, sat_wb, val_wb, rb_wb = _extract_seed(wb_bgr)
            if np.count_nonzero(kept_wb) > np.count_nonzero(kept):
                road_bgr = wb_bgr
                candidate, kept, kept_labels = cand_wb, kept_wb, labels_wb
                saturation, value, red_blue_gap = sat_wb, val_wb, rb_wb
                if y_sky_cut > 0:
                    top_v_wb = float(np.median(val_wb[:y_sky_cut]))
                    if top_v_wb < 165.0:
                        y_sky_cut = 0
                        candidate, kept, kept_labels, saturation, value, red_blue_gap = _extract_seed(road_bgr)

    if not kept_labels:
        raise LaneRegionError(
            "未能圈出铺装路面：请检查 road_s_max / road_texture_max / road_v_max 等阈值"
        )

    # 自适应路面精化：用已确认路面样本的 Lab/HSV 统计量向相邻阴影/暗区连通生长，
    # 但不跨越边界吸附独立背景块。
    if config.road_adaptive_refine:
        sample_mask = (kept > 0) & (texture < config.road_texture_max) & (saturation < config.road_s_max)
        if np.count_nonzero(sample_mask) >= 100:
            lab = cv2.cvtColor(road_bgr, cv2.COLOR_BGR2LAB)
            a_vals = lab[:, :, 1][sample_mask].astype(np.float32)
            b_vals = lab[:, :, 2][sample_mask].astype(np.float32)
            s_vals = saturation[sample_mask].astype(np.float32)
            v_vals = value[sample_mask].astype(np.float32)
            a_med = float(np.median(a_vals))
            b_med = float(np.median(b_vals))
            a_mad = float(np.median(np.abs(a_vals - a_med)))
            b_mad = float(np.median(np.abs(b_vals - b_med)))
            s_hi = min(85.0, max(float(config.road_s_max), float(np.percentile(s_vals, 95)) + 16.0))
            v_lo = max(20.0, min(float(config.road_v_min), float(np.percentile(v_vals, 5)) - 22.0))
            v_hi = min(220.0, max(float(config.road_v_max), float(np.percentile(v_vals, 95)) + 20.0))
            orig_rb_gap = np.abs(image[:, :, 2].astype(np.int16) - image[:, :, 0].astype(np.int16))
            relaxed = (
                (np.abs(lab[:, :, 1].astype(np.float32) - a_med) <= max(10.0, 3.5 * a_mad))
                & (np.abs(lab[:, :, 2].astype(np.float32) - b_med) <= max(12.0, 3.5 * b_mad))
                & (saturation <= s_hi)
                & (value >= v_lo)
                & (value <= v_hi)
                & (texture <= config.road_texture_max * 1.45)
                & ((red_blue_gap <= config.road_rb_max + 8) | (orig_rb_gap <= config.road_rb_max + 8))
            ).astype(np.uint8) * 255
            if y_sky_cut > 0:
                relaxed[:y_sky_cut] = 0
            relaxed = cv2.bitwise_or(relaxed, kept)
            r_count, r_labels, _ = cv2.connectedComponentsWithStats(relaxed, connectivity=8)[:3]
            seed_ids = set(np.unique(r_labels[kept > 0])) - {0}
            if seed_ids:
                grown = np.isin(r_labels, list(seed_ids)).astype(np.uint8) * 255
                kept = grown

    close_k = _scaled_odd(config.road_close_kernel, width, config.reference_width)
    open_k = _scaled_odd(config.road_open_kernel, width, config.reference_width)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    mask = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, close_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = _fill_holes(mask)

    # 去掉填洞后仍过小的孤立块。
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= config.road_fill_min_area_ratio * height * width:
            cleaned[labels == label] = 255
    mask = cleaned
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    ref_row = int(config.ref_row_ratio * height)
    ref_row = max(0, min(height - 1, ref_row))
    runs = sorted(
        run
        for run in _runs_1d(mask[ref_row] > 0)
        if run[1] - run[0] >= 0.03 * width
    )
    # 斜俯视双幅兼容（如高架对向车道位于 0.75H 以上侧边出画，且远端与主幅可能呈倒 V 连通）：
    # 若参考行仅切到一幅，向上搜索被真实高纹理/高饱和中分带持续分隔的双路面走廊。
    if len(runs) == 1:
        base_r0, base_r1 = runs[0]
        orig_sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        dual_candidates: list[tuple[int, list[tuple[int, int]]]] = []
        for y_try in range(ref_row - 2, max(y_sky_cut, int(0.26 * height)), -2):
            try_runs = sorted(
                run
                for run in _runs_1d(mask[y_try] > 0)
                if run[1] - run[0] >= 0.10 * width
            )
            if len(try_runs) < 2:
                continue
            l_r, r_r = try_runs[0], try_runs[-1]
            gap_w = r_r[0] - l_r[1]
            if gap_w < max(10, int(0.035 * width)):
                continue
            # 若左右两段在默认 ref_row 处汇合进同一幅连续路面，说明仅是上方局部反光/遮挡孔洞，不可拆成双幅。
            l_in_base = min(l_r[1], base_r1) - max(l_r[0], base_r0) >= 0.45 * (l_r[1] - l_r[0])
            r_in_base = min(r_r[1], base_r1) - max(r_r[0], base_r0) >= 0.45 * (r_r[1] - r_r[0])
            if l_in_base and r_in_base:
                continue
            touches_border = l_r[0] <= 5 or r_r[1] >= width - 6
            if not touches_border:
                continue
            gap_tex = float(np.median(texture[y_try, l_r[1] : r_r[0]]))
            gap_sat = float(np.median(orig_sat[y_try, l_r[1] : r_r[0]]))
            if gap_tex >= config.road_texture_max * 0.80 or gap_sat >= 38.0:
                dual_candidates.append((y_try, [l_r, r_r]))
        if len(dual_candidates) >= max(6, int(0.05 * height)):
            pick_idx = min(len(dual_candidates) - 1, max(1, len(dual_candidates) // 4))
            ref_row, runs = dual_candidates[pick_idx]

    if not runs:
        raise LaneRegionError(
            "参考行未找到铺装路面；请检查相机视角、ref_row_ratio 或路面阈值"
        )
    if len(runs) == 1:
        if not config.allow_single_carriageway:
            raise LaneRegionError(
                "参考行只找到一段路面，无法区分左右两幅；请检查相机视角或 ref_row_ratio"
            )
        runs_at_ref: tuple[tuple[int, int], ...] = (runs[0],)
        cx = int((runs[0][0] + runs[0][1]) // 2)
        comp_label = int(labels[ref_row, cx]) or int(labels[ref_row, runs[0][0]])
        left_mask = (labels == comp_label) if comp_label > 0 else (mask > 0)
        right_mask = left_mask
    else:
        runs = [runs[0], runs[-1]]
        runs_at_ref = (runs[0], runs[1])
        lx = int((runs[0][0] + runs[0][1]) // 2)
        rx = int((runs[1][0] + runs[1][1]) // 2)
        l_label = int(labels[ref_row, lx])
        r_label = int(labels[ref_row, rx])
        if l_label > 0 and r_label > 0 and l_label != r_label:
            left_mask = labels == l_label
            right_mask = labels == r_label
        else:
            # 远端倒 V 粘连或底部粘连：逐行按路面双区间分离左右幅，单区间行按与参考行区间重叠度归属。
            left_mask = np.zeros_like(mask, dtype=bool)
            right_mask = np.zeros_like(mask, dtype=bool)
            l_ref0, l_ref1 = runs[0]
            r_ref0, r_ref1 = runs[1]
            split_x = int(round((l_ref1 + r_ref0) * 0.5))
            for y_row in range(y_sky_cut, height):
                r_list = [r for r in _runs_1d(mask[y_row] > 0) if r[1] - r[0] >= 0.03 * width]
                if len(r_list) >= 2:
                    left_mask[y_row, r_list[0][0] : r_list[0][1] + 1] = True
                    right_mask[y_row, r_list[-1][0] : r_list[-1][1] + 1] = True
                elif len(r_list) == 1:
                    r0, r1 = r_list[0]
                    ov_l = max(0, min(r1, l_ref1) - max(r0, l_ref0))
                    ov_r = max(0, min(r1, r_ref1) - max(r0, r_ref0))
                    if ov_l >= ov_r and r0 < split_x:
                        left_mask[y_row, r0 : r1 + 1] = True
                    else:
                        right_mask[y_row, r0 : r1 + 1] = True

    edge_left: list[tuple[int, int]] = []
    edge_right: list[tuple[int, int]] = []
    for y in range(y_sky_cut, height):
        lxs = np.flatnonzero(left_mask[y])
        if lxs.size:
            edge_left.append((int(lxs[0]), y))
        rxs = np.flatnonzero(right_mask[y])
        if rxs.size:
            edge_right.append((int(rxs[-1]), y))

    return RoadMaskResult(
        mask=mask,
        candidate=candidate,
        component_labels=tuple(kept_labels),
        runs_at_ref=runs_at_ref,
        ref_row=ref_row,
        edge_points_left=np.asarray(edge_left, dtype=np.float32).reshape(-1, 2),
        edge_points_right=np.asarray(edge_right, dtype=np.float32).reshape(-1, 2),
    )


def filter_markings(
    image: np.ndarray,
    enhancement: EnhancementResult,
    road_mask: RoadMaskResult,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> FilteredMarkings:
    """对顶帽标线做连通域几何过滤。

    剔除：面积过小的噪点、长宽比 < 3 的宽块（路面文字/箭头残影）、
    与垂直方向夹角 > 75° 的近水平块（横向减速标线/伸缩缝）。
    """
    height, width = image.shape[:2]
    dilate_k = _scaled_odd(15, width, config.reference_width)
    road_dilated = cv2.dilate(
        road_mask.mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
    )
    raw = cv2.bitwise_and(enhancement.raw_mask, road_dilated)
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    filtered = np.zeros_like(raw)
    components: list[MarkingComponent] = []

    road_reaches_top = bool(road_mask.mask[: max(4, int(0.05 * height))].any())
    if road_reaches_top:
        area_scale = min(1.0, (width / float(config.reference_width)) ** 2)
        min_mark_area = max(16, int(round(config.marking_min_area * area_scale)))
    else:
        min_mark_area = int(config.marking_min_area)
    lower_road = road_mask.mask[height // 2 :] > 0
    if np.any(lower_road):
        road_med_g = float(np.median(enhancement.gray[height // 2 :][lower_road]))
    elif np.any(road_mask.mask > 0):
        road_med_g = float(np.median(enhancement.gray[road_mask.mask > 0]))
    else:
        road_med_g = 120.0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_mark_area:
            continue
        x, y, w, h = (int(v) for v in stats[label, :4])
        if not road_reaches_top and y + h < config.road_y_min_ratio * height:
            continue

        ys, xs = np.where(labels == label)
        if xs.size < 4:
            continue
        points = np.column_stack([xs, ys]).astype(np.float64)
        center = points.mean(axis=0)
        centered = points - center
        covariance = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        direction = eigenvectors[:, int(np.argmax(eigenvalues))]
        projection = centered @ direction
        lo, hi = np.percentile(projection, [2.0, 98.0])
        length = float(hi - lo)
        if length < config.marking_min_length:
            continue
        p1 = center + direction * lo
        p2 = center + direction * hi
        if p1[1] > p2[1]:
            p1, p2 = p2, p1
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        angle_from_vertical = math.degrees(math.atan2(abs(dx), abs(dy)))
        width_estimate = max(1.0, area / max(length, 1.0))
        aspect = length / width_estimate

        # 按方法要求显式使用最小外接矩形复核长宽比；
        # PCA 端点仍用于后续线段拟合，避免最小外接矩形角度约定差异。
        rectangle = cv2.minAreaRect(points.astype(np.float32))
        rect_w, rect_h = rectangle[1]
        rect_short = max(1.0, min(float(rect_w), float(rect_h)))
        rect_aspect = max(float(rect_w), float(rect_h)) / rect_short
        aspect = min(aspect, rect_aspect)
        width_estimate = max(width_estimate, rect_short)

        if aspect < config.marking_min_aspect:
            continue
        if angle_from_vertical > config.marking_max_angle_from_vertical:
            continue

        # 剔除深色垂直挡墙砌块/拼接缝等暗区伪亮条：其自身灰度偏暗且所处背景显著暗于路面。
        if float((enhancement.yellow_mask[ys, xs] > 0).mean()) < 0.30:
            comp_g = float(np.median(enhancement.gray[ys, xs]))
            y0_loc = max(0, int(center[1]) - 18)
            y1_loc = min(height, int(center[1]) + 19)
            x0_loc = max(0, int(center[0]) - 18)
            x1_loc = min(width, int(center[0]) + 19)
            loc_g = float(np.median(enhancement.gray[y0_loc:y1_loc, x0_loc:x1_loc]))
            if comp_g < min(155.0, road_med_g * 1.28) and loc_g < road_med_g * 0.86:
                continue

        # 每 2 个像素取 1 个，控制后续拟合的规模。
        sampled = points[::2]
        filtered[labels == label] = 255
        components.append(
            MarkingComponent(
                label=label,
                area=area,
                bbox=(x, y, w, h),
                center=(float(center[0]), float(center[1])),
                p1=(float(p1[0]), float(p1[1])),
                p2=(float(p2[0]), float(p2[1])),
                length=length,
                width=width_estimate,
                angle_from_vertical=angle_from_vertical,
                aspect=aspect,
                pixels=sampled,
            )
        )

    if not components:
        raise LaneRegionError("标线几何过滤后没有剩余连通域：请检查顶帽阈值/最小面积")
    return FilteredMarkings(mask=filtered, components=tuple(components))


# ---------------------------------------------------------------------------
# 第 3 步：线段提取 + RANSAC 消失点
# ---------------------------------------------------------------------------


def _marking_support(
    p1: tuple[float, float],
    p2: tuple[float, float],
    marking_mask: np.ndarray,
) -> float:
    height, width = marking_mask.shape[:2]
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    samples = max(2, int(length / 4.0))
    hits = 0
    for index in range(samples + 1):
        t = index / samples
        x = int(round(p1[0] + (p2[0] - p1[0]) * t))
        y = int(round(p1[1] + (p2[1] - p1[1]) * t))
        if 0 <= x < width and 0 <= y < height:
            if marking_mask[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].any():
                hits += 1
    return hits / (samples + 1)


def _detect_lsd_segments(image: np.ndarray) -> list[tuple[float, float, float, float]]:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    result = detector.detect(image)
    if result is None or result[0] is None:
        return []
    lines = np.asarray(result[0]).reshape(-1, 4)
    return [tuple(float(v) for v in line) for line in lines]


def detect_segments(
    image: np.ndarray,
    markings: FilteredMarkings,
    road_mask: RoadMaskResult,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> list[Segment]:
    """LSD + 概率霍夫 + 连通域主轴，三路互补提取标线段。"""
    height, width = image.shape[:2]
    dilate_k = _scaled_odd(15, width, config.reference_width)
    road_dilated = cv2.dilate(
        road_mask.mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
    )
    segments: list[Segment] = []

    def accept(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        source: str,
    ) -> None:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < config.segment_min_length:
            return
        angle = math.degrees(math.atan2(abs(x2 - x1), abs(y2 - y1)))
        if angle > config.segment_max_angle_from_vertical:
            return
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (0 <= mx < width and 0 <= my < height):
            return
        if road_dilated[int(my), int(mx)] == 0:
            return
        support = _marking_support((x1, y1), (x2, y2), markings.mask)
        if support < config.segment_mark_support_min:
            return
        segments.append(
            Segment(
                p1=(x1, y1),
                p2=(x2, y2),
                length=length,
                source=source,
                support=support,
            )
        )

    for x1, y1, x2, y2 in _detect_lsd_segments(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)):
        accept(x1, y1, x2, y2, "lsd")

    hough = cv2.HoughLinesP(
        markings.mask,
        1,
        np.pi / 180.0,
        threshold=int(config.hough_threshold),
        minLineLength=int(config.hough_min_line_length),
        maxLineGap=int(config.hough_max_line_gap),
    )
    if hough is not None:
        for x1, y1, x2, y2 in np.asarray(hough).reshape(-1, 4):
            accept(float(x1), float(y1), float(x2), float(y2), "hough")

    for component in markings.components:
        segments.append(
            Segment(
                p1=component.p1,
                p2=component.p2,
                length=component.length,
                source="component",
                support=1.0,
            )
        )

    # 去除几乎重合的重复线段，减少 Hough 多解对投票的偏置。
    deduplicated: list[Segment] = []
    for segment in sorted(segments, key=lambda item: -item.length):
        midpoint = segment.midpoint
        angle = math.degrees(
            math.atan2(segment.p2[1] - segment.p1[1], segment.p2[0] - segment.p1[0])
        ) % 180.0
        duplicate = False
        for kept in deduplicated:
            kept_midpoint = kept.midpoint
            if math.hypot(midpoint[0] - kept_midpoint[0], midpoint[1] - kept_midpoint[1]) > 12:
                continue
            kept_angle = math.degrees(
                math.atan2(kept.p2[1] - kept.p1[1], kept.p2[0] - kept.p1[0])
            ) % 180.0
            difference = abs(angle - kept_angle)
            difference = min(difference, 180.0 - difference)
            if difference < 2.5:
                duplicate = True
                break
        if not duplicate:
            deduplicated.append(segment)

    if len(deduplicated) < 2:
        raise LaneRegionError("有效线段不足 2 条，无法估计消失点")
    return deduplicated


def _prepare_segment_arrays(
    segments: list[Segment] | tuple[Segment, ...],
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for segment in segments:
        x1, y1 = segment.p1
        x2, y2 = segment.p2
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            continue
        direction = np.array([dx / length, dy / length], dtype=np.float64)
        normal = np.array([direction[1], -direction[0]], dtype=np.float64)
        prepared.append(
            {
                "q": np.array([x1, y1], dtype=np.float64),
                "d": direction,
                "n": normal,
                "mid": np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0]),
                "length": length,
            }
        )
    return prepared


def _vp_inliers(
    prepared: list[dict[str, Any]],
    vp: np.ndarray,
    config: LaneRegionConfig,
) -> list[int]:
    inliers: list[int] = []
    for index, item in enumerate(prepared):
        delta = vp - item["mid"]
        norm = float(np.linalg.norm(delta))
        if norm < 1e-6 or delta[1] > -2.0:
            continue
        delta_unit = delta / norm
        cosine = float(np.dot(delta_unit, -item["d"]))
        cosine = max(-1.0, min(1.0, cosine))
        angle = math.degrees(math.acos(cosine))
        if angle > config.vp_angle_tolerance_deg:
            continue
        distance = abs(float(item["n"] @ (vp - item["q"])))
        if distance > config.vp_line_distance_px:
            continue
        inliers.append(index)
    return inliers


def _refine_vp(
    prepared: list[dict[str, Any]],
    vp: np.ndarray,
    config: LaneRegionConfig,
) -> tuple[np.ndarray, list[int]]:
    current = vp.astype(np.float64)
    inliers: list[int] = []
    for _ in range(max(1, config.vp_refine_iterations)):
        inliers = _vp_inliers(prepared, current, config)
        if len(inliers) < 2:
            break
        matrix = np.zeros((2, 2), dtype=np.float64)
        vector = np.zeros(2, dtype=np.float64)
        for index in inliers:
            item = prepared[index]
            weight = min(item["length"], 250.0)
            normal = item["n"]
            matrix += weight * np.outer(normal, normal)
            vector += weight * float(normal @ item["q"]) * normal
        if abs(float(np.linalg.det(matrix))) < 1e-9:
            break
        updated = np.linalg.solve(matrix, vector)
        if not np.all(np.isfinite(updated)):
            break
        if float(np.linalg.norm(updated - current)) < 0.03:
            current = updated
            break
        current = updated
    return current, _vp_inliers(prepared, current, config)


def ransac_vanishing_point(
    segments: list[Segment] | tuple[Segment, ...],
    image_shape: tuple[int, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
    *,
    initial: tuple[float, float] | None = None,
) -> VanishingPointResult:
    """随机抽样线段对求交点，用角度 + 线距双重内点判据投票，锁定主消失点。"""
    height, width = image_shape
    prepared = _prepare_segment_arrays(segments)
    if len(prepared) < 2:
        raise LaneRegionError("可用线段少于 2 条，无法估计消失点")

    if initial is not None:
        vp, inliers = _refine_vp(prepared, np.array(initial, dtype=np.float64), config)
        return VanishingPointResult(
            point=(float(vp[0]), float(vp[1])),
            inlier_indices=tuple(inliers),
            score=sum(min(prepared[i]["length"], 250.0) for i in inliers),
            iterations=0,
        )

    rng = random.Random(0)
    best_vp: np.ndarray | None = None
    best_score = -1.0
    best_inliers: list[int] = []
    x_min = -config.vp_x_margin_ratio * width
    x_max = (1.0 + config.vp_x_margin_ratio) * width
    y_min = config.vp_y_min_ratio * height
    y_max = config.vp_y_max_ratio * height
    parallel_cosine = math.cos(math.radians(config.vp_angle_tolerance_deg))

    for _ in range(max(1, config.vp_ransac_iterations)):
        i, j = rng.sample(range(len(prepared)), 2)
        first, second = prepared[i], prepared[j]
        if abs(float(np.dot(first["d"], second["d"]))) > parallel_cosine:
            continue
        matrix = np.stack([first["n"], second["n"]])
        if abs(float(np.linalg.det(matrix))) < 1e-9:
            continue
        rhs = np.array(
            [first["n"] @ first["q"], second["n"] @ second["q"]], dtype=np.float64
        )
        try:
            vp = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            continue
        if not (x_min <= vp[0] <= x_max and y_min <= vp[1] <= y_max):
            continue
        inliers = _vp_inliers(prepared, vp, config)
        if len(inliers) < 2:
            continue
        score = sum(min(prepared[index]["length"], 250.0) for index in inliers)
        if score > best_score:
            best_score = score
            best_vp = vp
            best_inliers = inliers

    if best_vp is None:
        # 极端兜底：用全部线段的最小二乘交点。
        matrix = np.zeros((2, 2), dtype=np.float64)
        vector = np.zeros(2, dtype=np.float64)
        for item in prepared:
            weight = min(item["length"], 250.0) * item["support"]
            normal = item["n"]
            matrix += weight * np.outer(normal, normal)
            vector += weight * float(normal @ item["q"]) * normal
        if abs(float(np.linalg.det(matrix))) < 1e-9:
            raise LaneRegionError("RANSAC 未找到有效消失点，请检查线段质量")
        best_vp = np.linalg.solve(matrix, vector)

    vp, inliers = _refine_vp(prepared, best_vp, config)
    return VanishingPointResult(
        point=(float(vp[0]), float(vp[1])),
        inlier_indices=tuple(inliers),
        score=sum(min(prepared[index]["length"], 250.0) for index in inliers),
        iterations=config.vp_ransac_iterations,
    )


def detect_guardrail_segments(
    image: np.ndarray,
    road_mask: RoadMaskResult,
    vp: tuple[float, float],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> list[Segment]:
    """补采中央隔离带护栏的纵向强梯度边缘，仅用于稳定消失点。"""
    if not config.use_guardrail_segments or len(road_mask.runs_at_ref) < 2:
        return []
    height, width = image.shape[:2]
    left_run, right_run = road_mask.runs_at_ref[0], road_mask.runs_at_ref[-1]
    ref_y = road_mask.ref_row
    left_theta = _polar_angle((left_run[1], ref_y), vp)
    right_theta = _polar_angle((right_run[0], ref_y), vp)
    theta_min = min(left_theta, right_theta) + config.guardrail_angle_margin_deg
    theta_max = max(left_theta, right_theta) - config.guardrail_angle_margin_deg
    if theta_max <= theta_min:
        return []

    road_dilated = cv2.dilate(
        road_mask.mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    )
    segments: list[Segment] = []
    for x1, y1, x2, y2 in _detect_lsd_segments(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < config.guardrail_min_length:
            continue
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (0 <= mx < width and 0.30 * height <= my < height):
            continue
        if road_dilated[int(my), int(mx)] > 0:
            continue
        theta = _polar_angle((mx, my), vp)
        if not (theta_min <= theta <= theta_max):
            continue
        angle = math.degrees(math.atan2(abs(x2 - x1), abs(y2 - y1)))
        if angle > 70:
            continue
        # 只保留延长线指向临时消失点的纵向护栏梁；立柱本身不指向消失点。
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        direction = np.array([dx / length, dy / length])
        delta = np.array([mx - vp[0], my - vp[1]])
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm < 1e-6 or delta[1] < 0:
            continue
        toward_vp = -delta / delta_norm
        upward = -direction if dy > 0 else direction
        cosine = float(np.dot(toward_vp, upward))
        cosine = max(-1.0, min(1.0, cosine))
        if math.degrees(math.acos(cosine)) > config.vp_angle_tolerance_deg:
            continue
        segments.append(
            Segment(p1=(x1, y1), p2=(x2, y2), length=length, source="guardrail", support=0.5)
        )
    return segments


# ---------------------------------------------------------------------------
# 第 4 步：极角聚类与边界选择
# ---------------------------------------------------------------------------


def _polar_histogram(
    components: tuple[MarkingComponent, ...],
    vp: tuple[float, float],
    config: LaneRegionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bin_width = config.polar_bin_deg
    bins = int(round(180.0 / bin_width))
    histogram = np.zeros(bins, dtype=np.float64)
    thetas: list[float] = []
    weights: list[float] = []
    for component in components:
        theta = _polar_angle(component.center, vp)
        weight = math.sqrt(max(1.0, component.area))
        thetas.append(theta)
        weights.append(weight)
        index = int(round((theta + 90.0) / bin_width))
        index = max(0, min(bins - 1, index))
        histogram[index] += weight
    kernel = np.array([1.0, 2.0, 4.0, 2.0, 1.0], dtype=np.float64) / 10.0
    smoothed = np.convolve(np.pad(histogram, (2, 2), mode="constant"), kernel, mode="valid")
    centers = -90.0 + (np.arange(bins) + 0.5) * bin_width
    return centers, histogram, smoothed, np.asarray(thetas), np.asarray(weights)


def polar_histogram_curve(
    components: tuple[MarkingComponent, ...],
    vp: tuple[float, float],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回极角直方图的 bin 中心、原始权重和平滑曲线，供诊断图使用。"""
    centers, histogram, smoothed, _, _ = _polar_histogram(components, vp, config)
    return centers, histogram, smoothed


def _adaptive_polar_span(theta_deg: float, base_deg: float, floor_deg: float) -> float:
    """按 cos²θ 自适应缩放极角容差：大斜角（60°~75°）车道间距角度被压缩，防止邻近车道线被合并。"""
    cos_t = math.cos(math.radians(theta_deg))
    return min(base_deg, max(floor_deg, base_deg * 2.0 * (cos_t * cos_t)))


def polar_clusters(
    components: tuple[MarkingComponent, ...],
    vp: tuple[float, float],
    ref_row: int,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> list[PolarPeak]:
    """以消失点为极点做加权极角直方图，峰即贯穿全图的车道边界射线。"""
    bin_width = config.polar_bin_deg
    bins = int(round(180.0 / bin_width))
    _, _, smoothed, theta_array, weight_array = _polar_histogram(components, vp, config)
    thetas = theta_array.tolist()
    weights = weight_array.tolist()
    threshold = max(config.polar_peak_min_weight, config.polar_peak_min_ratio * float(smoothed.max()))
    peak_indices: list[int] = []
    for index in range(2, bins - 2):
        if smoothed[index] >= smoothed[index - 1] and smoothed[index] > smoothed[index + 1]:
            if smoothed[index] >= threshold:
                peak_indices.append(index)

    merged: list[tuple[float, float]] = []
    for index in peak_indices:
        theta = -90.0 + index * bin_width
        weight = float(smoothed[index])
        merge_tol = _adaptive_polar_span(theta, config.polar_peak_merge_deg, 0.55)
        if merged and abs(theta - merged[-1][0]) < merge_tol:
            if weight > merged[-1][1]:
                merged[-1] = (theta, weight)
        else:
            merged.append((theta, weight))

    peaks: list[PolarPeak] = []
    for theta, weight in merged:
        win_tol = _adaptive_polar_span(theta, config.polar_peak_window_deg, 0.45)
        selected = [
            (component_theta, component_weight, component.label)
            for component_theta, component_weight, component in zip(thetas, weights, components)
            if abs(component_theta - theta) <= win_tol
        ]
        if not selected:
            continue
        total_weight = sum(item[1] for item in selected)
        refined_theta = sum(item[0] * item[1] for item in selected) / total_weight
        labels = tuple(sorted(item[2] for item in selected))
        x_ref = _ray_x(vp, refined_theta, ref_row)
        peaks.append(
            PolarPeak(
                theta=float(refined_theta),
                weight=float(total_weight),
                x_ref=float(x_ref),
                component_labels=labels,
            )
        )

    if not peaks:
        raise LaneRegionError("极角直方图没有找到有效峰")
    return peaks


def _compute_occupancy_stats(
    theta: float,
    vp: tuple[float, float],
    marking_mask: np.ndarray,
    road_mask: np.ndarray,
    y_top: int,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> tuple[float, int, float]:
    """沿射线统计标线总占空比与最长连续实线段占比（区分真连续实线与高占空比多段虚线）。"""
    height, width = marking_mask.shape[:2]
    marking_dilated = cv2.dilate(
        marking_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    road_dilated = cv2.dilate(road_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    base_half = max(1, int(config.occupancy_halfwidth))
    cos_t = max(0.32, abs(math.cos(math.radians(theta))))
    half_width = max(base_half, int(round(base_half / cos_t)))
    hit_seq: list[int] = []
    for y in range(max(0, y_top), height, max(1, int(config.occupancy_sample_step))):
        x = int(round(_ray_x(vp, theta, y)))
        if x < 0 or x >= width:
            continue
        x0 = max(0, x - half_width)
        x1 = min(width, x + half_width + 1)
        y0 = max(0, y - 1)
        y1 = min(height, y + 2)
        if not road_dilated[y0:y1, x0:x1].any():
            continue
        hit_seq.append(1 if marking_dilated[y0:y1, x0:x1].any() else 0)
    valid = len(hit_seq)
    if valid < 5:
        return 0.0, valid, 0.0
    hits = sum(hit_seq)
    # 仅修补单个孤立采样漏点（细微裂缝），避免把小分辨率远端虚线段桥接成假实线。
    bridged = list(hit_seq)
    for idx in range(1, valid - 1):
        if bridged[idx] == 0 and bridged[idx - 1] == 1 and bridged[idx + 1] == 1:
            bridged[idx] = 1
    max_run = 0
    cur_run = 0
    for val in bridged:
        if val:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return hits / valid, valid, max_run / valid


def compute_occupancy(
    theta: float,
    vp: tuple[float, float],
    marking_mask: np.ndarray,
    road_mask: np.ndarray,
    y_top: int,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> tuple[float, int]:
    """沿射线统计标线占空比：实线高、虚线低、路侧立柱等短块很低。"""
    occ, valid, _ = _compute_occupancy_stats(
        theta, vp, marking_mask, road_mask, y_top, config
    )
    return occ, valid


def assign_peaks_to_carriageways(
    peaks: list[PolarPeak],
    road_mask: RoadMaskResult,
    vp: tuple[float, float],
    y_top: int,
    marking_mask: np.ndarray,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> dict[str, list[PolarPeak]]:
    """按参考行的路面区间给峰归属（支持双幅与单幅），并计算占空比。"""
    tolerance = config.peak_assign_tolerance_px
    single_mode = len(road_mask.runs_at_ref) == 1
    if single_mode:
        single_run = road_mask.runs_at_ref[0]
        sides: dict[str, list[PolarPeak]] = {"single": []}
    else:
        left_run, right_run = road_mask.runs_at_ref[0], road_mask.runs_at_ref[-1]
        sides = {"left": [], "right": []}

    for peak in peaks:
        x_top_ray = _ray_x(vp, peak.theta, max(0, y_top))
        if single_mode:
            in_ref = single_run[0] - tolerance <= peak.x_ref <= single_run[1] + tolerance
            exits_side_in_road = (
                (peak.x_ref < single_run[0] and single_run[0] <= x_top_ray <= single_run[1])
                or (peak.x_ref > single_run[1] and single_run[0] <= x_top_ray <= single_run[1])
            )
            if in_ref or exits_side_in_road:
                side = "single"
            else:
                continue
        else:
            split_mid = 0.5 * (left_run[1] + right_run[0])
            split_theta = _polar_angle((split_mid, float(road_mask.ref_row)), vp)
            width_img = marking_mask.shape[1]
            if (
                left_run[0] - tolerance <= peak.x_ref <= left_run[1] + tolerance
                or (peak.x_ref < left_run[0] - tolerance and peak.theta < split_theta and 0.0 <= x_top_ray < width_img)
            ):
                side = "left"
            elif (
                right_run[0] - tolerance <= peak.x_ref <= right_run[1] + tolerance
                or (peak.x_ref > right_run[1] + tolerance and peak.theta > split_theta and 0.0 <= x_top_ray < width_img)
            ):
                side = "right"
            else:
                continue
        occupancy, valid, max_run_ratio = _compute_occupancy_stats(
            peak.theta, vp, marking_mask, road_mask.mask, y_top, config
        )
        is_solid = occupancy >= config.solid_occupancy_min and (
            occupancy >= 0.72 or max_run_ratio >= 0.40
        )
        sides[side].append(
            PolarPeak(
                theta=peak.theta,
                weight=peak.weight,
                x_ref=peak.x_ref,
                component_labels=peak.component_labels,
                occupancy=occupancy,
                valid_y_count=valid,
                is_solid=is_solid,
                side=side,
            )
        )
    for side in sides:
        sides[side].sort(key=lambda item: item.x_ref)
    return sides


def select_core_boundaries(
    side_peaks: dict[str, list[PolarPeak]],
    run_width: dict[str, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> dict[str, dict[str, Any]]:
    """选出主边界：双幅为每幅内外实线；单幅为最左与最右连续实线。"""
    selected: dict[str, dict[str, Any]] = {}
    def _dedup_dividers(
        dividers: list[PolarPeak], left_x: float, right_x: float
    ) -> list[PolarPeak]:
        """剔除车道中间偶发沥青修补缝/裂缝产生的过密伪分隔峰。"""
        if len(dividers) < 2:
            return dividers
        ordered = sorted(dividers, key=lambda item: item.x_ref)
        xs = [left_x] + [p.x_ref for p in ordered] + [right_x]
        est_step = float(np.median(np.diff(xs)))
        min_gap = 0.58 * est_step
        kept_divs: list[PolarPeak] = []
        for p in ordered:
            if kept_divs and (p.x_ref - kept_divs[-1].x_ref) < min_gap:
                if p.weight * max(0.1, p.occupancy) > kept_divs[-1].weight * max(0.1, kept_divs[-1].occupancy):
                    kept_divs[-1] = p
            else:
                kept_divs.append(p)
        return kept_divs

    for side, peaks in side_peaks.items():
        if not peaks:
            if side == "single":
                selected[side] = {"left_outer": None, "right_outer": None, "dividers": []}
            else:
                selected[side] = {"inner": None, "outer": None, "dividers": []}
            continue
        def _peak_is_solid(p: PolarPeak) -> bool:
            return p.is_solid or (p.valid_y_count == 0 and p.occupancy >= config.solid_occupancy_min)

        minimum_separation = config.min_boundary_separation_ratio * run_width.get(side, 100)
        solid = [peak for peak in peaks if _peak_is_solid(peak)]
        dashed = [peak for peak in peaks if peak.occupancy >= config.dashed_occupancy_min]

        if side == "single":
            pool = solid or dashed or peaks
            if len(solid) >= 2 and len(dashed) >= 2:
                d_span = max(p.x_ref for p in dashed) - min(p.x_ref for p in dashed)
                s_span = max(p.x_ref for p in solid) - min(p.x_ref for p in solid)
                if d_span > 1e-3 and s_span < 0.45 * d_span:
                    pool = dashed

            run_w_single = run_width.get("single", 1000)
            in_run_dashed = sorted(
                [
                    p
                    for p in dashed
                    if not _peak_is_solid(p)
                    and -config.peak_assign_tolerance_px <= p.x_ref <= run_w_single + config.peak_assign_tolerance_px
                ],
                key=lambda item: item.x_ref,
            )
            only_dashed = in_run_dashed if len(in_run_dashed) >= 2 else sorted(
                [p for p in dashed if not _peak_is_solid(p)], key=lambda item: item.x_ref
            )
            if len(only_dashed) >= 2:
                lane_step = float(np.median(np.diff([p.x_ref for p in only_dashed])))
                d_min, d_max = only_dashed[0], only_dashed[-1]
                # 从最外侧车道虚线向外行走，遇到的第一条连续实线即为车行道边缘线（避免跨过路缘抓住护栏/挡墙顶线）。
                left_solids = [p for p in solid if p.x_ref <= d_min.x_ref - 0.45 * lane_step]
                right_solids = [p for p in solid if p.x_ref >= d_max.x_ref + 0.45 * lane_step]
                if left_solids:
                    left_outer = max(left_solids, key=lambda p: p.x_ref)
                else:
                    left_cands = [
                        p
                        for p in pool
                        if d_min.x_ref - 1.65 * lane_step <= p.x_ref <= d_min.x_ref - 0.45 * lane_step
                    ]
                    left_outer = (
                        min(left_cands, key=lambda p: abs((d_min.x_ref - p.x_ref) - lane_step))
                        if left_cands
                        else min(pool, key=lambda item: item.x_ref)
                    )
                right_pool = [
                    peak for peak in pool if peak.x_ref >= left_outer.x_ref + minimum_separation
                ] or [
                    peak for peak in peaks if peak.x_ref >= left_outer.x_ref + minimum_separation
                ]
                if not right_pool:
                    raise LaneRegionError("单幅模式未能找到左右两条主边界，请检查顶帽/消失点参数")
                right_solids_valid = [p for p in right_solids if p.x_ref >= left_outer.x_ref + minimum_separation]
                if right_solids_valid:
                    right_outer = min(right_solids_valid, key=lambda p: p.x_ref)
                else:
                    right_cands = [
                        p
                        for p in right_pool
                        if d_max.x_ref + 0.45 * lane_step <= p.x_ref <= d_max.x_ref + 1.65 * lane_step
                    ]
                    right_outer = (
                        min(right_cands, key=lambda p: abs((p.x_ref - d_max.x_ref) - lane_step))
                        if right_cands
                        else max(right_pool, key=lambda item: item.x_ref)
                    )
            else:
                left_outer = min(pool, key=lambda item: item.x_ref)
                right_pool = [
                    peak for peak in pool if peak.x_ref >= left_outer.x_ref + minimum_separation
                ]
                if not right_pool:
                    right_pool = [
                        peak for peak in peaks if peak.x_ref >= left_outer.x_ref + minimum_separation
                    ]
                if not right_pool:
                    raise LaneRegionError("单幅模式未能找到左右两条主边界，请检查顶帽/消失点参数")
                right_outer = max(right_pool, key=lambda item: item.x_ref)

            interior = [
                peak
                for peak in peaks
                if left_outer.x_ref + minimum_separation * 0.5
                <= peak.x_ref
                <= right_outer.x_ref - minimum_separation * 0.5
                and peak.occupancy >= config.dashed_occupancy_min
            ]
            interior.sort(key=lambda item: item.x_ref)
            interior = _dedup_dividers(interior, left_outer.x_ref, right_outer.x_ref)
            selected[side] = {
                "left_outer": left_outer,
                "right_outer": right_outer,
                "dividers": interior,
            }
            continue

        if side == "left":
            inner_pool = solid or dashed or peaks
            if dashed and inner_pool is solid:
                max_dashed_x = max(p.x_ref for p in dashed)
                if max(p.x_ref for p in solid) < max_dashed_x - 0.5 * minimum_separation:
                    inner_pool = dashed
            inner = max(inner_pool, key=lambda item: item.x_ref)
            # 若中分带混凝土路缘石产生双平行亮边，且两者间无虚线而外侧仍有车道峰，取靠行车道一侧的实线作内边界。
            near_inner_solids = [
                p
                for p in solid
                if 0 < inner.x_ref - p.x_ref <= 1.85 * minimum_separation
                and not any(p.x_ref < d.x_ref < inner.x_ref and not _peak_is_solid(d) for d in dashed)
                and any(other.x_ref <= p.x_ref - minimum_separation for other in peaks)
            ]
            if near_inner_solids:
                inner = min(near_inner_solids, key=lambda item: item.x_ref)
            outer_pool = [
                peak
                for peak in peaks
                if peak.x_ref <= inner.x_ref - minimum_separation
            ]
            outer_pool.sort(key=lambda item: item.x_ref)
        else:
            inner_pool = solid or dashed or peaks
            if dashed and inner_pool is solid:
                min_dashed_x = min(p.x_ref for p in dashed)
                if min(p.x_ref for p in solid) > min_dashed_x + 0.5 * minimum_separation:
                    inner_pool = dashed
            inner = min(inner_pool, key=lambda item: item.x_ref)
            near_inner_solids = [
                p
                for p in solid
                if 0 < p.x_ref - inner.x_ref <= 1.85 * minimum_separation
                and not any(inner.x_ref < d.x_ref < p.x_ref and not _peak_is_solid(d) for d in dashed)
                and any(other.x_ref >= p.x_ref + minimum_separation for other in peaks)
            ]
            if near_inner_solids:
                inner = max(near_inner_solids, key=lambda item: item.x_ref)
            outer_pool = [
                peak
                for peak in peaks
                if peak.x_ref >= inner.x_ref + minimum_separation
            ]
            outer_pool.sort(key=lambda item: -item.x_ref)

        # 若内边界与外侧之间存在虚线分隔线，从最外侧虚线向外遇到的第一条实线即为车行道外边缘线
        # （防止高架桥防撞护栏亮边排在真正外实线外侧时被误选为 outer，吞掉应急车道）。
        outer_dashed_only = [
            p for p in outer_pool if p.occupancy >= config.dashed_occupancy_min and not _peak_is_solid(p)
        ]
        outer: PolarPeak | None = None
        if outer_dashed_only:
            if side == "left":
                d_edge = min(outer_dashed_only, key=lambda p: p.x_ref)
                step_est = (inner.x_ref - d_edge.x_ref) / max(1, len(outer_dashed_only))
                cands_solid = [
                    p for p in outer_pool if _peak_is_solid(p) and p.x_ref <= d_edge.x_ref - 0.45 * step_est
                ]
                if cands_solid:
                    outer = max(cands_solid, key=lambda p: p.x_ref)
            else:
                d_edge = max(outer_dashed_only, key=lambda p: p.x_ref)
                step_est = (d_edge.x_ref - inner.x_ref) / max(1, len(outer_dashed_only))
                cands_solid = [
                    p for p in outer_pool if _peak_is_solid(p) and p.x_ref >= d_edge.x_ref + 0.45 * step_est
                ]
                if cands_solid:
                    outer = min(cands_solid, key=lambda p: p.x_ref)
        if outer is None:
            outer = next(
                (peak for peak in outer_pool if _peak_is_solid(peak)),
                None,
            )
        infer_outer = False
        if outer is None:
            dashed_outer = [
                peak for peak in outer_pool if peak.occupancy >= config.dashed_occupancy_min
            ]
            if len(dashed_outer) == 1:
                step1 = abs(dashed_outer[0].x_ref - inner.x_ref)
                extra_div = [
                    peak
                    for peak in outer_pool
                    if peak not in dashed_outer
                    and peak.occupancy >= 0.08
                    and 1.65 * step1 <= abs(peak.x_ref - inner.x_ref) <= 2.35 * step1
                ]
                if extra_div:
                    dashed_outer.append(max(extra_div, key=lambda p: p.weight * p.occupancy))
            if dashed_outer:
                # 外侧未检出实线但有车道虚线（如下沉式挡墙路或外实线磨损）：所有虚线均保留为分隔线，外边界由车道等间距/路缘推断。
                infer_outer = True
                interior = sorted(dashed_outer, key=lambda item: item.x_ref)
                selected[side] = {
                    "inner": inner,
                    "outer": None,
                    "dividers": interior,
                    "infer_outer": True,
                }
                continue
            if outer_pool:
                outer = outer_pool[0]
        if outer is None and not infer_outer:
            raise LaneRegionError(f"{side} 幅没有找到外侧主边界，请检查顶帽/消失点参数")

        if side == "left":
            interior = [
                peak
                for peak in peaks
                if inner.x_ref - minimum_separation * 0.5 >= peak.x_ref
                >= outer.x_ref + minimum_separation * 0.5
                and peak.occupancy >= config.dashed_occupancy_min
            ]
        else:
            interior = [
                peak
                for peak in peaks
                if inner.x_ref + minimum_separation * 0.5 <= peak.x_ref
                <= outer.x_ref - minimum_separation * 0.5
                and peak.occupancy >= config.dashed_occupancy_min
            ]
        interior.sort(key=lambda item: item.x_ref)
        l_x = min(inner.x_ref, outer.x_ref)
        r_x = max(inner.x_ref, outer.x_ref)
        interior = _dedup_dividers(interior, l_x, r_x)
        selected[side] = {"inner": inner, "outer": outer, "dividers": interior, "infer_outer": False}
    return selected


def fit_boundary(
    peak: PolarPeak,
    components: tuple[MarkingComponent, ...],
    vp: tuple[float, float],
    y_top: int,
    name: str,
    kind: str,
    image_height: int,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> Boundary:
    """用峰附近的连通域像素稳健拟合边界，必要时做远端二次曲线修正。"""
    win_tol = _adaptive_polar_span(peak.theta, config.polar_peak_window_deg, 0.45)
    support = [
        component
        for component in components
        if abs(_polar_angle(component.center, vp) - peak.theta) <= win_tol
    ]
    if not support:
        coefficients = _line_from_ray(vp, peak.theta)
        return Boundary(
            name=name,
            side=peak.side,
            kind=kind,
            theta=peak.theta,
            occupancy=peak.occupancy,
            coefficients=coefficients,
            is_solid=peak.is_solid,
            support_labels=(),
        )

    def evaluate(coefficients_to_use: tuple[float, ...], y: np.ndarray | float) -> np.ndarray:
        y_array = np.asarray(y, dtype=np.float64)
        value = np.zeros_like(y_array)
        for power, coefficient in enumerate(coefficients_to_use):
            value = value + coefficient * (y_array**power)
        return value

    # 缓弯扩展：若中远段标线因弯道偏出直射线极角窗，自下而上按近邻切线距离谨慎吸纳。
    if config.boundary_curve_follow_px > 0 and len(support) >= 2:
        seed_pts = np.concatenate([c.pixels for c in support], axis=0).astype(np.float64)
        seed_line = cv2.fitLine(
            seed_pts.astype(np.float32).reshape(-1, 1, 2), cv2.DIST_HUBER, 0, 0.01, 0.01
        )
        svx, svy, sx0, sy0 = (float(v) for v in seed_line.reshape(-1))
        if abs(svy) > 1e-6 and abs(svx / svy) <= 5.5:
            s_slope = svx / svy
            s_intercept = sx0 - s_slope * sy0
            seed_angle = math.degrees(math.atan2(abs(s_slope), 1.0))
            used_labels = {c.label for c in support}
            follow_tol = min(14.0, float(config.boundary_curve_follow_px))
            for comp in sorted(components, key=lambda c: -c.center[1]):
                if comp.label in used_labels or comp.center[1] < y_top - 10:
                    continue
                if abs(comp.angle_from_vertical - seed_angle) > 18.0:
                    continue
                x_pred = s_intercept + s_slope * comp.center[1]
                if abs(comp.center[0] - x_pred) <= follow_tol:
                    support.append(comp)
                    used_labels.add(comp.label)

    points = np.concatenate([component.pixels for component in support], axis=0).astype(np.float64)
    x_values = points[:, 0]
    y_values = points[:, 1]

    line = cv2.fitLine(
        points.astype(np.float32).reshape(-1, 1, 2), cv2.DIST_HUBER, 0, 0.01, 0.01
    )
    vx, vy, x0, y0 = (float(value) for value in line.reshape(-1))
    if abs(vy) < 1e-6 or abs(vx / vy) > 5.5:
        coefficients = _line_from_ray(vp, peak.theta)
        corrected = False
    else:
        slope = vx / vy
        intercept = x0 - slope * y0
        coefficients = (intercept, slope)
        corrected = False

    # 去掉少量离群像素后重拟合直线，避免合并连通域把线拉偏。
    residuals = x_values - evaluate(coefficients, y_values)
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    if mad > 1e-6:
        keep = np.abs(residuals - median) <= 3.0 * mad + 1.0
        if keep.sum() >= 10:
            trimmed = np.polyfit(y_values[keep], x_values[keep], 1)
            if abs(float(trimmed[0])) <= 5.5:
                coefficients = (float(trimmed[1]), float(trimmed[0]))

    # 远端缓弯修正：只比较 y_top ~ 远/中带分界 的像素。
    far_y_limit = config.strip_splits[1] * image_height
    far_mask = (y_values >= y_top) & (y_values <= far_y_limit)
    far_residual = 0.0
    if far_mask.sum() >= config.far_fit_min_points:
        far_residuals = x_values[far_mask] - evaluate(coefficients, y_values[far_mask])
        far_residual = float(np.median(far_residuals))
    if (
        abs(far_residual) > config.far_deviation_px
        and far_mask.sum() >= config.far_fit_min_points
        and (float(y_values.max()) - float(y_values.min())) >= 80.0
    ):
        try:
            quadratic = np.polyfit(y_values, x_values, 2)
            c2 = float(quadratic[0])
            quadratic_coefficients = (
                float(quadratic[2]),
                float(quadratic[1]),
                c2,
            )
            # 曲率过大或局部出现急弯折返时拒绝二次拟合，避免短段虚线过拟合画环。
            y_min_p, y_max_p = float(y_values.min()), float(y_values.max())
            s_top = quadratic_coefficients[1] + 2.0 * c2 * y_min_p
            s_bot = quadratic_coefficients[1] + 2.0 * c2 * y_max_p
            if abs(c2) <= 0.004 and abs(s_top) <= 5.5 and abs(s_bot) <= 5.5:
                quadratic_far = float(
                    np.median(x_values[far_mask] - evaluate(quadratic_coefficients, y_values[far_mask]))
                )
                if abs(quadratic_far) < abs(far_residual) * 0.7:
                    coefficients = quadratic_coefficients
                    corrected = True
                    far_residual = quadratic_far
        except (np.linalg.LinAlgError, ValueError):
            pass

    return Boundary(
        name=name,
        side=peak.side,
        kind=kind,
        theta=peak.theta,
        occupancy=peak.occupancy,
        coefficients=coefficients,
        is_solid=peak.is_solid,
        support_labels=tuple(component.label for component in support),
        far_residual_px=far_residual,
        corrected=corrected,
    )


def _combine_boundary_polynomials(
    outer: Boundary,
    inner: Boundary,
    beta: float,
) -> tuple[float, ...]:
    """按透视横断面比例构造外缘曲线：x_edge(y) = (1 + beta)*x_outer(y) - beta*x_inner(y)。"""
    deg = max(len(outer.coefficients), len(inner.coefficients))
    c_out = list(outer.coefficients) + [0.0] * (deg - len(outer.coefficients))
    c_in = list(inner.coefficients) + [0.0] * (deg - len(inner.coefficients))
    return tuple((1.0 + beta) * co - beta * ci for co, ci in zip(c_out, c_in))


def _measure_projective_shoulder_ratio(
    image: np.ndarray,
    side: str,
    outer_boundary: Boundary,
    inner_boundary: Boundary,
    y_top: int,
    lane_count: int = 2,
    allowed_mask: np.ndarray | None = None,
) -> float | None:
    """从外侧实线逐像素向外扫描真实沥青-草地/路缘交界，避免 9×9 纹理滤波吞掉路肩边缘。"""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    step = -1 if side == "left" else 1
    y_start = max(y_top, 16 if y_top <= 16 else int(round(0.30 * height)))
    betas: list[float] = []

    for y in range(y_start, height - 6, 3):
        xo = outer_boundary.x_at(float(y))
        xi = inner_boundary.x_at(float(y))
        wm = (xi - xo) if side == "left" else (xo - xi)
        if wm < 36.0:
            continue
        lane_w = wm / max(1, lane_count)
        if side == "left":
            rx0 = max(0, int(round(xo + 0.20 * lane_w)))
            rx1 = min(width, int(round(xo + 0.85 * lane_w)))
        else:
            rx0 = max(0, int(round(xo - 0.85 * lane_w)))
            rx1 = min(width, int(round(xo - 0.20 * lane_w)))
        if rx1 - rx0 < 5:
            continue

        ref_s = float(np.median(hsv[y, rx0:rx1, 1]))
        ref_v = float(np.median(hsv[y, rx0:rx1, 2]))
        ref_g = float(np.median(gray[y, rx0:rx1]))
        ref_a = float(np.median(lab[y, rx0:rx1, 1]))
        ref_b = float(np.median(lab[y, rx0:rx1, 2]))

        start_off = max(5, int(round(0.12 * lane_w)))
        max_lane_ratio = 1.45 / max(1, lane_count)
        max_off = max(start_off + 4, int(round(min(0.95, max_lane_ratio) * wm)))
        x0 = int(round(xo + step * start_off))
        if not (8 <= x0 <= width - 9):
            continue

        def is_non_asphalt(px: int) -> bool:
            if allowed_mask is not None and allowed_mask[y, px] == 0:
                return True
            sv = float(hsv[y, px, 1])
            vv = float(hsv[y, px, 2])
            gv = float(gray[y, px])
            da = abs(float(lab[y, px, 1]) - ref_a)
            db = abs(float(lab[y, px, 2]) - ref_b)
            if sv > max(48.0, ref_s + 26.0) or (da + db) > 20.0:
                return True
            if vv < max(40.0, ref_v * 0.48) or gv < max(35.0, ref_g * 0.48):
                return True
            if gv > min(240.0, max(ref_g + 32.0, ref_g * 1.38)):
                return True
            return False

        edge_x: int | None = None
        hit_border = False
        for off in range(start_off, max_off):
            x = int(round(xo + step * off))
            x_next = x + step
            if x <= 2 or x >= width - 3 or x_next <= 1 or x_next >= width - 2:
                hit_border = True
                break
            if is_non_asphalt(x) and is_non_asphalt(x_next):
                edge_x = x - step
                break
        if edge_x is not None and not hit_border:
            betas.append(max(0.0, abs(float(edge_x) - xo) / wm))

    if len(betas) < 10:
        return None
    arr = np.asarray(betas, dtype=np.float64)
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr = max(0.01, q75 - q25)
    inliers = arr[(arr >= q25 - 1.5 * iqr) & (arr <= q75 + 1.5 * iqr)]
    return float(np.median(inliers if inliers.size else arr))


def fit_pavement_edge(
    edge_points: np.ndarray,
    side: str,
    vp: tuple[float, float],
    y_top: int,
    image_shape: tuple[int, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
    *,
    outer_boundary: Boundary | None = None,
    inner_boundary: Boundary | None = None,
    image: np.ndarray | None = None,
    lane_count: int = 2,
    max_shoulder_width_px: float | None = None,
    allowed_mask: np.ndarray | None = None,
) -> Boundary:
    """拟合路基面外侧边界（优先使用逐像素外扫 + 透视横断面比例一致性约束）。"""
    height, width = image_shape
    if image is not None and outer_boundary is not None and inner_boundary is not None:
        beta = _measure_projective_shoulder_ratio(
            image,
            side,
            outer_boundary,
            inner_boundary,
            y_top,
            lane_count=lane_count,
            allowed_mask=allowed_mask,
        )
        if beta is not None:
            coefs = _combine_boundary_polynomials(outer_boundary, inner_boundary, beta)
            y_mid = 0.5 * (y_top + height - 1)
            x_mid = sum(c * (y_mid**p) for p, c in enumerate(coefs))
            return Boundary(
                name=f"pavement_{side}",
                side=side,
                kind="pavement",
                theta=_polar_angle((float(x_mid), float(y_mid)), vp),
                occupancy=1.0,
                coefficients=coefs,
                is_solid=True,
                support_labels=(),
                corrected=len(coefs) > 2,
            )
    if edge_points.size == 0:
        x_value = 0.0 if side == "left" else float(width - 1)
        return Boundary(
            name=f"pavement_{side}",
            side=side,
            kind="pavement",
            theta=0.0,
            occupancy=0.0,
            coefficients=(x_value, 0.0),
            is_solid=True,
            support_labels=(),
        )

    points = np.asarray(edge_points, dtype=np.float64)
    valid = (points[:, 1] >= y_top) & (points[:, 0] > 2) & (points[:, 0] < width - 3)
    if outer_boundary is not None:
        outer_xs = np.array([outer_boundary.x_at(float(y)) for y in points[:, 1]], dtype=np.float64)
        if side == "left":
            valid &= points[:, 0] <= outer_xs + 2.0
            if max_shoulder_width_px is not None:
                valid &= (outer_xs - points[:, 0]) <= max_shoulder_width_px
        else:
            valid &= points[:, 0] >= outer_xs - 2.0
            if max_shoulder_width_px is not None:
                valid &= (points[:, 0] - outer_xs) <= max_shoulder_width_px

    selected = points[valid]
    if selected.shape[0] < 12:
        fallback_mask = (points[:, 1] >= y_top) & (points[:, 0] > 2) & (points[:, 0] < width - 3)
        selected = points[fallback_mask]

    if selected.shape[0] >= 12:
        line = cv2.fitLine(
            selected.astype(np.float32).reshape(-1, 1, 2), cv2.DIST_HUBER, 0, 0.01, 0.01
        )
        vx, vy, x0, y0 = (float(value) for value in line.reshape(-1))
        if abs(vy) > 1e-6 and abs(vx / vy) < 5.5:
            slope = vx / vy
            intercept = x0 - slope * y0
            # MAD 离群剔除，避免局部阴影缺口把整条路缘拉偏。
            residuals = selected[:, 0] - (intercept + slope * selected[:, 1])
            med = float(np.median(residuals))
            mad = float(np.median(np.abs(residuals - med)))
            if mad > 1e-6:
                keep = np.abs(residuals - med) <= 2.5 * mad + 2.0
                if keep.sum() >= 10:
                    trimmed = np.polyfit(selected[keep, 1], selected[keep, 0], 1)
                    if abs(float(trimmed[0])) < 5.5:
                        slope = float(trimmed[0])
                        intercept = float(trimmed[1])
                        selected = selected[keep]

            if (side == "left" and slope < 0) or (side == "right" and slope > 0):
                coefficients: tuple[float, ...] = (intercept, slope)
                corrected = False
                far_residual = 0.0
                far_y_limit = config.strip_splits[1] * height
                far_mask = (selected[:, 1] >= y_top) & (selected[:, 1] <= far_y_limit)
                if far_mask.sum() >= max(6, config.far_fit_min_points):
                    far_residual = float(
                        np.median(
                            selected[far_mask, 0]
                            - (intercept + slope * selected[far_mask, 1])
                        )
                    )
                    if abs(far_residual) > config.far_deviation_px:
                        try:
                            quad = np.polyfit(selected[:, 1], selected[:, 0], 2)
                            q_coef = (float(quad[2]), float(quad[1]), float(quad[0]))
                            q_eval = q_coef[0] + q_coef[1] * selected[far_mask, 1] + q_coef[2] * (selected[far_mask, 1] ** 2)
                            q_far = float(np.median(selected[far_mask, 0] - q_eval))
                            if abs(q_far) < abs(far_residual) * 0.7:
                                coefficients = q_coef
                                corrected = True
                                far_residual = q_far
                        except (np.linalg.LinAlgError, ValueError):
                            pass

                return Boundary(
                    name=f"pavement_{side}",
                    side=side,
                    kind="pavement",
                    theta=_polar_angle((float(x0), float(y0)), vp),
                    occupancy=1.0,
                    coefficients=coefficients,
                    is_solid=True,
                    support_labels=(),
                    far_residual_px=far_residual,
                    corrected=corrected,
                )

    # 兜底：若路面外缘贴近图像边缘或点过少，按外侧实线加合理路肩或两端点连线。
    if outer_boundary is not None and selected.shape[0] < 6:
        offset = -16.0 if side == "left" else 16.0
        c = outer_boundary.coefficients
        return Boundary(
            name=f"pavement_{side}",
            side=side,
            kind="pavement",
            theta=outer_boundary.theta,
            occupancy=1.0,
            coefficients=(c[0] + offset,) + c[1:],
            is_solid=True,
            support_labels=(),
        )

    pts = selected if selected.size else points
    top = pts[np.argmin(pts[:, 1])]
    bottom = pts[np.argmax(pts[:, 1])]
    if abs(float(bottom[1] - top[1])) < 1e-6:
        slope = 0.0
        intercept = float(top[0])
    else:
        slope = float((bottom[0] - top[0]) / (bottom[1] - top[1]))
        intercept = float(top[0] - slope * top[1])
    return Boundary(
        name=f"pavement_{side}",
        side=side,
        kind="pavement",
        theta=_polar_angle((float(top[0]), float(top[1])), vp),
        occupancy=1.0,
        coefficients=(intercept, slope),
        is_solid=True,
        support_labels=(),
    )


# ---------------------------------------------------------------------------
# 第 5 步：多边形封口
# ---------------------------------------------------------------------------


_REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "left_main_road": (235, 125, 35),
    "left_emergency_lane": (0, 165, 255),
    "right_main_road": (70, 190, 70),
    "right_emergency_lane": (200, 80, 200),
    "main_road": (235, 125, 35),
}
_REGION_NAMES: dict[str, str] = {
    "left_main_road": "左幅行车道",
    "left_emergency_lane": "左幅应急车道",
    "right_main_road": "右幅行车道",
    "right_emergency_lane": "右幅应急车道",
    "main_road": "主行车道",
}


def _build_region(
    key: str,
    side: str,
    kind: str,
    left_curve: Boundary,
    right_curve: Boundary,
    y_top: int,
    image_shape: tuple[int, int],
    lane_count: int | None,
    config: LaneRegionConfig,
) -> LaneRegion:
    height, width = image_shape
    left_points: list[tuple[float, float]] = []
    right_points: list[tuple[float, float]] = []
    top_width = 0.0
    bottom_width = 0.0
    for y in range(y_top, height):
        left = left_curve.x_at(y)
        right = right_curve.x_at(y)
        left = max(0.0, min(width - 1.0, left))
        right = max(0.0, min(width - 1.0, right))
        if right - left < 1.0:
            if left_points and y > y_top + 2:
                break
            continue
        left_points.append((left, float(y)))
        right_points.append((right, float(y)))
        if not top_width:
            top_width = right - left
        bottom_width = right - left

    if len(left_points) < 2:
        polygon = np.empty((0, 2), dtype=np.float32)
        mask = np.zeros((height, width), dtype=np.uint8)
    else:
        polygon = np.asarray(left_points + right_points[::-1], dtype=np.float32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)

    area = int(np.count_nonzero(mask))
    simplified = (
        cv2.approxPolyDP(polygon.astype(np.float32), config.polygon_simplify_px, True)
        if polygon.size
        else polygon
    )
    return LaneRegion(
        key=key,
        name=_REGION_NAMES[key],
        side=side,
        kind=kind,
        polygon=simplified.reshape(-1, 2),
        mask=mask,
        area_px=area,
        area_ratio=area / float(height * width) if height * width else 0.0,
        lane_count=lane_count,
        top_width_px=top_width,
        bottom_width_px=bottom_width,
        color_bgr=_REGION_COLORS[key],
        effective_area_px=area,
        effective_area_ratio=area / float(height * width) if height * width else 0.0,
        effective_width_px=top_width,
        top_y=y_top,
        far_top_y=y_top,
    )


def build_region_polygons(
    boundaries: dict[str, Boundary],
    y_top: int,
    image_shape: tuple[int, int],
    lane_counts: dict[str, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> dict[str, LaneRegion]:
    """构建左右两幅的 main_road / emergency_lane 共四个区域。"""
    height, width = image_shape
    regions: dict[str, LaneRegion] = {}

    left_outer = boundaries["left_outer"]
    left_inner = boundaries["left_inner"]
    right_inner = boundaries["right_inner"]
    right_outer = boundaries["right_outer"]
    left_edge = boundaries["pavement_left"]
    right_edge = boundaries["pavement_right"]

    regions["left_main_road"] = _build_region(
        "left_main_road", "left", "main_road", left_outer, left_inner,
        y_top, image_shape, lane_counts.get("left"), config,
    )
    regions["left_emergency_lane"] = _build_region(
        "left_emergency_lane", "left", "emergency_lane", left_edge, left_outer,
        y_top, image_shape, None, config,
    )
    regions["right_main_road"] = _build_region(
        "right_main_road", "right", "main_road", right_inner, right_outer,
        y_top, image_shape, lane_counts.get("right"), config,
    )
    regions["right_emergency_lane"] = _build_region(
        "right_emergency_lane", "right", "emergency_lane", right_outer, right_edge,
        y_top, image_shape, None, config,
    )

    for key, region in regions.items():
        if region.area_px <= 0 or region.polygon.shape[0] < 3:
            raise LaneRegionError(f"区域 {key} 为空，请检查边界拟合与 y_top")
    return regions


def build_extended_region_polygons(
    boundaries: dict[str, Boundary],
    far: FarExtensionResult,
    image_shape: tuple[int, int],
    lane_counts: dict[str, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> dict[str, LaneRegion]:
    """按远景扩展后的边界生成区域（支持双幅四区及单幅），并用 Sutherland-Hodgman 裁剪。"""
    height, width = image_shape
    y_far_top = max(0, min(height - 2, int(far.y_far_top)))
    y_eff = max(0, min(height - 1, int(round(far.y_eff))))
    has_dual = "left_inner" in boundaries and "right_inner" in boundaries
    if has_dual:
        specs = (
            ("left_main_road", "left", "main_road", "left_outer", "left_inner", True),
            ("left_emergency_lane", "left", "emergency_lane", "pavement_left", "left_outer", False),
            ("right_main_road", "right", "main_road", "right_inner", "right_outer", True),
            ("right_emergency_lane", "right", "emergency_lane", "right_outer", "pavement_right", False),
        )
    else:
        specs = (
            ("main_road", "single", "main_road", "left_outer", "right_outer", True),
            ("left_emergency_lane", "left", "emergency_lane", "pavement_left", "left_outer", False),
            ("right_emergency_lane", "right", "emergency_lane", "right_outer", "pavement_right", False),
        )

    regions: dict[str, LaneRegion] = {}
    for key, side, kind, left_name, right_name, required in specs:
        left_points: list[tuple[float, float]] = []
        right_points: list[tuple[float, float]] = []
        first_width = 0.0
        bottom_width = 0.0
        for y in range(y_far_top, height):
            left_x = far.extended_x(left_name, float(y), boundaries)
            right_x = far.extended_x(right_name, float(y), boundaries)
            if right_x - left_x < 0.5:
                if left_points and y > y_far_top + 2:
                    break
                continue
            left_points.append((left_x, float(y)))
            right_points.append((right_x, float(y)))
            if not first_width:
                first_width = right_x - left_x
            clipped_left = max(0.0, min(width - 1.0, left_x))
            clipped_right = max(0.0, min(width - 1.0, right_x))
            if clipped_right - clipped_left >= 0.5:
                bottom_width = clipped_right - clipped_left

        if len(left_points) < 2:
            if required and not has_dual:
                raise LaneRegionError(f"远景扩展后的区域 {key} 为空")
            continue
        polygon = np.asarray(left_points + right_points[::-1], dtype=np.float32)
        clipped = sutherland_hodgman(polygon, image_shape)
        mask = np.zeros((height, width), dtype=np.uint8)
        if clipped.shape[0] >= 3:
            cv2.fillPoly(mask, [np.round(clipped).astype(np.int32)], 255)
        effective_mask = mask.copy()
        effective_mask[:y_eff] = 0
        area = int(np.count_nonzero(mask))
        effective_area = int(np.count_nonzero(effective_mask))
        if has_dual and kind == "main_road" and effective_area == 0 and area >= int(0.005 * height * width):
            effective_area = area
        if not required and effective_area < int(0.012 * height * width):
            continue
        if not required and kind == "emergency_lane":
            ys_active = np.flatnonzero(mask.any(axis=1))
            if ys_active.size > 0:
                y_m = float(np.median(ys_active))
                w_em = abs(
                    far.extended_x(right_name, y_m, boundaries)
                    - far.extended_x(left_name, y_m, boundaries)
                )
                if has_dual:
                    m_l, m_r = ("left_outer", "left_inner") if side == "left" else ("right_inner", "right_outer")
                    n_l = max(1, int(lane_counts.get(side, 2)))
                else:
                    m_l, m_r = ("left_outer", "right_outer")
                    n_l = max(1, int(lane_counts.get("single", 2)))
                w_single = abs(
                    far.extended_x(m_r, y_m, boundaries) - far.extended_x(m_l, y_m, boundaries)
                ) / float(n_l)
                if w_single > 5.0 and w_em < 0.32 * w_single:
                    continue
        effective_width = max(
            0.0,
            far.extended_x(right_name, float(y_eff), boundaries)
            - far.extended_x(left_name, float(y_eff), boundaries),
        )
        simplified = (
            cv2.approxPolyDP(clipped, config.polygon_simplify_px, True)
            if clipped.shape[0] >= 3
            else clipped
        )
        regions[key] = LaneRegion(
            key=key,
            name=_REGION_NAMES[key],
            side=side,
            kind=kind,
            polygon=simplified.reshape(-1, 2),
            mask=mask,
            area_px=area,
            area_ratio=area / float(height * width) if height * width else 0.0,
            lane_count=lane_counts.get(side) if kind == "main_road" else None,
            top_width_px=first_width,
            bottom_width_px=bottom_width,
            color_bgr=_REGION_COLORS[key],
            effective_area_px=effective_area,
            effective_area_ratio=effective_area / float(height * width) if height * width else 0.0,
            effective_width_px=effective_width,
            top_y=y_far_top,
            far_top_y=int(far.y_far_top),
        )
        if area <= 0 or effective_area <= 0:
            if required and not has_dual:
                raise LaneRegionError(f"区域 {key} 的面积为 0，请检查远景扩展与裁剪")
            regions.pop(key, None)
    if not any(region.kind == "main_road" for region in regions.values()):
        raise LaneRegionError("远景扩展后没有有效主行车道区域，请检查边界拟合与裁剪")
    return regions


# ---------------------------------------------------------------------------
# 总流程
# ---------------------------------------------------------------------------


def detect_lane_regions(
    image: np.ndarray,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> LaneRegionResult:
    """对一张去车后的干净路面图执行完整五步检测。"""
    image = _validate_image(image)
    height, width = image.shape[:2]
    config.validate()

    road_mask = build_road_mask(image, config)
    enhancement = enhance_markings(image, config, road_mask=road_mask)
    markings = filter_markings(image, enhancement, road_mask, config)
    segments = detect_segments(image, markings, road_mask, config)
    vp_result = ransac_vanishing_point(segments, (height, width), config)
    vp_segments: list[Segment] = list(segments)

    if config.use_guardrail_segments:
        guardrails = detect_guardrail_segments(image, road_mask, vp_result.point, config)
        if len(guardrails) >= 3:
            cand_segments = list(segments) + guardrails
            cand_vp = ransac_vanishing_point(cand_segments, (height, width), config)
            orig_mark_inliers = len(vp_result.inlier_indices)
            cand_mark_inliers = sum(1 for idx in cand_vp.inlier_indices if idx < len(segments))
            if cand_mark_inliers >= max(2, orig_mark_inliers - 1):
                vp_segments = cand_segments
                vp_result = cand_vp

    vp = vp_result.point
    # 远景扩展前先用旧比例得到一个临时锚点，只用于第 4 步占用率和近景边界拟合；
    # 最终的 y_top 由动态路宽反推的 y_eff 替代。
    y_probe = int(round(vp[1] + max(config.min_top_margin_px, config.top_margin_ratio * height)))
    y_probe = min(y_probe, int(vp[1] + config.max_top_margin_ratio * height))
    y_probe = max(int(vp[1]) + 5, min(height - 20, y_probe))
    y_probe = max(8, min(height - 20, y_probe))

    allowed_buf_k = _scaled_odd(25, width, config.reference_width)
    road_allowed_mask = cv2.dilate(
        road_mask.mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (allowed_buf_k, allowed_buf_k)),
    )

    peaks = polar_clusters(markings.components, vp, road_mask.ref_row, config)
    side_peaks = assign_peaks_to_carriageways(
        peaks, road_mask, vp, y_probe, markings.mask, config
    )
    single_mode = "single" in side_peaks
    if single_mode:
        assigned_peaks = sorted(side_peaks["single"], key=lambda item: item.theta)
        only_run = road_mask.runs_at_ref[0]
        run_width = {"single": only_run[1] - only_run[0]}
        selected = select_core_boundaries(side_peaks, run_width, config)
    else:
        assigned_peaks = sorted(
            side_peaks["left"] + side_peaks["right"], key=lambda item: item.theta
        )
        left_run, right_run = road_mask.runs_at_ref[0], road_mask.runs_at_ref[-1]
        run_width = {"left": left_run[1] - left_run[0], "right": right_run[1] - right_run[0]}
        selected = {}
        side_errors: dict[str, LaneRegionError] = {}
        for side_key in ("left", "right"):
            try:
                sub = select_core_boundaries({side_key: side_peaks[side_key]}, run_width, config)[side_key]
                if sub["inner"] is None or (sub["outer"] is None and not sub.get("infer_outer")):
                    raise LaneRegionError(f"{side_key} 幅主边界缺失")
                selected[side_key] = sub
            except LaneRegionError as exc:
                side_errors[side_key] = exc
        if not selected:
            first_err = side_errors.get("left") or side_errors.get("right")
            raise first_err if first_err is not None else LaneRegionError("双幅主边界缺失")

    def _fit_dual_side(
        side: str, core: dict[str, Any]
    ) -> tuple[Boundary, Boundary, list[Boundary], bool]:
        """拟合单侧（left/right）的内外主边界与分隔线；返回 (inner, outer, dividers, lock_shoulder)。"""
        inner = core["inner"]
        assert isinstance(inner, PolarPeak)
        inner_b = fit_boundary(
            inner, markings.components, vp, y_probe, f"{side}_inner", "inner", height, config
        )
        dividers_peaks: list[PolarPeak] = list(core["dividers"])
        div_bs = [
            fit_boundary(
                divider,
                markings.components,
                vp,
                y_probe,
                f"{side}_divider_{idx + 1}",
                "divider",
                height,
                config,
            )
            for idx, divider in enumerate(dividers_peaks)
        ]
        if not core.get("infer_outer"):
            outer = core["outer"]
            assert isinstance(outer, PolarPeak)
            outer_b = fit_boundary(
                outer, markings.components, vp, y_probe, f"{side}_outer", "outer", height, config
            )
            return inner_b, outer_b, div_bs, False

        # 无外侧实线：自内边界逐条向外校验候选虚线，剔除过密墙缝并在撞到深色挡墙时停止外扩。
        if not div_bs:
            raise LaneRegionError(f"{side} 幅缺少可推断外边界的车道分隔线")
        step_dir = -1.0 if side == "left" else 1.0
        # 按由内到外排序（左幅 x_ref 从大到小，右幅 x_ref 从小到大）。
        ordered_divs = sorted(
            div_bs,
            key=lambda b: -b.x_at(float(road_mask.ref_row))
            if side == "left"
            else b.x_at(float(road_mask.ref_row)),
        )

        def _strip_stats(b_in: Boundary, b_out: Boundary) -> tuple[float | None, float | None]:
            g_vals: list[float] = []
            t_vals: list[float] = []
            for y_s in range(max(y_probe, 24), height - 12, 8):
                xa = b_in.x_at(float(y_s))
                xb = b_out.x_at(float(y_s))
                lo_x = max(0, int(round(min(xa, xb) + 0.18 * abs(xb - xa))))
                hi_x = min(width, int(round(max(xa, xb) - 0.18 * abs(xb - xa))))
                if hi_x - lo_x >= 6:
                    patch = enhancement.gray[y_s, lo_x:hi_x].astype(np.float32)
                    g_vals.append(float(np.median(patch)))
                    t_vals.append(float(np.mean(np.abs(np.diff(patch)))))
            return (
                float(np.median(g_vals)) if g_vals else None,
                float(np.median(t_vals)) if t_vals else None,
            )

        inner_lane_g, inner_lane_t = _strip_stats(inner_b, ordered_divs[0])
        ref_y_f = float(road_mask.ref_row)
        step_base = abs(ordered_divs[0].x_at(ref_y_f) - inner_b.x_at(ref_y_f))
        valid_divs: list[Boundary] = [ordered_divs[0]]
        prev_b = ordered_divs[0]
        for cand_b in ordered_divs[1:]:
            gap = abs(cand_b.x_at(ref_y_f) - prev_b.x_at(ref_y_f))
            if gap < 0.68 * max(20.0, step_base):
                continue
            if gap > 1.38 * max(20.0, step_base):
                break
            strip_g, strip_t = _strip_stats(prev_b, cand_b)
            if inner_lane_g is not None and strip_g is not None:
                if strip_g < 0.82 * inner_lane_g:
                    break
                if (
                    strip_g < 0.92 * inner_lane_g
                    and inner_lane_t is not None
                    and strip_t is not None
                    and strip_t > max(3.0, inner_lane_t * 1.6)
                ):
                    break
            valid_divs.append(cand_b)
            prev_b = cand_b

        div_bs = sorted(valid_divs, key=lambda b: b.x_at(ref_y_f))
        div_bs = [
            Boundary(
                name=f"{side}_divider_{idx + 1}",
                side=side,
                kind="divider",
                theta=b.theta,
                occupancy=b.occupancy,
                coefficients=b.coefficients,
                is_solid=b.is_solid,
                support_labels=b.support_labels,
                far_residual_px=b.far_residual_px,
                corrected=b.corrected,
            )
            for idx, b in enumerate(div_bs)
        ]

        d_out_b = div_bs[0] if side == "left" else div_bs[-1]
        k = len(div_bs)
        hits_lane = 0
        total_lane = 0
        outer_lane_gs: list[float] = []
        outer_lane_ts: list[float] = []
        for y_chk in range(max(y_probe, 16), height - 10, 6):
            wm_y = abs(inner_b.x_at(float(y_chk)) - d_out_b.x_at(float(y_chk)))
            lw_y = wm_y / max(1, k)
            if lw_y < 6.0:
                continue
            xm = int(round(d_out_b.x_at(float(y_chk)) + step_dir * 0.55 * lw_y))
            if 6 <= xm < width - 6:
                total_lane += 1
                if road_allowed_mask[y_chk, xm] > 0:
                    hits_lane += 1
                patch = enhancement.gray[y_chk, xm - 4 : xm + 5].astype(np.float32)
                outer_lane_gs.append(float(np.median(patch)))
                outer_lane_ts.append(float(np.mean(np.abs(np.diff(patch)))))
        outer_med_g = float(np.median(outer_lane_gs)) if outer_lane_gs else None
        outer_med_t = float(np.median(outer_lane_ts)) if outer_lane_ts else None
        outer_lane_bright_ok = True
        if inner_lane_g is not None and outer_med_g is not None:
            if outer_med_g < 0.82 * inner_lane_g:
                outer_lane_bright_ok = False
            elif (
                outer_med_g < 0.92 * inner_lane_g
                and inner_lane_t is not None
                and outer_med_t is not None
                and outer_med_t > max(3.0, inner_lane_t * 1.6)
            ):
                outer_lane_bright_ok = False
        has_outer_lane = (
            ((total_lane == 0) or (hits_lane / float(total_lane) >= 0.55))
            and outer_lane_bright_ok
        )
        if has_outer_lane:
            outer_coefs = _combine_boundary_polynomials(d_out_b, inner_b, 1.0 / max(1, k))
            y_mid = 0.5 * (y_probe + height - 1)
            x_mid = sum(c * (y_mid**p) for p, c in enumerate(outer_coefs))
            outer_b = Boundary(
                name=f"{side}_outer",
                side=side,
                kind="outer",
                theta=_polar_angle((float(x_mid), float(y_mid)), vp),
                occupancy=0.0,
                coefficients=outer_coefs,
                is_solid=True,
                support_labels=(),
                corrected=len(outer_coefs) > 2,
            )
            # 复核外推 1 车道位置是否实质是一条严重磨损的车道虚线（且其外侧仍有 1 条完整铺装行车道直抵挡墙）。
            ridge_seq: list[int] = []
            next_hits = 0
            next_total = 0
            for y_chk in range(max(y_probe, 20), height - 15, 4):
                wm_y = abs(inner_b.x_at(float(y_chk)) - d_out_b.x_at(float(y_chk)))
                lw_y = wm_y / max(1, k)
                if lw_y < 6.0:
                    continue
                xc = int(round(outer_b.x_at(float(y_chk))))
                if 6 <= xc < width - 6:
                    patch_th = int(enhancement.tophat[y_chk, xc - 5 : xc + 6].max())
                    ridge_seq.append(1 if patch_th >= 8 else 0)
                xm2 = int(round(outer_b.x_at(float(y_chk)) + step_dir * 0.55 * lw_y))
                if 6 <= xm2 < width - 6:
                    next_total += 1
                    if road_mask.mask[y_chk, xm2] > 0:
                        next_hits += 1
            ridge_ratio = (sum(ridge_seq) / float(len(ridge_seq))) if len(ridge_seq) >= 12 else 0.0
            dash_runs = len(_runs_1d(np.asarray(ridge_seq, dtype=bool))) if ridge_seq else 0
            next_lane_ok = next_total >= 8 and (next_hits / float(next_total)) >= 0.65
            if 0.14 <= ridge_ratio <= 0.62 and dash_runs >= 2 and next_lane_ok:
                worn_div = Boundary(
                    name=f"{side}_divider_{len(div_bs) + 1}",
                    side=side,
                    kind="divider",
                    theta=outer_b.theta,
                    occupancy=ridge_ratio,
                    coefficients=outer_coefs,
                    is_solid=False,
                    support_labels=(),
                    corrected=outer_b.corrected,
                )
                if side == "left":
                    div_bs = [worn_div] + div_bs
                    div_bs = [
                        Boundary(
                            name=f"{side}_divider_{idx + 1}",
                            side=side,
                            kind="divider",
                            theta=b.theta,
                            occupancy=b.occupancy,
                            coefficients=b.coefficients,
                            is_solid=b.is_solid,
                            support_labels=b.support_labels,
                            far_residual_px=b.far_residual_px,
                            corrected=b.corrected,
                        )
                        for idx, b in enumerate(div_bs)
                    ]
                else:
                    div_bs.append(worn_div)
                outer2_coefs = _combine_boundary_polynomials(d_out_b, inner_b, 2.0 / max(1, k))
                x_mid2 = sum(c * (y_mid**p) for p, c in enumerate(outer2_coefs))
                outer_b = Boundary(
                    name=f"{side}_outer",
                    side=side,
                    kind="outer",
                    theta=_polar_angle((float(x_mid2), float(y_mid)), vp),
                    occupancy=0.0,
                    coefficients=outer2_coefs,
                    is_solid=True,
                    support_labels=(),
                    corrected=len(outer2_coefs) > 2,
                )
            return inner_b, outer_b, div_bs, True

        # 外侧已无完整车道：最外侧虚线实质是褪色/低占空比的外边缘实线。
        promoted = Boundary(
            name=f"{side}_outer",
            side=side,
            kind="outer",
            theta=d_out_b.theta,
            occupancy=d_out_b.occupancy,
            coefficients=d_out_b.coefficients,
            is_solid=d_out_b.is_solid,
            support_labels=d_out_b.support_labels,
            far_residual_px=d_out_b.far_residual_px,
            corrected=d_out_b.corrected,
        )
        remaining = div_bs[1:] if side == "left" else div_bs[:-1]
        renamed = [
            Boundary(
                name=f"{side}_divider_{idx + 1}",
                side=side,
                kind="divider",
                theta=b.theta,
                occupancy=b.occupancy,
                coefficients=b.coefficients,
                is_solid=b.is_solid,
                support_labels=b.support_labels,
                far_residual_px=b.far_residual_px,
                corrected=b.corrected,
            )
            for idx, b in enumerate(remaining)
        ]
        return inner_b, promoted, renamed, False

    boundaries: dict[str, Boundary] = {}
    lane_counts: dict[str, int] = {}
    lock_left_shoulder = False
    lock_right_shoulder = False

    if single_mode:
        core = selected["single"]
        left_outer = core["left_outer"]
        right_outer = core["right_outer"]
        if left_outer is None or right_outer is None:
            raise LaneRegionError("单幅主边界缺失")
        # 若单幅外侧之外仍检出对向车道的连续实线或多条虚线峰，说明该侧紧邻中央隔离带而非路侧路肩，锁定零应急车道。
        beyond_left = [
            p
            for p in assigned_peaks
            if p.x_ref < left_outer.x_ref - 0.35 * est_sep_single
            and p.occupancy >= config.dashed_occupancy_min
        ] if (est_sep_single := max(40.0, 0.12 * (right_outer.x_ref - left_outer.x_ref))) else []
        beyond_right = [
            p
            for p in assigned_peaks
            if p.x_ref > right_outer.x_ref + 0.35 * est_sep_single
            and p.occupancy >= config.dashed_occupancy_min
        ]
        if (
            sum(1 for p in beyond_left if p.is_solid) >= 1 and len(beyond_left) >= 2
        ) or len([p for p in beyond_left if p.occupancy >= 0.30]) >= 2:
            lock_left_shoulder = True
        if (
            sum(1 for p in beyond_right if p.is_solid) >= 1 and len(beyond_right) >= 2
        ) or len([p for p in beyond_right if p.occupancy >= 0.30]) >= 2:
            lock_right_shoulder = True
        boundaries["left_outer"] = fit_boundary(
            left_outer, markings.components, vp, y_probe, "left_outer", "outer", height, config
        )
        boundaries["right_outer"] = fit_boundary(
            right_outer, markings.components, vp, y_probe, "right_outer", "outer", height, config
        )
        dividers = core["dividers"]
        lane_counts["single"] = len(dividers) + 1
        for index, divider in enumerate(dividers):
            boundaries[f"single_divider_{index + 1}"] = fit_boundary(
                divider,
                markings.components,
                vp,
                y_probe,
                f"single_divider_{index + 1}",
                "divider",
                height,
                config,
            )
    elif len(selected) == 1:
        # 对向路面仅露出无标线边角时，优雅退化为存活侧的单幅主路（中分带一侧锁定零应急路肩）。
        surviving = next(iter(selected))
        inner_b, outer_b, div_bs, lock_outer_sh = _fit_dual_side(surviving, selected[surviving])
        single_mode = True
        assigned_peaks = sorted(side_peaks[surviving], key=lambda item: item.theta)
        lane_counts["single"] = len(div_bs) + 1
        if surviving == "left":
            l_src, r_src = outer_b, inner_b
            lock_left_shoulder = lock_outer_sh
            lock_right_shoulder = True
        else:
            l_src, r_src = inner_b, outer_b
            lock_left_shoulder = True
            lock_right_shoulder = lock_outer_sh
        boundaries["left_outer"] = Boundary(
            name="left_outer",
            side="single",
            kind="outer",
            theta=l_src.theta,
            occupancy=l_src.occupancy,
            coefficients=l_src.coefficients,
            is_solid=l_src.is_solid,
            support_labels=l_src.support_labels,
            far_residual_px=l_src.far_residual_px,
            corrected=l_src.corrected,
        )
        boundaries["right_outer"] = Boundary(
            name="right_outer",
            side="single",
            kind="outer",
            theta=r_src.theta,
            occupancy=r_src.occupancy,
            coefficients=r_src.coefficients,
            is_solid=r_src.is_solid,
            support_labels=r_src.support_labels,
            far_residual_px=r_src.far_residual_px,
            corrected=r_src.corrected,
        )
        for idx, b in enumerate(div_bs):
            boundaries[f"single_divider_{idx + 1}"] = Boundary(
                name=f"single_divider_{idx + 1}",
                side="single",
                kind="divider",
                theta=b.theta,
                occupancy=b.occupancy,
                coefficients=b.coefficients,
                is_solid=b.is_solid,
                support_labels=b.support_labels,
                far_residual_px=b.far_residual_px,
                corrected=b.corrected,
            )
    else:
        for side in ("left", "right"):
            inner_b, outer_b, div_bs, lock_sh = _fit_dual_side(side, selected[side])
            boundaries[f"{side}_inner"] = inner_b
            boundaries[f"{side}_outer"] = outer_b
            lane_counts[side] = len(div_bs) + 1
            for idx, b in enumerate(div_bs):
                boundaries[f"{side}_divider_{idx + 1}"] = b
            if side == "left":
                lock_left_shoulder = lock_sh
            else:
                lock_right_shoulder = lock_sh

    ref_y = float(road_mask.ref_row)
    main_w_ref = abs(
        boundaries["right_outer"].x_at(ref_y) - boundaries["left_outer"].x_at(ref_y)
    )
    est_lane_w = main_w_ref / max(1, sum(lane_counts.values()))
    max_shoulder = max(100.0, 1.8 * est_lane_w)

    left_inner_for_shoulder = (
        boundaries["left_inner"] if "left_inner" in boundaries else boundaries["right_outer"]
    )
    right_inner_for_shoulder = (
        boundaries["right_inner"] if "right_inner" in boundaries else boundaries["left_outer"]
    )
    left_lanes = lane_counts.get("left", lane_counts.get("single", 2))
    right_lanes = lane_counts.get("right", lane_counts.get("single", 2))

    if lock_left_shoulder:
        lo_b = boundaries["left_outer"]
        boundaries["pavement_left"] = Boundary(
            name="pavement_left",
            side="left",
            kind="pavement",
            theta=lo_b.theta,
            occupancy=1.0,
            coefficients=lo_b.coefficients,
            is_solid=True,
            support_labels=(),
            corrected=lo_b.corrected,
        )
    else:
        boundaries["pavement_left"] = fit_pavement_edge(
            road_mask.edge_points_left,
            "left",
            vp,
            y_probe,
            (height, width),
            config,
            outer_boundary=boundaries["left_outer"],
            inner_boundary=left_inner_for_shoulder,
            image=image,
            lane_count=left_lanes,
            max_shoulder_width_px=max_shoulder,
            allowed_mask=road_allowed_mask,
        )
    if lock_right_shoulder:
        ro_b = boundaries["right_outer"]
        boundaries["pavement_right"] = Boundary(
            name="pavement_right",
            side="right",
            kind="pavement",
            theta=ro_b.theta,
            occupancy=1.0,
            coefficients=ro_b.coefficients,
            is_solid=True,
            support_labels=(),
            corrected=ro_b.corrected,
        )
    else:
        boundaries["pavement_right"] = fit_pavement_edge(
            road_mask.edge_points_right,
            "right",
            vp,
            y_probe,
            (height, width),
            config,
            outer_boundary=boundaries["right_outer"],
            inner_boundary=right_inner_for_shoulder,
            image=image,
            lane_count=right_lanes,
            max_shoulder_width_px=max_shoulder,
            allowed_mask=road_allowed_mask,
        )

    far = compute_far_extension(
        image, boundaries, vp, (height, width), config, lane_counts=lane_counts
    )
    y_top = int(round(far.y_eff))
    regions = build_extended_region_polygons(
        boundaries, far, (height, width), lane_counts, config
    )

    widths_at_top = {
        key: region.top_width_px for key, region in regions.items()
    }
    effective_widths = {
        key: region.effective_width_px for key, region in regions.items()
    }
    diagnostics: dict[str, Any] = {
        "image_shape": (height, width),
        "strip_bounds": enhancement.strip_bounds,
        "road_ref_row": road_mask.ref_row,
        "road_runs_at_ref": road_mask.runs_at_ref,
        "segment_count": len(segments),
        "vp_segment_count": len(vp_segments),
        "guardrail_segment_count": len(vp_segments) - len(segments),
        "marking_component_count": len(markings.components),
        "region_total_area_px": sum(region.area_px for region in regions.values()),
        "region_total_area_ratio": sum(region.area_ratio for region in regions.values()),
        "effective_area_total_px": sum(region.effective_area_px for region in regions.values()),
        "effective_area_total_ratio": sum(region.effective_area_ratio for region in regions.values()),
        "vp_inlier_count": len(vp_result.inlier_indices),
        "vp_score": vp_result.score,
        "peaks": [
            {
                "theta": peak.theta,
                "x_ref": peak.x_ref,
                "occupancy": peak.occupancy,
                "is_solid": peak.is_solid,
                "side": peak.side,
            }
            for peak in assigned_peaks
        ],
        "lane_counts": lane_counts,
        "y_probe": y_probe,
        "y_top": y_top,
        "y_eff": far.y_eff,
        "y_knee": far.y_knee,
        "y_far_top": far.y_far_top,
        "y_far_bottom": far.y_far_bottom,
        "y_near_top": far.y_near_top,
        "vp2": far.vp2,
        "far_model": far.model,
        "far_triggered": far.triggered,
        "far_asphalt_ratio": far.far_asphalt_ratio,
        "far_occluded_ranges": far.occluded_ranges,
        "far_clean_bands": far.clean_bands,
        "far_band": far.far_band,
        "far_alpha_left": far.alpha_left,
        "far_alpha_right": far.alpha_right,
        "far_extension": far.diagnostics,
        "top_delta_px": y_top - vp[1],
        "widths_at_top": widths_at_top,
        "effective_widths": effective_widths,
        "boundaries": {
            name: {
                "theta": boundary.theta,
                "occupancy": boundary.occupancy,
                "coefficients": boundary.coefficients,
                "is_solid": boundary.is_solid,
                "far_residual_px": boundary.far_residual_px,
                "corrected": boundary.corrected,
                "x_at_top": boundary.x_at(y_top),
                "x_at_bottom": boundary.x_at(height - 1),
            }
            for name, boundary in boundaries.items()
        },
    }

    return LaneRegionResult(
        image_shape=(height, width),
        config=config,
        enhancement=enhancement,
        road_mask=road_mask,
        markings=markings,
        segments=tuple(segments),
        vp_segments=tuple(vp_segments),
        vp_result=vp_result,
        peaks=tuple(assigned_peaks),
        y_top=y_top,
        far_extension=far,
        boundaries=boundaries,
        regions=regions,
        diagnostics=diagnostics,
    )


def result_to_dict(
    result: LaneRegionResult,
    *,
    video: str | None = None,
    clean_image: str | None = None,
) -> dict[str, Any]:
    """把检测结果转为便于下游和人工检查的字典。"""
    regions: dict[str, Any] = {}
    for key, region in result.regions.items():
        regions[key] = {
            "name": region.name,
            "side": region.side,
            "kind": region.kind,
            "lane_count": region.lane_count,
            "polygon": [
                [round(float(x), 2), round(float(y), 2)] for x, y in region.polygon
            ],
            "area_px": region.area_px,
            "area_ratio": round(region.area_ratio, 6),
            "effective_area_px": region.effective_area_px,
            "effective_area_ratio": round(region.effective_area_ratio, 6),
            "top_width_px": round(region.top_width_px, 2),
            "effective_width_px": round(region.effective_width_px, 2),
            "bottom_width_px": round(region.bottom_width_px, 2),
            "top_y": region.top_y,
            "far_top_y": region.far_top_y,
            "color_bgr": list(region.color_bgr),
        }
    return {
        "video": video,
        "clean_image": clean_image,
        "image_shape": list(result.image_shape),
        "vanishing_point": [round(v, 2) for v in result.vanishing_point],
        "top_cut_y": result.y_top,
        "effective_cut_y": result.y_top,
        "y_eff": round(result.far_extension.y_eff, 2),
        "y_knee": result.far_extension.y_knee,
        "y_far_top": result.far_extension.y_far_top,
        "vp2": (
            [round(v, 2) for v in result.far_extension.vp2]
            if result.far_extension.vp2 is not None
            else None
        ),
        "far_model": result.far_extension.model,
        "top_cut_rule": (
            "y_eff: |x_right(y)-x_left(y)| = effective_main_width_px；"
            "y_far_top 由远景干净带/遮挡带与主路宽度下限决定"
        ),
        "polygon_top_y": result.far_extension.y_far_top,
        "direction_note": (
            "按画面左右幅命名；上行/下行属性待后续车流方向分析后赋值，"
            "当前不把左右幅强行对应到上行/下行。"
        ),
        "regions": regions,
        "diagnostics": _jsonable(result.diagnostics),
        "config": result.config.to_dict(),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 4)
    return value


__all__ = [
    "Boundary",
    "EnhancementResult",
    "FilteredMarkings",
    "LaneRegion",
    "LaneRegionError",
    "LaneRegionResult",
    "MarkingComponent",
    "PolarPeak",
    "RoadMaskResult",
    "Segment",
    "VanishingPointResult",
    "assign_peaks_to_carriageways",
    "build_region_polygons",
    "build_road_mask",
    "compute_occupancy",
    "detect_guardrail_segments",
    "detect_lane_regions",
    "detect_segments",
    "enhance_markings",
    "filter_markings",
    "fit_boundary",
    "fit_pavement_edge",
    "polar_clusters",
    "polar_histogram_curve",
    "ransac_vanishing_point",
    "result_to_dict",
    "select_core_boundaries",
]
