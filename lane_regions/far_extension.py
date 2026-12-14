"""远景动态路宽锚定 + 连续引导追踪与平滑曲线扩展。

第 5 步的固定 y_top 在这里被替换为：

- ``y_eff``：主行车道水平跨度缩小到 ``effective_main_width_px``（按分辨率缩放）的行，
  作为拥堵统计的有效分母线；
- ``y_knee``：``y_eff + knee_offset_px``，近景边界与远景扩展的平滑连接锚点；
- ``y_far_top``：远景追踪的封顶行。

优先使用“远景引导截面追踪”（方案 B）：以 ``y_knee`` 处的近景核心边界和实测车宽为先验，
在远景干净带内筛选满足透视收敛、横向一致性和斜率连续性的白线轨迹；龙门架/天桥
遮挡带内不采样噪点，改用 PCHIP 保形三次 Hermite 样条将近景边界平滑过渡到远景轨迹，
消除硬折线与“扭曲瓶颈”。若远景轨迹不足，则回退到“双消失点铰接”（方案 A）。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG, LaneRegionConfig

if TYPE_CHECKING:  # 避免与 detection 循环导入
    from .detection import Boundary


FAR_NAMES = (
    "pavement_left",
    "left_outer",
    "left_inner",
    "right_inner",
    "right_outer",
    "pavement_right",
)


@dataclass(frozen=True)
class FarRowMetric:
    """远景 ROI 中一行的遮挡/干净程度。"""

    y: int
    gradient_ratio: float
    bright_fraction: float
    occluded: bool
    clean: bool


@dataclass(frozen=True)
class FarTrack:
    """远景干净带里的一条近纵向白线轨迹。"""

    x_ref: float
    slope: float
    y_min: int
    y_max: int
    length: int
    points: tuple[tuple[float, int], ...]
    y_ref: float = 145.0
    synthetic: bool = False

    def x_at(self, y: float) -> float:
        return self.x_ref + self.slope * (y - self.y_ref)

    @property
    def x_min(self) -> float:
        return min(point[0] for point in self.points)

    @property
    def x_max(self) -> float:
        return max(point[0] for point in self.points)


@dataclass(frozen=True)
class SelectedFarTracks:
    """远景核心边界轨迹（双幅四条；单幅时内侧两条可为 None）。"""

    left_outer: FarTrack
    left_inner: FarTrack | None
    right_inner: FarTrack | None
    right_outer: FarTrack


def _boundary_slope(boundary: "Boundary", y: float) -> float:
    return (boundary.x_at(y + 1.0) - boundary.x_at(y - 1.0)) * 0.5


def _hermite_eval(
    y: float,
    y0: float,
    p0: float,
    m0: float,
    y1: float,
    p1: float,
    m1: float,
) -> float:
    """保形三次 Hermite 插值（y0 < y1），保证两端切线 C¹ 连续。"""
    h = max(1.0, y1 - y0)
    t = max(0.0, min(1.0, (y - y0) / h))
    sec = (p1 - p0) / h
    # 仅在切线与割线严重反向或斜率越界时限幅，同向时保留端点切线以保证 C¹ 连续。
    m0_c = max(-5.5, min(5.5, m0))
    m1_c = max(-5.5, min(5.5, m1))
    if abs(sec) > 1e-4:
        if m0_c * sec < 0:
            m0_c = 0.0
        if m1_c * sec < 0:
            m1_c = 0.0

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return float(h00 * p0 + h10 * h * m0_c + h01 * p1 + h11 * h * m1_c)


@dataclass(frozen=True)
class FarExtensionResult:
    """远景扩展的完整结果。"""

    triggered: bool
    model: str  # none / section / hinge
    y_eff: float
    y_knee: int
    y_far_top: int
    y_far_bottom: int
    y_near_top: int
    vp2: tuple[float, float] | None
    selected: SelectedFarTracks | None
    tracks: tuple[FarTrack, ...]
    row_metrics: tuple[FarRowMetric, ...]
    occluded_ranges: tuple[tuple[int, int], ...]
    clean_bands: tuple[tuple[int, int], ...]
    far_band: tuple[int, int] | None
    far_asphalt_ratio: float
    alpha_left: float
    alpha_right: float
    hinge_lines: dict[str, tuple[float, float]] | None
    diagnostics: dict[str, Any]
    hermite_blend: bool = True
    mid_curve_offsets: dict[str, float] | None = None

    def _track_for(self, kind: str) -> FarTrack | None:
        if self.selected is None:
            return None
        return {
            "left_outer": self.selected.left_outer,
            "left_inner": self.selected.left_inner,
            "right_inner": self.selected.right_inner,
            "right_outer": self.selected.right_outer,
        }.get(kind)

    def core_far_x(self, kind: str, y: float) -> float:
        if self.model == "section":
            track = self._track_for(kind)
            if track is None:
                raise ValueError(f"section 模型缺少远景核心轨迹 {kind!r}")
            return track.x_at(y)
        if self.model == "hinge" and self.hinge_lines is not None:
            slope, intercept = self.hinge_lines[kind]
            return slope * y + intercept
        raise ValueError(f"模型 {self.model!r} 没有远景边界 {kind!r}")

    def extended_core_x(self, kind: str, y: float, near: "Boundary") -> float:
        if not self.triggered:
            return near.x_at(y)
        if self.model == "section":
            if y >= self.y_near_top:
                return near.x_at(y)
            track = self._track_for(kind)
            if track is None:
                return near.x_at(y)
            far_x = track.x_at(y)
            if y <= self.y_far_bottom:
                return far_x
            if self.hermite_blend:
                p0 = track.x_at(float(self.y_far_bottom))
                p1 = near.x_at(float(self.y_near_top))
                m0 = track.slope
                m1 = _boundary_slope(near, float(self.y_near_top))
                base = _hermite_eval(
                    y,
                    float(self.y_far_bottom),
                    p0,
                    m0,
                    float(self.y_near_top),
                    p1,
                    m1,
                )
                offset = (self.mid_curve_offsets or {}).get(kind, 0.0)
                if offset:
                    t = (y - self.y_far_bottom) / max(1.0, float(self.y_near_top - self.y_far_bottom))
                    t = max(0.0, min(1.0, t))
                    base += offset * 16.0 * (t * t) * ((1.0 - t) ** 2)
                return base
            weight = (y - self.y_far_bottom) / max(1, self.y_near_top - self.y_far_bottom)
            weight = max(0.0, min(1.0, weight))
            return far_x * (1.0 - weight) + near.x_at(y) * weight
        if self.model == "hinge":
            if y >= self.y_knee:
                return near.x_at(y)
            return self.core_far_x(kind, y)
        return near.x_at(y)

    def extended_x(
        self,
        name: str,
        y: float,
        near_boundaries: dict[str, "Boundary"],
    ) -> float:
        if not self.triggered or self.model == "none":
            return near_boundaries[name].x_at(y)
        if self.model == "section":
            if y >= self.y_near_top:
                return near_boundaries[name].x_at(y)
            y1 = float(self.y_near_top)
            y0 = float(self.y_far_bottom)
            t = max(0.0, min(1.0, (y - y0) / max(1.0, y1 - y0)))
            smooth_t = t * t * (3.0 - 2.0 * t)
            if name == "pavement_left":
                outer = self.extended_core_x("left_outer", y, near_boundaries["left_outer"])
                inner_name = "left_inner" if "left_inner" in near_boundaries else "right_outer"
                inner = self.extended_core_x(inner_name, y, near_boundaries[inner_name])
                if inner <= outer:
                    return outer
                lo_1 = near_boundaries["left_outer"].x_at(y1)
                li_1 = near_boundaries[inner_name].x_at(y1)
                pl_1 = near_boundaries["pavement_left"].x_at(y1)
                beta_1 = max(0.0, (lo_1 - pl_1) / max(1.0, li_1 - lo_1))
                return outer - beta_1 * (inner - outer)
            if name == "pavement_right":
                inner_name = "right_inner" if "right_inner" in near_boundaries else "left_outer"
                inner = self.extended_core_x(inner_name, y, near_boundaries[inner_name])
                outer = self.extended_core_x("right_outer", y, near_boundaries["right_outer"])
                if outer <= inner:
                    return outer
                ri_1 = near_boundaries[inner_name].x_at(y1)
                ro_1 = near_boundaries["right_outer"].x_at(y1)
                pr_1 = near_boundaries["pavement_right"].x_at(y1)
                beta_1 = max(0.0, (pr_1 - ro_1) / max(1.0, ro_1 - ri_1))
                return outer + beta_1 * (outer - inner)
            if "_divider_" in name and name in near_boundaries:
                if name.startswith("left_") and "left_inner" in near_boundaries:
                    left_key, right_key = "left_outer", "left_inner"
                elif name.startswith("right_") and "right_inner" in near_boundaries:
                    left_key, right_key = "right_inner", "right_outer"
                else:
                    left_key, right_key = "left_outer", "right_outer"
                l1 = near_boundaries[left_key].x_at(y1)
                r1 = near_boundaries[right_key].x_at(y1)
                d1 = near_boundaries[name].x_at(y1)
                frac = max(0.05, min(0.95, (d1 - l1) / max(1.0, r1 - l1)))
                lx = self.extended_core_x(left_key, y, near_boundaries[left_key])
                rx = self.extended_core_x(right_key, y, near_boundaries[right_key])
                return lx + frac * (rx - lx)
            return self.extended_core_x(name, y, near_boundaries[name])
        if self.model == "hinge":
            if y >= self.y_knee:
                return near_boundaries[name].x_at(y)
            if self.hinge_lines is None or name not in self.hinge_lines:
                return near_boundaries[name].x_at(y)
            slope, intercept = self.hinge_lines[name]
            return slope * y + intercept
        return near_boundaries[name].x_at(y)


# ---------------------------------------------------------------------------
# 动态路宽锚点
# ---------------------------------------------------------------------------


def compute_effective_line(
    near_boundaries: dict[str, "Boundary"],
    image_shape: tuple[int, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
    vp: tuple[float, float] | None = None,
    lane_counts: dict[str, int] | None = None,
) -> float:
    """由主行车道宽度 = effective_main_width_px（按分辨率自适应）反推 y_eff。"""
    height, img_width = image_shape
    scale = img_width / float(config.reference_width)
    base_width = float(config.effective_main_width_px) * scale

    has_dual = "left_inner" in near_boundaries and "right_inner" in near_boundaries
    if has_dual:
        pairs = {
            "left": ("left_outer", "left_inner", (lane_counts or {}).get("left", 2)),
            "right": ("right_inner", "right_outer", (lane_counts or {}).get("right", 2)),
        }
    else:
        lanes = (lane_counts or {}).get("single", (lane_counts or {}).get("left", 2))
        pairs = {
            "single": ("left_outer", "right_outer", lanes),
        }

    found: dict[str, float] = {}
    for side, (left_name, right_name, lanes) in pairs.items():
        if left_name not in near_boundaries or right_name not in near_boundaries:
            continue
        lane_factor = max(1, int(lanes)) / 2.0
        width_min = base_width * lane_factor
        value: float | None = None
        start = min(height - 2, int(0.55 * height))
        stop = max(0, int(math.ceil(vp[1])) + 2) if vp is not None else 0
        for y in range(start, stop - 1, -1):
            w = near_boundaries[right_name].x_at(y) - near_boundaries[left_name].x_at(y)
            if w >= width_min:
                value = float(y)
            else:
                break
        if value is not None:
            found[side] = value

    if len(found) < len(pairs):
        if vp is not None:
            return float(
                min(
                    height - 2,
                    vp[1] + max(config.min_top_margin_px, config.top_margin_ratio * height),
                )
            )
        return float(min(height - 2, 0.55 * height))
    return float(max(found.values()))


# ---------------------------------------------------------------------------
# 远景 ROI：超分、遮挡行、干净带
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FarRoiAnalysis:
    roi: tuple[int, int, int, int]
    row_metrics: tuple[FarRowMetric, ...]
    occluded_ranges: tuple[tuple[int, int], ...]
    clean_bands: tuple[tuple[int, int], ...]
    far_band: tuple[int, int] | None
    near_band: tuple[int, int] | None
    far_asphalt_ratio: float
    resized_gray: np.ndarray
    tophat_mask: np.ndarray
    scale: float


def _runs(values: np.ndarray, *, min_length: int = 1) -> list[tuple[int, int]]:
    indices = np.flatnonzero(values)
    if indices.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value == previous + 1:
            previous = value
        else:
            if previous - start + 1 >= min_length:
                runs.append((start, previous))
            start = previous = value
    if previous - start + 1 >= min_length:
        runs.append((start, previous))
    return runs


def _far_asphalt_ratio(
    image: np.ndarray,
    rows: tuple[int, int],
    corridor_center_x: float,
    corridor_halfwidth: int,
    config: LaneRegionConfig,
) -> float:
    height, width = image.shape[:2]
    y0 = max(0, rows[0])
    y1 = min(height, rows[1] + 1)
    x0 = max(0, int(corridor_center_x - corridor_halfwidth))
    x1 = min(width, int(corridor_center_x + corridor_halfwidth))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    patch = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    rb = np.abs(patch[:, :, 2].astype(np.int16) - patch[:, :, 0].astype(np.int16))
    asphalt = (
        (hsv[:, :, 1] < config.far_asphalt_s_max)
        & (hsv[:, :, 2] > config.far_asphalt_v_min)
        & (hsv[:, :, 2] < config.far_asphalt_v_max)
        & (rb < config.far_asphalt_rb_max)
    )
    return float(asphalt.mean())


def _tophat_mask(gray: np.ndarray, config: LaneRegionConfig) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (int(config.far_tophat_kernel_3x), 1)
    )
    response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return (response > int(config.far_tophat_threshold)).astype(np.uint8) * 255


def analyze_far_roi(
    image: np.ndarray,
    vp: tuple[float, float],
    y_eff: float,
    config: LaneRegionConfig = DEFAULT_CONFIG,
    *,
    near_boundaries: dict[str, "Boundary"] | None = None,
) -> FarRoiAnalysis:
    """裁剪远景 ROI（以近景边界/消失点自适应居中），做 3× 超分与遮挡分析。"""
    height, width = image.shape[:2]
    res_scale = width / float(config.reference_width)
    if near_boundaries and "left_outer" in near_boundaries and "right_outer" in near_boundaries:
        x_lo = near_boundaries["left_outer"].x_at(y_eff)
        x_ro = near_boundaries["right_outer"].x_at(y_eff)
        roi_cx = 0.5 * (x_lo + x_ro)
        span = abs(x_ro - x_lo)
        half = max(int(round(config.far_roi_halfwidth_px * res_scale)), int(round(span * 1.8)))
        corridor_half = max(int(round(span * 1.3)), int(round(80 * res_scale)))
    else:
        roi_cx = vp[0]
        half = int(round(config.far_roi_halfwidth_px * res_scale))
        corridor_half = int(round(config.far_asphalt_corridor_halfwidth_px * res_scale))

    x0 = max(0, int(round(roi_cx - half)))
    x1 = min(width, int(round(roi_cx + half)))
    y0 = max(0, int(round(vp[1] - config.far_roi_top_offset_px * (height / 720.0))))
    y1 = min(height, int(round(y_eff + config.far_roi_bottom_pad_px)))
    if x1 - x0 < 40 or y1 - y0 < 30:
        return FarRoiAnalysis(
            roi=(x0, y0, x1, y1),
            row_metrics=(),
            occluded_ranges=(),
            clean_bands=(),
            far_band=None,
            near_band=None,
            far_asphalt_ratio=0.0,
            resized_gray=np.empty((0, 0), np.uint8),
            tophat_mask=np.empty((0, 0), np.uint8),
            scale=config.far_scale,
        )

    crop = image[y0:y1, x0:x1]
    scale = float(config.far_scale)
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    corridor_x0 = max(0, int(round((roi_cx - corridor_half - x0) * scale)))
    corridor_x1 = min(gray.shape[1], int(round((roi_cx + corridor_half - x0) * scale)))
    if corridor_x1 <= corridor_x0:
        corridor_x0, corridor_x1 = 0, gray.shape[1]

    metrics: list[FarRowMetric] = []
    for original_y in range(y0, y1):
        yy0 = int(round((original_y - y0) * scale))
        yy1 = min(gray.shape[0], max(yy0 + 1, int(round((original_y - y0 + 1) * scale))))
        if yy1 <= yy0:
            continue
        dx = float(sobel_x[yy0:yy1, corridor_x0:corridor_x1].sum())
        dy = float(sobel_y[yy0:yy1, corridor_x0:corridor_x1].sum())
        ratio = dy / (dx + 1e-6)
        bright = float((gray[yy0:yy1, corridor_x0:corridor_x1] > 200).mean())
        occluded = ratio > config.far_row_gradient_ratio_max or (
            bright > config.far_bright_fraction_max and ratio > 1.0
        )
        clean = (not occluded) and bright <= config.far_clean_bright_fraction_max
        metrics.append(
            FarRowMetric(
                y=original_y,
                gradient_ratio=ratio,
                bright_fraction=bright,
                occluded=occluded,
                clean=clean,
            )
        )

    if not metrics:
        return FarRoiAnalysis(
            roi=(x0, y0, x1, y1),
            row_metrics=(),
            occluded_ranges=(),
            clean_bands=(),
            far_band=None,
            near_band=None,
            far_asphalt_ratio=0.0,
            resized_gray=gray,
            tophat_mask=_tophat_mask(gray, config),
            scale=scale,
        )

    occluded = np.array([metric.occluded for metric in metrics], dtype=bool)
    dilate = max(0, int(config.far_occlusion_dilate_px))
    if dilate:
        padded = np.pad(occluded, (dilate, dilate), mode="edge")
        occluded = (
            np.convolve(padded.astype(np.uint8), np.ones(2 * dilate + 1, np.uint8), mode="valid")
            > 0
        )
    metrics = [
        FarRowMetric(
            y=metric.y,
            gradient_ratio=metric.gradient_ratio,
            bright_fraction=metric.bright_fraction,
            occluded=bool(occluded[index]),
            clean=bool(
                not occluded[index]
                and metric.bright_fraction <= config.far_clean_bright_fraction_max
            ),
        )
        for index, metric in enumerate(metrics)
    ]
    occluded_ranges = tuple((metrics[a].y, metrics[b].y) for a, b in _runs(occluded, min_length=1))
    clean_runs = _runs(np.array([metric.clean for metric in metrics], dtype=bool), min_length=1)
    clean_bands = tuple((metrics[a].y, metrics[b].y) for a, b in clean_runs)

    far_band: tuple[int, int] | None = None
    far_ratio = 0.0
    for start, end in clean_bands:
        if end - start + 1 < config.far_band_min_length:
            continue
        ratio = _far_asphalt_ratio(image, (start, end), roi_cx, corridor_half, config)
        if ratio >= config.far_asphalt_min_ratio:
            far_band = (start, end)
            far_ratio = ratio
            break
    if far_band is None:
        return FarRoiAnalysis(
            roi=(x0, y0, x1, y1),
            row_metrics=tuple(metrics),
            occluded_ranges=occluded_ranges,
            clean_bands=clean_bands,
            far_band=None,
            near_band=None,
            far_asphalt_ratio=0.0,
            resized_gray=gray,
            tophat_mask=_tophat_mask(gray, config),
            scale=scale,
        )

    near_band = None
    last_occluded_end = max(
        (end for start, end in occluded_ranges if end < y_eff),
        default=None,
    )
    if last_occluded_end is not None:
        near_band = next(
            ((start, end) for start, end in clean_bands if start > last_occluded_end),
            None,
        )
    if near_band is None:
        near_band = next(
            ((start, end) for start, end in clean_bands if start > far_band[1] + 2),
            None,
        )
    return FarRoiAnalysis(
        roi=(x0, y0, x1, y1),
        row_metrics=tuple(metrics),
        occluded_ranges=occluded_ranges,
        clean_bands=clean_bands,
        far_band=far_band,
        near_band=near_band,
        far_asphalt_ratio=far_ratio,
        resized_gray=gray,
        tophat_mask=_tophat_mask(gray, config),
        scale=scale,
    )


# ---------------------------------------------------------------------------
# 干净带里的近纵向白线轨迹
# ---------------------------------------------------------------------------


def _row_runs(
    binary: np.ndarray,
    x0: int,
    x1: int,
    scale: float,
    *,
    max_width_3x: int = 18,
) -> list[tuple[float, int]]:
    xs = np.flatnonzero(binary[x0:x1])
    if xs.size == 0:
        return []
    runs: list[tuple[float, int]] = []
    start = previous = int(xs[0])
    for value in xs[1:]:
        value = int(value)
        if value - previous <= 3:
            previous = value
        else:
            runs.append(((start + previous) / 2.0 / scale, previous - start + 1))
            start = previous = value
    runs.append(((start + previous) / 2.0 / scale, previous - start + 1))
    return [(center, width) for center, width in runs if 2 <= width <= max_width_3x]


def detect_far_tracks(
    analysis: FarRoiAnalysis,
    vp_x: float,
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> list[FarTrack]:
    """在远景干净带里按行连接细窄纵向白线，形成轨迹（滤除货车/牌匾等宽亮块）。"""
    if analysis.far_band is None or analysis.resized_gray.size == 0:
        return []
    x0, y0, x1, _ = analysis.roi
    scale = analysis.scale
    max_width_3x = max(6, int(round(config.far_max_track_width_1x_px * scale)))
    band_start, band_end = analysis.far_band
    tracks: list[dict[str, Any]] = []
    max_gap = max(1, int(config.far_track_gap_rows))

    for original_y in range(band_start, band_end + 1):
        yy = int(round((original_y - y0) * scale))
        if yy < 0 or yy >= analysis.tophat_mask.shape[0]:
            continue
        runs = _row_runs(
            analysis.tophat_mask[yy],
            0,
            analysis.tophat_mask.shape[1],
            scale,
            max_width_3x=max_width_3x,
        )
        for center, _ in runs:
            original_x = center + x0
            if not (x0 <= original_x <= x1):
                continue
            best: tuple[float, dict[str, Any]] | None = None
            for track in tracks:
                dy = original_y - track["last_y"]
                if dy <= 0 or dy > max_gap:
                    continue
                pred_x = track["last_x"] + track["slope"] * dy
                distance = abs(pred_x - original_x)
                tol = 3.2 + 0.4 * max(0, dy - 1)
                if distance <= tol and (best is None or distance < best[0]):
                    best = (distance, track)
            if best is None:
                tracks.append(
                    {
                        "xs": [original_x],
                        "ys": [original_y],
                        "last_x": original_x,
                        "last_y": original_y,
                        "slope": 0.0,
                    }
                )
            else:
                track = best[1]
                track["xs"].append(original_x)
                track["ys"].append(original_y)
                track["last_x"] = original_x
                track["last_y"] = original_y
                if len(track["xs"]) >= 3:
                    dy_span = track["ys"][-1] - track["ys"][0]
                    if dy_span >= 2:
                        track["slope"] = max(
                            -2.5,
                            min(2.5, (track["xs"][-1] - track["xs"][0]) / dy_span),
                        )

    result: list[FarTrack] = []
    for track in tracks:
        ys = track["ys"]
        xs = track["xs"]
        if len(xs) < config.far_min_track_length:
            continue
        if max(ys) - min(ys) + 1 < 0.45 * len(xs):
            continue
        slope, intercept = np.polyfit(np.asarray(ys, np.float64), np.asarray(xs, np.float64), 1)
        y_ref = float(0.5 * (min(ys) + max(ys)))
        x_ref = float(slope * y_ref + intercept)
        result.append(
            FarTrack(
                x_ref=x_ref,
                slope=float(slope),
                y_min=int(min(ys)),
                y_max=int(max(ys)),
                length=len(xs),
                points=tuple((float(x), int(y)) for x, y in zip(xs, ys)),
                y_ref=y_ref,
            )
        )
    return result


def _fit_similarity(x_near: np.ndarray, x_far: np.ndarray) -> tuple[float, float, float]:
    """拟合远景相对近景的 1D 透视缩放平移：x_far ≈ c_far + rho * (x_near - c_near)。"""
    c_near = float(x_near.mean())
    c_far = float(x_far.mean())
    dx_near = x_near - c_near
    denom = float(np.dot(dx_near, dx_near))
    if denom < 1e-6:
        return c_far, 1.0, 1e6
    rho = float(np.dot(dx_near, x_far - c_far) / denom)
    pred = c_far + rho * dx_near
    rmse = float(np.sqrt(np.mean((x_far - pred) ** 2)))
    return c_far, rho, rmse


def select_far_core_tracks_guided(
    tracks: list[FarTrack],
    near_boundaries: dict[str, "Boundary"],
    vp1: tuple[float, float],
    y_eff: float,
    y_knee: int,
    far_band: tuple[int, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> SelectedFarTracks | None:
    """以近景核心边界和实测车宽为先验，联合选出透视一致的远景核心轨迹。"""
    y_mid = 0.5 * (far_band[0] + far_band[1])
    band_len = max(1.0, float(far_band[1] - far_band[0] + 1))
    has_dual = "left_inner" in near_boundaries and "right_inner" in near_boundaries

    if not has_dual:
        if len(tracks) < 2:
            return None
        lo_knee = near_boundaries["left_outer"].x_at(float(y_knee))
        ro_knee = near_boundaries["right_outer"].x_at(float(y_knee))
        w_eff = near_boundaries["right_outer"].x_at(y_eff) - near_boundaries["left_outer"].x_at(y_eff)
        if w_eff <= 5.0:
            return None
        min_w = max(config.far_min_main_width_px, config.far_width_shrink_min_ratio * w_eff)
        max_w = config.far_width_shrink_max_ratio * w_eff
        c_knee = 0.5 * (lo_knee + ro_knee)
        ordered = sorted(tracks, key=lambda t: t.x_at(y_mid))
        best_single: tuple[float, FarTrack, FarTrack] | None = None
        for i, t_lo in enumerate(ordered):
            x_lo = t_lo.x_at(y_mid)
            for t_ro in ordered[i + 1 :]:
                x_ro = t_ro.x_at(y_mid)
                w = x_ro - x_lo
                if not (min_w <= w <= max_w):
                    continue
                c_far = 0.5 * (x_lo + x_ro)
                shift = abs(c_far - c_knee) / max(w_eff, 10.0)
                cont = (
                    abs(t_lo.x_at(float(y_knee)) - lo_knee)
                    + abs(t_ro.x_at(float(y_knee)) - ro_knee)
                ) / max(w_eff, 10.0)
                len_reward = 0.5 * (t_lo.length + t_ro.length) / band_len
                score = 2.0 * shift + 0.6 * cont - 1.2 * len_reward
                if best_single is None or score < best_single[0]:
                    best_single = (score, t_lo, t_ro)
        if best_single is None:
            return None
        return SelectedFarTracks(
            left_outer=best_single[1],
            left_inner=None,
            right_inner=None,
            right_outer=best_single[2],
        )

    if len(tracks) < 3:
        return None

    names = ("left_outer", "left_inner", "right_inner", "right_outer")
    x_knee = np.array([near_boundaries[k].x_at(float(y_knee)) for k in names], dtype=np.float64)
    s_knee = np.array([_boundary_slope(near_boundaries[k], float(y_knee)) for k in names], dtype=np.float64)
    w_left_eff = max(8.0, near_boundaries["left_inner"].x_at(y_eff) - near_boundaries["left_outer"].x_at(y_eff))
    w_right_eff = max(8.0, near_boundaries["right_outer"].x_at(y_eff) - near_boundaries["right_inner"].x_at(y_eff))
    w_med_eff = max(2.0, near_boundaries["right_inner"].x_at(y_eff) - near_boundaries["left_inner"].x_at(y_eff))
    c_knee = 0.5 * (x_knee[1] + x_knee[2])
    expected_cx = 0.5 * (c_knee + vp1[0])

    min_w_l = max(config.far_min_main_width_px, config.far_width_shrink_min_ratio * w_left_eff)
    max_w_l = config.far_width_shrink_max_ratio * w_left_eff
    min_w_r = max(config.far_min_main_width_px, config.far_width_shrink_min_ratio * w_right_eff)
    max_w_r = config.far_width_shrink_max_ratio * w_right_eff
    max_w_med = max(20.0, 1.35 * w_med_eff + 8.0)

    ordered = sorted(tracks, key=lambda t: t.x_at(y_mid))
    # 限制在合理走廊内，先排除显然离公路十万八千里的轨迹。
    corridor_pad = max(120.0, 3.0 * max(w_left_eff, w_right_eff))
    candidates = [
        t for t in ordered if c_knee - corridor_pad <= t.x_at(y_mid) <= c_knee + corridor_pad
    ]
    if len(candidates) < 3:
        candidates = ordered

    def score_quartet(
        t_lo: FarTrack, t_li: FarTrack, t_ri: FarTrack, t_ro: FarTrack
    ) -> float | None:
        xs = np.array(
            [t_lo.x_at(y_mid), t_li.x_at(y_mid), t_ri.x_at(y_mid), t_ro.x_at(y_mid)],
            dtype=np.float64,
        )
        w_l = xs[1] - xs[0]
        w_med = xs[2] - xs[1]
        w_r = xs[3] - xs[2]
        if not (min_w_l <= w_l <= max_w_l and min_w_r <= w_r <= max_w_r):
            return None
        if not (2.0 <= w_med <= max_w_med):
            return None

        c_far, rho, rmse = _fit_similarity(x_knee, xs)
        if not (0.20 <= rho <= 1.12):
            return None

        # 透视比例对称性（左右主路应同步收窄，不应一侧缩一半另一侧翻倍）。
        ratio_l = w_l / w_left_eff
        ratio_r = w_r / w_right_eff
        balance_err = abs(ratio_l - ratio_r)

        # 远景外推到 y_knee 时的连续性误差 + 竖直路灯/立柱惩罚。
        ts = (t_lo, t_li, t_ri, t_ro)
        cont_errs = []
        pole_penalty = 0.0
        for idx, t in enumerate(ts):
            cont_errs.append(abs(t.x_at(float(y_knee)) - x_knee[idx]))
            if abs(xs[idx] - c_far) > 0.45 * min(w_l, w_r):
                if abs(s_knee[idx]) > 0.25 and abs(t.slope) < 0.035:
                    pole_penalty += 3.0
                # 严禁斜率与近景彻底反向发散（外侧线本该向中心收敛）。
                if (idx == 0 and t.slope > 0.15) or (idx == 3 and t.slope < -0.15):
                    pole_penalty += 2.0

        cont_norm = float(np.mean(cont_errs)) / max(w_left_eff, w_right_eff)
        rmse_norm = rmse / max(w_left_eff, w_right_eff)
        shift_norm = abs(c_far - expected_cx) / max(w_left_eff, w_right_eff)
        len_bonus = sum(min(1.0, t.length / band_len) for t in ts) / 4.0
        synthetic_pen = sum(1.5 for t in ts if t.synthetic)

        return (
            4.5 * rmse_norm
            + 2.5 * balance_err
            + 1.6 * cont_norm
            + 1.2 * shift_norm
            + pole_penalty
            + synthetic_pen
            - 1.4 * len_bonus
        )

    best_score: float | None = None
    best_quartet: tuple[FarTrack, FarTrack, FarTrack, FarTrack] | None = None

    if len(candidates) >= 4:
        xs_mid = [t.x_at(y_mid) for t in candidates]
        n = len(candidates)
        for i_li in range(1, n - 2):
            x_li = xs_mid[i_li]
            for i_ri in range(i_li + 1, n - 1):
                x_ri = xs_mid[i_ri]
                w_med = x_ri - x_li
                if w_med < 2.0 or w_med > max_w_med:
                    continue
                for i_lo in range(0, i_li):
                    w_l = x_li - xs_mid[i_lo]
                    if not (min_w_l <= w_l <= max_w_l):
                        continue
                    for i_ro in range(i_ri + 1, n):
                        w_r = xs_mid[i_ro] - x_ri
                        if not (min_w_r <= w_r <= max_w_r):
                            continue
                        sc = score_quartet(
                            candidates[i_lo],
                            candidates[i_li],
                            candidates[i_ri],
                            candidates[i_ro],
                        )
                        if sc is not None and (best_score is None or sc < best_score):
                            best_score = sc
                            best_quartet = (
                                candidates[i_lo],
                                candidates[i_li],
                                candidates[i_ri],
                                candidates[i_ro],
                            )

    if best_quartet is not None:
        return SelectedFarTracks(
            left_outer=best_quartet[0],
            left_inner=best_quartet[1],
            right_inner=best_quartet[2],
            right_outer=best_quartet[3],
        )

    # 3-of-4 兜底：若某一侧外边界被远景货车完全遮挡，用另 3 条拟合相似变换推算第 4 条。
    best_3: tuple[float, tuple[FarTrack, FarTrack, FarTrack, FarTrack]] | None = None
    xs_mid = [t.x_at(y_mid) for t in candidates]
    n = len(candidates)
    for i_li in range(n - 1):
        for i_ri in range(i_li + 1, n):
            w_med = xs_mid[i_ri] - xs_mid[i_li]
            if not (2.0 <= w_med <= max_w_med):
                continue
            t_li, t_ri = candidates[i_li], candidates[i_ri]
            # 缺 left_outer：用 (li, ri, ro)
            for i_ro in range(i_ri + 1, n):
                w_r = xs_mid[i_ro] - xs_mid[i_ri]
                if not (min_w_r <= w_r <= max_w_r):
                    continue
                t_ro = candidates[i_ro]
                c_far, rho, rmse = _fit_similarity(
                    x_knee[1:], np.array([xs_mid[i_li], xs_mid[i_ri], xs_mid[i_ro]])
                )
                if not (0.20 <= rho <= 1.12) or rmse > 8.0:
                    continue
                x_lo_syn = c_far + rho * (x_knee[0] - x_knee[1:].mean())
                syn_lo = FarTrack(
                    x_ref=float(x_lo_syn),
                    slope=float(rho * s_knee[0]),
                    y_min=far_band[0],
                    y_max=far_band[1],
                    length=int(band_len),
                    points=((float(x_lo_syn), int(round(y_mid))),),
                    y_ref=y_mid,
                    synthetic=True,
                )
                sc = score_quartet(syn_lo, t_li, t_ri, t_ro)
                if sc is not None and (best_3 is None or sc < best_3[0]):
                    best_3 = (sc, (syn_lo, t_li, t_ri, t_ro))
            # 缺 right_outer：用 (lo, li, ri)
            for i_lo in range(0, i_li):
                w_l = xs_mid[i_li] - xs_mid[i_lo]
                if not (min_w_l <= w_l <= max_w_l):
                    continue
                t_lo = candidates[i_lo]
                c_far, rho, rmse = _fit_similarity(
                    x_knee[:3], np.array([xs_mid[i_lo], xs_mid[i_li], xs_mid[i_ri]])
                )
                if not (0.20 <= rho <= 1.12) or rmse > 8.0:
                    continue
                x_ro_syn = c_far + rho * (x_knee[3] - x_knee[:3].mean())
                syn_ro = FarTrack(
                    x_ref=float(x_ro_syn),
                    slope=float(rho * s_knee[3]),
                    y_min=far_band[0],
                    y_max=far_band[1],
                    length=int(band_len),
                    points=((float(x_ro_syn), int(round(y_mid))),),
                    y_ref=y_mid,
                    synthetic=True,
                )
                sc = score_quartet(t_lo, t_li, t_ri, syn_ro)
                if sc is not None and (best_3 is None or sc < best_3[0]):
                    best_3 = (sc, (t_lo, t_li, t_ri, syn_ro))

    if best_3 is not None:
        return SelectedFarTracks(
            left_outer=best_3[1][0],
            left_inner=best_3[1][1],
            right_inner=best_3[1][2],
            right_outer=best_3[1][3],
        )
    return None


def select_far_core_tracks(
    tracks: list[FarTrack],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> SelectedFarTracks | None:
    """兼容接口：无近景边界时按相对比例选取远景四条核心边界。"""
    if len(tracks) < 4:
        return None
    ordered = sorted(tracks, key=lambda track: track.x_ref)
    median_candidates = [
        track for track in ordered if track.length >= config.far_median_track_min_length
    ]
    median_pair: tuple[float, FarTrack, FarTrack] | None = None
    for first, second in zip(median_candidates[:-1], median_candidates[1:]):
        if not (
            config.far_median_search_min_px
            <= first.x_ref
            <= config.far_median_search_max_px
            and config.far_median_search_min_px
            <= second.x_ref
            <= config.far_median_search_max_px
        ):
            continue
        gap = second.x_ref - first.x_ref
        if config.far_median_gap_min_px <= gap <= config.far_median_gap_max_px:
            if median_pair is None or gap > median_pair[0]:
                median_pair = (gap, first, second)
    if median_pair is None:
        return None
    _, left_inner, right_inner = median_pair

    left_candidates = [
        track
        for track in ordered
        if config.far_left_outer_min_px <= left_inner.x_ref - track.x_ref <= config.far_left_outer_max_px
    ]
    if not left_candidates:
        left_candidates = [track for track in ordered if track.x_ref < left_inner.x_ref - 15]
    if not left_candidates:
        return None
    left_outer = min(
        left_candidates,
        key=lambda track: abs((left_inner.x_ref - track.x_ref) - config.far_left_outer_target_px),
    )

    right_candidates = [
        track
        for track in ordered
        if config.far_right_outer_min_px <= track.x_ref - right_inner.x_ref <= config.far_right_outer_max_px
    ]
    if not right_candidates:
        right_candidates = [track for track in ordered if track.x_ref > right_inner.x_ref + 15]
    if not right_candidates:
        return None
    right_outer = min(
        right_candidates,
        key=lambda track: abs((track.x_ref - right_inner.x_ref) - config.far_right_outer_target_px),
    )

    left_width = left_inner.x_ref - left_outer.x_ref
    right_width = right_outer.x_ref - right_inner.x_ref
    if not (
        config.far_min_main_width_px <= left_width <= config.far_max_main_width_px
        and config.far_min_main_width_px <= right_width <= config.far_max_main_width_px
    ):
        return None
    return SelectedFarTracks(
        left_outer=left_outer,
        left_inner=left_inner,
        right_inner=right_inner,
        right_outer=right_outer,
    )


# ---------------------------------------------------------------------------
# VP2：远景轨迹的微型 RANSAC
# ---------------------------------------------------------------------------


def fit_far_vp2(
    tracks: list[FarTrack],
    vp1: tuple[float, float],
    config: LaneRegionConfig = DEFAULT_CONFIG,
) -> tuple[float, float] | None:
    prepared: list[dict[str, Any]] = []
    for track in tracks:
        if track.synthetic or track.length < config.far_min_track_length:
            continue
        points = track.points
        if len(points) < 2:
            continue
        x1, y1 = points[0]
        x2, y2 = points[-1]
        if abs(y2 - y1) < 4:
            continue
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 4:
            continue
        direction = np.array([dx / length, dy / length], np.float64)
        normal = np.array([direction[1], -direction[0]], np.float64)
        prepared.append(
            {
                "q": np.array([x1, y1], np.float64),
                "d": direction,
                "n": normal,
                "mid": np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float64),
                "length": length,
            }
        )
    if len(prepared) < 2:
        return None

    def inliers(point: np.ndarray) -> list[int]:
        result: list[int] = []
        for index, item in enumerate(prepared):
            delta = point - item["mid"]
            norm = float(np.linalg.norm(delta))
            if norm < 1e-6 or delta[1] > -2:
                continue
            cosine = float((delta / norm) @ (-item["d"]))
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if angle > config.far_vp2_angle_tolerance_deg:
                continue
            if abs(float(item["n"] @ (point - item["q"]))) > config.far_vp2_line_distance_px:
                continue
            result.append(index)
        return result

    rng = random.Random(0)
    x_min = vp1[0] - config.far_vp2_x_margin_px
    x_max = vp1[0] + config.far_vp2_x_margin_px
    y_min = vp1[1] - config.far_vp2_y_max_offset_px
    y_max = vp1[1] - config.far_vp2_y_min_offset_px
    best: tuple[float, np.ndarray] | None = None
    for _ in range(max(1, config.far_vp2_ransac_iterations)):
        first, second = rng.sample(prepared, 2)
        if abs(float(first["d"] @ second["d"])) > math.cos(math.radians(10)):
            continue
        matrix = np.stack([first["n"], second["n"]])
        if abs(float(np.linalg.det(matrix))) < 1e-9:
            continue
        rhs = np.array([first["n"] @ first["q"], second["n"] @ second["q"]], np.float64)
        try:
            point = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            continue
        if not (x_min <= point[0] <= x_max and y_min <= point[1] <= y_max):
            continue
        ids = inliers(point)
        score = sum(min(prepared[index]["length"], 100.0) for index in ids)
        if len(ids) >= config.far_vp2_min_inliers and (best is None or score > best[0]):
            best = (score, point)
    if best is None:
        return None
    return (float(best[1][0]), float(best[1][1]))


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _fit_mid_curve_offsets(
    image: np.ndarray,
    selected: SelectedFarTracks,
    near_boundaries: dict[str, "Boundary"],
    y0: int,
    y1: int,
    row_metrics: tuple[FarRowMetric, ...],
    res_scale: float,
) -> dict[str, float]:
    """在 [y0, y1] 非遮挡行上用白顶帽脊线峰值拟合 1 参数 C¹ 气泡修正量。"""
    if y1 - y0 < 12:
        return {}
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    occluded = {metric.y for metric in row_metrics if metric.occluded}
    k_small = max(5, int(round(9 * res_scale)) | 1)
    k_mid = max(9, int(round(17 * res_scale)) | 1)
    se_small = cv2.getStructuringElement(cv2.MORPH_RECT, (k_small, 1))
    se_mid = cv2.getStructuringElement(cv2.MORPH_RECT, (k_mid, 1))
    search_rad = max(5, int(round(8 * res_scale)))
    max_offset = 15.0 * res_scale

    pairs = [
        ("left_outer", selected.left_outer),
        ("left_inner", selected.left_inner),
        ("right_inner", selected.right_inner),
        ("right_outer", selected.right_outer),
    ]
    offsets: dict[str, float] = {}
    h = float(y1 - y0)
    for kind, track in pairs:
        if track is None or kind not in near_boundaries:
            continue
        near = near_boundaries[kind]
        p0, m0 = track.x_at(float(y0)), track.slope
        p1 = near.x_at(float(y1))
        m1 = _boundary_slope(near, float(y1))
        num = 0.0
        den = 2.0
        for y in range(y0 + 2, min(height - 2, y1 - 1)):
            if y in occluded:
                continue
            se = se_mid if y > (y0 + y1) // 2 else se_small
            th_row = cv2.morphologyEx(gray[y - 1 : y + 2, :], cv2.MORPH_TOPHAT, se).mean(axis=0)
            xh = _hermite_eval(float(y), float(y0), p0, m0, float(y1), p1, m1)
            x_lo = max(2, int(round(xh - search_rad)))
            x_hi = min(width - 3, int(round(xh + search_rad)))
            if x_hi <= x_lo:
                continue
            peaks = [
                x
                for x in range(x_lo, x_hi + 1)
                if th_row[x] > 14.0 and th_row[x] >= th_row[x - 1] and th_row[x] > th_row[x + 1]
            ]
            if not peaks:
                continue
            best_x = min(peaks, key=lambda x: abs(x - xh))
            t = (y - y0) / h
            phi = 16.0 * (t * t) * ((1.0 - t) ** 2)
            weight = min(3.0, float(th_row[best_x]) / 25.0)
            num += weight * phi * (float(best_x) - xh)
            den += weight * (phi * phi)
        offsets[kind] = float(max(-max_offset, min(max_offset, num / den)))
    return offsets


def compute_far_extension(
    image: np.ndarray,
    near_boundaries: dict[str, "Boundary"],
    vp1: tuple[float, float],
    image_shape: tuple[int, int],
    config: LaneRegionConfig = DEFAULT_CONFIG,
    *,
    lane_counts: dict[str, int] | None = None,
) -> FarExtensionResult:
    """计算 y_eff / y_knee / y_far_top 与连续引导远景扩展或双 VP 折线。"""
    height, width = image_shape
    res_scale = width / float(config.reference_width)
    y_eff = compute_effective_line(near_boundaries, image_shape, config, vp1, lane_counts=lane_counts)
    y_eff_min = max(0.0, float(vp1[1] + 15.0))
    y_eff = max(y_eff_min, min(float(height - 20), y_eff))
    y_knee = int(round(y_eff + config.knee_offset_px))
    y_knee = max(int(round(y_eff)) + 4, int(vp1[1]) + 20, 8)
    y_knee = min(height - 10, y_knee)
    alpha_left = _emergency_alpha(near_boundaries, "left", y_knee)
    alpha_right = _emergency_alpha(near_boundaries, "right", y_knee)

    if not config.far_extension_enabled:
        return _none_result(y_eff, y_knee, alpha_left, alpha_right, "disabled")
    if y_eff <= 6.0 or (vp1[1] < 0.0 and y_eff <= 0.12 * height):
        return _none_result(0.0, max(8, int(round(config.knee_offset_px))), alpha_left, alpha_right, "overhead_reached_top")

    analysis = analyze_far_roi(image, vp1, y_eff, config, near_boundaries=near_boundaries)
    if analysis.far_band is None:
        return _none_result(y_eff, y_knee, alpha_left, alpha_right, "no_far_clean_band", analysis)

    tracks = detect_far_tracks(analysis, vp1[0], config)
    vp2_real = fit_far_vp2(tracks, vp1, config)

    selected = (
        select_far_core_tracks_guided(
            tracks, near_boundaries, vp1, y_eff, y_knee, analysis.far_band, config
        )
        if config.far_model_preference != "hinge"
        else None
    )
    if selected is not None:
        vp2 = vp2_real
        if vp2 is None:
            # 优先由实测远景外白线轨迹交点估计 VP2，避免脱离图像硬编。
            s_l, s_r = selected.left_outer.slope, selected.right_outer.slope
            if abs(s_r - s_l) > 0.05:
                y_int = (
                    (selected.left_outer.x_ref - s_l * selected.left_outer.y_ref)
                    - (selected.right_outer.x_ref - s_r * selected.right_outer.y_ref)
                ) / (s_r - s_l)
                x_int = selected.left_outer.x_at(y_int)
                if y_int < vp1[1] - 5.0 and abs(x_int - vp1[0]) <= 240.0 * res_scale:
                    vp2 = (float(x_int), float(y_int))
        if vp2 is None:
            vp2 = (float(vp1[0]), float(vp1[1] - 73.0 * (height / 720.0)))
        y_far_top, y_far_bottom = analysis.far_band
        if selected.left_inner is not None and selected.right_inner is not None:
            left_width = selected.left_inner.x_at(float(y_far_top)) - selected.left_outer.x_at(float(y_far_top))
            right_width = selected.right_outer.x_at(float(y_far_top)) - selected.right_inner.x_at(float(y_far_top))
            width_ok = (
                min(left_width, right_width) >= config.far_min_main_width_px * res_scale
                and left_width + right_width >= config.far_min_total_width_px * res_scale
            )
        else:
            single_width = selected.right_outer.x_at(float(y_far_top)) - selected.left_outer.x_at(float(y_far_top))
            width_ok = single_width >= config.far_min_main_width_px * res_scale

        if width_ok:
            # 将过渡锚点下移到中景直道稳定区（约 0.42H~0.45H），让竖曲线/缓弯从近中景自然展开，
            # 再用非遮挡行实测白线峰值精调中段曲率，消除 y_eff 处的生硬收腰拐角。
            span_far = max(12, y_knee - y_far_bottom)
            near_top = min(
                int(round(0.45 * height)),
                max(
                    int(round(y_knee + 0.09 * height)),
                    int(round(y_knee + 1.15 * span_far)),
                ),
            )
            near_top = max(y_far_bottom + 8, min(height - 20, near_top))
            mid_offsets = (
                _fit_mid_curve_offsets(
                    image,
                    selected,
                    near_boundaries,
                    y_far_bottom,
                    near_top,
                    analysis.row_metrics,
                    res_scale,
                )
                if config.far_curve_hermite_blend
                else {}
            )
            diagnostics = _section_diagnostics(
                tracks, selected, analysis, y_eff, y_knee, y_far_top, y_far_bottom, near_top, vp2
            )
            diagnostics["mid_curve_offsets"] = mid_offsets
            return FarExtensionResult(
                triggered=True,
                model="section",
                y_eff=y_eff,
                y_knee=y_knee,
                y_far_top=y_far_top,
                y_far_bottom=y_far_bottom,
                y_near_top=near_top,
                vp2=vp2,
                selected=selected,
                tracks=tuple(tracks),
                row_metrics=analysis.row_metrics,
                occluded_ranges=analysis.occluded_ranges,
                clean_bands=analysis.clean_bands,
                far_band=analysis.far_band,
                far_asphalt_ratio=analysis.far_asphalt_ratio,
                alpha_left=alpha_left,
                alpha_right=alpha_right,
                hinge_lines=None,
                diagnostics=diagnostics,
                hermite_blend=config.far_curve_hermite_blend,
                mid_curve_offsets=mid_offsets,
            )

    # 回退：仅当远景白线轨迹确实拟合出真实 VP2（如前方明显上坡/变坡）时才做双 VP 铰接；
    # 平坦直道无真实 VP2 时绝不硬编假爬坡消失点把桥面/直道折向天空。
    if vp2_real is None:
        return _none_result(y_eff, y_knee, alpha_left, alpha_right, "no_real_vp2", analysis)
    vp2 = vp2_real
    hinge_lines = _hinge_lines(near_boundaries, vp2, y_knee)
    y_far_top = _hinge_far_top(hinge_lines, vp2, y_knee, config, res_scale)
    if y_far_top is not None:
        # 逐块向上检查真实沥青占比，遇到天空/非路面带即封顶。
        corridor_cx = 0.5 * (
            near_boundaries["left_outer"].x_at(float(y_knee))
            + near_boundaries["right_outer"].x_at(float(y_knee))
        )
        corridor_half = max(40, int(round(0.6 * abs(
            near_boundaries["right_outer"].x_at(float(y_knee))
            - near_boundaries["left_outer"].x_at(float(y_knee))
        ))))
        horizon_y = y_far_top
        for y_scan in range(y_knee - 4, max(y_far_top, 1) - 1, -4):
            ratio = _far_asphalt_ratio(
                image, (max(0, y_scan - 3), min(height - 1, y_scan + 3)), corridor_cx, corridor_half, config
            )
            if ratio < config.far_asphalt_min_ratio:
                horizon_y = min(y_knee - 1, y_scan + 4)
                break
        y_far_top = max(y_far_top, horizon_y)
        if y_far_top >= y_knee - 2:
            y_far_top = None
    if y_far_top is None:
        return _none_result(y_eff, y_knee, alpha_left, alpha_right, "hinge_no_room", analysis)
    diagnostics = {
        "model": "hinge",
        "vp2": vp2,
        "y_far_top": y_far_top,
        "far_band": analysis.far_band,
        "far_asphalt_ratio": analysis.far_asphalt_ratio,
        "track_count": len(tracks),
        "tracks": _track_diagnostics(tracks),
        "hinge_lines": {name: tuple(value) for name, value in hinge_lines.items()},
    }
    return FarExtensionResult(
        triggered=True,
        model="hinge",
        y_eff=y_eff,
        y_knee=y_knee,
        y_far_top=y_far_top,
        y_far_bottom=y_far_top,
        y_near_top=y_knee,
        vp2=vp2,
        selected=None,
        tracks=tuple(tracks),
        row_metrics=analysis.row_metrics,
        occluded_ranges=analysis.occluded_ranges,
        clean_bands=analysis.clean_bands,
        far_band=analysis.far_band,
        far_asphalt_ratio=analysis.far_asphalt_ratio,
        alpha_left=alpha_left,
        alpha_right=alpha_right,
        hinge_lines=hinge_lines,
        diagnostics=diagnostics,
        hermite_blend=config.far_curve_hermite_blend,
    )


def _none_result(
    y_eff: float,
    y_knee: int,
    alpha_left: float,
    alpha_right: float,
    reason: str,
    analysis: FarRoiAnalysis | None = None,
) -> FarExtensionResult:
    return FarExtensionResult(
        triggered=False,
        model="none",
        y_eff=y_eff,
        y_knee=y_knee,
        y_far_top=int(round(y_eff)),
        y_far_bottom=int(round(y_eff)),
        y_near_top=int(round(y_eff)),
        vp2=None,
        selected=None,
        tracks=(),
        row_metrics=analysis.row_metrics if analysis is not None else (),
        occluded_ranges=analysis.occluded_ranges if analysis is not None else (),
        clean_bands=analysis.clean_bands if analysis is not None else (),
        far_band=analysis.far_band if analysis is not None else None,
        far_asphalt_ratio=analysis.far_asphalt_ratio if analysis is not None else 0.0,
        alpha_left=alpha_left,
        alpha_right=alpha_right,
        hinge_lines=None,
        diagnostics={"model": "none", "reason": reason},
    )


def _emergency_alpha(near: dict[str, "Boundary"], side: str, y_knee: int) -> float:
    if side == "left":
        if "pavement_left" not in near or "left_outer" not in near:
            return 0.0
        pavement = near["pavement_left"].x_at(y_knee)
        outer = near["left_outer"].x_at(y_knee)
        inner_key = "left_inner" if "left_inner" in near else "right_outer"
        if inner_key not in near:
            return 0.0
        inner = near[inner_key].x_at(y_knee)
        span = inner - pavement
        if span <= 1e-6:
            return 0.0
        return max(0.0, min(0.85, (outer - pavement) / span))
    if "pavement_right" not in near or "right_outer" not in near:
        return 0.0
    pavement = near["pavement_right"].x_at(y_knee)
    inner_key = "right_inner" if "right_inner" in near else "left_outer"
    if inner_key not in near:
        return 0.0
    inner = near[inner_key].x_at(y_knee)
    outer = near["right_outer"].x_at(y_knee)
    span = pavement - inner
    if span <= 1e-6:
        return 0.0
    return max(0.0, min(0.85, (pavement - outer) / span))


def _hinge_lines(
    near: dict[str, "Boundary"],
    vp2: tuple[float, float],
    y_knee: int,
) -> dict[str, tuple[float, float]]:
    lines: dict[str, tuple[float, float]] = {}
    for name in FAR_NAMES:
        if name not in near:
            continue
        x_knee = near[name].x_at(y_knee)
        if abs(vp2[1] - y_knee) < 1e-6:
            slope = 0.0
        else:
            slope = (vp2[0] - x_knee) / (vp2[1] - y_knee)
        lines[name] = (slope, x_knee - slope * y_knee)
    return lines


def _hinge_far_top(
    hinge_lines: dict[str, tuple[float, float]],
    vp2: tuple[float, float],
    y_knee: int,
    config: LaneRegionConfig,
    res_scale: float = 1.0,
) -> int | None:
    result: int | None = None
    min_main = config.far_min_main_width_px * res_scale
    min_total = config.far_min_total_width_px * res_scale
    stop_y = max(0, int(vp2[1]) + 5)
    for y in range(y_knee - 1, stop_y - 1, -1):
        values = {name: slope * y + intercept for name, (slope, intercept) in hinge_lines.items()}
        if "left_inner" in values and "right_inner" in values:
            left_width = values["left_inner"] - values["left_outer"]
            right_width = values["right_outer"] - values["right_inner"]
            min_side = min(left_width, right_width)
        else:
            min_side = values["right_outer"] - values["left_outer"]
        total = values["pavement_right"] - values["pavement_left"]
        if min_side < min_main or total < min_total:
            break
        result = y
    return result


def _section_diagnostics(
    tracks: list[FarTrack],
    selected: SelectedFarTracks,
    analysis: FarRoiAnalysis,
    y_eff: float,
    y_knee: int,
    y_far_top: int,
    y_far_bottom: int,
    y_near_top: int,
    vp2: tuple[float, float],
) -> dict[str, Any]:
    if selected.left_inner is not None and selected.right_inner is not None:
        left_width = selected.left_inner.x_at(y_far_top) - selected.left_outer.x_at(y_far_top)
        right_width = selected.right_outer.x_at(y_far_top) - selected.right_inner.x_at(y_far_top)
        selected_dict: dict[str, Any] = {
            "left_outer": selected.left_outer.x_at(float(y_far_top)),
            "left_inner": selected.left_inner.x_at(float(y_far_top)),
            "right_inner": selected.right_inner.x_at(float(y_far_top)),
            "right_outer": selected.right_outer.x_at(float(y_far_top)),
        }
        widths_top = {
            "left_main": left_width,
            "right_main": right_width,
            "total": left_width + right_width,
        }
    else:
        single_width = selected.right_outer.x_at(y_far_top) - selected.left_outer.x_at(y_far_top)
        selected_dict = {
            "left_outer": selected.left_outer.x_at(float(y_far_top)),
            "right_outer": selected.right_outer.x_at(float(y_far_top)),
        }
        widths_top = {
            "single_main": single_width,
            "total": single_width,
        }

    return {
        "model": "section",
        "vp2": vp2,
        "y_eff": y_eff,
        "y_knee": y_knee,
        "y_far_top": y_far_top,
        "y_far_bottom": y_far_bottom,
        "y_near_top": y_near_top,
        "far_band": analysis.far_band,
        "near_band": analysis.near_band,
        "occluded_ranges": analysis.occluded_ranges,
        "clean_bands": analysis.clean_bands,
        "far_asphalt_ratio": analysis.far_asphalt_ratio,
        "track_count": len(tracks),
        "tracks": _track_diagnostics(tracks),
        "selected": selected_dict,
        "far_widths_at_top": widths_top,
    }


def _track_diagnostics(tracks: list[FarTrack]) -> list[dict[str, Any]]:
    return [
        {
            "x_ref": round(track.x_ref, 2),
            "y_ref": round(track.y_ref, 2),
            "slope": round(track.slope, 4),
            "y_min": track.y_min,
            "y_max": track.y_max,
            "length": track.length,
            "synthetic": track.synthetic,
        }
        for track in tracks
    ]


# ---------------------------------------------------------------------------
# 多边形裁剪
# ---------------------------------------------------------------------------


def sutherland_hodgman(
    polygon: np.ndarray | list[tuple[float, float]],
    image_shape: tuple[int, int],
) -> np.ndarray:
    """把多边形裁剪到画面矩形 [0,W-1]×[0,H-1]。"""
    height, width = image_shape
    points = [(float(x), float(y)) for x, y in np.asarray(polygon, dtype=np.float64).reshape(-1, 2)]
    if len(points) < 3:
        return np.empty((0, 2), dtype=np.float32)

    def clip(
        polygon_points: list[tuple[float, float]],
        inside: Any,
        intersect: Any,
    ) -> list[tuple[float, float]]:
        if not polygon_points:
            return []
        output: list[tuple[float, float]] = []
        previous = polygon_points[-1]
        for current in polygon_points:
            if inside(current):
                if not inside(previous):
                    output.append(intersect(previous, current))
                output.append(current)
            elif inside(previous):
                output.append(intersect(previous, current))
            previous = current
        return output

    x_min, y_min, x_max, y_max = 0, 0, width - 1, height - 1

    def intersect_vertical(
        first: tuple[float, float], second: tuple[float, float], x: float
    ) -> tuple[float, float]:
        if abs(second[0] - first[0]) < 1e-9:
            return (x, first[1])
        t = (x - first[0]) / (second[0] - first[0])
        return (x, first[1] + t * (second[1] - first[1]))

    def intersect_horizontal(
        first: tuple[float, float], second: tuple[float, float], y: float
    ) -> tuple[float, float]:
        if abs(second[1] - first[1]) < 1e-9:
            return (first[0], y)
        t = (y - first[1]) / (second[1] - first[1])
        return (first[0] + t * (second[0] - first[0]), y)

    points = clip(points, lambda point: point[0] >= x_min, lambda a, b: intersect_vertical(a, b, x_min))
    points = clip(points, lambda point: point[0] <= x_max, lambda a, b: intersect_vertical(a, b, x_max))
    points = clip(points, lambda point: point[1] >= y_min, lambda a, b: intersect_horizontal(a, b, y_min))
    points = clip(points, lambda point: point[1] <= y_max, lambda a, b: intersect_horizontal(a, b, y_max))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


__all__ = [
    "FAR_NAMES",
    "FarExtensionResult",
    "FarRoiAnalysis",
    "FarRowMetric",
    "FarTrack",
    "SelectedFarTracks",
    "analyze_far_roi",
    "compute_effective_line",
    "compute_far_extension",
    "detect_far_tracks",
    "fit_far_vp2",
    "select_far_core_tracks",
    "select_far_core_tracks_guided",
    "sutherland_hodgman",
]
