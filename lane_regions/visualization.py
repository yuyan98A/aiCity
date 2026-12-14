"""车道区域检测的可视化与诊断图。

中文文字统一用 Pillow 绘制；找不到中文字体时退化为 OpenCV 英文，
保证在没有中文字体的服务器上也能出图。
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import LaneRegionConfig
from .detection import LaneRegion, LaneRegionResult, polar_histogram_curve

try:  # Pillow 只用于文字，缺失时仍可输出英文标注。
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - 环境已安装 Pillow
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]


_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)

# 图表配色：取 data-viz 参考调色板前两个分类色（蓝/橙），
# 两者在常见色觉缺陷下仍可区分；实线/虚线再用填充/空心做第二编码。
_CHART_BLUE = (37, 125, 224)  # RGB
_CHART_ORANGE = (244, 114, 48)  # RGB
_CHART_TEXT = (25, 25, 25)
_CHART_SECONDARY = (102, 102, 102)
_CHART_GRID = (230, 230, 230)
_CHART_SURFACE = (255, 255, 255)


@lru_cache(maxsize=32)
def _font(size: int, font_path: str | None = None) -> Any:
    if ImageFont is None:
        return None
    candidates = ([font_path] if font_path else []) + list(_FONT_CANDIDATES)
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            try:
                return ImageFont.truetype(str(candidate), int(size))
            except OSError:
                continue
    return None


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (color[2], color[1], color[0])


def _draw_texts(
    image: np.ndarray,
    specs: list[dict[str, Any]],
    font_path: str | None = None,
) -> np.ndarray:
    """在一张 BGR 图上批量绘制文字（可带半透明底框）。"""
    if not specs:
        return image
    if Image is None:
        for spec in specs:
            cv2.putText(
                image,
                str(spec.get("text", "")),
                (int(spec["x"]), int(spec["y"]) + int(spec.get("size", 18))),
                cv2.FONT_HERSHEY_SIMPLEX,
                int(spec.get("size", 18)) / 32.0,
                spec.get("color", (255, 255, 255)),
                1,
                cv2.LINE_AA,
            )
        return image

    rgba = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for spec in specs:
        text = str(spec.get("text", ""))
        size = int(spec.get("size", 18))
        font = _font(size, spec.get("font_path", font_path))
        if font is None:
            continue
        anchor = spec.get("anchor", "lt")
        fill = tuple(spec.get("color", (255, 255, 255))) + (255,)
        stroke_width = int(spec.get("stroke_width", 0))
        stroke_fill = tuple(spec.get("stroke_fill", (0, 0, 0))) + (255,)
        box = spec.get("box")
        padding = int(spec.get("padding", 6))
        if box is not None:
            bbox = draw.textbbox(
                (spec["x"], spec["y"]),
                text,
                font=font,
                anchor=anchor,
                stroke_width=stroke_width,
            )
            draw.rounded_rectangle(
                (bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding),
                radius=6,
                fill=tuple(box) + (int(spec.get("box_alpha", 210)),),
            )
        draw.text(
            (spec["x"], spec["y"]),
            text,
            font=font,
            anchor=anchor,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
    composited = Image.alpha_composite(rgba, layer)
    return cv2.cvtColor(np.array(composited.convert("RGB")), cv2.COLOR_RGB2BGR)


def _text_width(text: str, size: int, font_path: str | None = None) -> int:
    if Image is None:
        return int(len(text) * size * 0.6)
    font = _font(size, font_path)
    if font is None:
        return int(len(text) * size * 0.6)
    return int(font.getlength(text))


def _draw_dashed(
    mask: np.ndarray,
    points: np.ndarray,
    color: int,
    dash: int = 14,
    gap: int = 10,
    thickness: int = 2,
) -> None:
    """把折线按等弧长画成虚线，写入单通道 mask。"""
    if len(points) < 2:
        return
    distance = 0.0
    for start, end in zip(points[:-1], points[1:]):
        segment = float(np.linalg.norm(end - start))
        if segment <= 1e-6:
            continue
        position = 0.0
        while position < segment:
            phase = (distance + position) % (dash + gap)
            if phase < dash:
                t0 = position / segment
                t1 = min(segment, position + (dash - phase)) / segment
                p0 = tuple(np.round(start + (end - start) * t0).astype(int))
                p1 = tuple(np.round(start + (end - start) * t1).astype(int))
                cv2.line(mask, p0, p1, color, thickness, cv2.LINE_AA)
            position += max(1.0, dash - phase if phase < dash else gap - (phase - dash))
        distance += segment


def _draw_curve(
    mask: np.ndarray,
    boundary: Any,
    y_top: int,
    height: int,
    width: int,
    color: int,
    thickness: int,
    dashed: bool = False,
) -> None:
    ys = list(range(y_top, height))
    points = []
    for y in ys:
        x = boundary.x_at(y)
        if -width <= x <= 2 * width:
            points.append((float(x), float(y)))
    if len(points) < 2:
        return
    array = np.asarray(points, dtype=np.float32)
    if dashed:
        _draw_dashed(mask, array, color, thickness=thickness)
    else:
        cv2.polylines(
            mask,
            [np.round(array).astype(np.int32)],
            False,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _draw_extended_curve(
    mask: np.ndarray,
    name: str,
    result: LaneRegionResult,
    color: int,
    thickness: int,
    dashed: bool = False,
    *,
    taper: bool = True,
) -> None:
    """按远景扩展后的 x(y) 画平滑边界，支持随透视深度自然收细线宽。"""
    far = result.far_extension
    y_start = far.y_far_top if far.triggered else result.y_top
    height = result.height
    if not taper:
        points: list[tuple[float, float]] = []
        for y in range(y_start, height):
            x = far.extended_x(name, float(y), result.boundaries)
            if -result.width <= x <= 2 * result.width:
                points.append((x, float(y)))
        if len(points) < 2:
            return
        array = np.asarray(points, dtype=np.float32)
        if dashed:
            _draw_dashed(mask, array, color, thickness=thickness)
        else:
            cv2.polylines(mask, [np.round(array).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
        return

    y_mid_band = max(y_start, int(round(0.32 * height)))
    y_near_band = max(y_mid_band, int(round(0.52 * height)))
    bands = (
        (y_start, min(height, y_mid_band + 2), 1, 7, 6),
        (y_mid_band, min(height, y_near_band + 2), max(1, thickness - 1), 11, 8),
        (y_near_band, height, thickness, 15, 10),
    )
    for y0, y1, band_th, dash_len, gap_len in bands:
        if y1 - y0 < 2:
            continue
        pts: list[tuple[float, float]] = []
        for y in range(y0, y1):
            x = far.extended_x(name, float(y), result.boundaries)
            if -result.width <= x <= 2 * result.width:
                pts.append((x, float(y)))
        if len(pts) < 2:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if dashed:
            _draw_dashed(mask, arr, color, dash=dash_len, gap=gap_len, thickness=band_th)
        else:
            cv2.polylines(mask, [np.round(arr).astype(np.int32)], False, color, band_th, cv2.LINE_AA)


def _draw_anchor_line(
    mask: np.ndarray,
    y: int,
    result: LaneRegionResult,
    pad: int = 12,
    thickness: int = 1,
) -> None:
    far = result.far_extension
    left = far.extended_x("pavement_left", float(y), result.boundaries)
    right = far.extended_x("pavement_right", float(y), result.boundaries)
    x0 = max(0, int(round(left - pad)))
    x1 = min(result.width - 1, int(round(right + pad)))
    _draw_dashed(
        mask,
        np.asarray([(x0, y), (x1, y)], dtype=np.float32),
        255,
        dash=10,
        gap=7,
        thickness=thickness,
    )


def _composite_layer(
    image: np.ndarray,
    overlay: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    alpha_3 = np.clip(alpha, 0.0, 1.0)[:, :, None]
    return np.clip(
        image.astype(np.float32) * (1.0 - alpha_3)
        + overlay.astype(np.float32) * alpha_3,
        0,
        255,
    ).astype(np.uint8)


def build_region_layer(
    image_shape: tuple[int, int],
    result: LaneRegionResult,
    config: LaneRegionConfig | None = None,
    *,
    include_legend: bool = True,
    include_labels: bool = True,
    include_scaffolding: bool = False,
    font_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """生成静态 BGR 覆盖层与每像素 alpha，供图片和视频复用。"""
    config = config or result.config
    height, width = image_shape
    overlay = np.zeros((height, width, 3), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)

    # 半透明色块：应急车道先画，行车道后画，避免边界像素颜色来回覆盖。
    order = [
        "left_emergency_lane",
        "right_emergency_lane",
        "left_main_road",
        "right_main_road",
        "main_road",
    ]
    for key in order:
        region = result.regions.get(key)
        if region is None:
            continue
        region_mask = region.mask > 0
        overlay[region_mask] = region.color_bgr
        alpha[region_mask] = config.overlay_alpha

    # 主边界与车道分隔线：全程平滑透视延伸，线宽远细近粗。
    far = result.far_extension
    line_mask = np.zeros((height, width), dtype=np.uint8)
    for key in ("left_inner", "left_outer", "right_inner", "right_outer"):
        if key in result.boundaries:
            _draw_extended_curve(line_mask, key, result, 255, 3, taper=True)
    for name in result.boundaries:
        if "_divider_" in name:
            _draw_extended_curve(line_mask, name, result, 255, 2, dashed=True, taper=True)
    overlay[line_mask > 0] = (255, 255, 0)  # BGR 青色
    alpha[line_mask > 0] = 0.90

    # 默认只保留轻量纤细的 y_eff 有效统计线，不在窄远景路面上堆叠靶标与辅助射线；
    # 完整几何证据（VP1/VP2/射线/轨迹）展示在诊断面板 ④ 和 ⑥ 中。
    if 6 < result.y_top < height:
        anchor_mask = np.zeros((height, width), dtype=np.uint8)
        _draw_anchor_line(anchor_mask, int(result.y_top), result, pad=10, thickness=1)
        overlay[anchor_mask > 0] = (0, 235, 255)
        alpha[anchor_mask > 0] = 0.75
        text_mask = np.zeros((height, width), dtype=np.uint8)
        x_text = min(
            width - 110,
            max(8, int(far.extended_x("pavement_right", float(result.y_top), result.boundaries)) + 16),
        )
        cv2.putText(
            text_mask,
            f"y_eff={result.y_top}",
            (x_text, max(14, int(result.y_top) + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            255,
            1,
            cv2.LINE_AA,
        )
        overlay[text_mask > 0] = (0, 235, 255)
        alpha[text_mask > 0] = 0.90

    if include_scaffolding:
        vp = result.vanishing_point
        vp_mask = np.zeros((height, width), dtype=np.uint8)
        vp_point = (int(round(vp[0])), int(round(vp[1])))
        cv2.circle(vp_mask, vp_point, 6, 255, -1, cv2.LINE_AA)
        cv2.circle(vp_mask, vp_point, 12, 255, 2, cv2.LINE_AA)
        overlay[vp_mask > 0] = (255, 0, 255)
        alpha[vp_mask > 0] = 1.0

    # 中文标签与图例。
    if include_labels or include_legend:
        overlay, alpha = _annotate_regions(
            overlay,
            alpha,
            result,
            config,
            include_legend=include_legend,
            include_labels=include_labels,
            font_path=font_path,
        )
    return overlay, alpha


def _annotate_regions(
    overlay: np.ndarray,
    alpha: np.ndarray,
    result: LaneRegionResult,
    config: LaneRegionConfig,
    *,
    include_legend: bool,
    include_labels: bool,
    font_path: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = overlay.shape[:2]
    if Image is None:
        return overlay, alpha

    rgba = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)).convert("RGBA")
    alpha_image = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    layer = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    layer_alpha = Image.new("L", rgba.size, 0)
    draw = ImageDraw.Draw(layer)
    draw_alpha = ImageDraw.Draw(layer_alpha)

    def put_text(
        xy: tuple[int, int],
        text: str,
        size: int,
        color: tuple[int, int, int] = (255, 255, 255),
        anchor: str = "lt",
        box: bool = False,
        box_fill: tuple[int, int, int] = (20, 24, 32),
        box_alpha: int = 215,
    ) -> None:
        font = _font(size, font_path)
        if font is None:
            return
        if box:
            bbox = draw.textbbox(xy, text, font=font, anchor=anchor)
            padding = 6
            rectangle = (
                bbox[0] - padding,
                bbox[1] - padding,
                bbox[2] + padding,
                bbox[3] + padding,
            )
            draw.rounded_rectangle(rectangle, radius=6, fill=box_fill + (box_alpha,))
            draw_alpha.rounded_rectangle(rectangle, radius=6, fill=box_alpha)
        draw.text(xy, text, font=font, anchor=anchor, fill=color + (255,))
        draw_alpha.text(xy, text, font=font, anchor=anchor, fill=255)

    ui_scale = max(0.58, min(1.0, min(width / 1180.0, height / 660.0)))

    def _sc(px: float, minimum: int = 1) -> int:
        return max(minimum, int(round(px * ui_scale)))

    if include_legend:
        rows = [
            ("main_road", "主行车道"),
            ("left_main_road", "左幅行车道"),
            ("left_emergency_lane", "左幅应急车道"),
            ("right_main_road", "右幅行车道"),
            ("right_emergency_lane", "右幅应急车道"),
        ]
        active_rows = [
            (key, default_name)
            for key, default_name in rows
            if result.regions.get(key) is not None
        ]
        row_step = _sc(26, 15)
        top_pad = _sc(44, 26)
        bottom_pad = _sc(48, 28)
        legend_w = _sc(440, 250)
        legend_h = top_pad + len(active_rows) * row_step + bottom_pad
        margin_px = _sc(16, 8)
        legend_x, legend_y = max(4, width - margin_px - legend_w), margin_px
        rad = _sc(10, 6)
        draw.rounded_rectangle(
            (legend_x, legend_y, legend_x + legend_w, legend_y + legend_h),
            radius=rad,
            fill=(18, 22, 30, 225),
        )
        draw_alpha.rounded_rectangle(
            (legend_x, legend_y, legend_x + legend_w, legend_y + legend_h),
            radius=rad,
            fill=225,
        )
        pad_x = _sc(16, 10)
        put_text((legend_x + pad_x, legend_y + _sc(10, 6)), "车道区域检测结果", _sc(22, 13))
        row_y = legend_y + top_pad
        swatch_w = _sc(18, 11)
        swatch_h = _sc(16, 10)
        for key, default_name in active_rows:
            region = result.regions[key]
            color = _bgr_to_rgb(region.color_bgr)
            sy0 = row_y + _sc(2, 1)
            draw.rounded_rectangle(
                (legend_x + pad_x, sy0, legend_x + pad_x + swatch_w, sy0 + swatch_h),
                radius=max(2, _sc(3, 2)),
                fill=color + (255,),
            )
            draw_alpha.rounded_rectangle(
                (legend_x + pad_x, sy0, legend_x + pad_x + swatch_w, sy0 + swatch_h),
                radius=max(2, _sc(3, 2)),
                fill=255,
            )
            lane_text = f" · {region.lane_count} 车道" if region.lane_count else ""
            put_text(
                (legend_x + pad_x + swatch_w + _sc(10, 6), row_y),
                f"{default_name}{lane_text}   {region.effective_area_ratio * 100:.1f}% 有效",
                _sc(16, 10),
                color=(235, 238, 242),
            )
            row_y += row_step
        far = result.far_extension
        model_text = {
            "section": "远景截面跟踪",
            "hinge": "双 VP 铰接",
            "none": "无远景扩展",
        }.get(far.model, far.model)
        vp2_text = (
            f"VP2 ({far.vp2[0]:.0f}, {far.vp2[1]:.0f}) · " if far.vp2 is not None else ""
        )
        put_text(
            (legend_x + pad_x, legend_y + legend_h - _sc(42, 24)),
            f"{vp2_text}y_eff {result.y_top} · y_knee {far.y_knee} · y_far {max(0, far.y_far_top)}",
            _sc(11, 8),
            color=(170, 180, 195),
        )
        put_text(
            (legend_x + pad_x, legend_y + legend_h - _sc(22, 13)),
            f"面积 = y≥y_eff 的有效分母 · {model_text}",
            _sc(10, 8),
            color=(150, 160, 175),
        )

    if include_labels:
        placements = [
            ("main_road", 0.72, _sc(22, 13)),
            ("left_main_road", 0.72, _sc(22, 13)),
            ("right_main_road", 0.72, _sc(22, 13)),
            ("left_emergency_lane", 0.82, _sc(16, 10)),
            ("right_emergency_lane", 0.52, _sc(16, 10)),
        ]
        for key, ratio, size in placements:
            region = result.regions.get(key)
            if region is None:
                continue
            y = int(ratio * height)
            xs = np.flatnonzero(region.mask[y] > 0)
            if xs.size == 0:
                ys_valid = np.flatnonzero(region.mask.any(axis=1))
                if ys_valid.size == 0:
                    continue
                y = int(np.percentile(ys_valid, 65))
                xs = np.flatnonzero(region.mask[y] > 0)
                if xs.size == 0:
                    continue
            center_x = int((xs[0] + xs[-1]) / 2)
            if region.kind == "main_road":
                text = f"{region.name} · {region.lane_count} 车道"
            else:
                text = "应急车道"
            text_width = _text_width(text, size, font_path)
            x = max(8, min(width - text_width - 8, center_x - text_width // 2))
            put_text((x, y - size // 2), text, size, box=True, box_alpha=190)

    text_rgba = Image.alpha_composite(rgba, layer)
    combined_alpha = Image.fromarray(
        np.maximum(np.array(alpha_image), np.array(layer_alpha))
    )
    alpha_array = np.asarray(combined_alpha, dtype=np.float32) / 255.0
    bgr = cv2.cvtColor(np.array(text_rgba.convert("RGB")), cv2.COLOR_RGB2BGR)
    return bgr, alpha_array


def render_region_overlay(
    image: np.ndarray,
    result: LaneRegionResult,
    config: LaneRegionConfig | None = None,
    *,
    include_legend: bool = True,
    include_labels: bool = True,
    font_path: str | None = None,
) -> np.ndarray:
    """把四个区域、边界、消失点和图例叠加到一张图上。"""
    overlay, alpha = build_region_layer(
        image.shape[:2],
        result,
        config,
        include_legend=include_legend,
        include_labels=include_labels,
        font_path=font_path,
    )
    return _composite_layer(image, overlay, alpha)


def render_region_masks(result: LaneRegionResult) -> np.ndarray:
    """输出纯色区域掩码图，便于下游直接查看四区划分。"""
    height, width = result.image_shape
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for key in (
        "main_road",
        "left_main_road",
        "left_emergency_lane",
        "right_main_road",
        "right_emergency_lane",
    ):
        region = result.regions.get(key)
        if region is None:
            continue
        canvas[region.mask > 0] = region.color_bgr
        contour, _ = cv2.findContours(
            region.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contour, -1, (30, 30, 30), 2, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# 诊断面板
# ---------------------------------------------------------------------------


def _panel(
    image: np.ndarray,
    title: str,
    subtitle: str,
    size: tuple[int, int] = (900, 506),
    *,
    font_path: str | None = None,
) -> np.ndarray:
    width, height = size
    canvas = np.full((height + 58, width, 3), 255, dtype=np.uint8)
    header = np.full((58, width, 3), (38, 33, 30), dtype=np.uint8)  # BGR 深蓝灰
    canvas[:58] = header
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    canvas[58:] = resized
    specs = [
        {
            "text": title,
            "x": 16,
            "y": 8,
            "size": 23,
            "color": (255, 255, 255),
        },
        {
            "text": subtitle,
            "x": 16,
            "y": 36,
            "size": 13,
            "color": (185, 192, 205),
        },
    ]
    return _draw_texts(canvas, specs, font_path)


def _tophat_panel(image: np.ndarray, result: LaneRegionResult, font_path: str | None) -> np.ndarray:
    height, width = image.shape[:2]
    display = np.clip(result.enhancement.tophat.astype(np.float32) * 2.6, 0, 255).astype(np.uint8)
    panel = cv2.applyColorMap(display, cv2.COLORMAP_BONE)
    yellow = result.enhancement.yellow_mask > 0
    panel[yellow] = (0, 255, 255)
    for index, y in enumerate(result.enhancement.strip_bounds[1:-1], start=1):
        cv2.line(panel, (0, y), (width - 1, y), (0, 140, 255), 2, cv2.LINE_AA)
    specs = []
    labels = ["远带", "中带", "近带"]
    for index, label in enumerate(labels):
        y0 = result.enhancement.strip_bounds[index]
        y1 = result.enhancement.strip_bounds[index + 1]
        specs.append(
            {
                "text": f"{label} · 结构元宽 {result.config.tophat_kernels[index]}px",
                "x": width - 16,
                "y": max(y0 + 8, 20),
                "size": 19,
                "anchor": "rt",
                "color": (255, 255, 255),
                "box": (20, 24, 32),
                "box_alpha": 200,
            }
        )
    return _draw_texts(panel, specs, font_path)


def _road_mask_panel(image: np.ndarray, result: LaneRegionResult, font_path: str | None) -> np.ndarray:
    panel = image.copy()
    mask = result.road_mask.mask > 0
    green = np.zeros_like(panel)
    green[mask] = (80, 200, 80)
    panel = _composite_layer(panel, green, mask.astype(np.float32) * 0.32)
    contours, _ = cv2.findContours(
        result.road_mask.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(panel, contours, -1, (80, 255, 80), 2, cv2.LINE_AA)
    edge_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    for boundary in (result.boundaries["pavement_left"], result.boundaries["pavement_right"]):
        _draw_curve(
            edge_mask,
            boundary,
            result.y_top,
            image.shape[0],
            image.shape[1],
            255,
            2,
            dashed=True,
        )
    panel[edge_mask > 0] = (255, 255, 255)
    ref_y = result.road_mask.ref_row
    cv2.line(panel, (0, ref_y), (image.shape[1] - 1, ref_y), (255, 255, 0), 2, cv2.LINE_AA)
    runs = result.road_mask.runs_at_ref
    runs_text = " / ".join(str(r) for r in runs)
    specs = [
        {
            "text": f"参考行 y={ref_y}：区间 {runs_text}",
            "x": 16,
            "y": ref_y - 34,
            "size": 18,
            "color": (255, 255, 255),
            "box": (20, 24, 32),
            "box_alpha": 200,
        },
        {
            "text": "HSV 低饱和 + 低局部纹理 + 触底/触边连通域",
            "x": 16,
            "y": 16,
            "size": 17,
            "color": (255, 255, 255),
            "box": (20, 24, 32),
            "box_alpha": 190,
        },
    ]
    return _draw_texts(panel, specs, font_path)


def _markings_panel(image: np.ndarray, result: LaneRegionResult, font_path: str | None) -> np.ndarray:
    panel = image.copy()
    mask = result.markings.mask > 0
    red = np.zeros_like(panel)
    red[mask] = (40, 40, 255)
    panel = _composite_layer(panel, red, mask.astype(np.float32) * 0.85)
    for component in result.markings.components:
        color = (0, 255, 0) if component.area > 120 else (0, 200, 255)
        cv2.line(
            panel,
            tuple(np.round(component.p1).astype(int)),
            tuple(np.round(component.p2).astype(int)),
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.circle(
            panel,
            tuple(np.round(component.center).astype(int)),
            3,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )
    specs = [
        {
            "text": (
                f"保留 {len(result.markings.components)} 个连通域 · "
                f"长宽比 ≥ {result.config.marking_min_aspect:g} · "
                f"与垂直夹角 ≤ {result.config.marking_max_angle_from_vertical:g}°"
            ),
            "x": 16,
            "y": 16,
            "size": 17,
            "color": (255, 255, 255),
            "box": (20, 24, 32),
            "box_alpha": 200,
        },
    ]
    return _draw_texts(panel, specs, font_path)


def _vp_panel(image: np.ndarray, result: LaneRegionResult, font_path: str | None) -> np.ndarray:
    panel = image.copy()
    height, width = image.shape[:2]
    inliers = set(result.vp_result.inlier_indices)
    for index, segment in enumerate(result.vp_segments):
        if segment.source == "guardrail":
            color = (0, 160, 255)
            thickness = 1
        elif index in inliers:
            color = (0, 255, 0)
            thickness = 2
        else:
            color = (150, 150, 150)
            thickness = 1
        cv2.line(
            panel,
            tuple(np.round(segment.p1).astype(int)),
            tuple(np.round(segment.p2).astype(int)),
            color,
            thickness,
            cv2.LINE_AA,
        )
    vp = result.vanishing_point
    point = (int(round(vp[0])), int(round(vp[1])))
    cv2.circle(panel, point, 8, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(panel, point, 15, (255, 0, 255), 2, cv2.LINE_AA)
    ray_mask = np.zeros((height, width), dtype=np.uint8)
    far = result.far_extension
    for key in ("left_outer", "left_inner", "right_inner", "right_outer"):
        if key not in result.boundaries:
            continue
        x_top = far.extended_x(key, float(result.y_top), result.boundaries)
        if 0 <= x_top < width:
            _draw_dashed(
                ray_mask,
                np.asarray([(vp[0], vp[1]), (x_top, result.y_top)], np.float32),
                255,
                dash=10,
                gap=8,
                thickness=1,
            )
    panel[ray_mask > 0] = (255, 255, 0)

    if far.triggered and far.selected is not None:
        track_mask = np.zeros((height, width), dtype=np.uint8)
        for track in (
            far.selected.left_outer,
            far.selected.left_inner,
            far.selected.right_inner,
            far.selected.right_outer,
        ):
            if track is None:
                continue
            points = np.asarray(
                [(track.x_at(float(y)), float(y)) for y in range(track.y_min, track.y_max + 1)],
                np.float32,
            )
            if len(points) >= 2:
                _draw_dashed(track_mask, points, 255, dash=5, gap=4, thickness=2)
        panel[track_mask > 0] = (0, 165, 255)
    if far.vp2 is not None:
        vp2_point = (int(round(far.vp2[0])), int(round(far.vp2[1])))
        cv2.circle(panel, vp2_point, 6, (0, 165, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, vp2_point, 12, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(
            panel,
            "VP2",
            (vp2_point[0] + 8, vp2_point[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    specs = [
        {
            "text": (
                f"VP1=({vp[0]:.0f}, {vp[1]:.0f}) · "
                f"VP2=({far.vp2[0]:.0f}, {far.vp2[1]:.0f}) · "
                f"内点 {len(inliers)}/{len(result.vp_segments)}"
            )
            if far.vp2 is not None
            else f"主消失点 VP=({vp[0]:.0f}, {vp[1]:.0f}) · 内点 {len(inliers)}/{len(result.vp_segments)}",
            "x": 16,
            "y": max(54, min(height - 38, point[1] + 18)),
            "size": 18,
            "color": (255, 255, 255),
            "box": (20, 24, 32),
            "box_alpha": 210,
        },
        {
            "text": "绿：标线内点 · 橙：远景截面白线轨迹 · 浅蓝：中分带护栏",
            "x": 16,
            "y": 16,
            "size": 15,
            "color": (255, 255, 255),
            "box": (20, 24, 32),
            "box_alpha": 190,
        },
    ]
    return _draw_texts(panel, specs, font_path)


def render_polar_histogram(
    result: LaneRegionResult,
    size: tuple[int, int] = (1400, 520),
    *,
    font_path: str | None = None,
) -> np.ndarray:
    """极角辐射直方图（PIL 绘制，适合中文与精细排版）。"""
    width, height = size
    canvas = Image.new("RGB", (width, height), _CHART_SURFACE) if Image else None
    if Image is None:
        return np.full((height, width, 3), 255, np.uint8)
    draw = ImageDraw.Draw(canvas)

    centers, histogram, smoothed = polar_histogram_curve(
        result.markings.components, result.vanishing_point, result.config
    )
    peaks = [peak for peak in result.peaks if -80 <= peak.theta <= 85]
    if peaks:
        x_min = max(-80.0, min(peak.theta for peak in peaks) - 8.0)
        x_max = min(85.0, max(peak.theta for peak in peaks) + 8.0)
    else:
        x_min, x_max = -60.0, 70.0
    in_range = (centers >= x_min) & (centers <= x_max)
    raw_max = float(smoothed[in_range].max()) if in_range.any() else 1.0
    y_max = max(5.0, math.ceil(raw_max * 1.15 / 5.0) * 5.0)
    tick_step = 5.0 if y_max <= 25.0 else 10.0

    left, right, top, bottom = 74, 40, 118, 74
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x_of(theta: float) -> float:
        return left + (theta - x_min) / (x_max - x_min) * plot_w

    def y_of(weight: float) -> float:
        return top + plot_h - weight / y_max * plot_h

    title_font = _font(25, font_path)
    subtitle_font = _font(14, font_path)
    label_font = _font(15, font_path)
    axis_font = _font(16, font_path)
    small_font = _font(13, font_path)
    if title_font is None:
        return np.full((height, width, 3), 255, np.uint8)

    draw.text((left, 16), "极角辐射聚类（以消失点为极点）", font=title_font, fill=_CHART_TEXT)
    draw.text(
        (left, 48),
        "同一条实线/虚线的各段短白线极角一致 → 直方图上的一个尖峰 = 一条贯穿全图的车道边界射线。",
        font=subtitle_font,
        fill=_CHART_SECONDARY,
    )

    # 网格与坐标轴。
    tick_count = int(round(y_max / tick_step)) + 1
    for index in range(tick_count):
        weight = tick_step * index
        y = y_of(weight)
        draw.line((left, y, left + plot_w, y), fill=_CHART_GRID, width=1)
        draw.text((left - 10, y), f"{weight:.0f}", font=small_font, fill=_CHART_SECONDARY, anchor="rm")
    draw.line((left, top, left, top + plot_h), fill=(120, 120, 120), width=1)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill=(120, 120, 120), width=1)
    for theta in range(int(math.ceil(x_min / 10.0)) * 10, int(x_max) + 1, 10):
        x = x_of(float(theta))
        draw.line((x, top + plot_h, x, top + plot_h + 5), fill=(120, 120, 120), width=1)
        draw.text((x, top + plot_h + 9), f"{theta}°", font=small_font, fill=_CHART_SECONDARY, anchor="mt")
    draw.text(
        (left + plot_w / 2, height - 24),
        "极角 θ（°）",
        font=axis_font,
        fill=_CHART_TEXT,
        anchor="mm",
    )
    draw.text((left - 12, top - 8), "权重", font=label_font, fill=_CHART_TEXT, anchor="rb")

    # 面积与曲线。
    area_points = [(left, top + plot_h)]
    for theta, weight in zip(centers[in_range], smoothed[in_range]):
        area_points.append((x_of(float(theta)), y_of(float(weight))))
    area_points.append((left + plot_w, top + plot_h))
    draw.polygon(area_points, fill=(238, 240, 243))
    curve_points = [
        (x_of(float(theta)), y_of(float(weight)))
        for theta, weight in zip(centers[in_range], smoothed[in_range])
    ]
    draw.line(curve_points, fill=(95, 100, 108), width=2)

    # 峰标记：左幅蓝、右幅橙；实线实心、虚线/短块空心。
    # 注意：peak.weight 是支持连通域的权重和，画图应使用平滑曲线在该角度的值。
    peak_points: list[tuple[Any, float]] = []
    for peak in peaks:
        plot_weight = float(np.interp(peak.theta, centers, smoothed))
        peak_points.append((peak, plot_weight))
        x = x_of(peak.theta)
        y = y_of(plot_weight)
        color = _CHART_BLUE if peak.side == "left" else _CHART_ORANGE
        draw.line((x, y, x, top + plot_h), fill=(222, 225, 230), width=1)
        if peak.is_solid:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline=(255, 255, 255), width=2)
        else:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 255, 255), outline=color, width=2)

    # 只标注四条主边界，避免每个峰都堆文字。
    boundary_labels = []
    for key, label in (
        ("left_outer", "左外"),
        ("left_inner", "左内"),
        ("right_inner", "右内"),
        ("right_outer", "右外"),
    ):
        boundary = result.boundaries.get(key)
        if boundary is None:
            continue
        side = "left" if key.startswith("left") else "right"
        candidates = [item for item in peak_points if item[0].side == side]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda item: abs(item[0].theta - boundary.theta))
        boundary_labels.append((nearest[0], nearest[1], label))
    for peak, plot_weight, label in boundary_labels:
        x = x_of(peak.theta)
        y = y_of(plot_weight)
        color = _CHART_BLUE if peak.side == "left" else _CHART_ORANGE
        text = f"{label} {peak.theta:.1f}°"
        text_width = draw.textlength(text, font=small_font)
        text_height = 16
        if y + text_height + 16 > top + plot_h:
            text_y = y - text_height - 12
        else:
            text_y = y + 12
        if x + text_width + 18 <= left + plot_w:
            text_x = x + 8
            anchor = "lt"
            box = (text_x - 4, text_y - 2, text_x + text_width + 4, text_y + text_height)
        else:
            text_x = x - 8
            anchor = "rt"
            box = (text_x - text_width - 4, text_y - 2, text_x + 4, text_y + text_height)
        draw.rounded_rectangle(box, radius=3, fill=(255, 255, 255), outline=color, width=1)
        draw.text((text_x, text_y), text, font=small_font, fill=_CHART_TEXT, anchor=anchor)

    # 图例。
    legend_x = width - right - 330
    legend_y = 14
    draw.rounded_rectangle(
        (legend_x, legend_y, legend_x + 320, legend_y + 52),
        radius=6,
        fill=(250, 250, 250),
        outline=_CHART_GRID,
        width=1,
    )
    draw.ellipse((legend_x + 12, legend_y + 10, legend_x + 24, legend_y + 22), fill=_CHART_BLUE)
    draw.text((legend_x + 30, legend_y + 7), "左幅峰", font=small_font, fill=_CHART_TEXT)
    draw.ellipse((legend_x + 96, legend_y + 10, legend_x + 108, legend_y + 22), fill=_CHART_ORANGE)
    draw.text((legend_x + 114, legend_y + 7), "右幅峰", font=small_font, fill=_CHART_TEXT)
    draw.ellipse(
        (legend_x + 186, legend_y + 10, legend_x + 198, legend_y + 22),
        fill=_CHART_BLUE,
        outline=(255, 255, 255),
        width=2,
    )
    draw.text((legend_x + 204, legend_y + 7), "实线", font=small_font, fill=_CHART_TEXT)
    draw.ellipse(
        (legend_x + 250, legend_y + 10, legend_x + 262, legend_y + 22),
        fill=(255, 255, 255),
        outline=_CHART_BLUE,
        width=2,
    )
    draw.text((legend_x + 268, legend_y + 7), "虚线", font=small_font, fill=_CHART_TEXT)
    draw.text(
        (legend_x + 12, legend_y + 30),
        "实心/空心为第二编码，不依赖颜色单独传达含义",
        font=small_font,
        fill=_CHART_SECONDARY,
    )

    bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return bgr


def _far_panel(
    image: np.ndarray,
    result: LaneRegionResult,
    font_path: str | None,
) -> np.ndarray:
    """远景 ROI：遮挡带、干净带、截面白线、VP2 与三条动态锚线。"""
    far = result.far_extension
    vp = result.vanishing_point
    height, width = image.shape[:2]
    config = result.config
    x0 = max(0, int(round(vp[0] - config.far_roi_halfwidth_px)))
    x1 = min(width, int(round(vp[0] + config.far_roi_halfwidth_px)))
    y0 = max(0, int(round(vp[1] - config.far_roi_top_offset_px)))
    y1 = min(height, int(round(far.y_eff + config.far_roi_bottom_pad_px)))
    crop = image[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return image.copy()

    occluded_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    for start, end in far.occluded_ranges:
        ya = max(0, start - y0)
        yb = min(crop.shape[0], end - y0 + 1)
        if yb > ya:
            occluded_mask[ya:yb, :] = 255
    red_layer = np.zeros_like(crop)
    red_layer[:, :] = (0, 0, 180)
    crop = _composite_layer(crop, red_layer, occluded_mask.astype(np.float32) * 0.24)

    if far.far_band is not None:
        start, end = far.far_band
        cv2.rectangle(
            crop,
            (0, max(0, start - y0)),
            (crop.shape[1] - 1, min(crop.shape[0] - 1, end - y0)),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    selected_tracks = []
    if far.selected is not None:
        selected_tracks = [
            track
            for track in (
                far.selected.left_outer,
                far.selected.left_inner,
                far.selected.right_inner,
                far.selected.right_outer,
            )
            if track is not None
        ]
    for track in far.tracks:
        points = np.asarray(
            [(track.x_at(float(y)) - x0, float(y - y0)) for y in range(track.y_min, track.y_max + 1)],
            np.float32,
        )
        if len(points) < 2:
            continue
        is_selected = any(track == selected for selected in selected_tracks)
        color = (0, 255, 0) if is_selected else (170, 170, 170)
        cv2.polylines(crop, [np.round(points).astype(np.int32)], False, color, 2, cv2.LINE_AA)

    if far.vp2 is not None:
        vp2 = (int(round(far.vp2[0] - x0)), int(round(far.vp2[1] - y0)))
        if 0 <= vp2[0] < crop.shape[1] and 0 <= vp2[1] < crop.shape[0]:
            cv2.circle(crop, vp2, 5, (0, 165, 255), -1, cv2.LINE_AA)
            cv2.circle(crop, vp2, 11, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.putText(
                crop,
                "VP2",
                (vp2[0] + 7, vp2[1] + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 165, 255),
                1,
                cv2.LINE_AA,
            )

    for anchor_y, color, label in (
        (far.y_far_top, (255, 0, 255), "y_far_top"),
        (far.y_knee, (255, 255, 0), "y_knee"),
    ):
        ya = int(anchor_y - y0)
        if 0 <= ya < crop.shape[0]:
            cv2.line(crop, (0, ya), (crop.shape[1] - 1, ya), color, 1, cv2.LINE_AA)
            cv2.putText(
                crop,
                f"{label}={int(anchor_y)}",
                (4, max(12, ya - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    # 把超宽 ROI 等比放进 16:9 面板，避免拉伸。
    panel_h, panel_w = 506, 900
    canvas = np.full((panel_h, panel_w, 3), (22, 26, 32), dtype=np.uint8)
    scale = min(panel_w / crop.shape[1], (panel_h - 54) / crop.shape[0])
    resized = cv2.resize(
        crop,
        (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    top = 42 + (panel_h - 54 - resized.shape[0]) // 2
    left = (panel_w - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized

    band_text = (
        f"远景干净带 y={far.far_band[0]}~{far.far_band[1]}"
        if far.far_band is not None
        else "未找到远景干净带"
    )
    specs = [
        {
            "text": f"{band_text} · 红色=龙门架/天桥遮挡带 · 绿框=参与截面拟合",
            "x": 12,
            "y": 8,
            "size": 14,
            "color": (235, 238, 242),
        },
        {
            "text": (
                f"VP2 ({far.vp2[0]:.0f}, {far.vp2[1]:.0f}) · 模型 {far.model} · "
                f"外白线 4 条 · y_eff={int(round(far.y_eff))} / y_knee={far.y_knee}"
            )
            if far.vp2 is not None
            else f"模型 {far.model} · y_eff={int(round(far.y_eff))}",
            "x": 12,
            "y": panel_h - 24,
            "size": 13,
            "color": (170, 180, 195),
        },
    ]
    return _draw_texts(canvas, specs, font_path)


def build_diagnostic_sheet(
    image: np.ndarray,
    result: LaneRegionResult,
    *,
    font_path: str | None = None,
) -> np.ndarray:
    """生成 2×4 的诊断大图：掩码/顶帽/连通域/线段/直方图/远景/最终/纯色掩码。"""
    final_overlay = render_region_overlay(image, result, font_path=font_path)
    far = result.far_extension
    panels = [
        _panel(
            _road_mask_panel(image, result, font_path),
            "① 原始去车图 + 路基面掩码",
            "先圈铺装路面：低饱和、低纹理、触底/触边连通域；屏蔽天空、绿化带与远山",
            font_path=font_path,
        ),
        _panel(
            _tophat_panel(image, result, font_path),
            "② 分带顶帽 + 黄线补检",
            "近/中/远三带分别用 31/17/9px 水平结构元；黄色 Lab b + HSV 掩码并集",
            font_path=font_path,
        ),
        _panel(
            _markings_panel(image, result, font_path),
            "③ 标线连通域几何过滤",
            "剔除小噪点、长宽比 <3 的宽块、与垂直夹角 >75° 的横向块",
            font_path=font_path,
        ),
        _panel(
            _vp_panel(image, result, font_path),
            "④ 线段提取 + RANSAC 消失点",
            "LSD / 概率霍夫 / 连通域主轴 + 护栏纵向边缘，角度与线距双判据投票",
            font_path=font_path,
        ),
        _panel(
            render_polar_histogram(result, font_path=font_path),
            "⑤ 极角辐射聚类",
            "以 VP 为极点；一个峰对应一条边界射线，无需断线拼接即可串联虚线",
            font_path=font_path,
        ),
        _panel(
            _far_panel(image, result, font_path),
            "⑥ 远景动态路宽 + 截面铰接",
            "由主路宽反推 y_eff；远景干净带白线决定远端边界；龙门架段在近/远边界间过渡",
            font_path=font_path,
        ),
        _panel(
            final_overlay,
            "⑦ 四区域多边形（最终成果）",
            f"y_eff={result.y_top} · y_knee={far.y_knee} · y_far_top={far.y_far_top}；"
            "近端铺满画面，远端补到跨线桥",
            font_path=font_path,
        ),
        _panel(
            render_region_masks(result),
            "⑧ 四区纯色掩码",
            "下游可直接按掩码/JSON 多边形统计；拥堵分母用 y≥y_eff 的有效面积",
            font_path=font_path,
        ),
    ]
    panel_h, panel_w = panels[0].shape[:2]
    row_count = (len(panels) + 1) // 2
    sheet = np.full((panel_h * row_count + 24, panel_w * 2 + 16, 3), 255, dtype=np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, 2)
        y = row * (panel_h + 8)
        x = column * (panel_w + 8)
        sheet[y : y + panel_h, x : x + panel_w] = panel
        cv2.rectangle(
            sheet,
            (x, y),
            (x + panel_w - 1, y + panel_h - 1),
            (210, 214, 220),
            1,
            cv2.LINE_AA,
        )
    return sheet


def render_vp_overlay(
    image: np.ndarray,
    result: LaneRegionResult,
    *,
    font_path: str | None = None,
) -> np.ndarray:
    """输出线段 + RANSAC 消失点的全尺寸调试图。"""
    return _vp_panel(image, result, font_path)


__all__ = [
    "build_diagnostic_sheet",
    "build_region_layer",
    "render_polar_histogram",
    "render_region_masks",
    "render_region_overlay",
    "render_vp_overlay",
]
