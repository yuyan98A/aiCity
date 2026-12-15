"""Stage 1 天气/画质门控与雾天去雾增强模块。

在固定视角高速监控冷启动标定之前，对采样帧/去车图做快速画质体检：
- 识别极端夜间黑屏与强车灯眩光过曝场景，触发门控拒识（避免在无有效标线时乱划线，
  工程上应回退到缓存的白天标定模板或切换纯车流轨迹冷启动）；
- 识别大雾/低对比度场景，触发快速引导滤波暗通道去雾（DCP）+ Lab 轻度局部对比度增强，
  恢复标线、护栏与植被之间的清晰度与色彩差异。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class WeatherQualityConfig:
    """画质门控与雾天增强参数。"""

    # 画质统计评估分辨率（保持 16:9，兼顾速度与梯度稳定性）
    analysis_width: int = 480
    analysis_height: int = 270
    # 忽略画面顶部天空/OSD 比例
    roi_top_ratio: float = 0.20

    # 极端暗光/夜间门控
    dark_pixel_v_max: int = 45
    low_light_mean_v_min: float = 35.0
    low_light_dark_ratio_max: float = 0.65
    low_light_dynamic_range_min: float = 60.0

    # 夜间/逆光强眩光门控（如 5_dusk 夜间大灯白晕）
    glare_v_min: int = 240
    glare_s_max: int = 35
    glare_ratio_reject: float = 0.035
    glare_laplacian_min: float = 18.0
    glare_non_glare_median_min: float = 80.0

    # 雾天/低对比度检测门控
    fog_score_threshold: float = 0.35
    fog_contrast_std_max: float = 26.5
    fog_dc_ratio_min: float = 0.72
    fog_laplacian_max: float = 32.0

    # 去雾与增强强度
    dehaze_omega: float = 0.72
    dehaze_t_min: float = 0.25
    dehaze_patch_size: int = 15
    dehaze_guided_radius: int = 24
    dehaze_guided_eps: float = 1e-3
    clahe_clip_limit: float = 1.8
    clahe_grid_size: tuple[int, int] = (8, 8)
    dehaze_blend: float = 0.80


DEFAULT_WEATHER_CONFIG = WeatherQualityConfig()


@dataclass(frozen=True)
class QualityReport:
    """画面天气与质量评估结论。"""

    status: str
    """状态：ok / foggy / glare_reject / low_light_reject。"""

    should_reject: bool
    """是否建议拒绝在线视觉重标定（回退历史白天模板或轨迹模式）。"""

    needs_dehaze: bool
    """是否建议执行去雾对比度增强。"""

    mean_v: float
    dark_ratio: float
    glare_ratio: float
    non_glare_median_v: float
    contrast_std: float
    dynamic_range: float
    dark_channel_median: float
    dark_channel_ratio: float
    laplacian_std: float
    fog_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, float):
                data[key] = round(value, 4)
        return data


def _guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """基于盒式滤波的快速灰度引导滤波（float32，输入范围 0~1）。"""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def assess_image_quality(
    image: np.ndarray,
    config: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG,
) -> QualityReport:
    """评估单帧或去车图的亮度、眩光、雾度与清晰度。"""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("assess_image_quality 需要 (H, W, 3) uint8 BGR 图像")

    small = cv2.resize(
        image,
        (config.analysis_width, config.analysis_height),
        interpolation=cv2.INTER_AREA,
    )
    y0 = int(round(config.roi_top_ratio * small.shape[0]))
    roi_bgr = small[y0:, :]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    v = roi_hsv[:, :, 2]
    s = roi_hsv[:, :, 1]

    mean_v = float(v.mean())
    dark_ratio = float((v < config.dark_pixel_v_max).mean())
    glare_mask = (v >= config.glare_v_min) & (s <= config.glare_s_max)
    glare_ratio = float(glare_mask.mean())
    if np.any(~glare_mask):
        non_glare_median_v = float(np.median(v[~glare_mask]))
    else:
        non_glare_median_v = 255.0

    contrast_std = float(roi_gray.std())
    dynamic_range = float(np.percentile(roi_gray, 95) - np.percentile(roi_gray, 5))

    min_ch = np.min(roi_bgr, axis=2)
    dc = cv2.erode(min_ch, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    dc_med = float(np.median(dc))
    dc_ratio = dc_med / max(mean_v, 1.0)

    lap_std = float(cv2.Laplacian(roi_gray, cv2.CV_32F).std())
    # 综合雾度分：暗通道占比高 + 对比度低 → 雾度高（范围 0~1）
    fog_score = float(
        np.clip(dc_ratio * (1.0 - min(contrast_std, 50.0) / 50.0), 0.0, 1.0)
    )

    # 1) 极端夜间/低照度门控
    if mean_v < config.low_light_mean_v_min or (
        dark_ratio >= config.low_light_dark_ratio_max
        and dynamic_range < config.low_light_dynamic_range_min
    ):
        return QualityReport(
            status="low_light_reject",
            should_reject=True,
            needs_dehaze=False,
            mean_v=mean_v,
            dark_ratio=dark_ratio,
            glare_ratio=glare_ratio,
            non_glare_median_v=non_glare_median_v,
            contrast_std=contrast_std,
            dynamic_range=dynamic_range,
            dark_channel_median=dc_med,
            dark_channel_ratio=dc_ratio,
            laplacian_std=lap_std,
            fog_score=fog_score,
            reason=(
                f"极端暗光/夜间场景（meanV={mean_v:.1f}, dark={dark_ratio*100:.1f}%），"
                "建议复用白天缓存标定或改用轨迹冷启动"
            ),
        )

    # 2) 强车灯眩光/大面积过曝且画面缺乏清晰细节
    if glare_ratio >= config.glare_ratio_reject and (
        lap_std < config.glare_laplacian_min
        or non_glare_median_v < config.glare_non_glare_median_min
    ):
        return QualityReport(
            status="glare_reject",
            should_reject=True,
            needs_dehaze=False,
            mean_v=mean_v,
            dark_ratio=dark_ratio,
            glare_ratio=glare_ratio,
            non_glare_median_v=non_glare_median_v,
            contrast_std=contrast_std,
            dynamic_range=dynamic_range,
            dark_channel_median=dc_med,
            dark_channel_ratio=dc_ratio,
            laplacian_std=lap_std,
            fog_score=fog_score,
            reason=(
                f"强眩光/夜间大灯过曝（glare={glare_ratio*100:.1f}%, "
                f"lapStd={lap_std:.1f}, nonGlareMed={non_glare_median_v:.1f}），"
                "建议复用白天缓存标定"
            ),
        )

    # 3) 雾天/低对比度检测
    is_foggy = fog_score >= config.fog_score_threshold or (
        contrast_std <= config.fog_contrast_std_max
        and dc_ratio >= config.fog_dc_ratio_min
        and lap_std <= config.fog_laplacian_max
    )
    if is_foggy:
        return QualityReport(
            status="foggy",
            should_reject=False,
            needs_dehaze=True,
            mean_v=mean_v,
            dark_ratio=dark_ratio,
            glare_ratio=glare_ratio,
            non_glare_median_v=non_glare_median_v,
            contrast_std=contrast_std,
            dynamic_range=dynamic_range,
            dark_channel_median=dc_med,
            dark_channel_ratio=dc_ratio,
            laplacian_std=lap_std,
            fog_score=fog_score,
            reason=(
                f"雾天/低对比度场景（fogScore={fog_score:.2f}, std={contrast_std:.1f}, "
                f"dcRatio={dc_ratio:.2f}），自动启用快速暗通道去雾与对比度增强"
            ),
        )

    return QualityReport(
        status="ok",
        should_reject=False,
        needs_dehaze=False,
        mean_v=mean_v,
        dark_ratio=dark_ratio,
        glare_ratio=glare_ratio,
        non_glare_median_v=non_glare_median_v,
        contrast_std=contrast_std,
        dynamic_range=dynamic_range,
        dark_channel_median=dc_med,
        dark_channel_ratio=dc_ratio,
        laplacian_std=lap_std,
        fog_score=fog_score,
        reason="画质正常，适合直接执行 Stage 1 冷启动标定",
    )


def dehaze_image(
    image: np.ndarray,
    config: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG,
) -> np.ndarray:
    """快速引导滤波暗通道去雾（DCP）+ Lab 轻度 CLAHE，提升雾天标线与路面对比度。"""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("dehaze_image 需要 (H, W, 3) uint8 BGR 图像")

    height, width = image.shape[:2]
    # 在约 1/2 分辨率下计算透射率与引导滤波，1080p 耗时 < 50ms
    work_w = min(width, 640)
    work_h = max(64, int(round(height * work_w / float(width))))
    small = cv2.resize(image, (work_w, work_h), interpolation=cv2.INTER_AREA)
    small_f = small.astype(np.float32) / 255.0

    # 1) 暗通道与大气光 A（取最亮前 0.2% 暗通道像素对应的最大亮度）
    patch = max(5, int(round(config.dehaze_patch_size * work_w / 640.0)))
    if patch % 2 == 0:
        patch += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(np.min(small_f, axis=2), kernel)

    num_pixels = dark.size
    top_k = max(1, int(round(num_pixels * 0.002)))
    flat_dark = dark.reshape(-1)
    top_indices = np.argpartition(flat_dark, -top_k)[-top_k:]
    flat_img = small_f.reshape(-1, 3)
    # 防止大气光过暗或过曝
    atmosphere = np.clip(np.percentile(flat_img[top_indices], 90, axis=0), 0.45, 0.96).astype(
        np.float32
    )

    # 2) 初始透射率 + 灰度引导滤波细化
    norm_small = small_f / np.maximum(atmosphere[None, None, :], 1e-4)
    dark_norm = cv2.erode(np.min(norm_small, axis=2), kernel)
    t_raw = np.clip(1.0 - config.dehaze_omega * dark_norm, config.dehaze_t_min, 1.0)
    guide = cv2.cvtColor(small_f, cv2.COLOR_BGR2GRAY)
    t_refined = _guided_filter_gray(
        guide,
        t_raw.astype(np.float32),
        radius=max(6, int(round(config.dehaze_guided_radius * work_w / 640.0))),
        eps=config.dehaze_guided_eps,
    )
    t_refined = np.clip(t_refined, config.dehaze_t_min, 1.0)
    t_full = cv2.resize(t_refined, (width, height), interpolation=cv2.INTER_LINEAR)[:, :, None]

    # 3) 恢复无雾图并与原图温和融合，防止暗区噪点放大
    img_f = image.astype(np.float32) / 255.0
    recovered = (img_f - atmosphere[None, None, :]) / t_full + atmosphere[None, None, :]
    recovered = np.clip(recovered, 0.0, 1.0)
    blended = np.clip(
        config.dehaze_blend * recovered + (1.0 - config.dehaze_blend) * img_f,
        0.0,
        1.0,
    )
    dehazed_u8 = np.round(blended * 255.0).astype(np.uint8)

    # 4) Lab 通道轻度 CLAHE，突出雾中白/黄标线边缘
    lab = cv2.cvtColor(dehazed_u8, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=config.clahe_grid_size,
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare_image_with_quality_gate(
    image: np.ndarray,
    config: WeatherQualityConfig = DEFAULT_WEATHER_CONFIG,
    *,
    force_dehaze: bool = False,
) -> tuple[np.ndarray, QualityReport]:
    """执行画质门控，并在判定为雾天（或强制开启）时返回去雾增强图。"""
    report = assess_image_quality(image, config)
    if force_dehaze or (report.needs_dehaze and not report.should_reject):
        return dehaze_image(image, config), report
    return image, report


__all__ = [
    "DEFAULT_WEATHER_CONFIG",
    "QualityReport",
    "WeatherQualityConfig",
    "assess_image_quality",
    "dehaze_image",
    "prepare_image_with_quality_gate",
]
