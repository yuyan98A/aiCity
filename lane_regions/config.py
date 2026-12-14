"""车道区域检测参数。

所有阈值集中在这里，便于按不同相机、光照和路面材质调整。
参数默认值针对高位固定监控、白/灰沥青、白实线/白虚线高速场景；
黄线由 HSV + Lab b 双通道补检，不依赖单一颜色阈值。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LaneRegionConfig:
    """五步法参数。

    坐标约定：图像左上角为原点，x 向右，y 向下；消失点位于道路远端、
    画面下方车道的上方，因此 ``y_top > y_vp``。
    """

    # ---------- 第 1 步：按透视分带的顶帽增强 ----------
    # 近、中、远三个水平带的分界，按画面高度比例给出。
    strip_splits: tuple[float, float, float, float] = (0.28, 0.46, 0.67, 1.0)
    # 由远到近的水平结构元素宽度：远窄、近宽，覆盖 15~25px 的近景线宽。
    tophat_kernels: tuple[int, int, int] = (9, 17, 31)
    # 顶帽灰度阈值：局部亮于两侧沥青超过该值即视为标线候选。
    tophat_threshold: int = 25
    # 黄线补检：HSV 黄色区间 + Lab b 通道下限，两者同时满足才保留。
    yellow_hue_min: int = 15
    yellow_hue_max: int = 40
    yellow_s_min: int = 70
    yellow_v_min: int = 70
    yellow_lab_b_min: int = 150

    # ---------- 第 2 步：双层连通域 ----------
    # 路基面：低饱和、中等明度、低局部纹理、灰度高（R≈B）。
    road_s_max: int = 50
    road_v_min: int = 45
    road_v_max: int = 190
    road_texture_max: float = 14.0
    road_texture_window: int = 9
    road_rb_max: int = 24
    road_y_min_ratio: float = 0.15
    road_adaptive_refine: bool = True
    allow_single_carriageway: bool = True
    road_min_area: int = 200
    road_min_area_ratio: float = 0.002
    road_close_kernel: int = 41
    road_open_kernel: int = 9
    road_fill_min_area_ratio: float = 0.005

    # 标线连通域几何过滤：剔除噪点、宽块和近水平块。
    marking_min_area: int = 30
    marking_min_length: float = 12.0
    marking_min_aspect: float = 3.0
    marking_max_angle_from_vertical: float = 75.0

    # ---------- 第 3 步：线段提取与消失点 ----------
    segment_min_length: float = 18.0
    segment_max_angle_from_vertical: float = 75.0
    segment_mark_support_min: float = 0.35
    hough_threshold: int = 25
    hough_min_line_length: int = 20
    hough_max_line_gap: int = 20
    vp_angle_tolerance_deg: float = 8.0
    vp_line_distance_px: float = 4.0
    vp_ransac_iterations: int = 4000
    vp_refine_iterations: int = 4
    vp_x_margin_ratio: float = 0.6
    vp_y_min_ratio: float = -1.2
    vp_y_max_ratio: float = 0.7
    # 中央隔离带护栏边缘：用临时消失点划出中分带楔形后补采。
    use_guardrail_segments: bool = True
    guardrail_min_length: float = 30.0
    guardrail_angle_margin_deg: float = 3.0

    # ---------- 第 4 步：极角辐射聚类 ----------
    polar_bin_deg: float = 0.25
    polar_peak_min_ratio: float = 0.05
    polar_peak_min_weight: float = 1.0
    polar_peak_merge_deg: float = 2.0
    polar_peak_window_deg: float = 1.5
    ref_row_ratio: float = 0.75
    peak_assign_tolerance_px: float = 40.0
    min_boundary_separation_ratio: float = 0.08
    solid_occupancy_min: float = 0.60
    dashed_occupancy_min: float = 0.15
    occupancy_sample_step: int = 3
    occupancy_halfwidth: int = 2
    # 远端缓弯修正：远带质心相对直线的偏差超过该值才启用二次曲线。
    far_deviation_px: float = 6.0
    far_fit_min_points: int = 4
    boundary_curve_follow_px: float = 20.0

    # ---------- 第 5 步：多边形封口 ----------
    # y_top 不再写死：由主行车道宽度反推 y_eff；y_knee = y_eff + knee_offset。
    reference_width: int = 1280
    effective_main_width_px: float = 40.0
    knee_offset_px: int = 8
    # 兼容旧配置：y_eff 计算失败时才回退到固定比例。
    top_margin_ratio: float = 0.12
    min_top_margin_px: int = 20
    max_top_margin_ratio: float = 0.35
    polygon_simplify_px: float = 1.2

    # ---------- 远景动态路宽 + 铰接折线 ----------
    far_extension_enabled: bool = True
    far_roi_halfwidth_px: int = 210
    far_roi_top_offset_px: int = 60
    far_roi_bottom_pad_px: int = 16
    far_scale: float = 3.0
    far_tophat_kernel_3x: int = 9
    far_tophat_threshold: int = 25
    far_band_min_length: int = 8
    far_min_track_length: int = 8
    far_median_track_min_length: int = 10
    far_track_gap_rows: int = 4
    far_max_track_width_1x_px: float = 6.0
    far_row_gradient_ratio_max: float = 1.8
    far_bright_fraction_max: float = 0.35
    far_clean_bright_fraction_max: float = 0.12
    far_occlusion_dilate_px: int = 2
    far_width_shrink_min_ratio: float = 0.25
    far_width_shrink_max_ratio: float = 1.15
    far_curve_hermite_blend: bool = True
    far_median_gap_min_px: float = 12.0
    far_median_gap_max_px: float = 60.0
    far_median_search_min_px: float = 470.0
    far_median_search_max_px: float = 610.0
    far_left_outer_min_px: float = 50.0
    far_left_outer_max_px: float = 120.0
    far_left_outer_target_px: float = 70.0
    far_right_outer_min_px: float = 70.0
    far_right_outer_max_px: float = 150.0
    far_right_outer_target_px: float = 110.0
    far_min_main_width_px: float = 12.0
    far_min_total_width_px: float = 30.0
    far_max_main_width_px: float = 180.0
    far_asphalt_s_max: int = 60
    far_asphalt_v_min: int = 40
    far_asphalt_v_max: int = 195
    far_asphalt_rb_max: int = 28
    far_asphalt_min_ratio: float = 0.12
    far_asphalt_corridor_halfwidth_px: int = 180
    far_vp2_min_inliers: int = 8
    far_vp2_angle_tolerance_deg: float = 8.0
    far_vp2_line_distance_px: float = 3.0
    far_vp2_ransac_iterations: int = 2000
    far_vp2_x_margin_px: int = 100
    far_vp2_y_min_offset_px: int = 25
    far_vp2_y_max_offset_px: int = 120
    far_model_preference: str = "auto"  # auto / section / hinge

    # ---------- 渲染 ----------
    overlay_alpha: float = 0.28
    label_font_size: int = 22

    def to_dict(self) -> dict[str, Any]:
        """转为可 JSON 序列化的字典。"""
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        """写入 JSON 配置文件。"""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LaneRegionConfig":
        """从字典创建配置，只接受已知字段并做基本类型转换。"""
        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知配置项：{', '.join(sorted(unknown))}")

        normalized = dict(data)
        for tuple_field in ("strip_splits", "tophat_kernels"):
            if tuple_field in normalized:
                normalized[tuple_field] = tuple(normalized[tuple_field])

        config = cls(**normalized)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> "LaneRegionConfig":
        """从 JSON 文件加载配置。"""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"配置文件不存在：{source}")
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"配置文件不是合法 JSON：{source}（{exc}）") from exc
        if not isinstance(data, dict):
            raise ValueError(f"配置文件顶层必须是对象：{source}")
        return cls.from_dict(data)

    def with_overrides(self, **overrides: Any) -> "LaneRegionConfig":
        """返回替换了部分字段的新配置。"""
        config = replace(self, **{k: v for k, v in overrides.items() if v is not None})
        config.validate()
        return config

    def validate(self) -> None:
        """检查参数范围，尽早暴露配置错误。"""
        splits = self.strip_splits
        if len(splits) != 4 or not all(0 <= value <= 1 for value in splits):
            raise ValueError("strip_splits 必须是 4 个 0~1 的比例且递增")
        if not all(a < b for a, b in zip(splits[:-1], splits[1:])):
            raise ValueError("strip_splits 必须严格递增")
        if len(self.tophat_kernels) != 3 or not all(k >= 3 and k % 2 == 1 for k in self.tophat_kernels):
            raise ValueError("tophat_kernels 必须是 3 个不小于 3 的奇数")
        if not all(a <= b for a, b in zip(self.tophat_kernels[:-1], self.tophat_kernels[1:])):
            raise ValueError("tophat_kernels 必须由远到近递增（远窄近宽）")
        if not 0 < self.overlay_alpha <= 1:
            raise ValueError("overlay_alpha 必须在 (0, 1] 内")
        if not 0 <= self.top_margin_ratio <= self.max_top_margin_ratio:
            raise ValueError("top_margin_ratio 必须在 [0, max_top_margin_ratio] 内")
        if not 0 < self.ref_row_ratio < 1:
            raise ValueError("ref_row_ratio 必须在 (0, 1) 内")
        if not 0 <= self.solid_occupancy_min <= 1 or not 0 <= self.dashed_occupancy_min <= 1:
            raise ValueError("占空比阈值必须在 [0, 1] 内")
        if not 0 <= self.road_y_min_ratio < 1:
            raise ValueError("road_y_min_ratio 必须在 [0, 1) 内")
        if self.road_v_min >= self.road_v_max:
            raise ValueError("road_v_min 必须小于 road_v_max")
        if self.marking_min_aspect < 1:
            raise ValueError("marking_min_aspect 必须不小于 1")
        if not 0 < self.marking_max_angle_from_vertical <= 90:
            raise ValueError("marking_max_angle_from_vertical 必须在 (0, 90] 内")
        if self.vp_ransac_iterations < 1:
            raise ValueError("vp_ransac_iterations 必须大于 0")
        if self.vp_angle_tolerance_deg <= 0:
            raise ValueError("vp_angle_tolerance_deg 必须大于 0")
        if not (-3.0 <= self.vp_y_min_ratio < self.vp_y_max_ratio <= 1.0):
            raise ValueError("vp_y_min_ratio / vp_y_max_ratio 范围非法")
        if self.effective_main_width_px <= 0:
            raise ValueError("effective_main_width_px 必须大于 0")
        if self.reference_width < 160:
            raise ValueError("reference_width 必须不小于 160")
        if self.knee_offset_px < 0:
            raise ValueError("knee_offset_px 不能为负")
        if self.far_scale < 1:
            raise ValueError("far_scale 必须不小于 1")
        if self.far_tophat_kernel_3x < 3 or self.far_tophat_kernel_3x % 2 == 0:
            raise ValueError("far_tophat_kernel_3x 必须是不小于 3 的奇数")
        if self.far_model_preference not in {"auto", "section", "hinge"}:
            raise ValueError("far_model_preference 必须是 auto / section / hinge")
        if self.far_band_min_length < 3 or self.far_min_track_length < 3:
            raise ValueError("远景干净带和轨迹的最小长度必须不小于 3")
        if not 0 < self.far_width_shrink_min_ratio < self.far_width_shrink_max_ratio:
            raise ValueError("far_width_shrink_min_ratio 必须大于 0 且小于 max_ratio")
        if not 0 <= self.far_clean_bright_fraction_max <= 1:
            raise ValueError("far_clean_bright_fraction_max 必须在 [0,1] 内")
        if not 0 <= self.far_asphalt_min_ratio <= 1:
            raise ValueError("far_asphalt_min_ratio 必须在 [0,1] 内")
        if self.far_median_gap_min_px >= self.far_median_gap_max_px:
            raise ValueError("far_median_gap_min_px 必须小于 far_median_gap_max_px")
        if self.far_left_outer_min_px >= self.far_left_outer_max_px:
            raise ValueError("far_left_outer_min_px 必须小于 far_left_outer_max_px")
        if self.far_right_outer_min_px >= self.far_right_outer_max_px:
            raise ValueError("far_right_outer_min_px 必须小于 far_right_outer_max_px")
        if self.far_vp2_min_inliers < 3 or self.far_vp2_ransac_iterations < 1:
            raise ValueError("far_vp2 内点下限至少 3，迭代次数至少 1")


DEFAULT_CONFIG = LaneRegionConfig()


__all__ = ["DEFAULT_CONFIG", "LaneRegionConfig"]
