"""命令行入口：python -m lane_regions。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULT_CONFIG, LaneRegionConfig
from .detection import LaneRegionError
from .pipeline import run_pipeline
from .stage1 import Stage1Config, run_stage1_pipeline
from vehicle_removal import DEFAULT_DURATION_S, DEFAULT_FRAME_STEP


def _parse_floats(text: str, expected: int, name: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if len(values) != expected:
        raise argparse.ArgumentTypeError(f"{name} 需要 {expected} 个逗号分隔的数")
    return values


def _parse_ints(text: str, expected: int, name: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    if len(values) != expected:
        raise argparse.ArgumentTypeError(f"{name} 需要 {expected} 个逗号分隔的整数")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lane_regions",
        description=(
            "高速固定视角车道区域检测（五步法）：分带顶帽 → 双层连通域 → "
            "RANSAC 消失点 → 极角聚类 → 多边形封口。输出四区域叠加图、"
            "诊断图、JSON 和演示视频。"
        ),
    )
    parser.add_argument("video", type=Path, help="输入视频路径")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认 outputs/lane_regions/<视频名>）",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON 参数文件；未指定的字段用默认值",
    )
    parser.add_argument(
        "--clean-mode",
        choices=("full", "window", "image"),
        default="full",
        help="去车图来源：full=全片段中值，window=指定窗口，image=外部图片（默认 full）",
    )
    parser.add_argument(
        "--clean-image",
        type=Path,
        default=None,
        help="clean-mode=image 时使用的干净路面图",
    )
    parser.add_argument("--start", type=float, default=0.0, help="window 模式起始秒")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help=f"window 模式窗口时长（秒），默认 {DEFAULT_DURATION_S:g}",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_FRAME_STEP,
        help=f"各去车模式的抽帧间隔，默认 {DEFAULT_FRAME_STEP}",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="只出静态图和 JSON，不渲染演示视频",
    )
    parser.add_argument(
        "--max-video-frames",
        type=int,
        default=None,
        help="演示视频最多写入帧数（调试用）",
    )
    parser.add_argument("--font", type=Path, default=None, help="中文字体路径")
    parser.add_argument(
        "--top-margin-ratio",
        type=float,
        default=None,
        help=f"旧版固定 y_top 回退比例（仅在动态路宽失败时用），默认 {DEFAULT_CONFIG.top_margin_ratio}",
    )
    parser.add_argument(
        "--effective-width",
        type=float,
        default=None,
        help=f"双车道有效路宽锚点（像素），默认 {DEFAULT_CONFIG.effective_main_width_px:g}",
    )
    parser.add_argument(
        "--far-model",
        choices=("auto", "section", "hinge"),
        default=None,
        help="远景模型：auto/section（截面跟踪）/hinge（双 VP 铰接）",
    )
    parser.add_argument(
        "--no-far",
        action="store_true",
        help="关闭远景扩展，只输出 y_eff 平顶四区域",
    )
    parser.add_argument(
        "--vp-tolerance",
        type=float,
        default=None,
        help=f"消失点内点角度容差（度），默认 {DEFAULT_CONFIG.vp_angle_tolerance_deg}",
    )
    parser.add_argument(
        "--solid-occupancy",
        type=float,
        default=None,
        help=f"实线峰占空比阈值，默认 {DEFAULT_CONFIG.solid_occupancy_min}",
    )
    parser.add_argument(
        "--tophat-threshold",
        type=int,
        default=None,
        help=f"顶帽灰度阈值，默认 {DEFAULT_CONFIG.tophat_threshold}",
    )
    parser.add_argument(
        "--strip-splits",
        type=lambda text: _parse_floats(text, 4, "strip-splits"),
        default=None,
        help="三个水平带的分界比例，如 0.28,0.46,0.67,1.0",
    )
    parser.add_argument(
        "--kernel-widths",
        type=lambda text: _parse_ints(text, 3, "kernel-widths"),
        default=None,
        help="远/中/近水平结构元宽度，如 9,17,31",
    )
    parser.add_argument(
        "--mode",
        choices=("classic", "stage1"),
        default="classic",
        help="检测模式：classic=传统五步法，stage1=画质门控+YOLO掩码去车+SegFormer+逐行B-Spline（默认 classic）",
    )
    parser.add_argument(
        "--seg-variant",
        choices=("b2_quantized", "b0", "b0_quantized"),
        default="b2_quantized",
        help="stage1 模式使用的 SegFormer ONNX 变体（默认 b2_quantized）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=16,
        help="stage1 模式掩码去车最大采样推理帧数（默认 16）",
    )
    parser.add_argument(
        "--force-dehaze",
        action="store_true",
        help="stage1 模式强制开启雾天去雾增强",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video: Path = args.video
    if not video.is_file():
        print(f"错误：视频文件不存在：{video}", file=sys.stderr)
        return 2

    try:
        config = LaneRegionConfig.from_json(args.config) if args.config else DEFAULT_CONFIG
        config = config.with_overrides(
            top_margin_ratio=args.top_margin_ratio,
            effective_main_width_px=args.effective_width,
            far_model_preference=args.far_model,
            far_extension_enabled=False if args.no_far else None,
            vp_angle_tolerance_deg=args.vp_tolerance,
            solid_occupancy_min=args.solid_occupancy,
            tophat_threshold=args.tophat_threshold,
            strip_splits=args.strip_splits,
            tophat_kernels=args.kernel_widths,
        )
    except (OSError, ValueError) as exc:
        print(f"错误：参数配置失败：{exc}", file=sys.stderr)
        return 2

    output_dir = args.output_dir or Path("outputs") / "lane_regions" / video.stem
    if args.mode == "stage1":
        stage1_cfg = Stage1Config(
            duration_s=args.duration,
            frame_step=max(args.step, 1),
            max_frames=args.max_frames,
            segformer_variant=args.seg_variant,
            force_dehaze=args.force_dehaze,
        )
        try:
            s1_out = run_stage1_pipeline(
                video,
                output_dir,
                start_time_s=args.start,
                config=stage1_cfg,
                font_path=str(args.font) if args.font else None,
            )
        except (OSError, ValueError, FileNotFoundError, ImportError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2
        res = s1_out.result
        print()
        print(f"[Stage 1] 状态：{res.status} | region_version={res.region_version} | 天气：{res.quality.status}")
        print(f"耗时：{res.timing_s}")
        if res.status == "ready":
            total_eff = 0.0
            for reg in res.regions.values():
                total_eff += reg.effective_area_ratio
                lc = f"，{reg.lane_count} 车道" if reg.lane_count else ""
                print(
                    f"  {reg.name:<8s} 全 {reg.area_ratio * 100:5.1f}% / 有效 {reg.effective_area_ratio * 100:5.1f}%  "
                    f"顶宽 {reg.top_width_px:6.1f}px / 底宽 {reg.bottom_width_px:6.1f}px{lc}"
                )
            print(f"  区域合计（{len(res.regions)} 区）：有效 {total_eff * 100:.1f}% 画面")
        else:
            print(f"门控说明：{res.quality.reason}")
        print(f"输出目录：{s1_out.output_dir.resolve()}")
        return 0

    try:
        output = run_pipeline(
            video,
            output_dir,
            config=config,
            clean_mode=args.clean_mode,
            clean_image_path=args.clean_image,
            start_time_s=args.start,
            duration_s=args.duration,
            frame_step=args.step,
            make_video=not args.no_video,
            max_video_frames=args.max_video_frames,
            font_path=str(args.font) if args.font else None,
        )
    except (LaneRegionError, OSError, ValueError, FileNotFoundError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    result = output.result
    far = result.far_extension
    print()
    print(f"消失点 VP1：({result.vanishing_point[0]:.1f}, {result.vanishing_point[1]:.1f})")
    if far.vp2 is not None:
        print(f"远景消失点 VP2：({far.vp2[0]:.1f}, {far.vp2[1]:.1f})")
    print(
        f"动态路宽线 y_eff：{far.y_eff:.1f}"
        f"（主行车道宽 ≥ {config.effective_main_width_px:g}px）"
    )
    print(f"直道—坡道铰接 y_knee：{far.y_knee}")
    print(f"远景封顶 y_far_top：{far.y_far_top} · 模型：{far.model}")
    print("区域（全区域 / 拥堵有效分母，y≥y_eff）：")
    total_area = 0.0
    total_effective = 0.0
    ordered_keys = [
        key
        for key in (
            "main_road",
            "left_main_road",
            "left_emergency_lane",
            "right_main_road",
            "right_emergency_lane",
        )
        if key in result.regions
    ]
    for key in ordered_keys:
        region = result.regions[key]
        total_area += region.area_ratio
        total_effective += region.effective_area_ratio
        lane_text = f"，{region.lane_count} 车道" if region.lane_count else ""
        print(
            f"  {region.name:<8s} 全 {region.area_ratio * 100:5.1f}% / "
            f"有效 {region.effective_area_ratio * 100:5.1f}%  "
            f"顶宽 {region.top_width_px:6.1f}px / 有效宽 {region.effective_width_px:6.1f}px  "
            f"底宽 {region.bottom_width_px:6.1f}px{lane_text}"
        )
    print(f"  区域合计（{len(ordered_keys)} 区）：全 {total_area * 100:.1f}% / 有效 {total_effective * 100:.1f}% 画面")
    print("  拥堵分级建议用“有效”面积作分母；全区域面积用于覆盖/可视化。")
    print()
    print(f"输出目录：{output.output_dir.resolve()}")
    print(f"  去车图：{output.clean_image_path.name}")
    print(f"  区域叠加：{output.overlay_image_path.name}")
    print(f"  区域掩码：{output.region_masks_path.name}")
    print(f"  八面板诊断：{output.diagnostics_path.name}")
    print(f"  极角直方图：{output.histogram_path.name}")
    print(f"  线段/消失点：{output.segments_vp_path.name}")
    print(f"  区域 JSON：{output.regions_json_path.name}")
    print(f"  参数 JSON：{output.config_json_path.name}")
    if output.demo_video_path:
        print(f"  演示视频：{output.demo_video_path.name}")
        print(f"  演示帧：{output.demo_frames_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
