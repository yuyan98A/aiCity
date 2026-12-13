"""命令行入口：python -m vehicle_removal。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .temporal_median import (
    DEFAULT_DURATION_S,
    DEFAULT_FRAME_STEP,
    remove_vehicles,
    save_image,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vehicle_removal",
        description=(
            "固定视角帧时域中值去车：从 3~4 秒视频窗口（可低时延到 2 秒）中"
            "擦除运动车辆，输出一张纯净路面静态图。"
        ),
    )
    parser.add_argument("video", type=Path, help="输入视频路径")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出图片路径（默认 outputs/<视频名>_clean_road_s<起始秒>.png）",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="采样起始时间，单位秒，默认 0",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help=f"采样窗口时长，单位秒，推荐 3~4，默认 {DEFAULT_DURATION_S:g}",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_FRAME_STEP,
        help=f"抽帧间隔，每 step 帧取 1 帧，默认 {DEFAULT_FRAME_STEP}",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="开启帧间平移对齐（仅在相机有轻微抖动时使用）",
    )
    parser.add_argument(
        "--max-memory-mb",
        type=float,
        default=512.0,
        help="中值计算分块内存上限，单位 MB，默认 512",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _default_output_path(video_path: Path, start_time_s: float) -> Path:
    tag = f"s{start_time_s:g}".replace(".", "p")
    return Path("outputs") / f"{video_path.stem}_clean_road_{tag}.png"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    video_path: Path = args.video
    if not video_path.is_file():
        print(f"错误：视频文件不存在：{video_path}", file=sys.stderr)
        return 2

    try:
        result = remove_vehicles(
            video_path,
            start_time_s=args.start,
            duration_s=args.duration,
            frame_step=args.step,
            align=args.align,
            max_working_memory_mb=args.max_memory_mb,
        )
    except (OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    output_path = args.output or _default_output_path(video_path, args.start)
    try:
        saved_path = save_image(output_path, result.image)
    except (OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    info = result.sampling
    height, width = result.image.shape[:2]
    total_text = str(info.total_frames) if info.total_frames > 0 else "未知"
    if info.frame_indices:
        index_text = f"{info.frame_indices[0]}~{info.frame_indices[-1]}"
    else:
        index_text = "无"

    print(f"视频：{video_path}（{width}×{height}，{info.fps:.2f} fps，{total_text} 帧）")
    print(
        f"采样：帧 {index_text}，每 {info.frame_step} 帧取 1 帧，"
        f"共 {info.frame_count} 帧；窗口 {info.window_span_s:.2f}s，"
        f"首末帧间隔 {info.sampled_span_s:.2f}s"
    )
    print(f"对齐：{'开启' if result.aligned else '关闭'}")
    print(f"运动像素占比：{result.motion_ratio:.1%}")
    print(f"耗时：{result.elapsed_s:.2f}s")
    print(f"输出：{saved_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
