"""生成去车全程预览：窗口扫描缩略图 + 原始/中值并排视频。

用法（在项目根目录执行）：

    python scripts/full_video_preview.py "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
        --window 4 --interval 0.5 --step 3 `
        --out-dir "_temp\vehicle-removal-preview"

输出：

- ``contact_sheet.jpg``：全程滑动窗口的去车结果缩略图；
- ``comparison.mp4``：左原始帧、右时域中值，覆盖整段视频。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 允许直接运行 scripts/ 下的脚本：把项目根目录加入导入路径。
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vehicle_removal import (  # noqa: E402
    DEFAULT_DURATION_S,
    DEFAULT_FRAME_STEP,
    read_sampled_frames,
    save_image,
    temporal_median,
)


@dataclass(frozen=True)
class PreviewSample:
    """一个滑动窗口的去车结果。"""

    center_s: float
    window_start_s: float
    window_end_s: float
    median: np.ndarray


def _video_info(video_path: Path) -> tuple[float, int, float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"无法打开视频：{video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()
    if fps <= 0 or total_frames <= 0:
        raise ValueError(f"视频信息异常：fps={fps}, frames={total_frames}")
    return fps, total_frames, total_frames / fps


def _window_start(center_s: float, window_s: float, duration_s: float) -> float:
    """以 center 为中心的窗口起点，夹到视频范围内。"""
    if window_s >= duration_s:
        return 0.0
    return max(0.0, min(center_s - window_s / 2.0, duration_s - window_s))


def _iter_centers(interval_s: float, duration_s: float) -> list[float]:
    if interval_s <= 0:
        raise ValueError("interval 必须大于 0")
    centers: list[float] = []
    value = 0.0
    while value <= duration_s + 1e-9:
        centers.append(min(value, duration_s))
        value += interval_s
    if not centers or centers[-1] < duration_s - 1e-9:
        centers.append(duration_s)
    return centers


def build_samples(
    video_path: Path,
    *,
    window_s: float,
    interval_s: float,
    frame_step: int,
) -> tuple[list[PreviewSample], float]:
    """按中心时刻生成滑动窗口中值结果，返回窗口结果和视频时长。"""
    if window_s <= 0:
        raise ValueError("window 必须大于 0")
    _, _, duration_s = _video_info(video_path)
    window_s = min(window_s, duration_s)
    centers = _iter_centers(interval_s, duration_s)
    samples: list[PreviewSample] = []

    for index, center_s in enumerate(centers, start=1):
        start_s = _window_start(center_s, window_s, duration_s)
        end_s = min(start_s + window_s, duration_s)
        frames, _ = read_sampled_frames(
            video_path,
            start_time_s=start_s,
            duration_s=window_s,
            frame_step=frame_step,
        )
        samples.append(
            PreviewSample(
                center_s=center_s,
                window_start_s=start_s,
                window_end_s=end_s,
                median=temporal_median(frames),
            )
        )
        print(f"\r扫描窗口 {index}/{len(centers)}：{start_s:.2f}~{end_s:.2f}s", end="")
    print()
    return samples, duration_s


def make_contact_sheet(
    samples: list[PreviewSample],
    *,
    contact_interval_s: float,
    interval_s: float,
    columns: int,
    thumb_width: int,
    output_path: Path,
) -> Path:
    """把滑动窗口结果拼成一张全程缩略图。"""
    if not samples:
        raise ValueError("没有可用的中值结果")
    if columns < 1:
        raise ValueError("columns 必须大于等于 1")
    if contact_interval_s <= 0:
        raise ValueError("contact-interval 必须大于 0")

    stride = max(1, int(round(contact_interval_s / interval_s)))
    selected: list[PreviewSample] = []
    seen_starts: set[float] = set()
    for sample in samples[::stride]:
        key = round(sample.window_start_s, 3)
        if key in seen_starts:
            continue
        seen_starts.add(key)
        selected.append(sample)
    if not selected:
        selected = samples[:1]

    height, width = selected[0].median.shape[:2]
    thumb_height = max(1, int(round(thumb_width * height / width)))
    gap = 6
    rows_needed = (len(selected) + columns - 1) // columns
    sheet = np.full(
        (
            rows_needed * thumb_height + (rows_needed - 1) * gap,
            columns * thumb_width + (columns - 1) * gap,
            3,
        ),
        30,
        dtype=np.uint8,
    )

    for index, sample in enumerate(selected):
        row, column = divmod(index, columns)
        thumbnail = cv2.resize(
            sample.median,
            (thumb_width, thumb_height),
            interpolation=cv2.INTER_AREA,
        )
        label = f"{sample.window_start_s:.1f}-{sample.window_end_s:.1f}s"
        cv2.putText(
            thumbnail,
            label,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        y0 = row * (thumb_height + gap)
        x0 = column * (thumb_width + gap)
        sheet[y0 : y0 + thumb_height, x0 : x0 + thumb_width] = thumbnail

    return save_image(output_path, sheet)


def _open_writer(output_path: Path, fps: float, size: tuple[int, int]):
    """在 ASCII 临时目录创建 VideoWriter，随后再移动到目标路径。"""
    temp_dir = Path(tempfile.mkdtemp(prefix="vehicle_removal_preview_"))
    attempts = ((".mp4", "mp4v"), (".avi", "MJPG"))
    for suffix, codec in attempts:
        temp_path = temp_dir / f"comparison_{uuid.uuid4().hex}{suffix}"
        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            size,
        )
        if writer.isOpened():
            final_path = output_path.with_suffix(suffix)
            return writer, temp_path, final_path
        writer.release()
    shutil.rmtree(temp_dir, ignore_errors=True)
    raise OSError("无法创建视频写入器，请检查 OpenCV 的 mp4v/MJPG 编解码器")


def _compose_frame(
    original: np.ndarray,
    median: np.ndarray,
    *,
    time_s: float,
    window_s: float,
    window_start_s: float,
    window_end_s: float,
    side_width: int,
) -> np.ndarray:
    height, width = original.shape[:2]
    side_height = max(1, int(round(side_width * height / width)))
    left = cv2.resize(original, (side_width, side_height), interpolation=cv2.INTER_AREA)
    right = cv2.resize(median, (side_width, side_height), interpolation=cv2.INTER_AREA)

    header_height = 36
    canvas = np.zeros((side_height + header_height, side_width * 2, 3), dtype=np.uint8)
    canvas[header_height:, :side_width] = left
    canvas[header_height:, side_width:] = right
    cv2.line(
        canvas,
        (side_width, header_height),
        (side_width, side_height + header_height),
        (255, 255, 255),
        2,
    )
    cv2.putText(
        canvas,
        f"ORIGINAL  t={time_s:.1f}s",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{window_s:g}s MEDIAN  [{window_start_s:.1f}, {window_end_s:.1f}]s",
        (side_width + 12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def make_comparison_video(
    video_path: Path,
    samples: list[PreviewSample],
    *,
    fps: float,
    duration_s: float,
    interval_s: float,
    side_width: int,
    output_path: Path,
) -> Path:
    """生成左原始、右中值的全程并排视频。"""
    if not samples:
        raise ValueError("没有可用的中值结果")
    if fps <= 0:
        raise ValueError("fps 必须大于 0")
    if side_width < 64:
        raise ValueError("side-width 不能小于 64")

    first = samples[0].median
    height, width = first.shape[:2]
    side_height = max(1, int(round(side_width * height / width)))

    source_fps, total_source_frames, _ = _video_info(video_path)
    writer, temp_path, final_path = _open_writer(
        output_path,
        fps,
        (side_width * 2, side_height + 36),
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        writer.release()
        shutil.rmtree(temp_path.parent, ignore_errors=True)
        raise OSError(f"无法打开视频：{video_path}")

    output_frames = max(1, int(round(duration_s * fps)))
    written_frames = 0
    last_original: np.ndarray | None = None
    try:
        for index in range(output_frames):
            time_s = min(index / fps, duration_s)
            source_index = min(int(round(time_s * source_fps)), total_source_frames - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(source_index))
            ok, original = capture.read()
            if not ok:
                if last_original is None:
                    break
                original = last_original
            else:
                last_original = original

            sample_index = min(len(samples) - 1, int(round(time_s / interval_s)))
            sample = samples[sample_index]
            writer.write(
                _compose_frame(
                    original,
                    sample.median,
                    time_s=time_s,
                    window_s=round(sample.window_end_s - sample.window_start_s, 3),
                    window_start_s=sample.window_start_s,
                    window_end_s=sample.window_end_s,
                    side_width=side_width,
                )
            )
            written_frames += 1
            if index % max(1, output_frames // 10) == 0:
                print(f"\r生成对比视频 {index + 1}/{output_frames}", end="")
    finally:
        capture.release()
        writer.release()

    if written_frames == 0:
        shutil.rmtree(temp_path.parent, ignore_errors=True)
        raise OSError("未能写入任何视频帧")

    print()
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if final_path.exists():
        final_path.unlink()
    shutil.move(str(temp_path), str(final_path))
    shutil.rmtree(temp_path.parent, ignore_errors=True)
    return final_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="生成去车全程预览：窗口缩略图与原始/中值并排视频。",
    )
    parser.add_argument("video", type=Path, help="输入视频路径")
    parser.add_argument(
        "--window",
        type=float,
        default=DEFAULT_DURATION_S,
        help=f"滑动窗口时长（秒），默认 {DEFAULT_DURATION_S:g}",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="中值结果更新间隔（秒），默认 0.5",
    )
    parser.add_argument(
        "--contact-interval",
        type=float,
        default=1.0,
        help="缩略图取样间隔（秒），默认 1.0",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_FRAME_STEP,
        help=f"抽帧间隔，默认 {DEFAULT_FRAME_STEP}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("_temp/vehicle-removal-preview"),
        help="输出目录，默认 _temp/vehicle-removal-preview",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="并排视频帧率，默认 10",
    )
    parser.add_argument(
        "--side-width",
        type=int,
        default=800,
        help="并排视频单侧宽度（像素），默认 800",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=5,
        help="缩略图列数，默认 5",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path: Path = args.video
    if not video_path.is_file():
        print(f"错误：视频文件不存在：{video_path}", file=sys.stderr)
        return 2

    try:
        samples, duration_s = build_samples(
            video_path,
            window_s=args.window,
            interval_s=args.interval,
            frame_step=args.step,
        )
        output_dir: Path = args.out_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        sheet_path = make_contact_sheet(
            samples,
            contact_interval_s=args.contact_interval,
            interval_s=args.interval,
            columns=args.columns,
            thumb_width=320,
            output_path=output_dir / "contact_sheet.jpg",
        )
        video_out = make_comparison_video(
            video_path,
            samples,
            fps=args.fps,
            duration_s=duration_s,
            interval_s=args.interval,
            side_width=args.side_width,
            output_path=output_dir / "comparison.mp4",
        )
    except (OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(f"全程缩略图：{sheet_path.resolve()}")
    print(f"对比视频：{video_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
