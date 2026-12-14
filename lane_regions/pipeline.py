"""端到端流水线：去车 → 五步检测 → 图片/JSON/演示视频。

检测只做一次，得到固定的四区域多边形；演示视频把同一组多边形叠加到
原始帧上，既能看到区域，也能看到车辆与区域的关系。
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vehicle_removal import (
    DEFAULT_DURATION_S,
    DEFAULT_FRAME_STEP,
    align_frames,
    estimate_jitter_px,
    remove_vehicles,
    save_image,
    temporal_median,
)

from .config import DEFAULT_CONFIG, LaneRegionConfig
from .detection import LaneRegionResult, detect_lane_regions, result_to_dict
from .visualization import (
    build_diagnostic_sheet,
    build_region_layer,
    render_polar_histogram,
    render_region_masks,
    render_region_overlay,
    render_vp_overlay,
)


@dataclass(frozen=True)
class CleanImageResult:
    """一张用于静态标定的去车图。"""

    image: np.ndarray
    source: str
    fps: float
    total_frames: int
    sampled_frames: int
    elapsed_s: float

    @property
    def summary(self) -> str:
        return (
            f"{self.source}（{self.image.shape[1]}×{self.image.shape[0]}，"
            f"{self.fps:.2f} fps，采样 {self.sampled_frames}/{self.total_frames} 帧，"
            f"{self.elapsed_s:.2f}s）"
        )


@dataclass(frozen=True)
class PipelineOutput:
    """流水线产物路径与检测结果。"""

    output_dir: Path
    clean_image_path: Path
    overlay_image_path: Path
    region_masks_path: Path
    diagnostics_path: Path
    histogram_path: Path
    segments_vp_path: Path
    regions_json_path: Path
    config_json_path: Path
    demo_video_path: Path | None
    demo_frames_path: Path | None
    result: LaneRegionResult
    clean: CleanImageResult


def _video_metadata(video_path: str | Path) -> tuple[float, int, int, int]:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"视频文件不存在：{path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"无法打开视频：{path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    return fps, total, width, height


def build_clean_image_full(
    video_path: str | Path,
    *,
    frame_step: int = 10,
    max_samples: int = 80,
    max_working_memory_mb: float = 512.0,
    align: bool | str = "auto",
) -> CleanImageResult:
    """对整段视频抽帧做时域中值，得到无车的静态路面图。

    固定视角下，每个像素在整段视频里大部分时间被路面覆盖，中值即可
    把所有运动车辆擦除；若检测到镜头抖动/漂移，则自动执行抗车流特征稳像后再取中值，
    避免画面重影模糊。
    """
    started = time.perf_counter()
    path = Path(video_path)
    fps, total, width, height = _video_metadata(path)
    if int(frame_step) < 1:
        raise ValueError("frame_step 必须是大于等于 1 的整数")
    max_samples = max(3, int(max_samples))
    if total > 0:
        effective_step = max(int(frame_step), int(math.ceil(total / max(1, max_samples))))
    else:
        effective_step = max(1, int(frame_step))
    # 大分辨率下限制采样帧数，避免时域中值把整段帧栈撑满内存。
    max_bytes = 800 * 1024 * 1024
    bytes_per_frame = max(1, width * height * 3)
    max_samples = min(max_samples, max(8, int(max_bytes / bytes_per_frame)))
    if total > 0:
        effective_step = max(effective_step, int(math.ceil(total / max(1, max_samples))))

    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % effective_step == 0:
            frames.append(frame)
        index += 1
    capture.release()

    if len(frames) < 3:
        raise ValueError(f"全片段只采到 {len(frames)} 帧，无法做时域中值")

    align_note = ""
    if align == "auto":
        jitter = estimate_jitter_px(frames)
        if jitter >= 0.70:
            frames = align_frames(frames)
            align_note = f"，自动稳像（抖动 {jitter:.1f}px）"
    elif align:
        frames = align_frames(frames)
        align_note = "，已稳像"

    image = temporal_median(frames, max_working_memory_mb=max_working_memory_mb)
    return CleanImageResult(
        image=image,
        source=f"全片段中值（每 {effective_step} 帧取 1 帧{align_note}）",
        fps=fps,
        total_frames=total,
        sampled_frames=len(frames),
        elapsed_s=time.perf_counter() - started,
    )


def build_clean_image_window(
    video_path: str | Path,
    *,
    start_time_s: float,
    duration_s: float,
    frame_step: int = 3,
    align: bool | str = "auto",
) -> CleanImageResult:
    """用指定时间窗口做时域中值；适合低时延或只关心某一片段。"""
    if duration_s < 1.0 or duration_s > 6.0:
        warnings.warn(
            "推荐去车窗口 3~4 秒；窗口过短容易留下慢速大车残影",
            RuntimeWarning,
            stacklevel=2,
        )
    result = remove_vehicles(
        video_path,
        start_time_s=start_time_s,
        duration_s=duration_s,
        frame_step=frame_step,
        align=align,
    )
    align_note = "，自动稳像" if result.aligned else ""
    return CleanImageResult(
        image=result.image,
        source=f"窗口 {start_time_s:g}s~{start_time_s + duration_s:g}s 中值{align_note}",
        fps=result.sampling.fps,
        total_frames=result.sampling.total_frames,
        sampled_frames=result.sampling.frame_count,
        elapsed_s=result.elapsed_s,
    )


def _save_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _timestamp_label(frame: np.ndarray, text: str) -> np.ndarray:
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = width - text_width - 16
    y = 30
    cv2.rectangle(
        frame,
        (x - 8, y - text_height - 8),
        (x + text_width + 8, y + baseline + 4),
        (20, 24, 32),
        -1,
    )
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def render_demo_video(
    video_path: str | Path,
    result: LaneRegionResult,
    output_path: str | Path,
    *,
    max_frames: int | None = None,
    font_path: str | None = None,
) -> Path:
    """把固定区域多边形叠加到原始视频，输出可播放的 MP4。"""
    path = Path(video_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    overlay, alpha = build_region_layer(
        result.image_shape,
        result,
        result.config,
        font_path=font_path,
    )
    alpha_3 = np.clip(alpha, 0.0, 1.0)[:, :, None]

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"无法打开视频：{path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (height, width) != result.image_shape:
        capture.release()
        raise ValueError(
            f"视频尺寸 {width}×{height} 与检测图 {result.image_shape[1]}×"
            f"{result.image_shape[0]} 不一致"
        )

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"无法创建视频写入器：{output}")

    written = 0
    total = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_frames is not None and written >= max_frames:
                break
            blended = np.clip(
                frame.astype(np.float32) * (1.0 - alpha_3)
                + overlay.astype(np.float32) * alpha_3,
                0,
                255,
            ).astype(np.uint8)
            _timestamp_label(
                blended,
                f"t={written / fps:5.2f}s  frame={written:04d}"
                + ("  [区域固定标定]" if written == 0 else ""),
            )
            writer.write(blended)
            written += 1
            if written % 100 == 0:
                print(f"  演示视频：已写入 {written}/{total if total > 0 else '?'} 帧")
    finally:
        capture.release()
        writer.release()

    if written == 0:
        raise OSError(f"演示视频没有写入任何帧：{output}")
    return output


def render_demo_frames(
    video_path: str | Path,
    result: LaneRegionResult,
    output_path: str | Path,
    *,
    times_s: tuple[float, ...] = (0.5, 5.0, 10.0, 15.0, 20.0),
    font_path: str | None = None,
) -> Path:
    """抽取若干原始帧叠加区域，拼成一张对比图。"""
    path = Path(video_path)
    output = Path(output_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"无法打开视频：{path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    overlay, alpha = build_region_layer(
        result.image_shape, result, result.config, font_path=font_path
    )
    alpha_3 = np.clip(alpha, 0.0, 1.0)[:, :, None]
    thumbnails: list[np.ndarray] = []
    try:
        for time_s in times_s:
            frame_index = min(max(0, int(round(time_s * fps))), max(0, total - 1))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            blended = np.clip(
                frame.astype(np.float32) * (1.0 - alpha_3)
                + overlay.astype(np.float32) * alpha_3,
                0,
                255,
            ).astype(np.uint8)
            thumbnail = cv2.resize(blended, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumbnail, (8, 8), (150, 40), (20, 24, 32), -1)
            cv2.putText(
                thumbnail,
                f"t={time_s:g}s",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            thumbnails.append(thumbnail)
    finally:
        capture.release()

    if not thumbnails:
        raise OSError("没有读取到任何演示帧")
    while len(thumbnails) % 2:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    rows = [
        cv2.hconcat(thumbnails[index : index + 2])
        for index in range(0, len(thumbnails), 2)
    ]
    sheet = cv2.vconcat(rows)
    save_image(output, sheet)
    return output


def run_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    config: LaneRegionConfig = DEFAULT_CONFIG,
    clean_mode: str = "full",
    clean_image_path: str | Path | None = None,
    start_time_s: float = 0.0,
    duration_s: float = DEFAULT_DURATION_S,
    frame_step: int = DEFAULT_FRAME_STEP,
    make_video: bool = True,
    max_video_frames: int | None = None,
    font_path: str | None = None,
) -> PipelineOutput:
    """执行完整流水线并返回所有产物路径。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"视频文件不存在：{video}")

    if clean_mode == "image":
        if clean_image_path is None:
            raise ValueError("clean_mode=image 时必须提供 clean_image_path")
        image_path = Path(clean_image_path)
        image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"无法读取去车图：{image_path}")
        fps, total, width, height = _video_metadata(video)
        if (height, width) != image.shape[:2]:
            raise ValueError(
                f"去车图尺寸 {image.shape[1]}×{image.shape[0]} 与视频 {width}×{height} 不一致"
            )
        clean = CleanImageResult(
            image=image,
            source=f"外部去车图 {image_path}",
            fps=fps,
            total_frames=total,
            sampled_frames=1,
            elapsed_s=0.0,
        )
    elif clean_mode == "full":
        clean = build_clean_image_full(video, frame_step=max(frame_step, 10))
    elif clean_mode == "window":
        clean = build_clean_image_window(
            video,
            start_time_s=start_time_s,
            duration_s=duration_s,
            frame_step=frame_step,
        )
    else:
        raise ValueError(f"未知 clean_mode：{clean_mode!r}，可选 full/window/image")

    print(f"去车图：{clean.summary}")
    detection_started = time.perf_counter()
    result = detect_lane_regions(clean.image, config)
    detection_elapsed = time.perf_counter() - detection_started
    print(
        f"检测：{detection_elapsed:.2f}s，VP1={result.vanishing_point}，"
        f"y_eff={result.y_top}，y_far={result.far_extension.y_far_top}，"
        f"远景模型={result.far_extension.model}"
    )

    clean_path = save_image(output / "clean_road.png", clean.image)
    overlay_path = save_image(
        output / "regions_overlay.png",
        render_region_overlay(clean.image, result, font_path=font_path),
    )
    masks_path = save_image(
        output / "regions_masks.png", render_region_masks(result)
    )
    diagnostics_path = save_image(
        output / "diagnostics_steps.jpg",
        build_diagnostic_sheet(clean.image, result, font_path=font_path),
    )
    histogram_path = save_image(
        output / "polar_histogram.png",
        render_polar_histogram(result, font_path=font_path),
    )
    segments_vp_path = save_image(
        output / "segments_vp.jpg",
        render_vp_overlay(clean.image, result, font_path=font_path),
    )

    regions_data = result_to_dict(
        result,
        video=str(video),
        clean_image=str(clean_path),
    )
    regions_data["detection_elapsed_s"] = round(detection_elapsed, 3)
    regions_data["clean_source"] = clean.source
    regions_json_path = _save_json(output / "regions.json", regions_data)
    config_json_path = config.to_json(output / "config_resolved.json")

    demo_video_path: Path | None = None
    demo_frames_path: Path | None = None
    if make_video:
        print("渲染演示视频 ...")
        demo_video_path = render_demo_video(
            video,
            result,
            output / "demo_overlay.mp4",
            max_frames=max_video_frames,
            font_path=font_path,
        )
        demo_frames_path = render_demo_frames(
            video,
            result,
            output / "demo_frames.jpg",
            times_s=(0.5, 5.0, 10.0, 15.0, 20.0),
            font_path=font_path,
        )

    return PipelineOutput(
        output_dir=output,
        clean_image_path=clean_path,
        overlay_image_path=overlay_path,
        region_masks_path=masks_path,
        diagnostics_path=diagnostics_path,
        histogram_path=histogram_path,
        segments_vp_path=segments_vp_path,
        regions_json_path=regions_json_path,
        config_json_path=config_json_path,
        demo_video_path=demo_video_path,
        demo_frames_path=demo_frames_path,
        result=result,
        clean=clean,
    )


__all__ = [
    "CleanImageResult",
    "PipelineOutput",
    "build_clean_image_full",
    "build_clean_image_window",
    "render_demo_frames",
    "render_demo_video",
    "run_pipeline",
]
