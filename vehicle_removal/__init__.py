"""aiCity 帧时域去车模块。"""

from .temporal_median import (
    DEFAULT_DURATION_S,
    DEFAULT_FRAME_STEP,
    DEFAULT_MAX_WORKING_MEMORY_MB,
    RemovalResult,
    SamplingInfo,
    align_frames,
    estimate_jitter_px,
    read_sampled_frames,
    remove_vehicles,
    save_image,
    temporal_median,
)

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_DURATION_S",
    "DEFAULT_FRAME_STEP",
    "DEFAULT_MAX_WORKING_MEMORY_MB",
    "RemovalResult",
    "SamplingInfo",
    "align_frames",
    "estimate_jitter_px",
    "read_sampled_frames",
    "remove_vehicles",
    "save_image",
    "temporal_median",
    "__version__",
]
