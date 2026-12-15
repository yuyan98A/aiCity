"""aiCity 帧时域去车模块。"""

from .masked_median import (
    DEFAULT_VEHICLE_CLASS_IDS,
    MaskedRemovalResult,
    VehicleDetection,
    YoloOnnxVehicleDetector,
    detections_to_foreground_mask,
    get_default_yolo_detector,
    masked_temporal_median,
    remove_vehicles_masked,
)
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

__version__ = "0.3.0"

__all__ = [
    "DEFAULT_DURATION_S",
    "DEFAULT_FRAME_STEP",
    "DEFAULT_MAX_WORKING_MEMORY_MB",
    "DEFAULT_VEHICLE_CLASS_IDS",
    "MaskedRemovalResult",
    "RemovalResult",
    "SamplingInfo",
    "VehicleDetection",
    "YoloOnnxVehicleDetector",
    "align_frames",
    "detections_to_foreground_mask",
    "estimate_jitter_px",
    "get_default_yolo_detector",
    "masked_temporal_median",
    "read_sampled_frames",
    "remove_vehicles",
    "remove_vehicles_masked",
    "save_image",
    "temporal_median",
    "__version__",
]
