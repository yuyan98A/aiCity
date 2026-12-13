# aiCity

高速场景交通事件检测算法项目。当前提供两个基础模块：

- `vehicle_removal/`：帧时域去车预处理（默认 4 秒窗口）；
- `lane_regions/`：固定视角车道区域检测五步法（动态 y_eff + 远景截面/VP2 铰接）。

## 快速开始

```powershell
python -m pip install -r requirements.txt

# 默认 4 秒窗口去车
python -m vehicle_removal "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  -o "_temp\vehicle-removal-demo\clean_road_t0_4s.png"

# 全程预览：缩略图 + 原始/中值并排视频
python scripts/full_video_preview.py "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  --window 4 --interval 0.5 --step 3 `
  --out-dir "_temp\vehicle-removal-preview"

# 车道区域检测（五步法）：去车 → 四区域 JSON/图片/演示视频
python -m lane_regions "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  -o "_temp\lane_detection\成果"
```

窗口时长：默认 4 秒，可用 `--duration`（去车/区域检测）或 `--window`（全程预览）单次覆盖；
全局默认值在 `vehicle_removal/temporal_median.py` 的 `DEFAULT_DURATION_S`。

## 文档

- [知识库索引](docs/知识库/README.md)
- [当前状态](docs/知识库/当前状态.md)
- [帧时域去车模块说明](docs/知识库/帧时域去车模块.md)
- [车道区域检测说明](docs/知识库/车道区域检测.md)

## 测试

```powershell
python -m unittest discover -s tests -v
```
