# aiCity 项目

高速场景交通事件检测算法项目。当前阶段聚焦车道线/上下行区域识别，基础模块包括帧时域去车和车道区域检测五步法。

## 知识库入口

- [知识库索引](docs/知识库/README.md)
- [当前状态](docs/知识库/当前状态.md)
- [帧时域去车模块](docs/知识库/帧时域去车模块.md)
- [车道区域检测](docs/知识库/车道区域检测.md)

开始任务先读以上入口，再按需查阅具体文档。

## 原始任务材料

- [高速场景交通事件检测算法技术任务书](高速场景交通事件检测算法技术任务书.docx)
- [任务划分](任务划分.docx)
- [车道线检测备注](车道线检测)

## 目录结构

```text
vehicle_removal/          帧时域去车模块（v0.2.0，默认 4 秒窗口）
lane_regions/             车道区域检测五步法（v0.2.0，动态 y_eff + 远景截面/VP2）
scripts/                  全程预览脚本（缩略图 + 对比视频）
tests/                    单元测试
数据/                     输入样例视频
_temp/                    临时产物（已忽略，不入库）
docs/知识库/              项目知识库与配图
```

## 常用命令

```powershell
# 单元测试
python -m unittest discover -s tests -v

# 去车：默认 4 秒窗口
python -m vehicle_removal "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  -o "_temp\vehicle-removal-demo\clean_road_t0_4s.png"

# 全程预览：缩略图 + 原始/中值并排视频
python scripts/full_video_preview.py "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  --window 4 --interval 0.5 --step 3 `
  --out-dir "_temp\vehicle-removal-preview"

# 车道区域检测（五步法）：去车 → 四区域 JSON/图片/演示视频
python -m lane_regions "数据\2ff115755a10c2c17b7e0ea7fc6c8d12.mp4" `
  -o "_temp\lane_detection\成果"

# 查看 CLI 参数
python -m vehicle_removal --help
python -m lane_regions --help
```

窗口时长：默认 4 秒；单次用 `--duration`（去车/区域检测）或 `--window`（全程预览）覆盖；
全局默认值在 `vehicle_removal/temporal_median.py` 的 `DEFAULT_DURATION_S`，三个入口共用。

## 环境

- Python 3.10+
- numpy >= 1.23
- opencv-python >= 4.8
- Pillow >= 9.0（车道区域诊断图/中文字体渲染）

依赖见 `requirements.txt`；安装：

```powershell
python -m pip install -r requirements.txt
```

## 约定

- 文档、代码注释、提交信息使用中文。
- 中间产物放 `_temp/`，不提交；`_temp/` 与 `outputs/` 已在 `.gitignore` 中忽略。
- 长期有价值的材料放 `docs/知识库/`。
