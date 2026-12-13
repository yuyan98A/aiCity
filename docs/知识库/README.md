# aiCity 知识库

> 总入口。任务开始前先读本页和[当前状态](当前状态.md)。

## 1. 项目背景

高速场景交通事件检测算法项目，覆盖上下行车道识别、车流参数、异常事件检测和配套功能。
当前阶段先打通车道线/上下行区域识别，为后续车辆计数、拥堵、停车等事件提供区域和车道属性。

原始任务材料：

- [高速场景交通事件检测算法技术任务书（V1）](../../高速场景交通事件检测算法技术任务书.docx)
- [任务划分](../../任务划分.docx)
- [车道线检测备注](../../车道线检测)（需要识别上下行、应急车道、行车道四个区域；后续再分析行进方向）

## 2. 文档索引

| 文档 | 内容 |
|---|---|
| [当前状态](当前状态.md) | 已完成事项、验证结论、下一步 |
| [帧时域去车模块](帧时域去车模块.md) | 算法、API、CLI、参数、样例验证、局限 |
| [车道区域检测](车道区域检测.md) | 五步法、四区域、参数、样例验证、JSON 与演示视频 |
| [可视化成果页](报告/车道区域检测.html) | 单文件成果页：四区域、八面板诊断、远景截面、极角直方图与 JSON 契约 |

## 3. 代码与命令

```text
vehicle_removal/          帧时域去车模块（v0.2.0，默认 4 秒窗口）
lane_regions/             车道区域检测五步法（v0.2.0）
scripts/                  全程预览脚本
tests/                    单元测试
数据/                     输入样例视频
_temp/                    临时产物（已忽略，不入库）
docs/知识库/              项目知识库
```

常用命令（在项目根目录执行）：

```powershell
# 单元测试
python -m unittest discover -s tests -v

# 去车（默认 4 秒窗口）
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

## 4. 约定

- 文档、代码注释、提交信息使用中文。
- 临时解包、转换、调试产物放 `_temp/`，不污染 `数据/` 和 `docs/`。
- 只有具备长期价值的材料才放 `docs/`；当前模块的验证配图在 `docs/知识库/assets/`。
- 代码目录避免命名为 `tools/`，防止被部分仓库的 `.gitignore` 规则误伤。
