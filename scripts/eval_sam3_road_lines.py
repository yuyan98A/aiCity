"""批量评测 SAM 3 道路区域与逐条标线识别，并与 Mask2Former 基线生成同口径可视化报告。

用法示例：
    python scripts/eval_sam3_road_lines.py
    python scripts/eval_sam3_road_lines.py --mode clean_median
    python scripts/eval_sam3_road_lines.py --roi-refine
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lane_regions.m2f_road_lines import render_roads_and_lines_overlay  # noqa: E402
from lane_regions.sam3_road_lines import (  # noqa: E402
    Sam3RoadLineConfig,
    detect_roads_and_lines_sam3_from_video,
    get_default_sam3_segmenter,
    render_m2f_vs_sam3_panel,
    render_sam3_three_panel,
)

BASELINE_SCENES: tuple[tuple[str, str, str, float], ...] = (
    ("5_day", "5.mp4 白天（窄绿化带双幅）", "数据/测试数据/5.mp4", 10.0),
    ("6", "6.mp4 龙门架弯道（缓行）", "数据/测试数据/6.mp4", 10.0),
    ("9", "9.mp4 严重拥堵+服务区", "数据/测试数据/9.mp4", 10.0),
    ("mix_s1", "混流1 机位1（双幅+水泥岛+匝道）", "数据/测试数据/数车混流测试1.mp4", 10.0),
    ("mix_s2", "混流1 机位2（鱼骨导流带+大树）", "数据/测试数据/数车混流测试1.mp4", 800.0),
    ("mix_s3", "混流1 机位3（大雾去雾+跨线桥）", "数据/测试数据/数车混流测试1.mp4", 1400.0),
)


def _save_jpg(path: Path, img_bgr: np.ndarray, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败：{path}")
    buf.tofile(str(path))


def _read_img_unicode(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SAM 3 道路区域与标线识别批量评测脚本")
    parser.add_argument(
        "--mode",
        choices=("multiframe", "clean_median"),
        default="multiframe",
        help="输入模式：multiframe=4帧原图融合（与M2F同口径），clean_median=先时域中值去车再单帧SAM3",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=4,
        help="multiframe 模式抽帧数量（默认 4）",
    )
    parser.add_argument(
        "--roi-refine",
        action="store_true",
        help="开启远景道路 ROI 高分辨率局部标线补检",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="SAM 3 本地权重目录或 HF repo id（默认自动检测 _temp/models/facebook-sam3）",
    )
    parser.add_argument(
        "--m2f-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "m2f_road_lines_eval",
        help="Mask2Former 基线评测产物目录，用于生成四联 A/B 对比图",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_road_lines_eval",
        help="评测产物输出目录",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 读取已有 M2F 基线摘要（若存在）
    m2f_summary: dict[str, dict[str, Any]] = {}
    m2f_json_path = args.m2f_dir / "summary.json"
    if m2f_json_path.is_file():
        for item in json.loads(m2f_json_path.read_text(encoding="utf-8")):
            m2f_summary[item["id"]] = item

    cfg = Sam3RoadLineConfig(
        model_path=args.model_path,
        input_mode=args.mode,
        num_frames=args.num_frames,
        enable_roi_line_refine=args.roi_refine,
    )

    print(f"[SAM3 Eval] 加载模型 (mode={cfg.input_mode}, roi_refine={cfg.enable_roi_line_refine}) ...")
    t_load = time.perf_counter()
    seg = get_default_sam3_segmenter(cfg)
    print(f"[SAM3 Eval] 模型就绪 ({time.perf_counter() - t_load:.2f}s) | device={seg.device} | path={seg.model_path}")

    summary_rows: list[dict[str, Any]] = []
    overview_panels: list[np.ndarray] = []
    ab_panels: list[np.ndarray] = []
    html_cards: list[str] = []
    ts_v = int(time.time())

    for sid, title, rel_video, start_s in BASELINE_SCENES:
        vpath = REPO_ROOT / rel_video
        print(f"\n>>> 运行场景 [{sid}] {title} (t={start_s}s) ...")
        out = detect_roads_and_lines_sam3_from_video(
            vpath, start_s=start_s, config=cfg, segmenter=seg
        )
        res = out.result
        sam_s = res.fused.elapsed_s if res.fused is not None else 0.0
        n_roads = len(res.roads)
        n_lines = sum(len(r.lines) for r in res.roads)
        n_gores = sum(len(r.gore_patches) for r in res.roads)

        print(
            f"    status={res.status} | roads={n_roads} | lines={n_lines} | gores={n_gores} "
            f"| total={res.elapsed_s:.2f}s (sam3={sam_s:.2f}s, vram={out.peak_vram_gb:.2f}GB)"
        )

        # 保存 1080p 原图结果 + SAM3 三联图
        res_img = render_roads_and_lines_overlay(res)
        panel3 = render_sam3_three_panel(out, title=title)
        _save_jpg(out_dir / f"{sid}_result.jpg", res_img, quality=92)
        _save_jpg(out_dir / f"{sid}_panel.jpg", panel3, quality=88)
        overview_panels.append(panel3)

        # 生成 M2F vs SAM 3 四联 A/B 对比图
        m2f_img = _read_img_unicode(args.m2f_dir / f"{sid}_result.jpg")
        m2f_info = m2f_summary.get(sid)
        m2f_label = (
            f"M2F: {m2f_info['num_roads']}道路 / {m2f_info['num_lines']}标线"
            + (f" / {m2f_info['num_gores']}导流" if m2f_info.get("num_gores") else "")
            + f" ({m2f_info['elapsed_s']:.2f}s)"
            if m2f_info
            else "Mask2Former 基线"
        )
        panel4 = render_m2f_vs_sam3_panel(
            out, m2f_img, title=title, m2f_summary_text=m2f_label
        )
        _save_jpg(out_dir / f"{sid}_ab.jpg", panel4, quality=88)
        ab_panels.append(panel4)

        row: dict[str, Any] = {
            "id": sid,
            "title": title,
            "status": res.status,
            "input_mode": cfg.input_mode,
            "elapsed_s": round(res.elapsed_s, 3),
            "sam3_s": round(sam_s, 3),
            "peak_vram_gb": out.peak_vram_gb,
            "num_roads": n_roads,
            "num_lines": n_lines,
            "num_gores": n_gores,
            "prompt_presence": out.prompt_presence,
            "m2f_baseline": (
                {
                    "elapsed_s": m2f_info["elapsed_s"],
                    "m2f_s": m2f_info["m2f_s"],
                    "num_roads": m2f_info["num_roads"],
                    "num_lines": m2f_info["num_lines"],
                    "num_gores": m2f_info["num_gores"],
                }
                if m2f_info
                else None
            ),
            "roads": [
                {
                    "road_id": r.road_id,
                    "area_px": round(r.area_px, 1),
                    "num_lines": len(r.lines),
                    "num_gores": len(r.gore_patches),
                    "line_u": [round(ln.mean_u, 3) for ln in r.lines],
                }
                for r in res.roads
            ],
        }
        summary_rows.append(row)

        html_cards.append(
            f"""
            <div class="card">
              <h3>{title} — SAM 3: {n_roads} 道路 / {n_lines} 标线 / {n_gores} 导流块（总 {res.elapsed_s:.2f}s，SAM3 {sam_s:.2f}s，峰值显存 {out.peak_vram_gb:.2f} GB） | {m2f_label}</h3>
              <a href="{sid}_result.jpg?v={ts_v}" target="_blank"><img src="{sid}_ab.jpg?v={ts_v}" alt="{sid}"></a>
              <p class="hint">点击图片查看 SAM 3 1080p 原图结果（<code>{sid}_result.jpg</code>） · 三联图：<code>{sid}_panel.jpg</code></p>
            </div>
            """
        )

    if overview_panels:
        _save_jpg(out_dir / "overview_sam3.jpg", np.vstack(overview_panels), quality=86)
    if ab_panels:
        _save_jpg(out_dir / "overview_m2f_vs_sam3.jpg", np.vstack(ab_panels), quality=86)

    (out_dir / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>道路范围与逐条标线识别验收（SAM 3 vs Mask2Former）</title>
<style>
body {{ font-family: "Microsoft YaHei", sans-serif; background: #10141b; color: #eef2f8; margin: 20px; }}
h1 {{ font-size: 22px; }}
.meta {{ color: #9fb0c8; margin-bottom: 16px; font-size: 13px; }}
.card {{ background: #181e28; border: 1px solid #2b3444; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
.card h3 {{ margin: 0 0 10px 0; font-size: 15px; color: #8fd3ff; }}
.card img {{ width: 100%; border-radius: 6px; display: block; }}
.hint {{ margin: 6px 0 0 0; font-size: 12px; color: #9aa7bc; }}
</style></head><body>
<h1>道路范围 + 逐条标线识别对比验收（SAM 3 [{cfg.input_mode}] vs Mask2Former 基线）</h1>
<p class="meta">模型：<code>{seg.model_path}</code> · 精度：<code>{cfg.dtype}</code> · ROI 标线增强：<code>{cfg.enable_roi_line_refine}</code></p>
{''.join(html_cards)}
</body></html>
"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    print(f"\n[SAM3 Eval] 全部完成！报告目录：{out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
