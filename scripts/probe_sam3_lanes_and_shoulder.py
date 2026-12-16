"""纯 SAM 3 实例分割选词评测脚本：聚焦「不同行车区域」与「应急区域」。

特点：
- 仅运行实例分割（pred_masks），不包含语义分割与任何几何后处理；
- 复用已缓存的 4 秒去车图（_temp/sam3_shoulder_probe/images/<scene>/clean_full.png），重跑极快；
- 测试 16 个候选提示词（分 3 组：不同路幅、应急区域、行车区域），生成全中文高清交互对比页 + 12 场景总览排行榜。

用法：
    python scripts/probe_sam3_lanes_and_shoulder.py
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
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lane_regions.sam3_road_lines import resolve_sam3_model_path  # noqa: E402
from lane_regions.visualization import _draw_texts  # noqa: E402
from vehicle_removal import remove_vehicles  # noqa: E402

# 16 个候选提示词：(内部键, 英文提示词, 中文说明, 分组, 子类标签)
PROMPT_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    # A. 区分不同的路 / 路幅
    ("asphalt_road", "asphalt road", "沥青路面", "road", "基准"),
    ("highway", "highway", "高速公路", "road", "基准"),
    ("roadway", "roadway", "车行道面", "road", "候选"),
    ("highway_ramp", "highway ramp", "高速匝道", "road", "匝道专项"),
    # B. 专攻应急区域
    ("road_shoulder", "road shoulder", "路肩", "shoulder", "基准"),
    ("highway_shoulder", "highway shoulder", "高速路肩", "shoulder", "基准"),
    ("paved_shoulder", "paved shoulder", "铺装路肩", "shoulder", "材质强化"),
    ("asphalt_shoulder", "asphalt shoulder", "沥青路肩", "shoulder", "材质强化"),
    ("paved_road_shoulder", "paved road shoulder", "铺装道路路肩", "shoulder", "材质强化"),
    ("breakdown_lane", "breakdown lane", "故障车停靠道", "shoulder", "美式同义"),
    ("shoulder_lane", "shoulder lane", "路肩车道", "shoulder", "美式同义"),
    ("outer_shoulder", "outer shoulder", "外侧路肩", "shoulder", "方位限定"),
    ("right_shoulder", "right shoulder", "右侧路肩", "shoulder", "方位拆分"),
    ("left_shoulder", "left shoulder", "左侧路肩", "shoulder", "方位拆分"),
    # C. 行车区域（检验是否自动排除应急区域）
    ("traffic_lanes", "traffic lanes", "车流行车道", "driving", "行车区域"),
    ("main_highway_lanes", "main highway lanes", "主干行车道", "driving", "行车区域"),
)

# 12 个真实高速监控场景
SCENES: tuple[tuple[str, str, str, float], ...] = (
    ("demo_std", "基准样例：双幅四车道 + 双侧应急车道", "数据/2ff115755a10c2c17b7e0ea7fc6c8d12.mp4", 0.0),
    ("5_day", "5.mp4：白天窄绿化带双幅 + 应急车道", "数据/测试数据/5.mp4", 10.0),
    ("6_curve", "6.mp4：龙门架弯道双幅 + 应急车道", "数据/测试数据/6.mp4", 10.0),
    ("9_jam", "9.mp4：严重拥堵 + 服务区 + 应急车道", "数据/测试数据/9.mp4", 10.0),
    ("mix_s1", "混流1-机位1：双幅 + 水泥分流岛 + 匝道", "数据/测试数据/数车混流测试1.mp4", 10.0),
    ("mix_s2", "混流1-机位2：鱼骨导流带 + 大树 + 应急车道", "数据/测试数据/数车混流测试1.mp4", 800.0),
    ("mix_s3", "混流1-机位3：大雾 + 跨线桥", "数据/测试数据/数车混流测试1.mp4", 1400.0),
    ("hs01_ramp", "素材01：高速互通匝道 + 导流区", "数据/高速监控素材/01_高速互通匝道_导流区监控.mp4", 0.0),
    ("hs08_day6", "素材08：白天双向六车道俯视", "数据/高速监控素材/08_高速直道_白天双向六车道俯视.mp4", 0.0),
    ("hs10_night", "素材10：夜间四车道俯视", "数据/高速监控素材/10_高速直道_夜间四车道俯视.mp4", 0.0),
    ("hs17_rain", "素材17：雨天湿地缓行俯视", "数据/高速监控素材/17_高速直道_雨天湿地缓行俯视.mp4", 0.0),
    ("hs22_g60", "素材22：1080p G60 杭金衢高速主线", "数据/高速监控素材/22_高速主线_1080pG60杭金衢高速_固定监控.mp4", 0.0),
)

INST_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (235, 130, 35),   # 蓝
    (65, 195, 80),    # 绿
    (35, 165, 255),   # 橙
    (215, 85, 225),   # 紫
    (185, 210, 45),   # 青
    (75, 100, 240),   # 红橙
    (0, 235, 255),    # 黄
    (255, 140, 190),  # 粉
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


def _resize_fit(img_bgr: np.ndarray, max_w: int = 960) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w <= max_w:
        return img_bgr
    nh = max(64, int(round(h * max_w / float(w))))
    return cv2.resize(img_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)


def _render_inst_clean(
    base_bgr: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    score_thresh: float = 0.25,
) -> tuple[np.ndarray, list[float]]:
    """生成干净高清的纯实例分割叠加图（不同实例不同颜色 + 清晰中文编号与置信度）。"""
    h, w = base_bgr.shape[:2]
    vis = (base_bgr.astype(np.float32) * 0.58).astype(np.uint8)
    order = np.argsort(scores)[::-1]
    kept: list[tuple[np.ndarray, float]] = []
    for idx in order:
        sc = float(scores[idx])
        if sc < score_thresh:
            break
        kept.append((masks[idx], sc))
        if len(kept) >= 12:
            break

    labels_draw: list[dict[str, Any]] = []
    kept_scores: list[float] = []
    for k_i, (m, sc) in enumerate(kept):
        mr = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        if not np.any(mr):
            continue
        kept_scores.append(round(sc, 3))
        col = INST_PALETTE_BGR[k_i % len(INST_PALETTE_BGR)]
        vis[mr] = np.clip(
            vis[mr].astype(np.float32) * 0.42 + np.array(col, dtype=np.float32) * 0.58,
            0,
            255,
        ).astype(np.uint8)
        cnts, _ = cv2.findContours(mr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
        ys, xs = np.nonzero(mr)
        cx, cy = int(np.median(xs)), int(np.median(ys))
        labels_draw.append(
            {
                "text": f"块{k_i+1} ({int(round(sc * 100))}%)",
                "x": max(6, min(w - 110, cx - 44)),
                "y": max(6, min(h - 28, cy - 12)),
                "size": 16,
                "color": (255, 255, 255),
                "box": (col[2], col[1], col[0]),
                "box_alpha": 215,
            }
        )

    if labels_draw:
        vis = _draw_texts(vis, labels_draw)
    return vis, kept_scores


def _build_interactive_html(data: dict[str, Any]) -> str:
    """生成纯实例分割、16 候选词全中文高清对比网页（含 12 场景命中排行榜）。"""
    payload_json = json.dumps(data, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAM 3 纯实例分割选词评测：不同行车区域 + 应急区域</title>
<style>
  :root {{
    --bg: #0e131a;
    --panel: #161d27;
    --panel2: #1c2533;
    --border: #2a3648;
    --text: #eef3fa;
    --muted: #9aa9be;
    --accent: #38bdf8;
    --accent-bg: rgba(56, 189, 248, 0.16);
    --orange: #fb923c;
    --green: #4ade80;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1680px; margin: 0 auto; padding: 18px 22px 48px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 14px;
  }}
  h1 {{ margin: 0; font-size: 21px; font-weight: 700; }}
  .subtitle {{ margin: 4px 0 0; color: var(--muted); font-size: 13px; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
  }}
  .legend b {{ color: var(--text); }}

  .bar {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-bottom: 14px; display: flex; flex-direction: column; gap: 10px;
  }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .row-label {{
    font-size: 13px; font-weight: 600; color: var(--muted); min-width: 82px;
  }}
  .btn {{
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    border-radius: 7px; padding: 6px 10px; font-size: 13px; cursor: pointer;
    transition: all 0.12s ease; display: inline-flex; align-items: center; gap: 6px;
  }}
  .btn:hover {{ border-color: #4b617f; background: #233044; }}
  .btn.active {{
    border-color: var(--accent); background: var(--accent-bg); color: #fff; font-weight: 600;
  }}
  .btn.shoulder.active {{
    border-color: var(--orange); background: rgba(251, 146, 60, 0.20);
  }}
  .btn.driving.active {{
    border-color: var(--green); background: rgba(74, 222, 128, 0.18);
  }}
  .pill {{
    font-size: 11px; padding: 1px 6px; border-radius: 999px;
    background: rgba(255,255,255,0.08); color: var(--muted); font-weight: 500;
  }}
  .pill.high {{ background: rgba(74, 222, 128, 0.18); color: #86efac; }}
  .pill.mid {{ background: rgba(251, 191, 36, 0.18); color: #fde047; }}
  .pill.low {{ background: rgba(248, 113, 113, 0.15); color: #fca5a5; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 12px; font-size: 14px; min-width: 340px; cursor: pointer;
  }}
  .group-wrap {{ display: flex; flex-wrap: wrap; gap: 7px; flex: 1; }}
  .scene-info {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 10px; font-size: 13px; color: var(--muted);
  }}
  .scene-info b {{ color: var(--text); font-size: 15px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  @media (max-width: 1100px) {{
    .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
  }}
  .img-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }}
  .img-head {{
    padding: 9px 12px; background: var(--panel2); border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .img-title {{ font-size: 14px; font-weight: 600; }}
  .img-sub {{ font-size: 12px; color: var(--muted); }}
  .img-card img {{ width: 100%; display: block; cursor: zoom-in; background: #000; }}
  .section-title {{
    margin: 18px 0 10px; font-size: 15px; font-weight: 700; color: #bae6fd;
    display: flex; align-items: center; gap: 8px;
  }}
  .section-title.orange {{ color: #fdba74; }}
  .section-title.green {{ color: #86efac; }}
  .section-title span {{ font-size: 12px; font-weight: 400; color: var(--muted); }}
  .kbd {{
    font-size: 11px; color: var(--muted); background: var(--panel2);
    border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px;
  }}

  /* 排行榜表格 */
  table {{
    width: 100%; border-collapse: collapse; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 13px;
  }}
  th, td {{
    padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border);
  }}
  th {{ background: var(--panel2); color: var(--muted); font-weight: 600; }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.06); }}
  .link-btn {{
    background: none; border: 1px solid var(--border); color: var(--accent);
    border-radius: 6px; padding: 3px 9px; cursor: pointer; font-size: 12px;
  }}
  .link-btn:hover {{ background: var(--accent-bg); }}

  .modal {{
    position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: none;
    align-items: center; justify-content: center; z-index: 999; padding: 20px; cursor: zoom-out;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SAM 3 纯实例分割选词评测：不同行车区域 + 应急区域</h1>
      <p class="subtitle">只看实例分割（自动分块不同色），零后处理 · 共 16 个候选英文词 × 12 个高速场景 · 点击任意图片放大</p>
    </div>
    <div class="legend">
      <span><b>块数</b>：置信度 ≥ 25% 的独立色块数</span>
      <span><b>最高分</b>：模型最确定那一块的把握度（0%~100%）</span>
      <span><b>不同颜色</b>：模型原生区分出的不同独立区域</span>
    </div>
  </header>

  <div class="bar">
    <div class="row">
      <span class="row-label">测试场景</span>
      <button class="btn" id="prevScene">← 上一个</button>
      <select id="sceneSelect"></select>
      <button class="btn" id="nextScene">下一个 →</button>
      <span style="margin-left:auto;font-size:12px;color:var(--muted);">
        快捷键：<span class="kbd">←</span>/<span class="kbd">→</span> 切场景
      </span>
    </div>

    <div class="row">
      <span class="row-label">查看方式</span>
      <button class="btn active" data-view="compare_orig">① 原图对照切词（最直观）</button>
      <button class="btn" data-view="grid_all">② 16 词同屏分组平铺</button>
      <button class="btn" data-view="ranking">③ 12 场景总览排行榜</button>
    </div>

    <div id="promptPicker">
      <div class="row" style="margin-top:4px;">
        <span class="row-label" style="color:#7dd3fc;">A. 不同路幅</span>
        <div class="group-wrap" id="grpRoad"></div>
      </div>
      <div class="row" style="margin-top:6px;">
        <span class="row-label" style="color:#fdba74;">B. 应急区域</span>
        <div class="group-wrap" id="grpShoulder"></div>
      </div>
      <div class="row" style="margin-top:6px;">
        <span class="row-label" style="color:#86efac;">C. 行车区域</span>
        <div class="group-wrap" id="grpDriving"></div>
      </div>
    </div>
  </div>

  <div class="scene-info" id="sceneInfo"></div>
  <div id="stage"></div>
</div>

<div class="modal" id="modal"><img id="modalImg" alt="放大预览"></div>

<script>
const DATA = {payload_json};
const state = {{
  sceneIdx: 0,
  view: "compare_orig",
  promptKey: "paved_shoulder",
}};

const sceneSelect = document.getElementById("sceneSelect");
const promptPicker = document.getElementById("promptPicker");
const sceneInfo = document.getElementById("sceneInfo");
const stage = document.getElementById("stage");
const modal = document.getElementById("modal");
const modalImg = document.getElementById("modalImg");

DATA.scenes.forEach((sc, idx) => {{
  const opt = document.createElement("option");
  opt.value = idx;
  opt.textContent = `${{idx + 1}}/${{DATA.scenes.length}} · ${{sc.title}}`;
  sceneSelect.appendChild(opt);
}});

function pct(v) {{ return Math.round(v * 100) + "%"; }}
function pillClass(v) {{ return v >= 0.60 ? "high" : (v >= 0.25 ? "mid" : "low"); }}

function imgCard(title, sub, src, extraBadgeHtml = "") {{
  return `
    <div class="img-card">
      <div class="img-head">
        <div>
          <div class="img-title">${{title}}</div>
          ${{sub ? `<div class="img-sub">${{sub}}</div>` : ""}}
        </div>
        ${{extraBadgeHtml}}
      </div>
      <img src="${{src}}" loading="lazy" onclick="openZoom('${{src}}')" alt="${{title}}">
    </div>
  `;
}}

window.openZoom = function(src) {{ modalImg.src = src; modal.classList.add("open"); }};
window.jumpToPrompt = function(key) {{ state.promptKey = key; state.view = "compare_orig"; render(); }};
modal.addEventListener("click", () => modal.classList.remove("open"));
document.addEventListener("keydown", (e) => {{
  if (e.key === "Escape") modal.classList.remove("open");
  if (e.key === "ArrowLeft") {{ state.sceneIdx = (state.sceneIdx - 1 + DATA.scenes.length) % DATA.scenes.length; render(); }}
  if (e.key === "ArrowRight") {{ state.sceneIdx = (state.sceneIdx + 1) % DATA.scenes.length; render(); }}
}});
sceneSelect.addEventListener("change", () => {{ state.sceneIdx = parseInt(sceneSelect.value, 10); render(); }});
document.getElementById("prevScene").addEventListener("click", () => {{
  state.sceneIdx = (state.sceneIdx - 1 + DATA.scenes.length) % DATA.scenes.length; render();
}});
document.getElementById("nextScene").addEventListener("click", () => {{
  state.sceneIdx = (state.sceneIdx + 1) % DATA.scenes.length; render();
}});
document.querySelectorAll("[data-view]").forEach(btn => {{
  btn.addEventListener("click", () => {{ state.view = btn.dataset.view; render(); }});
}});

function fillGroup(containerId, groupName) {{
  const sc = DATA.scenes[state.sceneIdx];
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  DATA.prompts.filter(p => p.group === groupName).forEach(p => {{
    const st = sc.prompts[p.key];
    const b = document.createElement("button");
    b.className = `btn ${{groupName}}` + (state.promptKey === p.key ? " active" : "");
    const statTxt = st.n_inst > 0 ? `${{st.n_inst}}块 · ${{pct(st.top_score)}}` : `0块 (最高${{pct(st.top_score)}})`;
    b.innerHTML = `<span>${{p.zh}} <span style="color:var(--muted);font-weight:400;">(${{p.en}})</span></span>`
      + `<span class="pill ${{pillClass(st.top_score)}}">${{statTxt}}</span>`;
    b.addEventListener("click", () => {{ state.promptKey = p.key; render(); }});
    el.appendChild(b);
  }});
}}

function render() {{
  const sc = DATA.scenes[state.sceneIdx];
  sceneSelect.value = state.sceneIdx;
  document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === state.view));

  promptPicker.style.display = state.view === "compare_orig" ? "" : "none";
  if (state.view === "compare_orig") {{
    fillGroup("grpRoad", "road");
    fillGroup("grpShoulder", "shoulder");
    fillGroup("grpDriving", "driving");
  }}

  const vq = `?v=${{DATA.version}}`;

  if (state.view === "ranking") {{
    sceneInfo.innerHTML = `<div><b>全部 12 个场景汇总排行榜</b>（按各组内「命中场景数 + 平均最高分」排序）</div>`;
    const groups = [
      ["road", "A. 区分「不同路幅」候选词排行", ""],
      ["shoulder", "B. 区分「应急区域」候选词排行（核心对比）", "orange"],
      ["driving", "C. 区分「行车区域」候选词排行", "green"],
    ];
    let html = "";
    groups.forEach(([grp, title, cls]) => {{
      const rows = DATA.ranking.filter(r => r.group === grp);
      html += `<div class="section-title ${{cls}}">${{title}}</div>`;
      html += `<table><thead><tr>
        <th>英文提示词</th><th>中文含义</th><th>类型</th>
        <th>命中场景数 (≥1块)</th><th>平均最高置信度</th><th>平均检出块数</th><th>操作</th>
      </tr></thead><tbody>`;
      rows.forEach(r => {{
        html += `<tr>
          <td><b>${{r.en}}</b></td>
          <td>${{r.zh}}</td>
          <td><span class="pill">${{r.tag}}</span></td>
          <td><span class="pill ${{r.hit_scenes >= 9 ? 'high' : (r.hit_scenes >= 5 ? 'mid' : 'low')}}">${{r.hit_scenes}} / ${{DATA.scenes.length}}</span></td>
          <td><b>${{pct(r.avg_top_score)}}</b></td>
          <td>${{r.avg_n_inst}} 块</td>
          <td><button class="link-btn" onclick="jumpToPrompt('${{r.key}}')">切到原图对照查看 →</button></td>
        </tr>`;
      }});
      html += `</tbody></table>`;
    }});
    stage.innerHTML = html;
    return;
  }}

  sceneInfo.innerHTML = `
    <div><b>${{sc.title}}</b> <span style="margin-left:8px;">视频：<code>${{sc.video}}</code>（t=${{sc.start_s}}s）</span></div>
    <div>SAM 3 纯实例推理（16 词合计）：<b>${{sc.sam3_s}}s</b> · 峰值显存：<b>${{sc.peak_vram_gb}} GB</b></div>
  `;

  if (state.view === "compare_orig") {{
    const pSpec = DATA.prompts.find(x => x.key === state.promptKey);
    const st = sc.prompts[state.promptKey];
    const src = `images/${{sc.id}}/inst_${{pSpec.key}}.jpg${{vq}}`;
    const badge = `<span class="pill ${{pillClass(st.top_score)}}">检出 ${{st.n_inst}} 块 · 最高 ${{pct(st.top_score)}}</span>`;
    stage.innerHTML = `<div class="grid-2">
      ${{imgCard("去车原图（输入画面）", `原始分辨率 ${{sc.width}}×${{sc.height}}`, `images/${{sc.id}}/clean.jpg${{vq}}`)}}
      ${{imgCard(`实例分割 · ${{pSpec.zh}} [${{pSpec.tag}}]`, `提示词："${{pSpec.en}}"`, src, badge)}}
    </div>`;
  }} else {{
    const makeCards = (grp) => DATA.prompts.filter(p => p.group === grp).map(p => {{
      const st = sc.prompts[p.key];
      const src = `images/${{sc.id}}/inst_${{p.key}}.jpg${{vq}}`;
      const badge = `<span class="pill ${{pillClass(st.top_score)}}">${{st.n_inst}}块 · 最高${{pct(st.top_score)}}</span>`;
      return imgCard(`${{p.zh}} (${{p.tag}})`, `提示词："${{p.en}}"`, src, badge);
    }}).join("");

    stage.innerHTML = `
      <div class="section-title">A. 区分「不同路幅」 <span>看能否原生把左幅/右幅/匝道分成不同颜色</span></div>
      <div class="grid-3">
        ${{imgCard("去车原图（参考底图）", "无叠加", `images/${{sc.id}}/clean.jpg${{vq}}`)}}
        ${{makeCards("road")}}
      </div>
      <div class="section-title orange">B. 专攻「应急区域」 <span>对比 10 个候选词的精准度与召回</span></div>
      <div class="grid-3">
        ${{makeCards("shoulder")}}
      </div>
      <div class="section-title green">C. 直接测「行车区域」 <span>看是否会自动排除最外侧应急区域</span></div>
      <div class="grid-3">
        ${{makeCards("driving")}}
      </div>
    `;
  }}
}}

render();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯 SAM 3 实例分割 16 候选词评测脚本")
    parser.add_argument("--duration", type=float, default=4.0, help="去车窗口时长（秒），默认 4.0")
    parser.add_argument("--max-width", type=int, default=960, help="展示图最大宽度，默认 960")
    parser.add_argument("--recompute-clean", action="store_true", help="忽略缓存重新去车")
    parser.add_argument("--model-path", type=str, default=None, help="SAM 3 本地权重目录")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_shoulder_probe",
        help="输出目录",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    images_root = out_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    model_path = resolve_sam3_model_path(args.model_path)

    print(f"[SAM3 Inst Probe] 加载模型：{model_path} ...")
    t_load = time.perf_counter()
    processor = Sam3Processor.from_pretrained(model_path)
    model = Sam3Model.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()

    txt_cache: dict[str, tuple[Any, Any]] = {}
    with torch.inference_mode():
        for key, en_prompt, _, _, _ in PROMPT_SPECS:
            ti = processor(text=en_prompt, return_tensors="pt")
            ids = ti["input_ids"].to("cuda")
            mask = ti["attention_mask"].to("cuda")
            t_emb = model.get_text_features(input_ids=ids, attention_mask=mask, return_dict=True)
            txt_cache[key] = (t_emb, mask)
    print(f"[SAM3 Inst Probe] 模型就绪 ({time.perf_counter() - t_load:.2f}s) | 共 {len(PROMPT_SPECS)} 个候选词")

    scenes_data: list[dict[str, Any]] = []

    with torch.inference_mode():
        for sid, title, rel_video, start_s in SCENES:
            vpath = REPO_ROOT / rel_video
            if not vpath.is_file():
                print(f"[SKIP] 视频不存在：{vpath}")
                continue

            scene_dir = images_root / sid
            scene_dir.mkdir(parents=True, exist_ok=True)
            clean_cache_path = scene_dir / "clean_full.png"

            clean_bgr = None if args.recompute_clean else _read_img_unicode(clean_cache_path)
            if clean_bgr is None:
                rem = remove_vehicles(
                    str(vpath),
                    start_time_s=start_s,
                    duration_s=args.duration,
                    align="auto",
                )
                clean_bgr = rem.image
                ok, buf = cv2.imencode(".png", clean_bgr)
                if ok:
                    buf.tofile(str(clean_cache_path))

            disp_bgr = _resize_fit(clean_bgr, max_w=args.max_width)
            if not (scene_dir / "clean.jpg").is_file() or args.recompute_clean:
                _save_jpg(scene_dir / "clean.jpg", disp_bgr, quality=92)

            pil_rgb = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
            torch.cuda.reset_peak_memory_stats()
            t_sam = time.perf_counter()
            img_in = processor(images=pil_rgb, return_tensors="pt")
            vis_emb = model.get_vision_features(
                pixel_values=img_in["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
            )

            prompts_stat: dict[str, Any] = {}
            for key, en_prompt, _, _, _ in PROMPT_SPECS:
                t_emb, mask = txt_cache[key]
                out = model(vision_embeds=vis_emb, text_embeds=t_emb, attention_mask=mask)
                q_scores = (
                    out.pred_logits[0].float().sigmoid() * out.presence_logits[0].float().sigmoid()
                ).cpu().numpy()
                pm = out.pred_masks[0].float().sigmoid().cpu().numpy()
                top_score = float(q_scores.max()) if q_scores.size else 0.0

                inst_img, kept_scores = _render_inst_clean(disp_bgr, pm, q_scores)
                _save_jpg(scene_dir / f"inst_{key}.jpg", inst_img, quality=90)

                prompts_stat[key] = {
                    "n_inst": len(kept_scores),
                    "top_score": round(top_score, 3),
                    "kept_scores": kept_scores[:5],
                }

            torch.cuda.synchronize()
            dt_sam = time.perf_counter() - t_sam
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"[{sid:10s}] 16词实例完成 {dt_sam:.2f}s ({peak_gb:.2f}GB)")

            scenes_data.append(
                {
                    "id": sid,
                    "title": title,
                    "video": rel_video,
                    "start_s": start_s,
                    "width": int(clean_bgr.shape[1]),
                    "height": int(clean_bgr.shape[0]),
                    "sam3_s": round(dt_sam, 2),
                    "peak_vram_gb": round(peak_gb, 2),
                    "prompts": prompts_stat,
                }
            )

    # 汇总 12 场景总览排行
    ranking: list[dict[str, Any]] = []
    n_sc = max(1, len(scenes_data))
    for key, en_prompt, zh_name, grp, tag in PROMPT_SPECS:
        hits = sum(1 for sc in scenes_data if sc["prompts"][key]["n_inst"] > 0)
        avg_top = sum(sc["prompts"][key]["top_score"] for sc in scenes_data) / n_sc
        avg_n = sum(sc["prompts"][key]["n_inst"] for sc in scenes_data) / n_sc
        ranking.append(
            {
                "key": key,
                "en": en_prompt,
                "zh": zh_name,
                "group": grp,
                "tag": tag,
                "hit_scenes": hits,
                "avg_top_score": round(avg_top, 3),
                "avg_n_inst": round(avg_n, 2),
            }
        )
    ranking.sort(key=lambda r: (r["group"], -r["hit_scenes"], -r["avg_top_score"]))

    print("\n=== 12 场景纯实例分割汇总 ===")
    for r in ranking:
        print(
            f"  [{r['group']:8s}] {r['en']:20s} ({r['zh']:6s}) | "
            f"命中 {r['hit_scenes']:2d}/{n_sc} | 平均最高分 {r['avg_top_score']*100:5.1f}% | 平均 {r['avg_n_inst']:4.2f} 块"
        )

    payload = {
        "version": int(time.time()),
        "prompts": [
            {"key": k, "en": en, "zh": zh, "group": grp, "tag": tag}
            for k, en, zh, grp, tag in PROMPT_SPECS
        ],
        "scenes": scenes_data,
        "ranking": ranking,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "index.html").write_text(_build_interactive_html(payload), encoding="utf-8")
    print(f"\n[SAM3 Inst Probe] 完成！打开网页：{(out_dir / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
