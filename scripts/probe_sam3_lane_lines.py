"""纯 SAM 3 标线识别多提示词能力摸底脚本（14 词 × 12 场景，零后处理）。

重点验证：
1. 通用标线提示词在白天、弯道、拥堵、大雾、夜间、雨天下的全量召回与边界锐度；
2. SAM 3 能否原生区分「实线 / 路边线（应急车道分界）」与「虚线」；
3. 语义模式（semantic_seg × presence）与实例模式（pred_masks）对细长标线的差异表现。

输出全中文高清交互对比页：_temp/sam3_lines_probe/index.html

用法：
    python scripts/probe_sam3_lane_lines.py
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
from vehicle_removal import remove_vehicles  # noqa: E402

# 14 个标线候选提示词：(内部键, 英文提示词, 中文说明, 分组, 子标签, 语义高亮BGR)
LINE_PROMPT_SPECS: tuple[tuple[str, str, str, str, str, tuple[int, int, int]], ...] = (
    # A. 通用标线
    ("road_lane_line", "road lane line", "车道线", "general", "通用", (0, 255, 255)),
    ("white_lane_line", "white lane line", "白色车道线", "general", "通用", (60, 255, 160)),
    ("white_lane_marking", "white lane marking", "白色车道标线", "general", "通用", (80, 255, 80)),
    ("road_marking", "road marking", "道路标线", "general", "通用", (255, 240, 40)),
    # B. 实线 / 应急车道边线
    ("solid_white_line", "solid white line", "白色实线", "solid", "实线", (40, 175, 255)),
    ("solid_lane_line", "solid lane line", "实线车道线", "solid", "实线", (50, 140, 255)),
    ("continuous_white_line", "continuous white line", "连续白线", "solid", "实线", (70, 195, 255)),
    ("road_edge_line", "road edge line", "道路边缘线", "solid", "路边线", (30, 110, 255)),
    ("shoulder_line", "shoulder line", "路肩边线", "solid", "路边线", (90, 135, 255)),
    # C. 虚线
    ("dashed_white_line", "dashed white line", "白色虚线", "dashed", "虚线", (255, 170, 40)),
    ("dashed_lane_line", "dashed lane line", "虚线车道线", "dashed", "虚线", (255, 200, 60)),
    ("broken_white_line", "broken white line", "断续白线", "dashed", "虚线", (255, 145, 70)),
    # D. 特殊标线
    ("yellow_lane_line", "yellow lane line", "黄色标线", "special", "黄线", (0, 220, 255)),
    ("chevron_road_marking", "chevron road marking", "鱼骨导流带", "special", "导流带", (235, 70, 255)),
)

# 12 个真实高速监控场景（与路肩评测完全同口径，自动复用去车缓存）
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
    (0, 255, 255),    # 亮黄
    (60, 255, 110),   # 亮绿
    (255, 230, 40),   # 亮青
    (45, 155, 255),   # 亮橙
    (245, 95, 255),   # 亮品红
    (255, 130, 110),  # 天蓝
    (110, 255, 210),  # 薄荷
    (95, 115, 255),   # 珊瑚红
    (180, 255, 70),   # 黄绿
    (255, 165, 215),  # 亮粉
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


def _render_line_sem(
    base_bgr: np.ndarray,
    sem_prob: np.ndarray,
    presence: float,
    color_bgr: tuple[int, int, int],
) -> tuple[np.ndarray, float]:
    """原样高亮语义标线（轻微压暗底图使细标线一眼可见，零形态学修补）。"""
    h, w = base_bgr.shape[:2]
    p = cv2.resize(sem_prob, (w, h), interpolation=cv2.INTER_LINEAR) * float(presence)
    vis = (base_bgr.astype(np.float32) * 0.55)
    alpha = np.clip((p - 0.15) / 0.55, 0.0, 1.0)[..., None] * 0.92
    col = np.array(color_bgr, dtype=np.float32)[None, None, :]
    vis = np.clip(vis * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)
    cov_pct = float(np.mean(p >= 0.40)) * 100.0
    return vis, round(cov_pct, 2)


def _render_line_inst(
    base_bgr: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    score_thresh: float = 0.25,
) -> tuple[np.ndarray, int, float]:
    """原样高亮实例标线（每条/每段独立实例涂不同亮色，不画遮挡标线的大字牌）。"""
    h, w = base_bgr.shape[:2]
    vis = (base_bgr.astype(np.float32) * 0.52).astype(np.uint8)
    order = np.argsort(scores)[::-1]
    top_score = float(scores[order[0]]) if order.size else 0.0
    n_kept = 0
    for idx in order:
        sc = float(scores[idx])
        if sc < score_thresh:
            break
        mr = cv2.resize(masks[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        if not np.any(mr):
            continue
        col = np.array(INST_PALETTE_BGR[n_kept % len(INST_PALETTE_BGR)], dtype=np.float32)
        vis[mr] = np.clip(vis[mr].astype(np.float32) * 0.15 + col * 0.85, 0, 255).astype(np.uint8)
        n_kept += 1
        if n_kept >= 80:
            break
    return vis, n_kept, round(top_score, 3)


def _build_interactive_html(data: dict[str, Any]) -> str:
    """生成全中文交互式标线提示词评测页。"""
    payload_json = json.dumps(data, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAM 3 标线识别多提示词能力评测（14 词 × 12 场景）</title>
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
    --purple: #e879f9;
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
  .row-label {{ font-size: 13px; font-weight: 600; color: var(--muted); min-width: 92px; }}
  .group-wrap {{ display: flex; flex-wrap: wrap; gap: 7px; flex: 1; }}
  .btn {{
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    border-radius: 7px; padding: 6px 10px; font-size: 13px; cursor: pointer;
    transition: all 0.12s ease; display: inline-flex; align-items: center; gap: 6px;
  }}
  .btn:hover {{ border-color: #4b617f; background: #233044; }}
  .btn.active {{ border-color: var(--accent); background: var(--accent-bg); color: #fff; font-weight: 600; }}
  .btn.solid.active {{ border-color: var(--orange); background: rgba(251, 146, 60, 0.20); }}
  .btn.dashed.active {{ border-color: var(--accent); background: rgba(56, 189, 248, 0.22); }}
  .btn.special.active {{ border-color: var(--purple); background: rgba(232, 121, 249, 0.20); }}
  .pill {{
    font-size: 11px; padding: 1px 6px; border-radius: 999px;
    background: rgba(255,255,255,0.08); color: var(--muted); font-weight: 500;
  }}
  .pill.high {{ background: rgba(74, 222, 128, 0.18); color: #86efac; }}
  .pill.mid {{ background: rgba(251, 191, 36, 0.18); color: #fde047; }}
  .pill.low {{ background: rgba(248, 113, 113, 0.15); color: #fca5a5; }}
  .divider {{ width: 1px; height: 22px; background: var(--border); margin: 0 4px; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 12px; font-size: 14px; min-width: 340px; cursor: pointer;
  }}
  .scene-info {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 10px; font-size: 13px; color: var(--muted);
  }}
  .scene-info b {{ color: var(--text); font-size: 15px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  @media (max-width: 1100px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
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
    margin: 18px 0 10px; font-size: 15px; font-weight: 700; color: #86efac;
    display: flex; align-items: center; gap: 8px;
  }}
  .section-title.orange {{ color: #fdba74; }}
  .section-title.blue {{ color: #7dd3fc; }}
  .section-title.purple {{ color: #f0abfc; }}
  .section-title span {{ font-size: 12px; font-weight: 400; color: var(--muted); }}
  .kbd {{
    font-size: 11px; color: var(--muted); background: var(--panel2);
    border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px;
  }}
  table {{
    width: 100%; border-collapse: collapse; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 13px;
  }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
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
      <h1>SAM 3 标线识别多提示词能力评测（零后处理，14 词 × 12 场景）</h1>
      <p class="subtitle">重点检验 SAM 3 能否精准识别标线，以及能否原生区分「实线 / 路边线」与「虚线」 · 点击任意大图可全屏放大</p>
    </div>
    <div class="legend">
      <span><b>语义模式</b>：所有命中的标线统一高亮（看全量召回最清楚）</span>
      <span><b>实例模式</b>：每条/每段标线涂不同颜色（看是否逐条分离）</span>
      <span><b>实线 vs 虚线并排</b>：直接把你选的两个词并排对照</span>
    </div>
  </header>

  <div class="bar">
    <div class="row">
      <span class="row-label">测试场景</span>
      <button class="btn" id="prevScene">← 上一个</button>
      <select id="sceneSelect"></select>
      <button class="btn" id="nextScene">下一个 →</button>
      <span style="margin-left:auto;font-size:12px;color:var(--muted);">
        快捷键：<span class="kbd">←</span>/<span class="kbd">→</span> 切场景 · <span class="kbd">M</span> 切语义/实例
      </span>
    </div>

    <div class="row">
      <span class="row-label">查看方式</span>
      <button class="btn active" data-view="compare_orig">① 原图对照切词</button>
      <button class="btn" data-view="solid_vs_dashed">② 实线 vs 虚线 专项并排</button>
      <button class="btn" data-view="compare_mode">③ 语义 vs 实例 并排</button>
      <button class="btn" data-view="grid_all">④ 14 词分组平铺</button>
      <button class="btn" data-view="ranking">⑤ 12 场景总览排行</button>

      <div class="divider"></div>
      <span class="row-label" id="modeLabel" style="min-width:64px;">输出模式</span>
      <button class="btn active" data-mode="sem" id="btnModeSem">语义模式（推荐看细线）</button>
      <button class="btn" data-mode="inst" id="btnModeInst">实例模式（逐条不同色）</button>
    </div>

    <div id="promptPicker">
      <div class="row" style="margin-top:4px;">
        <span class="row-label" style="color:#86efac;">A. 通用标线</span>
        <div class="group-wrap" id="grpGeneral"></div>
      </div>
      <div class="row" style="margin-top:6px;">
        <span class="row-label" style="color:#fdba74;">B. 实线/边线</span>
        <div class="group-wrap" id="grpSolid"></div>
      </div>
      <div class="row" style="margin-top:6px;">
        <span class="row-label" style="color:#7dd3fc;">C. 虚线</span>
        <div class="group-wrap" id="grpDashed"></div>
      </div>
      <div class="row" style="margin-top:6px;">
        <span class="row-label" style="color:#f0abfc;">D. 特殊标线</span>
        <div class="group-wrap" id="grpSpecial"></div>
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
  mode: "sem",
  promptKey: "solid_white_line",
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
function pillClass(v) {{ return v >= 0.65 ? "high" : (v >= 0.30 ? "mid" : "low"); }}

function imgCard(title, sub, src, badgeHtml = "") {{
  return `
    <div class="img-card">
      <div class="img-head">
        <div>
          <div class="img-title">${{title}}</div>
          ${{sub ? `<div class="img-sub">${{sub}}</div>` : ""}}
        </div>
        ${{badgeHtml}}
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
  if (e.key.toLowerCase() === "m") {{ state.mode = state.mode === "sem" ? "inst" : "sem"; render(); }}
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
document.querySelectorAll("[data-mode]").forEach(btn => {{
  btn.addEventListener("click", () => {{ state.mode = btn.dataset.mode; render(); }});
}});

function fillGroup(containerId, grp) {{
  const sc = DATA.scenes[state.sceneIdx];
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  DATA.prompts.filter(p => p.group === grp).forEach(p => {{
    const st = sc.prompts[p.key];
    const b = document.createElement("button");
    b.className = `btn ${{grp}}` + (state.promptKey === p.key ? " active" : "");
    const extra = state.mode === "inst" ? `${{st.n_inst}}条 · ${{pct(st.top_score)}}` : `把握 ${{pct(st.presence)}}`;
    b.innerHTML = `<span>${{p.zh}} <span style="color:var(--muted);font-weight:400;">(${{p.en}})</span></span>`
      + `<span class="pill ${{pillClass(st.presence)}}">${{extra}}</span>`;
    b.addEventListener("click", () => {{ state.promptKey = p.key; render(); }});
    el.appendChild(b);
  }});
}}

function render() {{
  const sc = DATA.scenes[state.sceneIdx];
  sceneSelect.value = state.sceneIdx;
  document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === state.view));
  document.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));

  const showMode = state.view !== "compare_mode" && state.view !== "ranking";
  document.getElementById("modeLabel").style.display = showMode ? "" : "none";
  document.getElementById("btnModeSem").style.display = showMode ? "" : "none";
  document.getElementById("btnModeInst").style.display = showMode ? "" : "none";

  const showPicker = state.view === "compare_orig" || state.view === "compare_mode";
  promptPicker.style.display = showPicker ? "" : "none";
  if (showPicker) {{
    fillGroup("grpGeneral", "general");
    fillGroup("grpSolid", "solid");
    fillGroup("grpDashed", "dashed");
    fillGroup("grpSpecial", "special");
  }}

  const vq = `?v=${{DATA.version}}`;

  if (state.view === "ranking") {{
    sceneInfo.innerHTML = `<div><b>全部 12 个场景标线提示词汇总排行榜</b></div>`;
    const groups = [
      ["general", "A. 通用标线排行", ""],
      ["solid", "B. 实线 / 路边线排行（应急车道分界重点）", "orange"],
      ["dashed", "C. 虚线排行（与实线区分度对照）", "blue"],
      ["special", "D. 特殊标线排行（黄线 / 鱼骨导流带）", "purple"],
    ];
    let html = "";
    groups.forEach(([grp, title, cls]) => {{
      const rows = DATA.ranking.filter(r => r.group === grp);
      html += `<div class="section-title ${{cls}}">${{title}}</div>`;
      html += `<table><thead><tr>
        <th>英文提示词</th><th>中文含义</th><th>类型</th>
        <th>语义把握≥50%场景数</th><th>平均把握度</th><th>实例平均检出段数</th><th>操作</th>
      </tr></thead><tbody>`;
      rows.forEach(r => {{
        html += `<tr>
          <td><b>${{r.en}}</b></td>
          <td>${{r.zh}}</td>
          <td><span class="pill">${{r.tag}}</span></td>
          <td><span class="pill ${{r.hit_sem_50 >= 9 ? 'high' : (r.hit_sem_50 >= 5 ? 'mid' : 'low')}}">${{r.hit_sem_50}} / ${{DATA.scenes.length}}</span></td>
          <td><b>${{pct(r.avg_presence)}}</b></td>
          <td>${{r.avg_n_inst}} 条/段</td>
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
    <div>SAM 3 推理（14 标线词合计）：<b>${{sc.sam3_s}}s</b> · 峰值显存：<b>${{sc.peak_vram_gb}} GB</b></div>
  `;

  if (state.view === "compare_orig") {{
    const pSpec = DATA.prompts.find(x => x.key === state.promptKey);
    const st = sc.prompts[state.promptKey];
    const modeName = state.mode === "sem" ? "语义模式" : "实例模式";
    const src = `images/${{sc.id}}/${{state.mode}}_${{pSpec.key}}.jpg${{vq}}`;
    const badge = state.mode === "sem"
      ? `<span class="pill ${{pillClass(st.presence)}}">把握度 ${{pct(st.presence)}} · 覆盖 ${{st.cov_pct}}%</span>`
      : `<span class="pill ${{pillClass(st.top_score)}}">检出 ${{st.n_inst}} 条/段 · 最高 ${{pct(st.top_score)}}</span>`;
    stage.innerHTML = `<div class="grid-2">
      ${{imgCard("去车原图（输入画面）", `原始分辨率 ${{sc.width}}×${{sc.height}}`, `images/${{sc.id}}/clean.jpg${{vq}}`)}}
      ${{imgCard(`${{modeName}} · ${{pSpec.zh}} [${{pSpec.tag}}]`, `提示词："${{pSpec.en}}"`, src, badge)}}
    </div>`;
  }} else if (state.view === "solid_vs_dashed") {{
    // 专项对比：通用标线 vs 白色实线 vs 道路边缘线 vs 白色虚线（一眼看清能否分清实线和虚线！）
    const modeName = state.mode === "sem" ? "语义模式" : "实例模式";
    const keys = ["white_lane_marking", "solid_white_line", "road_edge_line", "dashed_white_line", "shoulder_line", "chevron_road_marking"];
    const cards = keys.map(k => {{
      const p = DATA.prompts.find(x => x.key === k);
      const st = sc.prompts[k];
      const src = `images/${{sc.id}}/${{state.mode}}_${{k}}.jpg${{vq}}`;
      const badge = state.mode === "sem"
        ? `<span class="pill ${{pillClass(st.presence)}}">把握 ${{pct(st.presence)}}</span>`
        : `<span class="pill ${{pillClass(st.top_score)}}">${{st.n_inst}}段 · ${{pct(st.top_score)}}</span>`;
      return imgCard(`${{p.zh}} (${{p.tag}})`, `提示词："${{p.en}}"`, src, badge);
    }}).join("");
    stage.innerHTML = `
      <div class="section-title orange">专项对比：通用标线 vs 实线/边线 vs 虚线 vs 导流带 <span>当前模式：${{modeName}}</span></div>
      <div class="grid-3">${{cards}}</div>
    `;
  }} else if (state.view === "compare_mode") {{
    const pSpec = DATA.prompts.find(x => x.key === state.promptKey);
    const st = sc.prompts[state.promptKey];
    stage.innerHTML = `<div class="grid-3">
      ${{imgCard("① 去车原图", "原始输入画面", `images/${{sc.id}}/clean.jpg${{vq}}`)}}
      ${{imgCard(`② 语义模式 · ${{pSpec.zh}}`, `提示词："${{pSpec.en}}"`, `images/${{sc.id}}/sem_${{pSpec.key}}.jpg${{vq}}`, `<span class="pill ${{pillClass(st.presence)}}">把握度 ${{pct(st.presence)}}</span>`)}}
      ${{imgCard(`③ 实例模式 · ${{pSpec.zh}}`, `提示词："${{pSpec.en}}"`, `images/${{sc.id}}/inst_${{pSpec.key}}.jpg${{vq}}`, `<span class="pill ${{pillClass(st.top_score)}}">${{st.n_inst}} 条/段</span>`)}}
    </div>`;
  }} else {{
    const modeName = state.mode === "sem" ? "语义模式" : "实例模式";
    const makeCards = (grp) => DATA.prompts.filter(p => p.group === grp).map(p => {{
      const st = sc.prompts[p.key];
      const src = `images/${{sc.id}}/${{state.mode}}_${{p.key}}.jpg${{vq}}`;
      const badge = state.mode === "sem"
        ? `<span class="pill ${{pillClass(st.presence)}}">把握 ${{pct(st.presence)}}</span>`
        : `<span class="pill ${{pillClass(st.top_score)}}">${{st.n_inst}}段 · ${{pct(st.top_score)}}</span>`;
      return imgCard(`${{p.zh}}`, `提示词："${{p.en}}"`, src, badge);
    }}).join("");

    stage.innerHTML = `
      <div class="section-title">A. 通用标线 <span>当前模式：${{modeName}}</span></div>
      <div class="grid-3">
        ${{imgCard("去车原图（参考）", "无叠加", `images/${{sc.id}}/clean.jpg${{vq}}`)}}
        ${{makeCards("general")}}
      </div>
      <div class="section-title orange">B. 实线 / 路边线 <span>重点看能否排除虚线、只留实线</span></div>
      <div class="grid-3">${{makeCards("solid")}}</div>
      <div class="section-title blue">C. 虚线 <span>重点看能否排除实线、只留虚线</span></div>
      <div class="grid-3">${{makeCards("dashed")}}</div>
      <div class="section-title purple">D. 特殊标线（黄线 / 鱼骨导流带）</div>
      <div class="grid-3">${{makeCards("special")}}</div>
    `;
  }}
}}

render();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯 SAM 3 标线识别多提示词评测脚本")
    parser.add_argument("--duration", type=float, default=4.0, help="去车窗口时长（秒）")
    parser.add_argument("--max-width", type=int, default=960, help="展示图最大宽度")
    parser.add_argument("--model-path", type=str, default=None, help="SAM 3 本地权重目录")
    parser.add_argument(
        "--clean-cache-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_shoulder_probe" / "images",
        help="已有去车图缓存目录（命中则跳过重复去车）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_lines_probe",
        help="输出目录",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    images_root = out_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    model_path = resolve_sam3_model_path(args.model_path)

    print(f"[SAM3 Lines Probe] 加载模型：{model_path} ...")
    t_load = time.perf_counter()
    processor = Sam3Processor.from_pretrained(model_path)
    model = Sam3Model.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()

    txt_cache: dict[str, tuple[Any, Any]] = {}
    with torch.inference_mode():
        for key, en_prompt, _, _, _, _ in LINE_PROMPT_SPECS:
            ti = processor(text=en_prompt, return_tensors="pt")
            ids = ti["input_ids"].to("cuda")
            mask = ti["attention_mask"].to("cuda")
            t_emb = model.get_text_features(input_ids=ids, attention_mask=mask, return_dict=True)
            txt_cache[key] = (t_emb, mask)
    print(f"[SAM3 Lines Probe] 模型就绪 ({time.perf_counter() - t_load:.2f}s) | 共 {len(LINE_PROMPT_SPECS)} 个标线词")

    scenes_data: list[dict[str, Any]] = []

    with torch.inference_mode():
        for sid, title, rel_video, start_s in SCENES:
            vpath = REPO_ROOT / rel_video
            if not vpath.is_file():
                print(f"[SKIP] 视频不存在：{vpath}")
                continue

            scene_dir = images_root / sid
            scene_dir.mkdir(parents=True, exist_ok=True)

            # 优先复用已有去车缓存
            cache_cand = args.clean_cache_dir / sid / "clean_full.png"
            local_cache = scene_dir / "clean_full.png"
            clean_bgr = _read_img_unicode(local_cache) or _read_img_unicode(cache_cand)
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
                    buf.tofile(str(local_cache))

            disp_bgr = _resize_fit(clean_bgr, max_w=args.max_width)
            _save_jpg(scene_dir / "clean.jpg", disp_bgr, quality=92)

            pil_rgb = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
            torch.cuda.reset_peak_memory_stats()
            t_sam = time.perf_counter()
            img_in = processor(images=pil_rgb, return_tensors="pt")
            vis_emb = model.get_vision_features(
                pixel_values=img_in["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
            )

            prompts_stat: dict[str, Any] = {}
            for key, en_prompt, _, _, _, color_bgr in LINE_PROMPT_SPECS:
                t_emb, mask = txt_cache[key]
                out = model(vision_embeds=vis_emb, text_embeds=t_emb, attention_mask=mask)
                sem_sig = out.semantic_seg[0, 0].float().sigmoid().cpu().numpy()
                pres = float(out.presence_logits.float().sigmoid().max().item())
                q_scores = (
                    out.pred_logits[0].float().sigmoid() * out.presence_logits[0].float().sigmoid()
                ).cpu().numpy()
                pm = out.pred_masks[0].float().sigmoid().cpu().numpy()

                sem_img, cov_pct = _render_line_sem(disp_bgr, sem_sig, pres, color_bgr)
                inst_img, n_inst, top_sc = _render_line_inst(disp_bgr, pm, q_scores)
                _save_jpg(scene_dir / f"sem_{key}.jpg", sem_img, quality=90)
                _save_jpg(scene_dir / f"inst_{key}.jpg", inst_img, quality=90)

                prompts_stat[key] = {
                    "presence": round(pres, 3),
                    "cov_pct": cov_pct,
                    "n_inst": n_inst,
                    "top_score": top_sc,
                }

            torch.cuda.synchronize()
            dt_sam = time.perf_counter() - t_sam
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"[{sid:10s}] 14词完成 {dt_sam:.2f}s ({peak_gb:.2f}GB)")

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

    # 汇总 12 场景排行
    ranking: list[dict[str, Any]] = []
    n_sc = max(1, len(scenes_data))
    for key, en_prompt, zh_name, grp, tag, _ in LINE_PROMPT_SPECS:
        hit50 = sum(1 for sc in scenes_data if sc["prompts"][key]["presence"] >= 0.50)
        avg_pres = sum(sc["prompts"][key]["presence"] for sc in scenes_data) / n_sc
        avg_inst = sum(sc["prompts"][key]["n_inst"] for sc in scenes_data) / n_sc
        ranking.append(
            {
                "key": key,
                "en": en_prompt,
                "zh": zh_name,
                "group": grp,
                "tag": tag,
                "hit_sem_50": hit50,
                "avg_presence": round(avg_pres, 3),
                "avg_n_inst": round(avg_inst, 1),
            }
        )
    ranking.sort(key=lambda r: (r["group"], -r["hit_sem_50"], -r["avg_presence"]))

    print("\n=== 12 场景标线提示词汇总 ===")
    for r in ranking:
        print(
            f"  [{r['group']:7s}] {r['en']:22s} ({r['zh']:6s}) | "
            f"把握≥50%: {r['hit_sem_50']:2d}/{n_sc} | 平均把握 {r['avg_presence']*100:5.1f}% | 平均 {r['avg_n_inst']:4.1f} 段"
        )

    payload = {
        "version": int(time.time()),
        "prompts": [
            {"key": k, "en": en, "zh": zh, "group": grp, "tag": tag}
            for k, en, zh, grp, tag, _ in LINE_PROMPT_SPECS
        ],
        "scenes": scenes_data,
        "ranking": ranking,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "index.html").write_text(_build_interactive_html(payload), encoding="utf-8")
    print(f"\n[SAM3 Lines Probe] 完成！打开网页：{(out_dir / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
