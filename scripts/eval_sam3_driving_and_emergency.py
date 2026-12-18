"""基于 SAM 3 三步法的「不同行车区域 + 应急区域」分割原型（12 场景批量验收）。

核心三步（零老式消失点/复杂形态学，单帧仅跑 1 次 SAM 3 视觉编码）：
1. 分路：SAM 3 实例模式问 `highway`，直接得到左幅、右幅、匝道等独立路幅；
2. 找外侧长实线：SAM 3 实例模式问 `white lane line`，按单一实例纵向跨度天然区分
   长实线 vs 短虚线，在每条路的外侧找出满足合理宽度的应急车道分界实线；
3. 一刀切开：沿该长实线的光滑曲线把路幅切成「普通行车区域」与「应急区域」；
   若严重拥堵遮断实线，则用 SAM 3 `asphalt shoulder` 实例兜底切出应急区域；
   若既无外侧长实线也无高分路肩，则干净判定“无应急区域”。

输出高清全中文交互验收页：_temp/sam3_driving_emergency_eval/index.html

用法：
    python scripts/eval_sam3_driving_and_emergency.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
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

PROMPTS: tuple[str, ...] = (
    "highway",
    "white lane line",
    "asphalt shoulder",
    "chevron road marking",
)

SCENES: tuple[tuple[str, str, str, float], ...] = (
    ("demo_std", "基准样例：双幅四车道 + 双侧应急车道", "数据/2ff115755a10c2c17b7e0ea7fc6c8d12.mp4", 0.0),
    ("5_day", "5.mp4：白天窄绿化带双幅 + 应急车道", "数据/测试数据/5.mp4", 10.0),
    ("6_curve", "6.mp4：龙门架弯道双幅 + 应急车道", "数据/测试数据/6.mp4", 10.0),
    ("9_jam", "9.mp4：严重拥堵 + 服务区 + 应急车道", "数据/测试数据/9.mp4", 10.0),
    ("mix_s1", "混流1-机位1：双幅 + 水泥分流岛 + 匝道", "数据/测试数据/数车混流测试1.mp4", 10.0),
    ("mix_s2", "混流1-机位2：鱼骨导流带 + 大树 + 应急车道", "数据/测试数据/数车混流测试1.mp4", 800.0),
    ("mix_s3", "混流1-机位3：大雾 + 跨线桥", "数据/测试数据/数车混流测试1.mp4", 1400.0),
    ("hs01_ramp", "素材01：高速互通匝道 + 导流区", "数据/高速监控素材/01_高速互通匝道_导流区监控.mp4", 0.0),
    ("hs08_day6", "素材08：白天双向六车道俯视（无应急车道）", "数据/高速监控素材/08_高速直道_白天双向六车道俯视.mp4", 0.0),
    ("hs10_night", "素材10：夜间四车道俯视", "数据/高速监控素材/10_高速直道_夜间四车道俯视.mp4", 0.0),
    ("hs17_rain", "素材17：雨天湿地缓行俯视", "数据/高速监控素材/17_高速直道_雨天湿地缓行俯视.mp4", 0.0),
    ("hs22_g60", "素材22：1080p G60 杭金衢高速主线", "数据/高速监控素材/22_高速主线_1080pG60杭金衢高速_固定监控.mp4", 0.0),
)

# 不同行车区域配色（冷色调，BGR），应急区域统一使用亮橙色形成强烈视觉对比
DRIVING_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (235, 130, 35),   # 路1：蓝
    (65, 190, 75),    # 路2：绿
    (195, 200, 45),   # 路3：青
    (215, 95, 205),   # 路4：紫
    (235, 175, 70),   # 路5：浅蓝
)
EMERGENCY_COLOR_BGR = (30, 145, 255)  # 统一亮橙色：应急区域
GORE_COLOR_BGR = (210, 60, 230)       # 品红：鱼骨导流带（参考标记）


@dataclass
class RoadSliceResult:
    road_idx: int
    road_mask: np.ndarray            # bool (H, W)
    driving_mask: np.ndarray         # bool (H, W)
    emergency_masks: list[tuple[str, np.ndarray]]  # [(side, bool mask), ...]
    cut_curves: list[tuple[str, np.ndarray]]       # [(side, (N, 2) float64), ...]
    methods: list[str]
    road_score: float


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


def _upsample_masks(masks: np.ndarray, scores: np.ndarray, h: int, w: int, thresh: float, limit: int = 80) -> list[tuple[np.ndarray, float]]:
    order = np.argsort(scores)[::-1]
    out: list[tuple[np.ndarray, float]] = []
    for idx in order:
        sc = float(scores[idx])
        if sc < thresh:
            break
        m = cv2.resize(masks[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        if np.any(m):
            out.append((m, sc))
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# 第 1 步：整理独立路幅实例（去重、清碎片、处理死堵车队碎块、标注左右并行关系）
# ---------------------------------------------------------------------------


def _extract_road_instances(
    hw_insts: list[tuple[np.ndarray, float]],
    hw_sem: np.ndarray,
    hw_pres: float,
    sh_insts: list[tuple[np.ndarray, float]],
    h: int,
    w: int,
) -> tuple[list[tuple[np.ndarray, float]], dict[int, set[str]]]:
    """返回 [(road_mask, score), ...]（按从左到右排序）及每条路允许检查应急车道的侧别。"""
    min_area = int(0.012 * h * w)
    # 1) 过滤极小碎片并做基于覆盖率的 NMS 去重
    candidates: list[tuple[np.ndarray, float]] = []
    for m, sc in hw_insts:
        area = int(np.count_nonzero(m))
        if area < min_area or sc < 0.30:
            continue
        # 剔除被更高分实例覆盖 > 55% 的子块（例如 demo_std 中重叠在主路里的低分碎片）
        dup = False
        for km, _ in candidates:
            inter = int(np.count_nonzero(m & km))
            if inter / float(max(1, min(area, int(np.count_nonzero(km))))) > 0.50:
                dup = True
                break
        if not dup:
            candidates.append((m, sc))

    # 2) 特殊处理严重拥堵被车辆切碎的场景（如 9_jam：实例数 >= 5 且多数分数偏低）
    # 利用语义连通域把被静止车割裂但属于同一路幅的碎片归并回同一物理路幅
    if len(candidates) >= 5:
        sem_bin = ((hw_sem * hw_pres) >= 0.42).astype(np.uint8)
        # 轻度纵向闭运算仅桥接路面内静止车辆空洞，不横向跨越护栏
        k_vert = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 19))
        sem_bridged = cv2.morphologyEx(sem_bin, cv2.MORPH_CLOSE, k_vert)
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(sem_bridged, connectivity=8)
        merged: list[tuple[np.ndarray, float]] = []
        for cid in range(1, num_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < min_area:
                continue
            cc_mask = labels == cid
            # 汇总落在该连通域内的最高实例分数
            best_sc = 0.0
            for m, sc in candidates:
                if np.count_nonzero(m & cc_mask) > 0.3 * np.count_nonzero(m):
                    best_sc = max(best_sc, sc)
            if best_sc >= 0.30:
                merged.append((cc_mask, best_sc))
        if 1 <= len(merged) <= 4:
            candidates = merged

    # 3) 若某条路外侧紧贴着一个独立高分 asphalt shoulder 实例（例如 hs01_ramp / hs22_g60 / 5_day），
    #    a) 先把被 highway 拆成独立碎块的纯路肩吸收回主路；
    #    b) 再把落在路幅外缘、紧贴路幅的 asphalt shoulder 实例也并入路幅外轮廓，
    #       保证“外侧实线 + 外侧应急带”都在完整路幅内，便于第 2 步顺着实线精准一刀切开。
    shoulder_union = np.zeros((h, w), dtype=bool)
    for sm, ssc in sh_insts:
        if ssc >= 0.30:
            shoulder_union |= sm

    pure_roads: list[tuple[np.ndarray, float]] = []
    orphan_shoulders: list[np.ndarray] = []
    for m, sc in candidates:
        area = int(np.count_nonzero(m))
        sh_ov = int(np.count_nonzero(m & shoulder_union)) / float(max(1, area))
        if sh_ov >= 0.65 and area < int(0.12 * h * w) and len(candidates) >= 2:
            orphan_shoulders.append(m)
        else:
            pure_roads.append((m, sc))

    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    if pure_roads and orphan_shoulders:
        for om in orphan_shoulders:
            om_dil = cv2.dilate(om.astype(np.uint8), dil_k, iterations=1) > 0
            best_i, best_touch = -1, 0
            for i, (rm, _) in enumerate(pure_roads):
                touch = int(np.count_nonzero(om_dil & rm))
                if touch > best_touch:
                    best_touch = touch
                    best_i = i
            if best_i >= 0 and best_touch >= 30:
                rm, rsc = pure_roads[best_i]
                pure_roads[best_i] = (rm | om, rsc)

    # 将紧贴某条路外缘的独立 asphalt shoulder 补并进该路幅（避免 highway 掩码停在白实线上漏掉应急车道）
    if pure_roads:
        for sm, ssc in sh_insts:
            if ssc < 0.30:
                continue
            sm_area = int(np.count_nonzero(sm))
            if sm_area < 200 or sm_area > int(0.15 * h * w):
                continue
            sm_dil = cv2.dilate(sm.astype(np.uint8), dil_k, iterations=1) > 0
            touches = [int(np.count_nonzero(sm_dil & rm)) for rm, _ in pure_roads]
            best_i = int(np.argmax(touches))
            if touches[best_i] >= 30:
                # 若不大量重叠在另一条无关道路上，则吸收进最邻近主路
                other_ov = sum(
                    int(np.count_nonzero(sm & rm))
                    for idx_r, (rm, _) in enumerate(pure_roads)
                    if idx_r != best_i
                )
                if other_ov < 0.35 * sm_area:
                    rm, rsc = pure_roads[best_i]
                    pure_roads[best_i] = (rm | sm, rsc)

    # 4) 按下半段中心 x 从左到右排序
    def _center_x(mask: np.ndarray) -> float:
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return 0.0
        y_cut = float(np.percentile(ys, 55))
        sel = xs[ys >= y_cut]
        return float(np.median(sel)) if sel.size else float(np.median(xs))

    pure_roads.sort(key=lambda item: _center_x(item[0]))

    # 5) 按实际邻接关系推断中央隔离带侧别：
    #    若道路 i 右侧紧邻另一条道路 j（共享行横向间隙 < 14% 画宽），则 i 的右侧与 j 的左侧为中央隔离带侧，
    #    默认不作为应急车道——除非该侧存在高置信度 asphalt shoulder (>= 0.45) 明确确认（如混流1机位1主路右侧）。
    allowed: dict[int, set[str]] = {i: {"left", "right"} for i in range(len(pure_roads))}
    if len(pure_roads) >= 2:
        bounds = [_road_row_bounds(m) for m, _ in pure_roads]
        for i in range(len(pure_roads)):
            yt_i, yb_i, xl_i, xr_i = bounds[i]
            for j in range(len(pure_roads)):
                if i == j:
                    continue
                yt_j, yb_j, xl_j, xr_j = bounds[j]
                y0 = max(yt_i, yt_j)
                y1 = min(yb_i, yb_j)
                min_h = max(1, min(yb_i - yt_i + 1, yb_j - yt_j + 1))
                if (y1 - y0 + 1) < 0.30 * min_h:
                    continue
                # 检查 j 是否紧邻在 i 的右侧
                gaps = xl_j[y0 : y1 + 1] - xr_i[y0 : y1 + 1]
                valid_g = gaps[~np.isnan(gaps)]
                if valid_g.size < 10:
                    continue
                med_gap = float(np.median(valid_g))
                if -0.02 * w <= med_gap <= 0.14 * w:
                    # 除非高分路肩明确落在该侧，否则屏蔽中央隔离带侧
                    def _has_strong_shoulder_on_side(r_idx: int, side_name: str) -> bool:
                        rm_c = pure_roads[r_idx][0]
                        yt_c, yb_c, xl_c, xr_c = bounds[r_idx]
                        for sm, ssc in sh_insts:
                            if ssc < 0.45:
                                continue
                            inter = sm & rm_c
                            if int(np.count_nonzero(inter)) < 250:
                                continue
                            ys_s, xs_s = np.nonzero(inter)
                            ys_s = np.clip(ys_s, yt_c, yb_c)
                            u_s = float(np.median((xs_s - xl_c[ys_s]) / np.maximum(1.0, xr_c[ys_s] - xl_c[ys_s])))
                            if (side_name == "right" and u_s >= 0.68) or (side_name == "left" and u_s <= 0.32):
                                return True
                        return False

                    if not _has_strong_shoulder_on_side(i, "right"):
                        allowed[i].discard("right")
                    if not _has_strong_shoulder_on_side(j, "left"):
                        allowed[j].discard("left")

    return pure_roads, allowed


# ---------------------------------------------------------------------------
# 第 2~3 步：在每条路内部找外侧长实线 → 光滑拟合一刀劈开（+ asphalt shoulder 兜底）
# ---------------------------------------------------------------------------


def _road_row_bounds(road_mask: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
    h, w = road_mask.shape
    ys = np.flatnonzero(np.any(road_mask, axis=1))
    y_top, y_bot = int(ys[0]), int(ys[-1])
    xl = np.full(h, np.nan, dtype=np.float64)
    xr = np.full(h, np.nan, dtype=np.float64)
    for y in range(y_top, y_bot + 1):
        xs = np.flatnonzero(road_mask[y])
        if xs.size:
            xl[y] = float(xs[0])
            xr[y] = float(xs[-1])
    # 线性插补个别空行
    valid = np.flatnonzero(~np.isnan(xl))
    if valid.size >= 2:
        all_y = np.arange(y_top, y_bot + 1)
        xl[y_top : y_bot + 1] = np.interp(all_y, valid, xl[valid])
        xr[y_top : y_bot + 1] = np.interp(all_y, valid, xr[valid])
    return y_top, y_bot, xl, xr


def _extract_line_center_pts(line_mask: np.ndarray, step: int = 2) -> tuple[np.ndarray, np.ndarray]:
    ys_rows = np.flatnonzero(np.any(line_mask, axis=1))
    if ys_rows.size == 0:
        return np.empty(0), np.empty(0)
    ys_out, xs_out = [], []
    for y in range(int(ys_rows[0]), int(ys_rows[-1]) + 1, step):
        xs = np.flatnonzero(line_mask[y])
        if xs.size:
            ys_out.append(float(y))
            xs_out.append(float(np.mean(xs)))
    return np.array(ys_out, dtype=np.float64), np.array(xs_out, dtype=np.float64)


def _fit_cut_curve_x_of_y(
    ys_obs: np.ndarray,
    xs_obs: np.ndarray,
    y_top: int,
    y_bot: int,
    xl: np.ndarray,
    xr: np.ndarray,
    w: int,
) -> np.ndarray:
    """用观测到的实线点列拟合全路幅高度的平滑切分曲线 x_cut(y)（含弯道支持与两端自然跟随 u）。"""
    ys_full = np.arange(y_top, y_bot + 1, dtype=np.float64)
    if ys_obs.size < 4:
        return np.full_like(ys_full, float(np.median(xs_obs)) if xs_obs.size else 0.0)

    y_min_o, y_max_o = float(ys_obs.min()), float(ys_obs.max())
    span_o = max(1.0, y_max_o - y_min_o)
    t_mid = 0.5 * (y_min_o + y_max_o)
    t_half = max(1.0, 0.5 * span_o)
    u_t = (ys_obs - t_mid) / t_half

    deg = 2 if (ys_obs.size >= 14 and span_o >= 60.0) else 1
    X = np.column_stack([np.ones_like(u_t), u_t] + ([u_t * u_t] if deg == 2 else []))
    reg = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    if deg == 2:
        reg[2, 2] = 1.5
    reg += 1e-6 * np.eye(deg + 1)

    # Huber IRLS 抗个别标线毛刺
    wts = np.ones_like(xs_obs)
    coeffs = np.zeros(deg + 1)
    for _ in range(4):
        Xw = X * wts[:, None]
        coeffs = np.linalg.lstsq(Xw.T @ X + reg, Xw.T @ xs_obs, rcond=None)[0]
        r = np.abs(xs_obs - X @ coeffs)
        wts = np.where(r <= 6.0, 1.0, 6.0 / np.maximum(r, 1e-6))

    def _eval(yv: np.ndarray) -> np.ndarray:
        uu = (yv - t_mid) / t_half
        if deg == 1:
            return coeffs[0] + coeffs[1] * uu
        return coeffs[0] + coeffs[1] * uu + coeffs[2] * uu * uu

    x_full = _eval(ys_full)

    # 观测区间外（如远景顶段或近景底角），用末端实线的归一化比例 u 平滑跟随路幅边界，防止二次项外推跑飞
    obs_y_int = np.clip(np.round(ys_obs).astype(int), y_top, y_bot)
    obs_rw = np.maximum(1.0, xr[obs_y_int] - xl[obs_y_int])
    obs_u = (xs_obs - xl[obs_y_int]) / obs_rw

    above = ys_full < y_min_o
    if np.any(above):
        u_head = float(np.median(obs_u[ys_obs <= y_min_o + 0.15 * span_o]))
        y_a_int = ys_full[above].astype(int)
        x_u_a = xl[y_a_int] + u_head * (xr[y_a_int] - xl[y_a_int])
        # 在衔接处平滑过渡
        blend = np.clip((y_min_o - ys_full[above]) / 40.0, 0.0, 1.0)
        x_full[above] = (1.0 - blend) * x_full[above] + blend * x_u_a

    below = ys_full > y_max_o
    if np.any(below):
        u_tail = float(np.median(obs_u[ys_obs >= y_max_o - 0.15 * span_o]))
        y_b_int = ys_full[below].astype(int)
        x_u_b = xl[y_b_int] + u_tail * (xr[y_b_int] - xl[y_b_int])
        blend = np.clip((ys_full[below] - y_max_o) / 40.0, 0.0, 1.0)
        x_full[below] = (1.0 - blend) * x_full[below] + blend * x_u_b

    return np.clip(x_full, 0.0, float(w - 1))


def _slice_single_road(
    road_idx: int,
    road_mask: np.ndarray,
    road_score: float,
    allowed_sides: set[str],
    line_insts: list[tuple[np.ndarray, float]],
    sh_insts: list[tuple[np.ndarray, float]],
    gore_mask: np.ndarray,
) -> RoadSliceResult:
    """对单条独立路幅，按「外侧长实线一刀切 + asphalt shoulder 兜底」划分行车区与应急区。"""
    h, w = road_mask.shape
    y_top, y_bot, xl, xr = _road_row_bounds(road_mask)
    road_h = max(1.0, float(y_bot - y_top + 1))

    # 允许轻微外扩 6px 捕获紧贴路缘的实线
    road_dil = cv2.dilate(
        road_mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 7)),
        iterations=1,
    ) > 0

    # 1) 收集落在本条路内的标线实例，并按单一实例跨度分为「实线候选」与「虚线」
    seg_records: list[dict[str, Any]] = []
    dashed_u_list: list[float] = []

    for lm, lsc in line_insts:
        area = int(np.count_nonzero(lm))
        if area < 15:
            continue
        in_road = int(np.count_nonzero(lm & road_dil))
        if in_road / float(area) < 0.45:
            continue
        # 剔除落在鱼骨导流带内的斜纹（不把鱼骨带当应急车道实线）
        if np.any(gore_mask) and int(np.count_nonzero(lm & gore_mask)) / float(area) > 0.40:
            continue

        ys_o, xs_o = _extract_line_center_pts(lm & road_dil, step=2)
        if ys_o.size < 3:
            continue
        span_y = float(ys_o.max() - ys_o.min())
        span_x = float(xs_o.max() - xs_o.min())
        arc = float(np.hypot(span_x, span_y))
        span_ratio = span_y / road_h

        y_int = np.clip(np.round(ys_o).astype(int), y_top, y_bot)
        rw_at = np.maximum(1.0, xr[y_int] - xl[y_int])
        us = (xs_o - xl[y_int]) / rw_at
        u_med = float(np.median(us))
        # 过滤横向文字/横线（例如停止线、箭头横杠）
        if span_y < 14.0 and span_x > 1.8 * max(1.0, span_y):
            continue

        if span_ratio < 0.16 and arc < 0.22 * road_h and area >= 45:
            dashed_u_list.append(u_med)
        seg_records.append(
            {
                "ys": ys_o,
                "xs": xs_o,
                "us": us,
                "u_med": u_med,
                "y_min": float(ys_o.min()),
                "y_max": float(ys_o.max()),
                "span_ratio": span_ratio,
                "arc": arc,
                "score": lsc,
            }
        )

    # 2) 对纵向跨度 >= 0.20 的较长实线段，若共线且相邻（同一 u 且间隙小），合并成完整长实线
    long_segs = [s for s in seg_records if s["span_ratio"] >= 0.20 or s["arc"] >= 0.28 * road_h]
    long_segs.sort(key=lambda s: s["span_ratio"], reverse=True)
    chains: list[dict[str, Any]] = []
    for seg in long_segs:
        merged = False
        for ch in chains:
            if abs(seg["u_med"] - ch["u_med"]) <= 0.045:
                # 仅在垂直无大幅重叠或衔接合理时合并
                ch["ys"] = np.concatenate([ch["ys"], seg["ys"]])
                ch["xs"] = np.concatenate([ch["xs"], seg["xs"]])
                ch["us"] = np.concatenate([ch["us"], seg["us"]])
                ch["u_med"] = float(np.median(ch["us"]))
                ch["y_min"] = float(ch["ys"].min())
                ch["y_max"] = float(ch["ys"].max())
                ch["max_single_span"] = max(ch["max_single_span"], seg["span_ratio"])
                ch["total_span"] = (ch["y_max"] - ch["y_min"]) / road_h
                ch["score"] = max(ch["score"], seg["score"])
                merged = True
                break
        if not merged:
            chains.append(
                {
                    "ys": seg["ys"].copy(),
                    "xs": seg["xs"].copy(),
                    "us": seg["us"].copy(),
                    "u_med": seg["u_med"],
                    "y_min": seg["y_min"],
                    "y_max": seg["y_max"],
                    "max_single_span": seg["span_ratio"],
                    "total_span": seg["span_ratio"],
                    "score": seg["score"],
                }
            )

    # 3) 计算高分 asphalt shoulder 在路幅内的掩码（用于交叉验证与拥堵兜底）
    sh_masks_in_road: list[tuple[np.ndarray, float]] = []
    for sm, ssc in sh_insts:
        if ssc < 0.30:
            continue
        sm_in = sm & road_dil
        if int(np.count_nonzero(sm_in)) >= 200:
            sh_masks_in_road.append((sm_in, ssc))

    # 4) 按允许的侧别（left / right）筛选「外侧应急车道分界长实线」
    selected_cuts: list[tuple[str, np.ndarray, np.ndarray, str]] = []  # (side, x_full, emerg_mask, method)
    ys_full = np.arange(y_top, y_bot + 1, dtype=np.int32)
    xx_grid = np.broadcast_to(np.arange(w, dtype=np.float64)[None, :], (h, w))

    # 下半段路幅宽度参考（用来排除紧贴护栏只有几像素宽的伪路肩）
    lower_y0 = int(y_top + 0.45 * road_h)
    med_lower_rw = float(np.median(xr[lower_y0 : y_bot + 1] - xl[lower_y0 : y_bot + 1]))

    for side in ("left", "right"):
        if side not in allowed_sides:
            continue

        side_cands: list[tuple[float, dict[str, Any]]] = []
        for ch in chains:
            # 必须是真正的长实线（单段至少跨 28% 路高，且合并总跨度 >= 35%）
            if ch["max_single_span"] < 0.28 and ch["total_span"] < 0.38:
                continue

            u_m = ch["u_med"]
            if side == "left":
                # 用 75 分位外侧宽度（避免斜向道路在画面左右边框被裁切时拉低整体中位数）
                outer_u = float(np.percentile(ch["us"], 75))
                if not (0.075 <= outer_u <= 0.38):
                    continue
                outer_dashes = sum(1 for du in dashed_u_list if du < u_m - 0.09)
                if outer_dashes >= 3:
                    continue
            else:
                outer_u = float(np.percentile(1.0 - ch["us"], 75))
                if not (0.075 <= outer_u <= 0.38):
                    continue
                outer_dashes = sum(1 for du in dashed_u_list if du > u_m + 0.09)
                if outer_dashes >= 3:
                    continue

            # 校验下半段实际外侧像素宽度 >= 16px（至少够停半辆车以上，排除极窄护栏边缘）
            outer_px_est = outer_u * med_lower_rw
            if outer_px_est < 16.0:
                continue

            # 越靠外侧（outer_u 越小但在合理区间内）且越长越优先
            priority = ch["total_span"] * 1.5 - outer_u * 1.2
            side_cands.append((priority, ch))

        if side_cands:
            side_cands.sort(key=lambda item: item[0], reverse=True)
            best_ch = side_cands[0][1]
            x_cut = _fit_cut_curve_x_of_y(best_ch["ys"], best_ch["xs"], y_top, y_bot, xl, xr, w)

            emerg_mask = np.zeros((h, w), dtype=bool)
            for idx_y, yy in enumerate(ys_full):
                if side == "left":
                    emerg_mask[yy] = road_mask[yy] & (xx_grid[yy] < x_cut[idx_y])
                else:
                    emerg_mask[yy] = road_mask[yy] & (xx_grid[yy] > x_cut[idx_y])

            # 校验切出的应急区面积占比合理（3%~38%，兼顾斜角画面边框裁切场景）
            ratio = float(np.count_nonzero(emerg_mask)) / float(max(1, np.count_nonzero(road_mask)))
            if 0.03 <= ratio <= 0.38:
                # 看 asphalt shoulder 是否也同步确认了这一侧
                confirmed = any(
                    np.count_nonzero(sm & emerg_mask) / float(max(1, np.count_nonzero(emerg_mask))) >= 0.25
                    for sm, _ in sh_masks_in_road
                )
                method = "实线切分+路肩确认" if confirmed else "外侧长实线切分"
                selected_cuts.append((side, x_cut, emerg_mask, method))
                continue

        # 兜底：若该侧没找到完整长实线（如严重拥堵遮线），检查是否有高分 asphalt shoulder 稳稳落在这一侧外缘
        best_sh: tuple[float, np.ndarray] | None = None
        for sm, ssc in sh_masks_in_road:
            if ssc < 0.35:
                continue
            ys_s, xs_s = np.nonzero(sm)
            if ys_s.size < 250:
                continue
            y_s_int = np.clip(ys_s, y_top, y_bot)
            u_s = float(np.median((xs_s - xl[y_s_int]) / np.maximum(1.0, xr[y_s_int] - xl[y_s_int])))
            span_s = float(ys_s.max() - ys_s.min()) / road_h
            area_r = float(np.count_nonzero(sm & road_mask)) / float(max(1, np.count_nonzero(road_mask)))
            if span_s < 0.22 or not (0.05 <= area_r <= 0.35):
                continue
            if (side == "left" and u_s <= 0.32) or (side == "right" and u_s >= 0.68):
                if best_sh is None or ssc > best_sh[0]:
                    best_sh = (ssc, sm & road_mask)

        if best_sh is not None:
            selected_cuts.append((side, np.empty(0), best_sh[1], f"路肩实例兜底({int(best_sh[0]*100)}%)"))

    # 汇总该条路的行车区与应急区
    total_emerg = np.zeros((h, w), dtype=bool)
    emerg_list: list[tuple[str, np.ndarray]] = []
    cut_curves: list[tuple[str, np.ndarray]] = []
    methods: list[str] = []

    for side, x_cut, em, m_txt in selected_cuts:
        total_emerg |= em
        emerg_list.append((side, em))
        methods.append(f"{'左' if side == 'left' else '右'}侧:{m_txt}")
        if x_cut.size == ys_full.size:
            pts = np.column_stack([x_cut, ys_full.astype(np.float64)])
            cut_curves.append((side, pts))

    driving_mask = road_mask & (~total_emerg)
    if not methods:
        methods.append("无应急区域")

    return RoadSliceResult(
        road_idx=road_idx,
        road_mask=road_mask,
        driving_mask=driving_mask,
        emergency_masks=emerg_list,
        cut_curves=cut_curves,
        methods=methods,
        road_score=road_score,
    )


# ---------------------------------------------------------------------------
# 可视化渲染与全中文交互报告
# ---------------------------------------------------------------------------


def _render_final_result(
    base_bgr: np.ndarray,
    slices: list[RoadSliceResult],
    gore_mask: np.ndarray,
) -> np.ndarray:
    """渲染最终「不同行车区域（蓝/绿/青） + 应急区域（亮橙） + 切分实线（亮黄白）」叠加图。"""
    vis = (base_bgr.astype(np.float32) * 0.65).astype(np.uint8)
    labels: list[dict[str, Any]] = []

    for sl in slices:
        col_d = DRIVING_PALETTE_BGR[sl.road_idx % len(DRIVING_PALETTE_BGR)]
        if np.any(sl.driving_mask):
            vis[sl.driving_mask] = np.clip(
                vis[sl.driving_mask].astype(np.float32) * 0.42 + np.array(col_d, dtype=np.float32) * 0.58,
                0,
                255,
            ).astype(np.uint8)
            cnts, _ = cv2.findContours(sl.driving_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col_d, 2, cv2.LINE_AA)
            ys, xs = np.nonzero(sl.driving_mask)
            y_cut = float(np.percentile(ys, 60))
            sel = ys >= y_cut
            cx = int(np.median(xs[sel])) if np.any(sel) else int(np.median(xs))
            cy = int(np.median(ys[sel])) if np.any(sel) else int(np.median(ys))
            labels.append(
                {
                    "text": f"行车区{sl.road_idx + 1}",
                    "x": max(6, min(vis.shape[1] - 96, cx - 38)),
                    "y": max(6, min(vis.shape[0] - 28, cy - 12)),
                    "size": 17,
                    "color": (255, 255, 255),
                    "box": (col_d[2], col_d[1], col_d[0]),
                    "box_alpha": 225,
                }
            )

        for side, em in sl.emergency_masks:
            if not np.any(em):
                continue
            vis[em] = np.clip(
                vis[em].astype(np.float32) * 0.35 + np.array(EMERGENCY_COLOR_BGR, dtype=np.float32) * 0.65,
                0,
                255,
            ).astype(np.uint8)
            cnts, _ = cv2.findContours(em.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (120, 215, 255), 2, cv2.LINE_AA)
            ys, xs = np.nonzero(em)
            y_cut = float(np.percentile(ys, 65))
            sel = ys >= y_cut
            cx = int(np.median(xs[sel])) if np.any(sel) else int(np.median(xs))
            cy = int(np.median(ys[sel])) if np.any(sel) else int(np.median(ys))
            labels.append(
                {
                    "text": f"应急{sl.road_idx + 1}",
                    "x": max(6, min(vis.shape[1] - 78, cx - 28)),
                    "y": max(6, min(vis.shape[0] - 28, cy - 12)),
                    "size": 15,
                    "color": (255, 255, 255),
                    "box": (EMERGENCY_COLOR_BGR[2], EMERGENCY_COLOR_BGR[1], EMERGENCY_COLOR_BGR[0]),
                    "box_alpha": 230,
                }
            )

        # 高亮切分实线（白底亮黄实线）
        for _, pts in sl.cut_curves:
            # 仅画落在路幅范围内的实线段
            in_pts = []
            for x_f, y_f in pts:
                xi, yi = int(round(x_f)), int(round(y_f))
                if 0 <= yi < sl.road_mask.shape[0] and 0 <= xi < sl.road_mask.shape[1]:
                    if sl.road_mask[yi, max(0, xi - 4) : min(sl.road_mask.shape[1], xi + 5)].any():
                        in_pts.append((xi, yi))
            if len(in_pts) >= 2:
                arr = np.array(in_pts, dtype=np.int32)
                cv2.polylines(vis, [arr], False, (20, 20, 20), 5, cv2.LINE_AA)
                cv2.polylines(vis, [arr], False, (0, 255, 255), 2, cv2.LINE_AA)

    if labels:
        vis = _draw_texts(vis, labels)
    return vis


def _render_debug_inputs(
    base_bgr: np.ndarray,
    roads: list[tuple[np.ndarray, float]],
    line_insts: list[tuple[np.ndarray, float]],
    sh_insts: list[tuple[np.ndarray, float]],
) -> np.ndarray:
    """渲染 SAM 3 三大原始线索叠图：半透明路幅 + 白色标线 + 品红路肩（便于定位任何异常）。"""
    vis = (base_bgr.astype(np.float32) * 0.55).astype(np.uint8)
    for i, (rm, _) in enumerate(roads):
        col = DRIVING_PALETTE_BGR[i % len(DRIVING_PALETTE_BGR)]
        vis[rm] = np.clip(vis[rm].astype(np.float32) * 0.65 + np.array(col, dtype=np.float32) * 0.35, 0, 255).astype(np.uint8)
    for sm, sc in sh_insts:
        if sc >= 0.30:
            vis[sm] = np.clip(vis[sm].astype(np.float32) * 0.45 + np.array([230, 80, 245], dtype=np.float32) * 0.55, 0, 255).astype(np.uint8)
    for lm, _ in line_insts:
        vis[lm] = (0, 255, 255)
    return vis


def _build_html(data: dict[str, Any]) -> str:
    payload_json = json.dumps(data, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAM 3 三步法最终验收：不同行车区域 + 应急区域</title>
<style>
  :root {{
    --bg: #0e131a; --panel: #161d27; --panel2: #1c2533; --border: #2a3648;
    --text: #eef3fa; --muted: #9aa9be; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }}
  .wrap {{ max-width: 1680px; margin: 0 auto; padding: 18px 22px 48px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
  }}
  h1 {{ margin: 0; font-size: 21px; }}
  .sub {{ margin: 4px 0 0; color: var(--muted); font-size: 13px; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
  }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
  .bar {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }}
  .btn {{
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    border-radius: 7px; padding: 6px 12px; font-size: 13px; cursor: pointer;
  }}
  .btn.active {{ border-color: var(--accent); background: rgba(56,189,248,0.18); font-weight: 600; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 12px; font-size: 14px; min-width: 340px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-bottom: 16px;
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 10px;
  }}
  .card-title {{ font-size: 15px; font-weight: 700; color: #bae6fd; }}
  .card-meta {{ font-size: 12px; color: var(--muted); }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  @media (max-width: 1100px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
  .img-box {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  .img-lbl {{ padding: 7px 10px; font-size: 13px; color: var(--muted); border-bottom: 1px solid var(--border); }}
  .img-box img {{ width: 100%; display: block; cursor: zoom-in; }}
  .pill {{
    display: inline-block; font-size: 11px; padding: 2px 7px; border-radius: 999px;
    background: rgba(255,255,255,0.08); color: #e2e8f0; margin-left: 4px;
  }}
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
      <h1>SAM 3 三步法验收：不同行车区域 + 应急区域</h1>
      <p class="sub">分路 (highway) → 外侧长实线一刀切 (white lane line) → 拥堵路肩兜底 (asphalt shoulder) · 点击任意大图可全屏放大</p>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#2382eb;"></i><i class="dot" style="background:#4bbe41;"></i>不同行车区域</span>
      <span><i class="dot" style="background:#ff911e;"></i>应急区域</span>
      <span><i class="dot" style="background:#ffff00;"></i>切分实线</span>
    </div>
  </header>

  <div class="bar">
    <button class="btn active" data-view="all">① 全部 12 场景竖排总览</button>
    <button class="btn" data-view="single">② 单场景大图 + 原始线索透视</button>
    <select id="sceneSel" style="display:none;"></select>
  </div>

  <div id="stage"></div>
</div>
<div class="modal" id="modal"><img id="modalImg" alt="放大预览"></div>
<script>
const DATA = {payload_json};
let view = "all";
let sceneIdx = 0;
const stage = document.getElementById("stage");
const sel = document.getElementById("sceneSel");
const modal = document.getElementById("modal");
const modalImg = document.getElementById("modalImg");

DATA.scenes.forEach((sc, i) => {{
  const o = document.createElement("option");
  o.value = i;
  o.textContent = `${{i + 1}}/${{DATA.scenes.length}} · ${{sc.title}}`;
  sel.appendChild(o);
}});

window.openZoom = (src) => {{ modalImg.src = src; modal.classList.add("open"); }};
modal.addEventListener("click", () => modal.classList.remove("open"));
document.addEventListener("keydown", (e) => {{ if (e.key === "Escape") modal.classList.remove("open"); }});
document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click", () => {{
  view = b.dataset.view;
  document.querySelectorAll("[data-view]").forEach(x => x.classList.toggle("active", x.dataset.view === view));
  sel.style.display = view === "single" ? "" : "none";
  render();
}}));
sel.addEventListener("change", () => {{ sceneIdx = parseInt(sel.value, 10); render(); }});

function cardHtml(sc, showDebug) {{
  const vq = `?v=${{DATA.version}}`;
  const pills = sc.roads.map(r => `<span class="pill">路${{r.road_idx + 1}}: ${{r.methods.join(" / ")}}</span>`).join("");
  const gridCls = showDebug ? "grid-3" : "grid-2";
  const debugBox = showDebug ? `
    <div class="img-box">
      <div class="img-lbl">SAM 3 原始线索（半透明路幅 + 黄标线 + 品红路肩）</div>
      <img src="images/${{sc.id}}/debug.jpg${{vq}}" onclick="openZoom(this.src)">
    </div>` : "";
  return `
    <div class="card">
      <div class="card-head">
        <div class="card-title">${{sc.title}} ${{pills}}</div>
        <div class="card-meta">行车区 ${{sc.num_driving}} 块 · 应急区 ${{sc.num_emergency}} 块 · SAM3 ${{sc.sam3_s}}s · 总耗时 ${{sc.total_s}}s</div>
      </div>
      <div class="${{gridCls}}">
        <div class="img-box">
          <div class="img-lbl">去车原图</div>
          <img src="images/${{sc.id}}/clean.jpg${{vq}}" loading="lazy" onclick="openZoom(this.src)">
        </div>
        ${{debugBox}}
        <div class="img-box">
          <div class="img-lbl">最终结果（不同行车区域 + 亮橙应急区域）</div>
          <img src="images/${{sc.id}}/result.jpg${{vq}}" loading="lazy" onclick="openZoom(this.src)">
        </div>
      </div>
    </div>
  `;
}}

function render() {{
  if (view === "all") {{
    stage.innerHTML = DATA.scenes.map(sc => cardHtml(sc, false)).join("");
  }} else {{
    stage.innerHTML = cardHtml(DATA.scenes[sceneIdx], true);
  }}
}}
render();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SAM 3 三步法行车区+应急区分割原型评测")
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument(
        "--scenes-json",
        type=Path,
        default=None,
        help="自定义场景列表 JSON（每项含 id, title, video, start_s），不传则使用默认 12 场景",
    )
    parser.add_argument(
        "--clean-cache-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_shoulder_probe" / "images",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "_temp" / "sam3_driving_emergency_eval",
    )
    args = parser.parse_args(argv)

    if args.scenes_json is not None:
        raw_scenes = json.loads(args.scenes_json.read_text(encoding="utf-8"))
        scenes_to_run = [
            (s["id"], s["title"], s["video"], float(s.get("start_s", 0.0)))
            for s in raw_scenes
        ]
    else:
        scenes_to_run = list(SCENES)

    out_dir: Path = args.out_dir
    images_root = out_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    model_path = resolve_sam3_model_path(args.model_path)

    print(f"[SAM3 3-Step] 加载模型：{model_path} ...")
    t_load = time.perf_counter()
    processor = Sam3Processor.from_pretrained(model_path)
    model = Sam3Model.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()

    txt_cache: dict[str, tuple[Any, Any]] = {}
    with torch.inference_mode():
        for p in PROMPTS:
            ti = processor(text=p, return_tensors="pt")
            ids = ti["input_ids"].to("cuda")
            mask = ti["attention_mask"].to("cuda")
            t_emb = model.get_text_features(input_ids=ids, attention_mask=mask, return_dict=True)
            txt_cache[p] = (t_emb, mask)
    print(f"[SAM3 3-Step] 模型就绪 ({time.perf_counter() - t_load:.2f}s)")

    scenes_out: list[dict[str, Any]] = []
    overview_rows: list[np.ndarray] = []

    with torch.inference_mode():
        for sid, title, rel_video, start_s in scenes_to_run:
            vpath = Path(rel_video) if Path(rel_video).is_absolute() else (REPO_ROOT / rel_video)
            if not vpath.is_file():
                print(f"[SKIP] 视频不存在：{vpath}")
                continue

            scene_dir = images_root / sid
            scene_dir.mkdir(parents=True, exist_ok=True)
            local_cache = scene_dir / "clean_full.png"
            cache_path = args.clean_cache_dir / sid / "clean_full.png"
            clean_bgr = _read_img_unicode(local_cache) or _read_img_unicode(cache_path)
            if clean_bgr is None:
                rem = remove_vehicles(str(vpath), start_time_s=start_s, duration_s=4.0, align="auto")
                clean_bgr = rem.image
                ok, buf = cv2.imencode(".png", clean_bgr)
                if ok:
                    buf.tofile(str(local_cache))

            disp_bgr = _resize_fit(clean_bgr, max_w=args.max_width)
            h, w = disp_bgr.shape[:2]
            _save_jpg(scene_dir / "clean.jpg", disp_bgr, quality=92)

            t0 = time.perf_counter()
            pil_rgb = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
            img_in = processor(images=pil_rgb, return_tensors="pt")
            vis_emb = model.get_vision_features(
                pixel_values=img_in["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
            )

            raw: dict[str, Any] = {}
            for p in PROMPTS:
                t_emb, mask = txt_cache[p]
                out = model(vision_embeds=vis_emb, text_embeds=t_emb, attention_mask=mask)
                pres = float(out.presence_logits.float().sigmoid().max().item())
                sem = out.semantic_seg[0, 0].float().sigmoid().cpu().numpy()
                q_sc = (
                    out.pred_logits[0].float().sigmoid() * out.presence_logits[0].float().sigmoid()
                ).cpu().numpy()
                pm = out.pred_masks[0].float().sigmoid().cpu().numpy()
                raw[p] = (sem, pres, pm, q_sc)
            torch.cuda.synchronize()
            dt_sam = time.perf_counter() - t0

            # 解包并上采样到工作分辨率 (h, w)
            hw_sem = cv2.resize(raw["highway"][0], (w, h), interpolation=cv2.INTER_LINEAR)
            hw_pres = raw["highway"][1]
            hw_insts = _upsample_masks(raw["highway"][2], raw["highway"][3], h, w, thresh=0.28, limit=20)
            line_insts = _upsample_masks(raw["white lane line"][2], raw["white lane line"][3], h, w, thresh=0.25, limit=80)
            sh_insts = _upsample_masks(raw["asphalt shoulder"][2], raw["asphalt shoulder"][3], h, w, thresh=0.25, limit=12)

            gore_pres = raw["chevron road marking"][1]
            if gore_pres >= 0.40:
                gore_sem = cv2.resize(raw["chevron road marking"][0], (w, h), interpolation=cv2.INTER_LINEAR)
                gore_mask = (gore_sem * gore_pres) >= 0.40
            else:
                gore_mask = np.zeros((h, w), dtype=bool)

            # 第 1 步：独立路幅
            roads, allowed_map = _extract_road_instances(hw_insts, hw_sem, hw_pres, sh_insts, h, w)

            # 第 2~3 步：逐条路切分普通行车区与应急区
            slices: list[RoadSliceResult] = []
            for r_i, (rm, rsc) in enumerate(roads):
                sl = _slice_single_road(
                    r_i, rm, rsc, allowed_map[r_i], line_insts, sh_insts, gore_mask
                )
                slices.append(sl)

            dt_total = time.perf_counter() - t0
            res_img = _render_final_result(disp_bgr, slices, gore_mask)
            dbg_img = _render_debug_inputs(disp_bgr, roads, line_insts, sh_insts)
            _save_jpg(scene_dir / "result.jpg", res_img, quality=92)
            _save_jpg(scene_dir / "debug.jpg", dbg_img, quality=88)

            # 拼接一张缩略并排图用于快速总览
            pair = np.hstack([
                cv2.resize(disp_bgr, (480, 270), interpolation=cv2.INTER_AREA),
                cv2.resize(res_img, (480, 270), interpolation=cv2.INTER_AREA),
            ])
            overview_rows.append(pair)

            n_em = sum(len(s.emergency_masks) for s in slices)
            methods_summary = " | ".join(f"路{s.road_idx+1}({','.join(s.methods)})" for s in slices)
            print(f"[{sid:10s}] 行车区={len(slices)} 应急区={n_em} | SAM3={dt_sam:.2f}s 总={dt_total:.2f}s | {methods_summary}")

            scenes_out.append(
                {
                    "id": sid,
                    "title": title,
                    "video": rel_video,
                    "sam3_s": round(dt_sam, 2),
                    "total_s": round(dt_total, 2),
                    "num_driving": len(slices),
                    "num_emergency": n_em,
                    "roads": [
                        {
                            "road_idx": s.road_idx,
                            "score": round(s.road_score, 3),
                            "methods": s.methods,
                            "driving_ratio": round(float(np.mean(s.driving_mask)), 4),
                            "emergency_ratios": [
                                {"side": sd, "ratio": round(float(np.mean(em)), 4)}
                                for sd, em in s.emergency_masks
                            ],
                        }
                        for s in slices
                    ],
                }
            )

    if overview_rows:
        # 两列拼成 6×2 紧凑总览图便于快速检查
        half = (len(overview_rows) + 1) // 2
        left_col = np.vstack(overview_rows[:half])
        right_rows = overview_rows[half:]
        while len(right_rows) < half:
            right_rows.append(np.zeros_like(overview_rows[0]))
        right_col = np.vstack(right_rows)
        _save_jpg(out_dir / "overview_12.jpg", np.hstack([left_col, right_col]), quality=86)

    payload = {"version": int(time.time()), "scenes": scenes_out}
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "index.html").write_text(_build_html(payload), encoding="utf-8")
    print(f"\n[SAM3 3-Step] 完成！打开网页：{(out_dir / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
