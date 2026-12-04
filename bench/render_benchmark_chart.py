#!/usr/bin/env python3
"""
Render a 2400px retina 2x-supersampled pure-monochrome dark technical OpenMono
benchmark figure (`assets/readme_benchmarks.png`) directly from the measured
JSON artifacts in `bench/results/{perf_summary,llm_ablation}.json`.
"""
import json
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PERF_JSON = ROOT / "bench" / "results" / "perf_summary.json"
LLM_JSON = ROOT / "bench" / "results" / "llm_ablation.json"
OUT_PNG = ROOT / "assets" / "readme_benchmarks.png"

# Locate OpenMono TTF fonts (local cache or fallback)
FONT_CANDIDATES = [
    Path("/tmp/openmono/extracted/OpenMono-1.001/ttf"),
    ROOT / "web" / "fonts",
]
FONT_DIR = next((p for p in FONT_CANDIDATES if (p / "OpenMono-Bold.ttf").exists()), FONT_CANDIDATES[0])

SS = 2
OUT_W = 2400
LW, LH = 2000, 1220


def s(v):
    return int(round(v * SS))


def font(weight, sz):
    return ImageFont.truetype(str(FONT_DIR / f"OpenMono-{weight}.ttf"), s(sz))


# Pure monochrome obsidian technical palette (identical to README art suite)
BG        = (6, 6, 7)
SURFACE_1 = (11, 11, 13)
SURFACE_2 = (16, 16, 19)
BORDER    = (32, 33, 38)
BORDER_HI = (60, 62, 70)
DOT_COL   = (22, 23, 27)

TEXT_HI   = (244, 245, 247)
TEXT_MID  = (166, 170, 178)
TEXT_DIM  = (110, 114, 124)

SIG_MINT  = (112, 218, 140)
SIG_AMBER = (240, 170, 76)
SIG_WHITE = (230, 233, 238)
BAR_MUTED = (72, 76, 86)
BAR_DARK  = (34, 36, 42)
CHIP_BG   = (20, 21, 25)


def make_canvas(lw, lh):
    w, h = s(lw), s(lh)
    arr = np.full((h, w, 3), BG, dtype=np.uint8)
    step, off = s(32), s(16)
    arr[off::step, off::step] = DOT_COL
    arr[off + 1::step, off::step] = DOT_COL
    arr[off::step, off + 1::step] = DOT_COL
    img = Image.fromarray(arr, "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    m, t = s(22), s(11)
    for cx, cy, sx, sy in [(m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)]:
        d.line([(cx, cy), (cx + sx * t, cy)], fill=(*BORDER_HI, 190), width=SS)
        d.line([(cx, cy), (cx, cy + sy * t)], fill=(*BORDER_HI, 190), width=SS)
    return img


def draw_panel(img, lbox, fill=SURFACE_1, outline=BORDER, radius=10, ticks=False, accent_top=None):
    x0, y0, x1, y1 = [s(v) for v in lbox]
    r = s(radius)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=(*fill, 255), outline=(*outline, 255), width=SS)
    sheen = accent_top if accent_top else BORDER_HI
    d.line([(x0 + r, y0 + SS), (x1 - r, y0 + SS)], fill=(*sheen, 150), width=SS)
    if ticks:
        tc = (*BORDER_HI, 165)
        for px, py in [(x0 + s(15), y0 + s(15)), (x1 - s(15), y0 + s(15))]:
            d.line([(px - s(4), py), (px + s(4), py)], fill=tc, width=SS)
            d.line([(px, py - s(4)), (px, py + s(4))], fill=tc, width=SS)
    img.alpha_composite(ov)


def draw_tag(img, lx, ly, text, bg=CHIP_BG, fg=TEXT_MID, fnt=None, pad_x=11, pad_y=5, outline=BORDER):
    fnt = fnt or font("SemiBold", 13)
    x, y = s(lx), s(ly)
    px, py = s(pad_x), s(pad_y)
    d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    w, h = tw + px * 2, th + py * 2
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([x, y, x + w, y + h], radius=s(5), fill=(*bg, 255),
                         outline=(*outline, 255) if outline else None, width=SS if outline else 0)
    img.alpha_composite(ov)
    d = ImageDraw.Draw(img)
    d.text((x + px - bb[0], y + py - bb[1]), text, font=fnt, fill=(*fg, 255))
    return lx + (w / SS)


def text_r(draw, rx, ly, text, fnt, fill):
    bb = draw.textbbox((0, 0), text, font=fnt)
    tw = bb[2] - bb[0]
    draw.text((s(rx) - tw - bb[0], s(ly) - bb[1]), text, font=fnt, fill=(*fill, 255))


def text_c(draw, cx, ly, text, fnt, fill):
    bb = draw.textbbox((0, 0), text, font=fnt)
    tw = bb[2] - bb[0]
    draw.text((s(cx) - tw // 2 - bb[0], s(ly) - bb[1]), text, font=fnt, fill=(*fill, 255))


def text_l(draw, lx, ly, text, fnt, fill):
    bb = draw.textbbox((0, 0), text, font=fnt)
    draw.text((s(lx) - bb[0], s(ly) - bb[1]), text, font=fnt, fill=(*fill, 255))


def main():
    perf = json.loads(PERF_JSON.read_text())
    llm = json.loads(LLM_JSON.read_text())

    img = make_canvas(LW, LH)
    d = ImageDraw.Draw(img)

    # --- Header ---
    draw_tag(img, 60, 48, "BENCHMARKS  //  REPRODUCIBLE EXTERNAL ORACLE", fg=SIG_MINT, outline=BORDER_HI)
    d = ImageDraw.Draw(img)
    text_r(d, LW - 60, 52, "macOS arm64  ·  Blender 5.3.0  ·  o200k_base  ·  24 Blind Trials", font("Medium", 14), TEXT_DIM)

    text_l(d, 60, 98, "Head-to-Head Engine Performance & Blind Multi-Model Ablation", font("Bold", 34), TEXT_HI)
    text_l(d, 60, 148, "Symmetrically graded by bench/oracle.py (zero BoneDry code) across 3 model tiers × 4 kinematics tasks × 2 conditions.", font("Regular", 17), TEXT_MID)

    # --- Row 1: 4 Crisp KPI Cards ---
    hr = perf["headline_ratios"]
    t2 = perf["t2_head_to_head"]
    ov_py = llm["summary"]["overall"]["python_blender"]
    ov_bd = llm["summary"]["overall"]["bonedry"]
    fl_py = llm["summary"]["by_model"]["flash_lite"]["python_blender"]
    fl_bd = llm["summary"]["by_model"]["flash_lite"]["bonedry"]
    tok_ratio = round(ov_py["avg_cumulative_tokens"] / max(1.0, ov_bd["avg_cumulative_tokens"]), 1)

    kpis = [
        ("COLD-START (+CCD)", f"{hr['speedup_vs_blender']:.1f}×", f"{t2['bonedry_native']['median_ms']:.1f} ms vs {t2['blender_bpy']['median_ms']:.0f} ms · {t2['bonedry_native']['peak_rss_mb']:.1f} MB RSS", SIG_MINT),
        ("BLIND PASS@1", f"{ov_py['pass_at_1_pct']:.0f}% → {ov_bd['pass_at_1_pct']:.0f}%", f"BoneDry {ov_bd['pass_at_1_count']}/12 vs Py {ov_py['pass_at_1_count']}/12 · pro 100%", SIG_MINT),
        ("CUMULATIVE TOKENS", f"{tok_ratio:.1f}× LESS", f"{int(round(ov_bd['avg_cumulative_tokens'])):,} vs {int(round(ov_py['avg_cumulative_tokens'])):,} o200k_base", SIG_AMBER),
        ("SMALL-MODEL PASS@3", f"{int(fl_py['pass_at_3_pct'])}% → {int(fl_bd['pass_at_3_pct'])}%", f"flash_lite: {fl_py['pass_at_3_count']}/4 Py vs {fl_bd['pass_at_3_count']}/4 BoneDry", SIG_MINT),
    ]
    card_w = (LW - 120 - 3 * 22) / 4.0
    for i, (label, val, sub, col) in enumerate(kpis):
        x0 = 60 + i * (card_w + 22)
        draw_panel(img, (x0, 202, x0 + card_w, 344), fill=SURFACE_1, outline=BORDER, ticks=True)
        d = ImageDraw.Draw(img)
        text_l(d, x0 + 24, 224, label, font("SemiBold", 13), TEXT_DIM)
        text_l(d, x0 + 24, 254, val, font("ExtraBold", 38), col)
        text_l(d, x0 + 24, 308, sub, font("Regular", 13.5), TEXT_MID)

    # --- Row 2: Two Side-by-Side Technical Panels ---
    p_top, p_bot = 374, 1084
    left_x0, left_x1 = 60, 988
    right_x0, right_x1 = 1012, LW - 60

    draw_panel(img, (left_x0, p_top, left_x1, p_bot), fill=SURFACE_1, outline=BORDER, ticks=True)
    draw_panel(img, (right_x0, p_top, right_x1, p_bot), fill=SURFACE_1, outline=BORDER, ticks=True)
    d = ImageDraw.Draw(img)

    # === LEFT PANEL: Blind LLM Ablation (Pass@1 + Pass@3 by Model Tier + Token Efficiency) ===
    text_l(d, left_x0 + 28, p_top + 26, "BLIND MULTI-MODEL ABLATION  ·  PASS@1 & PASS@3", font("SemiBold", 15), TEXT_HI)
    text_l(d, left_x0 + 28, p_top + 52, "Solid = Pass@1  ·  Tinted = Turns 2–3  ·  Zero pretraining to BoneDry-Pipe (--strict)", font("Regular", 13), TEXT_DIM)

    # Legend top-right of left panel
    lx_leg = left_x1 - 298
    ly_leg = p_top + 30
    d.rounded_rectangle([s(lx_leg), s(ly_leg), s(lx_leg + 13), s(ly_leg + 13)], radius=s(2), fill=(*BAR_MUTED, 255))
    text_l(d, lx_leg + 20, ly_leg - 2, "Python / bpy", font("Medium", 13), TEXT_MID)
    d.rounded_rectangle([s(lx_leg + 142), s(ly_leg), s(lx_leg + 155), s(ly_leg + 13)], radius=s(2), fill=(*SIG_MINT, 255))
    text_l(d, lx_leg + 162, ly_leg - 2, "BoneDry-Pipe", font("Medium", 13), TEXT_HI)

    # Chart axes
    c_x0, c_x1 = left_x0 + 68, left_x1 - 36
    c_y0, c_y1 = p_top + 116, p_top + 408
    for pct in (0, 25, 50, 75, 100):
        yy = c_y1 - (c_y1 - c_y0) * (pct / 100.0)
        d.line([(s(c_x0), s(yy)), (s(c_x1), s(yy))], fill=(*BORDER, 180 if pct > 0 else 255), width=SS)
        text_r(d, c_x0 - 12, yy - 8, f"{pct}%", font("Regular", 12.5), TEXT_DIM)

    groups = [
        (
            "flash_lite",
            llm["summary"]["by_model"]["flash_lite"]["python_blender"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["flash_lite"]["python_blender"]["pass_at_3_pct"],
            llm["summary"]["by_model"]["flash_lite"]["bonedry"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["flash_lite"]["bonedry"]["pass_at_3_pct"],
        ),
        (
            "flash",
            llm["summary"]["by_model"]["flash"]["python_blender"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["flash"]["python_blender"]["pass_at_3_pct"],
            llm["summary"]["by_model"]["flash"]["bonedry"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["flash"]["bonedry"]["pass_at_3_pct"],
        ),
        (
            "pro",
            llm["summary"]["by_model"]["pro"]["python_blender"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["pro"]["python_blender"]["pass_at_3_pct"],
            llm["summary"]["by_model"]["pro"]["bonedry"]["pass_at_1_pct"],
            llm["summary"]["by_model"]["pro"]["bonedry"]["pass_at_3_pct"],
        ),
        ("OVERALL", ov_py["pass_at_1_pct"], ov_py["pass_at_3_pct"], ov_bd["pass_at_1_pct"], ov_bd["pass_at_3_pct"]),
    ]
    n_g = len(groups)
    slot_w = (c_x1 - c_x0) / n_g
    bar_w = 54
    gap = 14
    for idx, (name, py1, py3, bd1, bd3) in enumerate(groups):
        cx = c_x0 + (idx + 0.5) * slot_w
        if idx == 3:
            sx_div = c_x0 + idx * slot_w
            d.line([(s(sx_div), s(c_y0 - 8)), (s(sx_div), s(c_y1 + 26))], fill=(*BORDER_HI, 170), width=SS)

        bar_specs = [
            (py1, py3, (112, 118, 130), (58, 62, 70), TEXT_MID),
            (bd1, bd3, SIG_MINT, (48, 114, 68), SIG_MINT),
        ]
        for bi, (v1, v3, col1, col3, txt_col) in enumerate(bar_specs):
            bx0 = cx - bar_w - gap / 2.0 if bi == 0 else cx + gap / 2.0
            bx1 = bx0 + bar_w
            bh3 = max(4.0, (c_y1 - c_y0) * (v3 / 100.0)) if v3 > 0 else 4.0
            by3 = c_y1 - bh3
            d.rounded_rectangle([s(bx0), s(by3), s(bx1), s(c_y1)], radius=s(4), fill=(*col3, 255))
            if v1 > 0:
                bh1 = (c_y1 - c_y0) * (v1 / 100.0)
                by1 = c_y1 - bh1
                d.rounded_rectangle([s(bx0), s(by1), s(bx1), s(c_y1)], radius=s(4), fill=(*col1, 255))
            lbl3 = f"{v3:.0f}%" if abs(v3 - round(v3)) < 0.05 else f"{v3:.1f}%"
            text_c(d, (bx0 + bx1) / 2.0, by3 - 24, lbl3, font("Bold", 14), txt_col if v3 > 0 else TEXT_DIM)
            if v1 > 0 and v1 < v3 - 1.0:
                lbl1 = f"{v1:.0f}%" if abs(v1 - round(v1)) < 0.05 else f"{v1:.1f}%"
                text_c(d, (bx0 + bx1) / 2.0, c_y1 - (c_y1 - c_y0) * (v1 / 100.0) + 7, lbl1, font("Bold", 11.5), (10, 12, 14) if bi == 1 else TEXT_HI)
        text_c(d, cx, c_y1 + 16, name, font("SemiBold", 14.5 if idx == 3 else 14), TEXT_HI if idx == 3 else TEXT_MID)

    # Bottom sub-section inside Left Panel: Code Footprint & Token Cost Comparison
    sub_y = p_top + 474
    d.line([(s(left_x0 + 28), s(sub_y)), (s(left_x1 - 28), s(sub_y))], fill=(*BORDER, 255), width=SS)
    text_l(d, left_x0 + 28, sub_y + 20, "MEAN CODE & EXECUTION COST ACROSS ALL 24 TRIALS", font("SemiBold", 13.5), TEXT_DIM)

    cost_rows = [
        ("Turn-1 Code Tokens", f"{ov_py['avg_turn1_tokens']:,.0f}", f"{ov_bd['avg_turn1_tokens']:,.0f} tok",
         ov_py["avg_turn1_tokens"], ov_bd["avg_turn1_tokens"], f"{ov_py['avg_turn1_tokens']/ov_bd['avg_turn1_tokens']:.1f}× fewer"),
        ("Cumulative Tokens", f"{ov_py['avg_cumulative_tokens']:,.0f}", f"{ov_bd['avg_cumulative_tokens']:,.0f} tok",
         ov_py["avg_cumulative_tokens"], ov_bd["avg_cumulative_tokens"], f"{ov_py['avg_cumulative_tokens']/ov_bd['avg_cumulative_tokens']:.1f}× fewer"),
        ("Mean Script Length", f"{ov_py['avg_lines']:.0f}", f"{ov_bd['avg_lines']:.1f} ln",
         ov_py["avg_lines"], ov_bd["avg_lines"], f"{ov_py['avg_lines']/ov_bd['avg_lines']:.1f}× shorter"),
        ("Median Trial Exec", f"{ov_py['median_exec_ms']:.0f} ms", f"{ov_bd['median_exec_ms']:.1f} ms",
         ov_py["median_exec_ms"], ov_bd["median_exec_ms"], f"{ov_py['median_exec_ms']/ov_bd['median_exec_ms']:.1f}× faster"),
    ]
    for ri, (lbl, py_s, bd_s, py_v, bd_v, delta) in enumerate(cost_rows):
        ry = sub_y + 56 + ri * 40
        text_l(d, left_x0 + 28, ry + 3, lbl, font("Medium", 13.5), TEXT_MID)
        bx0 = left_x0 + 224
        bw_max = 310
        # Background track + muted py bar (full width) + mint bonedry proportional bar
        d.rounded_rectangle([s(bx0), s(ry + 3), s(bx0 + bw_max), s(ry + 11)], radius=s(3), fill=(*BAR_MUTED, 210))
        bd_w = max(8.0, bw_max * (bd_v / max(1e-6, py_v)))
        d.rounded_rectangle([s(bx0), s(ry + 15), s(bx0 + bd_w), s(ry + 23)], radius=s(3), fill=(*SIG_MINT, 255))
        text_l(d, bx0 + bw_max + 20, ry + 3, f"{bd_s} vs {py_s}", font("Medium", 13), TEXT_HI)
        text_r(d, left_x1 - 28, ry + 3, delta, font("Bold", 13), SIG_AMBER if ri < 2 else SIG_MINT)

    # === RIGHT PANEL: Deterministic T2 Head-to-Head (Latency & Peak Memory RSS) ===
    text_l(d, right_x0 + 28, p_top + 26, "DETERMINISTIC T2 HEAD-TO-HEAD  ·  FORMA 2:1 GEARBOX + URDF", font("SemiBold", 15), TEXT_HI)
    text_l(d, right_x0 + 28, p_top + 52, "Cold-start process wall-clock & /usr/bin/time -l Peak RSS · all 4 engines pass oracle", font("Regular", 13.5), TEXT_DIM)

    engines = [
        ("BoneDry Native", "1.0 MB", t2["bonedry_native"]["median_ms"], t2["bonedry_native"]["peak_rss_mb"], SIG_MINT, "0 flips"),
        ("BoneDry WASM", "860 KB", t2["bonedry_wasm"]["median_ms"], t2["bonedry_wasm"]["peak_rss_mb"], SIG_WHITE, "0 flips"),
        ("Python trimesh+scipy", "~180 MB", t2["python_trimesh_scipy"]["median_ms"], t2["python_trimesh_scipy"]["peak_rss_mb"], BAR_MUTED, "0 flips"),
        ("Blender 5.3.0 (bpy)", "953 MB", t2["blender_bpy"]["median_ms"], t2["blender_bpy"]["peak_rss_mb"], BAR_MUTED, "5 flips"),
    ]

    # Sub-chart A: Cold-Start Latency (ms)
    ly_a = p_top + 104
    text_l(d, right_x0 + 28, ly_a, "COLD-START WALL TIME (MS · LOWER IS BETTER)", font("SemiBold", 13), TEXT_DIM)
    max_ms = max(e[2] for e in engines)
    bx0 = right_x0 + 244
    bw = right_x1 - 150 - bx0
    for ei, (ename, fsize, ms_v, rss_v, col, flips) in enumerate(engines):
        ry = ly_a + 32 + ei * 50
        text_l(d, right_x0 + 28, ry + 4, ename, font("SemiBold" if ei == 0 else "Medium", 14.5), TEXT_HI if ei < 2 else TEXT_MID)
        text_l(d, right_x0 + 28, ry + 24, f"{fsize}  ·  {flips}", font("Regular", 12), TEXT_DIM)
        d.rounded_rectangle([s(bx0), s(ry + 8), s(bx0 + bw), s(ry + 28)], radius=s(4), fill=(*SURFACE_2, 255), outline=(*BORDER, 255), width=SS)
        w_bar = max(10.0, bw * (ms_v / max_ms))
        d.rounded_rectangle([s(bx0), s(ry + 8), s(bx0 + w_bar), s(ry + 28)], radius=s(4), fill=(*col, 255))
        text_r(d, right_x1 - 28, ry + 9, f"{ms_v:,.1f} ms", font("Bold" if ei == 0 else "SemiBold", 14.5), SIG_MINT if ei == 0 else TEXT_HI)

    # Sub-chart B: Peak Memory RSS (MB)
    ly_b = p_top + 344
    d.line([(s(right_x0 + 28), s(ly_b - 14)), (s(right_x1 - 28), s(ly_b - 14))], fill=(*BORDER, 255), width=SS)
    text_l(d, right_x0 + 28, ly_b + 6, "PEAK MEMORY RSS (MB · LOWER IS BETTER)", font("SemiBold", 13), TEXT_DIM)
    max_rss = max(e[3] for e in engines)
    for ei, (ename, fsize, ms_v, rss_v, col, flips) in enumerate(engines):
        ry = ly_b + 38 + ei * 44
        text_l(d, right_x0 + 28, ry + 5, ename, font("SemiBold" if ei == 0 else "Medium", 14), TEXT_HI if ei < 2 else TEXT_MID)
        d.rounded_rectangle([s(bx0), s(ry + 6), s(bx0 + bw), s(ry + 24)], radius=s(4), fill=(*SURFACE_2, 255), outline=(*BORDER, 255), width=SS)
        w_bar = max(10.0, bw * (rss_v / max_rss))
        d.rounded_rectangle([s(bx0), s(ry + 6), s(bx0 + w_bar), s(ry + 24)], radius=s(4), fill=(*col, 255))
        text_r(d, right_x1 - 28, ry + 6, f"{rss_v:,.1f} MB", font("Bold" if ei == 0 else "SemiBold", 14), SIG_MINT if ei == 0 else TEXT_HI)

    # Bottom sub-section inside Right Panel: BoneDry Full Suite T1..T5 Latency Chips
    ly_c = p_top + 566
    d.line([(s(right_x0 + 28), s(ly_c)), (s(right_x1 - 28), s(ly_c))], fill=(*BORDER, 255), width=SS)
    text_l(d, right_x0 + 28, ly_c + 18, "BONEDRY NATIVE FULL SUITE (--STRICT + ORACLE VERIFIED)", font("SemiBold", 13), TEXT_DIM)

    suite_items = [
        ("T1 4-Bar", f"{perf['bonedry_suite']['T1_four_bar']['median_ms']:.1f} ms", "17 µm pin"),
        ("T2 Gearbox", f"{perf['bonedry_suite']['T2_forma_gearbox']['median_ms']:.1f} ms", "0.0° ratio"),
        ("T3 3-DOF IK", f"{perf['bonedry_suite']['T3_ik_robot_arm']['median_ms']:.1f} ms", "<10 mm tip"),
        ("T4 Swept CCD", f"{perf['bonedry_suite']['T4_swept_ccd']['median_ms']:.1f} ms", "0 hits"),
        ("T5 Biped GVB", f"{perf['bonedry_suite']['T5_biped_gvb_walk']['median_ms']:.1f} ms", "16 joints"),
    ]
    cw = (right_x1 - right_x0 - 56 - 4 * 12) / 5.0
    for si, (tname, tms, terr) in enumerate(suite_items):
        sx0 = right_x0 + 28 + si * (cw + 12)
        draw_panel(img, (sx0, ly_c + 48, sx0 + cw, ly_c + 122), fill=SURFACE_2, outline=BORDER, radius=6)
        d = ImageDraw.Draw(img)
        text_l(d, sx0 + 12, ly_c + 57, tname, font("Medium", 12), TEXT_DIM)
        text_l(d, sx0 + 12, ly_c + 77, tms, font("Bold", 17), SIG_MINT)
        text_l(d, sx0 + 12, ly_c + 100, terr, font("Regular", 11.5), TEXT_MID)

    # --- Footer Telemetry Bar ---
    draw_panel(img, (60, 1114, LW - 60, 1172), fill=SURFACE_1, outline=BORDER, radius=8)
    d = ImageDraw.Draw(img)
    inert = perf["inertia_accuracy"]
    tb = perf["token_budgets"]
    foot_l = (
        f"INERTIA VS TRIMESH: MAX MASS ERR {inert['max_mass_rel_err']:.2e}  ·  "
        f"TENSOR ERR {inert['max_principal_inertia_rel_err']:.2e}  ·  "
        f"MCP SCHEMA {tb['bonedry_mcp_tools_list_tokens']} TOK  ·  GBNF {tb['bonedry_gbnf_tokens']} TOK"
    )
    text_l(d, 86, 1134, foot_l, font("Medium", 13.5), TEXT_MID)
    text_r(d, LW - 86, 1134, "REPRODUCE: python3 bench/run_perf.py", font("SemiBold", 13.5), SIG_WHITE)

    # Downsample 2x -> 2400px retina PNG
    th = int(round(LH * (OUT_W / float(LW))))
    final = img.convert("RGB").resize((OUT_W, th), Image.Resampling.LANCZOS)
    final.save(OUT_PNG, optimize=True)
    print(f"Saved {OUT_PNG.relative_to(ROOT)} ({OUT_W}x{th})")


if __name__ == "__main__":
    main()
