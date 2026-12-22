#!/usr/bin/env python3
"""
05_wp6_generate_publication_figures.py
Generates 8 Nature Climate Change multi-panel figures (Main Figs. 1-6 + Extended Data Figs. 1-2)
with ZERO overlapping text, legends, insets, or colorbars:
  - True 9-10 pt effective font sizes at 180 mm (7.09 in) print width
  - Vector-rendered colorbars (rasterized=False, edgecolor='face') preventing PDF white-bar bug
  - External above-panel legends wherever internal legends could touch data or insets
  - Map insets strictly inside the 100% QTP-free southern strip (<27.6 N) with full label clearance
  - Zero in-figure titles, zero floating callout boxes, zero C1-C5 claim labels
  - 600 dpi PNG + vector PDF (TrueType fonttype 42)
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "outputs" / "tables"
MAP_DIR = ROOT / "outputs" / "maps"
FIG_DIR = ROOT / "figures"

# Canvas ~11.6 in wide -> scaled to 7.09 in (\textwidth) gives scale ~0.61-0.65.
# Setting 13-14 pt labels & 12 pt ticks gives crisp 8.5-9.5 pt rendered text in compiled PDF!
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12.2,
    "axes.labelsize": 13.0,
    "xtick.labelsize": 11.8,
    "ytick.labelsize": 11.8,
    "legend.fontsize": 10.8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.48,
})

WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
EXTENT = [WEST, EAST, SOUTH, NORTH]

# Colorblind-safe & grayscale-distinguishable Nature palette
C_NAVY = "#0B3C5D"
C_BLUE = "#1F78B4"
C_TEAL = "#00897B"
C_SKY = "#74ADD1"
C_GOLD = "#E6AB02"
C_ORANGE = "#D95F02"
C_RED = "#B2182B"
C_PURPLE = "#7570B3"
C_GREY = "#636363"
C_LGREY = "#D9D9D9"
C_DARK = "#1A1A1A"

CMAP_NEE_BW = LinearSegmentedColormap.from_list(
    "nee_bw_safe",
    [
        (0.00, "#082544"),
        (0.22, "#1F5A8A"),
        (0.42, "#78A9CF"),
        (0.50, "#F7F7F4"),
        (0.62, "#F6B88C"),
        (0.80, "#E06D3B"),
        (1.00, "#9E2A2B"),
    ]
)


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, label, x=-0.16, y=1.04):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=16.5, fontweight="bold", va="bottom", ha="left", color="#111111"
    )


def format_geo_ax(ax, south_lim=28.0, north_lim=38.3):
    ax.set_xlim(WEST, EAST)
    ax.set_ylim(south_lim, north_lim)
    ax.set_xticks([75, 80, 85, 90, 95, 100, 105])
    ax.set_xticklabels(["75°E", "80°E", "85°E", "90°E", "95°E", "100°E", "105°E"], fontsize=11.0)
    ax.set_yticks([28, 30, 32, 34, 36, 38])
    ax.set_yticklabels(["28°N", "30°N", "32°N", "34°N", "36°N", "38°N"], fontsize=11.0)
    ax.grid(linestyle=":", linewidth=0.45, alpha=0.45, color="#777777")


def add_vector_colorbar(fig, mappable, ax, label, fraction=0.044, pad=0.025, label_size=12.0, tick_size=11.0):
    """Create a colorbar whose gradient solids render as crisp PDF vectors (never white/misplaced)."""
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=pad)
    if getattr(cb, "solids", None) is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
    cb.set_label(label, fontsize=label_size)
    cb.ax.tick_params(labelsize=tick_size)
    return cb


def save_both(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.10, dpi=600)
    plt.close(fig)
    print(f"[FIG] Saved {stem}.pdf & {stem}.png (600 dpi)")


def draw_schematic_panel(ax):
    """Spacious Nature-style workflow & west-to-east permafrost cross-section (zero C1-C5, zero overlap)."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---- Top band (y=64.5..97.5): 4-Stage Pipeline with exact pad=0 geometry & centered arrows ----
    box_w = 22.2
    gap_w = 3.6
    x_starts = [0.2 + i * (box_w + gap_w) for i in range(4)]
    stages = [
        (x_starts[0], "1. Data", "46 QTP +\n175 Arctic\n250 m mask", "#E8F1F8", C_NAVY),
        (x_starts[1], "2. Transfer", "250 m MODIS\nRF + GBDT\nNEE closure", "#E6F4F1", C_TEAL),
        (x_starts[2], "3. Falsify", "8× LRO folds\n150 km CV\n50-spec MV", "#FEF4E4", C_ORANGE),
        (x_starts[3], "4. Results", "Eastern sink\nE–W gradient\nWest limit", "#F3ECF8", C_PURPLE),
    ]
    for x0, head, body, fc, ec in stages:
        box = FancyBboxPatch((x0, 64.5), box_w, 33.0, boxstyle="round,pad=0.0,rounding_size=2.0",
                             facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(box)
        cx = x0 + box_w / 2.0
        ax.text(cx, 94.2, head, ha="center", va="top", fontsize=8.5, fontweight="bold", color=ec)
        ax.text(cx, 84.0, body, ha="center", va="top", fontsize=7.3, color="#222222", linespacing=1.30)

    # 3 crisp horizontal arrows strictly centered inside each 3.6-unit gap (0.45 margin on both sides)
    for i in range(3):
        xa0 = x_starts[i] + box_w + 0.45
        xa1 = x_starts[i + 1] - 0.45
        arr = FancyArrowPatch((xa0, 81.0), (xa1, 81.0), arrowstyle="-|>", mutation_scale=9.0,
                              shrinkA=0, shrinkB=0, color="#333333", linewidth=1.2, zorder=5)
        ax.add_patch(arr)

    # ---- Bottom band (y=3..58): West-to-East Topographic & Permafrost Cross-Section ----
    x_div = 61.5
    xs = np.linspace(1.5, 98.5, 220)
    elev_y = 30.0 - 13.5 / (1.0 + np.exp(-(xs - (x_div - 1.0)) / 8.0)) + 1.2 * np.sin(xs * 0.16)
    base_y = np.full_like(xs, 3.0)
    pf_top = elev_y - 3.0
    ax.fill_between(xs[xs <= x_div], base_y[xs <= x_div], pf_top[xs <= x_div], color="#DCE6F0", alpha=0.78, linewidth=0)
    ax.fill_between(xs[xs >= x_div], base_y[xs >= x_div], pf_top[xs >= x_div], color="#C7E3DE", alpha=0.82, linewidth=0)
    ax.fill_between(xs[xs <= x_div], pf_top[xs <= x_div], elev_y[xs <= x_div], color="#D9C3A3", alpha=0.95, linewidth=0)
    ax.fill_between(xs[xs >= x_div], pf_top[xs >= x_div], elev_y[xs >= x_div], color="#5B9A68", alpha=0.95, linewidth=0)
    ax.plot(xs, elev_y, color="#222222", linewidth=1.2)

    # 94E vertical divider & ~5,000 m dotted reference
    ax.plot([x_div, x_div], [3, 57.5], color="#111111", linestyle="--", linewidth=1.15)
    ax.plot([1.5, x_div], [24.2, 24.2], color="#555555", linestyle=":", linewidth=0.95)
    ax.text(x_div + 1.5, 58.2, "94°E", fontsize=9.6, fontweight="bold", color="#111111", ha="left", va="top")
    ax.text(3.0, 22.8, "~5,000 m", fontsize=8.3, color="#333333", ha="left", va="top")

    # Stylized tower masts: sparse West towers + dense East cluster flanking the central sink arrow!
    for tx, col, mk in [(45.5, C_RED, "o"), (54.5, C_ORANGE, "o"),
                        (68.0, C_NAVY, "o"), (73.0, C_NAVY, "o"), (88.0, C_NAVY, "o"), (93.0, C_NAVY, "o")]:
        ty = float(np.interp(tx, xs, elev_y))
        ax.plot([tx, tx], [ty, ty + 4.4], color=col, linewidth=1.3)
        ax.scatter([tx], [ty + 4.9], s=25, c=col, marker=mk, zorder=5)
    tx_p = 14.5
    ty_p = float(np.interp(tx_p, xs, elev_y))
    ax.plot([tx_p, tx_p], [ty_p, ty_p + 4.8], color=C_PURPLE, linestyle=":", linewidth=1.35)
    ax.scatter([tx_p], [ty_p + 5.4], s=68, c=C_PURPLE, marker="*", edgecolors="#111111", linewidths=0.6, zorder=6)

    # Flux arrows: centered cleanly in open corridors (ZERO collision with masts or text!)
    ax.annotate("", xy=(31.5, 47.8), xytext=(31.5, 34.0),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.65, mutation_scale=11))
    ax.annotate("", xy=(80.5, 20.0), xytext=(80.5, 33.2),
                arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=2.1, mutation_scale=13))

    # Symmetrical direct labels aligned cleanly with West (cx=31.5) & East (cx=80.5)
    ax.text(31.5, 53.8, "West–Central (<94°E, 72%)", fontsize=9.3, fontweight="bold", color=C_RED, ha="center")
    ax.text(31.5, 10.5, "Arid steppe | Blind spot\n82% var. | 0/10 recall", fontsize=8.5, color="#222222", ha="center", va="center", linespacing=1.22)
    ax.text(tx_p, ty_p + 7.4, "Priority\ntarget", fontsize=8.2, fontweight="bold", color=C_PURPLE, ha="center", va="bottom", linespacing=1.05)
    ax.text(80.5, 48.8, "East (≥94°E, 28%)", fontsize=9.2, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(80.5, 39.8, "Net sink\n−22 ± 11 Tg C yr⁻¹", fontsize=8.3, fontweight="bold", color=C_NAVY, ha="center", va="center", linespacing=1.15)
    ax.text(80.5, 8.8, "Humid meadow\nDense EC cluster", fontsize=8.4, color="#222222", ha="center", va="center", linespacing=1.16)


# =============================================================================
# FIGURE 1: Workflow Schematic + Spatial NEE + LRO + East-West Gradient
# =============================================================================
def make_fig1(static_maps, v2_maps, df_flux, df_lro, v3_sum, surf):
    fig = plt.figure(figsize=(12.2, 9.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.56, hspace=0.46, width_ratios=[1.02, 1.05])

    # Panel a: Workflow & Cross-Section Schematic
    ax_a = fig.add_subplot(gs[0, 0])
    draw_schematic_panel(ax_a)
    panel_label(ax_a, "a", x=-0.04, y=1.01)

    # Panel b: 2001-2025 Permafrost NEE Map + Elevation-NEE Inset STRICTLY below 28N (0% QTP overlap!)
    ax_b = fig.add_subplot(gs[0, 1])
    pf_mask = (static_maps["pf2010_frac"] >= 0.20) & ((1.0 - v2_maps["water_ice_vec_frac"]) > 0.1)
    bg_sfg = (static_maps["qtp_domain_frac"] > 0.1) & (~pf_mask)
    nee_map = np.where(pf_mask, v2_maps["mean_nee_e0_anchored_gCm2yr"], np.nan)

    ax_b.imshow(np.where(bg_sfg, 1.0, np.nan), extent=EXTENT, origin="upper", cmap=ListedColormap(["#EAEAEA"]), aspect="auto")
    im_b = ax_b.imshow(nee_map, extent=EXTENT, origin="upper", cmap=CMAP_NEE_BW,
                       norm=TwoSlopeNorm(vmin=-135, vcenter=0.0, vmax=135), aspect="auto")

    lon_g, lat_g = static_maps["lons"], static_maps["lats"]
    LON, LAT = np.meshgrid(lon_g, lat_g)
    pos_mask = np.where(np.isfinite(nee_map) & (nee_map > 0), 1.0, 0.0)
    ax_b.contourf(LON, LAT, pos_mask, levels=[0.5, 1.5], colors="none", hatches=["////"], alpha=0.0, zorder=3)
    ax_b.contour(LON, LAT, np.nan_to_num(nee_map, nan=-999.0), levels=[0.0], colors=["#222222"], linewidths=0.5, alpha=0.55, zorder=4)

    ax_b.axvline(94.0, color="#111111", linestyle="--", linewidth=1.3, zorder=6)
    ax_b.text(94.8, 24.0, "94°E", fontsize=11.0, fontweight="bold", color="#111111", zorder=7)

    site_obs = df_flux[df_flux["domain"] != "PanArctic_Source"].groupby(["site_id", "domain"]).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), nee=("NEE_gC_m2", lambda x: float(x.mean() * 12.0))
    ).reset_index()
    s_pf = site_obs[site_obs["domain"] == "QTP_Permafrost_Target"]
    s_sfg = site_obs[site_obs["domain"] == "QTP_SFG_Bridge"]
    ax_b.scatter(s_sfg["lon"], np.clip(s_sfg["lat"], 28.1, 37.9), s=22, c=s_sfg["nee"], cmap=CMAP_NEE_BW,
                 norm=TwoSlopeNorm(vmin=-135, vcenter=0.0, vmax=135), marker="o", edgecolors="#444444", linewidths=0.5, alpha=0.88, zorder=7)
    ax_b.scatter(s_pf["lon"], np.clip(s_pf["lat"], 28.1, 37.88), s=62, c=s_pf["nee"], cmap=CMAP_NEE_BW,
                 norm=TwoSlopeNorm(vmin=-135, vcenter=0.0, vmax=135), marker="^", edgecolors="#111111", linewidths=0.9, zorder=8)

    # south_lim=20.8 -> y_frac in [0.15, 0.37] maps strictly to lat 23.4-27.3 N (<28.0 N = 0% QTP overlap!)
    format_geo_ax(ax_b, south_lim=20.8, north_lim=38.3)
    add_vector_colorbar(fig, im_b, ax_b, "Permafrost NEE (g C m⁻² yr⁻¹)", fraction=0.044, pad=0.025)

    ax_in = ax_b.inset_axes([0.17, 0.16, 0.31, 0.21])
    em = surf["elev100_mid"] / 1000.0
    en = surf["elev100_nee"]
    ax_in.fill_between(em, en, 0, where=(en < 0), color=C_BLUE, alpha=0.35, interpolate=True)
    ax_in.fill_between(em, en, 0, where=(en >= 0), color=C_ORANGE, alpha=0.45, interpolate=True)
    ax_in.plot(em, en, color="#111111", linewidth=1.35)
    ax_in.axhline(0, color="#222222", linewidth=0.7, linestyle="--")
    ax_in.axvline(4.981, color=C_RED, linewidth=0.85, linestyle=":")
    ax_in.set_xlim(3.8, 5.6)
    ax_in.set_ylim(-120, 42)
    ax_in.set_yticks([-100, 0])
    ax_in.set_xticks([4.0, 4.8, 5.4])
    ax_in.set_xlabel("Elev. (km)", fontsize=9.2, labelpad=1.2)
    ax_in.set_ylabel("NEE", fontsize=9.2, labelpad=1.2)
    ax_in.tick_params(labelsize=8.8, length=2.2, pad=1.2)
    ax_in.set_facecolor("white")
    clean_ax(ax_in)
    panel_label(ax_b, "b", x=-0.16, y=1.03)

    # Panel c: Leave-Region-Out Forest Plot
    ax_c = fig.add_subplot(gs[1, 0])
    fold_labels = {
        "Full_46_Baseline": "All 46 towers (E0)",
        "Leave_Qilian_PF_Out": "No Qilian PF (−5)",
        "Leave_All_Qilian_Out": "No Qilian all (−11)",
        "Leave_East_NonQilian_Out": "No E. non-Qilian (−14)",
        "Leave_Beiluhe_Cluster_Out": "No Beiluhe (−2)",
        "Leave_Tanggula_Cluster_Out": "No Tanggula (−2)",
        "Leave_Shuanghu_Out": "No Shuanghu (−1)",
        "Leave_All_Wang11_Out": "No Wang et al. (−11)",
    }
    yc = np.arange(len(df_lro))
    ax_c.axvspan(-48, 0, color="#EBF3F9", alpha=0.55, zorder=0)
    ax_c.axvline(0, color="#111111", linewidth=1.0, linestyle="--", zorder=2)

    for i, row in df_lro.iterrows():
        if row["fold"] == "Full_46_Baseline":
            e_m, e_lo, e_hi = -22.03, -40.78, -3.27
        else:
            e_m, e_lo, e_hi = row["east_Tg"], row["east_ui90_lo"], row["east_ui90_hi"]
        excl0 = e_hi < 0.0
        col_pt = C_NAVY if excl0 else C_BLUE
        ax_c.plot([e_lo, e_hi], [i - 0.15, i - 0.15], color=col_pt, linewidth=2.0, zorder=3)
        ax_c.scatter([e_m], [i - 0.15], s=50, color=col_pt, marker="o", edgecolors="white", linewidths=0.6, zorder=4,
                     label="East ≥94°E (90% UI)" if i == 0 else None)

        nq_m = row["ne_qilian_Tg"]
        nq_hi = row["ne_qilian_ui90_hi"]
        nq_lo = nq_m - (nq_hi - nq_m)
        ax_c.plot([nq_lo, nq_hi], [i + 0.18, i + 0.18], color=C_TEAL, linewidth=1.6, zorder=3)
        ax_c.scatter([nq_m], [i + 0.18], s=38, color=C_TEAL, marker="D", edgecolors="white", linewidths=0.5, zorder=4,
                     label="NE Qilian (8/8 < 0)" if i == 0 else None)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([fold_labels[f] for f in df_lro["fold"]], fontsize=11.0)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.set_ylim(len(df_lro) - 0.35, -0.65)
    ax_c.set_xlim(-46, 5)
    ax_c.set_xlabel("Eastern permafrost CO₂ flux (Tg C yr⁻¹)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=2, frameon=False, fontsize=10.2, columnspacing=0.6, handletextpad=0.25)
    clean_ax(ax_c)
    panel_label(ax_c, "c", x=-0.38, y=1.10)

    # Panel d: East-West Gradient Paired Dumbbell + Shuffled-Tower Null Violin
    ax_d = fig.add_subplot(gs[1, 1])
    cut = v3_sum["phase1_tost_and_sign_probs"]["c2_longitude_cutoffs"]
    ew_rows = [
        ("Primary (94°E)", -79.25, +1.80),
        ("Cutoff 92°E", cut["92E"]["east_gCm2yr"], cut["92E"]["west_gCm2yr"]),
        ("Cutoff 93°E", cut["93E"]["east_gCm2yr"], cut["93E"]["west_gCm2yr"]),
        ("Cutoff 95°E", cut["95E"]["east_gCm2yr"], cut["95E"]["west_gCm2yr"]),
        ("NDVI = 0.20", -93.8, -0.04),
        ("RF only", -74.45, -16.20),
        ("GBDT only", -82.52, +17.01),
        ("Excl. Wang", -88.71, -12.61),
    ]
    yd = np.arange(len(ew_rows))
    ax_d.axvline(0, color="#111111", linewidth=0.9, linestyle="--", zorder=1)
    for i, (lbl, ev, wv) in enumerate(ew_rows):
        ax_d.plot([ev, wv], [i, i], color="#555555", linewidth=1.8, zorder=2)
        ax_d.scatter([ev], [i], s=54, color=C_NAVY, marker="o", edgecolors="white", linewidths=0.55, zorder=4,
                     label="East / Meadow" if i == 0 else None)
        ax_d.scatter([wv], [i], s=54, color=C_ORANGE, marker="s", edgecolors="white", linewidths=0.55, zorder=4,
                     label="West / Steppe" if i == 0 else None)
        tx = max(ev, wv, 0.0) + 5.0
        ax_d.text(tx, i, f"+{wv - ev:.0f}", va="center", ha="left", fontsize=10.6, color="#222222")

    y_null = len(ew_rows) + 0.65
    ax_d.axhline(len(ew_rows) - 0.25, color="#888888", linestyle=":", linewidth=0.9)
    shuf_we = surf["shuf_we"]
    parts = ax_d.violinplot([shuf_we], positions=[y_null], vert=False, widths=0.65, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(C_LGREY)
        pc.set_edgecolor(C_GREY)
        pc.set_alpha(0.85)
    ax_d.scatter(shuf_we, np.full_like(shuf_we, y_null) + np.random.default_rng(7).uniform(-0.12, 0.12, len(shuf_we)),
                 s=14, color=C_GREY, alpha=0.65, zorder=3)
    ax_d.scatter([77.44], [y_null], s=82, color=C_RED, marker="*", edgecolors="#111111", linewidths=0.55, zorder=5,
                 label="Obs. vs null")

    yticks_d = list(yd) + [y_null]
    ylabs_d = [r[0] for r in ew_rows] + ["Shuffled null"]
    ax_d.set_yticks(yticks_d)
    ax_d.set_yticklabels(ylabs_d, fontsize=11.0)
    ax_d.get_yticklabels()[0].set_fontweight("bold")
    ax_d.set_ylim(y_null + 0.65, -0.65)
    ax_d.set_xlim(-118, 98)
    ax_d.set_xlabel("Areal NEE or W − E contrast (g C m⁻² yr⁻¹)")
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=3, frameon=False, fontsize=10.0, columnspacing=0.55, handletextpad=0.25)
    clean_ax(ax_d)
    panel_label(ax_d, "d", x=-0.34, y=1.10)

    save_both(fig, "Fig1_Claims_C1_C2_Schematic_EasternSink_Gradient")


# =============================================================================
# FIGURE 2: Quantified Western-Central Detection Blind Spot
# =============================================================================
def make_fig2(static_maps, aoa, wp2, v2_sum, planb, ew_sum, v3_sum, df_flux, df_ann_loso):
    fig = plt.figure(figsize=(12.2, 9.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.56, hspace=0.46)

    # Panel a: AOA & Resolution Tiers — Legend ABOVE panel, Inset STRICTLY below 28N (0% QTP overlap!)
    ax_a = fig.add_subplot(gs[0, 0])
    bg_qtp = static_maps["qtp_domain_frac"] > 0.1
    pf_m = static_maps["pf2010_frac"] >= 0.20
    res_km = aoa["resolution_km"]
    tier = np.zeros_like(res_km, dtype=np.int8)
    tier[bg_qtp] = 1
    tier[pf_m & (res_km <= 6.0)] = 2
    tier[pf_m & (res_km > 6.0) & (res_km <= 30.0)] = 3
    tier[pf_m & (res_km > 30.0)] = 4

    cmap_aoa = ListedColormap(["#FFFFFF", "#E5E5E2", "#1B4F72", "#6FA8B8", "#E6AB02"])
    norm_aoa = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_aoa.N)
    ax_a.imshow(tier, extent=EXTENT, origin="upper", cmap=cmap_aoa, norm=norm_aoa, aspect="auto")
    ax_a.axvline(94.0, color="#111111", linestyle="--", linewidth=1.2)

    qtp_sites = df_flux[df_flux["domain"] != "PanArctic_Source"].groupby(["site_id", "domain"])[["lat", "lon"]].mean().reset_index()
    sp = qtp_sites[qtp_sites["domain"] == "QTP_Permafrost_Target"]
    sb = qtp_sites[qtp_sites["domain"] == "QTP_SFG_Bridge"]
    ax_a.scatter(sb["lon"], np.clip(sb["lat"], 28.1, 37.9), s=20, c="#555555", marker="o", edgecolors="white", linewidths=0.45, zorder=4)
    ax_a.scatter(sp["lon"], np.clip(sp["lat"], 28.1, 37.9), s=56, c=C_RED, marker="^", edgecolors="white", linewidths=0.7, zorder=5)

    # south_lim=20.4 -> inset top at y_frac=0.38 is lat=27.2 N (STRICTLY below 28.0 N!)
    format_geo_ax(ax_a, south_lim=20.4, north_lim=38.3)
    patches_a = [
        mpatches.Patch(color="#1B4F72", label="0.05° core (87%)"),
        mpatches.Patch(color="#6FA8B8", label="0.25° bridged (10%)"),
        mpatches.Patch(color="#E6AB02", label="0.50° extrap. (3%)"),
    ]
    ax_a.legend(handles=patches_a, loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=3, frameon=False,
                fontsize=9.4, columnspacing=0.55, handlelength=0.9, handletextpad=0.25)

    ax_ka = ax_a.inset_axes([0.17, 0.16, 0.34, 0.22])
    arc = df_flux[df_flux["domain"] == "PanArctic_Source"][["srad_wm2", "tsoil_k"]].dropna()
    qpf = df_flux[df_flux["domain"] == "QTP_Permafrost_Target"][["srad_wm2", "tsoil_k"]].dropna()
    ax_ka.scatter(arc["srad_wm2"].values[::4], arc["tsoil_k"].values[::4] - 273.15, s=4, c=C_SKY, alpha=0.35, rasterized=True)
    ax_ka.scatter(qpf["srad_wm2"].values, qpf["tsoil_k"].values - 273.15, s=6, c=C_RED, alpha=0.55, rasterized=True)
    ax_ka.set_xlim(0, 310)
    ax_ka.set_ylim(-25, 22)
    ax_ka.set_xticks([0, 150, 300])
    ax_ka.set_yticks([-20, 0, 20])
    ax_ka.set_xlabel("SW rad (W m⁻²)", fontsize=9.0, labelpad=1.2)
    ax_ka.set_ylabel("Tsoil (°C)", fontsize=9.0, labelpad=1.0)
    ax_ka.tick_params(labelsize=8.6, length=2.2, pad=1.0)
    ax_ka.set_facecolor("white")
    clean_ax(ax_ka)
    panel_label(ax_a, "a", x=-0.16, y=1.12)

    # Panel b: Progressive Transfer, Sparsity Remedies & Spatial-Block CV
    ax_b = fig.add_subplot(gs[0, 1])
    ext = v2_sum["part_A_WP2_V2_hires_and_ABCFlux_v2"]["loso_extended_11sites"]
    st8 = v2_sum["part_A_WP2_V2_hires_and_ABCFlux_v2"]["loso_strict_8sites"]
    s16_map = {r["mode"]: r for r in ew_sum["part3_site_equal_weighting_observability_wall"]}
    pb = planb["module1_global_fluxnet_and_chambers"]["loso_benchmarks"]
    sb_cv = v3_sum["phase1_spatial_block_cv"]

    models_b = [
        ("Naive Arctic", ext["M0_V1_5km"]["RMSE"], st8["M0_V1_5km"]["RMSE"]),
        ("Pooled QTP (5 km)", wp2["loso_cv_extended_permafrost"]["M3_Pooled_QTP_RF"]["RMSE_gC_m2_mo"], wp2["loso_cv_strict_28_38N_permafrost"]["M3_Pooled_QTP_RF"]["RMSE_gC_m2_mo"]),
        ("Target-Only (5 km)", wp2["loso_cv_extended_permafrost"]["M2_Target_Only_RF"]["RMSE_gC_m2_mo"], wp2["loso_cv_strict_28_38N_permafrost"]["M2_Target_Only_RF"]["RMSE_gC_m2_mo"]),
        ("5 km Hier. RF", ext["V1_M4_5km_20var_RF"]["RMSE"], st8["V1_M4_5km_20var_RF"]["RMSE"]),
        ("+ Global (164)", pb["G2_PanArctic_plus_ColdAlpineSteppe"]["summary"]["ext11_RMSE_ens"], pb["G2_PanArctic_plus_ColdAlpineSteppe"]["summary"]["strict8_RMSE_ens"]),
        ("Primary Sub-km", ext["V2_M4_M5_Ensemble"]["RMSE"], st8["V2_M4_M5_Ensemble"]["RMSE"]),
        ("Block CV (100 km)", sb_cv["buffer_100km"]["ext11_mo_rmse"], sb_cv["buffer_100km"]["strict8_mo_rmse"]),
        ("Block CV (150 km)", sb_cv["buffer_150km"]["ext11_mo_rmse"], sb_cv["buffer_150km"]["strict8_mo_rmse"]),
        ("+ BLH Chambers", pb["C3_Baseline_plus_BLH_AutoCh_Sec61GS"]["summary"]["ext11_RMSE_ens"], pb["C3_Baseline_plus_BLH_AutoCh_Sec61GS"]["summary"]["strict8_RMSE_ens"]),
        ("+ Site-Equal", s16_map["W2_SiteEqual_All_QTP"]["ext11_RMSE"], s16_map["W2_SiteEqual_All_QTP"]["strict8_RMSE"]),
    ]
    yb = np.arange(len(models_b))
    m0_e = ext["M0_V1_5km"]["RMSE"]
    ax_b.axvline(m0_e * 0.80, color=C_TEAL, linestyle="--", linewidth=1.1, label="−20% ref.")
    for i, (_, re11, rs8) in enumerate(models_b):
        ax_b.plot([re11, rs8], [i, i], color="#999999", linewidth=1.5, zorder=2)
        ax_b.scatter([re11], [i], s=54, color=C_NAVY, marker="o", edgecolors="white", linewidths=0.55, zorder=4,
                     label="Ext. 11-site" if i == 0 else None)
        ax_b.scatter([rs8], [i], s=52, color=C_ORANGE, marker="s", edgecolors="white", linewidths=0.55, zorder=4,
                     label="Strict 8-site" if i == 0 else None)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([m[0] for m in models_b], fontsize=11.0)
    ax_b.get_yticklabels()[5].set_fontweight("bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(15.2, 22.6)
    ax_b.set_xlabel("Held-out monthly RMSE (g C m⁻² mo⁻¹)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, frameon=False, fontsize=9.8, columnspacing=0.6, handletextpad=0.3)
    clean_ax(ax_b)
    panel_label(ax_b, "b", x=-0.38, y=1.12)

    # Panel c: Strict 12-Month Annual LOSO Calibration Scatter — Legend ABOVE panel, ZERO overlap with y-label or dots!
    ax_c = fig.add_subplot(gs[1, 0])
    d12 = df_ann_loso[(df_ann_loso["n_months"] == 12) & (df_ann_loso["site_id"] != "QTP_W15_Shuanghu")].copy()
    is_src = d12["obs_annual_gCm2yr"] >= 0
    is_tgl = d12["site_id"] == "QTP_LIU_TGL"
    is_blh = d12["site_id"] == "QTP_BLH_Yun"

    ax_c.fill_between([0, 175], -340, 0, color="#FCE8E6", alpha=0.72, zorder=0)
    ax_c.axhline(0, color="#222222", linewidth=1.0, linestyle="-")
    ax_c.axvline(0, color="#222222", linewidth=1.0, linestyle="-")
    ax_c.plot([-340, 175], [-340, 175], "k--", linewidth=0.95, alpha=0.75)

    ax_c.scatter(d12.loc[~is_src, "obs_annual_gCm2yr"], d12.loc[~is_src, "E0_NEE_raw_anchored"],
                 s=44, color=C_NAVY, marker="o", alpha=0.85, edgecolors="white", linewidths=0.5, zorder=4, label="Sink (23/23)")
    ax_c.scatter(d12.loc[is_src & is_blh, "obs_annual_gCm2yr"], d12.loc[is_src & is_blh, "E0_NEE_raw_anchored"],
                 s=64, color=C_ORANGE, marker="s", edgecolors="#111111", linewidths=0.65, zorder=5, label="Beiluhe (0/5)")
    ax_c.scatter(d12.loc[is_src & is_tgl, "obs_annual_gCm2yr"], d12.loc[is_src & is_tgl, "E0_NEE_raw_anchored"],
                 s=76, color=C_RED, marker="^", edgecolors="#111111", linewidths=0.65, zorder=6, label="Tanggula (0/5)")

    ax_c.text(88, -275, "False-negative\n0/10 recall", ha="center", va="center",
              fontsize=10.6, fontweight="bold", color=C_RED, linespacing=1.18)

    ax_c.set_xlim(-340, 175)
    ax_c.set_ylim(-340, 55)
    ax_c.set_xlabel("Observed annual NEE (g C m⁻² yr⁻¹)")
    ax_c.set_ylabel("Predicted NEE (g C m⁻² yr⁻¹)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=3, frameon=False, fontsize=9.8, columnspacing=0.55, handletextpad=0.25)
    clean_ax(ax_c)
    panel_label(ax_c, "c", x=-0.22, y=1.12)

    # Panel d: Space-for-Time Partial Slopes + Wide-Clearance Trend-Inflation Inset in Empty Lower-Left!
    ax_d = fig.add_subplot(gs[1, 1])
    st_tab = wp2["spurious_trend_diagnostic_P3"]["standardized_slopes_between_vs_within"]
    feat_map = [
        ("ndvi", "NDVI"),
        ("tair_k", "Air temp."),
        ("tsoil_k", "Soil temp."),
        ("swvl1", "Soil moist."),
        ("srad_wm2", "Solar rad."),
        ("grazing_lhgi", "Grazing"),
        ("ft_diurnal_frac", "Freeze–thaw"),
        ("alt_m", "Active layer"),
    ]
    yd = np.arange(len(feat_map))
    ax_d.axvline(0, color="#222222", linewidth=0.9, linestyle="--", zorder=1)
    for i, (fk, flbl) in enumerate(feat_map):
        sp_v = float(st_tab[fk]["between_site_spatial"])
        tm_v = float(st_tab[fk]["within_site_temporal"])
        ax_d.plot([sp_v, tm_v], [i, i], color="#666666", linewidth=1.8, zorder=2)
        ax_d.scatter([sp_v], [i], s=58, color=C_PURPLE, marker="D", edgecolors="white", linewidths=0.55, zorder=4,
                     label="Spatial slope" if i == 0 else None)
        ax_d.scatter([tm_v], [i], s=58, color=C_DARK, marker="o", edgecolors="white", linewidths=0.55, zorder=4,
                     label="Temporal slope" if i == 0 else None)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([f[1] for f in feat_map], fontsize=11.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-2.95, 1.15)
    ax_d.set_ylim(7.6, -0.6)
    ax_d.set_xlabel("Partial NEE sensitivity (g C m⁻² mo⁻¹ SD⁻¹)")
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=10.4, handletextpad=0.35)
    clean_ax(ax_d)

    # Wide-open empty lower-left (x in [-2.7, -1.0], rows 3.5..6.2 -> strictly above Active layer & far left of Grazing dot!)
    ax_tr = ax_d.inset_axes([0.14, 0.22, 0.34, 0.26])
    ax_tr.axvline(1.0, color="#444444", linestyle=":", linewidth=0.9)
    ax_tr.plot([0.90, 1.85], [0, 0], color=C_TEAL, linewidth=2.3)
    ax_tr.scatter([1.05], [0], s=40, color=C_TEAL, marker="o", zorder=4)
    ax_tr.plot([1.57, 4.62], [1, 1], color=C_RED, linewidth=2.3)
    ax_tr.scatter([1.57, 4.62], [1, 1], s=36, color=C_RED, marker="s", zorder=4)
    ax_tr.set_yticks([0, 1])
    ax_tr.set_yticklabels(["Ridge", "RF"], fontsize=9.6)
    ax_tr.set_ylim(-0.6, 1.6)
    ax_tr.set_xlim(0.4, 5.2)
    ax_tr.set_xticks([1, 3, 5])
    ax_tr.set_xlabel("Trend inflation (×)", fontsize=9.4, labelpad=1.2)
    ax_tr.tick_params(labelsize=9.0, length=2.2, pad=1.0)
    ax_tr.set_facecolor("white")
    clean_ax(ax_tr)
    panel_label(ax_d, "d", x=-0.30, y=1.12)

    save_both(fig, "Fig2_Claim_C3_Interior_Detection_BlindSpot")


# =============================================================================
# FIGURE 3: Cross-Product Concordance (Class A vs B) — ZERO LEGEND/CURVE OVERLAP
# =============================================================================
def make_fig3_products(wp3_sum, v2_maps, v2_sum, e0_sum, df_liu5, df_e0_ann, s17_sum):
    fig = plt.figure(figsize=(12.0, 9.5))
    gs = GridSpec(2, 2, figure=fig, wspace=0.46, hspace=0.56)

    val = wp3_sum["independent_validation_Sec6_7"]
    v1_hl = wp3_sum["headline_2001_2025_permafrost_budget_pf2010"]
    v2_hl = v2_sum["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]
    e0_w25 = e0_sum["multi_window_and_breakpoints_E0"]["windows"]["2001-2025"]
    l5 = v2_sum["part_C_Validation_Stream7_Liu2025_v4_5models"]

    # Panel a: Multi-Product Budget Forest Plot (legend ABOVE panel!)
    ax_a = fig.add_subplot(gs[0, 0])
    entries = [
        ("Primary E0 (90% UI)", e0_w25["mean_TgC_yr"], e0_w25["sigma_total"] * 1.64485, C_TEAL, "D"),
        ("3-Way Sens. (90% UI)", v2_hl["Total_Budget_TgC_yr"], v2_hl["Total_SD_TgC_yr"] * 1.64485, C_SKY, "o"),
        ("5 km Baseline", v1_hl["Total_Budget_NEE_plus_Fire_plus_RTS_TgC_yr"], v1_hl["Total_Uncertainty_1SD_TgC_yr"] * 1.64485, C_GREY, "o"),
        ("Liu et al. 5-Alg. (A)", l5["five_algorithm_ensemble_mean_TgC_yr"], l5["five_algorithm_structural_sd_TgC_yr"], C_ORANGE, "s"),
        ("TPG-NEE v1.0 (A)", val["TPG_NEE_v1_2001_2023"]["NEE_mean_TgC_yr"], val["TPG_NEE_v1_2001_2023"]["NEE_sd_TgC_yr"], C_GOLD, "s"),
        ("FLUXCOM-X (A)", val["FLUXCOM_X_2001_2021"]["NEE_mean_TgC_yr"], val["FLUXCOM_X_2001_2021"]["NEE_sd_TgC_yr"], C_PURPLE, "s"),
        ("QTP Grass. −NEP (A)", val["QTP_Grassland_Benchmark_2001_2021"]["NEE_mean_TgC_yr"], val["QTP_Grassland_Benchmark_2001_2021"]["NEE_sd_TgC_yr"], C_RED, "s"),
        ("CAMS v25r1 (B)", val["CAMS_v25r1_2001_2025"]["posterior_mean_TgC_yr"], val["CAMS_v25r1_2001_2025"]["posterior_sd_TgC_yr"], C_NAVY, "^"),
        ("GCAS2021 (B)", val["GCAS2021_2010_2019"]["bio_plus_fire_mean_TgC_yr"], val["GCAS2021_2010_2019"]["bio_posterior_sd_TgC_yr"], C_BLUE, "^"),
    ]
    short_cmip = {"CNRM-ESM2-1": "CNRM-ESM2-1", "CanESM5": "CanESM5", "IPSL-CM6A-LR": "IPSL-CM6A"}
    for cm_name, cm_d in val.get("CMIP6_ESMs_2001_2025", {}).items():
        entries.append((f"{short_cmip.get(cm_name, cm_name)} (B)", cm_d["net_C_release_minusNBP_mean_TgC_yr"], cm_d["net_C_release_minusNBP_sd_TgC_yr"], "#444444", "^"))

    e0_ci = e0_w25["CI90"]
    ax_a.axvspan(e0_ci[0], e0_ci[1], color=C_TEAL, alpha=0.11, zorder=0, label="90% plateau bound [−79.3, +38.1]")
    ax_a.axvline(0, color="#111111", linewidth=1.0, linestyle="--", zorder=2)
    ax_a.axhline(2.5, color="#999999", linestyle=":", linewidth=0.8)
    ax_a.axhline(6.5, color="#999999", linestyle=":", linewidth=0.8)

    for i, (_, mu, err, col, mk) in enumerate(entries):
        ax_a.plot([mu - err, mu + err], [i, i], color=col, linewidth=1.9, zorder=3)
        ax_a.scatter([mu], [i], s=52, color=col, marker=mk, edgecolors="#111111", linewidths=0.5, zorder=4)

    ax_a.set_yticks(np.arange(len(entries)))
    ax_a.set_yticklabels([e[0] for e in entries], fontsize=10.6)
    ax_a.get_yticklabels()[0].set_fontweight("bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(-115, 58)
    ax_a.set_xlabel("Permafrost CO₂ flux (Tg C yr⁻¹; >0 source)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=10.4)
    clean_ax(ax_a)
    panel_label(ax_a, "a", x=-0.42, y=1.09)

    # Panel b: East vs West Paired Dumbbell Across ALL 13 Products + Naive M0
    ax_b = fig.add_subplot(gs[0, 1])
    s_map = {r["product"]: r for r in s17_sum["part1_all_15_streams_east_west"]}
    ew_items = [
        ("Primary E0", "Primary_E0_Anchored"),
        ("GBDT-Only", "GBDT_Only_46"),
        ("RF-Only", "RF_Only_46"),
        ("Clean-35", "Clean35_ExclWang2026"),
        ("FLUXCOM-X (A)", "FLUXCOM_X"),
        ("TPG-NEE (A)", "TPG_NEE_v1"),
        ("Liu 5-Alg. (A)", "Liu2025_5Alg_Ensemble"),
        ("QTP Grass. (A)", "QTP_Grassland_negNEP"),
        ("GCAS2021 (B)", "GCAS2021_Inversion"),
        ("CAMS v25r1 (B)", "CAMS_v25r1_Inversion"),
        ("CNRM-ESM2-1 (B)", "CMIP6_CNRM-ESM2-1"),
        ("CanESM5 (B)", "CMIP6_CanESM5"),
        ("IPSL-CM6A (B)", "CMIP6_IPSL-CM6A-LR"),
        ("Naive Arctic M0", "Naive_PanArctic_M0"),
    ]
    ax_b.axvline(0, color="#111111", linewidth=0.95, linestyle="--", zorder=1)
    ax_b.axhline(7.5, color="#888888", linestyle=":", linewidth=0.85)
    ax_b.axhline(12.5, color=C_RED, linestyle=":", linewidth=0.9)

    for i, (lbl, k) in enumerate(ew_items):
        r = s_map[k]
        ev, wv = r["east_mean_gCm2yr"], r["west_mean_gCm2yr"]
        diff = r["west_minus_east_gCm2yr"]
        lcol = C_RED if k == "Naive_PanArctic_M0" else "#555555"
        ax_b.plot([ev, wv], [i, i], color=lcol, linewidth=1.8, zorder=2)
        ax_b.scatter([ev], [i], s=44, color=C_NAVY, marker="o", edgecolors="white", linewidths=0.5, zorder=4,
                     label="East ≥94°E" if i == 0 else None)
        ax_b.scatter([wv], [i], s=44, color=C_ORANGE, marker="s", edgecolors="white", linewidths=0.5, zorder=4,
                     label="West <94°E" if i == 0 else None)
        ax_b.text(118, i, f"+{diff:.1f}", va="center", ha="right", fontsize=10.2,
                  color=C_RED if k == "Naive_PanArctic_M0" else "#222222",
                  fontweight="bold" if i in (0, 8, 9, 13) else "normal")

    ax_b.set_yticks(np.arange(len(ew_items)))
    ax_b.set_yticklabels([x[0] for x in ew_items], fontsize=10.6)
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(-132, 122)
    ax_b.set_xticks([-100, -50, 0, 50])
    ax_b.set_xlabel("Areal NEE (g C m⁻² yr⁻¹; >0 source)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=10.6, handletextpad=0.35)
    clean_ax(ax_b)
    panel_label(ax_b, "b", x=-0.38, y=1.09)

    # Panel c: Seasonal Phase Comparison (Legend ABOVE panel -> 0% overlap with Jun-Jul drop!)
    ax_c = fig.add_subplot(gs[1, 0])
    mos = np.arange(1, 13)
    ax_c.plot(mos, v2_maps["mon_pf_nee_e0"].mean(axis=0), color=C_TEAL, linewidth=2.4, marker="o", markersize=4.4, label="Primary E0")
    ax_c.plot(mos, val["CAMS_v25r1_2001_2025"]["posterior_monthly_climatology_TgC_mo"], color=C_NAVY, linewidth=1.7, linestyle="--", marker="s", markersize=3.6, label="CAMS (B)")
    ax_c.plot(mos, val["GCAS2021_2010_2019"]["monthly_climatology_TgC_mo"], color=C_BLUE, linewidth=1.6, linestyle="-.", label="GCAS (B)")
    ax_c.plot(mos, val["TPG_NEE_v1_2001_2023"]["monthly_climatology_TgC_mo"], color=C_GOLD, linewidth=1.7, label="TPG-NEE (A)")
    ax_c.plot(mos, val["FLUXCOM_X_2001_2021"]["monthly_climatology_TgC_mo"], color=C_PURPLE, linewidth=1.7, linestyle=":", label="FLUXCOM-X (A)")
    ax_c.axhline(0, color="#444444", linewidth=0.85)
    ax_c.set_xticks(mos)
    ax_c.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax_c.set_ylim(-29, 9)
    ax_c.set_xlabel("Month")
    ax_c.set_ylabel("Monthly flux (Tg C mo⁻¹)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, frameon=False, fontsize=9.6, columnspacing=0.65, handletextpad=0.3)
    clean_ax(ax_c)
    panel_label(ax_c, "c", x=-0.20, y=1.18)

    # Panel d: Multi-Decadal Trajectories (Legend ABOVE panel -> 0% overlap with orange band or FLUXCOM-X!)
    ax_d = fig.add_subplot(gs[1, 1])
    yrs_25 = np.arange(2001, 2026)
    ax_d.plot(yrs_25, df_e0_ann["Total_E0_Budget_TgC"].values, color=C_TEAL, linewidth=2.3, label="Primary E0")
    lyrs, lmean, lsd = df_liu5["year"].values, df_liu5["Ensemble5_Mean_TgC"].values, df_liu5["Ensemble5_SD_TgC"].values
    ax_d.fill_between(lyrs, lmean - lsd, lmean + lsd, color=C_ORANGE, alpha=0.16)
    ax_d.plot(lyrs, lmean, color=C_ORANGE, linewidth=1.8, label="Liu 5-Alg. (±1 SD)")
    ax_d.plot(yrs_25, val["CAMS_v25r1_2001_2025"]["posterior_annual_series_TgC_yr"], color=C_NAVY, linestyle="--", linewidth=1.6, label="CAMS v25r1")
    ax_d.plot(np.arange(2001, 2024), val["TPG_NEE_v1_2001_2023"]["annual_series_2001_2023_TgC_yr"], color=C_GOLD, linewidth=1.5, label="TPG-NEE")
    ax_d.plot(np.arange(2001, 2022), val["FLUXCOM_X_2001_2021"]["NEE_annual_series_2001_2021_TgC_yr"], color=C_PURPLE, linestyle=":", linewidth=1.5, label="FLUXCOM-X")
    ax_d.axhline(0, color="#444444", linewidth=0.85)
    ax_d.set_ylim(-50, 10)
    ax_d.set_xlabel("Year")
    ax_d.set_ylabel("Annual CO₂ flux (Tg C yr⁻¹)")
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, frameon=False, fontsize=9.5, columnspacing=0.6, handletextpad=0.3)
    clean_ax(ax_d)
    panel_label(ax_d, "d", x=-0.20, y=1.18)

    save_both(fig, "Fig3_Product_Concordance_Claim_C2")


# =============================================================================
# FIGURE 4: Bounded Plateau Budget, 50-Spec Multiverse & 2D Surface — ZERO OVERLAP
# =============================================================================
def make_fig4_budget(e0_sum, df_e0_ann, df_ew_ann, df_mv, v3_sum, surf, df_flux, static_maps, v2_maps):
    fig = plt.figure(figsize=(12.2, 9.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.52, hspace=0.46)

    # Panel a: 2001-2025 Annual Trajectories + Right-Aligned Marginal PDF (Legend ABOVE -> Naive M0 100% visible!)
    gs_a = GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0, 0], wspace=0.05)
    ax_a = fig.add_subplot(gs_a[0, :4])
    ax_ad = fig.add_subplot(gs_a[0, 4], sharey=ax_a)

    yrs = df_e0_ann["year"].values
    tot_y = df_e0_ann["Total_E0_Budget_TgC"].values
    sig_tot = 35.68
    ax_a.fill_between(yrs, tot_y - 1.64485 * sig_tot, tot_y + 1.64485 * sig_tot,
                      color=C_TEAL, alpha=0.14, label="90% UI")
    ax_a.plot(yrs, df_ew_ann["West_Primary_TgC"].values, color=C_RED, linewidth=1.8, marker="s", markersize=3.2, label="West (+1.3)")
    ax_a.plot(yrs, df_ew_ann["East_Primary_TgC"].values, color=C_NAVY, linewidth=1.9, marker="^", markersize=3.5, label="East (−22.0)")
    ax_a.plot(yrs, tot_y, color=C_TEAL, linewidth=2.3, marker="o", markersize=3.6, label="Total (−20.6)")
    ax_a.plot(yrs, df_e0_ann["Legacy_3way_Budget_TgC"].values, color=C_PURPLE, linewidth=1.3, linestyle=":", label="3-way (−37.9)")
    ax_a.plot(yrs, v2_maps["yr_m0_vecmask_TgC"], color=C_GREY, linewidth=1.3, linestyle="--", label="M0 (−65.8)")
    ax_a.axhline(0, color="#111111", linewidth=0.95)
    ax_a.set_xlim(2000.5, 2025.5)
    ax_a.set_ylim(-106, 70)
    ax_a.set_xlabel("Year")
    ax_a.set_ylabel("Annual budget (Tg C yr⁻¹)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=3, frameon=False, fontsize=9.3, columnspacing=0.55, handletextpad=0.25)
    clean_ax(ax_a)

    y_grid = np.linspace(-106, 70, 300)
    for mu, sd, col in [(-22.03, 11.40, C_NAVY), (+1.31, 29.11, C_RED), (-20.60, 35.68, C_TEAL)]:
        pdf = norm.pdf(y_grid, mu, sd)
        pdf = pdf / pdf.max()
        ax_ad.fill_betweenx(y_grid, 0, pdf, color=col, alpha=0.22)
        ax_ad.plot(pdf, y_grid, color=col, linewidth=1.5)
    ax_ad.axhline(0, color="#111111", linewidth=0.95)
    ax_ad.set_xlim(0, 1.15)
    ax_ad.set_xticks([])
    ax_ad.set_xlabel("PDF", fontsize=10.6)
    plt.setp(ax_ad.get_yticklabels(), visible=False)
    clean_ax(ax_ad)
    ax_ad.spines["bottom"].set_visible(False)
    panel_label(ax_a, "a", x=-0.26, y=1.18)

    # Panel b: 50-Member Multiverse Raincloud + Named Stress Tests (short y-labels -> huge gap from PDF!)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvspan(-79.29, 38.08, color=C_TEAL, alpha=0.11, zorder=0, label="90% bound [−79.3, +38.1]")
    ax_b.axvline(0, color="#111111", linewidth=0.95, linestyle="--", zorder=2)

    groups_b = [
        ("MV: East (50)", df_mv["east_Tg"].values, C_NAVY),
        ("MV: West (50)", df_mv["west_Tg"].values, C_ORANGE),
        ("MV: Total (50)", df_mv["total_Tg"].values, C_TEAL),
    ]
    y_pos = 0
    yticks_b, ylabs_b = [], []
    rng_j = np.random.default_rng(11)
    for glbl, vals, col in groups_b:
        vp = ax_b.violinplot([vals], positions=[y_pos], vert=False, widths=0.68, showextrema=False)
        for pc in vp["bodies"]:
            pc.set_facecolor(col)
            pc.set_alpha(0.32)
            pc.set_edgecolor(col)
        ax_b.scatter(vals, np.full_like(vals, y_pos) + rng_j.uniform(-0.14, 0.14, len(vals)), s=13, color=col, alpha=0.72, zorder=3)
        ax_b.scatter([np.median(vals)], [y_pos], s=54, color="#111111", marker="|", linewidths=2.0, zorder=5)
        yticks_b.append(y_pos)
        ylabs_b.append(glbl)
        y_pos += 1.0

    ax_b.axhline(2.5, color="#888888", linestyle=":", linewidth=0.9)
    y_pos = 3.1
    named_pts = [
        ("Primary E0 (2010)", -20.60, C_TEAL, "o"),
        ("2020 degraded PF", -18.70, C_BLUE, "o"),
        ("GBDT / RF spread", (-8.5, -32.7), C_PURPLE, "range"),
        ("Excl. Wang (35)", -33.37, "#5C5470", "s"),
        ("Interior S1–S4", (-23.3, +24.1), C_RED, "range"),
    ]
    for nlbl, val_p, col, kind in named_pts:
        if kind == "range":
            ax_b.plot([val_p[0], val_p[1]], [y_pos, y_pos], color=col, linewidth=2.6, zorder=4)
            ax_b.scatter([val_p[0], val_p[1]], [y_pos, y_pos], s=44, color=col, edgecolors="white", linewidths=0.5, zorder=5)
        else:
            ax_b.scatter([val_p], [y_pos], s=54, color=col, marker=kind, edgecolors="#111111", linewidths=0.55, zorder=5)
        yticks_b.append(y_pos)
        ylabs_b.append(nlbl)
        y_pos += 0.92

    ax_b.set_yticks(yticks_b)
    ax_b.set_yticklabels(ylabs_b, fontsize=10.8)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-88, 48)
    ax_b.set_xlabel("Permafrost CO₂ flux (Tg C yr⁻¹)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=10.6)
    clean_ax(ax_b)
    panel_label(ax_b, "b", x=-0.34, y=1.18)

    # Panel c: Variance Share Ribbon + 2D Error-Correlation Contourf Surface
    gs_c = GridSpecFromSubplotSpec(6, 1, subplot_spec=gs[1, 0], hspace=0.40)
    ax_cr = fig.add_subplot(gs_c[0, 0])
    ax_c = fig.add_subplot(gs_c[1:, 0])

    shares = [(43.5, C_NAVY, "Sampling 44%"), (38.6, C_PURPLE, "Transfer 39%"), (11.8, C_TEAL, "12%"), (6.1, C_GOLD, "6%")]
    left = 0.0
    for sh, col, lbl in shares:
        ax_cr.barh([0], [sh], left=left, height=0.88, color=col, edgecolor="white", linewidth=0.9)
        ax_cr.text(left + sh / 2.0, 0, lbl, ha="center", va="center", fontsize=9.6, fontweight="bold", color="white" if sh > 7 else "#111111")
        left += sh
    ax_cr.set_xlim(0, 100)
    ax_cr.set_ylim(-0.55, 0.55)
    ax_cr.axis("off")

    rho_g = np.linspace(-0.30, 0.50, 81)
    sf_g = np.linspace(0.30, 1.20, 75)
    RHO, SF = np.meshgrid(rho_g, sf_g)
    base_c = np.array([23.34, 22.00, 12.14, 8.75, 0.14])
    HI90 = np.zeros_like(RHO)
    for i in range(RHO.shape[0]):
        for j in range(RHO.shape[1]):
            cs = base_c.copy()
            cs[0] *= SF[i, j]
            vs = float(np.sum(cs**2) + 2.0 * RHO[i, j] * sum(cs[a] * cs[b] for a in range(5) for b in range(a + 1, 5)))
            sd_t = math.sqrt(max(vs, 1.0) + 4.49**2)
            HI90[i, j] = -20.60 + 1.64485 * sd_t

    cf_c = ax_c.contourf(RHO, SF, HI90, levels=np.arange(0, 75, 5), cmap="cividis", extend="both")
    cs_c = ax_c.contour(RHO, SF, HI90, levels=[10, 20, 30, 38.1, 50, 60], colors="white", linewidths=1.0)
    ax_c.clabel(cs_c, fmt="%+.0f", fontsize=10.2, inline=True)
    ax_c.scatter([0.0], [1.0], s=86, color=C_RED, marker="*", edgecolors="white", linewidths=0.8, zorder=6)
    ax_c.set_xlabel("Error correlation, ρ")
    ax_c.set_ylabel("Sampling SD scale")
    add_vector_colorbar(fig, cf_c, ax_c, "Upper 90% bound (Tg C yr⁻¹)", fraction=0.046, pad=0.025)
    clean_ax(ax_c)
    panel_label(ax_cr, "c", x=-0.18, y=0.65)

    # Panel d: 2D Elevation x Longitude Permafrost NEE Surface
    ax_d = fig.add_subplot(gs[1, 1])
    lon_e = surf["lon_edges"]
    el_e = surf["elev_edges"] / 1000.0
    lon_m = 0.5 * (lon_e[:-1] + lon_e[1:])
    el_m = 0.5 * (el_e[:-1] + el_e[1:])
    sn = surf["surf_nee"]

    im_d = ax_d.pcolormesh(lon_e, el_e, sn, cmap=CMAP_NEE_BW, norm=TwoSlopeNorm(vmin=-120, vcenter=0.0, vmax=60), shading="flat")
    LON2, EL2 = np.meshgrid(lon_m, el_m)
    ax_d.contourf(LON2, EL2, np.where(np.isfinite(sn) & (sn > 0), 1.0, 0.0), levels=[0.5, 1.5], colors="none", hatches=["////"], alpha=0.0, zorder=3)
    ax_d.contour(LON2, EL2, np.nan_to_num(sn, nan=-999.0), levels=[-60, -30, 0, 15], colors=["white", "white", "#111111", "#111111"],
                 linewidths=[0.8, 0.8, 1.5, 0.9], linestyles=["-", "-", "-", ":"], zorder=4)
    ax_d.axvline(94.0, color="#111111", linestyle="--", linewidth=1.25, zorder=5)
    ax_d.axhline(5.0, color="#111111", linestyle=":", linewidth=1.1, zorder=5)

    pf_meta = df_flux[df_flux["domain"] == "QTP_Permafrost_Target"].groupby("site_id").agg(
        lon=("lon", "mean"), lat=("lat", "mean")
    ).reset_index()
    elev_lookup = {
        "QTP_LIU_TGL": 5.10, "QTP_W15_Shuanghu": 4.95, "QTP_LIU_TGLW": 4.98,
        "QTP_BLH_Yun": 4.63, "QTP_LIU_TTL": 4.53, "QTP_LIU_MD": 4.27,
        "QTP_LIU_SL": 3.89, "QTP_CN-Dsh": 3.89, "QTP_CN-You": 4.13,
        "QTP_CN-Jng": 3.85, "QTP_LIU_XYH": 3.85,
    }
    pf_meta["elev_km"] = pf_meta["site_id"].map(elev_lookup).fillna(4.3)
    ax_d.scatter(pf_meta["lon"], pf_meta["elev_km"], s=58, c="#111111", marker="^", edgecolors="white", linewidths=0.8, zorder=7, label="Permafrost towers (11)")

    ax_d.set_xlim(78, 102)
    ax_d.set_ylim(3.8, 5.6)
    ax_d.set_xlabel("Longitude (°E)")
    ax_d.set_ylabel("Elevation (km a.s.l.)")
    add_vector_colorbar(fig, im_d, ax_d, "Mean NEE (g C m⁻² yr⁻¹)", fraction=0.046, pad=0.025)
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=10.4)
    clean_ax(ax_d)
    panel_label(ax_d, "d", x=-0.18, y=1.10)

    save_both(fig, "Fig4_Claim_C4_Bounded_Plateau_Budget_Multiverse")


# =============================================================================
# FIGURE 5: Process Attribution — ZERO INSET/LEGEND OVERLAP + VECTOR COLORBARS
# =============================================================================
def make_fig5_process(e0_sum, wp1_sum, v2_maps, static_maps, df_fence):
    fig = plt.figure(figsize=(12.0, 9.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.56, hspace=0.46)

    sp = e0_sum["seasonal_and_phenology_E0"]
    fac = sp["grazing_x_ft_factorial_E0"]

    # Panel a: Monthly GPP / Reco / NEE — Legend ABOVE panel, Inset STRICTLY above +Reco peak (+50)!
    ax_a = fig.add_subplot(gs[0, 0])
    months = np.arange(1, 13)
    m_nee = v2_maps["mon_pf_nee_e0"].mean(axis=0)
    m_nee_sd = v2_maps["mon_pf_nee_e0"].std(axis=0)
    m_gpp = -v2_maps["mon_pf_gpp_e0"].mean(axis=0)
    m_rec = v2_maps["mon_pf_rec_e0"].mean(axis=0)

    ax_a.axvspan(4.5, 5.5, color="#F5E6C4", alpha=0.65, label="F–T shoulders")
    ax_a.axvspan(8.5, 9.5, color="#F5E6C4", alpha=0.65)
    ax_a.fill_between(months, 0, m_rec, color=C_ORANGE, alpha=0.28, label="+Reco")
    ax_a.plot(months, m_rec, color=C_ORANGE, linewidth=1.6)
    ax_a.fill_between(months, 0, m_gpp, color=C_TEAL, alpha=0.28, label="−GPP")
    ax_a.plot(months, m_gpp, color=C_TEAL, linewidth=1.6)
    ax_a.fill_between(months, m_nee - m_nee_sd, m_nee + m_nee_sd, color="#111111", alpha=0.14)
    ax_a.plot(months, m_nee, color="#111111", linewidth=2.4, marker="o", markersize=4.2, label="NEE (±1 SD)")
    ax_a.axhline(0, color="#333333", linewidth=0.85)
    ax_a.set_xticks(months)
    ax_a.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    # Raise ylim top to 132 so inset at y_frac=0.66 starts at y=+56 (STRICTLY above the +50 +Reco peak!)
    ax_a.set_ylim(-88, 132)
    ax_a.set_yticks([-75, -50, -25, 0, 25, 50, 75, 100])
    ax_a.set_xlabel("Month")
    ax_a.set_ylabel("Monthly flux (Tg C mo⁻¹)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, frameon=False, fontsize=10.0, columnspacing=0.8, handletextpad=0.3)
    clean_ax(ax_a)

    # Inset placed strictly above +Reco peak in pure empty upper-right (y >= +58, x = Sep-Dec)
    df_blh = pd.read_csv(TAB_DIR / "wp1_beiluhe_chamber_tower_paired.csv")
    ax_bi = ax_a.inset_axes([0.67, 0.67, 0.31, 0.31])
    ax_bi.scatter(df_blh["ec_NEE_gC_m2"], df_blh["chamber_NEE_gC_m2"], s=10, c=C_NAVY, alpha=0.58)
    ax_bi.plot([-35, 35], [-35, 35], "k--", linewidth=0.85)
    ax_bi.axhline(0, color="#888888", linewidth=0.5)
    ax_bi.axvline(0, color="#888888", linewidth=0.5)
    ax_bi.set_xlim(-35, 35)
    ax_bi.set_ylim(-35, 35)
    ax_bi.set_xticks([-30, 0, 30])
    ax_bi.set_yticks([-30, 0, 30])
    ax_bi.set_xlabel("EC", fontsize=9.2, labelpad=1.0)
    ax_bi.set_ylabel("Chamber", fontsize=9.2, labelpad=1.0)
    ax_bi.tick_params(labelsize=8.6, length=2.2, pad=1.0)
    ax_bi.set_facecolor("white")
    clean_ax(ax_bi)
    panel_label(ax_a, "a", x=-0.18, y=1.18)

    # Panel b: Polar Clock (Legend cleanly centered below circle)
    ax_b = fig.add_subplot(gs[0, 1], projection="polar")
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    width = 2 * np.pi / 12.0 * 0.82
    mon_mat = v2_maps["mon_pf_nee_e0"]
    ann_s = mon_mat.sum(axis=1)
    cov_mo = np.array([np.cov(mon_mat[:, m], ann_s, ddof=1)[0, 1] / np.var(ann_s, ddof=1) * 100.0 for m in range(12)])
    cov_pos = np.clip(cov_mo, 0, None)
    cols_p = [C_ORANGE if m in (0, 1, 2, 3, 9, 10, 11) else (C_GOLD if m in (4, 8) else C_TEAL) for m in range(12)]
    ax_b.bar(theta, cov_pos, width=width, color=cols_p, alpha=0.82, edgecolor="#222222", linewidth=0.7)
    t_wrap = np.append(theta, theta[0])
    nee_r = np.append(np.abs(m_nee), np.abs(m_nee[0]))
    ax_b.plot(t_wrap, nee_r, color="#111111", linewidth=1.8, marker="o", markersize=3.8)
    ax_b.set_theta_zero_location("N")
    ax_b.set_theta_direction(-1)
    ax_b.set_xticks(theta)
    ax_b.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=10.8)
    ax_b.set_rlabel_position(315)
    ax_b.set_ylim(0, 38)
    ax_b.set_yticks([10, 20, 30])
    ax_b.set_yticklabels(["10%", "20%", "30%"], fontsize=9.8)
    ax_b.grid(linestyle=":", linewidth=0.5, alpha=0.6)
    p_leg = [
        mpatches.Patch(color=C_TEAL, alpha=0.82, label=f"Summer ({sp['cov_share_Summer_pct']:.1f}%)"),
        mpatches.Patch(color=C_GOLD, alpha=0.82, label=f"May/Sep ({sp['cov_share_Shoulder_pct']:.1f}%)"),
        mpatches.Patch(color=C_ORANGE, alpha=0.82, label=f"Oct–Apr ({sp['cov_share_Oct_Apr_pct']:.1f}%)"),
    ]
    ax_b.legend(handles=p_leg, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=9.8, columnspacing=0.6, handlelength=0.9, handletextpad=0.3)
    panel_label(ax_b, "b", x=-0.22, y=1.10)

    # Panel c: Spatial Grazing-Induced ΔNEE Map + VECTOR colorbar
    ax_c = fig.add_subplot(gs[1, 0])
    pf_mask = (static_maps["pf2010_frac"] >= 0.20) & ((1.0 - v2_maps["water_ice_vec_frac"]) > 0.1)
    dgraz = np.where(pf_mask, v2_maps["delta_grazing_e0_gCm2yr"], np.nan)
    vlim_g = max(float(np.nanpercentile(np.abs(dgraz), 96)), 10.0)
    bg_sfg = (static_maps["qtp_domain_frac"] > 0.1) & (~pf_mask)
    ax_c.imshow(np.where(bg_sfg, 1.0, np.nan), extent=EXTENT, origin="upper", cmap=ListedColormap(["#EAEAEA"]), aspect="auto")
    im_c = ax_c.imshow(dgraz, extent=EXTENT, origin="upper", cmap=CMAP_NEE_BW,
                       norm=TwoSlopeNorm(vmin=-vlim_g, vcenter=0.0, vmax=vlim_g), aspect="auto")
    LON, LAT = np.meshgrid(static_maps["lons"], static_maps["lats"])
    ax_c.contourf(LON, LAT, np.where(np.isfinite(dgraz) & (dgraz > 0), 1.0, 0.0), levels=[0.5, 1.5], colors="none", hatches=["////"], alpha=0.0, zorder=3)
    ax_c.scatter(df_fence["lon"], df_fence["lat"], s=58, c=C_GOLD, edgecolors="#111111", linewidths=0.85,
                 marker="D", label="Paired fenced sites (6 counties)", zorder=6)
    format_geo_ax(ax_c, south_lim=25.2, north_lim=38.3)
    add_vector_colorbar(fig, im_c, ax_c, "Grazing ΔNEE (g C m⁻² yr⁻¹)", fraction=0.044, pad=0.025)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="none", fontsize=10.2)
    panel_label(ax_c, "c", x=-0.18, y=1.04)

    # Panel d: 2x2 Heatmap (VECTOR colorbar) + RTS Lollipop
    gs_d = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.12, 1.0], hspace=0.52)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    mat_2x2 = np.array([
        [fac["low_grazResid_low_FT_gCm2yr"], fac["low_grazResid_high_FT_gCm2yr"]],
        [fac["high_grazResid_low_FT_gCm2yr"], fac["high_grazResid_high_FT_gCm2yr"]],
    ])
    im_2 = ax_d1.imshow(mat_2x2, cmap=CMAP_NEE_BW, norm=TwoSlopeNorm(vmin=-42, vcenter=0.0, vmax=42), aspect="auto")
    for r_i in range(2):
        for c_i in range(2):
            v = mat_2x2[r_i, c_i]
            ax_d1.text(c_i, r_i, f"{v:+.1f}\ng C m⁻² yr⁻¹", ha="center", va="center",
                       fontsize=10.6, fontweight="bold", color="white" if v < -22 else "#111111", linespacing=1.08)
    ax_d1.set_xticks([0, 1])
    ax_d1.set_xticklabels(["Low F–T", "High F–T"], fontsize=11.2)
    ax_d1.set_yticks([0, 1])
    ax_d1.set_yticklabels(["Low graz.", "High graz."], fontsize=11.2)
    add_vector_colorbar(fig, im_2, ax_d1, "NEE", fraction=0.055, pad=0.03, label_size=11.2, tick_size=10.2)

    rts = wp1_sum["rts_abrupt_thaw_perturbation"]
    rts_items = [
        ("Control", rts["Control"]["NEE_gC_m2_d_mean"], C_NAVY),
        ("Veg. raft", rts["Vegetated raft"]["NEE_gC_m2_d_mean"], C_TEAL),
        ("Disturbed", rts["Disturbed ground"]["NEE_gC_m2_d_mean"], C_ORANGE),
        ("Slump scar", rts["Exposed"]["NEE_gC_m2_d_mean"], C_RED),
    ]
    yr_i = np.arange(len(rts_items))
    ax_d2.axvline(0, color="#222222", linewidth=0.95, linestyle="--")
    for i, (_, v, col) in enumerate(rts_items):
        ax_d2.plot([0, v], [i, i], color=col, linewidth=2.3)
        ax_d2.scatter([v], [i], s=62, color=col, marker="o", edgecolors="#111111", linewidths=0.55, zorder=4)
        ax_d2.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.2f}", va="center",
                   ha="left" if v >= 0 else "right", fontsize=10.6, fontweight="bold", color="#222222")
    ax_d2.set_yticks(yr_i)
    ax_d2.set_yticklabels([x[0] for x in rts_items], fontsize=11.0)
    ax_d2.invert_yaxis()
    ax_d2.set_xlim(-1.12, 0.90)
    ax_d2.set_xlabel("Field RTS daily NEE (g C m⁻² d⁻¹)")
    clean_ax(ax_d2)
    panel_label(ax_d1, "d", x=-0.26, y=1.10)

    save_both(fig, "Fig5_Process_Attribution_Seasonal_Grazing_Thermal")


# =============================================================================
# FIGURE 6: Qiangtang-Hoh Xil Priority Network, Power & Direct Refit — ZERO OVERLAP
# =============================================================================
def make_fig6(v2_sum, v2_sens, e0_sum, v2_maps, df_flux, static_maps, planb, df_refit, df_inj):
    fig = plt.figure(figsize=(12.0, 9.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.40, hspace=0.58)

    wp5 = v2_sum["part_B_WP3_WP4_WP5_V2_full_data"]["wp5_v2_observation_priority"]
    wp5_ext = v2_sens["wp5_v2_extended_diagnostics"]
    top5 = pd.DataFrame(wp5["top5_proposed_towers_v2"])
    bg_mask = (static_maps["qtp_domain_frac"] > 0.1) & (static_maps["pf2010_frac"] < 0.1)
    enkf_info = planb["module2_advance4_refit_and_enkf_wp5"]["nonparametric_enkf_B60"]
    ref_info = planb["module2_advance4_refit_and_enkf_wp5"]["direct_refit_eq4"]

    # Panel a: Marginal Variance Drop Map + VECTOR colorbar + blank southern legend
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(np.where(bg_mask, 1.0, np.nan), extent=EXTENT, origin="upper", cmap=ListedColormap(["#ECEAE4"]), aspect="auto")
    p_ens = v2_maps["priority_ens_v2_005"]
    im_a = ax_a.imshow(p_ens, extent=EXTENT, origin="upper", cmap="magma_r", vmin=0, vmax=45, aspect="auto")
    LON, LAT = np.meshgrid(static_maps["lons"], static_maps["lats"])
    ax_a.contour(LON, LAT, np.nan_to_num(p_ens, nan=0.0), levels=[15, 25, 35], colors=["#333333", "#111111", "white"], linewidths=0.6, alpha=0.65)

    pf_sites = df_flux[df_flux["domain"] == "QTP_Permafrost_Target"].groupby("site_id")[["lat", "lon"]].mean().reset_index()
    ax_a.scatter(pf_sites["lon"], np.clip(pf_sites["lat"], 28.1, 37.9), s=44, c=C_SKY, marker="^",
                 edgecolors="#111111", linewidths=0.7, label="Existing PF (11)", zorder=5)
    ax_a.scatter(top5["lon"], top5["lat"], s=110, c="#00E5FF", marker="*",
                 edgecolors="#111111", linewidths=0.85, label="GP Top-5 (#1–#5)", zorder=7)
    e1 = enkf_info["sequential_5_tower_network"][0]
    ax_a.scatter([e1["lon"]], [e1["lat"]], s=72, c=C_TEAL, marker="D",
                 edgecolors="white", linewidths=0.9, label="EnKF #1 (Hoh Xil)", zorder=8)
    for _, tr in top5.iterrows():
        rk = int(tr["rank"])
        if rk == 2:
            ofs = (7, -11)
        elif rk in (4, 5):
            ofs = (-18, -12)
        else:
            ofs = (5, 4)
        ax_a.annotate(
            f"#{rk}", (tr["lon"], tr["lat"]), xytext=ofs, textcoords="offset points",
            fontsize=10.4, fontweight="bold", color="white" if rk in (1, 2) else "#111111",
            path_effects=[pe.withStroke(linewidth=2.4, foreground="#111111" if rk in (1, 2) else "white")],
            zorder=9,
        )

    format_geo_ax(ax_a, south_lim=24.0, north_lim=38.3)
    add_vector_colorbar(fig, im_a, ax_a, "Single-tower GP variance drop (%)", fraction=0.044, pad=0.025)
    ax_a.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="none", fontsize=9.6, columnspacing=0.6, handletextpad=0.25)
    panel_label(ax_a, "a", x=-0.16, y=1.10)

    # Panel b: Cross-Family Top-Decile Stability Map — Legend ABOVE, EnKF inset STRICTLY below 28N!
    ax_b = fig.add_subplot(gs[0, 1])
    p_rf = v2_maps["priority_rf_v2_005"]
    p_gb = v2_maps["priority_gb_v2_005"]
    q90_rf = float(np.nanpercentile(v2_maps["map_rf_v2_025"], 90))
    q90_gb = float(np.nanpercentile(v2_maps["map_gb_v2_025"], 90))
    ov_cat = np.zeros_like(p_rf, dtype=np.int8)
    ov_cat[bg_mask] = 1
    ov_cat[np.isfinite(p_rf)] = 2
    ov_cat[(p_rf >= q90_rf) & (p_gb < q90_gb)] = 3
    ov_cat[(p_rf < q90_rf) & (p_gb >= q90_gb)] = 4
    ov_cat[(p_rf >= q90_rf) & (p_gb >= q90_gb)] = 5

    cmap_b = ListedColormap(["#FFFFFF", "#EAEAE6", "#CFD8DC", "#5C8AB5", "#E6AB02", "#8E1616"])
    norm_b = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_b.N)
    ax_b.imshow(ov_cat, extent=EXTENT, origin="upper", cmap=cmap_b, norm=norm_b, aspect="auto")
    ax_b.axvline(94.0, color="#111111", linestyle="--", linewidth=1.2)
    # south_lim=20.4 -> inset top at y_frac=0.38 is lat=27.2 N (STRICTLY below 28.0 N!)
    format_geo_ax(ax_b, south_lim=20.4, north_lim=38.3)
    patches_b = [
        mpatches.Patch(color="#8E1616", label="Consensus top 10% (96.8%)"),
        mpatches.Patch(color="#5C8AB5", label="RF only"),
        mpatches.Patch(color="#E6AB02", label="GBDT only"),
        mpatches.Patch(color="#CFD8DC", label="Other PF"),
    ]
    ax_b.legend(handles=patches_b, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, frameon=False, fontsize=9.6, columnspacing=0.75, handlelength=0.95, handletextpad=0.3)

    ax_bi = ax_b.inset_axes([0.17, 0.16, 0.31, 0.22])
    ax_bi.scatter(df_refit["gp_var_red_pct"], df_refit["enkf_var_red_pct"], s=14, c=C_NAVY, alpha=0.75)
    ax_bi.set_xticks([0, 20, 40])
    ax_bi.set_yticks([0, 30, 60])
    ax_bi.set_xlabel("GP Δσ² (%)", fontsize=9.0, labelpad=1.0)
    ax_bi.set_ylabel("EnKF Δσ² (%)", fontsize=9.0, labelpad=1.0)
    ax_bi.tick_params(labelsize=8.6, length=2.2, pad=1.0)
    ax_bi.set_facecolor("white")
    clean_ax(ax_bi)
    panel_label(ax_b, "b", x=-0.16, y=1.16)

    # Panel c: Sequential 5-Tower Payoff — Legend ABOVE panel so West MDF80 inset has 100% empty upper-right!
    ax_c = fig.add_subplot(gs[1, 0])
    ranks = np.concatenate([[0], top5["rank"].values])
    cum_var = np.concatenate([[0.0], top5["cum_var_red_pct"].values])
    cal_ratio = e0_sum["wp5_synchronized_LTV_calibration"]["loso_calibration_ratio"]
    boot_sh = e0_sum["wp5_synchronized_LTV_calibration"]["boot_within_variance_share_pct"] / 100.0
    cum_var_cal = cum_var * cal_ratio
    tot_sd_cal = np.array([(1.0 - math.sqrt(1.0 - boot_sh * (v / 100.0))) * 100.0 for v in cum_var_cal])

    ks = wp5_ext["kernel_sensitivity_envelope"]
    v1_lo, v1_hi = min(k["epistemic_var_red_1tower_pct"] for k in ks), max(k["epistemic_var_red_1tower_pct"] for k in ks)
    v5_lo, v5_hi = min(k["epistemic_var_red_5tower_pct"] for k in ks), max(k["epistemic_var_red_5tower_pct"] for k in ks)
    env_lo = np.concatenate([[0.0], cum_var[1:] * np.linspace(v1_lo / cum_var[1], v5_lo / cum_var[5], 5)])
    env_hi = np.concatenate([[0.0], cum_var[1:] * np.linspace(v1_hi / cum_var[1], v5_hi / cum_var[5], 5)])

    ax_c.fill_between(ranks, env_lo, env_hi, color=C_ORANGE, alpha=0.14, label="7-kernel GP")
    ax_c.plot(ranks, cum_var, color=C_ORANGE, linewidth=2.0, marker="o", markersize=4.6, label="GP uncal.")
    ax_c.plot(ranks, cum_var_cal, color=C_RED, linewidth=2.0, linestyle="--", marker="D", markersize=4.4, label="Cal. GP (21→36%)")
    ax_c.plot(ranks, tot_sd_cal, color=C_TEAL, linewidth=2.1, marker="^", markersize=4.8, label="Cal. SD (5→8%)")

    ref_gp1 = float(df_refit.loc[df_refit["tag"] == "Top5_GP", "refit_var_red_pct"].iloc[0])
    ref_gp5_v = ref_info["joint_5tower_gp_refit"]["boot_var_red_pct"]
    ref_gp5_sd = ref_info["joint_5tower_gp_refit"]["total_budget_sd_red_pct"]
    ref_e1_sd = ref_info["best_single_outside_100km"]["refit_total_budget_sd_red_pct"]
    ax_c.scatter([1, 5], [ref_gp1, ref_gp5_v], s=88, c=C_PURPLE, marker="*", edgecolors="#111111", linewidths=0.7, zorder=9, label="Refit var. (57→84%)")
    ax_c.scatter([1, 5], [ref_e1_sd, ref_gp5_sd], s=56, c=C_NAVY, marker="s", edgecolors="#111111", linewidths=0.7, zorder=9, label="Refit SD (17→20%)")

    ax_c.set_xticks(ranks)
    ax_c.set_xticklabels(["0", "+#1", "+#2", "+#3", "+#4", "+#5"])
    ax_c.set_xlabel("Sequential priority towers added")
    ax_c.set_ylabel("Uncertainty reduction (%)")
    ax_c.set_ylim(0, 142)
    ax_c.set_yticks([0, 30, 60, 90, 120])
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=2, frameon=False, fontsize=9.2, columnspacing=0.65, handletextpad=0.3, labelspacing=0.22)
    clean_ax(ax_c)

    # Wide-open upper-left/upper-center above curves (zero legend collision!)
    ax_pw = ax_c.inset_axes([0.52, 0.65, 0.44, 0.31])
    p_prio = df_inj[(df_inj["placement"] == "Priority_Qiangtang_HohXil") & (df_inj["regime"] == "Known_Source_60")]
    p_east = df_inj[(df_inj["placement"] == "Eastern_Margin_Control") & (df_inj["regime"] == "Known_Source_60")]
    ax_pw.plot(p_prio["k_towers"], p_prio["west_mdf80_Tg"], color=C_PURPLE, linewidth=1.8, marker="o", markersize=3.4, label="Qiangtang")
    ax_pw.plot(p_east["k_towers"], p_east["west_mdf80_Tg"], color=C_GREY, linewidth=1.5, linestyle="--", marker="s", markersize=3.0, label="East ctrl")
    ax_pw.set_xlabel("New towers", fontsize=9.0, labelpad=1.0)
    ax_pw.set_ylabel("West MDF₈₀", fontsize=9.0, labelpad=1.0)
    ax_pw.set_ylim(15, 60)
    ax_pw.set_yticks([20, 35, 50])
    ax_pw.set_xticks([0, 2, 4])
    ax_pw.tick_params(labelsize=8.6, length=2.2, pad=1.0)
    ax_pw.legend(loc="upper right", frameon=False, fontsize=8.6, handlelength=1.1, handletextpad=0.25, labelspacing=0.18)
    ax_pw.set_facecolor("white")
    clean_ax(ax_pw)
    panel_label(ax_c, "c", x=-0.16, y=1.24)

    # Panel d: Direct Refit vs EnKF + Upper-Left Bias-Shift Inset (zero overlap with dots or curves!)
    ax_d = fig.add_subplot(gs[1, 1])
    is_top = df_refit["tag"].isin(["Top5_GP", "Top5_EnKF"])
    is_neg = df_refit["tag"].str.startswith("NegCtrl")
    is_str = df_refit["tag"] == "Stratified"

    ax_d.scatter(df_refit.loc[is_str, "enkf_var_red_pct"], df_refit.loc[is_str, "refit_var_red_pct"],
                 s=40, c=C_BLUE, alpha=0.72, edgecolors="#111111", linewidths=0.5, marker="o", label="Stratified (33)")
    ax_d.scatter(df_refit.loc[is_top, "enkf_var_red_pct"], df_refit.loc[is_top, "refit_var_red_pct"],
                 s=90, c=C_RED, edgecolors="#111111", linewidths=0.75, marker="*", zorder=6, label="Top-5 (43.7%)")
    ax_d.scatter(df_refit.loc[is_neg, "enkf_var_red_pct"], df_refit.loc[is_neg, "refit_var_red_pct"],
                 s=64, c=C_GOLD, edgecolors="#111111", linewidths=0.75, marker="X", zorder=7, label="Neg. ctrl (12.5%)")
    ax_d.plot([0, 82], [0, 82], "k--", linewidth=1.0, label="1:1 line")
    ax_d.axhline(0, color="#888888", linewidth=0.6, linestyle=":")

    for lbl_p, cidx_p, ofs in [("Hoh Xil #1", 632, (-74, 10)), ("W. Qiangtang #1", 956, (-14, -24))]:
        row_p = df_refit[df_refit["cand_idx"] == cidx_p]
        if len(row_p):
            ax_d.annotate(lbl_p, (float(row_p["enkf_var_red_pct"].iloc[0]), float(row_p["refit_var_red_pct"].iloc[0])),
                          xytext=ofs, textcoords="offset points", fontsize=10.0, fontweight="bold",
                          arrowprops=dict(arrowstyle="->", color="#444444", lw=0.75))

    ax_d.set_xlim(-2, 84)
    ax_d.set_ylim(-14, 96)
    ax_d.set_xlabel("EnKF predicted variance drop (%)")
    ax_d.set_ylabel("Direct refit Δσ² (%)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=9.8, labelspacing=0.20, handletextpad=0.35)
    clean_ax(ax_d)

    # Inset cleanly in upper-left above ALL scatter dots (y_frac=0.64 -> y >= 56); legend above y=0 inside inset!
    ax_inj = ax_d.inset_axes([0.14, 0.65, 0.35, 0.32])
    ax_inj.plot(p_prio["k_towers"], p_prio["tgl_pred_gCm2yr"], color=C_RED, linewidth=1.6, marker="^", markersize=3.2, label="Tanggula")
    ax_inj.plot(p_prio["k_towers"], p_prio["blh_pred_gCm2yr"], color=C_ORANGE, linewidth=1.6, marker="s", markersize=3.0, label="Beiluhe")
    ax_inj.axhline(0, color="#222222", linewidth=0.7, linestyle="--")
    ax_inj.set_xticks([0, 2, 4])
    ax_inj.set_yticks([-100, -50, 0])
    ax_inj.set_ylim(-118, 56)
    ax_inj.set_xlabel("Injected towers", fontsize=9.0, labelpad=1.0)
    ax_inj.set_ylabel("Pred. NEE", fontsize=9.0, labelpad=1.0)
    ax_inj.tick_params(labelsize=8.6, length=2.2, pad=1.0)
    ax_inj.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.0, columnspacing=0.45, handlelength=0.9, handletextpad=0.2)
    ax_inj.set_facecolor("white")
    clean_ax(ax_inj)
    panel_label(ax_d, "d", x=-0.16, y=1.24)

    save_both(fig, "Fig6_Claim_C5_Priority_Network_Power_Refit")


# =============================================================================
# EXTENDED DATA FIGURE 1: Sub-km Gains, Phenology, Warming Forest & Thermal Audit
# =============================================================================
def make_extended_fig1(v2_sum, e0_sum, df_e0_ann, df_al, df_warm):
    fig = plt.figure(figsize=(12.0, 9.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.44, hspace=0.44)

    # Panel a: Sub-km Neighborhood & Harmonization Cleveland Lollipop
    ax_a = fig.add_subplot(gs[0, 0])
    ext = v2_sum["part_A_WP2_V2_hires_and_ABCFlux_v2"]["loso_extended_11sites"]
    abc = v2_sum["part_A_WP2_V2_hires_and_ABCFlux_v2"]["abcflux_v2_expanded_source_sensitivity"]
    tb = v2_sum["part_A_WP2_V2_hires_and_ABCFlux_v2"]["temporal_block_cv_v2"]
    stages = [
        ("Naive Arctic (5 km)", ext["M0_V1_5km"]["RMSE"], C_GREY),
        ("Hier. RF (5 km)", ext["V1_M4_5km_20var_RF"]["RMSE"], C_BLUE),
        ("Sub-km RF (20 var)", ext["V2_M4_HiRes_20var_RF"]["RMSE"], C_SKY),
        ("ABCFlux v2 prior", abc["loso_RMSE_stage1_ABCFlux_v2_EC"], C_GOLD),
        ("Sub-km RF (28 var)", ext["V2_M4_Full_28var_RF"]["RMSE"], C_TEAL),
        ("Sub-km GBDT (28)", ext["V2_M5_Full_28var_GBDT"]["RMSE"], C_NAVY),
        ("Primary Ensemble", ext["V2_M4_M5_Ensemble"]["RMSE"], C_TEAL),
        ("Temporal CV (5-fold)", tb["V2_Ensemble_RMSE"], C_PURPLE),
    ]
    m0_v = ext["M0_V1_5km"]["RMSE"]
    ax_a.axvline(m0_v * 0.80, color=C_RED, linestyle="--", linewidth=1.1, label="−20% ref.", zorder=1)
    for i, (_, v, col) in enumerate(stages):
        ax_a.plot([14.0, v], [i, i], color=col, linewidth=2.1, alpha=0.85, zorder=3)
        ax_a.scatter([v], [i], s=60, color=col, edgecolors="#111111", linewidths=0.55, zorder=4)
        g = (m0_v - v) / m0_v * 100.0
        ax_a.text(v + 0.30, i, f"{v:.2f} ({g:+.1f}%)" if abs(g) > 0.05 else f"{v:.2f}", va="center", fontsize=10.0,
                  zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=1.0))
    ax_a.set_yticks(np.arange(len(stages)))
    ax_a.set_yticklabels([s[0] for s in stages], fontsize=10.8)
    ax_a.get_yticklabels()[6].set_fontweight("bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(14.0, 26.2)
    ax_a.set_xlabel("Held-out monthly RMSE (g C m⁻² mo⁻¹)")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=10.2)
    clean_ax(ax_a)
    panel_label(ax_a, "a", x=-0.42, y=1.08)

    # Panel b: Phenology Lengthening vs Annual Net CO2 Uptake (Legend ABOVE panel -> ZERO overlap with 2014 peak!)
    ax_b = fig.add_subplot(gs[0, 1])
    yrs = df_e0_ann["year"].values
    gsl = df_e0_ann["GSL_Days"].values
    nee_e0 = df_e0_ann["NEE_E0_anchored_TgC"].values
    l1 = ax_b.plot(yrs, gsl, color=C_TEAL, linewidth=2.2, marker="o", markersize=4.2, label="Growing season (d)")
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel("Growing season length (days)", color=C_TEAL)
    ax_b.tick_params(axis="y", labelcolor=C_TEAL)
    ax_b.set_ylim(min(gsl) - 2, max(gsl) + 5)

    ax_b2 = ax_b.twinx()
    l2 = ax_b2.plot(yrs, -nee_e0, color=C_NAVY, linewidth=1.9, linestyle="--", marker="s", markersize=3.8, label="Net uptake (−NEE)")
    ax_b2.set_ylabel("Net CO₂ uptake (Tg C yr⁻¹)", color=C_NAVY)
    ax_b2.tick_params(axis="y", labelcolor=C_NAVY)
    ax_b2.set_ylim(-6, 52)
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)
    lines = l1 + l2
    ax_b.legend(lines, [l.get_label() for l in lines], loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, frameon=False, fontsize=10.2, columnspacing=0.8)
    panel_label(ax_b, "b", x=-0.18, y=1.08)

    # Panel c: Study-Level QTP Warming Forest Plot (k=15 Studies)
    ax_c = fig.add_subplot(gs[1, 0])
    dw = df_warm[df_warm["er_pct_per_C"].notna()].sort_values("er_pct_per_C", ascending=True).reset_index(drop=True)
    ax_c.axvline(0, color="#222222", linewidth=0.95, linestyle="--")
    ax_c.axvspan(4.9, 21.9, color=C_ORANGE, alpha=0.15, label="95% CI [+4.9, +21.9]")
    ax_c.axvline(13.18, color=C_RED, linewidth=1.5, label="Mean (+13.2% °C⁻¹)")

    for i, row in dw.iterrows():
        v = float(row["er_pct_per_C"])
        dnee_pos = str(row.get("study_dnee_gt0", "")).lower() == "true"
        col = C_RED if dnee_pos else C_NAVY
        mk = "^" if dnee_pos else "o"
        ax_c.plot([0, v], [i, i], color=col, linewidth=1.5, alpha=0.75)
        ax_c.scatter([v], [i], s=44, color=col, marker=mk, edgecolors="#111111", linewidths=0.5, zorder=4)

    roman_map = {
        "刘娟": "Liu", "王安阔": "Wang", "严文超": "Yan",
        "耿晓东": "Geng", "李岩": "Li", "朱军涛": "Zhu",
    }
    short_lbls = []
    for _, r in dw.iterrows():
        art = str(r["articles"]).split(";")[0].strip()
        for cn, en in roman_map.items():
            art = art.replace(cn, en)
        loc = str(r["location"]).split(",")[0].strip()
        short_lbls.append(f"{art} ({loc})")
    ax_c.set_yticks(np.arange(len(dw)))
    ax_c.set_yticklabels(short_lbls, fontsize=9.6)
    ax_c.set_xlim(-16, 48)
    ax_c.set_xlabel("ER warming response (% °C⁻¹)")
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=9.8)
    clean_ax(ax_c)
    panel_label(ax_c, "c", x=-0.42, y=1.04)

    # Panel d: Active-Layer 10 cm Soil Temp vs ERA5-Land Hexbin + VECTOR colorbar + Wide-Clearance Upper-Left Inset!
    ax_d = fig.add_subplot(gs[1, 1])
    hb = ax_d.hexbin(df_al["obs_gt10cm_C"], df_al["era5_stl1_C"], gridsize=34, cmap="cividis", mincnt=1, bins="log")
    ax_d.plot([-23, 19], [-23, 19], "r--", linewidth=1.3, label="1:1 line")
    ax_d.axhline(0, color="#666666", linewidth=0.6, linestyle=":")
    ax_d.axvline(0, color="#666666", linewidth=0.6, linestyle=":")
    ax_d.set_xlim(-24, 19)
    ax_d.set_ylim(-24, 24)
    ax_d.set_xlabel("In-situ 10 cm soil temp. (°C)")
    ax_d.set_ylabel("ERA5-Land 0–7 cm temp. (°C)")
    add_vector_colorbar(fig, hb, ax_d, "log₁₀(station-months)", fraction=0.046, pad=0.025)

    # Inset cleanly shifted right of y-spine (x0=0.20) & strictly above all hexbin hexagons (y0=0.66 -> y >= +7.7 C)!
    ax_mb = ax_d.inset_axes([0.20, 0.66, 0.32, 0.30])
    df_al_tmp = df_al.assign(bias=df_al["era5_stl1_C"] - df_al["obs_gt10cm_C"])
    mo_bias = df_al_tmp.groupby("month")["bias"].mean().reindex(range(1, 13))
    ax_mb.axhline(0, color="#222222", linewidth=0.75, linestyle="--")
    ax_mb.fill_between(range(1, 13), mo_bias.values, 0, where=(mo_bias.values < 0), color=C_BLUE, alpha=0.35, interpolate=True)
    ax_mb.plot(range(1, 13), mo_bias.values, color=C_NAVY, linewidth=1.6, marker="o", markersize=2.6)
    ax_mb.set_xticks([1, 4, 7, 10])
    ax_mb.set_xticklabels(["J", "A", "J", "O"], fontsize=8.8)
    ax_mb.set_yticks([-3, -1.5, 0])
    ax_mb.set_ylabel("Bias (°C)", fontsize=9.0, labelpad=1.0)
    ax_mb.tick_params(labelsize=8.4, length=2.2, pad=1.0)
    ax_mb.set_facecolor("white")
    clean_ax(ax_mb)
    clean_ax(ax_d)
    panel_label(ax_d, "d", x=-0.18, y=1.04)

    save_both(fig, "Fig7_ExtendedData1_Neighborhoods_Phenology_Warming_Thermal")


# =============================================================================
# EXTENDED DATA FIGURE 2: Future Warming Shift — ZERO LEGEND/CURVE OVERLAP!
# =============================================================================
def make_extended_fig2(df_fw, fw_json):
    fig = plt.figure(figsize=(12.0, 9.8))
    gs = GridSpec(2, 2, figure=fig, wspace=0.36, hspace=0.62)
    ep = fw_json["elevation_profiles_100m"]

    # Panel a: Continuous 100 m Elevation-NEE Profiles Under Warming (Legend ABOVE panel -> 0% curve overlap!)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0, color="#111111", linewidth=1.05, linestyle="--", zorder=2)
    ax_a.axvline(4.981, color="#555555", linewidth=0.9, linestyle=":", zorder=1)
    curves_a = [
        ("W1_ThermalOnly_dT0.0", "Baseline (0 °C)", "#111111", "-", 2.5, "o"),
        ("W2_CoupledGreening_dT2.0", "ML +2 °C (W2)", C_TEAL, "-", 1.9, "s"),
        ("W2_CoupledGreening_dT4.0", "ML +4 °C (W2)", C_NAVY, "--", 1.8, "s"),
        ("W3d_ExpWarm_ER13.2_HalfGPPOffset_dT2.0", "Exp. +2 °C (50% GPP)", C_ORANGE, "-", 2.0, "^"),
        ("W3d_ExpWarm_ER13.2_HalfGPPOffset_dT4.0", "Exp. +4 °C (50% GPP)", C_RED, "--", 1.9, "^"),
        ("W3a_ExpWarm_ER13.2_FixedGPP_dT2.0", "Exp. +2 °C (fixed GPP)", "#7A0177", ":", 1.9, None),
    ]
    for k, lbl, col, ls, lw, mk in curves_a:
        m = np.array(ep[k]["mids_m"]) / 1000.0
        v = np.array(ep[k]["nee_100m"])
        ax_a.plot(m, v, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=3.8 if mk else 0, label=lbl, zorder=4)

    ax_a.set_xlim(3.8, 5.6)
    ax_a.set_ylim(-148, 152)
    ax_a.set_xlabel("Elevation (km a.s.l.)")
    ax_a.set_ylabel("Permafrost NEE (g C m⁻² yr⁻¹)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=2, frameon=False, fontsize=9.2, columnspacing=0.6, handletextpad=0.3, labelspacing=0.20)
    clean_ax(ax_a)
    panel_label(ax_a, "a", x=-0.18, y=1.24)

    # Panel b: Zero-Crossing Elevation (z0) Trajectories — Legend ABOVE panel (ZERO collision with red W3a line!)
    ax_b = fig.add_subplot(gs[0, 1])
    dts = np.array([0.0, 1.0, 1.5, 2.0, 3.0, 4.0])

    def get_series(pw, col):
        base_v = float(df_fw[(df_fw["pathway"] == "W1_ThermalOnly") & (df_fw["dT_C"] == 0.0)][col].iloc[0])
        vals = [base_v]
        for dt in dts[1:]:
            sub = df_fw[(df_fw["pathway"] == pw) & (df_fw["dT_C"] == dt)]
            vals.append(float(sub[col].iloc[0]))
        return np.array(vals)

    z_w1 = get_series("W1_ThermalOnly", "zero_crossing_m") / 1000.0
    z_w2 = get_series("W2_CoupledGreening", "zero_crossing_m") / 1000.0
    z_w3d = get_series("W3d_ExpWarm_ER13.2_HalfGPPOffset", "zero_crossing_m") / 1000.0
    z_w3a = get_series("W3a_ExpWarm_ER13.2_FixedGPP", "zero_crossing_m") / 1000.0
    z_w3lo = get_series("W3b_ExpWarm_ER4.9_CI_Lo", "zero_crossing_m") / 1000.0
    z_w3hi = get_series("W3c_ExpWarm_ER21.9_CI_Hi", "zero_crossing_m") / 1000.0

    ax_b.axhline(4.981, color="#777777", linestyle=":", linewidth=0.95)
    ax_b.fill_between(dts, z_w3hi, z_w3lo, color=C_ORANGE, alpha=0.16, label="Exp. ER 95% CI")
    ax_b.plot(dts, z_w2, color=C_TEAL, linewidth=2.2, marker="s", markersize=4.6, label="ML coupled (W2)")
    ax_b.plot(dts, z_w1, color=C_NAVY, linewidth=1.7, linestyle="--", marker="o", markersize=3.8, label="ML thermal (W1)")
    ax_b.plot(dts, z_w3d, color=C_ORANGE, linewidth=2.3, marker="^", markersize=5.0, label="Exp. 50% GPP (W3d)")
    ax_b.plot(dts, z_w3a, color=C_RED, linewidth=2.0, linestyle="-.", marker="D", markersize=4.0, label="Exp. fixed GPP (W3a)")
    ax_b.set_xlim(-0.1, 4.15)
    ax_b.set_ylim(3.72, 6.42)
    ax_b.set_xlabel("Regional warming, ΔT (°C)")
    ax_b.set_ylabel("Zero-crossing, z₀ (km a.s.l.)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, frameon=False, fontsize=9.2, columnspacing=0.6, handletextpad=0.3, labelspacing=0.20)
    clean_ax(ax_b)

    ax_bi = ax_b.inset_axes([0.13, 0.72, 0.34, 0.25])
    a_w2 = get_series("W2_CoupledGreening", "area_above_z0_pct")
    a_w3d = get_series("W3d_ExpWarm_ER13.2_HalfGPPOffset", "area_above_z0_pct")
    a_w3a = get_series("W3a_ExpWarm_ER13.2_FixedGPP", "area_above_z0_pct")
    ax_bi.plot(dts, a_w2, color=C_TEAL, linewidth=1.6, marker="s", markersize=2.8)
    ax_bi.plot(dts, a_w3d, color=C_ORANGE, linewidth=1.7, marker="^", markersize=3.2)
    ax_bi.plot(dts, a_w3a, color=C_RED, linewidth=1.5, linestyle="-.")
    ax_bi.set_ylim(-6, 108)
    ax_bi.set_xticks([0, 2, 4])
    ax_bi.set_yticks([0, 50, 100])
    ax_bi.set_xlabel("ΔT (°C)", fontsize=8.8, labelpad=1.0)
    ax_bi.set_ylabel("Area ≥ z₀ (%)", fontsize=8.8, labelpad=1.0)
    ax_bi.tick_params(labelsize=8.4, length=2.2, pad=1.0)
    ax_bi.set_facecolor("white")
    clean_ax(ax_bi)
    panel_label(ax_b, "b", x=-0.18, y=1.24)

    # Panel c: East vs West Regime Trajectories (Legend cleanly ABOVE panel!)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhline(0, color="#111111", linewidth=1.05, linestyle="--", zorder=2)
    e_w2, w_w2 = get_series("W2_CoupledGreening", "east_Tg"), get_series("W2_CoupledGreening", "west_Tg")
    e_w3d, w_w3d = get_series("W3d_ExpWarm_ER13.2_HalfGPPOffset", "east_Tg"), get_series("W3d_ExpWarm_ER13.2_HalfGPPOffset", "west_Tg")
    e_w3a, w_w3a = get_series("W3a_ExpWarm_ER13.2_FixedGPP", "east_Tg"), get_series("W3a_ExpWarm_ER13.2_FixedGPP", "west_Tg")

    ax_c.fill_between(dts, e_w2, e_w3d, color=C_BLUE, alpha=0.14)
    ax_c.fill_between(dts, w_w2, w_w3d, color=C_ORANGE, alpha=0.14)
    ax_c.plot(dts, e_w2, color=C_NAVY, linewidth=2.0, linestyle="--", marker="o", markersize=4.2, label="East: ML coupled")
    ax_c.plot(dts, e_w3d, color=C_BLUE, linewidth=2.3, marker="^", markersize=4.8, label="East: Exp. 50% GPP")
    ax_c.plot(dts, e_w3a, color=C_PURPLE, linewidth=1.6, linestyle=":", marker="D", markersize=3.6, label="East: Exp. fixed GPP")
    ax_c.plot(dts, w_w2, color=C_TEAL, linewidth=2.0, linestyle="--", marker="s", markersize=4.2, label="West: ML coupled")
    ax_c.plot(dts, w_w3d, color=C_ORANGE, linewidth=2.3, marker="^", markersize=4.8, label="West: Exp. 50% GPP")
    ax_c.plot(dts, w_w3a, color=C_RED, linewidth=1.7, linestyle=":", marker="D", markersize=3.6, label="West: Exp. fixed GPP")

    ax_c.set_xlim(-0.1, 4.15)
    ax_c.set_ylim(-48, 152)
    ax_c.set_xlabel("Regional warming, ΔT (°C)")
    ax_c.set_ylabel("Regional budget (Tg C yr⁻¹)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=2, frameon=False, fontsize=9.1, columnspacing=0.6, handletextpad=0.3, labelspacing=0.20)
    clean_ax(ax_c)
    panel_label(ax_c, "c", x=-0.18, y=1.24)

    # Panel d: Invariant East-West Contrast & Forward AOA Paradox (Legend cleanly ABOVE panel!)
    ax_d = fig.add_subplot(gs[1, 1])
    we_w1 = get_series("W1_ThermalOnly", "west_minus_east_gCm2yr")
    we_w2 = get_series("W2_CoupledGreening", "west_minus_east_gCm2yr")
    we_w3d = get_series("W3d_ExpWarm_ER13.2_HalfGPPOffset", "west_minus_east_gCm2yr")
    we_w3a = get_series("W3a_ExpWarm_ER13.2_FixedGPP", "west_minus_east_gCm2yr")

    l1 = ax_d.plot(dts, we_w3d, color=C_ORANGE, linewidth=2.3, marker="^", markersize=4.8, label="W−E: Exp. 50% GPP")
    l2 = ax_d.plot(dts, we_w2, color=C_TEAL, linewidth=2.1, marker="s", markersize=4.4, label="W−E: ML coupled")
    l3 = ax_d.plot(dts, we_w1, color=C_NAVY, linewidth=1.7, linestyle="--", marker="o", markersize=3.8, label="W−E: ML thermal")
    l4 = ax_d.plot(dts, we_w3a, color=C_RED, linewidth=1.6, linestyle=":", label="W−E: Exp. fixed GPP")
    ax_d.set_xlim(-0.1, 4.15)
    ax_d.set_ylim(68, 114)
    ax_d.set_xlabel("Regional warming, ΔT (°C)")
    ax_d.set_ylabel("W − E contrast (g C m⁻² yr⁻¹)")

    ax_d2 = ax_d.twinx()
    aoa_w = get_series("W2_CoupledGreening", "aoa_in_west_pct")
    aoa_e = get_series("W2_CoupledGreening", "aoa_in_east_pct")
    l5 = ax_d2.plot(dts, aoa_w, color=C_GREY, linewidth=1.8, linestyle="-.", marker="x", markersize=5.0, label="AOA: West (%)")
    l6 = ax_d2.plot(dts, aoa_e, color="#222222", linewidth=1.5, linestyle=":", marker="+", markersize=5.4, label="AOA: East (%)")
    ax_d2.set_ylim(82, 100)
    ax_d2.set_ylabel("Static AOA support (%)", color="#444444")
    ax_d2.tick_params(axis="y", labelcolor="#444444")
    ax_d.spines["top"].set_visible(False)
    ax_d2.spines["top"].set_visible(False)

    all_l = l1 + l2 + l3 + l4 + l5 + l6
    ax_d.legend(all_l, [x.get_label() for x in all_l], loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=2, frameon=False, fontsize=9.1, columnspacing=0.6, handletextpad=0.3, labelspacing=0.20)
    panel_label(ax_d, "d", x=-0.18, y=1.24)

    save_both(fig, "Fig8_ExtendedData2_FutureWarming_ZeroCrossing_Regimes")


def main():
    for old_f in FIG_DIR.glob("Fig*.p*"):
        old_f.unlink()

    static_maps = dict(np.load(MAP_DIR / "qtp_static_masks.npz"))
    aoa = dict(np.load(MAP_DIR / "wp2_extrapolation_and_aoa.npz"))
    v2_maps = dict(np.load(MAP_DIR / "v2_spatial_maps.npz"))
    surf = dict(np.load(MAP_DIR / "v3_claim_surfaces.npz"))

    df_flux = pd.read_csv(TAB_DIR / "harmonized_flux_db_v2.csv")
    df_fence = pd.read_csv(TAB_DIR / "wp4_northern_tibet_fencing_crosscheck.csv")
    df_liu5 = pd.read_csv(TAB_DIR / "v2_liu5_ensemble_annual_2002_2022.csv")
    df_e0_ann = pd.read_csv(TAB_DIR / "v2_e0_primary_annual_budget_2001_2025.csv")
    df_ew_ann = pd.read_csv(TAB_DIR / "v2_east_west_annual_2001_2025.csv")
    df_al = pd.read_csv(TAB_DIR / "v2_active_layer_vs_era5_audit.csv")
    df_refit = pd.read_csv(TAB_DIR / "v2_planB_refit_wp5_candidates.csv")
    df_ann_loso = pd.read_csv(TAB_DIR / "v2_round2_annual_loso_all_estimators.csv")
    df_warm = pd.read_csv(TAB_DIR / "v2_chen2025_study_level_warming.csv")
    df_lro = pd.read_csv(TAB_DIR / "v3_leave_region_out_c1_c2.csv")
    df_mv = pd.read_csv(TAB_DIR / "v3_multiverse_50specs.csv")
    df_inj = pd.read_csv(TAB_DIR / "v3_synthetic_injection_power_and_recall.csv")
    df_fw = pd.read_csv(TAB_DIR / "v3_future_warming_scenarios.csv")
    fw_json = json.loads((TAB_DIR / "v3_future_warming_zero_crossing_and_aoa.json").read_text(encoding="utf-8"))

    wp1 = json.loads((TAB_DIR / "wp1_census_and_power.json").read_text(encoding="utf-8"))
    wp2 = json.loads((TAB_DIR / "wp2_diagnostics_summary.json").read_text(encoding="utf-8"))
    wp3_sum = json.loads((TAB_DIR / "wp3_wp4_budget_and_attribution_summary.json").read_text(encoding="utf-8"))
    v2_sum = json.loads((TAB_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))
    v2_sens = json.loads((TAB_DIR / "v2_reviewer_sensitivities.json").read_text(encoding="utf-8"))
    e0_sum = json.loads((TAB_DIR / "v2_e0_primary_complete_summary.json").read_text(encoding="utf-8"))
    planb = json.loads((TAB_DIR / "v2_planB_complete_results.json").read_text(encoding="utf-8"))
    ew_sum = json.loads((TAB_DIR / "v2_east_west_bifurcation_and_site_equal.json").read_text(encoding="utf-8"))
    s17_sum = json.loads((TAB_DIR / "v2_inversions_esm_altitudinal_and_west_voi.json").read_text(encoding="utf-8"))
    v3_sum = json.loads((TAB_DIR / "v3_claim_registry_multiverse_lro_power.json").read_text(encoding="utf-8"))

    make_fig1(static_maps, v2_maps, df_flux, df_lro, v3_sum, surf)
    make_fig2(static_maps, aoa, wp2, v2_sum, planb, ew_sum, v3_sum, df_flux, df_ann_loso)
    make_fig3_products(wp3_sum, v2_maps, v2_sum, e0_sum, df_liu5, df_e0_ann, s17_sum)
    make_fig4_budget(e0_sum, df_e0_ann, df_ew_ann, df_mv, v3_sum, surf, df_flux, static_maps, v2_maps)
    make_fig5_process(e0_sum, wp1, v2_maps, static_maps, df_fence)
    make_fig6(v2_sum, v2_sens, e0_sum, v2_maps, df_flux, static_maps, planb, df_refit, df_inj)
    make_extended_fig1(v2_sum, e0_sum, df_e0_ann, df_al, df_warm)
    make_extended_fig2(df_fw, fw_json)


if __name__ == "__main__":
    main()
