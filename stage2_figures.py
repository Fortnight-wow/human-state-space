#!/usr/bin/env python3
"""
Generate publication-grade figures (PDF + 300 DPI PNG) from Stage 2 outputs
for the India-only TUS 2024 manuscript.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES_DIR = Path("/Users/acads/Downloads/Research/results/stage2")
FIG_DIR = Path("/Users/acads/Downloads/Research/paper/figures")

Y_COLS = [
    "y1_employment",
    "y2_own_use_goods",
    "y3_unpaid_domestic",
    "y4_unpaid_care",
    "y5_volunteer_trainee",
    "y6_learning",
    "y7_socializing_comm",
    "y8_culture_leisure",
    "y9_self_care",
]
Y_LABELS = [
    "Employment",
    "Own-use goods",
    "Unpaid domestic",
    "Unpaid care",
    "Volunteer",
    "Learning",
    "Social/comm.",
    "Leisure/media",
    "Self-care",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_entropy_cascade(res: dict, marg_df: pd.DataFrame) -> None:
    ec = res["entropy_cascade"]
    labels = [
        "Uniform\nBound\n($H_{\\max}$)",
        "Indep.\nMarginals\n($\\sum H_w$)",
        "Chow-Liu\nTree\n($\\hat{H}_{\\mathrm{CL}}$)",
        "Autoreg.\nLogit\n($\\hat{H}_{\\mathrm{AR\\text{-}Logit}}$)",
        "Sample\nPlug-in\n(Biased)",
    ]
    vals = [
        ec["H_max_bits"],
        ec["H_indep_marginal_test_bits"],
        ec["H_chow_liu_test_bits"]["estimate"],
        ec["H_ar_logit_test_bits"]["estimate"],
        res["sample"]["H_emp_sample_plug_in_bits"],
    ]
    err_lo = [
        0.0,
        0.0,
        ec["H_chow_liu_test_bits"]["estimate"] - ec["H_chow_liu_test_bits"]["ci_low"],
        ec["H_ar_logit_test_bits"]["estimate"] - ec["H_ar_logit_test_bits"]["ci_low"],
        0.0,
    ]
    err_hi = [
        0.0,
        0.0,
        ec["H_chow_liu_test_bits"]["ci_high"] - ec["H_chow_liu_test_bits"]["estimate"],
        ec["H_ar_logit_test_bits"]["ci_high"] - ec["H_ar_logit_test_bits"]["estimate"],
        0.0,
    ]
    colors = ["#7f8c8d", "#3498db", "#2980b9", "#1f618d", "#bdc3c7"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=colors, width=0.62, edgecolor="#2c3e50", linewidth=0.6)
    ax1.errorbar(x, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="black", elinewidth=1.3, capsize=4)
    for idx, (b, v) in enumerate(zip(bars, vals)):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.2f} b", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Entropy / Held-out Cross-Entropy (bits)")
    ax1.set_title("(a) Entropy Cascade Across 26 Observed Attributes")
    ax1.set_ylim(0, max(vals) * 1.15)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Right panel: Top 12 attributes by H_max vs H_w (skew)
    top12 = marg_df.sort_values("H_max_bits", ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top12))
    ax2.barh(y + 0.18, top12["H_max_bits"], height=0.34, color="#bdc3c7", label="$\\log_2 k_i$ (Uniform)")
    ax2.barh(y - 0.18, top12["H_w_full_bits"], height=0.34, color="#2980b9", label="$H_w(X_i)$ (Weighted)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([a.removeprefix("x_").removesuffix("_code") for a in top12["attribute"]], fontsize=8.5)
    ax2.set_xlabel("Bits")
    ax2.set_title("(b) Top 12 Attributes: Uniform vs. Weighted Marginal Entropy")
    ax2.legend(loc="lower right", frameon=False)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig1_entropy_cascade")


def plot_ib_curves(res: dict, enc_df: pd.DataFrame) -> None:
    dib = pd.DataFrame(res["dib_arch_curve"]).sort_values("H_T_bits")
    greedy = pd.DataFrame(res["greedy_curve"]).sort_values("H_T_bits")
    yt = res["y_targets"]
    direct_r2 = float(enc_df.loc[enc_df["encoding"] == "Baseline_26", "direct_HGBR_alloc_R2"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): I(T; Y_arch) vs H(T)
    ax1.plot(dib["H_T_bits"], dib["I_TY_bits"], "-o", color="#1b4f72", linewidth=2, markersize=5, label="DIB Encoder $t^*(x)$")
    if "I_TY_ci_low" in dib.columns:
        ax1.fill_between(dib["H_T_bits"], dib["I_TY_ci_low"], dib["I_TY_ci_high"], color="#1b4f72", alpha=0.18)
    ax1.plot(greedy["H_T_bits"], greedy["I_TY_bits"], "--s", color="#d35400", linewidth=1.7, markersize=4.5, label="Greedy Attribute Subsets $X_S$")
    ax1.axhline(yt["H_y_arch_test_bits"], color="#27ae60", linestyle="-.", linewidth=1.2, label=f"$H(Y_{{\\mathrm{{arch}}}}) = {yt['H_y_arch_test_bits']:.2f}$ b")
    offsets = [(6, -12), (6, -12), (6, -12), (-10, 8), (6, 8)]
    for (_, row), off in zip(greedy.head(5).iterrows(), offsets):
        lbl = row["added_col"].removeprefix("x_").removesuffix("_code")
        ax1.annotate(f"+{lbl}", (row["H_T_bits"], row["I_TY_bits"]), textcoords="offset points", xytext=off, fontsize=7.8, color="#a04000")
    ax1.set_xlabel("Compressed Persona Rate $H(T)$ (bits)")
    ax1.set_ylabel("Held-out Mutual Information $I(T; Y_{\\mathrm{arch}})$ (bits)")
    ax1.set_title("(a) Information Bottleneck Rate-Relevance Frontier")
    ax1.legend(loc="lower right", frameon=False)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Continuous Y_alloc R^2 vs H(T)
    ax2.plot(dib["H_T_bits"], dib["alloc_R2"], "-o", color="#1b4f72", linewidth=2, markersize=5, label="DIB Encoder $t^*(x)$ ($K{=}10$ arch.)")
    if "alloc_R2_ci_low" in dib.columns:
        ax2.fill_between(dib["H_T_bits"], dib["alloc_R2_ci_low"], dib["alloc_R2_ci_high"], color="#1b4f72", alpha=0.18)
    ax2.plot(greedy["H_T_bits"], greedy["alloc_R2"], "--s", color="#d35400", linewidth=1.7, markersize=4.5, label="Greedy Attribute Subsets $X_S$")
    ax2.axhline(direct_r2, color="#c0392b", linestyle="--", linewidth=1.3, label=f"Direct-HGBR 9-out baseline ($R^2 = {direct_r2:.3f}$)")
    ax2.axhline(yt["full_X_alloc_R2_test"], color="#8e44ad", linestyle="-.", linewidth=1.3, label=f"Arch-$K{{=}}10$ full-$X$ ref. ($R^2 = {yt['full_X_alloc_R2_test']:.3f}$)")
    ax2.set_xlabel("Compressed Persona Rate $H(T)$ (bits)")
    ax2.set_ylabel("Held-out 9-Division Time Allocation $R^2$")
    ax2.set_title("(b) Continuous 24h Time-Budget Prediction vs. Code Size")
    ax2.set_ylim(0.47, max(direct_r2 + 0.025, 0.72))
    ax2.legend(loc="lower right", frameon=False, fontsize=7.8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig2_ib_curve")


def plot_encoding_invariance(res: dict) -> None:
    enc_df = pd.DataFrame(res["encoding_summary"])
    curves = res["encoding_ib_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    x = np.arange(len(enc_df))
    w = 0.25
    ax1.bar(x - w, enc_df["H_max_bits"], width=w, color="#95a5a6", label="$H_{\\max}$ (Uniform)")
    ax1.bar(x, enc_df["H_indep_marginal_bits"], width=w, color="#3498db", label="$\\sum H_w(X_i)$ (Marginals)")
    ax1.bar(x + w, enc_df["H_cl_te_bits"], width=w, color="#1b4f72", label="$\\hat{H}_{\\mathrm{CL}}$ (Chow-Liu)")
    for i, r in enc_df.iterrows():
        ax1.text(i - w, r["H_max_bits"] + 1.2, f"{r['H_max_bits']:.1f}", ha="center", fontsize=8)
        ax1.text(i, r["H_indep_marginal_bits"] + 1.2, f"{r['H_indep_marginal_bits']:.1f}", ha="center", fontsize=8)
        ax1.text(i + w, r["H_cl_te_bits"] + 1.2, f"{r['H_cl_te_bits']:.1f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Coarsened\n(24)", "Baseline\n(26)", "Raw-Bin\nRefined (24)"])
    ax1.set_ylabel("Bits")
    ax1.set_title("(a) Unconditioned Entropy Scales with Raw Bin Granularity")
    ax1.set_ylim(0, enc_df["H_max_bits"].max() * 1.15)
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    styles = {
        "Coarsened": ("-^", "#e67e22", "Coarsened (24)"),
        "Baseline_26": ("-o", "#1b4f72", "Baseline (26)"),
        "Refined": ("--s", "#27ae60", "Raw-Bin Refined (24)"),
    }
    for key, (fmt, col, lbl) in styles.items():
        cdf = pd.DataFrame(curves[key]).sort_values("H_T_bits")
        ax2.plot(cdf["H_T_bits"], cdf["I_TY_bits"], fmt, color=col, linewidth=1.8, markersize=4.5, label=lbl)
    ax2.axvline(10.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Compressed Persona Rate $H(T)$ (bits)")
    ax2.set_ylabel("Held-out $I(T; Y_{\\mathrm{arch}})$ (bits)")
    ax2.set_title("(b) Stability of Outcome-Conditioned IB Frontier")
    ax2.legend(loc="lower right", frameon=False)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig3_encoding_invariance")


def plot_archetypes_and_tree(arch_df: pd.DataFrame, edges_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Heatmap / stacked bar of K=10 daily archetypes (hours/day)
    hours_mat = arch_df[Y_COLS].to_numpy() / 60.0
    shares = arch_df["weighted_share"].to_numpy() * 100.0
    im = ax1.imshow(hours_mat, aspect="auto", cmap="YlGnBu")
    ax1.set_xticks(np.arange(len(Y_LABELS)))
    ax1.set_xticklabels(Y_LABELS, rotation=32, ha="right", fontsize=8.5)
    ax1.set_yticks(np.arange(len(arch_df)))
    ax1.set_yticklabels([f"A{int(a)} ({s:.1f}%)" for a, s in zip(arch_df["archetype"], shares)], fontsize=8.5)
    for i in range(hours_mat.shape[0]):
        for j in range(hours_mat.shape[1]):
            v = hours_mat[i, j]
            if v >= 0.4:
                ax1.text(j, i, f"{v:.1f}", ha="center", va="center",
                         color="white" if v > hours_mat.max() * 0.55 else "black", fontsize=7.5)
    ax1.set_title("(a) $K=10$ Daily Time-Use Archetypes (Mean Hours / Day)")
    fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.03, label="Hours / day")

    # Top 15 Chow-Liu Tree Edges by MI (bits)
    top15 = edges_df.sort_values("MI_bits", ascending=False).head(15).iloc[::-1]
    y = np.arange(len(top15))
    edge_labels = [
        f"{u.removeprefix('x_').removesuffix('_code')} — {v.removeprefix('x_').removesuffix('_code')}"
        for u, v in zip(top15["u"], top15["v"])
    ]
    ax2.barh(y, top15["MI_bits"], color="#2e86c1", height=0.65)
    for yi, mi in zip(y, top15["MI_bits"]):
        ax2.text(mi + 0.04, yi, f"{mi:.2f}", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(edge_labels, fontsize=8)
    ax2.set_xlabel("Weighted Pairwise Mutual Information $I_w$ (bits)")
    ax2.set_title("(b) Top 15 Chow-Liu Dependence Tree Edges")
    ax2.set_xlim(0, top15["MI_bits"].max() * 1.18)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig4_archetypes_and_tree")


def main() -> None:
    with open(RES_DIR / "stage2_results.json") as f:
        res = json.load(f)
    marg_df = pd.read_csv(RES_DIR / "marginal_descriptives.csv")
    arch_df = pd.read_csv(RES_DIR / "archetypes_summary.csv")
    edges_df = pd.read_csv(RES_DIR / "chow_liu_edges.csv")
    enc_df = pd.read_csv(RES_DIR / "encoding_invariance.csv")

    plot_entropy_cascade(res, marg_df)
    plot_ib_curves(res, enc_df)
    plot_encoding_invariance(res)
    plot_archetypes_and_tree(arch_df, edges_df)
    print(f"Saved 4 publication figures (PDF + PNG) to {FIG_DIR}/")


if __name__ == "__main__":
    main()
