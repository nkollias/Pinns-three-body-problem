"""Figures of Section 4 generated from the result files, with one colour per family in every figure.

Usage:  python3 make_figures.py OUT_DIR REPO_DIR
Writes  fig_seed_heatmap{,_gn,_bhh}.png, fig_orbit_invariant_map{,_gn,_bhh}.png, fig_bhh_orbits_gallery.png
and, exactly as they are stored in the released notebooks (repository_inputs.stored_figure; nothing is drawn or run here),
        fig_orbit_glorot_uniform.png, fig_orbit_glorot_normal.png      the two single runs of Section 4.1 (folder 05 of the repository)
        fig_bhh_pinn_solution.png, fig_bhh_extrapolated_ics.png        the figure-eight-data run of Section 4.4 (folder 06, network seed 22)
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, fast_flow, repository_inputs as ri
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper", "figures")
REPO = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("REPO", "../pinns-three-body-problem")
SET = {"GU": "A_GU", "GN": "A_GN", "BH": "A_BHH"}; SUF = {"GU": "", "GN": "_gn", "BH": "_bhh"}
NAME = {"GU": "Glorot Uniform, Lagrange data", "GN": "Glorot Normal, Lagrange data", "BH": "Glorot Uniform, BHH data"}
# one colour per family, in a fixed order (checked for colour-vision-deficiency separation)
COL = {"Lagrange": "#2a78d6", "Euler": "#eb6834", "Broucke": "#1baf7a", "other": "#eda100", "not closed": "#e87ba4"}
LAB = {"Broucke": "BHH-like"}          # family name used in the paper for the matched Broucke-family orbits
BODY = ["#008300", "#6250d6", "#e34948"]; INK, MUTED, GRID, AXIS = "#1f1f1e", "#6f6e69", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "axes.axisbelow": True})
def load(key):
    d = pd.read_csv(os.path.join(RES, f"orbits_{SET[key]}.csv")); d["fam"] = d.family.replace({"figure-eight": "other"})
    st = ri.table(key, REPO); st["label"] = ("BHH" if key == "BH" else key) + ":" + st.seed.astype(str)
    return d.merge(st[["label", "seed", "train_loss"]], on="label").sort_values("seed")
def heatmap(key):
    d = load(key); fig, ax = plt.subplots(3, 1, figsize=(9.0, 3.9), sharex=True, gridspec_kw={"height_ratios": [0.5, 1.4, 1.6], "hspace": 0.18})
    ax[0].bar(d.seed, 1, width=0.9, color=[COL[f] for f in d.fam]); ax[0].set_yticks([]); ax[0].set_ylabel("family", rotation=0, ha="right", va="center"); ax[0].spines["left"].set_visible(False)
    ax[0].set_title(NAME[key], loc="left")
    ax[1].bar(d.seed, d.train_loss, width=0.72, color=[COL[f] for f in d.fam]); ax[1].set_ylabel("training loss"); ax[1].grid(axis="y", color=GRID, lw=0.5)
    c = d[d.closed == 1]; ax[2].bar(c.seed, 100 * c.refine, width=0.72, color=[COL[f] for f in c.fam]); ax[2].set_yscale("log"); ax[2].set_ylabel("refinement\ndistance (%)")
    ax[2].axhline(10, color=INK, lw=0.7, ls="--"); ax[2].grid(axis="y", color=GRID, lw=0.5); ax[2].set_xlabel("seed"); ax[2].set_xlim(0, 101)
    fig.legend(handles=[Patch(color=COL[f], label=f"{LAB.get(f, f)} ({(d.fam == f).sum()})") for f in COL] + [Line2D([], [], color=INK, lw=0.7, ls="--", label="10%")], loc="lower center", ncol=6, fontsize=7.5)
    fig.subplots_adjust(top=0.93, bottom=0.2, left=0.09, right=0.99); fig.savefig(os.path.join(OUT, f"fig_seed_heatmap{SUF[key]}.png")); plt.close(fig)
def invariant_map(key):
    d = load(key); c = d[d.closed == 1]; z = bp.training_orbit("bhh" if key == "BH" else "lagrange"); E, Lz = bp.energy_L(z)
    Ts0 = abs(E) ** 1.5 if key == "BH" else 6 * np.pi / 2 ** 1.5
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for f in ("Lagrange", "Euler", "Broucke", "other"):
        s = c[c.fam == f]
        if not len(s): continue
        near = s[s.refine < 0.10]; far = s[s.refine >= 0.10]          # filled: orbit within 10% of the state; open: farther
        ax.plot(near.T_star, near.L_star.abs(), "o", ms=4.5, color=COL[f], mec="white", mew=0.5, label=f"{LAB.get(f, f)} ({len(s)})" if len(near) else None)
        ax.plot(far.T_star, far.L_star.abs(), "o", ms=4.5, mfc="none", mec=COL[f], mew=1.1, label=None if len(near) else f"{LAB.get(f, f)} ({len(s)})")
    ax.plot([], [], "o", ms=4.5, mfc="none", mec=INK, mew=1.1, label="open: farther than 10%")
    ax.plot([Ts0], [abs(Lz) * abs(E) ** .5], "*", ms=12, color=INK, mec="white", mew=0.6, label="training orbit", zorder=5)
    ax.set_xlabel("$T^*$"); ax.set_ylabel("$|L^*|$"); ax.set_title(NAME[key], loc="left"); ax.grid(color=GRID, lw=0.5); ax.set_ylim(0, 2.8)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5)); fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_orbit_invariant_map{SUF[key]}.png")); plt.close(fig)
def gallery():
    d = load("BH"); c = d[(d.closed == 1) & ((d.family == "Broucke") | (np.abs(d.T_star - 14.652) < 5e-3))].copy(); c["key"] = c.id.where(c.id != "unmatched", "unmatched")
    order = sorted(c.key.unique(), key=lambda k: c[c.key == k].T_star.iloc[0]); fig, axs = plt.subplots(1, len(order), figsize=(2.45 * len(order), 3.45))
    for ax, k in zip(np.atleast_1d(axs), order):
        g = c[c.key == k]; r = g.sort_values("refine").iloc[0]; y = np.array(json.loads(r.z_orbit)); P = [y[:6].copy()]
        for _ in range(1500): y, _, _ = fast_flow.flow(y, r["T"] / 1500, 1e-11, 1e-13); P.append(y[:6].copy())
        P = np.array(P)
        for b in range(3): ax.plot(P[:, 2 * b], P[:, 2 * b + 1], color=BODY[b], lw=1.3)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(f"{'Broucke ' + k if k != 'unmatched' else 'unmatched'}: {len(g)} seed{'s' if len(g) > 1 else ''}\n$T = {r['T']:.4f}$,  $T^* = {r.T_star:.4f}$\n$|L^*| = {abs(r.L_star):.4f}$,  "
                     f"$\\Delta\\mathrm{{IC}} = {100 * g.refine.min():.1f}$\u2013${100 * g.refine.max():.1f}\\%$", fontsize=9.5, fontweight="normal")
    fig.legend(handles=[Line2D([], [], color=BODY[b], lw=1.5, label=f"body {b + 1}") for b in range(3)], loc="lower center", ncol=3, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98)); fig.savefig(os.path.join(OUT, "fig_bhh_orbits_gallery.png")); plt.close(fig)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k in ("GU", "GN", "BH"): heatmap(k); invariant_map(k)
    gallery()
    for name in ri.FIGURES: open(os.path.join(OUT, name), "wb").write(ri.stored_figure(REPO, name))
    print("figures written to", OUT)
