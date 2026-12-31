"""Figures for submission/preprint v2: null classification and ALM trial-count check. Reads saved results only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission/preprint/figures"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"cloud_variance": "Cloud variance", "centroid_distance": "Centroid distance", "noise_variance": "Noise variance", "signal_noise_ratio": "Signal-to-noise ratio",
         "lda_accuracy": "LDA accuracy", "manifold_dimension": "Manifold dimension", "participation_ratio": "Participation ratio", "bn_continuous_per_sqrt_n": r"EG/$\sqrt{n}$ (continuous)",
         "center_alignment": "Center alignment", "er_normalized": "Effective rank (norm.)", "bn_per_sqrt_n": r"EG/$\sqrt{n}$", "commutativity_continuous": "Commutativity (cont.)",
         "seis": "SEIS equivariance", "manifold_radius": "Manifold radius", "rotation_angle": "Rotation angle", "commutativity": "Commutativity"}
d = json.loads((ROOT / "results/null_classification.json").read_text())
m = list(d["metrics"].items())[::-1]
t = d["thresholds"]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
col = ["#2ca02c" if v["bonferroni"] else "#e08214" if v["uncorrected"] else "#b2182b" for _, v in m]
ax.barh([NAMES[k] for k, _ in m], [v["ceiling"] for _, v in m], color=col, height=0.65)
for x, s in ((t["uncorrected"], "uncorrected"), (t["bonferroni"], "Bonferroni")):
    ax.axvline(x, color="#333333", ls="--", lw=0.9)
    ax.text(x, len(m) - 0.2, f"{s}\n{x:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xlim(0, 1)
ax.set_xlabel(r"Largest observable correlation with silencing ($k=7.6$ sessions)")
fig.tight_layout()
fig.savefig(OUT / "fig_null_ceilings.pdf")

a = json.loads((ROOT / "experiments/crossval/results/svoboda_bracket_norm_v6").read_text())
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
for ax, (w, title) in zip(axs, (("v5_original__start_time_0.0_0.3", "Before the stimulus"), ("late_delay__pole_in_time_2.5_3.0", "Late delay"))):
    r = [s["windows"][w] for s in a["session_results"] if "bn_sqrt_n_photostim" in s["windows"].get(w, {}) and "bn_sqrt_n_control" in s["windows"][w]]
    x = np.array([np.sqrt(s["n_control"] / s["n_stim"]) for s in r])
    y = np.array([s["bn_sqrt_n_photostim"] / s["bn_sqrt_n_control"] for s in r])
    ax.scatter(x, y, s=20, color="#2166ac", alpha=0.8, lw=0)
    ax.plot([0.7, 2.8], [0.7, 2.8], color="#333333", lw=0.9, ls="--")
    ax.axhline(1, color="#999999", lw=0.7)
    ax.scatter([x.mean()], [y.mean()], s=70, marker="D", color="#b2182b", zorder=5)
    ax.set_title(f"{title}\nmean observed {y.mean():.2f}, predicted {x.mean():.2f}", fontsize=9)
    ax.set_xlabel("Ratio predicted by trial counts")
axs[0].set_ylabel("Observed ratio\n(photoinhibition / control)")
fig.tight_layout()
fig.savefig(OUT / "fig_trial_count.pdf")
