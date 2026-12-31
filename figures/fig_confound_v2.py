"""Figure 1 v2: Recording yield confound.

Panel A: Neuron count vs silencing effect (cross-region, 12 regions)
Panel B: Raw EG scales with √n (within-recording subsampling)
Panel C: EG/√n invariant after correction (same subsampling)

Subsampling computed from Steinmetz data. Cross-region data from JSON.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from data.steinmetz import load_all, get_region_activity, get_choice_labels
from crossval.bracket_norm_core import compute_bracket_norm

rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "savefig.dpi": 400,
    "figure.dpi": 150,
})

BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
DARK = "#333333"

RESULTS = ROOT / "results"
DECISION_WINDOW = slice(65, 85)
SUBSAMPLE_NS = [10, 20, 30, 50, 75, 100, 150, 200, 250]
N_REPEATS = 30

# ── Panel A data: cross-region ──
definitive = json.load(open(RESULTS / "definitive_steinmetz_20260731_211201.json"))
regions_12 = definitive["results"]["decision"]["correlations"]["EG raw (12 regions)"]["regions"]
nc_vals = np.array([definitive["nc_means"][r] for r in regions_12])
sil_vals = np.array([definitive["silencing_effects"][r] for r in regions_12])

# ── Panels B+C: subsampling ──
print("Loading Steinmetz data...")
sessions = load_all()

best_sess, best_region, best_n = None, None, 0
for sess in sessions:
    for region in ["MOs", "VISp", "ORB", "PL", "RSP", "VISl", "VISpm", "ACA", "VISam"]:
        act = get_region_activity(sess, region, time_slice=DECISION_WINDOW)
        if act is None:
            continue
        n_neurons = act.shape[1]
        if n_neurons < 20:
            continue
        act_mean = act.mean(axis=2)
        choice = get_choice_labels(sess)
        n = min(len(act_mean), len(choice))
        evidence = np.abs(sess["contrast_left"][:n] - sess["contrast_right"][:n])
        result = compute_bracket_norm(act_mean[:n], choice[:n], evidence, min_per_quartile=3)
        if result and n_neurons > best_n:
            best_n = n_neurons
            best_sess = sess
            best_region = region

print(f"Using {best_region} with {best_n} neurons")

act = get_region_activity(best_sess, best_region, time_slice=DECISION_WINDOW)
act_mean = act.mean(axis=2)
mu = act_mean.mean(axis=0, keepdims=True)
sd = act_mean.std(axis=0, keepdims=True)
sd[sd < 1e-10] = 1.0
act_mean = (act_mean - mu) / sd
choice = get_choice_labels(best_sess)
n_total = min(len(act_mean), len(choice))
act_mean, choice = act_mean[:n_total], choice[:n_total]
evidence = np.abs(best_sess["contrast_left"][:n_total] - best_sess["contrast_right"][:n_total])

valid_ns = [n for n in SUBSAMPLE_NS if n <= best_n]
results = {n_sub: {"eg": [], "eg_normed": []} for n_sub in valid_ns}

rng = np.random.default_rng(42)
for n_sub in valid_ns:
    for _ in range(N_REPEATS):
        idx = rng.choice(act_mean.shape[1], size=n_sub, replace=False)
        sub = act_mean[:, idx]
        res = compute_bracket_norm(sub, choice, evidence, min_per_quartile=3)
        if res:
            results[n_sub]["eg"].append(res["bracket_norm"])
            results[n_sub]["eg_normed"].append(res["bracket_norm"] / np.sqrt(n_sub))

def pooled_rho(results, valid_ns, key):
    all_n, all_v = [], []
    for n_sub in valid_ns:
        vals = results[n_sub][key]
        all_n.extend([n_sub] * len(vals))
        all_v.extend(vals)
    rho, p = spearmanr(all_n, all_v)
    return rho, p

rho_eg, p_eg = pooled_rho(results, valid_ns, "eg")
rho_normed, p_normed = pooled_rho(results, valid_ns, "eg_normed")

# Save results
results_out = {
    "region": best_region, "n_neurons": best_n, "n_repeats": N_REPEATS,
    "valid_ns": valid_ns, "rho_raw": rho_eg, "p_raw": p_eg,
    "rho_corrected": rho_normed, "p_corrected": p_normed,
}
for n_sub in valid_ns:
    results_out[f"n{n_sub}_eg_mean"] = float(np.mean(results[n_sub]["eg"]))
    results_out[f"n{n_sub}_eg_sd"] = float(np.std(results[n_sub]["eg"]))
    results_out[f"n{n_sub}_normed_mean"] = float(np.mean(results[n_sub]["eg_normed"]))
    results_out[f"n{n_sub}_normed_sd"] = float(np.std(results[n_sub]["eg_normed"]))
json.dump(results_out, open(RESULTS / "subsampling_invariance.json", "w"), indent=2)

# ── Figure ──
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
ns = np.array(valid_ns)

# Panel A: Neuron count vs silencing with trend line
ax = axes[0]
ax.scatter(nc_vals, sil_vals, color=BLUE, s=45, edgecolors="white",
           linewidth=0.5, zorder=3)

# Trend line (rank-based: fit on ranks, display as linear on original scale)
from scipy.stats import linregress
slope, intercept, _, _, _ = linregress(nc_vals, sil_vals)
x_fit = np.linspace(nc_vals.min() - 10, nc_vals.max() + 10, 100)
ax.plot(x_fit, slope * x_fit + intercept, '--', color=BLUE, alpha=0.4,
        linewidth=1.2, zorder=1)

# Manual label offsets to avoid overlap
offsets = {
    "PL": (-8, 6), "ORB": (4, 4), "VISpm": (4, 4), "MOp": (-35, -12),
    "SSp": (-4, 6), "VISl": (4, -10), "MOs": (4, 4), "SSs": (4, -10),
    "ACA": (-8, -12), "RSP": (4, -10), "VISp": (4, 6), "VISam": (4, 4),
}
for i, r in enumerate(regions_12):
    dx, dy = offsets.get(r, (4, 4))
    ax.annotate(r, (nc_vals[i], sil_vals[i]), fontsize=6.5, xytext=(dx, dy),
                textcoords="offset points", color=DARK)

rho_nc, _ = spearmanr(nc_vals, sil_vals)
ax.set_xlabel("Mean neuron count")
ax.set_ylabel("Silencing effect")
ax.set_title(f"A. Neuron count vs silencing\n($\\rho$ = {rho_nc:.2f})",
             fontsize=10, loc="left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Panel B: Raw EG scales with n (subsampling)
ax = axes[1]
means = [np.mean(results[n]["eg"]) for n in valid_ns]
stds = [np.std(results[n]["eg"]) for n in valid_ns]
ax.errorbar(ns, means, yerr=stds, fmt='o-', color=RED, markersize=5,
            linewidth=1.5, capsize=3, zorder=3)
# √n fit line (grey, behind data)
n_fit = np.linspace(ns[0], ns[-1], 100)
scale = means[-1] / np.sqrt(ns[-1])
ax.plot(n_fit, scale * np.sqrt(n_fit), '--', color='#888888', linewidth=1.5,
        label="$\\sqrt{n}$ fit", zorder=2)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_xlabel("Neuron count $n$")
ax.set_ylabel("Evidence gain (raw)")
ax.set_title(f"B. Raw EG scales with $\\sqrt{{n}}$\n($\\rho$ = {rho_eg:+.3f})",
             fontsize=10, loc="left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Panel C: EG/√n invariant (subsampling)
ax = axes[2]
means_n = [np.mean(results[n]["eg_normed"]) for n in valid_ns]
stds_n = [np.std(results[n]["eg_normed"]) for n in valid_ns]
ax.errorbar(ns, means_n, yerr=stds_n, fmt='o-', color=GREEN, markersize=5,
            linewidth=1.5, capsize=3, zorder=3)
grand_mean = np.mean(means_n)
cv = np.std(means_n) / grand_mean * 100
ax.axhline(grand_mean, color=GREEN, linewidth=0.8, linestyle='--', alpha=0.5)
ax.set_xlabel("Neuron count $n$")
ax.set_ylabel("EG/$\\sqrt{n}$")
ax.set_title(f"C. EG/$\\sqrt{{n}}$ invariant\n($\\rho$ = {rho_normed:+.3f}, CV = {cv:.1f}%)",
             fontsize=10, loc="left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout(w_pad=2.5)

outdir = Path(__file__).resolve().parent
fig.savefig(str(outdir / "fig_confound_v2.png"), bbox_inches="tight", pad_inches=0.08)
fig.savefig(str(outdir / "fig_confound_v2.pdf"), bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

print(f"\nPanel A: ρ(nc, silencing) = {rho_nc:.3f}")
print(f"Panel B: ρ(n, raw EG) = {rho_eg:+.3f} (p = {p_eg:.2e})")
print(f"Panel C: ρ(n, EG/√n) = {rho_normed:+.3f} (p = {p_normed:.3f})")
print(f"         CV(means) = {cv:.1f}%, grand mean = {grand_mean:.4f}")
print("Saved fig_confound_v2.pdf/.png")
