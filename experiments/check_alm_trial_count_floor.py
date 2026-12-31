"""Does the ALM evidence-gain increase exceed what unequal trial counts produce?

Light check on saved results (no neural data). Evidence gain is the norm of a difference of
four trial means; under pure noise its square scales as 1/n_trials, so the expected
photostim/control ratio is sqrt(n_control / n_photostim).
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon, spearmanr

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "experiments/crossval/results/svoboda_bracket_norm_v6"
v6 = json.loads(SRC.read_text())
out = {"source": str(SRC.relative_to(ROOT)), "windows": {}}
for win in v6["per_window_paired"]:
    rows = []
    for s in v6["session_results"]:
        w = s["windows"].get(win, {})
        if "bn_sqrt_n_photostim" in w and "bn_sqrt_n_control" in w:
            rows.append((w["n_control"], w["n_stim"], w["bn_sqrt_n_control"], w["bn_sqrt_n_photostim"]))
    a = np.array(rows, float)
    observed, floor = a[:, 3] / a[:, 2], np.sqrt(a[:, 0] / a[:, 1])
    scaled_c, scaled_s = a[:, 2] * np.sqrt(a[:, 0]), a[:, 3] * np.sqrt(a[:, 1])
    rho, p = spearmanr(observed, floor)
    out["windows"][win] = {
        "n_sessions": len(a), "median_n_control": float(np.median(a[:, 0])), "median_n_photostim": float(np.median(a[:, 1])),
        "sessions_with_fewer_photostim_trials": int((a[:, 1] < a[:, 0]).sum()),
        "observed_ratio_mean": float(observed.mean()), "expected_ratio_from_trial_counts_mean": float(floor.mean()),
        "sessions_above_expected": int((observed > floor).sum()),
        "wilcoxon_p_observed_vs_expected": float(wilcoxon(observed, floor).pvalue),
        "eg_times_sqrt_trials_control": float(scaled_c.mean()), "eg_times_sqrt_trials_photostim": float(scaled_s.mean()),
        "wilcoxon_p_scaled": float(wilcoxon(scaled_c, scaled_s).pvalue),
        "rho_observed_vs_expected": float(rho), "rho_p": float(p),
        "noise_floor_control_mean": float(np.sqrt(32 / a[:, 0]).mean()), "noise_floor_photostim_mean": float(np.sqrt(32 / a[:, 1]).mean()),
        "eg_control_mean": float(a[:, 2].mean()), "eg_photostim_mean": float(a[:, 3].mean()),
    }
dst = ROOT / "results/alm_trial_count_floor.json"
dst.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
