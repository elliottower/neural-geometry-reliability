"""Attenuation ceilings and null classification from saved ICCs (light arithmetic, no neural data)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
icc = {k: v["icc"] for k, v in json.loads((ROOT / "results/power_table_latest.json").read_text())["metrics"].items()}
att = json.loads((ROOT / "results/attenuation_ceiling_table.json").read_text())
K = att["steinmetz_session_summary"]["mean"]
T = {"uncorrected": att["detection_thresholds"]["alpha_0.05"], "bonferroni": att["detection_thresholds"]["bonferroni_19_tests"]}


def sb(i, k):
    return k * i / (1 + (k - 1) * i)


def boundary(t, r, k=K):
    s = t * t / r
    return s / (k - (k - 1) * s)


def ceiling(i, r=0.90, k=K):
    return (sb(i, k) * r) ** 0.5 if i > 0 else 0.0


out = {"k": K, "thresholds": T, "r_silencing": 0.90, "sources": ["results/power_table_latest.json", "results/attenuation_ceiling_table.json"],
       "metrics": {m: {"icc": i, "ceiling": ceiling(i), **{n: ceiling(i) >= t for n, t in T.items()}} for m, i in sorted(icc.items(), key=lambda x: -x[1])}}
for n, t in T.items():
    out[n] = {"clear": [m for m, v in out["metrics"].items() if v[n]], "n_clear": sum(v[n] for v in out["metrics"].values()),
              "boundary_icc": {str(r): boundary(t, r) for r in (0.7, 0.9, 1.0)},
              "n_clear_by_r": {str(r): sum(ceiling(i, r) >= t for i in icc.values()) for r in (0.7, 0.9, 1.0)}}
out["cloud_variance_detectable_true_rho"] = {n: t / ceiling(icc["cloud_variance"]) for n, t in T.items()}
(ROOT / "results/null_classification.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=0))
