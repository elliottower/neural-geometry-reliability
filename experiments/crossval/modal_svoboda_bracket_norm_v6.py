"""Modal: Svoboda ALM bracket_norm v6 — FIXED ALIGNMENT.

v5 used start_time + (0.0, 0.3), which is pre-stimulus baseline
(pole_in_time occurs at +570ms from start_time). v6 aligns to
pole_in_time (stimulus onset) and tests two decision-period windows:
  - pole_in_time + (2.5, 3.0): late delay (diagnostic LDA = 0.820)
  - stop_time - 2s + (0.5, 1.0): response period (diagnostic LDA = 0.858)

Also reports the ORIGINAL v5 window (start_time + (0.0, 0.3)) for
direct comparison to the published +68% result.

Usage:
    modal run --detach experiments/crossval/modal_svoboda_bracket_norm_v6.py
"""
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import modal

_this_dir = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "hdf5-tools", "libhdf5-dev", "pkg-config")
    .pip_install(
        "setuptools<71", "wheel", "Cython",
        "numpy>=1.24,<2",
        "h5py>=3.8",
        "pynwb>=2.6",
        "scipy>=1.11",
        "scikit-learn>=1.3",
        "tqdm>=4.66",
        "matplotlib>=3.8",
    )
    .add_local_file(
        str(_this_dir / "bracket_norm_core.py"),
        "/root/bracket_norm_core.py",
    )
)

app = modal.App("svoboda-bracket-norm-v6-fixed-alignment")
volume = modal.Volume.from_name("neuro-causal-geometry-results", create_if_missing=True)

DATA_DIR = "/results/svoboda_data"
RESULTS_DIR = "/results/svoboda_bracket_norm_v6"

WINDOWS = [
    ("v5_original__start_time_0.0_0.3", "start_time", 0.0, 0.3),
    ("late_delay__pole_in_time_2.5_3.0", "pole_in_time", 2.5, 3.0),
    ("response__stop_time_minus2_0.5_1.0", "stop_time_minus_2s", 0.5, 1.0),
]

MIN_NEURONS = 10
MIN_TRIALS = 20


def build_activity_matrix(spike_times_list, align_times, valid_idx, win_start, win_end):
    """Build firing-rate matrix for valid trials with finite alignment times."""
    import numpy as np

    n_units = len(spike_times_list)
    dt = win_end - win_start
    rows = []
    kept_idx = []

    for ti_local, ti_global in enumerate(valid_idx):
        t_ref = align_times[ti_global]
        if not np.isfinite(t_ref):
            continue
        t_start = t_ref + win_start
        t_end = t_ref + win_end
        row = np.zeros(n_units, dtype=np.float32)
        for ui in range(n_units):
            st = spike_times_list[ui]
            count = np.searchsorted(st, t_end) - np.searchsorted(st, t_start)
            row[ui] = count / dt
        rows.append(row)
        kept_idx.append(ti_local)

    if len(rows) < MIN_TRIALS:
        return None, None, None
    activity = np.stack(rows)
    kept_idx = np.array(kept_idx)
    mu = activity.mean(axis=0, keepdims=True)
    std = activity.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    activity_z = (activity - mu) / std
    return activity_z, kept_idx, len(rows)


@app.function(image=image, cpu=4, memory=32768, timeout=86400, volumes={"/results": volume})
def analyze():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    logger = logging.getLogger("svoboda-v6")

    import numpy as np
    import pynwb
    from scipy.stats import wilcoxon
    from tqdm import tqdm

    sys.path.insert(0, "/root")
    from bracket_norm_core import compute_bracket_norm

    t0 = time.time()
    logger.info(f"[{datetime.now(timezone.utc).isoformat()}] Svoboda bracket_norm v6 — fixed alignment")

    out_dir = Path(RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    volume.reload()

    nwb_files = []
    for ds_dir in sorted(Path(DATA_DIR).iterdir()):
        if ds_dir.is_dir():
            nwb_files.extend(sorted(ds_dir.glob("*.nwb")))

    logger.info(f"  {len(nwb_files)} NWB files")

    per_window = {w[0]: {"control_bns": [], "photostim_bns": [], "paired": []} for w in WINDOWS}
    session_results = []
    n_skipped = 0
    regions_seen = defaultdict(int)

    for nwb_path in tqdm(nwb_files, desc="Processing"):
        try:
            io = pynwb.NWBHDF5IO(str(nwb_path), "r")
            nwbfile = io.read()
        except Exception:
            n_skipped += 1
            continue

        try:
            units = nwbfile.units
            if units is None or len(units) < MIN_NEURONS:
                io.close()
                n_skipped += 1
                continue

            trials = nwbfile.trials
            if trials is None:
                io.close()
                n_skipped += 1
                continue

            trial_cols = list(trials.colnames) if trials.colnames else []
            n_units = len(units)

            # Region
            region = "unknown"
            if nwbfile.electrodes is not None:
                elec_cols = list(nwbfile.electrodes.colnames) if nwbfile.electrodes.colnames else []
                if "location" in elec_cols:
                    locs = set()
                    for i in range(min(len(nwbfile.electrodes), 20)):
                        loc_str = str(nwbfile.electrodes["location"][i])
                        if "brain_region:" in loc_str:
                            br = loc_str.split("brain_region:")[1].split(";")[0].strip()
                            locs.add(br)
                        else:
                            locs.add(loc_str)
                    if locs:
                        region = ", ".join(sorted(locs))
            regions_seen[region] += 1

            # Choice
            if "response" not in trial_cols:
                io.close()
                n_skipped += 1
                continue

            raw_choices = trials["response"].data[:]
            if hasattr(raw_choices[0], "decode"):
                raw_choices = np.array([c.decode() for c in raw_choices])
            else:
                raw_choices = np.array([str(c) for c in raw_choices])

            choice_binary = np.full(len(raw_choices), -1, dtype=int)
            for i, r in enumerate(raw_choices):
                if "L" in r and "Lick" not in r:
                    choice_binary[i] = 0
                elif "R" in r:
                    choice_binary[i] = 1

            valid_trials = choice_binary >= 0
            if valid_trials.sum() < MIN_TRIALS:
                io.close()
                n_skipped += 1
                continue

            valid_idx = np.where(valid_trials)[0]
            n_valid = len(valid_idx)
            choice_valid = choice_binary[valid_trials]

            # Evidence proxy
            if "stim_present" in trial_cols:
                stim = np.asarray(trials["stim_present"].data[:])[valid_trials]
                evidence = stim.astype(float)
            else:
                evidence = np.linspace(1, 0, n_valid)

            # Alignment times
            start_times = np.asarray(trials["start_time"].data[:])
            align_sources = {"start_time": start_times}

            if "pole_in_time" in trial_cols:
                pole_in = np.asarray(trials["pole_in_time"].data[:])
                align_sources["pole_in_time"] = pole_in.astype(float)

            if "stop_time" in trial_cols:
                stop_times = np.asarray(trials["stop_time"].data[:])
                align_sources["stop_time_minus_2s"] = stop_times.astype(float) - 2.0

            # Spike times (pre-sorted for searchsorted)
            spike_times_list = [np.sort(np.asarray(units["spike_times"][i])) for i in range(n_units)]

            # Control/stim split
            has_photo_id = "photo_stim_id" in trial_cols
            has_photo_type = "photo_stim_type" in trial_cols

            if has_photo_id:
                photo_id_raw = trials["photo_stim_id"].data[:]
                photo_id = np.array([float(p) for p in photo_id_raw])
                photo_id_valid = photo_id[valid_trials]
                is_control = photo_id_valid == 0
                is_stim = photo_id_valid != 0
            elif has_photo_type:
                photo_type = trials["photo_stim_type"].data[:]
                if hasattr(photo_type[0], "decode"):
                    photo_type = np.array([p.decode() for p in photo_type])
                else:
                    photo_type = np.array([str(p) for p in photo_type])
                photo_valid = photo_type[valid_trials]
                no_stim_labels = {"N/A", "n/a", "na", "nan", "none", "no_stim", "nostim", "0", "0.0"}
                is_control = np.array([p.strip().lower() in no_stim_labels for p in photo_valid])
                is_stim = ~is_control
            else:
                is_control = None
                is_stim = None

            sess_info = {
                "file": nwb_path.name,
                "region": region,
                "n_units": n_units,
                "n_valid_trials": n_valid,
                "alignment_columns_available": list(align_sources.keys()),
                "windows": {},
            }

            for win_name, align_col, win_start, win_end in WINDOWS:
                if align_col not in align_sources:
                    continue

                align_times = align_sources[align_col]
                activity_z, kept_idx, n_kept = build_activity_matrix(
                    spike_times_list, align_times, valid_idx, win_start, win_end
                )
                if activity_z is None:
                    continue

                choice_kept = choice_valid[kept_idx]
                evidence_kept = evidence[kept_idx]

                win_info = {"n_valid_trials": n_kept}

                if is_control is not None:
                    is_ctrl_kept = is_control[kept_idx]
                    is_stim_kept = is_stim[kept_idx]
                    n_ctrl = int(is_ctrl_kept.sum())
                    n_stm = int(is_stim_kept.sum())
                    win_info["n_control"] = n_ctrl
                    win_info["n_stim"] = n_stm

                    ctrl_bn = None
                    stim_bn = None

                    if n_ctrl >= MIN_TRIALS and len(np.unique(choice_kept[is_ctrl_kept])) >= 2:
                        ctrl_result = compute_bracket_norm(
                            activity_z[is_ctrl_kept], choice_kept[is_ctrl_kept], evidence_kept[is_ctrl_kept]
                        )
                        if ctrl_result:
                            ctrl_bn = ctrl_result["bracket_norm"]
                            win_info["bracket_norm_control"] = ctrl_bn
                            win_info["bn_sqrt_n_control"] = ctrl_bn / np.sqrt(n_units)
                            win_info["rotation_angle_control"] = ctrl_result["rotation_angle"]
                            per_window[win_name]["control_bns"].append(ctrl_bn)

                    if n_stm >= MIN_TRIALS and len(np.unique(choice_kept[is_stim_kept])) >= 2:
                        stim_result = compute_bracket_norm(
                            activity_z[is_stim_kept], choice_kept[is_stim_kept], evidence_kept[is_stim_kept]
                        )
                        if stim_result:
                            stim_bn = stim_result["bracket_norm"]
                            win_info["bracket_norm_photostim"] = stim_bn
                            win_info["bn_sqrt_n_photostim"] = stim_bn / np.sqrt(n_units)
                            win_info["rotation_angle_photostim"] = stim_result["rotation_angle"]
                            per_window[win_name]["photostim_bns"].append(stim_bn)

                    if ctrl_bn is not None and stim_bn is not None:
                        per_window[win_name]["paired"].append({
                            "file": nwb_path.name,
                            "control": ctrl_bn,
                            "photostim": stim_bn,
                            "diff": ctrl_bn - stim_bn,
                            "bn_sqrt_n_ctrl": ctrl_bn / np.sqrt(n_units),
                            "bn_sqrt_n_stim": stim_bn / np.sqrt(n_units),
                        })

                sess_info["windows"][win_name] = win_info

            session_results.append(sess_info)
            io.close()

        except Exception as e:
            logger.warning(f"  Error on {nwb_path.name}: {e}")
            import traceback
            traceback.print_exc()
            try:
                io.close()
            except Exception:
                pass

    # Summary
    logger.info(f"\n{'='*70}")
    logger.info(f"Processed: {len(session_results)}, Skipped: {n_skipped}")

    window_summaries = {}
    for win_name, align_col, win_start, win_end in WINDOWS:
        pw = per_window[win_name]
        ctrl_bns = pw["control_bns"]
        stim_bns = pw["photostim_bns"]
        paired = pw["paired"]

        logger.info(f"\n  === {win_name} ===")

        ws = {"align": align_col, "window": (win_start, win_end)}

        if ctrl_bns:
            ws["control"] = {"n": len(ctrl_bns), "mean": float(np.mean(ctrl_bns)), "std": float(np.std(ctrl_bns))}
            logger.info(f"    Control BN:   n={len(ctrl_bns)}, mean={np.mean(ctrl_bns):.4f} ± {np.std(ctrl_bns):.4f}")
        if stim_bns:
            ws["photostim"] = {"n": len(stim_bns), "mean": float(np.mean(stim_bns)), "std": float(np.std(stim_bns))}
            logger.info(f"    Photostim BN: n={len(stim_bns)}, mean={np.mean(stim_bns):.4f} ± {np.std(stim_bns):.4f}")

        if ctrl_bns and stim_bns:
            pct_change = 100 * (np.mean(stim_bns) - np.mean(ctrl_bns)) / np.mean(ctrl_bns)
            ws["pct_change_stim_vs_ctrl"] = float(pct_change)
            logger.info(f"    Change: {pct_change:+.1f}%")

        if len(paired) >= 5:
            ctrl_vals = np.array([s["control"] for s in paired])
            stim_vals = np.array([s["photostim"] for s in paired])
            W, p = wilcoxon(ctrl_vals, stim_vals)
            diffs = ctrl_vals - stim_vals
            n_ctrl_higher = int((diffs > 0).sum())
            n_stim_higher = int((diffs < 0).sum())
            cohen_d = float(np.mean(stim_vals - ctrl_vals) / np.std(stim_vals - ctrl_vals)) if np.std(stim_vals - ctrl_vals) > 0 else 0.0
            ws["wilcoxon"] = {
                "n_pairs": len(paired), "W": float(W), "p": float(p),
                "cohen_d": cohen_d,
                "n_ctrl_higher": n_ctrl_higher, "n_stim_higher": n_stim_higher,
            }
            logger.info(f"    Wilcoxon: W={W:.1f}, p={p:.4e}, n={len(paired)}, "
                        f"ctrl>stim: {n_ctrl_higher}/{len(paired)}, Cohen's d={cohen_d:+.3f}")

            # BN/sqrt(n) paired summary
            bn_sqrt_n_ctrl = np.array([s["bn_sqrt_n_ctrl"] for s in paired])
            bn_sqrt_n_stim = np.array([s["bn_sqrt_n_stim"] for s in paired])
            ws["bn_sqrt_n_paired"] = {
                "ctrl_mean": float(np.mean(bn_sqrt_n_ctrl)),
                "stim_mean": float(np.mean(bn_sqrt_n_stim)),
                "pct_change": float(100 * (np.mean(bn_sqrt_n_stim) - np.mean(bn_sqrt_n_ctrl)) / np.mean(bn_sqrt_n_ctrl)) if np.mean(bn_sqrt_n_ctrl) > 0 else 0.0,
            }
            logger.info(f"    BN/√n paired: ctrl={np.mean(bn_sqrt_n_ctrl):.4f}, stim={np.mean(bn_sqrt_n_stim):.4f}, "
                        f"change={ws['bn_sqrt_n_paired']['pct_change']:+.1f}%")

        window_summaries[win_name] = ws

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "analysis": "Svoboda ALM bracket_norm v6 — fixed alignment",
        "purpose": "Recompute photoinhibition BN at decision-period windows; compare to pre-stimulus v5 baseline",
        "dataset": "Svoboda ALM (DANDI 000007/000009)",
        "normalization": "z-score per neuron",
        "windows_tested": [(w[0], w[1], w[2], w[3]) for w in WINDOWS],
        "n_sessions_processed": len(session_results),
        "n_skipped": n_skipped,
        "regions_seen": dict(regions_seen),
        "window_summaries": window_summaries,
        "per_window_paired": {k: v["paired"] for k, v in per_window.items()},
        "session_results": session_results,
        "total_time_sec": time.time() - t0,
    }

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"svoboda_bracket_norm_v6_{ts}.json"
    with open(str(out_path), "w") as f:
        json.dump(results, f, indent=2, default=str)
    volume.commit()

    logger.info(f"\nSaved: {out_path}")
    logger.info(f"Done in {time.time() - t0:.0f}s")


@app.local_entrypoint()
def main():
    analyze.remote()
    print("Svoboda bracket_norm v6 submitted.")
    print("Results at /results/svoboda_bracket_norm_v6/")
