"""Pre-registered H1: LDA under Svoboda ALM photoinhibition — CORRECTED WINDOWS.

v1 (modal_prereg_lda_analyses.py::run_svoboda_lda) used start_time + (0.0, 0.3),
which is pre-stimulus baseline (~300ms BEFORE pole_in_time). At that window
LDA ctrl ≈ 0.52 (chance), making the ctrl vs stim comparison meaningless.

v2 aligns to pole_in_time and stop_time, matching the corrected BN v6 windows:
  - late_delay: pole_in_time + (2.5, 3.0)s — diagnostic LDA = 0.820
  - response:   stop_time - 2s + (0.5, 1.0)s — diagnostic LDA = 0.858
  - v1_original: start_time + (0.0, 0.3)s — for direct comparison

H1 prediction (PREREG_lda_vs_bn_v2.md): LDA_stim < LDA_ctrl in majority of
sessions — LDA tracks behavioral accuracy and should decrease when behavior
is impaired by photoinhibition. This dissociates from BN, which INCREASES.

Usage:
    modal run --detach experiments/crossval/modal_prereg_h1_svoboda_lda_v2.py
"""
import json
import logging
import sys
import time
import traceback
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

app = modal.App("prereg-h1-svoboda-lda-v2-corrected-windows")
volume = modal.Volume.from_name("neuro-causal-geometry-results", create_if_missing=True)

DATA_DIR = "/results/svoboda_data"
RESULTS_DIR = "/results/prereg_lda"

WINDOWS = [
    ("v1_original__start_time_0.0_0.3", "start_time", 0.0, 0.3),
    ("late_delay__pole_in_time_2.5_3.0", "pole_in_time", 2.5, 3.0),
    ("response__stop_time_minus2_0.5_1.0", "stop_time_minus_2s", 0.5, 1.0),
]

MIN_NEURONS = 10
MIN_TRIALS = 20

STRING_TO_NUMERIC = {
    'left': -1, 'right': 1,
    'lick left': -1, 'lick right': 1,
    'left lick': -1, 'right lick': 1,
    'Left': -1, 'Right': 1,
    'no lick': 0, 'no_lick': 0, 'no response': 0,
    'early lick': 0, 'early': 0,
    'HitL': -1, 'HitR': 1,
    'ErrL': -1, 'ErrR': 1,
    'StimL': -1, 'StimR': 1,
    'NoLickL': 0, 'NoLickR': 0,
}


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
        return None, None
    activity = np.stack(rows)
    kept_idx = np.array(kept_idx)
    mu = activity.mean(axis=0, keepdims=True)
    std = activity.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    activity_z = (activity - mu) / std
    return activity_z, kept_idx


@app.function(image=image, cpu=4, memory=32768, timeout=86400, volumes={"/results": volume})
def run_h1():
    """H1: LDA accuracy under control vs photostim, corrected windows."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    logger = logging.getLogger("prereg-h1-v2")

    import numpy as np
    import pynwb
    from scipy.stats import wilcoxon
    from tqdm import tqdm

    sys.path.insert(0, "/root")
    from bracket_norm_core import compute_lda_accuracy

    t0 = time.time()
    logger.info(f"[{datetime.now(timezone.utc).isoformat()}] PREREG H1 v2: Svoboda ALM photoinhibition LDA — CORRECTED WINDOWS")

    out_dir = Path(RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    volume.reload()

    nwb_files = []
    for ds_dir in sorted(Path(DATA_DIR).iterdir()):
        if ds_dir.is_dir():
            nwb_files.extend(sorted(ds_dir.glob("*.nwb")))
    logger.info(f"  {len(nwb_files)} NWB files found")

    per_window = {w[0]: [] for w in WINDOWS}

    for nwb_path in tqdm(nwb_files, desc="Svoboda LDA v2"):
        logger.info(f"\n  {nwb_path.name}")
        io = None
        try:
            io = pynwb.NWBHDF5IO(str(nwb_path), "r")
            nwbfile = io.read()

            trials = nwbfile.trials
            if trials is None:
                logger.info("  SKIP: no trials")
                io.close()
                continue

            trial_cols = list(trials.colnames) if trials.colnames else []
            start_times = np.asarray(trials["start_time"].data[:])

            # Control vs photostim detection (mirrors BN v6 logic)
            has_photo_id = "photo_stim_id" in trial_cols
            has_photo_type = "photo_stim_type" in trial_cols
            if has_photo_id:
                photo_id_raw = trials["photo_stim_id"].data[:]
                photo_id = np.array([float(p) for p in photo_id_raw])
                is_control_all = photo_id == 0
                is_stim_all = photo_id != 0
            elif has_photo_type:
                photo_type = trials["photo_stim_type"].data[:]
                if hasattr(photo_type[0], "decode"):
                    photo_type = np.array([p.decode() for p in photo_type])
                else:
                    photo_type = np.array([str(p) for p in photo_type])
                no_stim_labels = {"N/A", "n/a", "na", "nan", "none", "no_stim",
                                  "nostim", "0", "0.0"}
                is_control_all = np.array([p.strip().lower() in no_stim_labels for p in photo_type])
                is_stim_all = ~is_control_all
            else:
                logger.info(f"  SKIP: no photo_stim column in {trial_cols}")
                io.close()
                continue

            # Choice column
            choice_col = None
            for col in ["response", "choice", "lick_direction", "lick_early"]:
                if col in trial_cols:
                    choice_col = col
                    break
            if choice_col is None:
                logger.info("  SKIP: no choice column")
                io.close()
                continue

            choice_raw = np.asarray(trials[choice_col].data[:])
            if hasattr(choice_raw[0], 'decode'):
                choice_raw = np.array([x.decode() for x in choice_raw])

            if choice_raw.dtype.kind in ('U', 'O'):
                mapped = np.array([STRING_TO_NUMERIC.get(str(v).strip(), np.nan)
                                   for v in choice_raw])
                n_mapped = np.isfinite(mapped).sum()
                if n_mapped == 0:
                    logger.info(f"  SKIP: unrecognized choices {np.unique(choice_raw)[:5]}")
                    io.close()
                    continue
                choice_raw = mapped

            try:
                choice_raw = choice_raw.astype(float)
            except (ValueError, TypeError):
                logger.info("  SKIP: non-numeric choice")
                io.close()
                continue

            valid_choice = (choice_raw == -1) | (choice_raw == 1)
            if valid_choice.sum() < MIN_TRIALS:
                logger.info(f"  SKIP: {valid_choice.sum()} valid trials")
                io.close()
                continue

            choice_binary = np.zeros(len(choice_raw), dtype=int)
            choice_binary[choice_raw == 1] = 1

            valid_idx = np.where(valid_choice)[0]

            # Control/stim masks on valid trials only
            is_ctrl_valid = is_control_all[valid_choice]
            is_stim_valid = is_stim_all[valid_choice]
            choice_valid = choice_binary[valid_choice]

            if is_ctrl_valid.sum() < MIN_TRIALS or is_stim_valid.sum() < MIN_TRIALS:
                logger.info(f"  SKIP: ctrl={is_ctrl_valid.sum()}, stim={is_stim_valid.sum()}")
                io.close()
                continue

            # Units
            units = nwbfile.units
            if units is None or len(units) < MIN_NEURONS:
                logger.info(f"  SKIP: {0 if units is None else len(units)} units")
                io.close()
                continue

            n_units = len(units)
            spike_times_list = [np.sort(np.asarray(units["spike_times"][i])) for i in range(n_units)]

            # Alignment times
            align_sources = {"start_time": start_times}
            if "pole_in_time" in trial_cols:
                pole_in = np.asarray(trials["pole_in_time"].data[:])
                align_sources["pole_in_time"] = pole_in.astype(float)
            if "stop_time" in trial_cols:
                stop_times = np.asarray(trials["stop_time"].data[:])
                align_sources["stop_time_minus_2s"] = stop_times.astype(float) - 2.0

            for win_name, align_col, win_start, win_end in WINDOWS:
                if align_col not in align_sources:
                    continue

                align_times = align_sources[align_col]
                activity_z, kept_idx = build_activity_matrix(
                    spike_times_list, align_times, valid_idx, win_start, win_end
                )
                if activity_z is None:
                    continue

                choice_kept = choice_valid[kept_idx]
                is_ctrl_kept = is_ctrl_valid[kept_idx]
                is_stim_kept = is_stim_valid[kept_idx]

                n_ctrl = int(is_ctrl_kept.sum())
                n_stm = int(is_stim_kept.sum())

                if n_ctrl < MIN_TRIALS or n_stm < MIN_TRIALS:
                    continue
                if len(np.unique(choice_kept[is_ctrl_kept])) < 2:
                    continue
                if len(np.unique(choice_kept[is_stim_kept])) < 2:
                    continue

                lda_ctrl = compute_lda_accuracy(activity_z[is_ctrl_kept], choice_kept[is_ctrl_kept])
                lda_stim = compute_lda_accuracy(activity_z[is_stim_kept], choice_kept[is_stim_kept])

                if lda_ctrl is not None and lda_stim is not None:
                    per_window[win_name].append({
                        "file": nwb_path.name,
                        "n_units": n_units,
                        "n_ctrl": n_ctrl,
                        "n_stim": n_stm,
                        "lda_ctrl": lda_ctrl,
                        "lda_stim": lda_stim,
                        "lda_diff": lda_stim - lda_ctrl,
                        "lda_decreased": lda_stim < lda_ctrl,
                    })
                    logger.info(f"  [{win_name}] LDA ctrl={lda_ctrl:.3f} stim={lda_stim:.3f} "
                               f"diff={lda_stim - lda_ctrl:+.3f} n={n_units}")

            io.close()

        except Exception as e:
            logger.error(f"  ERROR: {e}")
            traceback.print_exc()
            if io is not None:
                try:
                    io.close()
                except Exception:
                    pass

    # Aggregate per window
    logger.info(f"\n{'='*70}")
    logger.info("PREREG H1 v2 RESULTS — CORRECTED WINDOWS")

    window_summaries = {}
    for win_name, align_col, win_start, win_end in WINDOWS:
        sessions = per_window[win_name]
        logger.info(f"\n  === {win_name} ({len(sessions)} sessions) ===")

        if len(sessions) < 2:
            window_summaries[win_name] = {"error": f"only {len(sessions)} sessions"}
            continue

        ctrl_accs = [s["lda_ctrl"] for s in sessions]
        stim_accs = [s["lda_stim"] for s in sessions]
        diffs = [s["lda_diff"] for s in sessions]
        n_decreased = sum(1 for s in sessions if s["lda_decreased"])
        stat, p = wilcoxon(diffs)
        d = np.mean(diffs) / (np.std(diffs) + 1e-10)

        ws = {
            "align": align_col,
            "window": [win_start, win_end],
            "n_sessions": len(sessions),
            "lda_ctrl_mean": float(np.mean(ctrl_accs)),
            "lda_ctrl_std": float(np.std(ctrl_accs)),
            "lda_stim_mean": float(np.mean(stim_accs)),
            "lda_stim_std": float(np.std(stim_accs)),
            "mean_diff": float(np.mean(diffs)),
            "n_decreased": n_decreased,
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p),
            "cohen_d": float(d),
            "h1_holds": n_decreased > len(sessions) / 2,
        }
        window_summaries[win_name] = ws

        logger.info(f"    LDA ctrl mean:  {np.mean(ctrl_accs):.3f} +/- {np.std(ctrl_accs):.3f}")
        logger.info(f"    LDA stim mean:  {np.mean(stim_accs):.3f} +/- {np.std(stim_accs):.3f}")
        logger.info(f"    Mean diff:      {np.mean(diffs):+.3f}")
        logger.info(f"    Decreased:      {n_decreased}/{len(sessions)}")
        logger.info(f"    Wilcoxon p =    {p:.2e}, Cohen d = {d:.3f}")
        logger.info(f"    H1 {'HOLDS' if ws['h1_holds'] else 'FAILS'}: "
                   f"LDA {'decreases' if ws['h1_holds'] else 'does not decrease'} under photostim")

    results = {
        "analysis": "PREREG H1 v2: Svoboda ALM photoinhibition LDA — CORRECTED WINDOWS",
        "prereg": "PREREG_lda_vs_bn_v2.md",
        "bug_fixed": "v1 used start_time + (0.0, 0.3) = pre-stimulus baseline; v2 uses pole_in_time + (2.5, 3.0) = late delay",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "window_summaries": window_summaries,
        "per_window_sessions": {wn: sessions for wn, sessions in per_window.items()},
        "total_time_sec": time.time() - t0,
    }

    out_path = out_dir / f"prereg_h1_svoboda_lda_v2_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    volume.commit()
    logger.info(f"\n  Saved: {out_path}")
    logger.info(f"  Total time: {time.time() - t0:.0f}s")
    return results


@app.local_entrypoint()
def main():
    print("Launching PREREG H1 v2: Svoboda ALM photoinhibition LDA — corrected windows")
    print("  late_delay: pole_in_time + (2.5, 3.0)")
    print("  response:   stop_time - 2s + (0.5, 1.0)")
    print("  v1_original: start_time + (0.0, 0.3) [for comparison]")
    run_h1.remote()
