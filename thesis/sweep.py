"""
Runs a list of training runs one after the other, then summarizes them.

    python thesis/sweep.py --list                 # the runs, which are done, and the estimated time left
    python thesis/sweep.py                        # every run not done yet, stage by stage
    python thesis/sweep.py --stage 1 2            # only some stages
    python thesis/sweep.py --seeds 42             # one seed only (faster first pass)
    python thesis/sweep.py --only init_pca_only   # one experiment
    python thesis/sweep.py --summary              # mean and spread over the seeds, from model/results.csv

Run it from the repository root, like train.py. Each run is train.py with some settings of common.py
changed (see BASE and STAGES); it writes its own folder thesis/model/<experiment>_seed<seed>/ and one row
of thesis/model/results.csv. A run already in results.csv is skipped, so a stopped sweep can simply be
started again. A failed run is written to thesis/model/sweep_failures.txt and the sweep goes on.

Before stage 6, put the best settings of stages 2-5 in BASE (or pass --base '{"INNER_STEPS": 10}').
Changing BASE changes the meaning of the runs already done: give the new experiments new names.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = REPO_ROOT / 'thesis' / 'model'
RESULTS_PATH = MODEL_ROOT / 'results.csv'
FAILURES_PATH = MODEL_ROOT / 'sweep_failures.txt'

SEEDS = [42, 43, 44]

# settings shared by every run, on top of the defaults in common.py
BASE = {
    "learning_rate": 1e-3,
    "num_epochs_Adam": 100,
    "num_epochs_BFGS": 4000,
    "PATIENCE": 300,
    "TRAIN_STRIDE": 28,
}

# stage: (what it tests, {experiment name: settings changed from BASE})

TRAINING_KEYS = {'learning_rate', 'num_epochs_Adam', 'num_epochs_BFGS', 'PATIENCE', 'TRAIN_STRIDE',
                 'KEEP_BEST', 'VALID_SMOOTH', 'CHECKPOINT_EVERY'}

def _member(experiment, **changes):
    """Model settings of a trained experiment (read from its seed-42 run), with some changed.
    Training settings (epochs, patience, stride...) are left out: BASE and --base set them, as for any other stage."""
    path = MODEL_ROOT / f'{experiment}_seed42' / 'settings.json'
    if not path.exists():
        print(f'sweep.py: {path} not found')
        return {'MISSING_RUN': experiment}
    overrides = json.loads(path.read_text())['OVERRIDES']
    return {**{k: v for k, v in overrides.items()
               if k != 'SEED' and k not in BASE and k not in TRAINING_KEYS}, **changes}

FINAL_MIX = ['pu5_tau7d_incr10', 'rec_w3_d28', 'ctx_nofit', 'mem_ctx']

STAGES = {
    1: ("seed spread of the base configuration", {
        "base": {},
    }),
    2: ("initial latent state (base = 3 steps x 0.01 + 10 PCA components)", {
        "init_10x0.1": {"INNER_STEPS": 10, "INNER_SIZE": 0.1},
        "init_pca_only": {"INNER_STEPS": 0},
        "init_steps_only": {"n_PCA": 0, "INNER_STEPS": 10, "INNER_SIZE": 0.1},
    }),
    3: ("forcing signals (base = mean + at high tide + at max H, with tide)", {
        "sig_mean": {"PEAK": False, "MAX": False},
        "sig_max": {"MEAN": False, "PEAK": False},
        "sig_mean_max": {"PEAK": False},
        "sig_no_tide": {"TIDE": False},
    }),
    4: ("number of latent states (base = 5)", {
        "lat3": {"num_latent_states": 3},
        "lat8": {"num_latent_states": 8},
    }),
    5: ("ideas from the LDNet paper test cases (TestCase_2-4)", {
        "reg_1e-3": {"ALPHA_REG": 1e-3},
        "reg_5e-3": {"ALPHA_REG": 5e-3},
        "rec_no_signals": {"REC_SIGNALS": False},
        "sub30": {"POINTS_SUBSAMPLE": 30},
        "adam_paper": {"learning_rate": 1e-2, "num_epochs_Adam": 200},
    }),
    6: ("training stride (base = 28 days); put the best settings of stages 2-5 in BASE first", {
        "stride14": {"TRAIN_STRIDE": 14},
        "stride7": {"TRAIN_STRIDE": 7},
    }),
    7: ("predict the change from the day-0 survey (RESIDUAL)", {
        "res": {"RESIDUAL": True},
        "res_rec_no_signals": {"RESIDUAL": True, "REC_SIGNALS": False},
        "res_rec_no_signals_sub30": {"RESIDUAL": True, "REC_SIGNALS": False, "POINTS_SUBSAMPLE": 30},
    }),
    8: ("loss weighting for the storm response, on top of res + sub30", {
        "res_sub30": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30},
        "upper5": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "UPPER_WEIGHT": 5},
        "vol1e-2": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "VOLUME_WEIGHT": 1e-2},
        "vol3e-2": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "VOLUME_WEIGHT": 3e-2},
        "storm5": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "STORM_WEIGHT": 5},
        "combo": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "UPPER_WEIGHT": 5, "VOLUME_WEIGHT": 1e-2, "STORM_WEIGHT": 5},
    }),
    9: ("follow-up on upper-profile weighting", {
        "upper10": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "UPPER_WEIGHT": 10},
        "upper5_long": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "UPPER_WEIGHT": 5, "num_epochs_BFGS": 3000},
    }),
    10: ("reconstruction that sees the day-0 profile around x (REC_PROFILE), on top of res + sub30", {
        "prof": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True},
        "prof_wide": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "REC_PROFILE_SHIFTS": [-6, -2, 0, 2, 6]},
        "prof_upper5": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5},
    }),
    11: ("capacity and data on top of prof_upper5", {
        "pu5_lat8":     {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "num_latent_states": 8},
        "pu5_lat12":    {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "num_latent_states": 12},
        "pu5_rec48":    {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "rec_width": 48},
        "pu5_stride14": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "TRAIN_STRIDE": 14},
        "pu5_stride7":  {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "TRAIN_STRIDE": 7},
    }),
    12: ("latent time scale on top of prof_upper5 (dt_base in hours; was 24 = 1 day)", {
        "pu5_tau7d":  {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168},
        "pu5_tau30d": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 720},
    }),
    13: ("pu5_tau7d with the last epoch's weights instead of the best", {
        "pu5_tau7d_last": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5,
                           "dt_base": 168, "KEEP_BEST": False, "PATIENCE": 0},
    }),
    14: ("weekly-change loss on top of pu5_tau7d", {
        "pu5_tau7d_incr1": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 1},
        "pu5_tau7d_incr3": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 3},
        "pu5_tau7d_incr10": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10},
    }),
    15: ("meta-learning from the 14 days before day 0, on top of pu5_tau7d_incr10", {
        "incr10_long": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                        "num_epochs_BFGS": 3000, "PATIENCE": 500},
        "meta_s30":    {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                        "num_epochs_BFGS": 3000, "PATIENCE": 500, "META_CONTEXT": True, "INNER_STEPS": 3, "INNER_SIZE": 30},
        "meta_s300":   {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                        "num_epochs_BFGS": 3000, "PATIENCE": 500, "META_CONTEXT": True, "INNER_STEPS": 3, "INNER_SIZE": 300},
        "incr30":      {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 30},
    }),
    16: ("meta-learning diagnostics on top of pu5_tau7d_incr10", {
        "ctx_nofit": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "META_CONTEXT": True, "INNER_STEPS": 0},
        "meta_s3":   {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "META_CONTEXT": True, "INNER_STEPS": 3, "INNER_SIZE": 3},
    }),
    17: ("context length on top of ctx_nofit", {
        "ctx28_nofit": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                        "META_CONTEXT": True, "INNER_STEPS": 0, "META_CONTEXT_DAYS": 28},
    }),
    18: ("context length and storm emphasis on top of ctx_nofit", {
        "ctx7_nofit":   {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                         "META_CONTEXT": True, "INNER_STEPS": 0, "META_CONTEXT_DAYS": 7},
        "ctx_incr3":    {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 3,
                         "META_CONTEXT": True, "INNER_STEPS": 0},
        "ctx_incr30":   {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 30,
                         "META_CONTEXT": True, "INNER_STEPS": 0},
        "ctx_tau14d":   {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 336, "INCR_WEIGHT": 10,
                         "META_CONTEXT": True, "INNER_STEPS": 0},
        "ctx_stride14": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                         "META_CONTEXT": True, "INNER_STEPS": 0, "TRAIN_STRIDE": 14},
    }),
    19: ("weight the 4 weeks after a storm (recovery) on top of pu5_tau7d_incr10", {
        "rec_w3_d28": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                       "STORM_WEIGHT": 3, "STORM_DAYS": 28},
        "rec_w6_d28": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                       "STORM_WEIGHT": 6, "STORM_DAYS": 28},
    }),
    20: ("monthly change loss on top of pu5_tau7d_incr10", {
        "incr_month":      {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                            "INCR_LAG": [[7, 10], [25, 31]]},
        "incr_month_only": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                            "INCR_LAG": [25, 31]},
    }),
    21: ("CAVIA context parameters on top of ctx_nofit", {
        "cavia4":     {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                       "META_CONTEXT": True, "CONTEXT_PARAMS": 4, "INNER_STEPS": 3, "INNER_SIZE": 1},
        "cavia4_sgd": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                       "META_CONTEXT": True, "CONTEXT_PARAMS": 4, "INNER_STEPS": 3, "INNER_SIZE": 1, "INNER_LEARN_SIZE": True},
    }),
    22: ("memory of past waves (30-day wave energy, days since the last storm)", {
        "mem":     {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                    "MEMORY": True},
        "mem_ctx": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                    "MEMORY": True, "META_CONTEXT": True, "INNER_STEPS": 0},
    }),
    23: ("best epoch chosen on the smoothed validation loss", {
        "smooth50":  {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "VALID_SMOOTH": 50},
        "smooth100": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "VALID_SMOOTH": 100},
    }),
    24: ("long Adam training as in the meta-learning paper, last epoch kept", {
        "meta_long": {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "META_CONTEXT": True, "INNER_STEPS": 3, "INNER_SIZE": 3,
                      "learning_rate": 1e-4, "num_epochs_Adam": 10000, "num_epochs_BFGS": 0,
                      "KEEP_BEST": False, "PATIENCE": 0, "CHECKPOINT_EVERY": 1000},
        "ctx_long":  {"RESIDUAL": True, "POINTS_SUBSAMPLE": 30, "REC_PROFILE": True, "UPPER_WEIGHT": 5, "dt_base": 168, "INCR_WEIGHT": 10,
                      "META_CONTEXT": True, "INNER_STEPS": 0,
                      "learning_rate": 1e-4, "num_epochs_Adam": 10000, "num_epochs_BFGS": 0,
                      "KEEP_BEST": False, "PATIENCE": 0, "CHECKPOINT_EVERY": 1000},
    }),
    25: ("one number instead of a profile: mean absolute profile change", {
        "abs_week": {"TARGET": "abs_change_week", "dt_base": 168},
        "abs_day0": {"TARGET": "abs_change_day0", "dt_base": 168},
    }),
    26: ("initial state as in Pizzamiglio et al. (2026) on the four members of the final model: "
         "encoder (_enc) or inner loop on the context surveys (_meta, 3 steps of 3)", {
        **{f"{m}_enc": _member(m, ENCODER=True) for m in FINAL_MIX},
        **{f"{m}_meta": _member(m, META_CONTEXT=True, INNER_STEPS=3, INNER_SIZE=3) for m in FINAL_MIX},
    }),
}

SUMMARY_COLUMNS = ["skill", "skill_storm", "rmse", "rmse_d1_28", "rmse_d85_111", "rmse_volume",
                   "storm_skill_volume", "storm_ratio_volume", "storm_corr_volume", "best_epoch", "minutes",
                   "incr7_skill", "incr7_skill_storm", "incr7_corr", "incr7_corr_volume"]


def read_results():
    if not RESULTS_PATH.exists():
        return []
    with open(RESULTS_PATH, newline='') as f:
        return list(csv.DictReader(f))


def planned_runs(stages, seeds, only):
    runs = []
    for stage in stages:
        for name, settings in STAGES[stage][1].items():
            if only and name not in only:
                continue
            for seed in seeds:
                runs.append((stage, name, seed, {**BASE, **settings, "SEED": seed}))
    return runs


def run_one(name, seed, overrides):
    env = dict(os.environ, LDNETS_OVERRIDES=json.dumps(overrides), LDNETS_EXPERIMENT=name,
               TF_CPP_MIN_LOG_LEVEL="2", TF_ENABLE_ONEDNN_OPTS="0")
    return subprocess.run([sys.executable, str(REPO_ROOT / 'thesis' / 'train.py')], cwd=REPO_ROOT, env=env).returncode


def mean_minutes(rows):
    minutes = [float(r['minutes']) for r in rows if r.get('minutes') not in (None, '')]
    return np.mean(minutes) if minutes else None


def list_runs(runs, done):
    pending = [r for r in runs if f"{r[1]}_seed{r[2]}" not in done]
    current = None
    for stage, name, seed, overrides in runs:
        if stage != current:
            print(f"\nstage {stage}: {STAGES[stage][0]}")
            current = stage
        status = "done" if f"{name}_seed{seed}" in done else "pending"
        changed = {k: v for k, v in overrides.items() if BASE.get(k, object()) != v and k != "SEED"}
        print(f"  {status:8s} {name}_seed{seed}  {json.dumps(changed) if changed else '(base)'}")
    minutes = mean_minutes(read_results())
    estimate = f", about {len(pending) * minutes / 60:.1f} h at {minutes:.0f} min per run so far" if minutes else ""
    print(f"\n{len(pending)} of {len(runs)} runs pending{estimate}"
          f" (stride 7 runs take about 4x longer than stride 28)")


def summary():
    rows = read_results()
    if not rows:
        print(f"no results yet in {RESULTS_PATH}")
        return
    latest = {row['run']: row for row in rows}      # a re-evaluated run counts once, with its latest numbers
    groups = {}
    for row in latest.values():
        groups.setdefault(row.get('experiment') or row['run'], []).append(row)
    order = [name for stage in STAGES.values() for name in stage[1]]
    names = sorted(groups, key=lambda n: (order.index(n) if n in order else len(order), n))

    def cell(values):
        values = [float(v) for v in values if v not in (None, '', 'nan')]
        if not values:
            return "-"
        return f"{np.mean(values):.3g}" + (f" ±{np.std(values, ddof=1):.2g}" if len(values) > 1 else "")

    header = ["experiment", "seeds"] + SUMMARY_COLUMNS
    table = [[name, str(len(groups[name]))] + [cell(r.get(c) for r in groups[name]) for c in SUMMARY_COLUMNS] for name in names]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
    print("mean ± standard deviation over the seeds; skill > 0 = better than keeping the day-0 profile")
    for line in [header] + table:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', type=int, nargs='+', default=sorted(STAGES), help='stages to run (default: all)')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--only', nargs='+', help='experiment names to run')
    parser.add_argument('--base', type=json.loads, default={}, help='JSON added to BASE, e.g. \'{"INNER_STEPS": 10}\'')
    parser.add_argument('--list', action='store_true', help='show the runs and exit')
    parser.add_argument('--summary', action='store_true', help='summarize model/results.csv and exit')
    args = parser.parse_args()

    if args.summary:
        summary()
        return
    BASE.update(args.base)
    runs = planned_runs(args.stage, args.seeds, args.only)
    done = {row['run'] for row in read_results()}
    if args.list:
        list_runs(runs, done)
        return

    pending = [r for r in runs if f"{r[1]}_seed{r[2]}" not in done]
    print(f"{len(pending)} runs to do ({len(runs) - len(pending)} already in {RESULTS_PATH.name})")
    for i, (stage, name, seed, overrides) in enumerate(pending, 1):
        print(f"\n{'=' * 80}\n[{i}/{len(pending)}] stage {stage}  {name}_seed{seed}  {json.dumps(overrides)}\n{'=' * 80}", flush=True)
        start = time.time()
        code = run_one(name, seed, overrides)
        if code != 0:
            MODEL_ROOT.mkdir(parents=True, exist_ok=True)
            with open(FAILURES_PATH, 'a') as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {name}_seed{seed}  exit code {code}  {json.dumps(overrides)}\n")
            print(f"FAILED (exit code {code}), written to {FAILURES_PATH}; going on")
        else:
            print(f"done in {(time.time() - start) / 60:.1f} min")
    print()
    summary()


if __name__ == '__main__':
    main()
