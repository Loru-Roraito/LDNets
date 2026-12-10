"""
Does the inner loop of meta-learning fit the context? A check on a trained run, without retraining.

    python thesis/inner_check.py ctx_nofit_seed42                      # context fit for step sizes 0.01 to 1000
    python thesis/inner_check.py ctx_nofit_seed42 --skill 30 300       # also the test scores with 3 steps of 30 and 300
    python thesis/inner_check.py meta_s3_seed42 --steps 10 --sizes 1 3 10

Needs a run with RESIDUAL and META_CONTEXT (the latent state starts 14 context days before day 0 and runs through
them). The inner loop is the CAVIA one: from a zero start state, --steps gradient steps of each size on the context
error (predicted vs surveyed change between each context survey and day 0), with the networks fixed.

1. Context fit, on the test windows with at least one context survey: RMS of the context error (cm) after each step,
   for every size, and the norm of the per-window gradient at the start. If the RMS barely moves, the steps are too
   small for this gradient; if it rises, they are too large.
2. With --skill: the test scores (as in evaluate.py) when each window's start state is fitted at test time with
   --steps steps of each given size, next to no fit. For a run trained without the inner loop (INNER_STEPS 0) this
   is test-time adaptation; for a run trained with it, its own setting is the reference.
Nothing is written to results.csv.
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run', help='run folder in thesis/model, made by sweep.py')
parser.add_argument('--steps', type=int, default=3, help='inner steps (default 3)')
parser.add_argument('--sizes', type=float, nargs='+', default=[0.01, 0.1, 1, 10, 30, 100, 300, 1000])
parser.add_argument('--skill', type=float, nargs='*', default=[], help='step sizes to score on the test set')
args = parser.parse_args()

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble

run_dir = THESIS / 'model' / args.run
settings = json.loads((run_dir / 'settings.json').read_text())
if not settings.get('EXPERIMENT'):
    sys.exit(f'{args.run} was not made by sweep.py')
ensemble.use_settings(settings)

import numpy as np
import common
import evaluate
from network import utils

if not (common.RESIDUAL and common.META_CONTEXT):
    sys.exit(f'{args.run} has no context (needs RESIDUAL and META_CONTEXT)')
_, _, test = common.load_datasets()
model = common.LDNetModel.load(common.problem, common.normalization, common.num_latent_states,
                               common.dt, common.dt_base, run_dir / 'trained_model')
norm = utils.analyze_normalization(common.problem, common.normalization)
half_range = float(np.mean(norm['out_fields_max'] - norm['out_fields_min'])) / 2
with_context = int(np.sum(np.asarray(test['ctx_mask']).sum(axis=1) > 0))
learned = model.log_inner_size is not None
trained_size = ', '.join(f'{s:.3g}' for s in np.exp(model.log_inner_size.numpy())) + ' (learned)' if learned else f'{common.INNER_SIZE:g}'
print(f'{args.run}: trained with {common.INNER_STEPS} inner steps of {trained_size}, fitting '
      f'{f"{common.CONTEXT_PARAMS} context parameters" if common.CONTEXT_PARAMS else "the starting state"}; '
      f'{common.META_CONTEXT_DAYS} context days; {with_context} of {test["num_samples"]} test windows have a context survey')

# 1. context fit
print(f'\n1. context error RMS (cm) on those windows, before and after each of {args.steps} inner steps:')
print(f'  {"size":>8s}' + ''.join(f'{f"step {k}":>9s}' for k in range(args.steps + 1)) + f'{"removed":>10s}{"gradient":>11s}')
for size in args.sizes:
    errors, grad = model.inner_trace(test, args.steps, size)
    rms = np.sqrt(errors) * half_range
    print(f'  {size:8g}' + ''.join(f'{r:9.2f}' for r in rms) + f'{1 - errors[-1] / errors[0]:+10.1%}{grad:11.2e}')
print('  removed: share of the squared context error removed by the steps (negative = the fit got worse)')

# 2. test scores with the fit at test time
if args.skill:
    columns = ['skill', 'skill_storm', 'rmse_d1_28', 'rmse_d85_111', 'storm_ratio_volume', 'storm_corr_volume', 'incr7_skill', 'ctx_rms_fitted']
    print(f'\n2. test scores with the {"context parameters" if common.CONTEXT_PARAMS else "start state"} fitted at test time ({args.steps} steps):')
    print(f'  {"":16s}' + ''.join(f'{c:>20s}' for c in columns))
    trained = model.log_inner_size.numpy().copy() if learned else None
    for size in [None] + args.skill:
        common.INNER_STEPS, common.INNER_SIZE = (0, 0.0) if size is None else (args.steps, size)
        if learned and size is not None:                       # a given size replaces the learned ones
            model.log_inner_size.assign(np.full_like(trained, np.log(size)))
        result = evaluate.metrics(model, test)
        if learned:
            model.log_inner_size.assign(trained)
        name = 'no fit' if size is None else f'size {size:g}'
        print(f'  {name:16s}' + ''.join(f'{result.get(c, float("nan")):20.3f}' for c in columns), flush=True)
