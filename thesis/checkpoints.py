"""
Follow a long run through its saved checkpoints (CHECKPOINT_EVERY): validation and test scores at each one.

    python thesis/checkpoints.py meta_long_seed42
    python thesis/checkpoints.py meta_long_seed42 --every 2000      # only every 2000 epochs

For each saved epoch the weights are put back and the run is scored with evaluate.py's measures on the validation
and the test windows. The test columns are for looking back at how the run evolved: choosing an epoch by them would
bias the test score, so the run's own result stays the one of its last (or best validation) epoch.
With an inner loop (META_CONTEXT, INNER_STEPS) the table also gives the share of the context error it removes
on the test windows: in the meta-learning paper this share rises suddenly late in training.

Writes checkpoints.csv and checkpoints.png in the run's folder.
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run', help='run folder in thesis/model, trained with CHECKPOINT_EVERY')
parser.add_argument('--every', type=int, default=0, help='score only checkpoints at multiples of this many epochs')
args = parser.parse_args()

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble

run_dir = THESIS / 'model' / args.run
settings = json.loads((run_dir / 'settings.json').read_text())
files = sorted((run_dir / 'checkpoints').glob('epoch_*.npy'))
if args.every:
    files = [f for f in files if int(f.stem.split('_')[1]) % args.every == 0]
if not files:
    sys.exit(f'no checkpoints in {run_dir / "checkpoints"}: train with CHECKPOINT_EVERY > 0')
ensemble.use_settings(settings)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common
import evaluate
from network.optimization import VariablesStitcher

_, valid, test = common.load_datasets()
model = common.LDNetModel.load(common.problem, common.normalization, common.num_latent_states,
                               common.dt, common.dt_base, run_dir / 'trained_model')
stitcher = VariablesStitcher(model.trainable_variables)
columns = ['skill', 'skill_storm', 'rmse_d1_28', 'rmse_d85_111', 'storm_corr_volume', 'incr7_skill', 'inner_reduction']

rows = []
print(f'{args.run}: {len(files)} checkpoints')
print(f'{"epoch":>7s}' + ''.join(f'{"valid " + c:>25s}' for c in columns[:2]) + ''.join(f'{"test " + c:>25s}' for c in columns))
for path in files:
    stitcher.update_variables(np.load(path))
    epoch = int(path.stem.split('_')[1])
    v, t = evaluate.metrics(model, valid), evaluate.metrics(model, test)
    row = {'epoch': epoch, **{f'valid_{c}': v.get(c, np.nan) for c in columns}, **{f'test_{c}': t.get(c, np.nan) for c in columns}}
    rows.append(row)
    print(f'{epoch:7d}' + ''.join(f'{row["valid_" + c]:25.3f}' for c in columns[:2]) + ''.join(f'{row["test_" + c]:25.3f}' for c in columns), flush=True)
table = pd.DataFrame(rows)
table.to_csv(run_dir / 'checkpoints.csv', index=False)

has_inner = table['test_inner_reduction'].notna().any() and common.INNER_STEPS > 0
fig, axes = plt.subplots(1, 2 if has_inner else 1, figsize=(11 if has_inner else 6, 4), squeeze=False)
ax = axes[0, 0]
for prefix, style in (('valid', '--'), ('test', '-')):
    ax.plot(table['epoch'], table[f'{prefix}_skill'], style, color='#1f6fb4', marker='o', ms=3, label=f'{prefix}, all windows')
    ax.plot(table['epoch'], table[f'{prefix}_skill_storm'], style, color='#d9822b', marker='o', ms=3, label=f'{prefix}, storm windows')
ax.axhline(0, color='#888888', lw=0.8, ls=':')
ax.set(xlabel='epoch', ylabel='skill vs "no change"', title=f'{args.run}: skill along training')
ax.legend(fontsize=8, frameon=False)
if has_inner:
    ax = axes[0, 1]
    ax.plot(table['epoch'], 100 * table['test_inner_reduction'], color='#444444', marker='o', ms=3)
    ax.set(xlabel='epoch', ylabel='context error removed (%)', title='inner loop on the test windows')
for ax in axes.ravel():
    ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(run_dir / 'checkpoints.png', dpi=200)
print(f'saved {run_dir / "checkpoints.csv"} and {run_dir / "checkpoints.png"}')
