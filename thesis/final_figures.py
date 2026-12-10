"""
Thesis figures and tables of the final model, from the predictions saved by ensemble.py (nothing is retrained).

    python thesis/final_figures.py                          # the final model: mean of the four 6-seed ensembles
    python thesis/final_figures.py --names mem_ctx          # any other ensemble or mix

Writes into thesis/model/final_figures/:
  leadtime.png, leadtime.csv  skill against "no change" for each forecast week (1-16), for the final model and each
                              ensemble in it; the final model with a 90% interval (block bootstrap over test seasons,
                              blocks of 16 consecutive windows, as compare.py)
  storms.png, storms.csv      three example storms: the pre-storm survey, the first survey after the storm and the
                              prediction for that day, with the beach-volume change. The storms are the three major
                              test storms with the largest observed volume loss between surveys at most 4 days before
                              and after the storm (chosen from the observations, not from the model)
  experiments.csv, experiments.md   every experiment of results.csv, grouped by what it tested: seeds, skill and the
                              main storm and weekly-change measures (mean ± SD over seeds, or the ensemble value)
"""
import argparse
import re
import sys
from pathlib import Path

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble
import saved

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--names', nargs='+', default=saved.FINAL_MIX, help='ensembles averaged into the model shown')
parser.add_argument('--resamples', type=int, default=2000)
args = parser.parse_args()

first, predictions, samples = saved.load(args.names)
_, settings = ensemble.find_members(first)
ensemble.use_settings(settings)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common
import events
import evaluate
from network import utils

out_dir = THESIS / 'model' / 'final_figures'
out_dir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 250, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'axes.titlesize': 11})
BLUE, ORANGE, GREY, BLACK = '#1f6fb4', '#d9822b', '#9a9a9a', '#222222'
model_label = 'final model' if len(args.names) > 1 else f'{args.names[0]} ensemble'

common.load_datasets()                     # also completes common.normalization
norm = utils.analyze_normalization(common.problem, common.normalization)
back = lambda v: utils.normalize_back(v, norm['out_fields_min'], norm['out_fields_max'], axis=3)[..., 0]
members = {n: back(p) for n, p in predictions.items()}
mix = np.mean(list(members.values()), axis=0)                               # cm, [windows x days x points]
raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
x = np.asarray(raw['x'])
observed = np.asarray(raw['output'])[samples]
real = np.asarray(raw['real'])[samples].astype(bool)
starts = np.asarray(raw['sample_dates'])[samples]
n_windows, n_days = mix.shape[:2]

# 1. skill by forecast week
window, day = np.nonzero(real & (np.arange(n_days) > 0))
week = (day - 1) // 7 + 1
target = observed[window, day]
pers2 = np.sum((observed[window, 0] - target) ** 2, axis=1)
order = np.argsort(starts, kind='stable')
block_of_window = np.empty(n_windows, int)
block_of_window[order] = np.arange(n_windows) // 16
block = block_of_window[window]
n_blocks, weeks = block.max() + 1, np.arange(1, week.max() + 1)


def sums(error2):                       # [blocks x weeks] sums of squared errors
    table = np.zeros((n_blocks, len(weeks)))
    np.add.at(table, (block, week - 1), error2)
    return table


pers_sums = sums(pers2)
entries = ({model_label: mix} if len(members) > 1 else {}) | members
skill = {name: 1 - sums(np.sum((p[window, day] - target) ** 2, axis=1)).sum(0) / pers_sums.sum(0) for name, p in entries.items()}
rng = np.random.default_rng(0)
weights = np.stack([np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks) for _ in range(args.resamples)])
mix_sums = sums(np.sum((mix[window, day] - target) ** 2, axis=1))
with np.errstate(invalid='ignore', divide='ignore'):
    boot = 1 - (weights @ mix_sums) / (weights @ pers_sums)
low, high = np.nanpercentile(boot, [5, 95], axis=0)
lead = pd.DataFrame({'week': weeks, 'surveys': np.bincount(week, minlength=weeks.max() + 1)[1:],
                     **{f'skill {n}': s for n, s in skill.items()}, 'low 90%': low, 'high 90%': high})
lead.to_csv(out_dir / 'leadtime.csv', index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.fill_between(weeks, low, high, color=BLUE, alpha=0.18, lw=0, label='90% interval')
for name, values in skill.items():
    main = name == model_label or len(members) == 1
    ax.plot(weeks, values, color=BLUE if main else GREY, lw=2.4 if main else 0.9, marker='o' if main else None,
            ms=4, alpha=1 if main else 0.7, label=name if main else None)
if len(members) > 1:
    ax.plot([], [], color=GREY, lw=0.9, label='each 6-seed ensemble')
ax.axhline(0, color='#666666', lw=0.8, ls=':')
ax.set(xlabel='forecast week', ylabel='skill vs "no change"', xticks=weeks,
       title=f'{model_label}: skill by forecast week (159 test windows)')
ax.legend(fontsize=9, loc='lower right')
fig.savefig(out_dir / 'leadtime.png')
plt.close(fig)
print('skill by forecast week (' + model_label + '): ' + ', '.join(f'{w}: {s:+.3f}' for w, s in zip(weeks, skill[list(skill)[0]])))

# 2. example storms
storms = pd.read_csv(THESIS / 'data' / 'storms.csv', parse_dates=['start', 'end'])
storms = storms[storms['major']]
first_day = np.datetime64(common.START_DATE, 'D') + (starts // 24).astype('timedelta64[D]')
volume_obs = events.indicators(observed, x)['volume']
volume_mix = events.indicators(mix, x)['volume']
cases = []
for _, storm in storms.iterrows():
    s = (np.datetime64(storm['start'].normalize(), 'D') - first_day).astype(int)
    e = (np.datetime64(storm['end'].normalize(), 'D') - first_day).astype(int)
    ok = np.flatnonzero((s >= 7) & (e + 4 < n_days))
    if not len(ok):
        continue
    w = ok[np.argmin(np.abs(s[ok] - 28))]
    pre = [d for d in range(s[w] - 4, s[w]) if real[w, d]]
    post = [d for d in range(e[w] + 1, e[w] + 5) if real[w, d]]
    if pre and post:
        p, q = pre[-1], post[0]
        cases.append(dict(storm=str(storm['start'].date()), peak_H=storm['peak_H'], window=w, pre=p, post=q,
                          observed_change=volume_obs[w, q] - volume_obs[w, p], predicted_change=volume_mix[w, q] - volume_mix[w, p]))
cases = pd.DataFrame(cases).sort_values('observed_change').head(3)
cases.to_csv(out_dir / 'storms.csv', index=False)
fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 4.2), sharey=True, squeeze=False)
shown = x <= 250
for ax, (_, c) in zip(axes[0], cases.iterrows()):
    w, p, q = int(c['window']), int(c['pre']), int(c['post'])
    ax.plot(x[shown], observed[w, p, shown], color=GREY, lw=1.6, label=f'survey before (day {p})')
    ax.plot(x[shown], observed[w, q, shown], color=BLACK, lw=2, label=f'survey after (day {q})')
    ax.plot(x[shown], mix[w, q, shown], color=BLUE, lw=2, label=f'{model_label}, day {q}')
    ax.axhline(0, color='#bbbbbb', lw=0.6)
    ax.set(xlabel='cross-shore distance x (m)', title=f'storm of {c["storm"]}, peak H {c["peak_H"]:.1f} m')
    ax.text(0.98, 0.95, f'beach volume change\nobserved {c["observed_change"]:+.1f} m³/m\npredicted {c["predicted_change"]:+.1f} m³/m',
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
axes[0, 0].set_ylabel('elevation (cm)')
axes[0, 0].legend(fontsize=8, loc='lower left')
fig.tight_layout()
fig.savefig(out_dir / 'storms.png')
plt.close(fig)
print('example storms:\n' + cases.round(2).to_string(index=False))

# 3. table of experiments
GROUPS = [   # (pattern, group); the first match wins
    (r'_ens$', '8 Ensembles'),
    (r'^base$', '1 Original LDNet'),
    (r'^(init_|sig_|lat\d|reg_|rec_no_signals$|sub30$|adam_paper$)', '2 Tuning the original LDNet'),
    (r'^(res|upper5$|vol|storm5$|combo$)', '3 Predicting the change from day 0'),
    (r'^(prof|pu5_lat|pu5_rec|pu5_stride|pu5_tau7d$|pu5_tau30d$|pu5_tau7d_last$)', '4 Day-0 profile, beach weight, time scale'),
    (r'^(pu5_tau7d_incr|incr10_long$|incr30$|incr_month|rec_w|smooth)', '5 Loss and training of the final configuration'),
    (r'^(ctx|mem)', '6 Forcing context and memory of past waves'),
    (r'^(meta_|cavia)', '7 Meta-learning'),
]
group_of = lambda name: next((g for pattern, g in GROUPS if re.search(pattern, name)), '9 Other')
results = pd.read_csv(evaluate.RESULTS_PATH).drop_duplicates('run', keep='last')
columns = ['skill', 'skill_storm', 'storm_ratio_volume', 'storm_corr_volume', 'incr7_corr_volume']
rows = []
for experiment, part in results.groupby('experiment', sort=False):
    row = {'group': group_of(experiment), 'experiment': experiment, 'seeds': len(part)}
    for c in columns:
        values = pd.to_numeric(part.get(c), errors='coerce').dropna() if c in part else pd.Series(dtype=float)
        row[c] = '' if values.empty else (f'{values.mean():.3f}' if len(values) == 1 else f'{values.mean():.3f} ± {values.std():.3f}')
    rows.append(row)
table = pd.DataFrame(rows).sort_values(['group', 'experiment'], kind='stable')
table.to_csv(out_dir / 'experiments.csv', index=False)
with open(out_dir / 'experiments.md', 'w') as f:
    for group, part in table.groupby('group', sort=True):
        f.write(f'\n### {group[2:]}\n\n| experiment | seeds | ' + ' | '.join(columns) + ' |\n|' + '---|' * (len(columns) + 2) + '\n')
        for _, r in part.iterrows():
            f.write(f'| {r["experiment"]} | {r["seeds"]} | ' + ' | '.join(str(r[c]) for c in columns) + ' |\n')
print(f'{len(table)} experiments in {len(table["group"].unique())} groups')
print(f'saved in {out_dir}: leadtime.png/.csv, storms.png/.csv, experiments.csv/.md')
