"""
Storm tests of a trained model: does it respond to storms the way a beach should?

    python thesis/storm_test.py ctx_nofit_seed42      # one run
    python thesis/storm_test.py ctx_nofit             # the mean of all its seeds (ensemble.py), saved in model/ctx_nofit_ens/
    python thesis/storm_test.py ctx_nofit_seed42 --return-periods --recovery 0    # sensitivity test only

Every major storm (events.py: peak H >= 3.84 m) inside a test window is tested on its own copy of one window
(the one where the storm starts closest to day 28). Only the wave heights of the storm days change: period,
direction and tide stay as observed, and so does everything before and after the storm.

1. Sensitivity: storm wave heights scaled by each of --factors (1 = the real storm; 0 = the storm days set to the
   window's median wave height: the storm removed). Measured: the predicted change of beach volume above y = 0
   (m3/m) from the day before the storm to --after days after it.
2. Return periods: each storm rescaled so that its peak H equals the T-year return level (events.return_levels),
   keeping its shape and duration, for each T of --return-periods. On small storms a large T means factors up to
   about 2 and wave heights beyond the training data: the share of such storm days is printed (extrapolation).
3. Recovery: the predicted volume every day until --recovery days after the storm, with and without it, and the
   surveys of those days: observed vs predicted change since the last survey before the storm, week by week.
   The storm effect (with - without the storm) at --after days and at --recovery days gives the share recovered.

Writes into the run's folder (for an ensemble: thesis/model/<experiment>_ens/):
  storm_test.csv       one row per storm and scenario (scaling or return period): d_volume, profile_change_rms
  storm_test.png       volume change against storm scaling, one line per storm, and the mean
  storm_return.png     volume change against return period
  storm_recovery.csv   one row per survey after a storm: observed and predicted change since the pre-storm survey
  storm_recovery.png   mean volume path after the storm, with and without it, and the surveys
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run', help='run folder in thesis/model (e.g. ctx_nofit_seed42), or an experiment name for its seed ensemble')
parser.add_argument('--factors', type=float, nargs='+', default=[0, 0.8, 1, 1.2, 1.5])
parser.add_argument('--after', type=int, default=3, help='days after the storm end at which the change is measured')
parser.add_argument('--return-periods', type=float, nargs='*', default=[1, 10, 50], help='years; give none to skip')
parser.add_argument('--recovery', type=int, default=28, help='days followed after the storm end (0 to skip)')
args = parser.parse_args()

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble

run_dir = THESIS / 'model' / args.run
if (run_dir / 'settings.json').exists():
    settings = json.loads((run_dir / 'settings.json').read_text())
    if not settings.get('EXPERIMENT'):
        sys.exit(f'{args.run} was not made by sweep.py')
    member_dirs, label = [run_dir], args.run
else:
    member_dirs, settings = ensemble.find_members(args.run)
    run_dir = THESIS / 'model' / f'{args.run}_ens'
    run_dir.mkdir(exist_ok=True)
    label = f'{args.run} (mean of {len(member_dirs)} seeds)'
ensemble.use_settings(settings)

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common
import events
from network import utils

_, _, test = common.load_datasets()
model = ensemble.EnsembleModel.load(member_dirs, settings.get('WEIGHTS', 'trained_model'))
if len(member_dirs) > 1:
    print(f'ensemble of {", ".join(d.name for d in member_dirs)}')
raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
x = np.asarray(raw['x'])
samples = test['sample_indices']
norm = utils.analyze_normalization(common.problem, common.normalization)
names = [s['name'] for s in common.problem['input_signals']]
saved_names = list(raw['sign_names'])
raw['signal_columns'] = [saved_names.index(n) for n in names]
h_columns = [i for i, n in enumerate(names) if n in ('hmean', 'htide', 'hmax')]     # H^2 signals (m2)
memory = {n: names.index(n) for n in ('hema30', 'calmdays') if n in names}           # memory of past waves (MEMORY)
if memory and not {'hmean', 'hmax'} <= set(names):
    sys.exit('the memory signals are rebuilt from hmean and hmax, which this run does not use')
if not h_columns:
    sys.exit('this run uses no wave-height signal')
first_day = np.datetime64(common.START_DATE, 'D') + (np.asarray(raw['sample_dates'])[samples] // 24).astype('timedelta64[D]')
n_days = np.asarray(raw['real']).shape[1]
room = max(args.after, args.recovery)

# one window per major storm: the storm fully inside it, at least a week in, with room after; storm about 4 weeks in
storms = pd.read_csv(THESIS / 'data' / 'storms.csv', parse_dates=['start', 'end'])
storms = storms[storms['major']]
cases = []
for k, storm in storms.iterrows():
    s = (np.datetime64(storm['start'].normalize(), 'D') - first_day).astype(int)
    e = (np.datetime64(storm['end'].normalize(), 'D') - first_day).astype(int)
    ok = np.flatnonzero((s >= 7) & (e + room < n_days))
    if len(ok):
        w = ok[np.argmin(np.abs(s[ok] - 28))]
        cases.append(dict(window=w, start=s[w], end=e[w], peak_H=storm['peak_H'], date=str(storm['start'].date())))
cases = pd.DataFrame(cases)
if cases.empty:
    sys.exit('no major storm inside a test window')
print(f'{len(cases)} major storms inside test windows')

# each storm on its own copy of its window, so that two storms in one window are scaled separately
case_samples = samples[cases['window'].to_numpy()]
case_data = common.make_dataset(raw, case_samples)
signals_raw = utils.normalize_back(np.asarray(case_data['inp_signals']), norm['inp_signals_min'], norm['inp_signals_max'], axis=2)
train_max = {c: raw['sign'][np.asarray(raw['split']) == 0][..., saved_names.index(names[c])].max() for c in h_columns}


def update_memory(modified, original, start, memory_days=30, storm_h=2.71, cap=60):
    """Rebuilds the memory signals of one window [days x signals] from the storm start on, as parse.py does, so that
    they follow the scaled storm: the moving average changes by the propagated difference of the daily mean H^2, and
    the days since the last storm day restart where the scaled daily max H reaches the threshold."""
    if 'hema30' in memory:
        col, h = memory['hema30'], names.index('hmean')
        delta = 0.0
        for d in range(start, len(modified)):
            delta = delta * (1 - 1 / memory_days) + (modified[d, h] - original[d, h]) / memory_days
            modified[d, col] = original[d, col] + delta
    if 'calmdays' in memory:            # counted on the scaled and on the original storm alike, and the difference added:
        col, h = memory['calmdays'], names.index('hmax')       # unchanged wherever scaling leaves the storm days as they were
        def count(h2_max):
            calm, counts = original[start - 1, col], []
            for d in range(start, len(modified)):
                calm = 0.0 if h2_max[d] >= storm_h ** 2 else min(calm + 1, cap)
                counts.append(calm)
            return np.array(counts)
        modified[start:, col] = np.clip(original[start:, col] + count(modified[:, h]) - count(original[:, h]), 0, cap)


def run(factor):
    """Prediction with the storm days scaled by factor[i] (np.nan = storm removed) -> volume [cases x days],
    profiles [cases x days x points], share of the scaled storm days beyond the training data."""
    modified = signals_raw.copy()
    beyond = []
    for i, c in cases.iterrows():
        days = slice(int(c['start']), int(c['end']) + 1)
        for col in h_columns:
            if np.isnan(factor[i]):
                modified[i, days, col] = np.median(signals_raw[i, :, col])
            else:
                modified[i, days, col] = signals_raw[i, days, col] * factor[i] ** 2
            beyond.append(np.mean(modified[i, days, col] > train_max[col]))
        update_memory(modified[i], signals_raw[i], int(c['start']))
    dataset = dict(case_data)
    dataset['inp_signals'] = tf.constant(utils.normalize_forw(modified, norm['inp_signals_min'], norm['inp_signals_max'], axis=2), tf.float64)
    profiles = utils.normalize_back(np.asarray(model(dataset)), norm['out_fields_min'], norm['out_fields_max'], axis=3)[..., 0]
    return events.indicators(profiles, x)['volume'], profiles, float(np.mean(beyond))


factors = sorted(set(args.factors) | ({0.0, 1.0} if args.recovery else set()))
scenarios = [('removed' if f == 0 else f'x{f:g}', 'factor', np.full(len(cases), np.nan if f == 0 else f)) for f in factors]
levels = None
if args.return_periods:
    levels = events.return_levels(args.return_periods)
    for _, level in levels.iterrows():
        scenarios.append((f'{level["period"]:g}-yr', 'return', level['H'] / cases['peak_H'].to_numpy()))

rows, volumes, beyond = [], {}, {}
for name, kind, factor in scenarios:
    volume, profiles, beyond[name] = run(factor)
    volumes[name] = volume
    for i, c in cases.iterrows():
        before, after = int(c['start']) - 1, int(c['end']) + args.after
        rows.append(dict(scenario=name, kind=kind, factor=np.nan if np.isnan(factor[i]) else round(float(factor[i]), 4),
                         storm_date=c['date'], peak_H=c['peak_H'], d_volume=volume[i, after] - volume[i, before],
                         profile_change_rms=float(np.sqrt(np.mean((profiles[i, after] - profiles[i, before]) ** 2)))))
table = pd.DataFrame(rows)
table.to_csv(run_dir / 'storm_test.csv', index=False)
wide = table.pivot(index='storm_date', columns='scenario', values='d_volume')
rms = table.groupby('scenario')['profile_change_rms'].mean()

# 1. sensitivity
labels = [s[0] for s in scenarios if s[1] == 'factor']
print(f'\n1. mean predicted volume change across the storm (m3/m, day before to {args.after} days after), by storm scaling:')
for name in labels:
    print(f'  {name:8s}: {wide[name].mean():+7.2f}   (profile change RMS {rms[name]:5.1f} cm)')
scaled = [n for n in labels if n != 'removed']
steps = np.diff(wide[scaled].to_numpy(), axis=1)
print(f'storms whose erosion grows at every step of scaling ({", ".join(scaled)}): {np.mean(np.all(steps <= 0, axis=1)):.0%} of {len(wide)}')
if 'removed' in labels and 'x1' in labels:
    effect = wide['x1'] - wide['removed']
    peak = cases.set_index('date').loc[effect.index, 'peak_H']
    print(f'storms that erode more with the real storm than with the storm removed: {np.mean(effect < 0):.0%}')
    print(f'erosion due to the storm itself (real - removed): mean {effect.mean():+.2f}, median {effect.median():+.2f} m3/m; '
          f'Spearman correlation with the storm peak H {effect.corr(peak, method="spearman"):+.2f}')
for name in scaled:
    if beyond[name] > 0:
        print(f'{name}: {beyond[name]:.0%} of the scaled storm days exceed the largest wave height in the training data (extrapolation)')

# 2. return periods
observed = storms.dropna(subset=['d_volume'])['d_volume']
if levels is not None:
    print(f'\n2. return levels of the storm peak H (peaks over {levels.attrs["threshold"]:.2f} m, {levels.attrs["n_storms"]} storms '
          f'in {levels.attrs["years"]:.1f} years of wave records; 90% interval):')
    for _, level in levels.iterrows():
        print(f'  {level["period"]:5g} years: {level["H"]:.2f} m ({level["H_low"]:.2f}-{level["H_high"]:.2f})')
    print(f'mean predicted volume change with every test storm rescaled to that peak (m3/m; test storms peak '
          f'{cases["peak_H"].min():.1f}-{cases["peak_H"].max():.1f} m):')
    print(f'  {"real storms":11s}: {wide["x1"].mean():+7.2f}   (25-75%: {wide["x1"].quantile(.25):+.1f} to {wide["x1"].quantile(.75):+.1f})')
    for _, level in levels.iterrows():
        name = f'{level["period"]:g}-yr'
        f = level['H'] / cases['peak_H']
        print(f'  {name:11s}: {wide[name].mean():+7.2f}   (25-75%: {wide[name].quantile(.25):+.1f} to {wide[name].quantile(.75):+.1f}; '
              f'scaling {f.min():.2f}-{f.max():.2f}; {beyond[name]:.0%} of storm days beyond the training data)')
    print(f'surveys, major storms with a survey at most {events.MAX_GAP_DAYS} days before and after: median change '
          f'{storms.dropna(subset=["d_volume"])["d_volume"].median():+.1f} m3/m (n={storms["d_volume"].notna().sum()})')

# 3. recovery
recovery_rows = []
if args.recovery:
    real = np.asarray(raw['real'])[case_samples].astype(bool)
    obs_volume = events.indicators(np.asarray(raw['output'])[case_samples], x)['volume']          # [cases x days]
    k = np.arange(args.recovery + 1)
    path = {n: np.array([volumes[n][i, int(c['end']) + k] - volumes[n][i, int(c['start']) - 1] for i, c in cases.iterrows()])
            for n in ('x1', 'removed')}                                                              # [cases x days after end]
    for i, c in cases.iterrows():
        start, end = int(c['start']), int(c['end'])
        pre = [d for d in range(start - 7, start) if real[i, d]]
        if not pre:
            continue
        pre = pre[-1]
        for d in range(end + 1, end + args.recovery + 1):
            if real[i, d]:
                recovery_rows.append(dict(storm_date=c['date'], pre_survey_day=pre - start, days_after_end=d - end,
                                          observed=obs_volume[i, d] - obs_volume[i, pre],
                                          predicted=volumes['x1'][i, d] - volumes['x1'][i, pre],
                                          predicted_no_storm=volumes['removed'][i, d] - volumes['removed'][i, pre]))
    surveys = pd.DataFrame(recovery_rows).dropna()
    surveys.to_csv(run_dir / 'storm_recovery.csv', index=False)
    effect = path['x1'] - path['removed']
    print(f'\n3. recovery: storm effect on the predicted volume (with - without the storm), mean of {len(cases)} storms:')
    for day in sorted({args.after, 7, 14, args.recovery}):
        if day <= args.recovery:
            print(f'  {day:3d} days after the storm: {np.nanmean(effect[:, day]):+6.2f} m3/m')
    print(f'  share of the storm erosion at {args.after} days recovered by {args.recovery} days: '
          f'{1 - np.nanmean(effect[:, args.recovery]) / np.nanmean(effect[:, args.after]):.0%}')
    if len(surveys):
        surveys['week'] = (surveys['days_after_end'] - 1) // 7 + 1
        print(f'surveys after the storms ({surveys["storm_date"].nunique()} storms with a survey in the week before): '
              f'volume change since the pre-storm survey (m3/m)')
        print(f'  {"week":6s}{"surveys":>8s}{"observed":>16s}{"predicted":>11s}{"no storm":>10s}')
        for week, part in surveys.groupby('week'):
            print(f'  {week:<6d}{len(part):8d}{part["observed"].mean():+9.2f} ±{part["observed"].sem():4.1f}'
                  f'{part["predicted"].mean():+11.2f}{part["predicted_no_storm"].mean():+10.2f}')
        if len(surveys) > 2:
            print(f'  correlation observed vs predicted, all surveys: {surveys["observed"].corr(surveys["predicted"]):+.2f}; '
                  f'ratio of means {surveys["predicted"].mean() / surveys["observed"].mean():.2f}')

# figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'axes.titlesize': 9})
BLUE, GREY, BLACK = '#1f6fb4', '#9a9a9a', '#222222'

fig, ax = plt.subplots(figsize=(4.5, 3.4))
positions = np.arange(len(labels))
for _, row in wide[labels].iterrows():
    ax.plot(positions, row.to_numpy(), color=GREY, lw=0.7, alpha=0.7)
ax.plot(positions, wide[labels].mean().to_numpy(), 'o-', color=BLUE, lw=2, label=f'mean of {len(wide)} storms')
ax.axhline(0, color='#555555', lw=0.6, ls=':')
ax.set_xticks(positions, ['removed' if n == 'removed' else '×' + n[1:] for n in labels])
ax.set(xlabel='storm wave height', ylabel='predicted volume change (m³/m)', title=f'{label}: response to storm size')
ax.legend(loc='lower left', fontsize=8)
fig.savefig(run_dir / 'storm_test.png')
plt.close(fig)
saved = ['storm_test.csv', 'storm_test.png']

if levels is not None:
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    names = ['x1'] + [f'{p:g}-yr' for p in levels['period']]
    ticks = ['real storms'] + [f'{p:g} yr\n{h:.1f} m' for p, h in zip(levels['period'], levels['H'])]
    for j, name in enumerate(names):
        values = wide[name]
        filled = name == 'x1' or beyond[name] < 0.05
        ax.errorbar(j, values.mean(), yerr=[[values.mean() - values.quantile(.25)], [values.quantile(.75) - values.mean()]],
                    fmt='o', color=BLUE, mfc=BLUE if filled else 'white', capsize=3, lw=1.2)
        if name != 'x1' and beyond[name] > 0:
            ax.annotate(f'{beyond[name]:.0%} beyond\ntraining', (j, values.quantile(.75)), xytext=(0, 5),
                        textcoords='offset points', ha='center', va='bottom', fontsize=7, color='#555555')
    ax.axhline(observed.median(), color=BLACK, lw=0.8, ls='--', label='surveys, major storms (median)')
    ax.axhline(0, color='#555555', lw=0.6, ls=':')
    ax.set_xticks(range(len(names)), ticks)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set(xlabel='storm peak wave height (return period)', ylabel='predicted volume change (m³/m)',
           title=f'{label}: storms of a given return period\nmean and 25–75% of {len(cases)} storms; open = >5% extrapolated')
    ax.legend(loc='lower left', fontsize=8)
    fig.savefig(run_dir / 'storm_return.png')
    plt.close(fig)
    saved.append('storm_return.png')

if args.recovery:
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.plot(k, np.nanmean(path['x1'], axis=0), color=BLUE, lw=2, label='predicted, with the storm')
    ax.plot(k, np.nanmean(path['removed'], axis=0), color=GREY, lw=2, label='predicted, storm removed')
    if len(surveys):
        weekly = surveys.groupby('week').agg(day=('days_after_end', 'mean'), obs=('observed', 'mean'), se=('observed', 'sem'),
                                             pred=('predicted', 'mean'))
        ax.errorbar(weekly['day'], weekly['obs'], yerr=weekly['se'], fmt='s', color=BLACK, ms=4, capsize=2,
                    label='surveys (weekly mean ± SE)')
        ax.plot(weekly['day'], weekly['pred'], 'o', mfc='white', color=BLUE, ms=5, label='predicted at those surveys')
    ax.axhline(0, color='#555555', lw=0.6, ls=':')
    ax.set(xlabel='days after the storm', ylabel='volume change since before the storm (m³/m)', xlim=(0, args.recovery),
           title=f'{label}: after the storm, mean of {len(cases)} storms')
    ax.legend(loc='lower right', fontsize=7)
    fig.savefig(run_dir / 'storm_recovery.png')
    plt.close(fig)
    saved += ['storm_recovery.csv', 'storm_recovery.png']

print(f'\nsaved in {run_dir}: {", ".join(saved)}')
