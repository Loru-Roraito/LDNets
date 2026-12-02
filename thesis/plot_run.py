"""
Figures for one trained run, on the test set.

    python thesis/plot_run.py upper5_seed42                  # a folder name in thesis/model/
    python thesis/plot_run.py upper5_seed42 --storm 2019-10-12   # a specific storm (any day of it)

Writes into the run's folder:
  storm_<date>.png   one test storm: (a) daily max wave height, (b) profile before the storm, after it
                     (observed) and after it (predicted), (c) volume above y = 0 through the window,
                     (d, e) change of the profile since day 0, observed and predicted
  test_summary.png   (a) profile error by lead time, model vs "no change"; (b) volume change across
                     each test storm, predicted vs observed

The run's settings are read from its settings.json (sweep runs store them there), so common.py needs no
editing. Needs thesis/data/storms.csv (python thesis/events.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run', help='run folder name in thesis/model, e.g. upper5_seed42')
parser.add_argument('--storm', help='date (YYYY-MM-DD) of a test storm to show; default: the one that eroded most')
args = parser.parse_args()

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))      # common.py, events.py and network/ sit next to this script
run_dir = THESIS / 'model' / args.run
settings = json.loads((run_dir / 'settings.json').read_text())
if settings.get('EXPERIMENT'):
    os.environ['LDNETS_OVERRIDES'] = json.dumps(settings.get('OVERRIDES', {}))
    os.environ['LDNETS_EXPERIMENT'] = settings['EXPERIMENT']
else:
    print('this run was not made by sweep.py: using the settings in common.py as they are now')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import common
import events
from network import utils

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'axes.titlelocation': 'left', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})
OBS, MODEL, PERSIST, STORM = '#222222', '#1f6fb4', '#9a9a9a', '#d9822b'

# ---------------------------------------------------------------- data and predictions
_, _, test = common.load_datasets()
model = common.LDNetModel.load(common.problem, common.normalization, common.num_latent_states,
                               common.dt, common.dt_base, run_dir / 'trained_model')
raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
x = np.asarray(raw['x'])
samples = test['sample_indices']
norm = utils.analyze_normalization(common.problem, common.normalization)
denorm = lambda v: utils.normalize_back(np.asarray(v), norm['out_fields_min'], norm['out_fields_max'], axis=len(np.shape(v)) - 1)

predicted = denorm(model(test))[..., 0]                 # [windows x days x points], cm
observed = np.asarray(raw['output'])[samples]           # interpolated between surveys
real = np.asarray(raw['real'])[samples]                 # True on survey days
first_day = np.datetime64(common.START_DATE, 'D') + (np.asarray(raw['sample_dates'])[samples] // 24).astype('timedelta64[D]')
hmax = np.sqrt(raw['sign'][samples][:, :, list(raw['sign_names']).index('hmax')])   # daily max H (m)
n_days = observed.shape[1]
volume_pred = events.indicators(predicted, x)['volume']     # [windows x days]
volume_obs = events.indicators(observed, x)['volume']

# test storms with a survey before and after them inside a test window
storms = pd.read_csv(THESIS / 'data' / 'storms.csv', parse_dates=['start', 'end', 'pre_survey', 'post_survey'])
storms = storms.dropna(subset=['pre_survey', 'post_survey'])
cases = []
for k, storm in storms.iterrows():
    pre = (np.datetime64(storm['pre_survey'], 'D') - first_day).astype(int)
    post = (np.datetime64(storm['post_survey'], 'D') - first_day).astype(int)
    windows = [w for w in np.flatnonzero((pre >= 0) & (post < n_days)) if real[w, pre[w]] and real[w, post[w]]]
    if windows:
        w = min(windows, key=lambda w: abs(pre[w] - 28))     # one window per storm: storm about 4 weeks in
        cases.append(dict(storm=k, window=w, pre=pre[w], post=post[w],
                          d_obs=volume_obs[w, post[w]] - volume_obs[w, pre[w]],
                          d_pred=volume_pred[w, post[w]] - volume_pred[w, pre[w]]))
cases = pd.DataFrame(cases)
print(f'{len(cases)} test storms with surveys before and after them')

# ---------------------------------------------------------------- figure 1: one storm
if args.storm:
    day = np.datetime64(args.storm)
    match = [i for i, c in cases.iterrows() if storms.loc[c['storm'], 'start'].normalize() <= day <= storms.loc[c['storm'], 'end'].normalize()]
    if not match:
        sys.exit(f'no test storm with surveys on both sides covers {args.storm}')
    case = cases.loc[match[0]]
else:
    case = cases.loc[cases['d_obs'].idxmin()]
storm = storms.loc[case['storm']]
w, pre, post = int(case['window']), int(case['pre']), int(case['post'])
days = np.arange(n_days)
date_label = str(storm['start'].date())

fig = plt.figure(figsize=(7.2, 6.6))
grid = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.2, 1.2], hspace=0.62, wspace=0.3)
ax_h = fig.add_subplot(grid[0, 0])
ax_v = fig.add_subplot(grid[0, 1])
ax_p = fig.add_subplot(grid[1, :])
ax_o = fig.add_subplot(grid[2, 0])
ax_m = fig.add_subplot(grid[2, 1], sharey=ax_o)

# (a) waves
ax_h.plot(days, hmax[w], color=OBS, lw=0.9)
threshold = events.storm_catalogue().attrs['threshold']
ax_h.axhline(threshold, color=PERSIST, lw=0.7, ls='--')
ax_h.text(n_days - 1, threshold, 'storm threshold', color=PERSIST, fontsize=7, ha='right', va='bottom')
ax_h.axvspan(pre, post, color=STORM, alpha=0.18, lw=0)
ax_h.set(xlabel='day of window', ylabel='daily max H (m)', title=f'Waves; storm of {date_label} shaded')
ax_h.margins(x=0)

# (b) volume through the window
survey_days = np.flatnonzero(real[w])
ax_v.plot(survey_days, volume_obs[w, survey_days], 'o', ms=2.5, color=OBS, label='surveys')
ax_v.plot(days, volume_pred[w], color=MODEL, lw=1.2, label='model')
ax_v.axhline(volume_obs[w, 0], color=PERSIST, lw=1, ls='--', label='no change')
ax_v.axvspan(pre, post, color=STORM, alpha=0.18, lw=0)
ax_v.set(xlabel='day of window', ylabel='beach volume (m³/m)')
ax_v.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=7, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
ax_v.margins(x=0)

# (c) profiles before and after the storm
zoom = x <= 250
ax_p.plot(x[zoom], observed[w, pre, zoom] / 100, color=PERSIST, lw=1.2, label=f'before (survey, day {pre})')
ax_p.plot(x[zoom], observed[w, post, zoom] / 100, color=OBS, lw=1.2, label=f'after (survey, day {post})')
ax_p.plot(x[zoom], predicted[w, post, zoom] / 100, color=MODEL, lw=1.2, ls='-', label=f'after (model, day {post})')
ax_p.axhline(0, color=PERSIST, lw=0.6, ls=':')
ax_p.set(xlabel='cross-shore distance x (m)', ylabel='elevation (m)',
         title=f'Profile across the storm: observed volume change {case["d_obs"]:+.1f} m³/m, model {case["d_pred"]:+.1f} m³/m')
ax_p.legend(loc='upper right', fontsize=7)
ax_p.margins(x=0.01)

# (d, e) change since day 0, observed (survey days only) and predicted
change_obs = np.where(real[w][:, None], observed[w] - observed[w, :1], np.nan) / 100
change_pred = (predicted[w] - observed[w, :1]) / 100
limit = np.nanpercentile(np.abs(change_obs), 98)
color_norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
extent = [x[0], x[-1], n_days - 0.5, -0.5]
image = ax_o.imshow(np.ma.masked_invalid(change_obs), aspect='auto', extent=extent, cmap='RdBu', norm=color_norm, interpolation='nearest')
ax_m.imshow(change_pred, aspect='auto', extent=extent, cmap='RdBu', norm=color_norm, interpolation='nearest')
for ax, title in ((ax_o, 'Change since day 0: observed'), (ax_m, 'Change since day 0: model')):
    ax.axhline(pre, color=STORM, lw=0.8); ax.axhline(post, color=STORM, lw=0.8)
    ax.set(xlabel='cross-shore distance x (m)', title=title)
ax_o.set_ylabel('day of window')
plt.setp(ax_m.get_yticklabels(), visible=False)
bar = fig.colorbar(image, ax=[ax_o, ax_m], shrink=0.9, pad=0.02)
bar.set_label('elevation change (m)\nred = erosion, blue = accretion', fontsize=7)
bar.ax.tick_params(labelsize=7)
for ax, letter in zip((ax_h, ax_v, ax_p, ax_o, ax_m), 'abcde'):
    ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, ha='right', va='bottom')
fig.suptitle(f'{args.run}: test window starting {first_day[w]}', x=0.01, ha='left', fontsize=9)
out = run_dir / f'storm_{date_label}.png'
fig.savefig(out)
plt.close(fig)
print('saved', out)

# ---------------------------------------------------------------- figure 2: test-set summary
rows = np.argwhere(real & real[:, :1] & (days[None] > 0))
err_model = predicted[rows[:, 0], rows[:, 1]] - observed[rows[:, 0], rows[:, 1]]
err_persist = observed[rows[:, 0], 0] - observed[rows[:, 0], rows[:, 1]]
week = (rows[:, 1] - 1) // 7
centre = np.arange(week.max() + 1) * 7 + 4
rmse = lambda e: np.sqrt(np.mean(e ** 2))
rmse_model = np.array([rmse(err_model[week == k]) for k in range(week.max() + 1)])
rmse_persist = np.array([rmse(err_persist[week == k]) for k in range(week.max() + 1)])

fig = plt.figure(figsize=(7.2, 3.6))
grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=0.15, wspace=0.35)
ax_l = fig.add_subplot(grid[0, 0])
ax_k = fig.add_subplot(grid[1, 0], sharex=ax_l)
ax_s = fig.add_subplot(grid[:, 1])
ax_l.plot(centre, rmse_model, 'o-', ms=3.5, color=MODEL, lw=1.4, label='model')
ax_l.plot(centre, rmse_persist, '--', color=PERSIST, lw=1.2, zorder=3, label='no change (day-0 survey)')
ax_l.set(ylabel='profile RMSE (cm)', title=f'Error by lead time ({len(samples)} test windows)')
ax_l.set_ylim(bottom=0)
ax_l.legend(loc='lower right', fontsize=7)
plt.setp(ax_l.get_xticklabels(), visible=False)
skill = 1 - rmse_model ** 2 / rmse_persist ** 2
ax_k.axhline(0, color=PERSIST, lw=0.7, ls='--')
ax_k.plot(centre, skill, 'o-', ms=3, color=MODEL, lw=1.2)
ax_k.set(xlabel='lead time (days, weekly bins)', ylabel='skill vs\nno change')
span = max(0.05, np.nanmax(np.abs(skill)) * 1.3)
ax_k.set_ylim(-span, span)

lim = np.nanmax(np.abs(cases[['d_obs', 'd_pred']].to_numpy())) * 1.1
ax_s.plot([-lim, lim], [-lim, lim], color=PERSIST, lw=0.7, ls='--')
ax_s.axhline(0, color=PERSIST, lw=0.5); ax_s.axvline(0, color=PERSIST, lw=0.5)
major = storms.loc[cases['storm'], 'major'].to_numpy()
ax_s.plot(cases['d_obs'][~major], cases['d_pred'][~major], 'o', ms=4, mfc='none', color=MODEL, label='storm')
ax_s.plot(cases['d_obs'][major], cases['d_pred'][major], 'o', ms=4, color=MODEL, label='major storm (H ≥ 3.84 m)')
corr = np.corrcoef(cases['d_obs'], cases['d_pred'])[0, 1]
ax_s.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal', xlabel='observed volume change (m³/m)',
         ylabel='predicted volume change (m³/m)', title=f'Storm impact, {len(cases)} test storms (r = {corr:.2f})')
ax_s.legend(loc='lower right', fontsize=7)
for ax, letter in zip((ax_l, ax_s), 'ab'):
    ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, ha='right', va='bottom')
out = run_dir / 'test_summary.png'
fig.savefig(out)
plt.close(fig)
print('saved', out)
