"""
Slider viewer of an ensemble's test predictions: observed and predicted profile, day by day, window by window.

    python thesis/view_ensemble.py                               # the final model: mean of the four 6-seed ensembles
    python thesis/view_ensemble.py mem_ctx                       # one ensemble
    python thesis/view_ensemble.py pu5_tau7d_incr10 ctx_nofit    # the mean of these two

Reads the predictions saved by ensemble.py (run it first), so nothing is recomputed. The test windows only.
Top: the profile. Black = observed (faint on days without a survey, where it is interpolated), grey dashed = the
day-0 survey ("no change"), blue = the prediction; with several ensembles, each one as a thin line.
Bottom: daily max wave height through the window, storm days (>= 2.71 m) shaded, and the current day.
Controls: window and day sliders, Play/Pause, < > one day, << >> one window, "next storm" jumps to the next window
with a major storm (>= 3.84 m). Keys: left/right = day, up/down = window, space = play/pause.
"""
import sys
from datetime import timedelta
from pathlib import Path

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble
import saved

names = sys.argv[1:] or saved.FINAL_MIX
first, predictions, samples = saved.load(names)
_, settings = ensemble.find_members(first)
ensemble.use_settings(settings)

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import common
from network import utils

common.load_datasets()                     # also completes common.normalization
norm = utils.analyze_normalization(common.problem, common.normalization)
back = lambda v: utils.normalize_back(v, norm['out_fields_min'], norm['out_fields_max'], axis=3)[..., 0]
members = {n: back(p) for n, p in predictions.items()}                     # cm, [windows x days x points]
mix = np.mean(list(members.values()), axis=0)

raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
x = np.asarray(raw['x'])
observed = np.asarray(raw['output'])[samples]
real = np.asarray(raw['real'])[samples].astype(bool)
starts = np.asarray(raw['sample_dates'])[samples]
h_max = np.sqrt(raw['sign'][samples][..., list(raw['sign_names']).index('hmax')])    # daily max H, m
n_windows, n_days = mix.shape[:2]
major = np.flatnonzero(h_max.max(axis=1) >= 3.84)
label = 'final model (mean of ' + ', '.join(names) + ')' if len(names) > 1 else f'{names[0]} ensemble'

fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_axes([0.07, 0.47, 0.9, 0.45])
ax_h = fig.add_axes([0.07, 0.25, 0.9, 0.12])
thin = [ax.plot(x, mix[0, 0], lw=0.8, alpha=0.5, label=n)[0] for n in members] if len(members) > 1 else []
obs_line, = ax.plot(x, observed[0, 0], color='#222222', lw=2, label='observed')
day0_line, = ax.plot(x, observed[0, 0], color='#888888', lw=1.2, ls='--', label='day 0 ("no change")')
pred_line, = ax.plot(x, mix[0, 0], color='#1f6fb4', lw=2.2, label='predicted' + (' (mean)' if len(members) > 1 else ''))
ax.axhline(0, color='#bbbbbb', lw=0.6)
low, high = np.percentile(observed, [0.5, 99.5])
ax.set(xlim=(x.min(), x.max()), ylim=(low - 50, high + 50), xlabel='cross-shore distance x (m)', ylabel='elevation (cm)')
ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
title = ax.set_title('', loc='left', fontsize=10)
days = np.arange(n_days)
h_line, = ax_h.plot(days, h_max[0], color='#444444', lw=1)
storm_fill = [ax_h.fill_between(days, 0, 1, where=h_max[0] >= 2.71, color='#d9822b', alpha=0.3, transform=ax_h.get_xaxis_transform())]
day_marker = ax_h.axvline(0, color='#1f6fb4', lw=1.5)
ax_h.set(xlim=(0, n_days - 1), ylim=(0, np.nanmax(h_max) * 1.05), xlabel='day of the window', ylabel='max H (m)')
for a in (ax, ax_h):
    a.spines[['top', 'right']].set_visible(False)

s_window = Slider(fig.add_axes([0.12, 0.12, 0.62, 0.03]), 'window', 1, n_windows, valinit=1, valstep=1)
s_day = Slider(fig.add_axes([0.12, 0.07, 0.62, 0.03]), 'day', 0, n_days - 1, valinit=0, valstep=1)
buttons = {name: Button(fig.add_axes([left, 0.015, 0.06, 0.04]), name)
           for name, left in (('<<', 0.12), ('<', 0.19), ('Pause', 0.26), ('>', 0.33), ('>>', 0.40), ('next storm', 0.47))}
buttons['next storm'].ax.set_position([0.47, 0.015, 0.1, 0.04])
state = {'w': 0, 'd': 0, 'playing': True, 'drawn_w': -1}


def draw():
    w, d = state['w'], state['d']
    if state['drawn_w'] != w:
        h_line.set_ydata(h_max[w])
        storm_fill[0].remove()
        storm_fill[0] = ax_h.fill_between(days, 0, 1, where=h_max[w] >= 2.71, color='#d9822b', alpha=0.3,
                                          transform=ax_h.get_xaxis_transform())
        day0_line.set_ydata(observed[w, 0])
        state['drawn_w'] = w
    obs_line.set_ydata(observed[w, d])
    obs_line.set_alpha(1.0 if real[w, d] else 0.3)
    pred_line.set_ydata(mix[w, d])
    for line, member in zip(thin, members.values()):
        line.set_ydata(member[w, d])
    day_marker.set_xdata([d, d])
    date = common.START_DATE + timedelta(hours=float(starts[w])) + timedelta(days=d)
    text = f'{label}\ntest window {w + 1}/{n_windows} | {date:%Y-%m-%d} | day {d}/{n_days - 1} | '
    if real[w, d] and d > 0:
        error, persistence = np.sqrt(np.mean((mix[w, d] - observed[w, d]) ** 2)), np.sqrt(np.mean((observed[w, 0] - observed[w, d]) ** 2))
        text += f'survey: error {error:.1f} cm, no change {persistence:.1f} cm'
    else:
        text += 'survey' if real[w, d] else 'no survey (observed line interpolated)'
    title.set_text(text)
    fig.canvas.draw_idle()


def go(w=None, d=None):
    if w is not None:
        state['w'] = int(np.clip(w, 0, n_windows - 1))
    if d is not None:
        state['d'] = int(np.clip(d, 0, n_days - 1))
    for slider, value in ((s_window, state['w'] + 1), (s_day, state['d'])):
        if slider.val != value:
            slider.eventson = False
            slider.set_val(value)
            slider.eventson = True
    draw()


def toggle(_=None):
    state['playing'] = not state['playing']
    buttons['Pause'].label.set_text('Pause' if state['playing'] else 'Play')
    fig.canvas.draw_idle()


def next_storm(_=None):
    later = major[major > state['w']]
    go(w=later[0] if len(later) else major[0], d=0)


def tick():
    if state['playing']:
        if state['d'] == n_days - 1:
            go(w=(state['w'] + 1) % n_windows, d=0)
        else:
            go(d=state['d'] + 1)


def on_key(event):
    moves = {'left': (0, -1), 'right': (0, 1), 'up': (1, 0), 'down': (-1, 0)}
    if event.key in moves:
        dw, dd = moves[event.key]
        go(w=state['w'] + dw, d=0 if dw else state['d'] + dd)
    elif event.key == ' ':
        toggle()


s_window.on_changed(lambda v: go(w=v - 1, d=0))
s_day.on_changed(lambda v: go(d=v))
buttons['<<'].on_clicked(lambda _: go(w=state['w'] - 1, d=0))
buttons['>>'].on_clicked(lambda _: go(w=state['w'] + 1, d=0))
buttons['<'].on_clicked(lambda _: go(d=state['d'] - 1))
buttons['>'].on_clicked(lambda _: go(d=state['d'] + 1))
buttons['Pause'].on_clicked(toggle)
buttons['next storm'].on_clicked(next_storm)
fig.canvas.mpl_connect('key_press_event', on_key)
timer = fig.canvas.new_timer(interval=80)
timer.add_callback(tick)
timer.start()
draw()
plt.show()
