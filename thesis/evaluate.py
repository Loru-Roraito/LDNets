"""
Test error of a trained run in profile units, on the real surveys only (interpolated days are left out).

    python thesis/evaluate.py                  # evaluates the run of the current settings in common.py
    python thesis/evaluate.py upper5_seed42    # a run folder made by sweep.py (its settings.json is used)

train.py calls evaluate() at the end of every run. Each call appends one row to thesis/model/results.csv,
so all runs can be compared on the same numbers whatever their normalization or loss weights.

Columns
  rmse, mae, bias        error over all test surveys (units of the profile data)
  skill                  1 - MSE_model / MSE_persistence, where persistence = the day-0 profile kept unchanged
                         (> 0: better than assuming no change; 1: perfect)
  rmse_d1_28 ...         RMSE by lead time (days since the start of the window)
  rmse_storm, skill_storm    the quarter of test windows with the highest daily max H^2
  rmse_pred_tide         windows with more than 10% harmonically predicted tide (no surge in the input)
  rmse_volume, rmse_shoreline   error of the profile indicators of events.py on every test survey
                         (volume above y = 0 in m3/m, shoreline = y = 0 crossing in m)
  storm_* (needs data/storms.csv, made by events.py): storms with a real survey before and after them inside a
                         test window; predicted vs observed volume change (m3/m) across the storm.
                         storm_skill_volume = 1 - MSE / mean(observed change^2): > 0 beats "no change"
                         storm_ratio_volume = predicted / observed mean change (1 = right size, < 1 = too weak)
  incr7_* (temporal-gradient measures): each test survey is paired with the latest survey 7-10 days earlier in the
                         same window, and the predicted change between the two is compared with the observed one.
                         A storm the model misses counts once, in the week it happens, not again in every later survey.
                         incr7_skill = 1 - MSE(predicted - observed weekly change) / MSE(observed weekly change):
                         > 0 beats "nothing changes this week". incr7_corr: correlation of predicted and observed
                         weekly changes (all points). *_storm: weeks that contain a day with max H >= STORM_H.
                         incr7_corr_volume, incr7_ratio_volume: the same for the weekly change of beach volume.
"""
import os
import sys
import json
from pathlib import Path
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
_thesis = Path(__file__).resolve().parent
sys.path.insert(0, str(_thesis))
RUN_ARG = sys.argv[1] if __name__ == '__main__' and len(sys.argv) > 1 else None
if RUN_ARG:    # settings of a sweep run, read before common.py is imported
    _settings = json.loads((_thesis / 'model' / RUN_ARG / 'settings.json').read_text())
    if not _settings.get('EXPERIMENT'):
        sys.exit(f'{RUN_ARG} was not made by sweep.py: set its settings in common.py and run without an argument')
    os.environ['LDNETS_OVERRIDES'] = json.dumps(_settings.get('OVERRIDES', {}))
    os.environ['LDNETS_EXPERIMENT'] = _settings['EXPERIMENT']
import csv
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf

import common
import events
from network import utils

RESULTS_PATH = common.REPO_ROOT / 'thesis' / 'model' / 'results.csv'
LEAD_BINS = [(1, 28), (29, 56), (57, 84), (85, 111)]


def _rmse(error):
    return float(np.sqrt(np.mean(error ** 2))) if error.size else float('nan')


def _skill(error, error_persistence):
    if not error.size:
        return float('nan')
    return float(1 - np.mean(error ** 2) / np.mean(error_persistence ** 2))


def change_metrics(model, dataset):
    """TARGET = abs_change_*: scores of the predicted mean absolute profile change (cm), as for the first scalar model.
    No "no change" baseline exists for this target, so skill is against the training mean and the monthly climatology
    (training mean of the calendar month); AUC = how well the prediction ranks the extreme changes (above the training
    95th percentile) over the others; storm = the quarter of windows with the highest daily max H, as in metrics."""
    from scipy.stats import rankdata
    idx = dataset['mask_idx'].numpy()
    window, day = idx[:, 0], idx[:, 1]
    norm = utils.analyze_normalization(common.problem, common.normalization)
    denormalize = lambda v: utils.normalize_back(np.asarray(v), norm['out_fields_min'], norm['out_fields_max'], axis=len(v.shape) - 1)
    predicted = denormalize(model.predict_surveys(dataset))[..., 0].reshape(len(idx))
    observed = denormalize(dataset['target'])[..., 0].reshape(len(idx))
    raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
    samples = dataset['sample_indices']
    first = np.datetime64(common.START_DATE, 'D') + (np.asarray(raw['sample_dates'])[samples] // 24).astype('timedelta64[D]')
    month = (first[window] + day.astype('timedelta64[D]')).astype('datetime64[M]').astype(int) % 12
    stats = common.CHANGE_STATS
    mse = lambda e: float(np.mean(np.square(e)))
    error = predicted - observed
    result = {'change_rmse': float(np.sqrt(mse(error))), 'change_bias': float(np.mean(error)),
              'change_corr': float(np.corrcoef(predicted, observed)[0, 1]),
              'change_skill_mean': 1 - mse(error) / mse(stats['mean'] - observed),
              'change_skill_month': 1 - mse(error) / mse(np.asarray(stats['month'])[month] - observed)}
    events = observed > stats['p95']
    if 0 < events.sum() < len(events):
        ranks = rankdata(predicted)
        result['change_auc95'] = float((ranks[events].sum() - events.sum() * (events.sum() + 1) / 2) / (events.sum() * (~events).sum()))
    result['change_events'] = int(events.sum())
    names = [s['name'] for s in common.problem['input_signals']]
    if 'hmax' in names:
        level = raw['sign'][samples][:, :, list(raw['sign_names']).index('hmax')].max(axis=1)
        rows = (level >= np.percentile(level, 75))[window]
        result['change_corr_storm'] = float(np.corrcoef(predicted[rows], observed[rows])[0, 1])
        result['change_skill_storm'] = 1 - mse(error[rows]) / mse(stats['mean'] - observed[rows])
    result['surveys'] = int(len(idx))
    return result


def metrics(model, dataset):
    if common.TARGET != 'profile':
        return change_metrics(model, dataset)
    idx = dataset['mask_idx'].numpy()                       # [M x 2]: window, day
    norm = utils.analyze_normalization(common.problem, common.normalization)
    denormalize = lambda v: utils.normalize_back(np.asarray(v), norm['out_fields_min'], norm['out_fields_max'], axis=len(v.shape) - 1)
    prediction = denormalize(model.predict_surveys(dataset))[..., 0]                   # [M x points]
    target = denormalize(dataset['target'])[..., 0]
    day0 = denormalize(dataset['out_fields'][:, 0])[..., 0]                            # [windows x points]
    error = prediction - target
    error_persistence = day0[idx[:, 0]] - target

    window = idx[:, 0]
    day = idx[:, 1]
    raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
    samples = dataset['sample_indices']

    # storm windows: top quarter of the test windows by the highest daily max H^2 (any h signal if hmax is off)
    names = [s['name'] for s in common.problem['input_signals']]
    h_name = 'hmax' if 'hmax' in names else next((n for n in names if n.startswith('h')), None)
    result = {
        'rmse': _rmse(error), 'mae': float(np.mean(np.abs(error))), 'bias': float(np.mean(error)),
        'skill': _skill(error, error_persistence), 'rmse_persistence': _rmse(error_persistence),
    }
    for first, last in LEAD_BINS:
        rows = (day >= first) & (day <= last)
        result[f'rmse_d{first}_{last}'] = _rmse(error[rows])
    if h_name is not None:
        storm_level = raw['sign'][samples][:, :, list(raw['sign_names']).index(h_name)].max(axis=1)
        storm = storm_level >= np.percentile(storm_level, 75)
        rows = storm[window]
        result['rmse_storm'] = _rmse(error[rows])
        result['skill_storm'] = _skill(error[rows], error_persistence[rows])
        result['n_storm_windows'] = int(storm.sum())
    if 'tide_predicted' in raw:
        predicted = raw['tide_predicted'][samples] > 0.1
        result['rmse_pred_tide'] = _rmse(error[predicted[window]])
        result['rmse_obs_tide'] = _rmse(error[~predicted[window]])
        result['n_pred_tide_windows'] = int(predicted.sum())
    # profile indicators on every test survey
    x = np.asarray(raw['x'])
    found_pred, found_true = events.indicators(prediction, x), events.indicators(target, x)
    for name in ('volume', 'shoreline'):
        result[f'rmse_{name}'] = float(np.sqrt(np.nanmean((found_pred[name] - found_true[name]) ** 2)))

    result.update(increment_metrics(model, dataset, raw, samples, denormalize, x))
    if common.RESIDUAL and common.META_CONTEXT and hasattr(model, 'inner_trace'):
        result.update(inner_metrics(model, dataset, norm))

    storms_path = common.REPO_ROOT / 'thesis' / 'data' / 'storms.csv'
    if storms_path.exists():
        result.update(storm_metrics(model, dataset, raw, samples, denormalize, x, storms_path))

    result['n_windows'] = int(dataset['num_samples'])
    result['n_surveys'] = int(len(idx))
    return result


def inner_metrics(model, dataset, norm):
    """Context fit of the inner loop (META_CONTEXT) on the test windows with a context survey: RMS (cm) of the predicted vs
    observed change between the context surveys and day 0 before the inner steps (ctx_rms_start) and after them
    (ctx_rms_fitted), the share of the squared error the steps remove (inner_reduction) and the gradient norm at the start."""
    errors, grad = model.inner_trace(dataset)
    half_range = float(np.mean(norm['out_fields_max'] - norm['out_fields_min'])) / 2
    return {'ctx_rms_start': float(np.sqrt(errors[0]) * half_range), 'ctx_rms_fitted': float(np.sqrt(errors[-1]) * half_range),
            'inner_reduction': float(1 - errors[-1] / errors[0]), 'inner_grad': grad}


def increment_metrics(model, dataset, raw, samples, denormalize, x, lag=(7, 10)):
    """Predicted vs observed change between each survey and the latest survey lag[0]-lag[1] days before it."""
    predicted = denormalize(model(dataset))[..., 0]                   # [windows x days x points], every day
    observed = np.asarray(raw['output'])[samples]
    real = np.asarray(raw['real'])[samples]
    names = list(raw['sign_names'])
    stormy = raw['sign'][samples][:, :, names.index('hmax')] >= common.STORM_H ** 2
    pairs = []                                                         # (window, earlier day, later day)
    for w in range(real.shape[0]):
        days = np.flatnonzero(real[w])
        for d in days[days >= lag[0]]:
            earlier = days[(days >= d - lag[1]) & (days <= d - lag[0])]
            if len(earlier):
                pairs.append((w, earlier[-1], d))
    if not pairs:
        return {}
    w, a, b = np.array(pairs).T
    d_pred = predicted[w, b] - predicted[w, a]                          # [pairs x points], cm
    d_obs = observed[w, b] - observed[w, a]
    storm = np.array([stormy[i, j:k + 1].any() for i, j, k in pairs])
    def skill(rows):
        return float(1 - np.mean((d_pred[rows] - d_obs[rows]) ** 2) / np.mean(d_obs[rows] ** 2)) if rows.any() else float('nan')
    v_pred = np.diff(events.indicators(np.stack([predicted[w, a], predicted[w, b]], 1), x)['volume'], axis=1)[:, 0]
    v_obs = np.diff(events.indicators(np.stack([observed[w, a], observed[w, b]], 1), x)['volume'], axis=1)[:, 0]
    ok = np.isfinite(v_pred) & np.isfinite(v_obs)
    everything = np.ones(len(pairs), bool)
    return {
        'incr7_rmse': _rmse(d_pred - d_obs),
        'incr7_skill': skill(everything),
        'incr7_skill_storm': skill(storm),
        'incr7_corr': float(np.corrcoef(d_pred.ravel(), d_obs.ravel())[0, 1]),
        'incr7_corr_storm': float(np.corrcoef(d_pred[storm].ravel(), d_obs[storm].ravel())[0, 1]) if storm.any() else float('nan'),
        'incr7_corr_volume': float(np.corrcoef(v_pred[ok], v_obs[ok])[0, 1]),
        'incr7_ratio_volume': float(np.sum(v_pred[ok] * v_obs[ok]) / np.sum(v_obs[ok] ** 2)),
        'n_incr7': int(len(pairs)), 'n_incr7_storm': int(storm.sum()),
    }


def storm_metrics(model, dataset, raw, samples, denormalize, x, storms_path):
    """Predicted vs observed volume change across each storm whose pre- and post-storm surveys are in a test window."""
    storms = pd.read_csv(storms_path, parse_dates=['pre_survey', 'post_survey']).dropna(subset=['pre_survey', 'post_survey'])
    first_day = np.datetime64(common.START_DATE, 'D') + (np.asarray(raw['sample_dates'])[samples] // 24).astype('timedelta64[D]')
    real = np.asarray(raw['real'])[samples]
    pairs, storm_ids = [], []
    for k, storm in storms.iterrows():
        pre = (np.datetime64(storm['pre_survey'], 'D') - first_day).astype(int)
        post = (np.datetime64(storm['post_survey'], 'D') - first_day).astype(int)
        for w in np.flatnonzero((pre >= 0) & (post < real.shape[1])):
            if real[w, pre[w]] and real[w, post[w]]:
                pairs.append(((w, pre[w]), (w, post[w])))
                storm_ids.append(k)
    if not pairs:
        return {'n_storm_impacts': 0}
    idx = tf.constant(np.array(pairs).reshape(-1, 2), tf.int32)                      # pre, post, pre, post, ...
    states = model.evolve_dynamics(dataset)
    predicted = denormalize(model.reconstruct_at(dataset, states, idx))[..., 0].reshape(len(pairs), 2, -1)
    observed = denormalize(tf.gather_nd(dataset['out_fields'], idx))[..., 0].reshape(len(pairs), 2, -1)
    d_pred = np.diff(events.indicators(predicted, x)['volume'], axis=1)[:, 0]
    d_true = np.diff(events.indicators(observed, x)['volume'], axis=1)[:, 0]
    ok = np.isfinite(d_pred) & np.isfinite(d_true)
    d_pred, d_true = d_pred[ok], d_true[ok]
    return {
        'storm_rmse_volume': _rmse(d_pred - d_true),
        'storm_skill_volume': float(1 - np.mean((d_pred - d_true) ** 2) / np.mean(d_true ** 2)),
        'storm_ratio_volume': float(np.mean(d_pred) / np.mean(d_true)) if np.mean(d_true) else float('nan'),
        'storm_corr_volume': float(np.corrcoef(d_pred, d_true)[0, 1]) if len(d_true) > 2 else float('nan'),
        'n_storm_impacts': int(ok.sum()),
        'n_storms': int(len(set(np.asarray(storm_ids)[ok]))),
    }


def evaluate(model, dataset_tests, best_epoch=None, stopped_epoch=None, seconds=None, run=None, experiment=None):
    """run, experiment: the names of the results.csv row (default: this run's)."""
    result = metrics(model, dataset_tests)
    print('test (real surveys only, profile units): ' + ', '.join(
        f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in result.items()))
    save_row(result, run or common.RUN_NAME, common.EXPERIMENT if experiment is None else experiment, common.SEED,
             best_epoch, stopped_epoch, seconds)
    return result


def save_row(result, run, experiment, seed, best_epoch=None, stopped_epoch=None, seconds=None):
    """Appends one row of results to RESULTS_PATH (ensemble.py uses it too)."""
    row = {'date': datetime.now().strftime('%Y-%m-%d %H:%M'), 'run': run,
           'experiment': experiment, 'seed': seed, 'train_stride': common.TRAIN_STRIDE,
           'overrides': json.dumps(common.OVERRIDES, sort_keys=True),
           'best_epoch': best_epoch, 'stopped_epoch': stopped_epoch,
           'minutes': None if seconds is None else round(seconds / 60, 1), **result}
    rows = []
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, newline='') as f:
            rows = list(csv.DictReader(f))
    earlier = [r for r in rows if r.get('run') == row['run']]
    for key in ('best_epoch', 'stopped_epoch', 'minutes'):        # re-evaluation: keep the training run's numbers
        if row[key] is None and earlier and earlier[-1].get(key) not in (None, ''):
            row[key] = earlier[-1][key]
    rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))      # keeps the old columns, adds new ones
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'appended to {RESULTS_PATH}')


if __name__ == '__main__':
    _, _, dataset_tests = common.load_datasets()
    model_dir = _thesis / 'model' / RUN_ARG / 'trained_model' if RUN_ARG else common.MODEL_DIR
    model = common.LDNetModel.load(common.problem, common.normalization, common.num_latent_states,
                                   common.dt, common.dt_base, model_dir)
    evaluate(model, dataset_tests)
