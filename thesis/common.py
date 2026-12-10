import os
import json
from pathlib import Path
from network import utils
import numpy as np
import tensorflow as tf
from datetime import datetime

tf.keras.backend.set_floatx('float64')

SEED = int(os.environ.get("LDNETS_SEED", "42"))

START_DATE = datetime(1987, 1, 5)
END_DATE = datetime(2024, 12, 24)
SEASON = True
MAX = True # measured at max H
MEAN = True
PEAK = True # measured at max tide
TIDE = True
MEMORY = False # True: two more signals, memory of past waves (parse.py): hema30, the 30-day moving average of the daily
               # mean H^2, and calmdays, the days since the last storm day (max H >= 2.71 m), up to 60
PERCENTILE = 100
dt = 24
dt_base = 24
num_latent_states = 5
n_PCA = 10

INNER_STEPS = 3
INNER_SIZE = 1e-2

dyn_width = 32
rec_width = 24
num_epochs_Adam = 100
num_epochs_BFGS = 4000
weight_direction = 0
learning_rate = 1e-4
KEEP_BEST = True   # False: save the last epoch's weights instead of the best validation epoch
PATIENCE = 1000    # stop a phase after this many epochs without a better validation loss (0 = never)
CHECKPOINT_EVERY = 0  # >0: save the weights every this many epochs in the run's checkpoints/ folder (checkpoints.py scores them)
TARGET = 'profile'  # what the network predicts on each survey day: 'profile' (the elevation at every x), or one positive number,
                    # the mean over the profile of |y(day) - y(earlier survey)| in cm: 'abs_change_week' against the latest survey
                    # 7-10 days earlier (the first scalar model's total_change, divided by the 101 points), 'abs_change_day0'
                    # against day 0. Computed from data.npy's profiles when loading; needs RESIDUAL, REC_PROFILE, META_CONTEXT,
                    # INCR_WEIGHT, VOLUME_WEIGHT and POINTS_SUBSAMPLE off; scored by evaluate.change_metrics
VALID_SMOOTH = 0   # >0: pick the best epoch on the validation loss averaged over this many epochs on either side
                   # (e.g. 50: 11 checks), so that one lucky dip of the 44 validation windows does not decide

# ideas from the LDNet paper test cases (TestCase_2-4); the defaults reproduce the earlier behaviour
ALPHA_REG = 0          # L2 penalty on the weights, training loss only (TestCase_3: 4.7e-3, TestCase_4: 1.3e-3)
REC_SIGNALS = True     # False: the profile depends on the forcing only through the latent state (TestCase_3, 4)
POINTS_SUBSAMPLE = 0   # >0: train on this many random profile points per survey, fixed per run (TestCase_2-4); 0 = all 101
# loss weighting, to make the storm response worth learning (defaults = plain MSE)
UPPER_WEIGHT = 1       # weight of the profile points with x <= UPPER_X (beach and swash zone) relative to the others
UPPER_X = 100          # m; the y = 0 shoreline is at x = 51 m on average
VOLUME_WEIGHT = 0      # >0: add VOLUME_WEIGHT * mean(((predicted - observed volume above y = 0) / VOLUME_SCALE)^2)
VOLUME_X = 150         # m; volume computed on the points with x <= VOLUME_X
VOLUME_SCALE = 25      # m3/m; typical volume error, so the term is of order 1
STORM_WEIGHT = 1       # weight of the surveys taken up to STORM_DAYS after a day with max H >= STORM_H, relative to the others
STORM_DAYS = 7
STORM_H = 3.84         # m; 99th percentile of H (the "major" storms of events.py)
REC_PROFILE = False    # True: NNrec also gets the day-0 profile around x (elevation at the REC_PROFILE_SHIFTS neighbours),
                       # so the change it predicts can follow where the bars, troughs and beach face are in that window
REC_PROFILE_SHIFTS = [-2, 0, 2]   # in grid points (5 m each): elevation at x - 10 m, x, x + 10 m
INCR_WEIGHT = 0        # >0: add INCR_WEIGHT * MSE of the predicted vs observed change between survey pairs INCR_LAG days apart
INCR_LAG = [7, 10]     # each survey is paired with the latest survey 7-10 days earlier in the same window (as evaluate.py's incr7);
                       # a list of ranges, e.g. [[7, 10], [25, 31]], adds one pair per survey for each range (weekly and monthly change)
META_CONTEXT = False   # True (with RESIDUAL): meta-learn the starting latent state from the surveys of the CONTEXT_DAYS days
                       # before day 0 (parse.py). INNER_STEPS gradient steps of size INNER_SIZE, from a zero state at day
                       # -CONTEXT_DAYS, fit the predicted change between each context survey and day 0; the forecast then
                       # starts from the fitted state at day 0. Uses past data only; day 0 stays exact.
META_CONTEXT_DAYS = 14 # how many of the context days stored in data.npy (the last ones, right before day 0) a run uses
META_POINT_STEP = 3    # context fit on every 3rd profile point (34 of 101), to keep the inner loop cheap
CONTEXT_PARAMS = 0     # >0 (with RESIDUAL and META_CONTEXT): CAVIA (Zintgraf et al., 2019). Each window gets this many context
                       # parameters, extra inputs of NNdyn, zero at the start; the inner loop (INNER_STEPS of INNER_SIZE) fits
                       # them, not the starting state, to the context surveys, and the forecast runs with the fitted values.
                       # They change how the dynamics respond to the forcing, so the forecast cannot ignore them.
INNER_LEARN_SIZE = False  # True (with CONTEXT_PARAMS): Meta-SGD (Li et al., 2017). The inner step size of each context parameter
                       # is trained with the networks, starting from INNER_SIZE, so training can strengthen the adaptation
                       # instead of shrinking the parameters' effect. Saved as inner_size.npy beside the networks.
RESIDUAL = False       # True: profile(t) = day-0 survey + NNrec(s(t)) - NNrec(s(0)), with s(0) = 0 (or NNenc's): the network predicts the
                       # change since day 0, so day 0 is exact and "no change" is the starting point (INNER_STEPS is ignored)
ENCODER = False        # True: IC-LDNet with an encoder (Pizzamiglio et al., 2026, Sec. 2.4.1). NNenc maps the observed profile to
                       # the first latent state of the dynamics, trained end to end with NNdyn and NNrec: the state at day 0, or
                       # with META_CONTEXT at day -META_CONTEXT_DAYS (then the context forcing and any inner steps start from
                       # it, not from zero). Its last layer starts at zero, so training starts from the model without encoder
ENCODER_CONTEXT = True # True: NNenc also sees the change from the latest survey of the META_CONTEXT_DAYS days before day 0 to day 0,
                       # and how many days before it was taken (zeros if none): the recent trend, not only the state
ENCODER_POINT_STEP = 5 # NNenc reads every 5th profile point (21 of 101, every 25 m), to keep BFGS's matrix small
ENCODER_WIDTH = 16     # two hidden layers of this width
ENCODER_CHANGE_CM = 50 # context change divided by this, so that a typical change is of order 1

# windows: data.npy holds windows every 7 days; each split keeps every STRIDE / 7-th one
TRAIN_STRIDE = 28  # days; 7, 14, 28, ...
VALID_STRIDE = 28  # fixed: the validation loss is computed every 10 epochs, so a small set keeps runs fast
TEST_STRIDE = 7    # fixed: all the test windows, so every run is tested on the same set

# sweep.py sets these: LDNETS_OVERRIDES = JSON of {setting: value}, LDNETS_EXPERIMENT = run name prefix
OVERRIDES = json.loads(os.environ.get("LDNETS_OVERRIDES", "{}"))
for _key, _value in OVERRIDES.items():
    if _key not in globals():
        raise KeyError(f"LDNETS_OVERRIDES: common.py has no setting {_key}")
    globals()[_key] = _value
EXPERIMENT = os.environ.get("LDNETS_EXPERIMENT", "")

tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

SIGNAL_TABLE = [     # name, switched on, {PERCENTILE: (min, max)}
    ("hmean",    MEAN,          {99: (0.22, 13.72), 99.9: (0.16, 26.07), 100: (0.11, 35.54)}),
    ("htide",    PEAK,          {99: (0.19, 16.87), 99.9: (0.14, 30.90), 100: (0.12, 39.44)}),
    ("hmax",     MAX,           {99: (0.28, 22.18), 99.9: (0.20, 42.44), 100: (0.14, 63.04)}),
    ("tmean",    MEAN,          {99: (5.37, 12.53), 99.9: (4.84, 14.53), 100: (4.62, 15.73)}),
    ("ttide",    PEAK,          {99: (5.00, 13.20), 99.9: (4.20, 14.94), 100: (3.90, 15.90)}),
    ("tmax",     MAX,           {99: (4.70, 13.80), 99.9: (4.00, 15.90), 100: (3.70, 17.60)}),
    ("dirmean",  MEAN,          {99: (0.55,  1.00), 99.9: (0.42,  1.00), 100: (0.33,  1.00)}),
    ("dirtide",  PEAK,          {99: (0.37,  1.00), 99.9: (0.24,  1.00), 100: (0.21,  1.00)}),
    ("dirmax",   MAX,           {99: (0.31,  1.00), 99.9: (0.21,  1.00), 100: (0.21,  1.00)}),
    ("tidemean", MEAN and TIDE, {99: (1.50,  1.98), 99.9: (1.42,  2.15), 100: (1.39,  2.54)}),
    ("tidetide", PEAK and TIDE, {99: (1.80,  2.47), 99.9: (1.68,  2.65), 100: (1.05,  3.04)}),
    ("tidemax",  MAX and TIDE,  {99: (0.86,  2.33), 99.9: (0.70,  2.49), 100: (0.62,  3.04)}),
    ("hema30",   MEMORY,        {99: (0.59,  4.73), 99.9: (0.59,  5.23), 100: (0.59,  5.78)}),
    ("calmdays", MEMORY,        {99: (0.00, 60.00), 99.9: (0.00, 60.00), 100: (0.00, 60.00)}),
]

SIGNAL_NAMES = [name for name, on, _ in SIGNAL_TABLE if on]
SIGNAL_RANGES = {name: ranges[PERCENTILE] for name, on, ranges in SIGNAL_TABLE if on}

OUTPUT_TABLE = [     # name, switched on, {PERCENTILE: (min, max)}
    ("y", True, {99: (-571, 650), 99.9: (-620, 869), 100: (-703, 925)}),
]
OUTPUT_RANGES = {name: ranges[PERCENTILE] for name, on, ranges in OUTPUT_TABLE if on}

problem = {
    "space": {
        "dimension" : 1
    },
    "input_parameters": [
        *[
            {"name": f"PCA_{point}"}
            for point in range(n_PCA)
        ],
        *([
            {"name": "season_sin"},
            {"name": "season_cos"}
        ] if SEASON else [])
    ],
    "input_signals": [{"name": n} for n in SIGNAL_NAMES],
    "output_fields": [
        { "name": "y" }
    ]
}

normalization = {
    'space': { 'min' : [-115], 'max' : [+385]},
    'time': {
        'time_constant' : dt_base
    },
    'input_signals': {n: {'min': lo, 'max': hi} for n, (lo, hi) in SIGNAL_RANGES.items()},
    'input_parameters': {},     # filled by load_datasets
    'output_fields': {n: {'min': lo, 'max': hi} for n, (lo, hi) in OUTPUT_RANGES.items()}
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / 'thesis' / 'data' /'data.npy'

RUN_TAG = ""  # optional tag to distinguish runs with the same settings
season = "-".join(p['name'][len("season_"):] for p in problem['input_parameters'] if p['name'].startswith("season_")) or "none"
RUN_NAME = (f"lat{num_latent_states}_pca{n_PCA}_season-{season}_w{dyn_width}x{rec_width}_lr{learning_rate:g}_dir{weight_direction:g}"
            f"_adam{num_epochs_Adam}_bfgs{num_epochs_BFGS}_seed{SEED}_mean{MEAN}_peak{PEAK}_max{MAX}_tide{TIDE}_percentile{PERCENTILE}"
            f"_profile_meta{INNER_STEPS}x{INNER_SIZE:g}_stride{TRAIN_STRIDE}" + (f"_{RUN_TAG}" if RUN_TAG else ""))
if EXPERIMENT:
    RUN_NAME = f"{EXPERIMENT}_seed{SEED}"     # sweep runs: short name, the full settings are in settings.json
RUN_DIR = REPO_ROOT / 'thesis' / 'model' / RUN_NAME
MODEL_DIR = RUN_DIR / 'trained_model'   
HISTORY_PATH = RUN_DIR / 'training_history.npz'

REQUIRED_KEYS = ("x", "t", "sign", "output", "profile0", "split", "sample_dates")


# TODO: check PCA
pca = {}

def fit_pca(profile, n_components):
    """Principal components of the profiles [windows, points]: mean, components [n, points], % of variance explained."""
    mean = profile.mean(axis=0)
    _, singular, components = np.linalg.svd(profile - mean, full_matrices=False)
    components = components[:n_components]  
    components = components * np.sign(components[np.arange(n_components), np.abs(components).argmax(axis=1)])[:, None]   # fixed sign: same result every run
    return mean, components, 100 * np.sum(singular[:n_components] ** 2) / np.sum(singular ** 2)

SEASON_COLUMNS = {"season_sin": 0, "season_cos": 1} 

def parameters(raw, idx):
    scores = (raw['profile0'][idx] - pca['mean']) @ pca['components'].T
    season = [raw['season'][idx][:, SEASON_COLUMNS[p['name']]] for p in problem['input_parameters'] if p['name'] in SEASON_COLUMNS]
    return np.concatenate([scores, np.stack(season, axis=1)], axis=1) if SEASON else scores

def make_dataset(raw, idx, subsample=0):
    params = parameters(raw, idx)
    dataset = {
        'points': raw['x'][:, None],                                            # [num_points x num_coordinates]
        'times': raw['t'],                                                      # [num_times]
        'inp_parameters': params if params.shape[1] > 0 else None,              # [num_samples x (n_PCA + 2 if use_season)]
        'inp_signals': raw['sign'][idx][..., raw['signal_columns']],            # [num_samples x num_times x num_signals]
        'out_fields': raw['output'][idx][..., None],                            # [num_samples x num_times x num_points x num_fields]
    }
    utils.process_dataset(dataset, problem, normalization)
    dataset['sample_indices'] = idx
    if REC_PROFILE:    # normalized day-0 elevation at x + shift, for each shift (clipped at the profile ends)
        day0 = np.asarray(dataset['out_fields'])[:, 0, :, 0]                          # [windows x points]
        where = np.clip(np.arange(day0.shape[1])[:, None] + np.asarray(REC_PROFILE_SHIFTS)[None], 0, day0.shape[1] - 1)
        dataset['day0_features'] = tf.constant(day0[:, where], tf.float64)             # [windows x points x shifts]
    if META_CONTEXT:
        if 'context_output' not in raw:
            raise KeyError("data.npy has no context: run parse.py again")
        if META_CONTEXT_DAYS > raw['context_output'].shape[1]:
            raise ValueError(f"META_CONTEXT_DAYS = {META_CONTEXT_DAYS} but data.npy holds {raw['context_output'].shape[1]} context days: raise CONTEXT_DAYS in parse.py")
        last = slice(raw['context_output'].shape[1] - META_CONTEXT_DAYS, None)       # the days right before day 0
        norm = utils.analyze_normalization(problem, normalization)
        ctx_signals = utils.normalize_forw(raw['context_sign'][idx][:, last][..., raw['signal_columns']], norm['inp_signals_min'], norm['inp_signals_max'], axis=2)
        ctx_out = utils.normalize_forw(raw['context_output'][idx][:, last][..., None], norm['out_fields_min'], norm['out_fields_max'], axis=3)
        sub = np.arange(0, dataset['num_points'], META_POINT_STEP)
        day0 = np.asarray(dataset['out_fields'])[:, 0]                                    # [windows x points x 1]
        view = {'num_samples': dataset['num_samples'], 'num_points': len(sub),
                'points_full': np.asarray(dataset['points_full'])[:, :1, sub].repeat(ctx_out.shape[1], axis=1),
                'ctx_change': tf.constant((ctx_out - day0[:, None])[:, :, sub], tf.float64)}   # observed change, context survey - day 0
        if REC_PROFILE:
            view['day0_features'] = tf.gather(dataset['day0_features'], sub, axis=1)
        dataset['ctx_view'] = view
        dataset['ctx_signals'] = tf.constant(ctx_signals, tf.float64)
        dataset['ctx_mask'] = tf.constant(np.asarray(raw['context_real'])[idx][:, last], tf.float64)
    if ENCODER:
        dataset['enc_features'] = encoder_features(raw, idx, dataset)
    real = np.asarray(raw['real'])[idx]
    mask = real & real[:, :1]        
    mask[:, 0] = False
    dataset['mask'] = tf.convert_to_tensor(mask, tf.float64)
    # (window, day) pairs with a real survey: the loss and the test error use only these
    dataset['mask_idx'] = tf.constant(np.argwhere(mask), tf.int32)                  # [num_surveys x 2]
    dataset['target'] = tf.gather_nd(dataset['out_fields'], dataset['mask_idx'])    # [num_surveys x num_points x num_fields]
    if subsample:    # a fixed random subset of profile points for each survey (same every epoch, as BFGS needs)
        rng = np.random.default_rng(SEED)
        point_idx = np.stack([rng.choice(dataset['num_points'], subsample, replace=False) for _ in range(len(dataset['mask_idx']))])
        dataset['point_idx'] = tf.constant(point_idx, tf.int32)                           # [num_surveys x subsample]
        dataset['target'] = tf.gather(dataset['target'], dataset['point_idx'], batch_dims=1)

    # loss weights (all 1 with the default settings)
    rows = np.argwhere(mask)
    x = np.asarray(raw['x'])
    dataset['x_raw'] = x
    point_weight = np.where(x <= UPPER_X, UPPER_WEIGHT, 1.0)
    point_weight = point_weight[np.asarray(dataset['point_idx'])] if subsample else np.broadcast_to(point_weight, (len(rows), len(x)))
    hmax = raw['sign'][idx][:, :, list(raw['sign_names']).index('hmax')]          # daily max H^2 [windows x days]
    stormy = hmax >= STORM_H ** 2
    recent = np.zeros_like(stormy)        # a stormy day in the last STORM_DAYS days (same window)
    for lag in range(STORM_DAYS + 1):
        recent[:, lag:] |= stormy[:, :stormy.shape[1] - lag]
    row_weight = np.where(recent[rows[:, 0], rows[:, 1]], STORM_WEIGHT, 1.0)
    weight = row_weight[:, None] * point_weight
    dataset['loss_weight'] = tf.constant((weight / weight.mean())[..., None], tf.float64)  # [num_surveys x points x 1], mean 1
    dataset['row_weight'] = tf.constant(row_weight / row_weight.mean(), tf.float64)
    dataset['post_storm_share'] = float(np.mean(row_weight > 1)) if STORM_WEIGHT != 1 else float(np.mean(recent[rows[:, 0], rows[:, 1]]))
    if INCR_WEIGHT:    # survey pairs about a week apart (day 0 included), sharing one subset of profile points
        surveys = real & real[:, :1]
        pairs = []
        for lo, hi in (INCR_LAG if np.ndim(INCR_LAG) == 2 else [INCR_LAG]):
            for w in range(surveys.shape[0]):
                days = np.flatnonzero(surveys[w])
                for d in days[days >= lo]:
                    earlier = days[(days >= d - hi) & (days <= d - lo)]
                    if len(earlier):
                        pairs.append((w, earlier[-1], d))
        pairs = np.array(pairs, dtype=np.int32)
        dataset['incr_a'] = tf.constant(pairs[:, [0, 1]], tf.int32)
        dataset['incr_b'] = tf.constant(pairs[:, [0, 2]], tf.int32)
        n_points = subsample or dataset['num_points']
        rng = np.random.default_rng(SEED + 1)
        incr_points = np.stack([rng.choice(dataset['num_points'], n_points, replace=False) for _ in range(len(pairs))])
        dataset['incr_points'] = tf.constant(incr_points, tf.int32)
        change = tf.gather_nd(dataset['out_fields'], dataset['incr_b']) - tf.gather_nd(dataset['out_fields'], dataset['incr_a'])
        dataset['incr_target'] = tf.gather(change, dataset['incr_points'], batch_dims=1)   # [pairs x points x fields]
    if VOLUME_WEIGHT:
        region = np.flatnonzero(x <= VOLUME_X)
        dataset['volume_points'] = tf.constant(np.tile(region, (len(rows), 1)), tf.int32)
        observed = raw['output'][idx][rows[:, 0], rows[:, 1]][:, region]          # cm
        dataset['target_volume'] = tf.constant(volume_above_zero(observed, x[region]), tf.float64)
    return dataset


def encoder_features(raw, idx, dataset):
    """Input of NNenc [windows x features]: the normalized day-0 profile at every ENCODER_POINT_STEP-th point and, with
    ENCODER_CONTEXT, the change from the latest context survey to day 0 at the same points (/ ENCODER_CHANGE_CM), its age
    (days before day 0 / META_CONTEXT_DAYS) and whether there is one."""
    points = np.arange(0, dataset['num_points'], ENCODER_POINT_STEP)
    features = [np.asarray(dataset['out_fields'])[:, 0, points, 0]]
    if ENCODER_CONTEXT:
        if 'context_output' not in raw:
            raise KeyError("data.npy has no context: run parse.py again, or set ENCODER_CONTEXT = False")
        days = raw['context_output'].shape[1]
        if META_CONTEXT_DAYS > days:
            raise ValueError(f"META_CONTEXT_DAYS = {META_CONTEXT_DAYS} but data.npy holds {days} context days")
        last = slice(days - META_CONTEXT_DAYS, None)
        context = np.asarray(raw['context_output'])[idx][:, last][:, :, points]           # cm [windows x days x points]
        has = np.asarray(raw['context_real'])[idx][:, last].astype(bool)               # [windows x days], last = day -1
        day0 = np.asarray(raw['output'])[idx][:, 0][:, points]                          # cm
        change, age, found = np.zeros_like(day0, dtype=float), np.zeros(len(idx)), np.zeros(len(idx))
        for w in range(len(idx)):
            surveys = np.flatnonzero(has[w])
            if len(surveys):
                d = surveys[-1]
                change[w] = (day0[w] - context[w, d]) / ENCODER_CHANGE_CM
                age[w], found[w] = (META_CONTEXT_DAYS - d) / META_CONTEXT_DAYS, 1.0
        features += [change, age[:, None], found[:, None]]
    return tf.constant(np.concatenate(features, axis=1), tf.float64)


def volume_above_zero(profile_cm, x):
    """Sand above y = 0 (m3/m) over the points x: differentiable (relu), works on numpy and tensors."""
    dx = float(x[1] - x[0])
    if isinstance(profile_cm, np.ndarray):
        return np.sum(np.maximum(profile_cm, 0), axis=-1) / 100 * dx
    return tf.reduce_sum(tf.nn.relu(profile_cm), axis=-1) / 100 * dx

CHANGE_STATS = {}      # TARGET != 'profile': mean, monthly means and 95th percentile of the training targets (evaluate.py)


def absolute_change(raw, since):
    """[windows x days] mean |y(day) - y(earlier survey)| (cm), and where it is defined (a survey on the day and, for
    'week', one 7-10 days earlier in the same window; for 'day0', day 0)."""
    out, real = np.asarray(raw['output']), np.asarray(raw['real']).astype(bool)
    target, has = np.zeros(real.shape), np.zeros(real.shape, bool)
    for w in range(real.shape[0]):
        days = np.flatnonzero(real[w])
        for d in days[days >= 1]:
            if since == 'day0':
                earlier = [0] if real[w, 0] else []
            else:
                earlier = days[(days >= d - 10) & (days <= d - 7)]
            if len(earlier):
                target[w, d] = np.mean(np.abs(out[w, d] - out[w, earlier[-1]]))
                has[w, d] = True
    return target, has


def use_change_target(raw, train_idx):
    """TARGET = abs_change_*: replaces the profiles in raw by the target, one point per day, and sets its normalization."""
    if TARGET not in ('abs_change_week', 'abs_change_day0'):
        raise ValueError(f"TARGET must be 'profile', 'abs_change_week' or 'abs_change_day0', got {TARGET}")
    on = [n for n, v in (('RESIDUAL', RESIDUAL), ('REC_PROFILE', REC_PROFILE), ('META_CONTEXT', META_CONTEXT), ('ENCODER', ENCODER), ('INCR_WEIGHT', INCR_WEIGHT),
                         ('VOLUME_WEIGHT', VOLUME_WEIGHT), ('POINTS_SUBSAMPLE', POINTS_SUBSAMPLE)) if v]
    if on:
        raise ValueError(f"TARGET = {TARGET} predicts one number per survey, not a profile: switch off {on}")
    target, has = absolute_change(raw, TARGET.rsplit('_', 1)[1])
    day0 = np.asarray(raw['real'])[:, :1].astype(bool) & (np.arange(has.shape[1]) == 0)
    raw['output'], raw['real'], raw['x'] = target[..., None], has | day0, np.array([0.0])
    first = np.datetime64(START_DATE, 'D') + (np.asarray(raw['sample_dates']) // 24).astype('timedelta64[D]')
    w, d = np.nonzero(has[train_idx])
    values = target[train_idx][w, d]
    month = (first[train_idx][w] + d.astype('timedelta64[D]')).astype('datetime64[M]').astype(int) % 12
    CHANGE_STATS.update(mean=float(values.mean()), p95=float(np.percentile(values, 95)),
                        month=[float(values[month == m].mean()) if np.any(month == m) else float(values.mean()) for m in range(12)])
    normalization['output_fields']['y'] = {'min': 0.0, 'max': float(values.max())}
    print(f"target {TARGET}: {has.sum()} survey days with a value; training mean {values.mean():.1f} cm, "
          f"95th percentile {CHANGE_STATS['p95']:.1f} cm, max {values.max():.1f} cm")


def load_datasets():
    raw = np.load(DATA_PATH, allow_pickle=True)[()]
    missing = [key for key in REQUIRED_KEYS + ("grid_index", "base_stride") if key not in raw]
    if missing:
        raise KeyError(f"{DATA_PATH} has no {missing}: run parse.py again")
    saved = list(raw['sign_names'])
    expected = [s['name'] for s in problem['input_signals']]
    if not set(expected) <= set(saved):
        raise ValueError(f"data.npy has the signals {saved} but common.py expects {expected}: run parse.py again")
    raw['signal_columns'] = [saved.index(name) for name in expected]

    indices = []
    for k, stride in zip((0, 1, 2), (TRAIN_STRIDE, VALID_STRIDE, TEST_STRIDE)):
        if stride % raw['base_stride']:
            raise ValueError(f"strides must be multiples of {raw['base_stride']} days (the stride of data.npy), got {stride}")
        keep = (np.asarray(raw["split"]) == k) & (raw["grid_index"] % (stride // raw['base_stride']) == 0)
        indices.append(np.flatnonzero(keep))
    if min(len(i) for i in indices) == 0:
        raise ValueError(f"empty split (train {len(indices[0])}, valid {len(indices[1])}, test {len(indices[2])}): check the thresholds and the year blocks in parse.py")
    if n_PCA > min(len(indices[0]), raw["profile0"].shape[1]):
        raise ValueError(f"n_PCA = {n_PCA} is more than the training windows or the profile points")

    mean, components, explained = fit_pca(raw["profile0"][indices[0]], n_PCA)
    pca.update(mean=mean, components=components)
    train_scores = (raw["profile0"][indices[0]] - mean) @ components.T
    low, high = train_scores.min(axis=0), train_scores.max(axis=0)
    high = np.maximum(high, low + 1e-6)
    normalization['input_parameters'] = {f"PCA_{i}": {'min': float(l), 'max': float(h)} for i, (l, h) in enumerate(zip(low, high))}
    if SEASON:
        normalization['input_parameters'].update(season_sin={'min': -1.0, 'max': 1.0}, season_cos={'min': -1.0, 'max': 1.0})
    print(f"PCA of the day-0 profile: {n_PCA} components, {explained:.0f}% of the variance of the training profiles")

    if TARGET != 'profile':
        use_change_target(raw, indices[0])

    datasets = []
    for name, idx in zip(("train", "valid", "test"), indices):
        datasets.append(make_dataset(raw, idx, POINTS_SUBSAMPLE if name == "train" else 0))
        print(f"{name:5s}: {len(idx)} windows")
    return tuple(datasets)

class LDNetModel:
    def __init__(
        self,
        problem,
        normalization,
        num_latent_states,
        dt,
        dt_base,
        reconstruction_batch_size=4,
    ):
        self.problem = problem
        self.normalization = normalization
        self.num_latent_states = num_latent_states
        self.dt = dt
        self.dt_base = dt_base
        self.reconstruction_batch_size = reconstruction_batch_size

        self.context_params = CONTEXT_PARAMS if (RESIDUAL and META_CONTEXT) else 0
        self.log_inner_size = tf.Variable(np.full(self.context_params, np.log(INNER_SIZE)), dtype=tf.float64, name='log_inner_size') \
            if self.context_params and INNER_LEARN_SIZE else None
        input_shape_dyn = (num_latent_states + len(problem['input_parameters']) + len(problem['input_signals']) + self.context_params,)
        self.NNdyn = tf.keras.Sequential([
            tf.keras.Input(shape=input_shape_dyn),
            tf.keras.layers.Dense(dyn_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(dyn_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(num_latent_states)
        ])

        self.rec_signals = len(problem['input_signals']) if REC_SIGNALS else 0
        self.rec_profile = len(REC_PROFILE_SHIFTS) if REC_PROFILE else 0
        input_shape_rec = (None, None, num_latent_states + self.rec_signals + self.rec_profile + problem['space']['dimension'])
        self.NNrec = tf.keras.Sequential([
            tf.keras.Input(shape=input_shape_rec),
            tf.keras.layers.Dense(rec_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(rec_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(rec_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(rec_width, activation=tf.nn.tanh),
            tf.keras.layers.Dense(len(problem['output_fields']))
        ])

        self.NNenc = None      # built last: NNdyn and NNrec start from the same weights as without an encoder (same seed)
        if ENCODER:
            n_points = len(range(0, 101, ENCODER_POINT_STEP))      # the profile has 101 points (-115 to 385 m)
            self.NNenc = tf.keras.Sequential([
                tf.keras.Input(shape=(n_points * (2 if ENCODER_CONTEXT else 1) + (2 if ENCODER_CONTEXT else 0),)),
                tf.keras.layers.Dense(ENCODER_WIDTH, activation=tf.nn.tanh),
                tf.keras.layers.Dense(ENCODER_WIDTH, activation=tf.nn.tanh),
                tf.keras.layers.Dense(num_latent_states, kernel_initializer='zeros', bias_initializer='zeros'),
            ])
 
    def summary(self):
        self.NNdyn.summary()
        self.NNrec.summary()
        if self.NNenc is not None:
            self.NNenc.summary()
 
    @property
    def trainable_variables(self):
        return self.NNdyn.variables + self.NNrec.variables + ([self.log_inner_size] if self.log_inner_size is not None else []) \
            + (self.NNenc.variables if self.NNenc is not None else [])

    def start_state(self, dataset):
        """First state of the dynamics: NNenc of the observed profile (ENCODER), else zero. It is the state at day 0, or with
        META_CONTEXT at day -META_CONTEXT_DAYS, where the context run (and the inner loop, if any) starts."""
        if self.NNenc is not None:
            return self.NNenc(dataset['enc_features'])
        return tf.zeros((dataset['num_samples'], self.num_latent_states), dtype=tf.float64)

    def inner_size(self):
        """Step size of the inner loop: INNER_SIZE, or one learned size per context parameter (INNER_LEARN_SIZE)."""
        return tf.exp(self.log_inner_size) if self.log_inner_size is not None else INNER_SIZE

    def dyn_input(self, state, dataset, signals, params=None):
        """Input of NNdyn: latent state, parameters, the day's signals and, with CONTEXT_PARAMS, the context parameters."""
        return tf.concat([state, dataset['inp_parameters'], signals] + ([params] if self.context_params else []), axis=-1)

    def zero_params(self, dataset):
        return tf.zeros((dataset['num_samples'], self.context_params), dtype=tf.float64) if self.context_params else None

    def context_states(self, dataset, start, params=None):
        """Run the dynamics through the context days from `start` (the state at day -CONTEXT_DAYS).
        Returns the states at days -C .. -1 [windows x C x states] and the state at day 0."""
        dt_ref = self.normalization['time']['time_constant']
        if params is None:
            params = self.zero_params(dataset)
        state, history = start, []
        for i in range(dataset['ctx_signals'].shape[1]):
            history.append(state)
            state = state + self.dt / dt_ref * self.NNdyn(self.dyn_input(state, dataset, dataset['ctx_signals'][:, i, :], params))
        return tf.stack(history, axis=1), state

    def context_error(self, dataset, start, params=None):
        """Per window: mean squared error of the predicted vs observed change between each context survey and day 0."""
        view = dataset['ctx_view']
        history, state0 = self.context_states(dataset, start, params)
        signals = dataset['ctx_signals']
        change = self.reconstruct_output(view, history, signals, _offset=True) \
            - self.reconstruct_output(view, tf.broadcast_to(state0[:, None], history.shape), signals, _offset=True)
        squared = tf.reduce_mean(tf.square(change - view['ctx_change']), axis=(2, 3)) * dataset['ctx_mask']   # [windows x C]
        return tf.reduce_sum(squared, axis=1) / tf.maximum(tf.reduce_sum(dataset['ctx_mask'], axis=1), 1.0)

    def initial_conditions(self, dataset):
        """State at day 0 and the context parameters of each window (None without CONTEXT_PARAMS)."""
        if self.context_params:
            start = self.start_state(dataset)
            params = self.zero_params(dataset)
            for _ in range(INNER_STEPS):
                with tf.GradientTape() as tape:
                    tape.watch(params)
                    total = tf.reduce_sum(self.context_error(dataset, start, params))
                params = params - self.inner_size() * tape.gradient(total, params)
            return self.context_states(dataset, start, params)[1], params
        return self.initial_state(dataset), None

    def initial_state(self, dataset):
        if RESIDUAL and META_CONTEXT:
            start = self.start_state(dataset)
            for _ in range(INNER_STEPS):
                with tf.GradientTape() as tape:
                    tape.watch(start)
                    total = tf.reduce_sum(self.context_error(dataset, start))
                start = start - INNER_SIZE * tape.gradient(total, start)
            return self.context_states(dataset, start)[1]
        if RESIDUAL:
            return self.start_state(dataset)
        observed = dataset['out_fields'][:, 0, :, :]
        signals_0 = dataset['inp_signals'][:, 0, :]
        state = self.start_state(dataset)
        for _ in range(INNER_STEPS):
            with tf.GradientTape() as tape:
                tape.watch(state)
                error = tf.reduce_mean(tf.square(self.reconstruct_output(dataset, state[:, None, :], signals_0[:, None, :])[:, 0] - observed), axis=(1, 2))
                total = tf.reduce_sum(error)
            state = state - INNER_SIZE * tape.gradient(total, state)
        return state
 
    def inner_trace(self, dataset, steps=None, size=None):
        """Diagnostic of the context fit (RESIDUAL + META_CONTEXT), run eagerly outside training. Returns the mean context
        error (normalized units, windows with at least one context survey) before each of the `steps` inner steps and
        after the last [steps + 1], and the mean norm of the per-window gradient at the first step.
        steps, size: default INNER_STEPS, INNER_SIZE. With CONTEXT_PARAMS the steps fit the context parameters."""
        if not (RESIDUAL and META_CONTEXT):
            raise ValueError('inner_trace needs RESIDUAL and META_CONTEXT')
        steps = INNER_STEPS if steps is None else steps
        size = (self.inner_size() if self.context_params else INNER_SIZE) if size is None else size
        has = tf.reduce_sum(dataset['ctx_mask'], axis=1) > 0
        start = self.start_state(dataset)
        params = self.zero_params(dataset)
        errors, grad_norm = [], None
        for k in range(steps + 1):
            fitted = params if self.context_params else start
            with tf.GradientTape() as tape:
                tape.watch(fitted)
                error = self.context_error(dataset, start, params) if self.context_params else self.context_error(dataset, fitted)
                total = tf.reduce_sum(error)
            errors.append(float(tf.reduce_mean(tf.boolean_mask(error, has))))
            if k == steps and grad_norm is not None:
                break
            grad = tape.gradient(total, fitted)
            if grad_norm is None:
                grad_norm = float(tf.reduce_mean(tf.norm(tf.boolean_mask(grad, has), axis=1)))
            if k == steps:
                break
            if self.context_params:
                params = params - size * grad
            else:
                start = start - size * grad
        return np.array(errors), grad_norm

    def evolve_dynamics(self, dataset):
        state, params = self.initial_conditions(dataset)
        state_history = tf.TensorArray(tf.float64, size=dataset['num_times'])
        state_history = state_history.write(0, state)
        dt_ref = self.normalization['time']['time_constant']
 
        for i in tf.range(dataset['num_times'] - 1):
            state = state + self.dt / dt_ref * self.NNdyn(self.dyn_input(state, dataset, dataset['inp_signals'][:, i, :], params))
            state_history = state_history.write(i + 1, state)
 
        return tf.transpose(state_history.stack(), perm=(1, 0, 2))
 
    def reconstruct_output(self, dataset, states, signals=None, _offset=False):
        if RESIDUAL and not _offset:
            change = self.reconstruct_output(dataset, states, signals, _offset=True) \
                - self.reconstruct_output(dataset, tf.broadcast_to(states[:, :1], states.shape), signals, _offset=True)
            return dataset['out_fields'][:, 0][:, None] + change
        if signals is None:
            signals = dataset['inp_signals']
        num_times = states.shape[1]
        batch_size = self.reconstruction_batch_size if num_times > 1 else dataset['num_samples']    # one time step is small: no need to split
        outputs = []
        # split as it was running out of memory
        for start in range(0, dataset['num_samples'], batch_size):
            stop = min(start + batch_size, dataset['num_samples'])
            states_batch = states[start:stop]
            signals_batch = signals[start:stop]
            points_batch = dataset['points_full'][start:stop, :num_times]

            states_expanded = tf.broadcast_to(
                tf.expand_dims(states_batch, axis=2),
                [stop - start, num_times, dataset['num_points'], self.num_latent_states],
            )
            inp_signals_expanded = tf.broadcast_to(
                tf.expand_dims(signals_batch, axis=2),
                [stop - start, num_times, dataset['num_points'], len(self.problem['input_signals'])],
            )
            profile_expanded = []
            if self.rec_profile:
                profile_expanded = [tf.broadcast_to(
                    dataset['day0_features'][start:stop][:, None],
                    [stop - start, num_times, dataset['num_points'], self.rec_profile])]
            outputs.append(self.NNrec(tf.concat([
                states_expanded,
                *([inp_signals_expanded] if self.rec_signals else []),
                *profile_expanded,
                points_batch,
            ], axis=3)))

        output = tf.concat(outputs, axis=0)
        return output
    
    def reconstruct_at(self, dataset, states, idx, point_idx=None, chunk=448):
        if not RESIDUAL:
            return self._reconstruct_at(dataset, states, idx, point_idx, chunk)
        day0 = tf.gather(dataset['out_fields'][:, 0], idx[:, 0])                           # [M x points x fields]
        if point_idx is not None:
            day0 = tf.gather(day0, point_idx, batch_dims=1)
        if self.rec_signals or self.rec_profile or META_CONTEXT or ENCODER:   # the offset depends on the row: one more evaluation per row
            offset = self._reconstruct_at(dataset, tf.broadcast_to(states[:, :1], states.shape), idx, point_idx, chunk)
        else:                     # NNrec(0, x) is the same for every row: evaluate it once
            points = tf.convert_to_tensor(dataset['points_full'][0, 0], tf.float64)
            zeros = tf.zeros([points.shape[0], self.num_latent_states], tf.float64)
            offset = self.NNrec(tf.concat([zeros, points], axis=-1)[None, None])[0, 0]    # [points x fields]
            offset = tf.gather(offset, point_idx) if point_idx is not None else offset[None]
        return day0 + self._reconstruct_at(dataset, states, idx, point_idx, chunk) - offset

    def _reconstruct_at(self, dataset, states, idx, point_idx=None, chunk=448):
        """Output only at the (window, day) pairs idx [M x 2]: [M x num_points x num_fields].
        Skips the days without a survey, which the loss ignores. chunk = rows per call (448 = 4 windows x 112 days, as before).
        point_idx [M x K]: only these profile points for each row (point subsampling); None = all points."""
        rows = [tf.gather_nd(states, idx)] + ([tf.gather_nd(dataset['inp_signals'], idx)] if self.rec_signals else [])
        rows = tf.concat(rows, axis=-1)                                                                       # [M x (states + signals)]
        points = tf.convert_to_tensor(dataset['points_full'][0, 0], tf.float64)                              # [num_points x dim]
        if point_idx is not None:
            points = tf.gather(points, point_idx)                                                            # [M x K x dim]
        profile = None
        if self.rec_profile:
            profile = tf.gather(dataset['day0_features'], idx[:, 0])                                         # [M x num_points x F]
            if point_idx is not None:
                profile = tf.gather(profile, point_idx, batch_dims=1)                                       # [M x K x F]
        num_rows = idx.shape[0]
        outputs = []
        for start in range(0, num_rows, chunk):
            block = rows[start:start + chunk]
            n = block.shape[0]
            block_points = points[start:start + chunk] if point_idx is not None else tf.broadcast_to(points[None], [n, *points.shape])
            inputs = tf.concat([
                tf.broadcast_to(block[:, None, :], [n, block_points.shape[1], block.shape[-1]]),
                *([profile[start:start + chunk]] if profile is not None else []),
                block_points,
            ], axis=-1)
            outputs.append(self.NNrec(inputs[None])[0])     # NNrec takes [batch x times x points x features]
        return tf.concat(outputs, axis=0)

    def predict_surveys(self, dataset):
        """Prediction at the real survey days only, aligned with dataset['target']."""
        return self.reconstruct_at(dataset, self.evolve_dynamics(dataset), dataset['mask_idx'], dataset.get('point_idx'))

    def __call__(self, dataset):
        states = self.evolve_dynamics(dataset)
        return self.reconstruct_output(dataset, states)
    
    # TODO: check save
 
    def save(self, model_dir=None):
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        # Keras 3 native format requires the .keras extension.
        self.NNdyn.save(str(model_dir / 'NNdyn.keras'))
        self.NNrec.save(str(model_dir / 'NNrec.keras'))
        if self.log_inner_size is not None:
            np.save(model_dir / 'inner_size.npy', np.exp(self.log_inner_size.numpy()))
        if self.NNenc is not None:
            self.NNenc.save(str(model_dir / 'NNenc.keras'))
 
    @classmethod
    def load(
        cls,
        problem,
        normalization,
        num_latent_states,
        dt,
        dt_base,
        model_dir=None,
        reconstruction_batch_size=4,
    ):
        model_dir = Path(model_dir)
        model = cls(
            problem,
            normalization,
            num_latent_states,
            dt,
            dt_base,
            reconstruction_batch_size,
        )
        model.NNdyn = tf.keras.models.load_model(str(model_dir / 'NNdyn.keras'))
        model.NNrec = tf.keras.models.load_model(str(model_dir / 'NNrec.keras'))
        if model.log_inner_size is not None and (model_dir / 'inner_size.npy').exists():
            model.log_inner_size.assign(np.log(np.load(model_dir / 'inner_size.npy')))
        if model.NNenc is not None:
            model.NNenc = tf.keras.models.load_model(str(model_dir / 'NNenc.keras'))
        return model

epsilon = 1e-4     

def get_direction(velocity):
    return tf.math.divide(velocity, (epsilon + tf.expand_dims(tf.norm(velocity, axis=-1), axis=-1)))
 
def weights_reg(network):
    """Mean squared kernel weight, averaged over the layers (as in TestCase_3/4)."""
    layers = [layer for layer in network.layers if hasattr(layer, 'kernel')]
    return sum(tf.reduce_mean(tf.square(layer.kernel)) for layer in layers) / len(layers)

def make_loss_fn(model, dataset, regularize=False):
    """MSE on the real surveys only (days 1 to 111 of each window; the interpolated days are left out).
    regularize: add the ALPHA_REG weight penalty (training loss only, so validation stays a pure error)."""
    target = dataset['target']
    target_direction = get_direction(target)
    weight = dataset['loss_weight']
    lo, hi = OUTPUT_RANGES['y']
    def loss_fn():
        states = model.evolve_dynamics(dataset)
        prediction = model.reconstruct_at(dataset, states, dataset['mask_idx'], dataset.get('point_idx'))
        loss = tf.reduce_mean(weight * tf.square(prediction - target))
        if VOLUME_WEIGHT:
            profile = model.reconstruct_at(dataset, states, dataset['mask_idx'], dataset['volume_points'])[..., 0]
            profile_cm = lo + (profile + 1) / 2 * (hi - lo)
            volume = volume_above_zero(profile_cm, dataset['x_raw'])
            loss += VOLUME_WEIGHT * tf.reduce_mean(dataset['row_weight'] * tf.square((volume - dataset['target_volume']) / VOLUME_SCALE))
        if INCR_WEIGHT:
            before = model.reconstruct_at(dataset, states, dataset['incr_a'], dataset['incr_points'])
            after = model.reconstruct_at(dataset, states, dataset['incr_b'], dataset['incr_points'])
            loss += INCR_WEIGHT * tf.reduce_mean(tf.square(after - before - dataset['incr_target']))
        if weight_direction:
            loss += weight_direction * tf.reduce_mean(tf.square(get_direction(prediction) - target_direction))
        if regularize and ALPHA_REG:
            loss += ALPHA_REG * (weights_reg(model.NNdyn) + weights_reg(model.NNrec))
        return loss
    return loss_fn
