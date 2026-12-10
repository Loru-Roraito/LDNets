"""
Compare seed ensembles on the test set with confidence intervals, and try ensembles that mix configurations.

    python thesis/compare.py pu5_tau7d_incr10 rec_w3_d28                  # rec_w3_d28 against pu5_tau7d_incr10
    python thesis/compare.py pu5_tau7d_incr10 rec_w3_d28 ctx_nofit --mix  # also the mean of the three
    python thesis/compare.py pu5_tau7d_incr10@42+43+44 pu5_tau7d_incr10@45+46+47
    python thesis/compare.py a,b,c,d a_enc,b_enc,c_enc,d_enc            # a comma joins ensembles into their mean

Each name is an ensemble saved by ensemble.py (thesis/model/<name>_ens/test_prediction.npz, or name@seeds for one
made with --seeds): run ensemble.py first. Nothing is retrained or written to results.csv.

1. Scores of each ensemble, with evaluate.py's measures; with --mix also of the mean of all the listed ensembles
   (each with equal weight, whatever its number of seeds).
2. Differences from the first ensemble, with 90% intervals from a block bootstrap. Test windows overlap (one every
   7 days, 112 days long), so they are resampled in blocks of 16 consecutive windows (112 days, about a season),
   2000 times. 'better' = share of the resamples in which the ensemble beats the first one; * = the interval
   excludes 0. With about 10 blocks the intervals are wide: only a large difference, consistent across seasons, shows.
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('names', nargs='+', help='ensembles (experiment names, or name@seeds; a,b = the mean of a and b); the first is the reference')
parser.add_argument('--mix', action='store_true', help='also score the mean of all the listed ensembles')
parser.add_argument('--block', type=int, default=16, help='consecutive test windows per bootstrap block (default 16)')
parser.add_argument('--resamples', type=int, default=2000)
args = parser.parse_args()

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))
import ensemble


def prediction_path(name):
    experiment, _, seeds = name.partition('@')
    return experiment, THESIS / 'model' / f'{experiment}_ens' / (f'test_prediction_{seeds}.npz' if seeds else 'test_prediction.npz')


parts = {name: name.split(',') for name in args.names}       # a,b,c: the mean of the ensembles a, b and c
for part in [p for name in args.names for p in parts[name]]:
    if not prediction_path(part)[1].exists():
        sys.exit(f'{prediction_path(part)[1]} not found: run  python thesis/ensemble.py {part.replace("@", " --seeds ").replace("+", " ")}')
_, settings = ensemble.find_members(prediction_path(parts[args.names[0]][0])[0])
ensemble.use_settings(settings)

import numpy as np
import tensorflow as tf
import common
import evaluate
from network import utils

_, _, test = common.load_datasets()
samples = np.asarray(test['sample_indices'])


class SavedPrediction:
    """A saved ensemble prediction [windows x days x points x fields] with the methods evaluate.metrics calls."""

    def __init__(self, prediction):
        self.prediction = tf.constant(prediction, tf.float64)

    def __call__(self, dataset):
        return self.prediction

    def evolve_dynamics(self, dataset):
        return None

    def reconstruct_at(self, dataset, states, idx, point_idx=None):
        rows = tf.gather_nd(self.prediction, idx)
        return rows if point_idx is None else tf.gather(rows, point_idx, batch_dims=1)

    def predict_surveys(self, dataset):
        return self.reconstruct_at(dataset, None, dataset['mask_idx'], dataset.get('point_idx'))


entries = {}
for name in args.names:
    members = []
    for part in parts[name]:
        path = prediction_path(part)[1]
        saved = np.load(path)
        if not np.array_equal(saved['sample_indices'], samples):
            sys.exit(f'{path} was made on other test windows: run ensemble.py again')
        members.append(saved['prediction'].astype(np.float64))
        print(f'{part}: seeds {saved["seeds"]}')
    entries[name] = np.mean(members, axis=0)
if args.mix and len(entries) > 1:
    entries['mix (' + ' + '.join(args.names) + ')'] = np.mean(list(entries.values()), axis=0)

# 1. scores
columns = ['skill', 'skill_storm', 'rmse', 'rmse_d1_28', 'rmse_d85_111', 'rmse_volume', 'storm_skill_volume',
           'storm_ratio_volume', 'storm_corr_volume', 'incr7_skill', 'incr7_corr_volume']
width = max(len(n) for n in entries) + 2
print(f'\n1. test scores\n{"":{width}s}' + ''.join(f'{c:>19s}' for c in columns))
for name, prediction in entries.items():
    result = evaluate.metrics(SavedPrediction(prediction), test)
    print(f'{name:{width}s}' + ''.join(f'{result.get(c, float("nan")):19.3f}' for c in columns), flush=True)

# 2. block bootstrap of the differences from the first ensemble
norm = utils.analyze_normalization(common.problem, common.normalization)
back = lambda v: utils.normalize_back(np.asarray(v), norm['out_fields_min'], norm['out_fields_max'], axis=len(v.shape) - 1)[..., 0]
idx = np.asarray(test['mask_idx'])
window, day = idx[:, 0], idx[:, 1]
target = back(test['target'])
persistence = back(np.asarray(test['out_fields'])[:, 0])[window] - target

raw = np.load(common.DATA_PATH, allow_pickle=True)[()]
names = [s['name'] for s in common.problem['input_signals']]
h_name = 'hmax' if 'hmax' in names else next(n for n in names if n.startswith('h'))
storm_level = raw['sign'][samples][:, :, list(raw['sign_names']).index(h_name)].max(axis=1)
subsets = {'skill': np.ones(len(idx), bool), 'skill_storm': (storm_level >= np.percentile(storm_level, 75))[window],
           'rmse_d1_28': (day >= 1) & (day <= 28), 'rmse_d85_111': (day >= 85) & (day <= 111)}

order = np.argsort(np.asarray(raw['sample_dates'])[samples], kind='stable')
block_of_window = np.empty(len(samples), int)
block_of_window[order] = np.arange(len(samples)) // args.block
block = block_of_window[window]
n_blocks = block.max() + 1


def block_sums(values, rows):
    return np.bincount(block[rows], weights=values[rows], minlength=n_blocks)


sums = {}                                                      # name -> subset -> per-block sum of squared errors
for name, prediction in entries.items():
    error2 = np.sum((back(prediction[window, day]) - target) ** 2, axis=1)
    sums[name] = {s: block_sums(error2, rows) for s, rows in subsets.items()}
pers2 = np.sum(persistence ** 2, axis=1)
pers = {s: block_sums(pers2, rows) for s, rows in subsets.items()}
count = {s: block_sums(np.full(len(idx), target.shape[1], float), rows) for s, rows in subsets.items()}

rng = np.random.default_rng(0)
weights = np.stack([np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks) for _ in range(args.resamples)])


def statistic(name, subset, w):
    if subset.startswith('skill'):
        return 1 - (w @ sums[name][subset]) / (w @ pers[subset])
    return np.sqrt((w @ sums[name][subset]) / (w @ count[subset]))


reference = args.names[0]
full = np.ones(n_blocks)
print(f'\n2. difference from {reference}, 90% interval over {args.resamples} block resamples '
      f'({n_blocks} blocks of {args.block} windows); better = share of resamples where it beats {reference}')
print(f'{"":{width}s}' + ''.join(f'{s:>34s}' for s in subsets))
for name in list(entries)[1:]:
    cells = []
    for s in subsets:
        diff = statistic(name, s, full) - statistic(reference, s, full)
        with np.errstate(invalid='ignore', divide='ignore'):
            boot = statistic(name, s, weights) - statistic(reference, s, weights)
        boot = boot[np.isfinite(boot)]                     # resamples without any storm window give no storm skill
        low, high = np.percentile(boot, [5, 95])
        better = np.mean(boot > 0) if s.startswith('skill') else np.mean(boot < 0)
        mark = '*' if low > 0 or high < 0 else ' '
        cells.append(f'{diff:+8.3f} [{low:+.3f}, {high:+.3f}]{mark}{better:5.0%}')
    print(f'{name:{width}s}' + ''.join(f'{c:>34s}' for c in cells))
print('skill: higher is better; rmse (cm): lower is better')
