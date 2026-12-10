"""
Seed ensemble: average the predictions of all seeds of one experiment and score the average like a single run.

    python thesis/ensemble.py pu5_tau7d_incr10          # every thesis/model/pu5_tau7d_incr10_seed<n>/ run
    python thesis/ensemble.py ctx_nofit --seeds 42 43   # only these seeds

The members are sweep.py runs that differ only in their seed, so they share the data, the normalization and the
inputs; their predicted profiles are averaged day by day and point by point. The average is scored with
evaluate.py's measures and one row is appended to thesis/model/results.csv, with run and experiment
"<experiment>_ens": sweep.py --summary lists it next to the single runs (seeds column 1: one ensemble).
A later call replaces it in the summary (the latest row counts).

Extra columns, from the spread between the members on the test surveys:
  ens_members       number of members
  ens_spread        RMS over surveys and points of the standard deviation between the members (cm)
  ens_spread_ratio  ens_spread / rmse: near 1 if the spread is a fair guide to the error, < 1 = overconfident
  ens_coverage      share of observed points between the lowest and the highest member; for n members that are
                    as uncertain as the error, about (n - 1) / (n + 1) (50% for 3)

The averaged prediction of every test day is saved in thesis/model/<experiment>_ens/test_prediction.npz
(test_prediction_45+46+47.npz with --seeds), for compare.py.

<experiment>_last and <experiment>_best (when no experiment of that name exists) are the same runs with the weights
of the last epoch or of the best validation epoch (trained_model_last/, trained_model_best/; train.py saves both
since the best-and-last patch). compare.py, storm_test.py, view_ensemble.py and final_figures.py take these names too:

    python thesis/ensemble.py pu5_tau7d_incr10_enc_last

storm_test.py uses the same ensemble when given an experiment name instead of a run.
"""
import json
import os
import sys
from pathlib import Path

THESIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THESIS))


WEIGHTS = {'_last': 'trained_model_last', '_best': 'trained_model_best'}


def split_weights(experiment):
    """'x_last' -> ('x', 'trained_model_last') when no experiment x_last was trained; else (experiment, 'trained_model')."""
    for suffix, folder in WEIGHTS.items():
        if experiment.endswith(suffix) and not any((THESIS / 'model').glob(f'{experiment}_seed*')):
            return experiment[:-len(suffix)], folder
    return experiment, 'trained_model'


def find_members(experiment, seeds=None):
    """Run folders <experiment>_seed<n> with a trained model, and their shared settings (no TensorFlow needed).
    settings['WEIGHTS'] is the folder of the weights to load (see split_weights)."""
    experiment, weights = split_weights(experiment)
    dirs = []
    for d in sorted((THESIS / 'model').glob(f'{experiment}_seed*')):
        seed = d.name[len(experiment) + len('_seed'):]
        if seed.isdigit() and (d / weights).exists() and (d / 'settings.json').exists():
            if seeds is None or int(seed) in seeds:
                dirs.append(d)
    if not dirs:
        sys.exit(f'no trained run thesis/model/{experiment}_seed<n>/{weights}/' + (f' for seeds {seeds}' if seeds else '')
                 + ('' if weights == 'trained_model' else ' (only runs trained after the best-and-last patch have it)'))
    settings = [json.loads((d / 'settings.json').read_text()) for d in dirs]
    differ = {k for s in settings[1:] for k in set(s['OVERRIDES']) | set(settings[0]['OVERRIDES'])
              if k != 'SEED' and s['OVERRIDES'].get(k) != settings[0]['OVERRIDES'].get(k)}
    if differ:
        sys.exit(f'the runs of {experiment} differ in {sorted(differ)}: not seeds of one experiment')
    return dirs, {**settings[0], 'WEIGHTS': weights}


def use_settings(settings):
    """Makes common.py take the settings of these runs: call before importing common."""
    os.environ['LDNETS_OVERRIDES'] = json.dumps({k: v for k, v in settings.get('OVERRIDES', {}).items() if k != 'SEED'})
    os.environ['LDNETS_EXPERIMENT'] = settings['EXPERIMENT']
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')


class EnsembleModel:
    """The mean of several LDNetModel, with the methods evaluate.py and storm_test.py call."""

    def __init__(self, models, names=()):
        self.models, self.names = list(models), list(names)
        self.member_surveys = None             # [members x surveys x points x fields] of the last predict_surveys
        self.last_output = None                # [windows x days x points x fields] of the last call

    @classmethod
    def load(cls, dirs, weights='trained_model'):
        """weights: the folder in each run (trained_model, trained_model_last or trained_model_best)."""
        import common
        models = [common.LDNetModel.load(common.problem, common.normalization, common.num_latent_states,
                                         common.dt, common.dt_base, d / weights) for d in dirs]
        return cls(models, [d.name for d in dirs])

    def _mean(self, outputs):
        import tensorflow as tf
        return tf.add_n(list(outputs)) / len(self.models)

    def evolve_dynamics(self, dataset):
        return [m.evolve_dynamics(dataset) for m in self.models]           # one state history per member

    def reconstruct_at(self, dataset, states, idx, point_idx=None):
        return self._mean(m.reconstruct_at(dataset, s, idx, point_idx) for m, s in zip(self.models, states))

    def predict_surveys(self, dataset):
        import tensorflow as tf
        members = [m.predict_surveys(dataset) for m in self.models]
        self.member_surveys = tf.stack(members)
        return self._mean(members)

    def __call__(self, dataset):
        self.last_output = self._mean(m(dataset) for m in self.models)
        return self.last_output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiment', help='experiment name in sweep.py, e.g. pu5_tau7d_incr10')
    parser.add_argument('--seeds', type=int, nargs='+', help='only these seeds (default: every trained seed)')
    args = parser.parse_args()

    dirs, settings = find_members(args.experiment, args.seeds)
    use_settings(settings)
    import csv
    import numpy as np
    import common
    import evaluate
    from network import utils

    print(f'{len(dirs)} members: {", ".join(d.name for d in dirs)}')
    _, _, test = common.load_datasets()
    if settings['WEIGHTS'] != 'trained_model':
        print(f'weights: {settings["WEIGHTS"]}/')
    model = EnsembleModel.load(dirs, settings['WEIGHTS'])
    result = evaluate.metrics(model, test)

    norm = utils.analyze_normalization(common.problem, common.normalization)
    back = lambda v: utils.normalize_back(np.asarray(v), norm['out_fields_min'], norm['out_fields_max'], axis=len(v.shape) - 1)[..., 0]
    members, target = back(model.member_surveys), back(test['target'])          # [members x surveys x points], [surveys x points]
    spread = float(np.sqrt(np.mean(np.var(members, axis=0, ddof=1)))) if len(dirs) > 1 else float('nan')
    result.update(ens_members=len(dirs), ens_spread=spread, ens_spread_ratio=spread / result.get('rmse', result.get('change_rmse', np.nan)),
                  ens_coverage=float(np.mean((target >= members.min(axis=0)) & (target <= members.max(axis=0)))))
    seeds = '+'.join(d.name.rsplit('_seed', 1)[1] for d in dirs)
    evaluate.save_row(result, f'{args.experiment}_ens', f'{args.experiment}_ens', seeds)
    out_dir = THESIS / 'model' / f'{args.experiment}_ens'
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / ('test_prediction.npz' if args.seeds is None else f'test_prediction_{seeds}.npz')
    np.savez_compressed(out_path, prediction=np.asarray(model.last_output, dtype=np.float32),
                        sample_indices=np.asarray(test['sample_indices']), seeds=seeds, experiment=args.experiment)
    print(f'saved the test prediction in {out_path}')

    # the ensemble next to its members (their latest rows in results.csv)
    with open(evaluate.RESULTS_PATH, newline='') as f:
        latest = {row['run']: row for row in csv.DictReader(f)}
    member_row = lambda d: f'{args.experiment}_seed{d.name.rsplit("_seed", 1)[1]}'    # x_last_seed42: the row train.py wrote
    columns = ['skill', 'skill_storm', 'rmse', 'rmse_d1_28', 'rmse_d85_111', 'storm_ratio_volume', 'storm_corr_volume',
               'incr7_skill', 'incr7_corr_volume']
    print(f'\n{"":24s}' + ''.join(f'{c:>20s}' for c in columns))
    for d in dirs:
        row = latest.get(member_row(d), {})
        print(f'{member_row(d):24s}' + ''.join(f'{float(row[c]):20.3f}' if row.get(c) not in (None, '') else f'{"-":>20s}' for c in columns))
    print(f'{"ensemble (mean of members)":24s}' + ''.join(f'{result.get(c, float("nan")):20.3f}' for c in columns))
    print(f'\nspread between members {spread:.1f} cm, {result["ens_spread_ratio"]:.2f} of the ensemble RMSE; '
          f'observations inside the members\' range: {result["ens_coverage"]:.0%} '
          f'(about {(len(dirs) - 1) / (len(dirs) + 1):.0%} if the spread matched the error)')
