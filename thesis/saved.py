"""
Saved ensemble predictions (ensemble.py writes them; compare.py, view_ensemble.py and final_figures.py read them).

A name is an experiment (its test_prediction.npz, all seeds) or experiment@seeds (one made with --seeds), as in compare.py.
"""
import sys
from pathlib import Path

import numpy as np

THESIS = Path(__file__).resolve().parent
FINAL_MIX = ['pu5_tau7d_incr10', 'rec_w3_d28', 'ctx_nofit', 'mem_ctx']     # the final model: these four 6-seed ensembles


def prediction_path(name):
    experiment, _, seeds = name.partition('@')
    return experiment, THESIS / 'model' / f'{experiment}_ens' / (f'test_prediction_{seeds}.npz' if seeds else 'test_prediction.npz')


def load(names):
    """-> experiment of the first name, {name: normalized prediction [windows x days x points x 1]}, test sample indices."""
    predictions, samples = {}, None
    for name in names:
        experiment, path = prediction_path(name)
        if not path.exists():
            sys.exit(f'{path} not found: run  python thesis/ensemble.py {name.replace("@", " --seeds ").replace("+", " ")}')
        saved = np.load(path)
        if samples is not None and not np.array_equal(saved['sample_indices'], samples):
            sys.exit(f'{path} was made on other test windows: run ensemble.py again')
        samples = saved['sample_indices']
        predictions[name] = saved['prediction'].astype(np.float64)
    return prediction_path(names[0])[0], predictions, samples
