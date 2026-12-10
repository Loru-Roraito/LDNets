import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import common
from network import optimization
import tensorflow as tf
import numpy as np
import json
import time

import sys

class Tee:
    """Writes everything to the screen and to the log file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
    def flush(self):
        for stream in self.streams:
            stream.flush()

common.RUN_DIR.mkdir(parents=True, exist_ok=True)
log_file = open(common.RUN_DIR / "training_log.txt", "a", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log_file)
sys.stderr = Tee(sys.__stderr__, log_file)

start_time = time.time()
dataset_train, dataset_valid, dataset_tests = common.load_datasets()
normalization = common.normalization
model_dt = common.dt
model_dir = common.MODEL_DIR
history_path = common.HISTORY_PATH

model = common.LDNetModel(common.problem, normalization, common.num_latent_states, model_dt, common.dt_base)
model.summary()

loss_train = common.make_loss_fn(model, dataset_train, regularize=True)
loss_valid = common.make_loss_fn(model, dataset_valid)

opt = optimization.OptimizationProblem(model.trainable_variables, loss_train, loss_valid, patience=common.PATIENCE,
                                       smooth=common.VALID_SMOOTH)
if common.RESIDUAL and common.META_CONTEXT and common.INNER_STEPS:     # is the inner loop fitting the context?
    _half_range = float(np.mean(np.asarray(normalization['output_fields']['y']['max']) - np.asarray(normalization['output_fields']['y']['min']))) / 2
    def _inner_log():
        errors, grad = model.inner_trace(dataset_valid)
        rms = np.sqrt(errors) * _half_range
        size = np.atleast_1d(np.asarray(model.inner_size()))
        return (f'    inner fit (validation): context RMS {rms[0]:.2f} -> {rms[-1]:.2f} cm in {common.INNER_STEPS} steps of '
                f'{", ".join(f"{s:.3g}" for s in size)} ({1 - errors[-1] / errors[0]:+.1%} of the squared error); gradient norm {grad:.2e}')
    opt.extra_log = _inner_log
    print(opt.extra_log())

if common.CHECKPOINT_EVERY:      # weights every CHECKPOINT_EVERY epochs, to follow a long run afterwards (checkpoints.py)
    _checkpoint_dir = common.RUN_DIR / 'checkpoints'
    _checkpoint_dir.mkdir(parents=True, exist_ok=True)
    opt.checkpoint_every = common.CHECKPOINT_EVERY
    opt.checkpoint_fn = lambda epoch: np.save(_checkpoint_dir / f'epoch_{epoch:06d}.npy', opt.stitcher.stitch(opt.variables).numpy())

num_epochs_Adam = common.num_epochs_Adam      
num_epochs_BFGS = common.num_epochs_BFGS

print('training (Adam)...')
opt.optimize_keras(num_epochs_Adam, tf.keras.optimizers.Adam(learning_rate=common.learning_rate))
if num_epochs_BFGS > 0:
    print('training (BFGS)...')
    opt.optimize_BFGS(num_epochs_BFGS)

# both kept: trained_model_best/ (lowest validation loss) and trained_model_last/ (where training stopped);
# trained_model/, which the other scripts read, holds the one KEEP_BEST picks
last_epoch = opt.iteration - 1
last_params = opt.stitcher.stitch(opt.variables).numpy()
model.save(common.RUN_DIR / 'trained_model_last')
opt.restore_best()
best_params = opt.stitcher.stitch(opt.variables).numpy()
model.save(common.RUN_DIR / 'trained_model_best')
if not common.KEEP_BEST:
    opt.stitcher.update_variables(last_params)
model.save(model_dir)

settings = {name: getattr(common, name) for name in ("num_latent_states", "n_PCA", "dyn_width", "rec_width", "weight_direction",
                                                     "learning_rate", "num_epochs_Adam", "num_epochs_BFGS", "SEED", "PATIENCE",
                                                     "INNER_STEPS", "INNER_SIZE", "TRAIN_STRIDE", "ENCODER", "ENCODER_CONTEXT", "KEEP_BEST", "ALPHA_REG", "REC_SIGNALS", "POINTS_SUBSAMPLE", "RESIDUAL",
                                                     "UPPER_WEIGHT", "UPPER_X", "VOLUME_WEIGHT", "VOLUME_X", "STORM_WEIGHT", "STORM_H", "STORM_DAYS", "REC_PROFILE", "REC_PROFILE_SHIFTS", "INCR_WEIGHT", "INCR_LAG", "META_CONTEXT", "META_CONTEXT_DAYS", "META_POINT_STEP", "PERCENTILE", "EXPERIMENT", "OVERRIDES")}
settings["input_signals"] = [s["name"] for s in common.problem["input_signals"]]
settings["input_parameters"] = [p["name"] for p in common.problem["input_parameters"]]
(common.RUN_DIR / "settings.json").write_text(json.dumps(settings, indent=2))

# TODO: check save
history_path.parent.mkdir(parents=True, exist_ok=True)
loss_valid_history = [float(v) for v in opt.loss_valid_history]
best = int(np.argmin(loss_valid_history))
np.savez(
history_path,
    iterations_history=np.array(opt.iterations_history),
    loss_train_history=np.array([float(v) for v in opt.loss_train_history]),
    loss_valid_history=np.array([float(v) for v in opt.loss_valid_history]),
    num_epochs_Adam=num_epochs_Adam,
    best_epoch=opt.iterations_history[best],
    stopped_epoch=opt.iteration - 1,
    training_seconds=time.time() - start_time,
)

print(f'Model saved to {model_dir}')
print(f'History saved to {history_path}')
print(f'Run folder: {common.RUN_DIR}')
print(f'training time: {(time.time() - start_time) / 60:.1f} min')

import evaluate     # test error in profile units, appended to model/results.csv
evaluate.evaluate(model, dataset_tests, opt.best_iteration if common.KEEP_BEST else last_epoch, last_epoch, time.time() - start_time)

# the other one too, as experiment <experiment>_last (or _best): ensemble.py, compare.py and storm_test.py take that name
other = 'last' if common.KEEP_BEST else 'best'
opt.stitcher.update_variables(last_params if other == 'last' else best_params)
print(f'\n{other} epoch ({last_epoch if other == "last" else opt.best_iteration}):')
other_experiment = f'{common.EXPERIMENT}_{other}' if common.EXPERIMENT else ''
evaluate.evaluate(model, dataset_tests, last_epoch if other == 'last' else opt.best_iteration, last_epoch, time.time() - start_time,
                  run=f'{other_experiment}_seed{common.SEED}' if common.EXPERIMENT else f'{common.RUN_NAME}_{other}',
                  experiment=other_experiment)