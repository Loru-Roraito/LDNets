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

opt = optimization.OptimizationProblem(model.trainable_variables, loss_train, loss_valid, patience=common.PATIENCE)

num_epochs_Adam = common.num_epochs_Adam      
num_epochs_BFGS = common.num_epochs_BFGS

print('training (Adam)...')
opt.optimize_keras(num_epochs_Adam, tf.keras.optimizers.Adam(learning_rate=common.learning_rate))
if num_epochs_BFGS > 0:
    print('training (BFGS)...')
    opt.optimize_BFGS(num_epochs_BFGS)

opt.restore_best()     # keep the weights with the lowest validation loss, not the last ones
model.save(model_dir)

settings = {name: getattr(common, name) for name in ("num_latent_states", "n_PCA", "dyn_width", "rec_width", "weight_direction",
                                                     "learning_rate", "num_epochs_Adam", "num_epochs_BFGS", "SEED", "PATIENCE",
                                                     "INNER_STEPS", "INNER_SIZE", "TRAIN_STRIDE", "ALPHA_REG", "REC_SIGNALS", "POINTS_SUBSAMPLE", "RESIDUAL",
                                                     "UPPER_WEIGHT", "UPPER_X", "VOLUME_WEIGHT", "VOLUME_X", "STORM_WEIGHT", "STORM_H", "STORM_DAYS", "REC_PROFILE", "REC_PROFILE_SHIFTS", "PERCENTILE", "EXPERIMENT", "OVERRIDES")}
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
evaluate.evaluate(model, dataset_tests, opt.best_iteration, opt.iteration - 1, time.time() - start_time)