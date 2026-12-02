# %%
# Usage:  python thesis/visualize.py                  the run described by the settings in common.py
#         python thesis/visualize.py upper5_seed42    a run folder in thesis/model (settings read from its settings.json)
import os
import sys
import json
from pathlib import Path
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
_thesis = Path(__file__).resolve().parent
sys.path.insert(0, str(_thesis))
if len(sys.argv) > 1:
    _settings = json.loads((_thesis / "model" / sys.argv[1] / "settings.json").read_text())
    if not _settings.get("EXPERIMENT"):
        sys.exit(f"{sys.argv[1]} was not made by sweep.py: set its settings in common.py and run without an argument")
    os.environ["LDNETS_OVERRIDES"] = json.dumps(_settings.get("OVERRIDES", {}))
    os.environ["LDNETS_EXPERIMENT"] = _settings["EXPERIMENT"]
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from datetime import timedelta

import common
import numpy as np  
from network import utils
from scipy import stats
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button

# %%
data_path = common.DATA_PATH
dataset_train, dataset_valid, dataset_tests = common.load_datasets()
model_dt = common.dt
problem = common.problem
normalization = common.normalization
model_dir = common.MODEL_DIR
history_path = common.HISTORY_PATH

model = common.LDNetModel.load(
    problem,
    normalization,
    common.num_latent_states,
    model_dt,
    common.dt_base,
    model_dir,
)

# %%
history = np.load(history_path)
iterations_history = history['iterations_history']
loss_train_history = history['loss_train_history']
loss_valid_history = history['loss_valid_history']
num_epochs_Adam = int(history['num_epochs_Adam'])

fig_loss, axs = plt.subplots(1, 1)
axs.loglog(iterations_history, loss_train_history, 'o-', label='training loss')
axs.loglog(iterations_history, loss_valid_history, 'o-', label='validation loss')
axs.axvline(num_epochs_Adam)
axs.set_xlabel('epochs'), axs.set_ylabel('loss')
axs.legend()
plt.show()

# %%
out_fields = model(dataset_tests)
 
out_fields_FOM = utils.denormalize_output(dataset_tests['out_fields'], common.problem, common.normalization).numpy()
out_fields_ROM = utils.denormalize_output(out_fields, common.problem, common.normalization).numpy()
 
NRMSE = np.sqrt(np.mean(np.square(out_fields_ROM - out_fields_FOM))) / (np.max(out_fields_FOM) - np.min(out_fields_FOM))
R_coeff = stats.pearsonr(np.reshape(out_fields_ROM, (-1,)), np.reshape(out_fields_FOM, (-1,)))
 
print('Normalized RMSE:       %1.3e' % NRMSE)
print('Pearson dissimilarity: %1.3e' % (1 - R_coeff[0]))

# TODO: check visualization

raw_dataset = np.load(data_path, allow_pickle=True).item()
x_values = raw_dataset["x"]
split_of_window = np.asarray(raw_dataset["split"])
valid_indices = np.flatnonzero(raw_dataset["valid"] | (split_of_window == 3))   
real = np.asarray(raw_dataset["real"])[valid_indices]                     
check_names = list(raw_dataset["check_names"])
saved_signals = list(raw_dataset["sign_names"])
raw_dataset["signal_columns"] = [saved_signals.index(s["name"]) for s in problem["input_signals"]]
failed_checks = [", ".join(name for name, ok in zip(check_names, row) if not ok) for row in np.asarray(raw_dataset["checks"])[valid_indices]]

dataset_all = common.make_dataset(raw_dataset, valid_indices)

out_fields = model(dataset_all)

out_fields_FOM = utils.denormalize_output(
    dataset_all["out_fields"], problem, normalization
).numpy()

out_fields_ROM = utils.denormalize_output(
    out_fields, problem, normalization
).numpy()
sample_dates = raw_dataset["sample_dates"][valid_indices]
signals_normalized = dataset_all["inp_signals"].numpy()

split_names = np.array(["extreme", "not used", "train", "validation", "test", "test, LOW QUALITY"])
dataset_splits = split_names[split_of_window[valid_indices] + 2]

# %%
num_samples, num_days = out_fields_FOM.shape[:2]
rmse_values = np.sqrt(
    np.mean(np.square(out_fields_ROM - out_fields_FOM), axis=(2, 3))
)
value_range = np.max(out_fields_FOM) - np.min(out_fields_FOM)
nrmse_values = rmse_values / max(float(value_range), 1e-12)
nrmse_max = max(float(nrmse_values.max()), 1e-12)

fig, ax = plt.subplots(
    figsize=(11, 5)
)
fom, = ax.plot(
    x_values,
    out_fields_FOM[0, 0, :, 0],
    label="original",
)
rom, = ax.plot(
    x_values,
    out_fields_ROM[0, 0, :, 0],
    label="reconstruction",
)

ax.set_ylim(out_fields_FOM.min(), out_fields_FOM.max())
ax.set_xlim(x_values.min(), x_values.max())
ax.legend()

date_text = fig.suptitle("")

num_frames = num_samples * num_days
current_frame = 0
paused = False

fig.subplots_adjust(bottom=0.22)

slider_ax = fig.add_axes([0.18, 0.08, 0.62, 0.04])
time_slider = Slider(
    slider_ax,
    "Frame",
    0,
    num_frames - 1,
    valinit=0,
    valstep=1,
)

button_ax = fig.add_axes([0.82, 0.065, 0.12, 0.07])
pause_button = Button(button_ax, "Pause")

def draw_frame(frame):
    sample_idx, day_idx = divmod(int(frame), num_days)

    fom.set_ydata(out_fields_FOM[sample_idx, day_idx, :, 0])
    fom.set_alpha(1.0 if real[sample_idx, day_idx] else 0.3)      

    rom_frame = out_fields_ROM[sample_idx, day_idx, :, 0]
    rom.set_ydata(rom_frame)

    sample_start_hours = sample_dates[sample_idx]
    date = common.START_DATE + timedelta(hours=float(sample_start_hours))

    dataset_split = dataset_splits[sample_idx]

    survey = "real survey" if real[sample_idx, day_idx] else "interpolated"
    failed = f" | failed: {failed_checks[sample_idx]}" if failed_checks[sample_idx] else ""
    date_text.set_text(
        f"{date:%Y-%m-%d} | day {day_idx + 1}/{num_days} | {dataset_split} | {survey}{failed}"
    )

def update(frame):
    global current_frame

    current_frame = int(frame)
    draw_frame(current_frame)

    if time_slider.val != current_frame:
        time_slider.set_val(current_frame)


def slider_changed(value):
    global current_frame

    current_frame = int(value)
    draw_frame(current_frame)

    if "animation" in globals() and paused:
        animation.frame_seq = iter(range(current_frame, num_frames))

    fig.canvas.draw_idle()

def step_day(direction):
    global current_frame

    target_frame = current_frame + direction
    target_frame = max(0, min(target_frame, num_frames - 1))

    current_frame = target_frame
    draw_frame(current_frame)
    time_slider.set_val(current_frame)

    if paused:
        animation.frame_seq = iter(range(current_frame, num_frames))

    fig.canvas.draw_idle()

def toggle_pause(_):
    global paused

    if paused:
        animation.frame_seq = iter(range(current_frame, num_frames))
        animation.event_source.start()
        pause_button.label.set_text("Pause")
    else:
        animation.event_source.stop()
        pause_button.label.set_text("Play")

    paused = not paused
    fig.canvas.draw_idle()

back_button_ax = fig.add_axes([0.04, 0.065, 0.06, 0.07])
back_button = Button(back_button_ax, "<")
back_button.on_clicked(lambda _: step_day(-1))

forward_button_ax = fig.add_axes([0.12, 0.065, 0.06, 0.07])
forward_button = Button(forward_button_ax, ">")
forward_button.on_clicked(lambda _: step_day(1))

time_slider.on_changed(slider_changed)
pause_button.on_clicked(toggle_pause)

animation = FuncAnimation(
    fig,
    update,
    frames=num_frames,
    interval=50,
    blit=False,
    repeat=False
)

plt.show()
# %%