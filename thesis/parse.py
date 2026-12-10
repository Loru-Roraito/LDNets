import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import common

import pandas as pd
import numpy as np

from datetime import datetime

DAYS_N = 112 # number of days in a sample
CONTEXT_DAYS = 28   # days before each window kept as context (surveys and forcing); runs use the last META_CONTEXT_DAYS (common.py)
HOUR_N = 24 # number of hours in a day 
WAVE_N = 12 # number of expected wave measurements per day
TIDE_N = 24 # number of expected tide measurements per day
OFFSET = 10 # 10 = windows from 10:00 to 10:00 (aligned with the survey), 0 = calendar days
STRIDE = 7   # base stride between windows (days): each run keeps every TRAIN_STRIDE / STRIDE-th window (see common.py)
# minimum share of values for a window to be valid
MIN_SURVEY = 0.1    # share of days with a real survey: daily surveys until 2010, weekly (~0.14) from 2011
MIN_WAVE = 9 / 12 
MIN_PERIOD = 9 / 12  
MIN_DIR =  9 / 12    
MIN_TIDE = 18 / 24
REQUIRE_START = True   # day 0 must be a real survey
SNAP_START = 7         # move each window start forward to the next survey day, at most this many days (0 = fixed grid)
# the tide record covers only 1997-04 to 2019-01: "harmonic" fills the missing hours with a harmonic
# prediction fitted on the observed hours (astronomical tide + seasonal mean level, but no storm surge).
# None = no fill: windows without enough observed tide are dropped (only when tide signals are used).
TIDE_FILL = "harmonic"
# split by blocks of years
YEAR_BLOCK = 5
VALID_REMAINDER = 1   # validation
TEST_REMAINDER = 4    # test, all others are training

START_DATE = common.START_DATE
END_DATE = common.END_DATE
N_DAYS = (END_DATE - START_DATE).days + 1

PERCENTILE = common.PERCENTILE

def parse_xaxis(value):
    return float(value.rstrip("m"))

def parse_date(value):
    day = datetime.strptime(value, "%Y-%m-%d")
    return (day - START_DATE).total_seconds() / 3600

with open("thesis/data/coast.json", "r", encoding="utf-8") as f:
    coast_file = json.load(f)

with open("thesis/data/wave.csv", "r", encoding="utf-8") as f:
    wave_file = pd.read_csv(f)

with open("thesis/data/tide.csv", "r", encoding="utf-8") as f:
    tide_file = pd.read_csv(f)

xaxis = [parse_xaxis(x) for x in coast_file["xaxis"]]
xaxis = np.asarray(xaxis, dtype=np.float64)
series = coast_file["series"]

delta = N_DAYS * HOUR_N                            
timesteps = np.arange(N_DAYS, dtype=np.float64) * HOUR_N

coast_dates = np.array([parse_date(s[0]) for s in series])
coast_values = np.array([[float(v) for v in s[1:]] for s in series])
coasts = np.column_stack([np.interp(timesteps, coast_dates, coast_values[:, p]) for p in range(coast_values.shape[1])])
coast_quality = np.isin(timesteps, coast_dates).astype(np.float64)

def hourly_measurements(file, column):
    t = np.rint((pd.to_datetime(file["date"], format="%Y/%m/%d %H:%M:%S") - START_DATE).dt.total_seconds() / 3600).astype(int)
    grid = np.full(delta, np.nan)
    ok = (t >= 0) & (t < delta)
    grid[t[ok]] = file[column].to_numpy(dtype=np.float64)[ok]
    if OFFSET:
        grid = np.concatenate([grid[OFFSET:], np.full(OFFSET, np.nan)])
    return grid.reshape(N_DAYS, HOUR_N)

def daily_mean(grid):
    valid = ~np.isnan(grid)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(grid, axis=1) / valid.sum(axis=1) 

# harmonic tide prediction: periods in hours; nodal (18.61 yr) sidebands for the main constituents
TIDE_PERIODS = dict(M2=12.4206012, S2=12.0, N2=12.65834751, K2=11.96723606, K1=23.93447213, O1=25.81933871,
                    P1=24.06588766, Q1=26.868350, M4=6.210300601, MS4=6.103339, MN4=6.269174, M6=4.140200,
                    MSf=354.367, Mm=661.31, Sa=8766.15, Ssa=4383.076)
NODAL_CONSTITUENTS = ("M2", "K1", "O1", "N2", "K2", "P1", "Q1")
NODAL_PERIOD = 18.613 * 8766.15

def tide_design(t):
    cols = [np.ones_like(t), t / 8766.15]     # mean level and linear trend (per year)
    for name, period in TIDE_PERIODS.items():
        w = 2 * np.pi / period
        shifts = (0.0, 2 * np.pi / NODAL_PERIOD, -2 * np.pi / NODAL_PERIOD) if name in NODAL_CONSTITUENTS else (0.0,)
        for dw in shifts:
            cols += [np.cos((w + dw) * t), np.sin((w + dw) * t)]
    return np.column_stack(cols)

def fill_tide(grid):
    """Fills the missing hours of the [days, hours] tide grid with a harmonic prediction. Returns the grid and the share of predicted hours per day."""
    t = np.arange(grid.size, dtype=np.float64) + OFFSET            # hours since START_DATE
    flat = grid.ravel()
    observed = ~np.isnan(flat)
    coefficients, *_ = np.linalg.lstsq(tide_design(t[observed]), flat[observed], rcond=None)
    residual = flat[observed] - tide_design(t[observed]) @ coefficients
    print(f"harmonic tide fit: residual RMSE {np.sqrt(np.mean(residual ** 2)):.3f} m on {observed.sum()} observed hours "
          f"(std of the observations {flat[observed].std():.3f} m); {np.sum(~observed)} hours predicted")
    filled = flat.copy()
    filled[~observed] = tide_design(t[~observed]) @ coefficients
    return filled.reshape(grid.shape), np.isnan(grid).mean(axis=1)

hs = hourly_measurements(wave_file, "H") ** 2
ts = hourly_measurements(wave_file, "T")
dirs = np.sin(np.deg2rad(hourly_measurements(wave_file, "Dir")))
tides = hourly_measurements(tide_file, "tide")
tide_quality = (~np.isnan(tides)).sum(axis=1) / TIDE_N     # observed hours, before any fill
tide_predicted = np.zeros(N_DAYS)
if TIDE_FILL == "harmonic":
    tides, tide_predicted = fill_tide(tides)

# values measured in correspondance of the highest H
rows = np.arange(N_DAYS)
imax = np.argmax(np.where(np.isnan(hs), -np.inf, hs), axis=1)
no_h = np.isnan(hs).all(axis=1)

tide_among_wave_hours = np.where(np.isnan(tides) | np.isnan(hs), -np.inf, tides)
imax_tide = np.argmax(tide_among_wave_hours, axis=1)
no_tide = ~np.isfinite(tide_among_wave_hours.max(axis=1))

def at_max(grid):
    values = grid[rows, imax]
    values[no_h] = np.nan
    return values

def at_high_tide(grid):
    values = grid[rows, imax_tide]
    values[no_tide] = np.nan
    return values

hs_mean, hs_tide, hs_max = daily_mean(hs), at_high_tide(hs), at_max(hs)
ts_mean, ts_tide, ts_max = daily_mean(ts), at_high_tide(ts), at_max(ts)
dirs_mean, dirs_tide, dirs_max = daily_mean(dirs), at_high_tide(dirs), at_max(dirs)
tides_mean, tides_tide, tides_max = daily_mean(tides), at_high_tide(tides), at_max(tides)

h_quality = (~np.isnan(hs)).sum(axis=1) / WAVE_N
t_quality = (~np.isnan(ts)).sum(axis=1) / WAVE_N
dir_quality = (~np.isnan(dirs)).sum(axis=1) / WAVE_N

# memory of past waves, from past and present days only: how much wave energy the beach has had lately, and how
# long it has had to rebuild since the last storm day (common.py: MEMORY)
MEMORY_DAYS = 30      # time scale (days) of the exponential moving average of the daily mean H^2
STORM_H = 2.71        # storm threshold, m (95th percentile of H, as in events.py)
CALM_CAP = 60         # days since the last storm day are counted up to this

def wave_memory(h2_mean, h2_max):
    ema, calm = np.empty(N_DAYS), np.empty(N_DAYS)
    e, c = np.nan, CALM_CAP
    for d in range(N_DAYS):
        if not np.isnan(h2_mean[d]):                     # days without waves keep the last value
            e = h2_mean[d] if np.isnan(e) else e + (h2_mean[d] - e) / MEMORY_DAYS
        c = 0 if (not np.isnan(h2_max[d]) and h2_max[d] >= STORM_H ** 2) else min(c + 1, CALM_CAP)
        ema[d], calm[d] = e, c
    return ema, calm

hs_ema, calm_days = wave_memory(hs_mean, hs_max)

values = {
    "hmean": hs_mean,       "htide": hs_tide,       "hmax": hs_max,
    "tmean": ts_mean,       "ttide": ts_tide,       "tmax": ts_max,
    "dirmean": dirs_mean,   "dirtide": dirs_tide,   "dirmax": dirs_max,
    "tidemean": tides_mean, "tidetide": tides_tide, "tidemax": tides_max,
    "hema30": hs_ema,       "calmdays": calm_days,
}
sign_names = list(values)    # all 14 signals are saved; common.py picks the ones switched on
signals = np.column_stack([values[name] for name in sign_names])

for column in signals.T:
    print(np.round(np.nanpercentile(column, [100 - PERCENTILE, PERCENTILE]), 2))

# missing signals are carried from previous values
signals = pd.DataFrame(signals).ffill().bfill().to_numpy()

start_days = np.arange(0, N_DAYS - DAYS_N + 1, STRIDE)
grid_index = np.arange(len(start_days))      # position on the regular grid, before snapping: used to subsample strides
if SNAP_START:
    survey_days = np.flatnonzero(coast_quality)
    following = survey_days[np.minimum(np.searchsorted(survey_days, start_days), len(survey_days) - 1)]
    snap = (following >= start_days) & (following - start_days <= SNAP_START) & (following <= N_DAYS - DAYS_N)
    start_days, first = np.unique(np.where(snap, following, start_days), return_index=True)
    grid_index = grid_index[first]

def windows(array):
    return array[start_days[:, None] + np.arange(DAYS_N)]

# context: the CONTEXT_DAYS days before each window (day -CONTEXT_DAYS .. -1), before the windows are cut
context_days = start_days[:, None] - CONTEXT_DAYS + np.arange(CONTEXT_DAYS)
context_inside = context_days >= 0
context_days = np.clip(context_days, 0, None)
context_output = coasts[context_days]                        # cm, interpolated between surveys
context_signals = signals[context_days]
context_real = (coast_quality[context_days] > 0) & context_inside

coasts = windows(coasts)                       
profile0 = coasts[:, 0, :].copy()        # PCA transformed by common.load_datasets() in train.py
output = coasts
signals = windows(signals)      

real = windows(coast_quality) > 0 
# a forcing is checked only if its signals are used (tide also not when the gaps are filled)
# all forcings are checked whatever signals a run uses, so that every run sees the same windows
checks = {
    "survey": windows(coast_quality).mean(axis=1) >= MIN_SURVEY,
    "wave": windows(h_quality).mean(axis=1) >= MIN_WAVE,
    "period": windows(t_quality).mean(axis=1) >= MIN_PERIOD,
    "dir": windows(dir_quality).mean(axis=1) >= MIN_DIR,
}
if TIDE_FILL is None:
    checks["tide"] = windows(tide_quality).mean(axis=1) >= MIN_TIDE
tide_predicted_share = windows(tide_predicted).mean(axis=1)     # 0 = all observed tide, 1 = all predicted
if REQUIRE_START:
    checks["start"] = real[:, 0]
valid = np.logical_and.reduce(list(checks.values()))   

print(f"valid windows: {valid.sum()} of {len(valid)}")
for name, ok in checks.items():
    print(f"  passes {name:7s}: {ok.sum()}")

# quality check
first_day = np.datetime64(START_DATE, "D") + start_days.astype("timedelta64[D]")
last_day = first_day + np.timedelta64(DAYS_N - 1, "D")

# seasonality (as a circle)
day_of_year = (first_day - first_day.astype("datetime64[Y]")).astype(int)
angle = 2 * np.pi * day_of_year / 365.25
season = np.stack([np.sin(angle), np.cos(angle)], axis=1)

def block(day):
    remainder = (day.astype("datetime64[Y]").astype(int) + 1970) % YEAR_BLOCK
    return np.where(remainder == VALID_REMAINDER, 1, np.where(remainder == TEST_REMAINDER, 2, 0))

# 0 = train, 1 = validation, 2 = test, -1 = not used (fails the quality checks, or starts and ends in two different blocks)
split = np.where(valid & (block(first_day) == block(last_day)), block(first_day), -1)

low_quality = ~valid & (block(first_day) == 2) & (block(last_day) == 2)
split[low_quality] = 3

# a context survey from another year block than its window (train vs validation vs test) is not used
context_date = np.datetime64(START_DATE, "D") + context_days.astype("timedelta64[D]")
context_real &= block(context_date) == block(first_day)[:, None]
print(f"context: {CONTEXT_DAYS} days before each window; surveys in it: median {np.median(context_real.sum(axis=1)):.0f}, "
      f"windows with none: {np.sum(context_real.sum(axis=1) == 0)}")

print(f"windows with >10% predicted tide: train {np.sum((split == 0) & (tide_predicted_share > 0.1))}, "
      f"validation {np.sum((split == 1) & (tide_predicted_share > 0.1))}, test {np.sum((split == 2) & (tide_predicted_share > 0.1))}")
print(f"split: train {np.sum(split == 0)}, validation {np.sum(split == 1)}, test {np.sum(split == 2)}, "
      f"low-quality test windows {np.sum(split == 3)}, not used {np.sum(split == -1)} (of which {np.sum(valid & (split == -1))} are good windows that cross two blocks)")

dataset = {
    "x": xaxis,
    "sign": signals,
    "sign_names": sign_names,
    "output": output,
    "real": real,
    "context_output": context_output,
    "context_sign": context_signals,
    "context_real": context_real,
    "context_days": CONTEXT_DAYS,
    "valid": valid,
    "split": split,
    "checks": np.stack(list(checks.values()), axis=1), 
    "check_names": list(checks.keys()),
    "season": season,
    "tide_predicted": tide_predicted_share,
    "profile0": profile0,
    "sample_dates": start_days * HOUR_N,
    "grid_index": grid_index,
    "base_stride": STRIDE,
    "t": np.arange(DAYS_N, dtype=np.float64) * HOUR_N
}

print(dataset["x"].shape)
print(dataset["t"].shape)
print(dataset["output"].shape)
print(dataset["sign"].shape)
print(dataset["profile0"].shape)
print(dataset["split"].shape)
print(dataset["season"].shape)

observed = real[valid].copy()
observed[:, 0] = False

print(f"output percentiles ({100 - PERCENTILE}, {PERCENTILE}):", np.round(np.percentile(output[valid][observed], [100 - PERCENTILE, PERCENTILE]), 1))

np.save("thesis/data/data.npy", dataset)
print("data converted to npy")