"""
Storm catalogue and storm impact on the beach profile.

    python thesis/events.py        # writes thesis/data/storms.csv and prints a summary

Storms (from wave.csv): H >= STORM_QUANTILE of all records for at least MIN_HOURS, storms closer than
MERGE_HOURS merged into one. "major" = peak H >= MAJOR_QUANTILE.

Profile indicators (profiles in cm, x in m):
  shoreline   x where the profile first crosses y = 0 going seaward (m)
  volume      sand above y = 0, landward of the shoreline (m3 per m of beach)
  bar         x of the most prominent elevation crest seaward of the shoreline (m); NaN if none >= BAR_PROMINENCE

Impact of a storm: indicators on the last survey before the storm minus those on the first survey after it,
when both are at most MAX_GAP_DAYS from the storm (with weekly surveys from 2011 many storms have no pair).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

DATA = Path(__file__).resolve().parent / 'data'
STORM_QUANTILE = 0.95     # H >= 2.71 m with the present wave.csv
MAJOR_QUANTILE = 0.99     # H >= 3.84 m
MIN_HOURS = 12
MERGE_HOURS = 24
MAX_GAP_DAYS = 4
BAR_PROMINENCE = 20       # cm


def storm_catalogue(wave_path=DATA / 'wave.csv'):
    wave = pd.read_csv(wave_path)
    wave['date'] = pd.to_datetime(wave['date'])
    wave = wave.dropna(subset=['H']).reset_index(drop=True)
    threshold, major = wave['H'].quantile(STORM_QUANTILE), wave['H'].quantile(MAJOR_QUANTILE)
    above = wave[wave['H'] >= threshold].copy()
    above['storm'] = (above['date'].diff() > pd.Timedelta(hours=MERGE_HOURS)).cumsum()
    step = 2.0    # hours between wave records
    storms = above.groupby('storm').agg(
        start=('date', 'min'), end=('date', 'max'), peak_H=('H', 'max'),
        energy=('H', lambda h: float(np.sum(h ** 2) * step)),            # sum of H^2 dt (m2 h)
    ).reset_index(drop=True)
    peak_rows = above.loc[above.groupby('storm')['H'].idxmax()]
    storms['peak_time'] = peak_rows['date'].values
    storms['peak_T'] = peak_rows['T'].values
    storms['peak_dir'] = peak_rows['Dir'].values
    storms['hours'] = (storms['end'] - storms['start']).dt.total_seconds() / 3600 + step
    storms = storms[storms['hours'] >= MIN_HOURS].reset_index(drop=True)
    storms['major'] = storms['peak_H'] >= major
    storms.attrs.update(threshold=float(threshold), major=float(major))
    return storms


def indicators(profiles, x):
    """profiles [..., points] in cm -> dict of arrays [...]: shoreline (m), volume (m3/m), bar (m)."""
    profiles = np.asarray(profiles, dtype=np.float64)
    flat = profiles.reshape(-1, profiles.shape[-1])
    dx = np.diff(x)
    shoreline, volume, bar = (np.full(len(flat), np.nan) for _ in range(3))
    for k, y in enumerate(flat):
        crossing = np.flatnonzero((y[:-1] >= 0) & (y[1:] < 0))
        if not len(crossing):
            continue
        i = crossing[0]
        shoreline[k] = x[i] + dx[i] * y[i] / (y[i] - y[i + 1])
        positive = np.clip(y[:i + 1], 0, None) / 100                   # m
        volume[k] = np.sum((positive[:-1] + positive[1:]) / 2 * dx[:i]) + positive[-1] / 2 * (shoreline[k] - x[i])
        peaks, props = find_peaks(y[i + 1:], prominence=BAR_PROMINENCE)
        if len(peaks):
            bar[k] = x[i + 1 + peaks[np.argmax(props['prominences'])]]
    shape = profiles.shape[:-1]
    return {'shoreline': shoreline.reshape(shape), 'volume': volume.reshape(shape), 'bar': bar.reshape(shape)}


def load_surveys(coast_path=DATA / 'coast.json'):
    coast = json.load(open(coast_path, encoding='utf-8'))
    x = np.array([float(v.rstrip('m')) for v in coast['xaxis']])
    dates = pd.to_datetime([s[0] for s in coast['series']])
    profiles = np.array([[float(v) for v in s[1:]] for s in coast['series']])
    return x, dates, profiles


def observed_impacts(storms, x, dates, profiles):
    """Adds the pre/post-storm survey dates and the indicator changes (post - pre) to the catalogue."""
    found = indicators(profiles, x)
    survey_days = dates.normalize()
    rows = []
    for _, storm in storms.iterrows():
        before = np.flatnonzero(survey_days < storm['start'].normalize())
        after = np.flatnonzero(survey_days > storm['end'].normalize())
        row = {}
        if len(before) and len(after):
            i, j = before[-1], after[0]
            gap_before = (storm['start'].normalize() - survey_days[i]).days
            gap_after = (survey_days[j] - storm['end'].normalize()).days
            if gap_before <= MAX_GAP_DAYS and gap_after <= MAX_GAP_DAYS:
                row = {'pre_survey': survey_days[i], 'post_survey': survey_days[j]}
                for name, values in found.items():
                    row[f'pre_{name}'] = values[i]
                    row[f'd_{name}'] = values[j] - values[i]
        rows.append(row)
    return pd.concat([storms, pd.DataFrame(rows, index=storms.index)], axis=1)


if __name__ == '__main__':
    storms = storm_catalogue()
    x, dates, profiles = load_surveys()
    attrs = dict(storms.attrs)
    storms = observed_impacts(storms, x, dates, profiles)
    storms.attrs.update(attrs)
    storms.to_csv(DATA / 'storms.csv', index=False)
    paired = storms.dropna(subset=['d_shoreline'])
    years = storms['start'].dt.year
    print(f"{len(storms)} storms (H >= {storms.attrs['threshold']:.2f} m for >= {MIN_HOURS} h), "
          f"{storms['major'].sum()} major (peak >= {storms.attrs['major']:.2f} m); written to {DATA / 'storms.csv'}")
    print(f"{len(paired)} with a survey at most {MAX_GAP_DAYS} days before and after "
          f"({paired['start'].dt.year.lt(2011).sum()} before 2011, {paired['start'].dt.year.ge(2011).sum()} from 2011)")
    for label, part in (("all", paired), ("major", paired[paired['major']])):
        print(f"\n{label} storms with surveys ({len(part)}): median change (post - pre)")
        for name, unit in (('shoreline', 'm'), ('volume', 'm3/m'), ('bar', 'm')):
            values = part[f'd_{name}'].dropna()
            print(f"  {name:9s} {values.median():+7.1f} {unit:5s} (25-75%: {values.quantile(.25):+.1f} to {values.quantile(.75):+.1f}; "
                  f"share negative {np.mean(values < 0):.0%}, n={len(values)})")
    for name in ('shoreline', 'volume', 'bar'):
        ok = paired[[f'd_{name}', 'energy', 'peak_H']].dropna()
        print(f"correlation of {name} change with storm energy {np.corrcoef(ok['energy'], ok[f'd_{name}'])[0, 1]:+.2f}, "
              f"with peak H {np.corrcoef(ok['peak_H'], ok[f'd_{name}'])[0, 1]:+.2f}")
