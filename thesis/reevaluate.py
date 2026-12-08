"""
Re-score finished sweep runs with the current evaluate.py (for example after new measures were added),
without retraining. Each run gets a new row in thesis/model/results.csv; sweep.py --summary uses the latest row.

    python thesis/reevaluate.py                     # every run in results.csv
    python thesis/reevaluate.py pu5 prof            # only runs whose name contains one of these
    python thesis/reevaluate.py --missing incr7_skill   # only runs whose latest row lacks this column

Each run takes about as long as loading the data and one prediction on the test set (10-30 s).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

THESIS = Path(__file__).resolve().parent
RESULTS = THESIS / 'model' / 'results.csv'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('patterns', nargs='*', help='keep runs whose name contains any of these')
parser.add_argument('--missing', help='keep runs whose latest row has no value in this column')
args = parser.parse_args()

with open(RESULTS, newline='') as f:
    latest = {row['run']: row for row in csv.DictReader(f)}
runs = [r for r in latest if (THESIS / 'model' / r / 'settings.json').exists() and (THESIS / 'model' / r / 'trained_model').exists()]
if args.patterns:
    runs = [r for r in runs if any(p in r for p in args.patterns)]
if args.missing:
    runs = [r for r in runs if latest[r].get(args.missing) in (None, '')]
print(f'{len(runs)} runs to re-evaluate')
failed = []
for i, run in enumerate(runs, 1):
    print(f'[{i}/{len(runs)}] {run}', flush=True)
    code = subprocess.run([sys.executable, str(THESIS / 'evaluate.py'), run], stdout=subprocess.DEVNULL).returncode
    if code:
        failed.append(run)
print('done' + (f'; failed: {", ".join(failed)}' if failed else ''))
