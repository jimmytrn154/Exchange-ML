"""Check manuscript tables against the saved PENGWIN CSVs, without inference.

Run python scripts/paper_figures/check_tables.py from the repository root.
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from aurc_check import SCORES, aurc, curve, load

ROOT = Path(__file__).resolve().parents[2]
PENGWIN = ROOT / 'outputs/stage3_h1_v2'
SENSITIVITY = ROOT / 'outputs/evaluator_sensitivity_v1'


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def check_values(name, expected, actual):
    if expected != actual:
        raise ValueError(f'{name}: expected {expected}, found {actual}')


def check_main():
    # Follow the row order in main_table.tex, including both reference rankings.
    scores = ['random', *SCORES, 'count']
    columns = []
    for split, size in [('validation', 80), ('heldout', 200)]:
        keys, s, r = load(split, PENGWIN)
        check_values(split, size, len(keys))
        counts = defaultdict(list)
        for row in rows(PENGWIN / split / 'model_risks.csv'):
            if row['model_id'].startswith('member_'):
                counts[row['case_id'], row['bone']].append(int(row['n_pred']))
        for key in keys:
            check_values(key, 3, len(counts[key]))
            s[key].update(random=0, count=np.mean(counts[key]))
        for risk in ['merge_split', 'one_minus_f1'] if split == 'heldout' else ['merge_split']:
            y = [float(r[k]['member_mean_' + risk]) for k in keys]
            columns.append([aurc(*curve([s[k][name] for k in keys], y)) for name in scores])

    text = (ROOT / 'paper/main_table.tex').read_text()
    values = [re.findall(r'\d+\.\d{3}', line) for line in text.splitlines() if '&' in line]
    values = [v for v in values if v]
    check_values('Table I rows', len(scores), len(values))
    for name, expected, actual in zip(scores, zip(*columns), values):
        check_values(name, [f'{x:.3f}' for x in expected], actual)
    print('Table I: 42 AURCs reproduced')


def check_sensitivity():
    contrasts = {(r['endpoint'], r['score']): r
                 for r in rows(SENSITIVITY / 'paired_differences.csv')
                 if r['dataset_split'] == 'heldout' and r['stratum'] == 'pooled'
                 and r['risk_source'] == 'member_mean' and r['baseline'] == 'partition_v1'}
    data = [r for r in rows(SENSITIVITY / 'risks.csv') if r['dataset_split'] == 'heldout']
    check_values('held-out bones', 200, len(data))
    text = (ROOT / 'paper/endpoint_table.tex').read_text()
    values = [re.findall(r'[+-]?\d+\.\d{3}', line) for line in text.splitlines() if '&' in line]
    values = [v for v in values if v]
    endpoints = ['original_merge_split', 'significant_0p01_merge_split',
                 'significant_0p1_merge_split', 'one_to_one_one_minus_f1', 'missing_volume']
    check_values('Table II rows', 2 * len(endpoints), len(values))
    for i, endpoint in enumerate(endpoints):
        y = [float(r['member_mean_' + endpoint]) for r in data]
        baseline = aurc(*curve([r['partition_v1'] for r in data], y))
        points = [f'{np.mean(y):.3f}'] if i < 3 else []
        bounds = []
        for score in ('fa_v2', 'presence', 'mean_entropy'):
            delta = aurc(*curve([r[score] for r in data], y)) - baseline
            row = contrasts[endpoint, score]
            np.testing.assert_allclose(delta, float(row['delta_aurc']), atol=1e-12, rtol=0)
            points.append(f'{delta:+.3f}')
            bounds.extend(f'{float(row[k]):.3f}' for k in ('ci_low', 'ci_high'))
        check_values(endpoint, points, values[2 * i])
        check_values(endpoint + ' CIs', bounds, values[2 * i + 1])
    print('Table II: 3 means and 15 differences reproduced, 30 CI bounds checked against CSV')


if __name__ == '__main__':
    check_main()
    check_sensitivity()
