"""Compare all participant hit counts and the group mean accuracies and SEMs."""
import argparse
import csv
import math
from pathlib import Path


def read(path, group=False):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    def key(row):
        cell = row['day'], row['feature'], float(row['window_sec'])
        return cell if group else (row['subject'],) + cell
    table = {key(row): row for row in rows}
    if len(table) != len(rows) or len(table) != (27 if group else 675):
        raise ValueError(f"Duplicate or missing conditions: {path}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Run output directory containing summary_*.csv')
    parser.add_argument('--reference', type=Path, default=Path(__file__).resolve().parent/'reference')
    args = parser.parse_args()
    maxdelta, diff = 0., 0
    for name, group in [('summary_subject.csv', False), ('summary_group.csv', True)]:
        reference, tested = read(args.reference/name, group), read(args.output/name, group)
        if reference.keys() != tested.keys():
            raise ValueError(f"Conditions differ between provided and reference {name}")
        for key, ref in reference.items():
            run = tested[key]
            if not group:
                if any(int(ref[k]) != int(run[k]) for k in ('n_correct', 'n_windows')):
                    diff += 1
            else:
                for field in ('macro_accuracy_mean', 'macro_accuracy_sem'):
                    delta = abs(float(ref[field]) - float(run[field]))
                    if not math.isfinite(delta):
                        raise ValueError(f"Non-finite {field} for {key}")
                    maxdelta = max(maxdelta, delta)
    print(f'Changed correct-count/window-count pairs: {diff}/675; maximum absolute accuracy/SEM difference: {100*maxdelta:.10g} percentage points.')
    if diff or maxdelta > 1e-12:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
