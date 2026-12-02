import argparse
import collections
import json
import statistics
from pathlib import Path


def union(intervals):
    result = []
    for begin, end in sorted(intervals):
        if result and begin <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((begin, end))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--label', default='*')
    args = parser.parse_args()
    groups = collections.defaultdict(list)
    for path in sorted(args.directory.glob(f'{args.label}-*-rank*.json')):
        record = json.loads(path.read_text())
        label = path.name.rsplit('-', 3)[0]
        groups[label, record['trial'], record['variant']].append(record)

    bases = {(label, trial): rows for (label, trial, v), rows in groups.items() if v == 'base'}
    for (label, trial, variant), rows in groups.items():
        if len(rows) != 8:
            print(f'{label} {trial} {variant}: incomplete, {len(rows)}/8 ranks')
            continue
        rows.sort(key=lambda row: row['rank'])
        plans = [row['plan'] for row in rows]
        print(f'{label} {trial} {variant}')
        max_cost_sum = 0
        for bucket in plans[0]:
            costs = [sum(plan[bucket]['ns_cost'].values()) for plan in plans]
            max_cost_sum += max(costs)
            print(f'  {bucket}: cost(T) {[round(x / 1e12, 3) for x in costs]}')
        wire = sum(b['remote_bytes_sent'] for p in plans for b in p.values())
        exchange = max(b['exchange_buffer_bytes'] for p in plans for b in p.values())
        print(f'  sum of per-bucket max cost={max_cost_sum / 1e12:.4f}T, '
              f'remote wire={wire / 2**30:.4f} GiB, max per-bucket exchange={exchange / 2**30:.4f} GiB')
        if 'time_ms' in rows[0]:
            times = sorted(map(max, zip(*(row['time_ms'] for row in rows), strict=True)))
            peak = max(row['peak_bytes'] for row in rows)
            print(f'  max-rank median={statistics.median(times):.3f}ms '
                  f'min={times[0]:.3f}ms max={times[-1]:.3f}ms peak={peak / 2**30:.4f}GiB')
        if 'digests' in rows[0]:
            baseline = bases[(label, trial)]
            baseline.sort(key=lambda row: row['rank'])
            for key in ('digests', 'digests_after_resume'):
                if key not in rows[0]:
                    continue
                different = sum(len([name for name in a[key] if a[key][name] != b[key][name]])
                                for a, b in zip(rows, baseline, strict=True))
                print(f'  {key}: {different} parameter/rank digest mismatches vs base')
        if 'events' in rows[0]:
            for bucket in plans[0]:
                totals = []
                for row in rows:
                    names = row['plan'][bucket]['ns_cost']
                    totals.append(round(sum(event['duration_ms'] for event in row['events']
                                            if event['kind'] == 'ns' and event['name'] in names), 2))
                print(f'  {bucket}: NS(ms) {totals}')
            for row in rows:
                by_kind = {kind: union((x['start_ms'], x['start_ms'] + x['duration_ms'])
                                       for x in row['events'] if x['kind'] == kind)
                           for kind in ('collective', 'ns')}
                occupied = {kind: sum(end - begin for begin, end in values) for kind, values in by_kind.items()}
                overlap = sum(max(0, min(end_a, end_b) - max(begin_a, begin_b))
                              for begin_a, end_a in by_kind['collective'] for begin_b, end_b in by_kind['ns'])
                print(f"  rank {row['rank']}: NS={occupied['ns']:.2f}ms, collective={occupied['collective']:.2f}ms, "
                      f"collective outside NS={occupied['collective'] - overlap:.2f}ms")


if __name__ == '__main__':
    main()
