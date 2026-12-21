"""Plot Q/K normalization latency relative to the upstream FLA kernels."""
import argparse
import csv
from collections import defaultdict
from statistics import median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timings')
    parser.add_argument('output')
    args = parser.parse_args()
    groups = defaultdict(list)
    scopes = set()
    with open(args.timings) as f:
        for r in csv.DictReader(f):
            scopes.add(r['scope'])
            groups[r['case'], r['method']].append(float(r['us']))
    if len(scopes) != 1:
        parser.error('Supply measurements for a single scope')
    cases = list(dict.fromkeys(case for case, _ in groups))
    labels = {
        'combined': 'VTC on upstream FLA',
        'paired-fla': 'Paired handwritten',
        'paired-ad': 'Paired saved-state AD',
        'paired-ad-finite': 'Paired saved-state AD, finite inputs',
        'paired-ad-fold': 'Paired saved-state AD + fold',
    }
    methods = [m for m in labels if any((case, m) in groups for case in cases)]
    if not methods or any((case, m) not in groups for case in cases for m in ['fla', *methods]):
        parser.error('Each case needs fla and the same set of comparison methods')
    fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
    for i, method in enumerate(methods):
        centers, low, high = [], [], []
        for case in cases:
            ref = median(groups[case, 'fla'])
            samples = groups[case, method]
            qs = quantiles(samples, n=4, method='inclusive') if len(samples) > 1 else samples
            center = median(samples)
            centers.append(center / ref)
            low.append((center - qs[0]) / ref)
            high.append((qs[-1] - center) / ref)
        offset = .09 * (i - (len(methods) - 1) / 2)
        ax.errorbar([j + offset for j in range(len(cases))], centers, yerr=[low, high], fmt='o',
                    label=labels[method], capsize=2)
    ax.axhline(1, color='gray', linestyle='--', label='Upstream FLA')
    ax.set_xticks(range(len(cases)), cases)
    ax.set_ylabel('Time divided by upstream time')
    scope = 'backward' if scopes.pop() == 'backward' else 'forward and backward'
    ax.set_title(f'Q and K normalization, {scope}')
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(args.output, dpi=160)


if __name__ == '__main__':
    main()
