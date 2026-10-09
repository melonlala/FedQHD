#!/usr/bin/env python3
"""claude_made 2026-10-08: one-column (2 x 2) version of the fixed-budget scalability figure for the main paper.

Same data and style as 848afe scripts/make_scalability_figure.py (its load(), METHODS, THRESHOLD are reused),
drawn at the final one-column width (3.34 in) so LaTeX does not rescale the fonts.

Usage
  python scripts/make_scalability_column.py --suite_dir <848afe>/results/revision/budget_v3 \
      --env_suite CartPole=<merged budget_v3b> LunarLander=<merged budget_v3b> --out <dir>/scalability_col
The merged budget_v3b tree takes FedQHD (Heterogeneous) from 2b36cb budget_v3b_overwrite_lam1e-2 and
Independent QHD / FedQHD (Homogeneous) from 848afe budget_v3b.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np

SRC = Path('/home/yuchen/projects/FedQHD/.claude/worktrees/fedqhd-federated-qlearning-848afe/scripts/make_scalability_figure.py')
spec = importlib.util.spec_from_file_location('msf', SRC)
msf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite_dir', type=Path, required=True)
    ap.add_argument('--env_suite', nargs='*', default=[], help='ENV=DIR overrides of --suite_dir')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--n_grid', default='1,2,5,10')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    ns = [int(n) for n in a.n_grid.split(',')]
    over = dict(kv.split('=', 1) for kv in a.env_suite)
    acc = msf.load(a.suite_dir, set(seeds), 'greedy', set(msf.ENVS) - set(over))
    for env, d in over.items():
        acc.update(msf.load(Path(d), set(seeds), 'greedy', {env}))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                         'xtick.color': '#52514e', 'ytick.color': '#52514e', 'xtick.labelsize': 6.5,
                         'ytick.labelsize': 6.5, 'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b'})
    fig, axes = plt.subplots(2, 2, figsize=(3.34, 2.75))
    missing = []
    for k, (ax, env) in enumerate(zip(axes.flat, msf.ENVS)):
        x = np.arange(len(ns))
        for j, (name, lab, col) in enumerate(msf.METHODS):
            v = [acc.get((env, name, n), []) for n in ns]
            missing += [f'{env} {lab} N={n}' for n, vi in zip(ns, v) if len(vi) != len(seeds)]
            ax.errorbar(x + (j - 1) * 0.08, [np.mean(vi) for vi in v], yerr=[np.std(vi, ddof=1) for vi in v],
                        color=col, lw=1.1, marker='o', ms=3, capsize=1.5, elinewidth=0.6, label=lab)
        ax.axhline(msf.THRESHOLD[env], color='#52514e', ls='--', lw=0.7)
        ax.set_xticks(x, [str(n) for n in ns])
        ax.set_title(env, fontsize=7.5, pad=2)
        ax.grid(True, axis='y', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        if k >= 2:
            ax.set_xlabel('Number of clients $N$')
        if k % 2 == 0:
            ax.set_ylabel('Greedy return')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.6)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=200)
    print(f'written {a.out}.pdf/png; incomplete cells: {len(missing)}', *missing, sep='\n  ')


if __name__ == '__main__':
    main()
