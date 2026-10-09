"""claude_made: compare FedQHD-family Q2 cells between main_v3 (warm-start, lambda=1) and the
lambda=1e-2 warm-start rerun, next to all other main_v3 Q2 methods. Seeds 42-46."""
import glob, json, sys
import numpy as np

BASE = sys.argv[1]   # .../main_v3/default
NEW = sys.argv[2]    # .../main_v3_lam1e-2/default
SEEDS = range(42, 47)


def cell(root, env, fname):
    tr, ev = [], []
    for s in SEEDS:
        p = f'{root}/seed{s}/{env}/q2_heterogeneous/{fname}'
        try:
            d = json.load(open(p))
        except FileNotFoundError:
            continue
        tr.append(d['final_avg_reward'])
        ev.append(d['evaluation']['eval_return'])
    return tr, ev


def fmt(x):
    return f'{np.mean(x):7.1f} ± {np.std(x, ddof=1):5.1f} (n={len(x)})' if x else '      —'


for env in ['CartPole', 'LunarLander']:
    print(f'\n## {env} Q2   [train = final_avg_reward | greedy eval]')
    files = sorted({p.split('/')[-1] for p in glob.glob(f'{BASE}/seed42/{env}/q2_heterogeneous/*.json')
                    if not p.split('/')[-1].startswith(('params_', 'summary'))})
    for f in files:
        tr, ev = cell(BASE, env, f)
        print(f'  {f[:-5]:38s} lam=1   {fmt(tr)} | {fmt(ev)}')
        tr2, ev2 = cell(NEW, env, f)
        if tr2:
            print(f'  {"":38s} lam=1e-2 {fmt(tr2)} | {fmt(ev2)}')
