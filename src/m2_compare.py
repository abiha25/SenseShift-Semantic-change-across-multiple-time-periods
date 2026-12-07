"""
Model 2 keep/reject check (EXPERIMENTS.md, rule 3).

    python -m src.m2_compare <previous_run_dir> <candidate_run_dir> --target 1a|1b|2

Prints per-word wins, pooled and within-era rho, the shuffle control, and the
verdict of rule 3 for the candidate against the previous step:
  * 1a / 2 : candidate mean higher AND it wins on >= 60% of the words where the
             two runs differ (|diff| >= 0.001; at least 3 such words; with no
             ties this is the plan's "6 of 10 words")
  * 1b     : candidate pooled rho higher AND within-era rho higher
  * every other official metric (1a, 1b, 2) drops by at most 0.02
Use --json to also write the verdict next to the candidate run (compare_vs_<prev>.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TIE = 0.001
MAX_DROP = 0.02
WIN_SHARE = 0.6
MIN_DECIDED = 3
METRICS = {'1a': '1a_bcubed_f1', '1b': '1b_spearman', '2': '2_macro_f1'}
PER_WORD = {'1a': '1a_fcubed', '2': '2_macro_f1'}


def load(run):
    run = Path(run)
    s = json.loads((run / 'scores.json').read_text(encoding='utf-8'))
    pw = pd.read_csv(run / 'per_word.csv', encoding='utf-8').set_index('word')
    b = s.get('subtask1', {}).get('subtask1b', {})
    shuffle = b.get('shuffle_control') or b.get('shuffle') or {}
    if isinstance(shuffle, dict):
        shuffle = shuffle.get('mean', shuffle.get('shuffled_mean'))
    return {'name': run.name, 'scores': s['scores'], 'per_word': pw,
            'rho_within_era': b.get('rho_within_era'), 'shuffle': shuffle}


def word_wins(a, b, col):
    d = (b['per_word'][col] - a['per_word'][col]).dropna()
    decided = d[d.abs() >= TIE]
    return int((decided > 0).sum()), int((decided < 0).sum()), int(len(d) - len(decided)), d


def verdict(prev, cand, target):
    out = {'previous': prev['name'], 'candidate': cand['name'], 'target': target, 'checks': {}}
    if target in PER_WORD:
        key = METRICS[target]
        higher = cand['scores'][key] > prev['scores'][key]
        w, l, t, _ = word_wins(prev, cand, PER_WORD[target])
        enough = (w + l) >= MIN_DECIDED and w >= WIN_SHARE * (w + l)
        out['checks']['mean_higher'] = bool(higher)
        out['checks'][f'wins {w} / losses {l} / ties {t} (>= {WIN_SHARE:.0%} of decided)'] = bool(enough)
        main_ok = higher and enough
    else:
        p_ok = cand['scores']['1b_spearman'] > prev['scores']['1b_spearman']
        e_ok = (cand['rho_within_era'] or -9) > (prev['rho_within_era'] or -9)
        out['checks']['pooled_rho_higher'] = bool(p_ok)
        out['checks']['within_era_rho_higher'] = bool(e_ok)
        main_ok = p_ok and e_ok
    drops_ok = True
    for m, key in METRICS.items():
        if m == target:
            continue
        drop = prev['scores'][key] - cand['scores'][key]
        ok = drop <= MAX_DROP
        out['checks'][f'{m} drop {drop:+.3f} <= {MAX_DROP}'] = bool(ok)
        drops_ok &= ok
    out['keep'] = bool(main_ok and drops_ok)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('previous')
    ap.add_argument('candidate')
    ap.add_argument('--target', choices=['1a', '1b', '2'], required=True)
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    prev, cand = load(a.previous), load(a.candidate)

    print(f"previous : {prev['name']}\ncandidate: {cand['name']}\n")
    print(f"{'metric':22s}{'previous':>10s}{'candidate':>11s}{'diff':>9s}")
    rows = [('1a B3 F1', prev['scores']['1a_bcubed_f1'], cand['scores']['1a_bcubed_f1']),
            ('1b rho (pooled)', prev['scores']['1b_spearman'], cand['scores']['1b_spearman']),
            ('1b rho (within-era)', prev['rho_within_era'], cand['rho_within_era']),
            ('1b shuffle control', prev['shuffle'], cand['shuffle']),
            ('2 macro F1', prev['scores']['2_macro_f1'], cand['scores']['2_macro_f1'])]
    for n, x, y in rows:
        if x is None or y is None:
            print(f'{n:22s}{str(x):>10s}{str(y):>11s}')
        else:
            print(f'{n:22s}{x:10.3f}{y:11.3f}{y - x:+9.3f}')
    for m, col in PER_WORD.items():
        w, l, t, d = word_wins(prev, cand, col)
        print(f'\nper-word {m}: wins {w}, losses {l}, ties {t}')
        print('  ' + '  '.join(f'{k} {v:+.3f}' for k, v in d.items()))
    v = verdict(prev, cand, a.target)
    print(f'\nRule 3, target {a.target}:')
    for k, ok in v['checks'].items():
        print(f"  [{'x' if ok else ' '}] {k}")
    print(f"VERDICT: {'KEEP' if v['keep'] else 'REJECT'}")
    if a.json:
        p = Path(a.candidate) / f"compare_vs_{prev['name']}.json"
        p.write_text(json.dumps(v, indent=2), encoding='utf-8')
    return v


if __name__ == '__main__':
    main()
