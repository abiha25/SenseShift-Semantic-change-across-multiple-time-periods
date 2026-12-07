"""
Model 2 outside check: Subtask 1a BCubed F1 on 100
held-out synthetic English words (no periods, so 1a only).

Each Swedish clustering setting is applied as ONE fixed setting (the setting
chosen most often over the 10 Swedish folds, read from the run's
selection.json), so nothing is tuned on the synthetic words.
C2 / C1+C2 choose per word by APD agreement across periods; synthetic data has
decades but no gold change scores, so they are checked on their C1/agglomerative
family with the same fixed rule and the result is reported as "not applicable".

    python -m src.m2_outside --m2_0 results/runs/<m2_0 run> --final results/runs/<candidate run>

Needs data/external/synthetic_en (Codabench download, data/external/README.md).
Encodes ~100 words x <= 20 sentences per sense once with frozen XL-LEXEME and
caches the vectors in vectors/xllex_synth_holdout.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from evaluation import compute_bcubed  # noqa: E402
from src.model2 import WordTree, unit  # noqa: E402

N_WORDS = 100
SEED = 2027          # different from the A2 Stage A hold-out seed, fixed before running


def holdout_words(root):
    from src.usage_encoder import load_synthetic
    items, _, stats = load_synthetic(root, max_per_sense=20, seed=SEED, holdout_fraction=0.0)
    words = sorted({it['word'] for it in items})
    rng = np.random.default_rng(SEED)
    pick = set(rng.choice(words, size=min(N_WORDS, len(words)), replace=False).tolist())
    return [it for it in items if it['word'] in pick], stats


def encode(items, cache):
    if Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        return z['V']
    from src.usage_encoder import UsageEncoder
    enc = UsageEncoder('pierluigic/xl-lexeme', layer=-1, markers=True, max_length=256,
                       freeze_embeddings=True, pooling='target_mean')
    V = enc.encode([(it['text'], it['start'], it['end']) for it in items], 16)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, V=V.astype(np.float32))
    return V


def most_common_setting(run_dir, key='setting'):
    sel = json.loads((Path(run_dir) / 'selection.json').read_text(encoding='utf-8'))
    s = [str(v[key]) for v in sel['per_test_word'].values()]
    return Counter(s).most_common(1)[0][0], sel


def bcubed(words, labels_by_word, items):
    gold, f1 = {}, {}
    for w in words:
        idx = [i for i, it in enumerate(items) if it['word'] == w]
        g = {f"{w};{i}": [items[i]["senses"][0]] for i in idx}
        p = {f"{w};{i}": [int(l)] for i, l in zip(idx, labels_by_word[w])}
        f1[w] = compute_bcubed(g, p, '')['fcubed']
    return float(np.mean(list(f1.values()))), f1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', default=str(REPO / 'data' / 'external' / 'synthetic_en'))
    ap.add_argument('--cache', default=str(REPO / 'vectors' / 'xllex_synth_holdout.npz'))
    ap.add_argument('--m2_0', required=True, help='Model 2.0 run folder')
    ap.add_argument('--final', required=True, help='candidate run folder (e.g. m2_final)')
    a = ap.parse_args(argv)
    items, stats = holdout_words(a.synthetic)
    V = encode(items, a.cache)
    words = sorted({it['word'] for it in items})
    rows = {w: [i for i, it in enumerate(items) if it['word'] == w] for w in words}
    trees = {w: WordTree(V[r]) for w, r in rows.items()}

    def labels_for(run_dir):
        st, _ = most_common_setting(run_dir)
        vals = json.loads(st.replace('(', '[').replace(')', ']'))
        if len(vals) == 2:                     # (distance threshold, min cluster size)
            from src.proposed import cluster_senses
            return st, {w: cluster_senses(unit(V[r]), float(vals[0]), int(vals[1])) for w, r in rows.items()}
        return st, {w: trees[w].dominant_outlier(*vals) for w in words}   # C1 (pct, rel_m, delta)

    s0, lab0 = labels_for(a.m2_0)
    s1, lab1 = labels_for(a.final)
    one = {w: np.zeros(len(r), dtype=int) for w, r in rows.items()}
    # the submitted rule (src/m2_predict.py): percentile of THIS language's pooled distances
    import pandas as pd
    import yaml
    from src.m2_predict import cluster
    cfg = yaml.safe_load((REPO / 'configs' / 'm2_final.yaml').read_text(encoding='utf-8'))['subtask1']
    df = pd.DataFrame({'word': [it['word'] for it in items]})
    lab_all, t_frozen = cluster(df, V, cfg['threshold_percentile'], cfg['min_cluster_size'])
    lab_frozen = {w: lab_all[r] for w, r in rows.items()}
    print(f"frozen predictor cut on these words: {t_frozen:.4f} (Swedish: 0.3835)")
    res = {}
    for name, lab in (('one_cluster', one), ('m2_0', lab0), ('candidate', lab1), ('frozen_predictor', lab_frozen)):
        mean, per = bcubed(words, lab, items)
        res[name] = {'1a_bcubed_f1': mean, 'per_word': per,
                     'mean_clusters': float(np.mean([l.max() + 1 for l in lab.values()]))}
        print(f"{name:12s} 1a {mean:.3f}  mean clusters {res[name]['mean_clusters']:.2f}")
    res['frozen_predictor']['cut'] = t_frozen
    d1 = np.array([res['frozen_predictor']['per_word'][w] - res['one_cluster']['per_word'][w] for w in words])
    res['frozen_vs_one_cluster'] = {'mean_diff': float(d1.mean()), 'wins': int((d1 > 0.001).sum()),
                                    'losses': int((d1 < -0.001).sum())}
    print('frozen predictor vs one cluster:', res['frozen_vs_one_cluster'])
    d = np.array([res['candidate']['per_word'][w] - res['m2_0']['per_word'][w] for w in words])
    res['candidate_vs_m2_0'] = {'mean_diff': float(d.mean()), 'wins': int((d > 0.001).sum()),
                                'losses': int((d < -0.001).sum())}
    res['settings'] = {'m2_0': s0, 'candidate': s1}
    res['stats'] = stats
    res['verdict'] = 'holds outside' if d.mean() >= 0 else 'loses outside'
    print(res['candidate_vs_m2_0'], res['verdict'])
    out = REPO / 'results' / 'summary' / 'm2_outside_check.json'
    out.write_text(json.dumps(res, indent=2, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
