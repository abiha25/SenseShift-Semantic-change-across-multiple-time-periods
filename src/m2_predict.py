"""
Model 2: predictions for any language with the frozen settings of configs/m2_final.yaml.
No gold labels are used, so this is what runs on the test data.

    python -m src.m2_predict --data <data dir> --language EN --out submissions/EN
    python -m src.m2_predict --data data --language SV --out submissions/SV_dev   # dev check

Needs <data dir>/<LANG>/usages.jsonl; Subtask 2 also needs definitions.jsonl.
Writes <LANG>_subtask1.jsonl, <LANG>_subtask2.jsonl and <LANG>_submission.zip.
Vectors are cached in vectors/xllex_raw_<LANG>_<hash>.npz.
Subtask 2: method 'rank_or_cluster' (used): top 20% per word, or a whole cluster whose mean
usage-definition cosine is high. Method 'local' reads open-weight LLM scores from results/llm_cache (run
src.m2_llm_local first with the same --data/--language); usages without a score, or
method 'rank', use the cosine-rank rule.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language, write_subtask1, write_subtask2  # noqa: E402
from src.model2 import unit  # noqa: E402


def encode(df, cfg, cache):
    if cache.exists():
        z = np.load(cache)
        if list(z['sentence_id']) == [str(s) for s in df['sentence_id']]:
            return z['V'], dict(zip([str(w) for w in z['D_words']], z['D']))
    from src.usage_encoder import UsageEncoder
    e = cfg['encoder']
    enc = UsageEncoder(e['model'], layer=-1, markers=e['target_markers'], max_length=e['max_length'],
                       freeze_embeddings=True, pooling=e['pooling'])
    V = enc.encode([(t, int(s), int(x)) for t, s, x in zip(df['text'], df['start_fixed'], df['end_fixed'])], 16)
    words = sorted(df['word'].unique())
    D = np.zeros((0, V.shape[1]))
    if 'definition' in df and df['definition'].notna().all():
        D = enc.encode([(f'{w}: {df.loc[df.word == w, "definition"].iloc[0]}', 0, len(w)) for w in words], 16)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, V=V.astype(np.float32), D=D.astype(np.float32),
                        D_words=np.array(words if len(D) else [], dtype=str),
                        sentence_id=np.array([str(s) for s in df['sentence_id']], dtype=str))
    return V, dict(zip(words, D)) if len(D) else {}


def cluster(df, V, pct, m):
    from src.proposed import cluster_senses
    d = []
    for _, g in df.groupby('word'):
        X = unit(V[g.index.values])
        D = 1 - X @ X.T
        d.append(D[np.triu_indices(len(X), 1)])
    t = float(np.percentile(np.concatenate(d), pct))
    lab = np.zeros(len(df), dtype=int)
    for _, g in df.groupby('word'):
        lab[g.index.values] = cluster_senses(V[g.index.values], t, m)
    return lab, t


def subtask2(df, V, Dvec, cfg, language, labels=None):
    s2 = cfg['subtask2']
    X = unit(V)
    cos = np.array([X[i] @ unit(Dvec[w]) for i, w in enumerate(df['word'])])
    rank = pd.Series(cos, index=df.index).groupby(df['word']).rank(pct=True).values
    pred = (rank >= s2['rank_fallback_threshold']).astype(int)
    info = {'method': 'rank'}
    if s2['method'] == 'rank_or_cluster':
        cm = pd.Series(cos).groupby([df['word'].values, labels]).transform('mean').values
        t = float(s2['cluster_mean_threshold'])
        pred = (pred.astype(bool) | (cm >= t)).astype(int)
        info = {'method': 'rank_or_cluster', 'rank': s2['rank_fallback_threshold'], 'cluster_mean': t,
                'usages in whole-positive clusters': int((cm >= t).sum())}
    elif s2['method'] == 'local':
        from src.m2_llm_local import PROMPT_VERSION, cache_path, load_cache
        loc = s2['local']
        cache = load_cache(cache_path(loc['model']))
        miss = 0
        for i, r in enumerate(df.itertuples()):
            c = cache.get(f'{language}|{r.word}|{r.sentence_id}|{PROMPT_VERSION}')
            if c is None:
                miss += 1
            else:
                pred[i] = int(c['score'] >= float(loc['threshold']))
        info = {'method': 'local', 'model': loc['model'], 'threshold': loc['threshold'], 'missing': miss}
    return pred, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--language', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default=str(REPO / 'configs' / 'm2_final.yaml'))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    lang = a.language.upper()
    df = load_language(a.data, lang).reset_index(drop=True)
    key = hashlib.md5('|'.join(df['sentence_id'].astype(str)).encode()).hexdigest()[:8]
    V, Dvec = encode(df, cfg, REPO / 'vectors' / f'xllex_raw_{lang}_{key}.npz')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s1cfg = cfg['subtask1']
    lab, t = cluster(df, V, s1cfg['threshold_percentile'], s1cfg['min_cluster_size'])
    f1 = out / f'{lang}_subtask1.jsonl'
    write_subtask1(df.assign(_p=lab), '_p', f1)
    print(f'{lang}: {len(df)} usages, {df.word.nunique()} words, cut {t:.4f}, '
          f'clusters per word {pd.Series(lab).groupby(df.word.values).max().add(1).to_dict()}')
    f2 = None
    if Dvec:
        pred, info = subtask2(df, V, Dvec, cfg, lang, lab)
        f2 = out / f'{lang}_subtask2.jsonl'
        write_subtask2(df.assign(_q=pred), '_q', f2)
        print(f'Subtask 2: {info}; positive rate {pred.mean():.3f}')
    from src.scoring import make_submission_zip
    z = make_submission_zip(out / f'{lang}_submission.zip', lang, f1, f2)
    print(f'wrote {f1}' + (f', {f2}' if f2 else '') + f', {z}')


if __name__ == '__main__':
    main()
