"""
Model 2, Subtask 2 variants. Subtask 1 labels are Model 2 final's (same in every run),
so only Subtask 2 differs. Scored with the official scorer under the A3 nested split.

  s0_rank     floor: XL-LEXEME usage-definition cosine -> within-word rank -> threshold
              tuned on the 9 non-test words (0.545)
  s1_gmm      per-word calibration: 2-component Gaussian mixture on the word's own
              cosines; usages in the high component are 1 (label-free per word)
  s2_cluster  cluster-level smoothing: score = mean of the usage's cosine rank and its
              Model 2 cluster's mean cosine rank, then a rank threshold tuned on 9 words
  s4_local    open-weight LLM on a local GPU (src/m2_llm_local.py cache):
              score = logp(YES) - logp(NO); threshold tuned on the 9 non-test words.
  s4_local_zs same scores, zero-shot rule score > 0 (nothing tuned).
  s5_rank_or_cluster  s0 OR "the usage's Model 2 cluster has a high mean cosine to the
              definition", so a dominant cluster that matches the definition is positive as a
              whole; both thresholds tuned on the 9 non-test words.

    python -m src.m2_subtask2                     # all variants that can run
    python -m src.m2_subtask2 --systems s4_local s4_local_zs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language  # noqa: E402
from src.baselines import apd_scores, selection_words, tune_threshold  # noqa: E402
from src.config import load_config  # noqa: E402
from src.model2 import load_vectors, save_run, unit  # noqa: E402
from src.splits import load_splits  # noqa: E402

FINAL_S1 = REPO / 'results' / 'runs' / '20261207-151211_model2_m2_final_seed42'


def cosines(df, V, Dvec):
    X = unit(V)
    return np.array([X[i] @ unit(Dvec[w]) for i, w in enumerate(df['word'])])


def within_word_rank(df, s):
    return pd.Series(s, index=df.index).groupby(df['word']).rank(pct=True).values


def rank_threshold(df, score, folds):
    y, w = df['target_sense'].values, df['word'].values
    pred, thr = np.zeros(len(df), dtype=int), {}
    for fold in folds:
        test, sel = fold['test'][0], selection_words(fold)
        tr, te = np.isin(w, sel), w == test
        q = tune_threshold(y[tr], score[tr], w[tr])
        pred[te] = (score[te] >= q).astype(int)
        thr[test] = q
    return pred, thr


def gmm_per_word(df, cos):
    from sklearn.mixture import GaussianMixture
    pred, info = np.zeros(len(df), dtype=int), {}
    for w, g in df.groupby('word'):
        x = cos[g.index.values].reshape(-1, 1)
        gm = GaussianMixture(2, random_state=0, n_init=5).fit(x)
        hi = int(np.argmax(gm.means_.ravel()))
        p = gm.predict_proba(x)[:, hi]
        pred[g.index.values] = (p >= 0.5).astype(int)
        info[w] = {'means': gm.means_.ravel().round(4).tolist(), 'weights': gm.weights_.round(3).tolist(),
                   'pred_positive_rate': float((p >= 0.5).mean())}
    return pred, info


def cluster_smoothed(df, cos, labels):
    r = within_word_rank(df, cos)
    cm = pd.Series(cos).groupby([df['word'].values, labels]).transform('mean').values
    return 0.5 * r + 0.5 * within_word_rank(df, cm)


def rank_or_cluster(df, cos, labels, folds, rank_grid=None, q_grid=range(50, 99, 4)):
    """s5: positive if the usage is in the word's top rank fraction OR its cluster's mean
    cosine to the definition is high (a whole dominant-sense cluster can be positive).
    Both thresholds are chosen per fold on the 9 non-test words."""
    from sklearn.metrics import f1_score
    y, w = df['target_sense'].values, df['word'].values
    rank = within_word_rank(df, cos)
    cm = pd.Series(cos).groupby([w, labels]).transform('mean').values
    rank_grid = rank_grid or [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]
    grid = [(r, t) for r in rank_grid for t in np.unique(np.round(np.percentile(cm, list(q_grid)), 4))]

    def macro(p, words):
        return np.mean([f1_score(y[w == x], p[w == x], average='macro', zero_division=0) for x in words])

    pred, chosen = np.zeros(len(df), dtype=int), {}
    for fold in folds:
        test, sel = fold['test'][0], selection_words(fold)
        best = max(grid, key=lambda g: macro(((rank >= g[0]) | (cm >= g[1])).astype(int), sel))
        te = w == test
        pred[te] = ((rank[te] >= best[0]) | (cm[te] >= best[1])).astype(int)
        chosen[test] = [float(best[0]), float(best[1])]
    return pred, chosen


def local_scores(df, model):
    from src.m2_llm_local import PROMPT_VERSION, cache_path, load_cache
    cache = load_cache(cache_path(model))
    score = np.full(len(df), np.nan)
    for i, r in enumerate(df.itertuples()):
        c = cache.get(f'SV|{r.word}|{r.sentence_id}|{PROMPT_VERSION}')
        if c is not None:
            score[i] = c['score']
    return score


def threshold_raw(df, score, folds):
    """Threshold on the raw score, tuned per fold on the 9 non-test words."""
    y, w = df['target_sense'].values, df['word'].values
    pred, thr = np.zeros(len(df), dtype=int), {}
    for fold in folds:
        test, sel = fold['test'][0], selection_words(fold)
        tr, te = np.isin(w, sel), w == test
        grid = np.unique(np.round(np.percentile(score[tr], np.arange(2, 99, 2)), 4))
        t = tune_threshold(y[tr], score[tr], w[tr], grid)
        pred[te] = (score[te] >= t).astype(int)
        thr[test] = t
    return pred, thr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', nargs='+', default=['s0_rank', 's1_gmm', 's2_cluster', 's4_local', 's4_local_zs'])
    ap.add_argument('--local-model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--vectors', default=str(REPO / 'vectors' / 'xllex_raw.npz'))
    a = ap.parse_args(argv)
    cfg = load_config(str(REPO / 'configs' / 'default.yaml'))
    data_dir = str(REPO / cfg['data']['data_dir'])
    df = load_language(data_dir, 'SV').reset_index(drop=True)
    folds = load_splits(str(REPO / cfg['split']['file']), df)['folds']
    V, Dvec = load_vectors(a.vectors, df)
    clu = pd.read_csv(FINAL_S1 / 'clusters_per_usage.csv', encoding='utf-8')
    if list(clu['sentence_id'].astype(str)) != list(df['sentence_id'].astype(str)):
        raise ValueError('cluster file does not match the data order')
    labels_arr = clu['cluster'].values
    labels = {w: labels_arr[g.index.values] for w, g in df.groupby('word')}
    graded = apd_scores(df, V)
    cos = cosines(df, V, Dvec)
    s0, thr0 = rank_threshold(df, within_word_rank(df, cos), folds)

    for name in a.systems:
        if name == 's0_rank':
            pred, info = s0, {'rank_threshold': thr0}
        elif name == 's1_gmm':
            pred, info = gmm_per_word(df, cos)
        elif name == 's2_cluster':
            pred, info = rank_threshold(df, cluster_smoothed(df, cos, labels_arr), folds)
            info = {'threshold': info}
        elif name == 's5_rank_or_cluster':
            pred, info = rank_or_cluster(df, cos, labels_arr, folds)
            info = {'rank, cluster-mean cosine thresholds': info}
        elif name in ('s4_local', 's4_local_zs'):
            sc = local_scores(df, a.local_model)
            if np.isnan(sc).any():
                print(f'{name}: {int(np.isnan(sc).sum())} usages have no local LLM score; '
                      f'run python -m src.m2_llm_local --model {a.local_model} first')
                continue
            if name == 's4_local':
                pred, info = threshold_raw(df, sc, folds)
                info = {'model': a.local_model, 'threshold': info}
            else:
                pred, info = (sc > 0).astype(int), {'model': a.local_model, 'rule': 'score > 0'}
        else:
            raise ValueError(name)
        sel = {'subtask1': f'labels from {FINAL_S1.name}', 'subtask2_method': name, 'subtask2_info': info}
        tag = name if not name.startswith('s4') else f"{name}_{a.local_model.split('/')[-1]}"
        run_dir, res = save_run(cfg, df, f'm2_final_{tag}', f'Model 2 final, Subtask 2 = {name}',
                                labels, pred, graded, sel)
        sc = res['scores']
        print(f"{name:11s} S2 {sc['2_macro_f1']:.3f}  (1a {sc['1a_bcubed_f1']:.3f}, 1b {sc['1b_spearman']:.3f})"
              f"  -> {run_dir.name}")


if __name__ == '__main__':
    main()
