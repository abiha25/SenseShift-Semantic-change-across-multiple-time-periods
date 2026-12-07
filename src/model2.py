"""
Model 2 (SenseShift, after A3): frozen XL-LEXEME + per-word clustering.

Everything runs from the saved vectors (vectors/xllex_raw.npz, src/m2_encode.py),
so a run takes seconds and is deterministic (no seeds, nothing trained).
The split, the official scorer and the evaluation script are the A3 ones.

Systems:
  m2_0     Model 2.0 = the floor. Exactly the A3 pretrained-baseline procedure
           (src/baselines.run_pretrained) with XL-LEXEME vectors instead of
           frozen XLM-R: one pooled distance grid (percentiles of all words'
           distances), absolute min cluster size m in {5,10,15,20,30},
           setting chosen per fold on the 9 non-test words ('combined').
  m2_final Model 2 final for Subtask 1: same grid as m2_0, setting chosen per
           fold on the 9 non-test words by mean 1a BCubed F1.
  m2_c1    C1 dominant + outlier clusters: cut set per word from that word's
           own distances, m relative to the word's size, a small cluster
           survives only if it is clearly tighter than its distance to the
           dominant cluster. Grid chosen per fold on the 9 non-test words
           ('combined', same rule as m2_0).
  m2_c2    C2 APD agreement: per word, the clustering (own-distance cut x
           relative m, or one cluster) whose JSD per period pair agrees best
           (Spearman) with that word's own APD per pair. Label-free.
  m2_c1c2  C1 grid, but the setting is chosen per word by APD agreement (C2).

Subtask 2 and graded change are the same in every system (cosine to the
definition -> within-word rank -> threshold tuned on the 9 non-test words;
APD), so the clustering is the only difference. Subtask 2 methods are in a separate step.

    python -m src.model2 --systems m2_0 m2_c1 m2_c2 m2_c1c2
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language, write_subtask1, write_subtask2  # noqa: E402
from src import classical_baseline as cb  # noqa: E402
from src import pretrained_baseline as pb  # noqa: E402
from src.baselines import apd_scores, select_clustering, selection_words, tune_threshold  # noqa: E402
from src.config import load_config, make_run_dir, save_run_config  # noqa: E402
from src.evaluate import evaluate_predictions, write_graded  # noqa: E402
from src.proposed import score_change  # noqa: E402
from src.splits import load_splits  # noqa: E402

# ---------------------------------------------------------------------------
# Grids (listed in EXPERIMENTS.md)
# ---------------------------------------------------------------------------
C1_PCT = (10, 20, 30, 50)          # cut = p-th percentile of the word's OWN pairwise distances
C1_REL_M = (0.03, 0.05, 0.08)      # m_small = max(3, ceil(r * n_usages))
C1_DELTA = (0.10, 0.20, 0.30)      # keep if (d(C, dominant) - d_within(C)) / d_word >= delta
C2_PCT = (5, 10, 20, 30, 40, 50)
C2_REL_M = (0.03, 0.05, 0.10, 0.15)
MIN_ABS = 3


# ---------------------------------------------------------------------------
# Per-word clustering
# ---------------------------------------------------------------------------
def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-12)


def cos_dist(Vw):
    X = unit(Vw)
    D = np.clip(1.0 - X @ X.T, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    return D


def relabel_by_size(lab):
    vals, counts = np.unique(lab, return_counts=True)
    order = vals[np.argsort(-counts, kind='stable')]
    remap = {c: k for k, c in enumerate(order)}
    return np.array([remap[c] for c in lab], dtype=int)


def assign_to_kept(X, raw, keep):
    """Usages outside the kept clusters go to the most similar kept centroid."""
    out = raw.copy()
    if len(keep) == 1:
        out[:] = keep[0]
        return relabel_by_size(out)
    cents = unit(np.vstack([X[raw == c].mean(0) for c in keep]))
    move = ~np.isin(raw, keep)
    if move.any():
        out[move] = np.asarray(keep)[np.argmax(X[move] @ cents.T, axis=1)]
    return relabel_by_size(out)


class WordTree:
    """Average-linkage tree of one word, built once and cut many times."""

    def __init__(self, Vw):
        self.X = unit(np.asarray(Vw, dtype=np.float64))
        self.D = cos_dist(self.X)
        self.n = len(self.X)
        iu = np.triu_indices(self.n, 1)
        self.d = self.D[iu]
        self.d_mean = float(self.d.mean()) if len(self.d) else 1.0
        self.Z = linkage(squareform(self.D, checks=False), method='average') if self.n > 1 else None

    def raw_cut(self, pct):
        if self.n < 2:
            return np.ones(self.n, dtype=int)
        t = float(np.percentile(self.d, pct))
        return fcluster(self.Z, t=t, criterion='distance')

    def agglo_rel_m(self, pct, rel_m):
        """Plain A3 rule (small clusters merged into the nearest large one), but
        cut and m set from this word's own distances and size."""
        raw = self.raw_cut(pct)
        m = max(MIN_ABS, math.ceil(rel_m * self.n))
        sizes = pd.Series(raw).value_counts()
        keep = [int(c) for c, k in sizes.items() if k >= m]
        if not keep:
            return np.zeros(self.n, dtype=int)
        return assign_to_kept(self.X, raw, keep)

    def dominant_outlier(self, pct, rel_m, delta):
        """C1: the dominant cluster is never split; any other cluster of at least
        m_small usages survives only if it is clearly tighter than its distance
        to the dominant cluster (separation relative to the word's mean distance)."""
        raw = self.raw_cut(pct)
        m = max(MIN_ABS, math.ceil(rel_m * self.n))
        sizes = pd.Series(raw).value_counts()
        dom = int(sizes.index[0])
        dmask = raw == dom
        keep = [dom]
        for c, k in sizes.items():
            c = int(c)
            if c == dom or k < m:
                continue
            cm = raw == c
            Dc = self.D[np.ix_(cm, cm)]
            within = Dc.sum() / max(k * (k - 1), 1)
            cross = float(self.D[np.ix_(cm, dmask)].mean())
            if (cross - within) / max(self.d_mean, 1e-9) >= delta:
                keep.append(c)
        return assign_to_kept(self.X, raw, keep)


def c1_grid():
    return list(itertools.product(C1_PCT, C1_REL_M, C1_DELTA))


def c2_grid():
    return [('one',)] + list(itertools.product(C2_PCT, C2_REL_M))


# ---------------------------------------------------------------------------
# APD agreement (C2): label-free choice per word
# ---------------------------------------------------------------------------
def apd_by_pair(df, V):
    rows = apd_scores(df, V)
    return {(r['word'], r['period1'], r['period2']): r['score'] for r in rows}


def apd_agreement(dfw, word, lab, apd):
    if lab.max() == 0:
        return 0.0                                   # constant JSD: no ranking at all
    rows = score_change(dfw, {word: lab})
    j = [r['jsd'] for r in rows]
    a = [apd[(word, r['period1'], r['period2'])] for r in rows]
    if len(set(np.round(j, 12))) < 2:
        return 0.0
    rho = spearmanr(j, a).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def pick_by_apd(dfw, word, candidates, apd):
    """candidates: list of (setting, labels). Highest agreement wins; ties go to
    fewer clusters, then to the earlier setting (grid order)."""
    scored = [(apd_agreement(dfw, word, lab, apd), -int(lab.max() + 1), -i, s, lab)
              for i, (s, lab) in enumerate(candidates)]
    best = max(scored, key=lambda x: x[:3])
    return best[3], best[4], best[0]


# ---------------------------------------------------------------------------
# Shared pieces: Subtask 2 and graded change are identical in every system
# ---------------------------------------------------------------------------
def subtask2_rank(df, V, Dvec, folds):
    X = unit(V)
    cos = np.array([X[i] @ unit(Dvec[w]) for i, w in enumerate(df['word'])])
    rank = pd.Series(cos, index=df.index).groupby(df['word']).rank(pct=True).values
    y, w_all = df['target_sense'].values, df['word'].values
    pred, thr = np.zeros(len(df), dtype=int), {}
    for fold in folds:
        test, sel = fold['test'][0], selection_words(fold)
        tr, te = np.isin(w_all, sel), w_all == test
        q = tune_threshold(y[tr], rank[tr], w_all[tr])
        pred[te] = (rank[te] >= q).astype(int)
        thr[test] = q
    return pred, thr


def save_run(cfg, df, name, description, labels, s2_pred, graded, selection, verbose=False):
    run_cfg = copy.deepcopy(cfg)
    run_dir = make_run_dir(run_cfg, f'model2_{name}')
    save_run_config(run_cfg, run_dir, extra={'system': name, 'description': description})
    lang = cfg['data']['language']
    col = np.zeros(len(df), dtype=int)
    for w, g in df.groupby('word'):
        col[g.index.values] = np.asarray(labels[w], dtype=int)
    s1 = run_dir / f'{lang}_subtask1.jsonl'
    write_subtask1(df.assign(_p=col), '_p', s1)
    s2 = run_dir / f'{lang}_subtask2.jsonl'
    write_subtask2(df.assign(_p=np.asarray(s2_pred, dtype=int)), '_p', s2)
    gr = write_graded(graded, run_dir / f'{lang}_graded_change.jsonl')
    (run_dir / 'selection.json').write_text(json.dumps(selection, indent=2, ensure_ascii=False,
                                                       default=str), encoding='utf-8')
    # per-word cluster files (hand-over item for Step 3)
    clu = df[['word', 'sentence_id', 'period_label']].assign(cluster=col)
    clu.to_csv(run_dir / 'clusters_per_usage.csv', index=False, encoding='utf-8')
    res = evaluate_predictions(s1, s2, gr, name=name, out_dir=run_dir,
                               config=cfg.get('_config_file'), subgroups=True, verbose=verbose)
    return run_dir, res


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------
def choose_on_nine(df, grid_labels, folds, scorer, objective):
    """grid_labels: {setting: {word: labels}}. Same per-fold rule as A3."""
    configs = list(grid_labels)
    gs = pd.DataFrame([{'config': c, **{f'f1_{w}': scorer.f1(w, grid_labels[c][w]) for w in scorer.words}}
                       for c in configs])
    single = {w: scorer.f1(w, np.zeros(int((df['word'] == w).sum()), int)) for w in scorer.words}
    return select_clustering(grid_labels, gs, scorer, single, folds, objective)


def run_m2_0(cfg, df, V, folds, scorer, objective=None):
    cl = cfg['clustering']
    objective = objective or cl['selection_objective']
    thresholds = pb.quantile_thresholds(df, V, tuple(cl['threshold_percentiles']))
    grid = pb.cluster_all_words(df, V, thresholds, cl['min_cluster_sizes'])
    labels, chosen = choose_on_nine(df, grid, folds, scorer, objective)
    return labels, {'procedure': 'A3 pretrained baseline (pooled thresholds, absolute m)',
                    'distance_thresholds': thresholds, 'min_cluster_sizes': cl['min_cluster_sizes'],
                    'objective': objective, 'per_test_word': chosen}


def run_c1(cfg, df, V, folds, scorer, trees, objective=None):
    objective = objective or cfg['clustering']['selection_objective']
    grid = {s: {w: trees[w].dominant_outlier(*s) for w in trees} for s in c1_grid()}
    labels, chosen = choose_on_nine(df, grid, folds, scorer, objective)
    return labels, {'procedure': 'C1 dominant + outlier, setting chosen on the 9 non-test words',
                    'grid (pct, rel_m, delta)': c1_grid(),
                    'objective': objective, 'per_test_word': chosen}


def run_relm(cfg, df, V, folds, scorer, trees):
    """C5: A3 agglomerative rule, but cut and m set from each word's own
    distances and size (the 'absolute m = 30' fix alone)."""
    grid = {s: {w: trees[w].agglo_rel_m(*s) for w in trees} for s in c2_grid() if s != ('one',)}
    obj = cfg['clustering']['selection_objective']
    labels, chosen = choose_on_nine(df, grid, folds, scorer, obj)
    return labels, {'procedure': 'C5 per-word cut + relative m, chosen on the 9 non-test words',
                    'grid (pct, rel_m)': [s for s in c2_grid() if s != ('one',)],
                    'objective': obj, 'per_test_word': chosen}


def run_c2(df, V, trees, apd, family):
    labels, chosen = {}, {}
    for w, g in df.groupby('word'):
        t = trees[w]
        if family == 'c2':
            cands = [(s, np.zeros(t.n, dtype=int) if s == ('one',) else t.agglo_rel_m(*s)) for s in c2_grid()]
        else:  # c1c2
            cands = [(('one',), np.zeros(t.n, dtype=int))] + [(s, t.dominant_outlier(*s)) for s in c1_grid()]
        s, lab, agr = pick_by_apd(g, w, cands, apd)
        labels[w] = lab
        chosen[w] = {'setting': s, 'apd_agreement_rho': agr, 'n_clusters': int(lab.max() + 1)}
    return labels, {'procedure': f'{family}: per-word setting chosen by APD agreement (label-free)',
                    'per_test_word': chosen}


DESCRIPTIONS = {
    'm2_0': 'Model 2.0: frozen XL-LEXEME (raw spelling) + A3 pretrained-baseline clustering',
    'm2_c1': 'Model 2 C1: frozen XL-LEXEME + dominant/outlier per-word clustering',
    'm2_c2': 'Model 2 C2: frozen XL-LEXEME + per-word APD-agreement clustering',
    'm2_c1c2': 'Model 2 C1+C2: dominant/outlier grid chosen per word by APD agreement',
    'm2_final': 'Model 2 final (Subtask 1): frozen XL-LEXEME + agglomerative, setting chosen on the 9 non-test words by 1a F1',
    'm2_c1_1a': 'Model 2 C4: C1 with the setting chosen on 1a only (9 non-test words)',
    'm2_relm': 'Model 2 C5: per-word cut + relative m (A3 rule otherwise)',
}


def load_vectors(path, df):
    z = np.load(path, allow_pickle=False)
    if list(z['sentence_id']) != list(df['sentence_id'].astype(str)):
        raise ValueError('vector rows do not match the data order')
    return z['V'].astype(np.float64), dict(zip([str(w) for w in z['D_words']], z['D'].astype(np.float64)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(REPO / 'configs' / 'default.yaml'))
    ap.add_argument('--vectors', default=str(REPO / 'vectors' / 'xllex_raw.npz'))
    ap.add_argument('--systems', nargs='+', default=['m2_0', 'm2_c1', 'm2_c2', 'm2_c1c2', 'm2_c1_1a', 'm2_relm'])
    ap.add_argument('--results-dir', default=None, help='override output.results_dir (for tests)')
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.results_dir:
        cfg['output']['results_dir'] = a.results_dir
    cfg['model']['frozen_encoder'] = 'pierluigic/xl-lexeme'
    cfg['model']['layer'] = -1
    cfg['preprocessing']['spelling_normalisation'] = False
    cfg['preprocessing']['lowercase'] = False
    cfg['training']['enabled'] = False
    data_dir = str(REPO / cfg['data']['data_dir'])
    df = load_language(data_dir, cfg['data']['language']).reset_index(drop=True)
    folds = load_splits(str(REPO / cfg['split']['file']), df)['folds']
    V, Dvec = load_vectors(a.vectors, df)
    gold1 = f"{data_dir}/{cfg['data']['language']}/subtask1.jsonl"
    scorer = cb.FastScorer(df, gold1)
    trees = {w: WordTree(V[g.index.values]) for w, g in df.groupby('word')}
    apd = apd_by_pair(df, V)
    graded = apd_scores(df, V)
    s2_pred, s2_thr = subtask2_rank(df, V, Dvec, folds)
    out = {}
    for name in a.systems:
        if name == 'm2_0':
            labels, sel = run_m2_0(cfg, df, V, folds, scorer)
        elif name == 'm2_c1':
            labels, sel = run_c1(cfg, df, V, folds, scorer, trees)
        elif name == 'm2_final':
            labels, sel = run_m2_0(cfg, df, V, folds, scorer, objective='1a')
        elif name == 'm2_c1_1a':
            labels, sel = run_c1(cfg, df, V, folds, scorer, trees, objective='1a')
        elif name == 'm2_relm':
            labels, sel = run_relm(cfg, df, V, folds, scorer, trees)
        elif name in ('m2_c2', 'm2_c1c2'):
            labels, sel = run_c2(df, V, trees, apd, name.split('_')[1])
        else:
            raise ValueError(name)
        sel.update({'encoder': 'pierluigic/xl-lexeme (frozen, raw spelling, original case)',
                    'pooling': 'target_mean, last layer, <t></t> markers excluded',
                    'subtask2': 'cosine(usage, definition) -> within-word rank -> threshold on 9 words',
                    'subtask2_rank_threshold': s2_thr})
        run_dir, res = save_run(cfg, df, name, DESCRIPTIONS[name], labels, s2_pred, graded, sel)
        sc = res['scores']
        out[name] = str(run_dir)
        print(f"{name:8s} 1a {sc.get('1a_bcubed_f1', float('nan')):.3f}  1b {sc.get('1b_spearman', float('nan')):.3f}"
              f"  S2 {sc.get('2_macro_f1', float('nan')):.3f}  clusters "
              f"{ {w: int(l.max() + 1) for w, l in labels.items()} }  -> {run_dir.name}")
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
