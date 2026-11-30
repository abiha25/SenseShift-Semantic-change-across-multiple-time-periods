"""
Error analysis for SemEval-2027 Task 3 (Section 9 of the report).

Works on ANY system's prediction files (official jsonl format), so Baseline A
and Baseline B are analysed with exactly the same code.

    python -m src.error_analysis --data data --system A_combined \
        --s1 results/classical/SV_subtask1_combined.jsonl \
        --s2 results/classical/SV_subtask2_LR_rank_thr_0.5.jsonl \
        --out results/error_analysis

Outputs (CSV) in <out>/<system>_*.csv :
    s1_by_word          B3 P/R/F1 per word, number of predicted vs gold senses
    s1_by_rarity        per-usage B3 recall/precision by rarity of the gold sense
    s1_by_period        per-usage B3 F1 per period (all words pooled, and by era)
    s1b_pairs           gold vs predicted JSD and their rank error per word-period pair
    s1b_by_word         mean gold/pred JSD and within-word rank agreement
    s2_by_word          TP/FP/FN/TN, precision, recall, F1, positive rates
    s2_by_period        gold vs predicted positive rate and recall per period
    s2_examples         a fixed-seed sample of false positives and false negatives

Assignment 3 (Person 3): tag the errors of EVERY run automatically, with the
categories fixed in ERROR_CATEGORIES.md, count them per system and seed, and
export an example table:

    python -m src.error_analysis tag
        -> results/error_analysis/error_counts.csv            one row per run
           results/error_analysis/error_counts_seed_mean.csv  mean per system
           results/error_analysis/error_examples.csv          target, prediction, gold, explanation
           results/error_analysis/main_seed42_*.csv           every tagged item of the main run

Per-usage B3 uses the FIRST gold sense only (13.2% of usages have several
senses; this is a diagnostic, the official score in Section 8 uses the full
extended BCubed).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data_loader import load_language
from src.scoring import score_1a, score_1b, score_2

ERA_OF = lambda p: 'historical' if int(p[:4]) < 1950 else 'modern'
RARE_SHARE = 0.10          # a gold sense with < 10% of a word's usages is "rare"


def _read(path):
    with open(path, encoding='utf-8') as fh:
        return [json.loads(l) for l in fh if l.strip()]


def attach_predictions(df, s1_file=None, s2_file=None):
    df = df.copy()
    if s1_file:
        p = {(r['word'], r['sentence_id']): r['label'] for r in _read(s1_file)}
        df['pred_cluster'] = [p[(w, s)][0] for w, s in zip(df['word'], df['sentence_id'])]
    if s2_file:
        p = {(r['word'], r['sentence_id']): r['label'] for r in _read(s2_file)}
        df['pred_s2'] = [int(p[(w, s)]) for w, s in zip(df['word'], df['sentence_id'])]
    df['era'] = df['period_label'].map(ERA_OF)
    df['gold1'] = df['senses'].apply(lambda s: int(s[0]))
    return df


# ----------------------------------------------------------------------------
# Subtask 1a
# ----------------------------------------------------------------------------
def per_usage_b3(g):
    """Per-usage B3 precision/recall inside one word (first gold sense)."""
    gold, pred = g['gold1'].values, g['pred_cluster'].values
    same_g = gold[:, None] == gold[None, :]
    same_p = pred[:, None] == pred[None, :]
    both = same_g & same_p
    prec = both.sum(1) / same_p.sum(1)          # includes the usage itself
    rec = both.sum(1) / same_g.sum(1)
    out = g[['word', 'sentence_id', 'period_label', 'era']].copy()
    out['b3_p'], out['b3_r'] = prec, rec
    out['b3_f'] = 2 * prec * rec / (prec + rec)
    share = g['gold1'].map(g['gold1'].value_counts(normalize=True))
    out['gold_share'] = share.values
    out['rarity'] = np.where(g['gold1'].values == g['gold1'].mode()[0], 'dominant',
                             np.where(share.values < RARE_SHARE, 'rare (<10%)', 'minor (>=10%)'))
    return out


def s1_tables(df, s1_file, gold_s1):
    res = score_1a(s1_file, gold_s1)
    by_word = pd.DataFrame({
        w: {'B3_P': v['precision'], 'B3_R': v['recall'], 'B3_F1': v['fcubed'],
            'n_usages': int((df.word == w).sum()),
            'gold_senses': df[df.word == w]['gold1'].nunique(),
            'pred_clusters': df[df.word == w]['pred_cluster'].nunique(),
            'dominant_gold_share': df[df.word == w]['gold1'].value_counts(normalize=True).iloc[0]}
        for w, v in res['per_word'].items()}).T
    pu = pd.concat([per_usage_b3(g) for _, g in df.groupby('word')])
    by_rarity = pu.groupby('rarity').agg(n=('b3_f', 'size'), b3_p=('b3_p', 'mean'),
                                         b3_r=('b3_r', 'mean'), b3_f=('b3_f', 'mean'))
    by_rarity['share_of_usages'] = by_rarity['n'] / by_rarity['n'].sum()
    by_period = pu.groupby('period_label').agg(n=('b3_f', 'size'), b3_p=('b3_p', 'mean'),
                                               b3_r=('b3_r', 'mean'), b3_f=('b3_f', 'mean'))
    return res, by_word, by_rarity, by_period, pu


# ----------------------------------------------------------------------------
# Subtask 1b
# ----------------------------------------------------------------------------
def s1b_tables(s1_file, gold_s1):
    r = score_1b(s1_file, gold_s1)
    rows = []
    for k in sorted(r['gold_jsd']):
        w, p1, p2 = k.rsplit('_', 2)
        rows.append({'word': w, 'period_from': p1, 'period_to': p2,
                     'cross_era': ERA_OF(p1) != ERA_OF(p2),
                     'gold_jsd': r['gold_jsd'][k], 'pred_jsd': r['pred_jsd'][k]})
    pairs = pd.DataFrame(rows)
    # ranks over all 60 pairs, as the official Spearman does
    pairs['gold_rank_pct'] = pairs['gold_jsd'].rank(pct=True)
    pairs['pred_rank_pct'] = pairs['pred_jsd'].rank(pct=True)
    pairs['rank_error'] = (pairs['pred_rank_pct'] - pairs['gold_rank_pct']).abs()

    def within(g):
        if g['pred_jsd'].nunique() < 2 or len(g) < 3:
            return np.nan
        return spearmanr(g['gold_jsd'], g['pred_jsd'])[0]

    by_word = pairs.groupby('word').agg(
        n_pairs=('gold_jsd', 'size'), gold_mean=('gold_jsd', 'mean'),
        pred_mean=('pred_jsd', 'mean'), mean_rank_error=('rank_error', 'mean'))
    by_word['within_word_rho'] = pairs.groupby('word').apply(within)
    return r, pairs, by_word


# ----------------------------------------------------------------------------
# Subtask 2
# ----------------------------------------------------------------------------
def s2_tables(df, s2_file, gold_s2, n_examples=4, seed=42):
    res = score_2(s2_file, gold_s2)
    y, p = df['target_sense'].values, df['pred_s2'].values
    rows = {}
    for w, g in df.groupby('word'):
        y_, p_ = g['target_sense'].values, g['pred_s2'].values
        tp, fp = int(((y_ == 1) & (p_ == 1)).sum()), int(((y_ == 0) & (p_ == 1)).sum())
        fn, tn = int(((y_ == 1) & (p_ == 0)).sum()), int(((y_ == 0) & (p_ == 0)).sum())
        rows[w] = {'gold_pos_rate': y_.mean(), 'pred_pos_rate': p_.mean(), 'TP': tp, 'FP': fp,
                   'FN': fn, 'TN': tn, 'precision': tp / max(tp + fp, 1),
                   'recall': tp / max(tp + fn, 1), 'F1': res['per_word'][w]}
    by_word = pd.DataFrame(rows).T
    by_period = df.groupby('period_label').apply(lambda g: pd.Series({
        'n': len(g), 'gold_pos_rate': g['target_sense'].mean(), 'pred_pos_rate': g['pred_s2'].mean(),
        'recall_of_positives': (g['pred_s2'][g['target_sense'] == 1]).mean()
        if (g['target_sense'] == 1).any() else np.nan}))
    rng = np.random.default_rng(seed)
    ex = []
    for kind, mask in [('false_positive', (y == 0) & (p == 1)), ('false_negative', (y == 1) & (p == 0))]:
        sub = df[mask]
        take = sub.sample(min(n_examples * 3, len(sub)), random_state=int(rng.integers(1e6)))
        for _, r in take.iterrows():
            a, b = int(r['start_fixed']), int(r['end_fixed'])
            ex.append({'type': kind, 'word': r['word'], 'period': r['period_label'],
                       'snippet': (r['text'][max(0, a - 70):a] + '[[' + r['text'][a:b] + ']]'
                                   + r['text'][b:b + 70]).replace('\n', ' ')})
    return res, by_word, by_period, pd.DataFrame(ex)


# ----------------------------------------------------------------------------
# Assignment 3: automatic error tagging over every run (ERROR_CATEGORIES.md)
# ----------------------------------------------------------------------------
# The rules and thresholds below were fixed in ERROR_CATEGORIES.md before any
# example was inspected. Do not tune them on the counts.
DOMINANT_SHARE = 0.60       # over_split_dominant: dominant sense covers >= 60% of usages
ERA_PURITY = 0.90           # era_driven_cluster: >= 90% of the cluster from one era
ERA_MIN_CLUSTER = 5         #   ... cluster has >= 5 usages
ERA_OTHER_SHARE = 0.20      #   ... its majority sense has >= 20% of usages in the other era
RARE_MIN_USAGES = 2         # merged_rare_sense: rare sense (< RARE_SHARE) with >= 2 usages
MERGED_SHARE = 0.50         #   ... > 50% of its usages sit in clusters of another sense
OCR_BAD_TOKENS = 0.15       # ocr_damaged: >= 15% of tokens look damaged
RANK_GAP = 0.25             # 1b: |pred rank pct - gold rank pct| >= 0.25
RATE_GAP = 0.20             # Subtask 2: |pred positive rate - gold positive rate| > 0.20
MAIN_SYSTEM = 'proposed_ft_syn_sv'
EXAMPLE_SEED, EXAMPLES_PER_CATEGORY = 42, 3

CATS_1A = ['over_split_dominant', 'era_driven_cluster', 'merged_rare_sense',
           'multi_sense_usage', 'ocr_damaged', 'other_misplaced']
CATS_1B = ['tied_zero_single_cluster', 'tied_zero_other', 'cross_era_over',
           'cross_era_under', 'within_era_over', 'within_era_under']
CATS_2 = ['false_positive', 'false_negative', 'positive_rate_over',
          'positive_rate_under', 'single_class_word']

_LETTERS = 'A-Za-zÅÄÖåäöÉéÜü'
_OK_TOKEN = re.compile(rf'^[{_LETTERS}0-9.,;:!?\'"()\[\]\-–—/&%§*+=]+$')


def ocr_damaged(text):
    """True if >= OCR_BAD_TOKENS of the whitespace tokens look OCR-damaged:
    a character outside letters/digits/ordinary punctuation, or letters and
    digits mixed in one token."""
    toks = str(text).split()
    if not toks:
        return False
    bad = sum(1 for t in toks
              if not _OK_TOKEN.match(t)
              or (re.search(rf'[{_LETTERS}]', t) and re.search(r'\d', t)))
    return bad / len(toks) >= OCR_BAD_TOKENS


def _snippet(r, width=70):
    a, b = int(r['start_fixed']), int(r['end_fixed'])
    t = str(r['text'])
    return (t[max(0, a - width):a] + '[[' + t[a:b] + ']]' + t[b:b + width]).replace('\n', ' ')


def _majority(series):
    """Most frequent value; ties broken by the smallest value (deterministic)."""
    vc = series.value_counts()
    return int(min(vc.index[vc == vc.max()]))


def tag_1a(df, word_scores):
    """Tag Subtask 1a errors. df: usages with pred_cluster, gold1, senses, era.
    word_scores: {word: (system_f1, one_cluster_f1)}.
    Returns (usage_tags, word_flags): usage_tags has one row per tagged usage."""
    rows, flags = [], []
    for w, g in df.groupby('word', sort=True):
        g = g.copy()
        maj = {c: _majority(gc['gold1']) for c, gc in g.groupby('pred_cluster')}
        g['cluster_sense'] = g['pred_cluster'].map(maj)
        g['misplaced'] = g['cluster_sense'] != g['gold1']
        tags = {i: set() for i in g.index}
        share = g['gold1'].value_counts(normalize=True)
        dominant, dom_share = _majority(g['gold1']), float(share.max())
        n_clusters = g['pred_cluster'].nunique()
        f1, one = word_scores.get(w, (np.nan, np.nan))
        over_split = bool(dom_share >= DOMINANT_SHARE and n_clusters >= 2 and f1 < one)
        if over_split:
            # the dominant sense's home cluster holds most of its usages; every
            # dominant-sense usage outside it was split off (amended rule, see
            # ERROR_CATEGORIES.md: "misplaced" alone misses a pure split)
            dom = g[g['gold1'] == dominant]
            home = _majority(dom['pred_cluster'])
            for i in dom.index[dom['pred_cluster'] != home]:
                tags[i].add('over_split_dominant')
        n_era_clusters = 0
        if g['era'].nunique() == 2:
            for c, gc in g.groupby('pred_cluster'):
                if len(gc) < ERA_MIN_CLUSTER:
                    continue
                era_share = gc['era'].value_counts(normalize=True)
                if era_share.max() < ERA_PURITY:
                    continue
                s, cl_era = maj[c], era_share.idxmax()
                sense_usages = g[g['gold1'] == s]
                if (sense_usages['era'] != cl_era).mean() >= ERA_OTHER_SHARE:
                    n_era_clusters += 1
                    for i in gc.index[gc['gold1'] == s]:
                        tags[i].add('era_driven_cluster')
        n_merged = 0
        for s, sh in share.items():
            us = g[g['gold1'] == s]
            if sh < RARE_SHARE and len(us) >= RARE_MIN_USAGES and us['misplaced'].mean() > MERGED_SHARE:
                n_merged += 1
                for i in us.index[us['misplaced']]:
                    tags[i].add('merged_rare_sense')
        for i, r in g[g['misplaced']].iterrows():
            if len(r['senses']) >= 2 and r['cluster_sense'] in [int(x) for x in r['senses'][1:]]:
                tags[i].add('multi_sense_usage')
            if r.get('offset_status', 'ok') != 'ok' or ocr_damaged(r['text']):
                tags[i].add('ocr_damaged')
            if not tags[i]:
                tags[i].add('other_misplaced')
        for i, t in tags.items():
            if t:
                r = g.loc[i]
                rows.append({'word': w, 'sentence_id': r['sentence_id'], 'period': r['period_label'],
                             'era': r['era'], 'gold_senses': ' '.join(map(str, r['senses'])),
                             'pred_cluster': int(r['pred_cluster']),
                             'cluster_majority_sense': int(r['cluster_sense']),
                             'misplaced': bool(r['misplaced']),
                             'categories': ';'.join(c for c in CATS_1A if c in t),
                             'snippet': _snippet(r)})
        flags.append({'word': w, 'n_usages': len(g), 'gold_senses': g['gold1'].nunique(),
                      'pred_clusters': n_clusters, 'dominant_share': dom_share,
                      'f1': f1, 'one_cluster_f1': one, 'over_split_dominant': over_split,
                      'era_driven_clusters': n_era_clusters, 'merged_rare_senses': n_merged,
                      'misplaced': int(g['misplaced'].sum())})
    return pd.DataFrame(rows), pd.DataFrame(flags)


def tag_1b(gold_jsd, pred_jsd, n_clusters):
    """Tag 1b pairs. gold_jsd/pred_jsd: {'word_p1_p2': value}; n_clusters: {word: k}."""
    rows = []
    for k in sorted(gold_jsd):
        w, p1, p2 = k.rsplit('_', 2)
        rows.append({'word': w, 'period_from': p1, 'period_to': p2,
                     'cross_era': ERA_OF(p1) != ERA_OF(p2),
                     'gold_jsd': float(gold_jsd[k]), 'pred_jsd': float(pred_jsd.get(k, np.nan))})
    pairs = pd.DataFrame(rows)
    pairs['gold_rank_pct'] = pairs['gold_jsd'].rank(pct=True)
    pairs['pred_rank_pct'] = pairs['pred_jsd'].rank(pct=True)
    gap = pairs['pred_rank_pct'] - pairs['gold_rank_pct']
    cats = []
    for (_, r), d in zip(pairs.iterrows(), gap):
        c = []
        if r['pred_jsd'] == 0 and r['gold_jsd'] > 0:
            c.append('tied_zero_single_cluster' if n_clusters.get(r['word'], 0) == 1 else 'tied_zero_other')
        where = 'cross_era' if r['cross_era'] else 'within_era'
        if d >= RANK_GAP:
            c.append(f'{where}_over')
        elif d <= -RANK_GAP:
            c.append(f'{where}_under')
        cats.append(';'.join(c))
    pairs['rank_gap'] = gap
    pairs['categories'] = cats
    return pairs


def tag_2(df):
    """Usage rows for FP/FN and word rows for positive-rate problems."""
    y, p = df['target_sense'].astype(int), df['pred_s2'].astype(int)
    err = df[y != p].copy()
    err['categories'] = np.where(err['pred_s2'] == 1, 'false_positive', 'false_negative')
    err['snippet'] = [_snippet(r) for _, r in err.iterrows()]
    usage = err[['word', 'sentence_id', 'period_label', 'target_sense', 'pred_s2',
                 'categories', 'snippet']].rename(columns={'period_label': 'period'})
    words = []
    for w, g in df.groupby('word', sort=True):
        gr, pr = g['target_sense'].mean(), g['pred_s2'].mean()
        c = []
        if pr - gr > RATE_GAP:
            c.append('positive_rate_over')
        elif gr - pr > RATE_GAP:
            c.append('positive_rate_under')
        if g['pred_s2'].nunique() == 1:
            c.append('single_class_word')
        words.append({'word': w, 'gold_pos_rate': gr, 'pred_pos_rate': pr,
                      'FP': int(((g['pred_s2'] == 1) & (g['target_sense'] == 0)).sum()),
                      'FN': int(((g['pred_s2'] == 0) & (g['target_sense'] == 1)).sum()),
                      'categories': ';'.join(c)})
    return usage, pd.DataFrame(words)


def _count(series, cats):
    return {c: int(series.fillna('').str.split(';').apply(lambda t: c in t).sum()) for c in cats}


def tag_run(run_dir, base, gold):
    """All tags and counts for one run folder. base: usages DataFrame."""
    from src.evaluate import _pred_jsd_from_labels
    run_dir = Path(run_dir)
    s1, s2 = run_dir / 'SV_subtask1.jsonl', run_dir / 'SV_subtask2.jsonl'
    df = attach_predictions(base, s1 if s1.exists() else None, s2 if s2.exists() else None)
    out, counts = {}, {}
    if s1.exists():
        pw = pd.read_csv(run_dir / 'per_word.csv').set_index('word')
        ws = {w: (r['1a_fcubed'], r['1a_one_cluster_f1']) for w, r in pw.iterrows()}
        u1, w1 = tag_1a(df, ws)
        labels = {f"{r['word']};{r['sentence_id']}": r['label'] for r in _read(s1)}
        words = set(df['word'])
        pred_jsd = _pred_jsd_from_labels(labels, gold['period'], words)
        pairs = tag_1b(gold['gold_jsd'], pred_jsd, df.groupby('word')['pred_cluster'].nunique().to_dict())
        out.update(s1_usage=u1, s1_word=w1, s1b_pairs=pairs)
        counts.update({f'1a:{c}': v for c, v in _count(u1.get('categories', pd.Series(dtype=str)), CATS_1A).items()})
        counts['1a:misplaced_usages'] = int(w1['misplaced'].sum())
        counts['1a:over_split_words'] = int(w1['over_split_dominant'].sum())
        counts['1a:era_driven_clusters'] = int(w1['era_driven_clusters'].sum())
        counts['1a:merged_rare_senses'] = int(w1['merged_rare_senses'].sum())
        counts['1a:single_cluster_words'] = int((w1['pred_clusters'] == 1).sum())
        counts.update({f'1b:{c}': v for c, v in _count(pairs['categories'], CATS_1B).items()})
        counts['1b:pairs'] = len(pairs)
    if s2.exists():
        u2, w2 = tag_2(df)
        out.update(s2_usage=u2, s2_word=w2)
        counts.update({f'2:{c}': v for c, v in _count(u2['categories'], CATS_2[:2]).items()})
        counts.update({f'2:{c}_words': v for c, v in _count(w2['categories'], CATS_2[2:]).items()})
    return out, counts


def _explain_1a(r):
    cats = r['categories'].split(';')
    e = {'over_split_dominant': "dominant-sense usage put outside the dominant sense's cluster",
         'era_driven_cluster': 'cluster holds one era only, its sense also occurs in the other era',
         'merged_rare_sense': 'rare sense absorbed into a cluster of another sense',
         'multi_sense_usage': 'usage also carries the cluster sense: wrong only under first-sense scoring',
         'ocr_damaged': 'sentence text looks OCR-damaged',
         'other_misplaced': 'cluster majority sense differs from the gold sense'}
    return '; '.join(e[c] for c in cats if c in e)


def example_table(tags, n=EXAMPLES_PER_CATEGORY, seed=EXAMPLE_SEED):
    """Fixed-seed sample of examples per category from one run's tags."""
    rows = []
    rng = np.random.default_rng(seed)
    u1 = tags.get('s1_usage')
    if u1 is not None and len(u1):
        for c in CATS_1A:
            sub = u1[u1['categories'].str.split(';').apply(lambda t: c in t)]
            for _, r in sub.sample(min(n, len(sub)), random_state=int(rng.integers(1e6))).iterrows():
                rows.append({'subtask': '1a', 'category': c, 'target': r['word'], 'period': r['period'],
                             'snippet': r['snippet'],
                             'prediction': f"cluster {r['pred_cluster']} (majority sense {r['cluster_majority_sense']})",
                             'gold': f"sense(s) {r['gold_senses']}", 'explanation': _explain_1a(r)})
    pairs = tags.get('s1b_pairs')
    if pairs is not None:
        for c in CATS_1B:
            sub = pairs[pairs['categories'].str.split(';').apply(lambda t: c in t)]
            for _, r in sub.sample(min(n, len(sub)), random_state=int(rng.integers(1e6))).iterrows():
                rows.append({'subtask': '1b', 'category': c, 'target': r['word'],
                             'period': f"{r['period_from']} -> {r['period_to']}", 'snippet': '',
                             'prediction': f"JSD {r['pred_jsd']:.3f} (rank pct {r['pred_rank_pct']:.3f})",
                             'gold': f"JSD {r['gold_jsd']:.3f} (rank pct {r['gold_rank_pct']:.3f})",
                             'explanation': ('single predicted cluster gives JSD 0' if 'single' in c else
                                             'identical cluster shares give JSD 0' if 'tied' in c else
                                             f"predicted rank {'above' if 'over' in c else 'below'} gold by >= {RANK_GAP}"
                                             f"{' across the 1950 boundary' if 'cross' in c else ''}")})
    u2 = tags.get('s2_usage')
    if u2 is not None:
        for c in CATS_2[:2]:
            sub = u2[u2['categories'] == c]
            for _, r in sub.sample(min(n, len(sub)), random_state=int(rng.integers(1e6))).iterrows():
                rows.append({'subtask': '2', 'category': c, 'target': r['word'], 'period': r['period'],
                             'snippet': r['snippet'], 'prediction': int(r['pred_s2']),
                             'gold': int(r['target_sense']),
                             'explanation': ('predicted the target sense, gold says another sense'
                                             if c == 'false_positive' else
                                             'missed a usage of the target sense')})
    return pd.DataFrame(rows)


def tag_all(runs_dir='results/runs', data='data', out='results/error_analysis',
            main=MAIN_SYSTEM, example_seed=EXAMPLE_SEED):
    """Tag every run, count per system and seed, export examples of the main run."""
    from src.evaluate import _gold_tables
    from src.run_pipeline import collect_runs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_language(data, 'SV')
    gold = _gold_tables(data, 'SV')
    runs = collect_runs(runs_dir)
    count_rows = []
    for system in sorted(runs):
        for seed, (run_dir, _) in sorted(runs[system].items()):
            tags, counts = tag_run(run_dir, base, gold)
            count_rows.append({'system': system, 'seed': seed, **counts})
            if system == main and seed == example_seed:
                for name, t in tags.items():
                    t.to_csv(out / f'main_seed{seed}_{name}.csv', index=False)
                example_table(tags).to_csv(out / 'error_examples.csv', index=False)
            print(f'{system:50s} seed {seed:5d}  misplaced 1a: {counts.get("1a:misplaced_usages", "-")}')
    counts = pd.DataFrame(count_rows)
    counts.to_csv(out / 'error_counts.csv', index=False)
    num = counts.drop(columns=['seed'])
    mean = num.groupby('system').mean(numeric_only=True)
    mean.insert(0, 'n_seeds', counts.groupby('system').size())
    mean.round(3).to_csv(out / 'error_counts_seed_mean.csv')
    print(f"Saved: {out / 'error_counts.csv'}, {out / 'error_counts_seed_mean.csv'}, {out / 'error_examples.csv'}")
    return counts


# ----------------------------------------------------------------------------
def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'tag':
        ap = argparse.ArgumentParser(description='Tag errors of every run (ERROR_CATEGORIES.md).')
        ap.add_argument('tag')
        ap.add_argument('--runs', default='results/runs')
        ap.add_argument('--data', default='data')
        ap.add_argument('--out', default='results/error_analysis')
        ap.add_argument('--main', default=MAIN_SYSTEM)
        a = ap.parse_args()
        tag_all(a.runs, a.data, a.out, a.main)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--system', required=True)
    ap.add_argument('--s1')
    ap.add_argument('--s2')
    ap.add_argument('--out', default='results/error_analysis')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_language(a.data, 'SV')
    df = attach_predictions(df, a.s1, a.s2)
    gold1, gold2 = f'{a.data}/SV/subtask1.jsonl', f'{a.data}/SV/subtask2.jsonl'
    if a.s1:
        res, bw, br, bp, pu = s1_tables(df, a.s1, gold1)
        bw.to_csv(out / f'{a.system}_s1_by_word.csv'); br.to_csv(out / f'{a.system}_s1_by_rarity.csv')
        bp.to_csv(out / f'{a.system}_s1_by_period.csv'); pu.to_csv(out / f'{a.system}_s1_per_usage.csv', index=False)
        r, pairs, bw1b = s1b_tables(a.s1, gold1)
        pairs.to_csv(out / f'{a.system}_s1b_pairs.csv', index=False); bw1b.to_csv(out / f'{a.system}_s1b_by_word.csv')
        print(a.system, 'B3 F1', round(res['macro']['fcubed'], 3), 'rho', r['rho'])
    if a.s2:
        res, bw, bp, ex = s2_tables(df, a.s2, gold2)
        bw.to_csv(out / f'{a.system}_s2_by_word.csv'); bp.to_csv(out / f'{a.system}_s2_by_period.csv')
        ex.to_csv(out / f'{a.system}_s2_examples.csv', index=False)
        print(a.system, 'S2 macro F1', round(res['macro'], 3) if not isinstance(res['macro'], dict) else res['macro'])


if __name__ == '__main__':
    main()
