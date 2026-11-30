"""
Subgroup and efficiency tables for the paper (Assignment 3, Person 3).

Reads only files that already exist: results/summary/ (summary.csv,
subgroups_seed_mean.csv), results/compute/compute.csv, the run folders
(selection.json for CPU baselines) and, for the error rates by subgroup, the
error tagger in src/error_analysis.py. Nothing is trained.

    python -m src.tables [--latex DIR]
        -> results/tables/efficiency.csv       trained parameters, minutes, memory, scores
           results/tables/subgroups.csv        scores by era, POS, frequency, gold change
           results/tables/subgroup_errors.csv  error rates of the main system by subgroup
           results/tables/error_counts.csv     Section 8.2 error categories per system
        With --latex DIR, LaTeX versions of the same tables are written to DIR
        (outside the repository; the paper itself lives in Overleaf).

Trained parameters are counted analytically from the xlm-roberta-base
configuration (vocab 250002, hidden 768, 12 layers, FFN 3072, 514 positions,
1 token type), which gives the known total of 278,043,648. The fine-tuned
encoder freezes the word-piece embedding matrix (training.freeze_embeddings)
and applies the loss to hidden layer L (model.finetuned_layer), so the
parameters that receive a gradient are the position/type embeddings, the
embedding LayerNorm and transformer layers 1..L. The pooler gets no gradient
and is not counted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

H, FFN, N_LAYERS, POS, TYPES, VOCAB = 768, 3072, 12, 514, 1, 250002
EMB_TRAINABLE = POS * H + TYPES * H + 2 * H                 # 397,056
PER_LAYER = 4 * (H * H + H) + 2 * H + (H * FFN + FFN) + (FFN * H + H) + 2 * H   # 7,087,872
TOTAL_XLMR = VOCAB * H + EMB_TRAINABLE + N_LAYERS * PER_LAYER + (H * H + H)     # 278,043,648


def trained_params(layer=N_LAYERS):
    """Parameters updated when the loss is applied at hidden layer `layer`."""
    return EMB_TRAINABLE + int(layer) * PER_LAYER


MAIN = 'proposed_ft_syn_sv'
# system -> (label, trained parameters, what is trained)
EFFICIENCY_SYSTEMS = [
    ('baseline_majority', 'One cluster per word / all-0', 0, 'nothing'),
    ('baseline_random', 'Random', 0, 'nothing'),
    ('baseline_classical', 'Classical (char/word features + LR)', 5,
     'logistic regression, 4 features + bias (Subtask 2)'),
    ('baseline_pretrained_frozen_xlmr', 'Frozen XLM-R, layer 8', 0, 'nothing (encode only)'),
    ('proposed_frozen_last', 'Frozen XLM-R, last layer (E2)', 0, 'nothing (encode only)'),
    (MAIN, 'Proposed (fine-tuned, Stage A + B)', trained_params(), 'layers 1-12, Stage A and B'),
    ('proposed_abl_layer8', 'Ablation: loss at layer 8', trained_params(8), 'layers 1-8'),
    ('proposed_abl_layer4', 'Ablation: loss at layer 4', trained_params(4), 'layers 1-4'),
    ('proposed_abl_nostagea', 'Ablation: no Stage A', trained_params(), 'layers 1-12, Stage B only'),
    ('proposed_abl_nostageb', 'Ablation: no Stage B (Stage A time not incl.)', trained_params(),
     'layers 1-12, Stage A only (checkpoint reused)'),
]
SUBGROUP_SYSTEMS = [(MAIN, 'Proposed'), ('baseline_pretrained_frozen_xlmr', 'Frozen XLM-R'),
                    ('proposed_ft_syn_sv_kmeans_absolute', 'K-means')]
SUBGROUP_TYPES = ['era', 'part_of_speech', 'frequency', 'gold_change']


def _system_of(run):
    import re
    m = re.match(r'^\d{8}-\d{6}_(?P<system>.+)_seed(?P<seed>\d+)$', run)
    return m['system'] if m else None


def efficiency_table(root='results'):
    root = Path(root)
    comp = pd.read_csv(root / 'compute' / 'compute.csv')
    comp['system'] = comp['run'].map(_system_of)
    comp['peak_gpu_memory_mib'] = pd.to_numeric(comp['peak_gpu_memory_mib'], errors='coerce')
    summ = pd.read_csv(root / 'summary' / 'summary.csv').set_index('system')
    rows = []
    for system, label, params, what in EFFICIENCY_SYSTEMS:
        c = comp[comp['system'] == system]
        row = {'system': system, 'label': label, 'trained_parameters': params,
               'trained_parameters_M': round(params / 1e6, 3), 'what_is_trained': what,
               'share_of_xlmr': round(params / TOTAL_XLMR, 3)}
        if len(c):
            row.update(hardware='GPU (Tesla T4)', n_runs=len(c),
                       gpu_minutes_mean=round(c['total_minutes'].mean(), 3),
                       gpu_minutes_sd=round(c['total_minutes'].std(ddof=1), 3) if len(c) > 1 else None,
                       stage_a_minutes_mean=round(c['stage_a_minutes'].mean(), 3)
                       if c['stage_a_minutes'].notna().any() else None,
                       peak_memory_mib_mean=round(c['peak_gpu_memory_mib'].mean(), 3)
                       if c['peak_gpu_memory_mib'].notna().any() else None,
                       memory_runs_logged=int(c['peak_gpu_memory_mib'].notna().sum()))
        else:
            secs = None
            for sel in sorted((root / 'runs').glob(f'*_{system}_seed*/selection.json')):
                secs = json.loads(sel.read_text(encoding='utf-8')).get('runtime_seconds')
            row.update(hardware='GPU (Tesla T4), encode only' if 'xlmr' in system else 'CPU',
                       n_runs=1, gpu_minutes_mean=round(secs / 60, 3) if secs else None,
                       gpu_minutes_sd=None, stage_a_minutes_mean=None,
                       peak_memory_mib_mean=None, memory_runs_logged=0)
            if system in ('baseline_majority', 'baseline_random'):
                row['hardware'], row['gpu_minutes_mean'] = 'CPU', None
            if system == 'baseline_classical':
                row['cpu_minutes'] = row.pop('gpu_minutes_mean')
                row['gpu_minutes_mean'] = None
        if system in summ.index:
            s = summ.loc[system]
            for k in ('1a_bcubed_f1', '1b_spearman', '2_macro_f1', 'graded_spearman'):
                v = s.get(f'{k}_mean')
                row[k] = None if pd.isna(v) else round(float(v), 3)
            row['n_seeds'] = int(s['n_seeds'])
        rows.append(row)
    return pd.DataFrame(rows)


def subgroup_table(root='results'):
    sg = pd.read_csv(Path(root) / 'summary' / 'subgroups_seed_mean.csv')
    sg = sg[sg['group_type'].isin(SUBGROUP_TYPES + ['overall'])]
    sg = sg[~sg['group'].str.startswith('cross-era')]
    out = None
    for system, label in SUBGROUP_SYSTEMS:
        s = sg[sg['system'] == system].set_index(['group_type', 'group'])
        part = pd.DataFrame({f'{label} 1a': s['1a_bcubed_f1_mean'], f'{label} 1b': s['1b_rho_mean'],
                             f'{label} 2': s['2_macro_f1_mean']})
        if out is None:
            ref = s[['n_words_mean', 'n_usages_mean', '1a_one_cluster_f1_mean']].rename(columns={
                'n_words_mean': 'words', 'n_usages_mean': 'usages',
                '1a_one_cluster_f1_mean': 'One cluster 1a'})
            out = ref.join(part)
        else:
            out = out.join(part)
    order = {t: i for i, t in enumerate(['overall'] + SUBGROUP_TYPES)}
    out = out.reset_index()
    out['_o'] = out['group_type'].map(order)
    return out.sort_values(['_o', 'group']).drop(columns='_o').round(3)


def subgroup_errors(runs_dir='results/runs', data='data', system=MAIN):
    """Error rates of one system by era, part of speech and frequency, averaged
    over its seeds (counts from src/error_analysis.py)."""
    from data_loader import load_language
    from src.error_analysis import tag_run
    from src.evaluate import _gold_tables
    from src.run_pipeline import collect_runs
    base = load_language(data, 'SV')
    gold = _gold_tables(data, 'SV')
    n_use = base.groupby('word').size()
    median = n_use.median()
    freq = {w: ('high' if n > median else 'low') + f' (median {median:.0f} usages)' for w, n in n_use.items()}
    pos = base.groupby('word')['pos'].first().to_dict()
    era_of = {r['sentence_id']: ('historical' if int(r['period_label'][:4]) < 1950 else 'modern')
              for _, r in base.iterrows()}
    per_seed = []
    for seed, (run_dir, _) in sorted(collect_runs(runs_dir)[system].items()):
        tags, _ = tag_run(run_dir, base, gold)
        u1, u2 = tags['s1_usage'], tags['s2_usage']
        u1 = u1[u1['misplaced']]
        df = base[['word', 'sentence_id', 'target_sense']].copy()
        df['era'] = df['sentence_id'].map(era_of)
        df['part_of_speech'] = df['word'].map(pos)
        df['frequency'] = df['word'].map(freq)
        key = set(zip(u1['word'], u1['sentence_id']))
        df['misplaced'] = [(w, s) in key for w, s in zip(df['word'], df['sentence_id'])]
        for cat in ('over_split_dominant', 'merged_rare_sense', 'multi_sense_usage', 'era_driven_cluster'):
            t1 = tags['s1_usage']
            k = {(w, s) for w, s, c in zip(t1['word'], t1['sentence_id'], t1['categories'])
                 if cat in c.split(';')}
            df[cat] = [(w, s) in k for w, s in zip(df['word'], df['sentence_id'])]
        fp = set((w, s) for w, s, c in zip(u2['word'], u2['sentence_id'], u2['categories']) if c == 'false_positive')
        fn = set((w, s) for w, s, c in zip(u2['word'], u2['sentence_id'], u2['categories']) if c == 'false_negative')
        df['fp'] = [(w, s) in fp for w, s in zip(df['word'], df['sentence_id'])]
        df['fn'] = [(w, s) in fn for w, s in zip(df['word'], df['sentence_id'])]
        for gt in ('era', 'part_of_speech', 'frequency'):
            for grp, g in df.groupby(gt):
                neg, posn = (g['target_sense'] == 0).sum(), (g['target_sense'] == 1).sum()
                per_seed.append({'seed': seed, 'group_type': gt, 'group': grp, 'usages': len(g),
                                 'misplaced_rate': g['misplaced'].mean(),
                                 'over_split_rate': g['over_split_dominant'].mean(),
                                 'merged_rare_rate': g['merged_rare_sense'].mean(),
                                 'multi_sense_rate': g['multi_sense_usage'].mean(),
                                 'era_driven_rate': g['era_driven_cluster'].mean(),
                                 's2_false_positive_rate': g['fp'].sum() / neg if neg else np.nan,
                                 's2_false_negative_rate': g['fn'].sum() / posn if posn else np.nan})
    t = pd.DataFrame(per_seed)
    out = t.groupby(['group_type', 'group'], sort=False).mean(numeric_only=True).drop(columns='seed')
    out.insert(0, 'n_seeds', t.groupby(['group_type', 'group'], sort=False).size())
    return out.reset_index().round(3)


ERROR_TABLE_SYSTEMS = [(MAIN, 'Proposed'), ('proposed_ft_syn_sv_kmeans_absolute', 'K-means'),
                       ('baseline_pretrained_frozen_xlmr', 'Frozen XLM-R'),
                       ('baseline_majority', 'One cluster / all-0')]
ERROR_TABLE_ROWS = [
    ('1a', '1a:misplaced_usages', 'Misplaced usages (of 1983)'),
    ('1a', '1a:over_split_dominant', 'Over-split dominant sense (usages)'),
    ('1a', '1a:over_split_words', '\\quad words over-split'),
    ('1a', '1a:era_driven_cluster', 'Era-driven cluster (usages)'),
    ('1a', '1a:merged_rare_sense', 'Merged rare sense (usages, of 175)'),
    ('1a', '1a:merged_rare_senses', '\\quad rare senses merged (of 29)'),
    ('1a', '1a:multi_sense_usage', 'Multi-sense usage (annotation)'),
    ('1a', '1a:ocr_damaged', 'OCR-damaged (automatic tag)'),
    ('1a', '1a:other_misplaced', 'Other misplaced'),
    ('1a', '1a:single_cluster_words', 'Words with one predicted cluster'),
    ('1b', '1b:tied_zero_single_cluster', 'Tied zero, single cluster (pairs of 60)'),
    ('1b', '1b:tied_zero_other', 'Tied zero, other'),
    ('1b', '1b:cross_era_over', 'Cross-era step, over-ranked'),
    ('1b', '1b:cross_era_under', 'Cross-era step, under-ranked'),
    ('1b', '1b:within_era_over', 'Within era, over-ranked'),
    ('1b', '1b:within_era_under', 'Within era, under-ranked'),
    ('2', '2:false_positive', 'False positives (usages)'),
    ('2', '2:false_negative', 'False negatives (usages)'),
    ('2', '2:positive_rate_over_words', 'Words with positive rate $>$ gold + 0.2'),
    ('2', '2:positive_rate_under_words', 'Words with positive rate $<$ gold $-$ 0.2'),
    ('2', '2:single_class_word_words', 'Words predicted as one class'),
]


def error_count_table(root='results'):
    m = pd.read_csv(Path(root) / 'error_analysis' / 'error_counts_seed_mean.csv', index_col=0)
    rows = []
    for sub, key, label in ERROR_TABLE_ROWS:
        row = {'subtask': sub, 'category': key, 'label': label}
        for system, name in ERROR_TABLE_SYSTEMS:
            row[name] = float(m.loc[system, key]) if system in m.index else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _tex(df, caption, label, cols, header, fmt=None, align=None):
    fmt = fmt or {}

    def cell(c, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '--'
        if c in fmt:
            return fmt[c](v)
        if isinstance(v, float):
            return f'{v:.3f}'
        return str(v).replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')
    lines = ['\\begin{table*}[t]', '\\centering', '\\small',
             f'\\begin{{tabular}}{{{align or "l" + "r" * (len(cols) - 1)}}}', '\\toprule',
             ' & '.join(header) + ' \\\\', '\\midrule']
    for _, r in df.iterrows():
        lines.append(' & '.join(cell(c, r[c]) for c in cols) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
              '\\end{table*}', '']
    return '\n'.join(lines)


def _save_tex(directory, name, text, encoding=None):
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / name).write_text(text, encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Subgroup and efficiency tables (Person 3).')
    ap.add_argument('--results', default='results')
    ap.add_argument('--data', default='data')
    ap.add_argument('--no-errors', action='store_true', help='skip the error-rate subgroup table')
    ap.add_argument('--latex', metavar='DIR', help='also write LaTeX versions of the tables to DIR '
                    '(kept outside the repository; the paper lives in Overleaf)')
    a = ap.parse_args(argv)
    out = Path(a.results) / 'tables'
    out.mkdir(parents=True, exist_ok=True)

    eff = efficiency_table(a.results)
    eff.to_csv(out / 'efficiency.csv', index=False)
    eff_tex = eff.copy()
    eff_tex['minutes'] = [
        (f"{m:.1f}" + (f" $\\pm$ {s:.1f}" if s is not None and not pd.isna(s) else ''))
        if m is not None and not pd.isna(m) else
        (f"{r.get('cpu_minutes'):.1f} (CPU)" if not pd.isna(r.get('cpu_minutes', np.nan)) else '--')
        for m, s, (_, r) in zip(eff['gpu_minutes_mean'], eff['gpu_minutes_sd'], eff.iterrows())]
    eff_tex['params'] = [f'{p / 1e6:.3f}M' if p >= 1000 else str(int(p)) for p in eff['trained_parameters']]
    eff_tex['mem'] = [f'{m:.0f}' if m is not None and not pd.isna(m) else '--' for m in eff['peak_memory_mib_mean']]
    _save_tex(a.latex, 'efficiency.tex', _tex(
        eff_tex, 'Efficiency per system. Trained parameters are those that receive a gradient '
        '(xlm-roberta-base has 278.044M; the word-piece embeddings stay frozen). Minutes are '
        'mean $\\pm$ sd over runs on one Tesla T4 (Stage A + all 10 folds); peak memory from '
        '\\texttt{nvidia-smi}, Kaggle runs only. Scores are means over seeds.',
        'tab:efficiency',
        ['label', 'params', 'minutes', 'mem', '1a_bcubed_f1', '1b_spearman', '2_macro_f1'],
        ['System', 'Trained params', 'Minutes', 'Peak MiB', '1a F1', '1b $\\rho$', '2 F1']),
        encoding='utf-8')
    print(eff[['label', 'trained_parameters_M', 'gpu_minutes_mean', 'peak_memory_mib_mean']].to_string())

    sg = subgroup_table(a.results)
    sg.to_csv(out / 'subgroups.csv', index=False)
    cols = [c for c in sg.columns if c not in ('group_type', 'usages')]
    _save_tex(a.latex, 'subgroups.tex', _tex(
        sg, 'Scores by subgroup, mean over seeds (proposed and K-means: 5 seeds; frozen XLM-R: '
        'deterministic, 1 run). 1b $\\rho$ is undefined for groups with fewer than 3 scored pairs.',
        'tab:subgroups', cols,
        ['Group', 'Words', 'One cl. 1a', 'Prop. 1a', 'Prop. 1b', 'Prop. 2',
         'Frozen 1a', 'Frozen 1b', 'Frozen 2', 'K-m. 1a', 'K-m. 1b', 'K-m. 2'],
        fmt={'words': lambda v: f'{v:.0f}'}), encoding='utf-8')
    print(f'Saved: {out / "efficiency.csv"}, {out / "subgroups.csv"} (+ .tex)')

    ec = error_count_table(a.results)
    ec.to_csv(out / 'error_counts.csv', index=False)
    names = [n for _, n in ERROR_TABLE_SYSTEMS]
    one_dec = {n: (lambda v: f'{v:.1f}') for n in names}
    _save_tex(a.latex, 'error_counts.tex', _tex(
        ec, 'Error categories of Section~8.2 (fixed before inspecting examples), mean count per '
        'run over seeds (proposed and K-means: 5 seeds; frozen XLM-R and one cluster: 1 run). '
        'A usage can fall in several 1a categories. Rows marked \\textit{words}/\\textit{senses} '
        'count words or senses instead of usages.', 'tab:error-counts',
        ['subtask', 'label'] + names, ['Task', 'Category'] + names,
        fmt={**one_dec, 'label': lambda v: v}, align='ll' + 'r' * len(names)), encoding='utf-8')
    print(f'Saved: {out / "error_counts.csv"} (+ .tex)')

    if not a.no_errors:
        se = subgroup_errors(Path(a.results) / 'runs', a.data)
        se.to_csv(out / 'subgroup_errors.csv', index=False)
        cols = ['group', 'usages', 'misplaced_rate', 'over_split_rate', 'merged_rare_rate',
                'multi_sense_rate', 's2_false_positive_rate', 's2_false_negative_rate']
        _save_tex(a.latex, 'subgroup_errors.tex', _tex(
            se, 'Error rates of the proposed system by subgroup, mean over its 5 seeds '
            '(categories of Section~8.2; 1a rates are shares of usages, Subtask 2 rates are '
            'FP/negatives and FN/positives).', 'tab:subgroup-errors', cols,
            ['Group', 'Usages', 'Misplaced', 'Over-split', 'Merged rare', 'Multi-sense',
             'S2 FP rate', 'S2 FN rate'], fmt={'usages': lambda v: f'{v:.0f}'}), encoding='utf-8')
        print(se.to_string())
        print(f'Saved: {out / "subgroup_errors.csv"} (+ .tex)')


if __name__ == '__main__':
    main()
