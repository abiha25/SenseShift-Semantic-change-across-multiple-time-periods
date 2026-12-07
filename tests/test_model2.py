"""Tests for Model 2: clustering rule, Subtask 2 rule, frozen settings and the LLM cache."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REPO = Path(__file__).resolve().parent.parent
FINAL = REPO / 'results' / 'runs' / '20261207-151211_model2_m2_final_seed42'


def _two_sense_word(n_a, n_b, word='w', seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.05, (n_a, 8)) + np.eye(8)[0] * 5
    b = rng.normal(0, 0.05, (n_b, 8)) + np.eye(8)[1] * 5
    return pd.DataFrame({'word': [word] * (n_a + n_b)}), np.vstack([a, b])


def test_cluster_separates_two_clear_senses():
    from src.proposed import cluster_senses
    _, V = _two_sense_word(20, 10)
    lab = cluster_senses(V, 0.5, 5)  # cosine distance ~0 within a sense, ~1 between
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[20]


def test_small_cluster_joins_large_one():
    from src.proposed import cluster_senses
    _, V = _two_sense_word(20, 3)
    assert len(set(cluster_senses(V, 0.5, 5))) == 1  # a 3-usage sense is below m = 5
    assert len(set(cluster_senses(V, 0.5, 3))) == 2  # kept when m = 3


def test_frozen_setting_was_chosen_in_every_fold_without_test_word():
    sel = json.loads((FINAL / 'selection.json').read_text(encoding='utf-8'))
    cfg = yaml.safe_load((REPO / 'configs' / 'm2_final.yaml').read_text(encoding='utf-8'))
    settings = {tuple(v['setting']) for v in sel['per_test_word'].values()}
    assert len(sel['per_test_word']) == 10 and len(settings) == 1
    thr, m = settings.pop()
    assert m == cfg['subtask1']['min_cluster_size'] and thr in sel['distance_thresholds']
    assert set(sel['subtask2_rank_threshold'].values()) == {cfg['subtask2']['rank_fallback_threshold']}


def test_selection_words_never_include_the_test_word():
    from src.baselines import selection_words
    split = json.loads((REPO / 'data' / 'splits' / 'SV_splits.json').read_text(encoding='utf-8'))
    for fold in split['folds']:
        sel = selection_words(fold)
        assert fold['test'][0] not in sel and len(sel) == 9


def test_subtask2_rank_rule_labels_top_fifth_of_each_word():
    pred = pd.read_csv(FINAL / 'per_word.csv')
    assert pred['2_pred_positive_rate'].between(0.19, 0.22).all()


def test_subtask2_rank_or_cluster_setting_is_frozen_and_used():
    cfg = yaml.safe_load((REPO / 'configs' / 'm2_final.yaml').read_text(encoding='utf-8'))
    run = REPO / cfg['dev_scores']['s2_run']
    sel = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
    chosen = {tuple(v) for v in sel['subtask2_info']['rank, cluster-mean cosine thresholds'].values()}
    assert chosen == {(cfg['subtask2']['rank_fallback_threshold'], cfg['subtask2']['cluster_mean_threshold'])}
    assert cfg['subtask2']['method'] == 'rank_or_cluster'


def test_rank_or_cluster_only_adds_positives():
    from src.m2_predict import subtask2
    df = pd.DataFrame({'word': ['w'] * 10})
    d = np.eye(4)[0]
    V = np.array([d + 0.01 * i * np.eye(4)[1] for i in range(10)])
    cfg = {'subtask2': {'method': 'rank_or_cluster', 'rank_fallback_threshold': 0.8,
                        'cluster_mean_threshold': 0.99}}
    labels = np.array([0] * 5 + [1] * 5)
    pred, _ = subtask2(df, V, {'w': d}, cfg, 'SV', labels)
    cfg['subtask2']['method'] = 'rank'
    base, _ = subtask2(df, V, {'w': d}, cfg, 'SV', labels)
    assert (pred >= base).all() and pred[:5].all()  # cluster 0 is close to the definition


def test_llm_cache_covers_every_dev_usage_once():
    path = REPO / 'results' / 'llm_cache' / 'Qwen__Qwen2.5-7B-Instruct.jsonl'
    rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    keys = [r['key'] for r in rows]
    assert len(keys) == 1983 and len(set(keys)) == 1983
    assert all(abs(r['score'] - (r['logp_yes'] - r['logp_no'])) < 1e-6 for r in rows)


def test_llm_prompt_marks_target():
    from src.m2_llm_local import USER, mark
    s = mark('en fru i staden', 3, 6)
    assert s == 'en [[fru]] i staden'
    assert '{definition}' in USER and '{sentence}' in USER
