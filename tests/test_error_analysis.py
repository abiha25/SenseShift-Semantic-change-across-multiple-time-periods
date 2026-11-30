"""Tests for the Assignment 3 error tagging (ERROR_CATEGORIES.md)."""
import pandas as pd
import pytest

from src.error_analysis import ocr_damaged, tag_1a, tag_1b, tag_2


def _usages(gold, pred, eras=None, senses=None, text='en vanlig mening här'):
    n = len(gold)
    eras = eras or ['modern'] * n
    return pd.DataFrame({
        'word': 'w', 'sentence_id': [f's{i}' for i in range(n)],
        'period_label': ['1880-1883' if e == 'historical' else '2010-2011' for e in eras],
        'era': eras, 'gold1': gold, 'pred_cluster': pred,
        'senses': senses or [[g] for g in gold], 'text': text,
        'start_fixed': 0, 'end_fixed': 2, 'offset_status': 'ok'})


def _cats(u):
    return set(';'.join(u['categories']).split(';')) if len(u) else set()


def test_over_split_dominant():
    # 8 usages of sense 1 (80%), split over two clusters; F1 below one cluster
    df = _usages([1] * 8 + [2] * 2, [0] * 5 + [1] * 3 + [1, 1])
    u, w = tag_1a(df, {'w': (0.6, 0.8)})
    assert bool(w.loc[0, 'over_split_dominant'])
    assert 'over_split_dominant' in _cats(u)


def test_no_over_split_when_system_beats_one_cluster():
    df = _usages([1] * 8 + [2] * 2, [0] * 5 + [1] * 3 + [1, 1])
    _, w = tag_1a(df, {'w': (0.9, 0.8)})
    assert not bool(w.loc[0, 'over_split_dominant'])


def test_merged_rare_sense():
    # sense 3 has 2 of 30 usages (< 10%) and sits in sense 1's cluster
    df = _usages([1] * 20 + [2] * 8 + [3] * 2, [0] * 20 + [1] * 8 + [0, 0])
    u, w = tag_1a(df, {'w': (0.9, 0.8)})
    assert w.loc[0, 'merged_rare_senses'] == 1
    assert (u[u['categories'].str.contains('merged_rare_sense')]['gold_senses'] == '3').all()


def test_era_driven_cluster():
    # sense 1 occurs in both eras but the clusters follow the era
    eras = ['historical'] * 6 + ['modern'] * 6
    df = _usages([1] * 12, [0] * 6 + [1] * 6, eras=eras)
    _, w = tag_1a(df, {'w': (0.5, 1.0)})
    assert w.loc[0, 'era_driven_clusters'] == 2


def test_multi_sense_usage_is_annotation_ambiguity():
    gold = [1] * 5 + [2] * 5 + [2]
    senses = [[g] for g in gold[:-1]] + [[2, 1]]     # last usage also has sense 1
    pred = [0] * 5 + [1] * 5 + [0]                   # ... and lands in sense 1's cluster
    u, _ = tag_1a(_usages(gold, pred, senses=senses), {'w': (0.9, 0.8)})
    row = u[u['sentence_id'] == 's10'].iloc[0]
    assert row['categories'] == 'multi_sense_usage'


def test_ocr_damaged():
    assert not ocr_damaged('Hon gick till staden i går, och köpte bröd.')
    assert ocr_damaged('Hon g1ck t¡ll st»den i går och k0pte bröd')


def test_tag_1b_tied_zero_and_rank_gap():
    gold = {'w_1880-1883_1888-1891': 0.1, 'w_1888-1891_2010-2011': 0.0,
            'v_2010-2011_2014-2015': 0.5, 'v_2014-2015_2018-2019': 0.4}
    pred = {'w_1880-1883_1888-1891': 0.0, 'w_1888-1891_2010-2011': 0.0,
            'v_2010-2011_2014-2015': 0.0, 'v_2014-2015_2018-2019': 0.6}
    p = tag_1b(gold, pred, {'w': 1, 'v': 2}).set_index(['word', 'period_from'])
    assert 'tied_zero_single_cluster' in p.loc[('w', '1880-1883'), 'categories']
    assert 'tied_zero_other' in p.loc[('v', '2010-2011'), 'categories']
    # the zero-gold pair is not a tied-zero error
    assert 'tied_zero' not in p.loc[('w', '1888-1891'), 'categories']


def test_tag_2_rates():
    df = _usages([1] * 10, [0] * 10)
    df['target_sense'] = [1] * 2 + [0] * 8
    df['pred_s2'] = [1] * 10
    usage, words = tag_2(df)
    assert (usage['categories'] == 'false_positive').sum() == 8
    assert 'positive_rate_over' in words.loc[0, 'categories']
    assert 'single_class_word' in words.loc[0, 'categories']
