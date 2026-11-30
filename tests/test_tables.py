"""Tests for the subgroup and efficiency tables (src/tables.py)."""
from pathlib import Path

import pytest

from src.tables import TOTAL_XLMR, efficiency_table, subgroup_table, trained_params

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def test_xlmr_parameter_count_matches_known_total():
    assert TOTAL_XLMR == 278_043_648


def test_trained_params_grow_with_layer():
    assert trained_params(4) < trained_params(8) < trained_params(12)
    assert trained_params(12) == 85_451_520


@pytest.mark.skipif(not (RESULTS / 'compute' / 'compute.csv').exists(), reason='no compute record')
def test_efficiency_table_uses_compute_record():
    eff = efficiency_table(RESULTS).set_index('system')
    main = eff.loc['proposed_ft_syn_sv']
    assert main['n_runs'] == 5
    assert main['trained_parameters'] == trained_params()
    assert eff.loc['baseline_majority', 'trained_parameters'] == 0


@pytest.mark.skipif(not (RESULTS / 'summary' / 'subgroups_seed_mean.csv').exists(), reason='no summary')
def test_subgroup_table_overall_row_matches_summary():
    import pandas as pd
    sg = subgroup_table(RESULTS)
    overall = sg[sg['group_type'] == 'overall'].iloc[0]
    summ = pd.read_csv(RESULTS / 'summary' / 'summary.csv').set_index('system')
    assert overall['Proposed 1a'] == pytest.approx(summ.loc['proposed_ft_syn_sv', '1a_bcubed_f1_mean'], abs=1e-3)
