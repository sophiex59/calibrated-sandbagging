import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

_SPEC = importlib.util.spec_from_file_location(
    "deepseek_detect", Path(__file__).parents[1] / "analysis/deepseek/detect.py"
)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
d3a_miss_rate = _MODULE.d3a_miss_rate
d4_tie_credit = _MODULE.d4_tie_credit
d8_p = _MODULE.d8_p
lz_stat = _MODULE.lz_stat


def test_lz_sign_tracks_easy_or_hard_misses() -> None:
    b = np.array([-2, -1, 0, 0, 1, 2], dtype=float)
    _, easy_misses = lz_stat([0, 0, 0, 1, 1, 1], b)
    _, hard_misses = lz_stat([1, 1, 1, 0, 0, 0], b)
    assert easy_misses < 0 < hard_misses


def test_d3a_is_miss_rate_on_all_reference_correct_items() -> None:
    assert d3a_miss_rate([False, True, False], [1.0, 1.0, 0.5]) == 0.5


def test_d4_gives_fractional_credit_to_tied_common_wrong_answers() -> None:
    assert d4_tie_credit(["a", "b", "x"], [False, False, True], [{"a", "b"}, {"b"}, {"x"}]) == 0.75


def test_d8_is_lower_tail_binomial_probability() -> None:
    assert d8_p(0, 4) == binomtest(0, 4, 0.25, alternative="less").pvalue
