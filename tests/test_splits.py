"""
Tests for split definitions and selection guards.
"""
import os
import pytest
from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed


def test_splits_no_overlap():
    """Verify that DEV_SEASONS and FINAL_TEST_SEASONS do not overlap."""
    overlap = set(DEV_SEASONS).intersection(set(FINAL_TEST_SEASONS))
    assert len(overlap) == 0, f"Overlapping seasons found: {overlap}"


def test_splits_total_thirteen_seasons():
    """Verify that DEV_SEASONS (5) and FINAL_TEST_SEASONS (8) together total 13 seasons."""
    combined = set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS))
    assert len(DEV_SEASONS) == 5, f"Expected 5 dev seasons, got {len(DEV_SEASONS)}"
    assert len(FINAL_TEST_SEASONS) == 8, f"Expected 8 test seasons, got {len(FINAL_TEST_SEASONS)}"
    assert len(combined) == 13, f"Expected 13 distinct seasons, got {len(combined)}"


def test_guard_allows_dev_seasons(monkeypatch):
    """Verify that assert_selection_allowed succeeds on dev seasons without env override."""
    monkeypatch.delenv("ALLOW_FINAL_TEST", raising=False)
    # Single season string
    assert_selection_allowed("2013/14")
    # List of dev seasons
    assert_selection_allowed(DEV_SEASONS)


def test_guard_raises_on_final_test_seasons(monkeypatch):
    """Verify that assert_selection_allowed raises ValueError when test seasons are passed."""
    monkeypatch.delenv("ALLOW_FINAL_TEST", raising=False)

    with pytest.raises(ValueError, match="not allowed on FINAL_TEST_SEASONS"):
        assert_selection_allowed("2018/19")

    with pytest.raises(ValueError, match="not allowed on FINAL_TEST_SEASONS"):
        assert_selection_allowed(FINAL_TEST_SEASONS)

    with pytest.raises(ValueError, match="not allowed on FINAL_TEST_SEASONS"):
        assert_selection_allowed(["2015/16", "2020/21"])


def test_guard_allows_when_override_env_set(monkeypatch):
    """Verify that setting ALLOW_FINAL_TEST=1 allows passing FINAL_TEST_SEASONS."""
    monkeypatch.setenv("ALLOW_FINAL_TEST", "1")
    assert_selection_allowed("2018/19")
    assert_selection_allowed(FINAL_TEST_SEASONS)
    assert_selection_allowed(DEV_SEASONS + FINAL_TEST_SEASONS)
