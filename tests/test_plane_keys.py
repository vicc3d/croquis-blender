"""Numerical equivalence tests for the private packed row-key helper."""
import numpy as np
import pytest

from croquis_blender.rendering.plane_keys import unique_rows_int64


def assert_matches_numpy(keys):
    actual_unique, actual_inverse = unique_rows_int64(keys)
    expected_unique, expected_inverse = np.unique(
        np.asarray(keys, dtype=np.int64), axis=0, return_inverse=True)
    np.testing.assert_array_equal(actual_unique, expected_unique)
    np.testing.assert_array_equal(actual_inverse, expected_inverse)


def test_random_rows_and_duplicates_match_numpy():
    rng = np.random.default_rng(20261115)
    keys = rng.integers(-32, 33, size=(2048, 5), dtype=np.int64)
    keys[100:300] = keys[:200]
    keys[500:900] = keys[42]
    assert_matches_numpy(keys)


def test_negative_zero_and_repeated_rows_match_numpy():
    keys = np.asarray([
        [0, 0, 0], [-1, 0, 4], [0, 0, 0],
        [-1, -2, 4], [0, 0, -1], [-1, 0, 4],
    ], dtype=np.int64)
    assert_matches_numpy(keys)


def test_empty_rows_match_numpy():
    assert_matches_numpy(np.empty((0, 4), dtype=np.int64))
    assert_matches_numpy(np.empty((0, 1), dtype=np.int64))


def test_single_column_match_numpy():
    assert_matches_numpy(np.asarray([[5], [-7], [0], [5], [-7], [1]], dtype=np.int64))


def test_packed_span_at_signed_limit_matches_numpy():
    low = np.iinfo(np.int64).min
    keys = np.asarray([[low], [-1], [low], [-2], [-1]], dtype=np.int64)
    assert_matches_numpy(keys)


def test_extreme_int64_span_falls_back_safely():
    info = np.iinfo(np.int64)
    keys = np.asarray([
        [info.min, info.max], [info.max, info.min],
        [0, 0], [info.min, info.max], [-1, 1],
    ], dtype=np.int64)
    assert_matches_numpy(keys)


def test_non_matrix_input_is_rejected():
    with pytest.raises(ValueError, match="two-dimensional"):
        unique_rows_int64(np.asarray([1, 2, 3], dtype=np.int64))
