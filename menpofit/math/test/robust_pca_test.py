from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpofit.math.robust_pca import robust_pca_missing


def low_rank_problem(
    m: int = 60,
    n: int = 200,
    rank: int = 3,
    corrupted: float = 0.05,
    missing: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(0)
    L = rng.randn(m, rank) @ rng.randn(rank, n)
    S = np.zeros((m, n))
    bad = rng.rand(m, n) < corrupted
    S[bad] = rng.uniform(-20, 20, bad.sum())
    observed = rng.rand(m, n) > missing
    X = L + S
    X[~observed] = 1e6  # garbage where nothing is observed
    return X, observed, L


def test_the_low_rank_part_is_recovered_with_missing_and_corrupted_entries() -> None:
    X, observed, L = low_rank_problem()
    # a fifth of the entries missing: a weight above the default's 1 / sqrt(200) (as 1 / sqrt(n_samples))
    A, E = robust_pca_missing(X, observed, lambda_=1 / np.sqrt(60))
    # the missing entries are filled in, and the corruption goes to the sparse part
    assert np.linalg.norm(A - L) / np.linalg.norm(L) < 1e-4
    assert np.linalg.matrix_rank(A, tol=1e-6 * np.abs(A).max()) == 3
    assert_allclose((A + E)[observed], X[observed], atol=1e-5 * np.abs(L).max())


def test_without_corruption_or_missing_entries_a_low_rank_matrix_is_its_own_low_rank_part() -> (
    None
):
    X, _, L = low_rank_problem(corrupted=0, missing=0)
    A, E = robust_pca_missing(L, np.ones_like(L, dtype=bool))
    assert_allclose(A, L, atol=1e-5 * np.abs(L).max())
    assert np.abs(E).max() < 1e-5 * np.abs(L).max()


def test_the_mask_must_match_the_data() -> None:
    with pytest.raises(ValueError):
        robust_pca_missing(np.zeros((3, 4)), np.ones((4, 3), dtype=bool))


def test_nothing_observed_gives_zeros() -> None:
    A, E = robust_pca_missing(np.ones((3, 4)), np.zeros((3, 4), dtype=bool))
    assert not A.any() and not E.any()


def test_the_result_does_not_depend_on_the_chunks_or_the_orientation() -> None:
    X, observed, _ = low_rank_problem()
    A, E = robust_pca_missing(X, observed, lambda_=1 / np.sqrt(60))
    A_chunked, E_chunked = robust_pca_missing(
        X, observed, lambda_=1 / np.sqrt(60), chunk_size=7
    )
    A_t, E_t = robust_pca_missing(
        X.T.copy(), observed.T.copy(), lambda_=1 / np.sqrt(60)
    )
    assert_allclose(A_chunked, A, atol=1e-12 * np.abs(A).max())
    assert_allclose(A_t.T, A, atol=1e-12 * np.abs(A).max())
    assert_allclose(E_t.T, E, atol=1e-9 * np.abs(E).max())


def test_float32_data_stays_float32() -> None:
    X, observed, L = low_rank_problem()
    A, E = robust_pca_missing(X.astype(np.float32), observed, lambda_=1 / np.sqrt(60))
    assert A.dtype == E.dtype == np.float32
    assert np.linalg.norm(A - L) / np.linalg.norm(L) < 1e-4
