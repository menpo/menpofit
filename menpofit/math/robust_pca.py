r"""Robust PCA with missing values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def robust_pca_missing(
    X: NDArray[Any],
    observed: NDArray[Any],
    lambda_: float | None = None,
    tol: float = 1e-6,
    max_iters: int = 1000,
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""Split a matrix with missing entries into a low-rank and a sparse part.

    Solves the principal component pursuit

    .. math::
        \min_{A, E} \lVert A \rVert_* + \lambda \lVert P_\Omega(E) \rVert_1
        \quad \text{s.t.} \quad X = A + E

    where :math:`P_\Omega` keeps the observed entries: the missing entries of
    :math:`E` are free, so :math:`A` fills them in from the low-rank
    structure of the rest. The inexact augmented Lagrange multiplier method of
    Lin, Chen and Ma, "The Augmented Lagrange Multiplier Method for Exact
    Recovery of Corrupted Low-Rank Matrices" (2010), as itwmm builds its
    in-the-wild texture models (Booth et al., TPAMI 2018).

    Parameters
    ----------
    X : ``(n_samples, n_features)`` `ndarray`
        The data. Its missing entries are ignored (they may hold anything
        finite).
    observed : ``(n_samples, n_features)`` `ndarray` of `bool`
        ``True`` where an entry of ``X`` is observed.
    lambda_ : `float` or ``None``, optional
        The weight of the sparse term; ``None`` is principal component
        pursuit's :math:`1 / \sqrt{\max(n_{samples}, n_{features})}` (Candès
        et al., "Robust Principal Component Analysis?", 2011). The best weight
        depends on the data: larger ones put less in the sparse part (with
        many missing entries a larger weight recovered the low-rank part where
        this one did not), smaller ones more (with gross outliers among the
        observed entries a weight much above this one let them into the
        low-rank part).
    tol : `float`, optional
        The fit stops when :math:`\lVert X - A - E \rVert_F` falls below
        ``tol`` times :math:`\lVert X \rVert_F` (of the observed entries).
    max_iters : `int`, optional
        The most iterations.

    Returns
    -------
    A : ``(n_samples, n_features)`` `ndarray`
        The low-rank part, the missing entries filled in.
    E : ``(n_samples, n_features)`` `ndarray`
        The sparse part (on the missing entries, whatever ``A`` leaves).
    """
    observed = np.asarray(observed, dtype=bool)
    if observed.shape != X.shape:
        raise ValueError(
            f"The mask is {observed.shape} and the data {X.shape}: they must match"
        )
    # the missing entries take no part in the norms that set the step sizes
    X = np.where(observed, X, 0).astype(X.dtype, copy=False)
    m, n = X.shape
    if lambda_ is None:
        lambda_ = 1.0 / np.sqrt(max(m, n))
    norm_fro = np.linalg.norm(X)
    norm_two = np.linalg.norm(X, ord=2)
    if norm_fro == 0:
        return np.zeros_like(X), np.zeros_like(X)
    norm_inf = np.abs(X).max() / lambda_
    Y = X / max(norm_two, norm_inf)
    A = np.zeros_like(X)
    mu = 1.25 / norm_two
    mu_bar = mu * 1e7
    rho = 1.5
    for _ in range(max_iters):
        T = X - A + Y / mu
        # shrink the observed entries; the missing ones are whatever closes the constraint
        E = np.where(observed, np.sign(T) * np.maximum(np.abs(T) - lambda_ / mu, 0), T)
        U, s, Vt = np.linalg.svd(X - E + Y / mu, full_matrices=False)
        rank = int((s > 1 / mu).sum())
        A = (U[:, :rank] * (s[:rank] - 1 / mu)) @ Vt[:rank]
        Z = X - A - E
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        if np.linalg.norm(Z) < tol * norm_fro:
            break
    return A, E
