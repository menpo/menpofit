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
    chunk_size: int = 1 << 15,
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

    The memory is that of four matrices the size of ``X``, in its type (so
    ``float32`` data halves it): every other quantity is computed a chunk of
    columns at a time, and the singular value thresholding uses the
    eigendecomposition of the small Gram matrix over the shorter side
    (accumulated in double precision).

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
    chunk_size : `int`, optional
        The number of columns (of the longer side) processed at once.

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
    if X.shape[0] > X.shape[1]:
        A, E = robust_pca_missing(X.T, observed.T, lambda_, tol, max_iters, chunk_size)
        return A.T, E.T
    dtype = X.dtype if np.issubdtype(X.dtype, np.floating) else np.dtype(np.float64)
    # the missing entries take no part in the norms that set the step sizes
    X = np.where(observed, X, 0).astype(dtype, copy=False)
    m, n = X.shape
    chunks = [slice(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
    if lambda_ is None:
        lambda_ = 1.0 / np.sqrt(max(m, n))
    G = np.zeros((m, m))
    for c in chunks:
        Xc = X[:, c].astype(np.float64)
        G += Xc @ Xc.T
    norm_fro = float(np.sqrt(np.trace(G)))
    if norm_fro == 0:
        return np.zeros_like(X), np.zeros_like(X)
    norm_two = float(np.sqrt(np.linalg.eigvalsh(G)[-1]))
    norm_inf = float(np.abs(X).max()) / lambda_
    Y = (X / max(norm_two, norm_inf)).astype(dtype, copy=False)
    A = np.zeros_like(X)
    E = np.zeros_like(X)
    mu = 1.25 / norm_two
    mu_bar = mu * 1e7
    rho = 1.5
    for _ in range(max_iters):
        # E: shrink the observed entries of X - A + Y / mu, the missing ones closing the constraint; and the Gram
        # matrix of M = X - E + Y / mu, whose singular values, thresholded, give the new A
        G[:] = 0
        for c in chunks:
            T = X[:, c] - A[:, c] + Y[:, c] / mu
            E[:, c] = np.where(
                observed[:, c], np.sign(T) * np.maximum(np.abs(T) - lambda_ / mu, 0), T
            )
            Mc = (X[:, c] - E[:, c] + Y[:, c] / mu).astype(np.float64)
            G += Mc @ Mc.T
        # M = U S V^T, so A = U max(S - 1/mu, 0) V^T = U diag(max(s - 1/mu, 0) / s) U^T M
        eigenvalues, U = np.linalg.eigh(G)
        s = np.sqrt(np.maximum(eigenvalues, 0))
        keep = s > 1 / mu
        K = (U[:, keep] * ((s[keep] - 1 / mu) / s[keep])) @ U[:, keep].T
        residual = 0.0
        for c in chunks:
            Mc = (X[:, c] - E[:, c] + Y[:, c] / mu).astype(np.float64)
            A[:, c] = K @ Mc
            Z = X[:, c] - A[:, c] - E[:, c]
            Y[:, c] += mu * Z
            residual += float(np.sum(Z.astype(np.float64) ** 2))
        mu = min(mu * rho, mu_bar)
        if np.sqrt(residual) < tol * norm_fro:
            break
    return A, E
