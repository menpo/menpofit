from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import get_blas_funcs

from menpo.math import pca

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _n_components(variances: NDArray[Any], variance: float | None) -> int:
    r"""
    The number of leading components that explain at least the fraction
    `variance` of the total, from the variances of the components in
    decreasing order (at least one component; all of them for ``None``).
    """
    if variance is None:
        return len(variances)
    explained = np.cumsum(variances) / np.sum(variances)
    return min(int(np.searchsorted(explained, variance)) + 1, len(variances))


def _with_bias(x: NDArray[Any], R: NDArray[Any], bias: bool) -> NDArray[Any]:
    # the weights of a bias are the last row of R
    if bias:
        return np.dot(x, R[:-1]) + R[-1]
    return np.dot(x, R)


def _centred(
    X: NDArray[Any], Y: NDArray[Any], bias: bool
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    # with a bias, the features and targets are centred: the intercept is then
    # given by their means, and the principal components are those of the
    # variance about the mean
    if not bias:
        return X, Y, np.zeros(X.shape[1]), np.zeros(Y.shape[1])
    x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
    return X - x_mean, Y - y_mean, x_mean, y_mean


def _with_intercept(
    W: NDArray[Any], x_mean: NDArray[Any], y_mean: NDArray[Any], bias: bool
) -> NDArray[Any]:
    # the weights of centred data, with the intercept y_mean - x_mean W as the
    # last row when there is a bias
    if not bias:
        return W
    return np.vstack((W, y_mean - x_mean.dot(W)))


class IRLRegression(object):
    r"""
    Class for training and applying Incremental Regularized Linear Regression.

    Ridge regression of the targets ``Y`` on the features ``X``. With a bias,
    the intercept is not penalised: the features and targets are centred on
    their means, ``W = (X_c^T X_c + alpha I)^-1 X_c^T Y_c`` and the intercept
    is ``b = mean(Y) - mean(X) W``, so shifting the features does not change
    the predictions. The solution only depends on the means and the
    co-moments ``X_c^T X_c`` and ``X_c^T Y_c``, which are merged batch by
    batch (incrementing gives exactly the model trained on all the samples).
    The normal equations are solved with a Cholesky factorisation, which
    needs ``X_c^T X_c`` to be positive definite: use a ridge penalty
    (``alpha > 0``) when there are fewer samples than features.

    Parameters
    ----------
    alpha : `float`, optional
        The regularization parameter of the features.
    bias : `bool`, optional
        If ``True``, an (unpenalised) bias term is used. The trained weights
        `W` then have the bias as their last row.
    incrementable : `bool`, optional
        If ``True``, then the regression model will have the ability to get
        incremented: ``X_c^T X_c`` is kept (``n_features ** 2`` values, twice
        that while solving).
    """

    def __init__(
        self, alpha: float = 0, bias: bool = True, incrementable: bool = False
    ) -> None:
        self.alpha = alpha
        self.bias = bias
        self.incrementable = incrementable
        self._W: NDArray[Any] | None = None
        self._XX: NDArray[Any] | None = None
        self._XY: NDArray[Any] | None = None
        self._x_mean: NDArray[np.float64]
        self._y_mean: NDArray[np.float64]
        self._n_samples: int

    @property
    def W(self) -> NDArray[Any] | None:
        # an incrementable model is solved when its weights are needed, after
        # all the batches that were added
        if self._W is None and self._XX is not None:
            self._solve()
        return self._W

    @W.setter
    def W(self, value: NDArray[Any] | None) -> None:
        self._W = value

    def __getstate__(self) -> dict[str, Any]:
        self.W  # a model is saved solved
        return self.__dict__

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.
        """
        self._XX = self._W = None
        self._accumulate(X, Y)
        if not self.incrementable:
            self._solve()

    def increment(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Incrementally update the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.

        Raises
        ------
        ValueError
            Model is not incrementable
        """
        if not self.incrementable:
            raise ValueError("Model is not incrementable")
        self._accumulate(X, Y)
        self._W = None

    def _accumulate(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        # Ridge regression is W = (X^T X + alpha I)^-1 X^T Y, with X the features
        # (n_samples x n_features) and Y the targets (n_samples x n_dims). Kept
        # over the batches:
        #   _XX = X^T X  (n_features x n_features, symmetric: only its lower
        #                 triangle is computed)
        #   _XY = X^T Y  (n_features x n_dims)
        # With a bias, X and Y are centred on their means (kept in float64 with
        # the sample count), which leaves the intercept unpenalised and keeps the
        # matrix well conditioned whatever the offset of the features. A batch
        # is centred on its own means and merged with the totals (Chan et al.):
        # with n_a, n_b samples and dx, dy the differences of the batch means
        # from the running means,
        #   _XX += X_b^T X_b + n_a n_b / (n_a + n_b) dx dx^T
        #   _XY += X_b^T Y_b + n_a n_b / (n_a + n_b) dx dy^T
        # The matrix has the precision of the features: float32 features give a
        # float32 matrix, half the memory of float64.
        X = np.asarray(X)
        if X.dtype not in (np.float32, np.float64):
            X = X.astype(np.float64)
        X = np.ascontiguousarray(X)
        Y = np.asarray(Y).astype(X.dtype, copy=False)
        n_batch, n_features = X.shape
        if self._XX is None:
            self._XX = np.zeros((n_features, n_features), dtype=X.dtype, order="F")
            self._XY = np.zeros((n_features, Y.shape[1]), dtype=X.dtype)
            self._x_mean = np.zeros(n_features)
            self._y_mean = np.zeros(Y.shape[1])
            self._n_samples = 0
        assert self._XY is not None
        syrk = get_blas_funcs("syrk", (X,))
        if not self.bias:
            # X.T is Fortran ordered, so BLAS needs no copy of X
            self._XX = syrk(1.0, X.T, beta=1.0, c=self._XX, lower=1, overwrite_c=1)
            self._XY += X.T.dot(Y)
            return
        x_mean = X.mean(axis=0, dtype=np.float64)
        y_mean = Y.mean(axis=0, dtype=np.float64)
        Y_centred = (Y - y_mean).astype(X.dtype, copy=False)
        # centre the features a block of rows at a time, to bound the copy
        rows = max(1, 2**22 // n_features)
        for start in range(0, n_batch, rows):
            block = (X[start : start + rows] - x_mean).astype(X.dtype, copy=False)
            self._XX = syrk(1.0, block.T, beta=1.0, c=self._XX, lower=1, overwrite_c=1)
            self._XY += block.T.dot(Y_centred[start : start + rows])
        n_total = self._n_samples + n_batch
        if self._n_samples:
            dx, dy = x_mean - self._x_mean, y_mean - self._y_mean
            scale = self._n_samples * n_batch / n_total
            syr = get_blas_funcs("syr", (self._XX,))
            self._XX = syr(
                scale, dx.astype(X.dtype), lower=1, a=self._XX, overwrite_a=1
            )
            self._XY += (scale * np.outer(dx, dy)).astype(X.dtype)
            self._x_mean += dx * (n_batch / n_total)
            self._y_mean += dy * (n_batch / n_total)
        else:
            self._x_mean, self._y_mean = x_mean, y_mean
        self._n_samples = n_total

    def _solve(self) -> None:
        # The factorisation overwrites its matrix: when the model can be
        # incremented, the sums are kept and a copy is factorised.
        XX, XY = self._XX, self._XY
        assert XX is not None and XY is not None  # accumulated before solving
        if self.incrementable:
            XX = XX.copy(order="F")
        else:
            self._XX = self._XY = None
        if self.alpha:
            XX[np.diag_indices_from(XX)] += self.alpha
        try:
            factor = cho_factor(XX, lower=True, overwrite_a=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                "The normal equations of the regression are not positive "
                "definite (for example, with fewer samples than features): "
                "use a ridge penalty (alpha > 0)."
            ) from error
        weights = cho_solve(factor, XY, check_finite=False)
        if not self.bias:
            self._W = weights
            return
        intercept = self._y_mean - self._x_mean.dot(weights)
        self._W = np.vstack((weights, intercept.astype(weights.dtype)))

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` or ``(n_samples, n_features)`` `ndarray`
            The input feature vector(s).

        Returns
        -------
        prediction : ``(n_dims,)`` or ``(n_samples, n_dims)`` `ndarray`
            The prediction vector(s).
        """
        W = self.W
        assert W is not None, "the model has not been trained"
        return _with_bias(x, W, self.bias)


class IIRLRegression(IRLRegression):
    r"""
    Class for training and applying Indirect Incremental Regularized Linear
    Regression.

    The roles of the features and the targets are exchanged: a linear model of
    the features, ``x ~ dp J + b``, is learnt by ridge regression
    (:map:`IRLRegression`, with penalty `alpha` and an unpenalised bias ``b``),
    and a target is predicted with the regularised pseudo-inverse of ``J``,

        ``dp = (x - b) J^T (J J^T + alpha2 I)^-1``,

    which is computed from the singular value decomposition of ``J``
    (``J = U S V^T`` gives ``V S (S^2 + alpha2 I)^-1 U^T``), without forming
    ``J J^T``. With ``alpha2 = 0`` this is the Moore-Penrose pseudo-inverse.

    Parameters
    ----------
    alpha : `float`, optional
        The regularization parameter of the linear model of the features.
    bias : `bool`, optional
        If ``True``, the linear model of the features has a bias ``b``, which
        is subtracted from the features before applying the pseudo-inverse.
        The trained weights `W` then have the offset ``-b W`` as their last
        row.
    alpha2 : `float`, optional
        The regularization parameter of the Hessian ``J J^T``. It is absolute,
        so it depends on the scale of the features: the default suits pixel
        features in ``[0, 1]`` and keeps the pseudo-inverse from amplifying the
        near-zero singular values of ``J`` (``J`` has at most the rank of the
        training displacements).
    incrementable : `bool`, optional
        If ``True``, then the regression model will have the ability to get
        incremented.
    """

    def __init__(
        self,
        alpha: float = 0,
        bias: bool = True,
        alpha2: float = 1e-4,
        incrementable: bool = False,
    ) -> None:
        super(IIRLRegression, self).__init__(
            alpha=alpha, bias=bias, incrementable=incrementable
        )
        self.alpha2 = alpha2

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.
        """
        # the linear model of the features, exchanging the roles of X and Y
        super(IIRLRegression, self).train(Y, X)

    def increment(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Incrementally update the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.

        Raises
        ------
        ValueError
            Model is not incrementable
        """
        super(IIRLRegression, self).increment(Y, X)

    def _solve(self) -> None:
        # the linear model of the features: J (n_dims x n_features), with the
        # bias b as its last row
        super(IIRLRegression, self)._solve()
        J = self._W
        assert J is not None
        if self.bias:
            J, b = J[:-1], J[-1]
        # J^T (J J^T + alpha2 I)^-1 = V S (S^2 + alpha2 I)^-1 U^T
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        # singular values that are zero up to round-off are dropped, as by a
        # pseudo-inverse
        keep = s > s[0] * max(J.shape) * np.finfo(s.dtype).eps
        gains = np.zeros_like(s)
        gains[keep] = s[keep] / (s[keep] ** 2 + self.alpha2)
        W = (Vt.T * gains).dot(U.T)
        if self.bias:
            # (x - b) W = x W - b W
            W = np.vstack((W, -b.dot(W)))
        self._W = W


class PCRRegression(object):
    r"""
    Class for training and applying Multivariate Linear Regression using
    Principal Component Regression.

    With a bias, the features and targets are centred on their means. The
    features are decomposed as ``X = U S V^T`` and the least-squares
    regression is solved on the leading ``k`` components,
    ``R = V_k S_k^-1 U_k^T Y``; the intercept ``mean(Y) - mean(X) R`` is the
    last row of `R`.

    Parameters
    ----------
    variance : `float` or ``None``, optional
        The fraction of the variance of the features (the sum of the squared
        singular values; with a bias, the variance about the mean) that is
        kept: the smallest number of components that explain at least this
        fraction (at least one). If ``None``, all the components with
        non-zero singular values are kept.
    bias : `bool`, optional
        If ``True``, an intercept is used and the features are centred. If
        ``False``, the regression goes through the origin and the components
        are those of the uncentred features.
    """

    R: NDArray[Any]  # set by train
    V: NDArray[Any]

    def __init__(self, variance: float | None = None, bias: bool = True) -> None:
        self.variance = variance
        self.bias = bias

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.
        """
        X, Y, x_mean, y_mean = _centred(X, Y, self.bias)
        U, s, V = np.linalg.svd(X, full_matrices=False)
        # singular values that are zero up to round-off carry no variance
        s = s[s > s[0] * max(X.shape) * np.finfo(s.dtype).eps]
        k = _n_components(s**2, self.variance)
        self.V = V[:k]
        self.R = _with_intercept(
            (self.V.T / s[:k]).dot(U[:, :k].T.dot(Y)), x_mean, y_mean, self.bias
        )

    def increment(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Incrementally update the regression model.

        Parameters
        ----------
        X : ``(n_features, n_samples)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_dims, n_samples)`` `ndarray`
            The array of target vectors.

        Raises
        ------
        ValueError
            Model is not incrementable
        """
        raise NotImplementedError()

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` or ``(n_samples, n_features)`` `ndarray`
            The input feature vector(s).

        Returns
        -------
        prediction : ``(n_dims,)`` or ``(n_samples, n_dims)`` `ndarray`
            The prediction vector(s).
        """
        return _with_bias(x, self.R, self.bias)


class OptimalLinearRegression(object):
    r"""
    Class for training and applying Multivariate Linear Regression using optimal
    reconstructions.

    With a bias, the features and targets are centred on their means (the
    intercept is the last row of `R`). The features are projected on their
    leading ``k`` principal components and whitened, ``Z = X U_k^T
    L_k^-1/2``. The optimal reconstruction (reduced-rank regression) basis
    ``V`` is given by the eigenvectors of ``Z^T Y Y^T Z`` with non-zero
    eigenvalues, and the targets are regressed by least squares on ``Z V``.
    As every non-zero eigenvector is kept, ``Z V`` spans the same space for
    the targets as ``Z`` (the columns of ``Z^T Y``), so the predictions equal
    those of :map:`PCRRegression` with the same `variance`.

    Parameters
    ----------
    variance : `float` or ``None``, optional
        The fraction of the variance of the features that is kept (with a
        bias, the variance about the mean): the smallest number of principal
        components that explain at least this fraction (at least one). If
        ``None``, all the components are kept.
    bias : `bool`, optional
        If ``True``, an intercept is used and the features are centred.
    """

    R: NDArray[Any]  # set by train

    def __init__(self, variance: float | None = None, bias: bool = True) -> None:
        self.variance = variance
        self.bias = bias

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.
        """
        X, Y, x_mean, y_mean = _centred(X, Y, self.bias)

        # Reduce variance of X: the whitened leading components
        U, l, _ = pca(X, centre=False)
        k = _n_components(l, self.variance)
        U = U[:k] / np.sqrt(l[:k])[:, None]

        # The eigenvectors of A_tilde = U X^T Y Y^T X U^T are the left singular
        # vectors of U X^T Y, which is far smaller than X^T Y Y^T X
        V, s, _ = np.linalg.svd(U.dot(X.T.dot(Y)), full_matrices=False)
        V = V[:, s > s[0] * max(V.shape) * np.finfo(s.dtype).eps]
        H = V.T.dot(U)

        self.R = _with_intercept(
            H.T.dot(np.linalg.pinv(X.dot(H.T)).dot(Y)), x_mean, y_mean, self.bias
        )

    def increment(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Incrementally update the regression model.

        Parameters
        ----------
        X : ``(n_features, n_samples)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_dims, n_samples)`` `ndarray`
            The array of target vectors.

        Raises
        ------
        ValueError
            Model is not incrementable
        """
        raise NotImplementedError()

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` or ``(n_samples, n_features)`` `ndarray`
            The input feature vector(s).

        Returns
        -------
        prediction : ``(n_dims,)`` or ``(n_samples, n_dims)`` `ndarray`
            The prediction vector(s).
        """
        return _with_bias(x, self.R, self.bias)


class OPPRegression(object):
    r"""
    Class for training and applying Multivariate Linear Regression using
    Orthogonal Procrustes Problem reconstructions.

    The regressor is the matrix with orthonormal columns closest to mapping
    the features to the targets, ``R = argmin ||X R - Y||`` subject to
    ``R^T R = I``, given by ``R = U V^T`` from the SVD ``X^T Y = U S V^T``.

    Parameters
    ----------
    bias : `bool`, optional
        If ``True``, a bias term is used.
    whiten : `bool`, optional
        If ``True``, the features (with the column of ones for the bias) are
        first whitened with their uncentred PCA, ``Z = X U^T L^-1/2``, so that
        ``Z^T Z / (n_samples - 1) = I``; the same transform is applied when
        predicting (it is folded into `R`).
    """

    R: NDArray[Any]  # set by train
    whitening: NDArray[Any] | None  # set by train

    def __init__(self, bias: bool = True, whiten: bool = False) -> None:
        self.bias = bias
        self.whiten = whiten

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_samples, n_features)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_samples, n_dims)`` `ndarray`
            The array of target vectors.
        """
        if self.bias:
            # add bias
            X = np.hstack((X, np.ones((X.shape[0], 1))))

        self.whitening = None
        if self.whiten:
            U, l, _ = pca(X, centre=False)
            self.whitening = U.T / np.sqrt(l)
            X = X.dot(self.whitening)

        # Skinny SVD
        U, _, V = np.linalg.svd(X.T.dot(Y), full_matrices=False)
        self.R = U.dot(V)
        if self.whitening is not None:
            self.R = self.whitening.dot(self.R)

    def increment(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Incrementally update the regression model.

        Parameters
        ----------
        X : ``(n_features, n_samples)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_dims, n_samples)`` `ndarray`
            The array of target vectors.

        Raises
        ------
        ValueError
            Model is not incrementable
        """
        raise NotImplementedError()

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` or ``(n_samples, n_features)`` `ndarray`
            The input feature vector(s).

        Returns
        -------
        prediction : ``(n_dims,)`` or ``(n_samples, n_dims)`` `ndarray`
            The prediction vector(s).
        """
        return _with_bias(x, self.R, self.bias)
