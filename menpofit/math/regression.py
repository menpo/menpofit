from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import get_blas_funcs

from menpo.math import pca

if TYPE_CHECKING:
    from numpy.typing import NDArray


class IRLRegression(object):
    r"""
    Class for training and applying Incremental Regularized Linear Regression.

    The solution of ridge regression only depends on the products ``X^T X`` and
    ``X^T Y``, which are sums over the samples. They are accumulated (so
    incrementing adds the new samples to them) and the normal equations are
    solved with a Cholesky factorisation, which needs ``X^T X`` to be positive
    definite: use a ridge penalty (``alpha > 0``) when there are fewer samples
    than features.

    Parameters
    ----------
    alpha : `float`, optional
        The regularization parameter of the features.
    bias : `bool`, optional
        If ``True``, a bias term is used.
    incrementable : `bool`, optional
        If ``True``, then the regression model will have the ability to get
        incremented: ``X^T X`` is kept (``n_features ** 2`` values, twice that
        while solving).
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
        self._x_sum: NDArray[Any]
        self._y_sum: NDArray[Any]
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
        # (n_samples x n_features) and Y the targets (n_samples x n_dims). Both
        # products are sums over the samples, so they are accumulated over batches:
        #   _XX = sum of X^T X  (n_features x n_features, symmetric: only its lower
        #                        triangle is computed)
        #   _XY = sum of X^T Y  (n_features x n_dims)
        # With a bias, X has a column of ones appended, which is not built (it would
        # copy X): the entries of the products that it adds are
        #   _x_sum = sum of X^T 1 (n_features), _y_sum = sum of Y^T 1 (n_dims) and
        #   _n_samples = 1^T 1.
        # The matrix has the precision of the features: float32 features give a
        # float32 matrix, half the memory of float64.
        X = np.asarray(X)
        if X.dtype not in (np.float32, np.float64):
            X = X.astype(np.float64)
        X = np.ascontiguousarray(X)
        Y = np.asarray(Y).astype(X.dtype, copy=False)
        if self._XX is None:
            n_features = X.shape[1]
            self._XX = np.zeros((n_features, n_features), dtype=X.dtype, order="F")
            self._XY = np.zeros((n_features, Y.shape[1]), dtype=X.dtype)
            self._x_sum = np.zeros(n_features, dtype=np.float64)
            self._y_sum = np.zeros(Y.shape[1], dtype=np.float64)
            self._n_samples = 0
        # X.T is Fortran ordered, so BLAS needs no copy of X
        syrk = get_blas_funcs("syrk", (X,))
        self._XX = syrk(1.0, X.T, beta=1.0, c=self._XX, lower=1, overwrite_c=1)
        self._XY += X.T.dot(Y)
        if self.bias:
            self._x_sum += X.sum(axis=0, dtype=np.float64)
            self._y_sum += Y.sum(axis=0, dtype=np.float64)
            self._n_samples += X.shape[0]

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
        right_hand_side = XY
        if self.bias:
            right_hand_side = np.hstack((XY, self._x_sum[:, None].astype(XY.dtype)))
        try:
            factor = cho_factor(XX, lower=True, overwrite_a=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                "The normal equations of the regression are not positive "
                "definite (for example, with fewer samples than features): "
                "use a ridge penalty (alpha > 0)."
            ) from error
        solution = cho_solve(factor, right_hand_side, check_finite=False)
        if not self.bias:
            self._W = solution
            return
        # With the column of ones, the system is
        #   [[XX + alpha I, x_sum], [x_sum^T, n + alpha]] [W; w0] = [XY; y_sum]
        # and its Schur complement for w0 is n + alpha - x_sum^T (XX + alpha I)^-1 x_sum
        weights, from_ones = solution[:, :-1], solution[:, -1]
        schur = self._n_samples + self.alpha - self._x_sum.dot(from_ones)
        w0 = (self._y_sum - self._x_sum.dot(weights)) / schur
        self._W = np.vstack((weights - np.outer(from_ones, w0), w0)).astype(
            weights.dtype, copy=False
        )

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` `ndarray`
            The input feature vector.

        Returns
        -------
        prediction : ``(n_dims,)`` `ndarray`
            The prediction vector.
        """
        if self.bias:
            if len(x.shape) == 1:
                x = np.hstack((x, np.ones(1)))
            else:
                x = np.hstack((x, np.ones((x.shape[0], 1))))
        W = self.W
        assert W is not None, "the model has not been trained"
        return np.dot(x, W)


class IIRLRegression(IRLRegression):
    r"""
    Class for training and applying Indirect Incremental Regularized Linear
    Regression.

    Parameters
    ----------
    alpha : `float`, optional
        The regularization parameter.
    bias : `bool`, optional
        If ``True``, a bias term is used.
    alpha2 : `float`, optional
        The regularization parameter of the Hessian.
    """

    def __init__(self, alpha: float = 0, bias: bool = False, alpha2: int = 0) -> None:
        # TODO: Can we model the bias? May need to slice off of prediction?
        super(IIRLRegression, self).__init__(alpha=alpha, bias=False)
        self.alpha2 = alpha2

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_features, n_samples)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_dims, n_samples)`` `ndarray`
            The array of target vectors.
        """
        # regularized linear regression exchanging the roles of X and Y
        super(IIRLRegression, self).train(Y, X)
        J = self.W
        assert J is not None, "the model has not been trained"
        # solve the original problem by computing the pseudo-inverse of the
        # previous solution
        # Note that everything is transposed from the above exchanging of roles
        H = J.dot(J.T)
        if self.alpha2:
            np.fill_diagonal(H, self.alpha2 + np.diag(H))
        self.W = np.linalg.solve(H, J).T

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
        # incremental least squares exchanging the roles of X and Y
        super(IIRLRegression, self).increment(Y, X)
        J = self.W
        assert J is not None, "the model has not been trained"
        # solve the original problem by computing the pseudo-inverse of the
        # previous solution
        # Note that everything is transposed from the above exchanging of roles
        H = J.dot(J.T)
        if self.alpha2:
            np.fill_diagonal(H, self.alpha2 + np.diag(H))
        self.W = np.linalg.solve(H, J)

    def predict(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""
        Makes a prediction using the trained regression model.

        Parameters
        ----------
        x : ``(n_features,)`` `ndarray`
            The input feature vector.

        Returns
        -------
        prediction : ``(n_dims,)`` `ndarray`
            The prediction vector.
        """
        W = self.W
        assert W is not None, "the model has not been trained"
        return np.dot(x, W)


def _n_components(variances: NDArray[Any], variance: float | None) -> int:
    r"""
    The number of leading components that explain at least the fraction
    `variance` of the total, from the variances of the components in
    decreasing order (at least one component; all of them for ``None``).
    A fraction within ``1e-10`` of `variance` counts as reaching it, so that a
    threshold on a cumulative fraction does not depend on its round-off.
    """
    if variance is None:
        return len(variances)
    explained = np.cumsum(variances) / np.sum(variances)
    reached = int(np.searchsorted(explained, variance - 1e-10))
    return min(reached + 1, len(variances))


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

    Parameters
    ----------
    bias : `bool`, optional
        If ``True``, a bias term is used.
    whiten : `bool`, optional
        Whether to use a whitened PCA model.
    """

    R: NDArray[Any]  # set by train

    def __init__(self, bias: bool = True, whiten: bool = False) -> None:
        self.bias = bias
        self.whiten = whiten

    def train(self, X: NDArray[Any], Y: NDArray[Any]) -> None:
        r"""
        Train the regression model.

        Parameters
        ----------
        X : ``(n_features, n_samples)`` `ndarray`
            The array of feature vectors.
        Y : ``(n_dims, n_samples)`` `ndarray`
            The array of target vectors.
        """
        if self.bias:
            # add bias
            X = np.hstack((X, np.ones((X.shape[0], 1))))

        # Whiten
        if self.whiten:
            U, l, _ = pca(X, centre=False)
            inv_eig = np.sqrt(np.linalg.inv(np.diag(l)))
            U = inv_eig.dot(U)
            X = X.dot(U.T).dot(U)

        U, _, V = np.linalg.svd(X.T.dot(Y), full_matrices=False)
        # Skinny SVD
        self.R = U.dot(V)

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
        x : ``(n_features,)`` `ndarray`
            The input feature vector.

        Returns
        -------
        prediction : ``(n_dims,)`` `ndarray`
            The prediction vector.
        """
        if self.bias:
            if len(x.shape) == 1:
                x = np.hstack((x, np.ones(1)))
            else:
                x = np.hstack((x, np.ones((x.shape[0], 1))))
        return np.dot(x, self.R)
