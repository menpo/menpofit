from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from menpofit import checks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from menpofit.aam.algorithm.lk import LucasKanadeBaseInterface


class HeldOutResidual:
    r"""
    How an appearance model's residual behaves on images it was not trained on, for every number of components:
    the variance per dimension, and the effective number of independent dimensions. They give the weight of the
    priors in a MAP fit (see :meth:`tempered_variance`).

    Both are estimated by k-fold cross-validation of the model's PCA on its training samples: each fold's samples
    are projected onto the PCA of the other folds. With :math:`e` the residual of a held-out sample after projection
    onto the first :math:`q` components and :math:`\Sigma` its covariance,

    - the variance per dimension is :math:`\sigma^2_q = \operatorname{tr}\Sigma / d`, from the mean of
      :math:`\|e\|^2`;
    - the effective number of independent dimensions is the participation ratio
      :math:`d_q = (\operatorname{tr}\Sigma)^2 / \operatorname{tr}(\Sigma^2)`. :math:`\operatorname{tr}(\Sigma^2)` is
      estimated by the mean of :math:`(e_i^T e_j)^2` over pairs of distinct samples of a fold, which is unbiased for
      independent residuals of mean zero.

    Parameters
    ----------
    variance : ``(n_components + 1,)`` `ndarray`
        The held-out residual variance per dimension for 0, 1, ... components.
    effective_dimensions : ``(n_components + 1,)`` `ndarray`
        The effective number of independent dimensions of the held-out residual for 0, 1, ... components.
    n_features : `int`
        The number of dimensions of the samples.
    """

    def __init__(
        self,
        variance: NDArray[Any],
        effective_dimensions: NDArray[Any],
        n_features: int,
    ) -> None:
        self.variance = variance
        self.effective_dimensions = effective_dimensions
        self.n_features = n_features

    @classmethod
    def init_from_samples(
        cls,
        samples: NDArray[Any],
        max_components: int | None = None,
        n_folds: int = 5,
        max_samples: int = 500,
        seed: int = 0,
    ) -> HeldOutResidual:
        r"""
        Estimates the held-out residual from the training samples of a PCA model.

        Parameters
        ----------
        samples : ``(n_samples, n_features)`` `ndarray`
            The vectorized training samples.
        max_components : `int` or ``None``, optional
            The largest number of components to estimate the residual for. If ``None``, every number that the
            folds support. It is capped at the number of components a fold's PCA has.
        n_folds : `int`, optional
            The number of cross-validation folds: fewer if there are fewer than 2 samples per fold.
        max_samples : `int`, optional
            At most this many samples (chosen at random) are used, which bounds the cost for large training sets.
        seed : `int`, optional
            The seed of the random choice of samples and folds.

        Returns
        -------
        residual : :map:`HeldOutResidual`
            The held-out residual statistics.

        Raises
        ------
        ValueError
            There are fewer than 4 samples.
        """
        samples = np.asarray(samples, dtype=float)
        n_samples, n_features = samples.shape
        if n_samples < 4:
            raise ValueError(
                "The held-out residual needs at least 4 samples (2 folds of 2); there are {}".format(
                    n_samples
                )
            )
        rng = np.random.RandomState(seed)
        order = rng.permutation(n_samples)[:max_samples]
        # every fold needs 2 samples, for the pairs that estimate tr(S^2)
        folds = np.array_split(order, min(n_folds, len(order) // 2))
        # the folds' PCAs have at most (the number of samples of the other folds - 1) components
        n_components = min(len(order) - len(folds[0]) - 1, n_features)
        if max_components is not None:
            n_components = min(n_components, max_components)

        norms = np.zeros(n_components + 1)
        pair_products = np.zeros(n_components + 1)
        n_pairs = 0
        for k, fold in enumerate(folds):
            rest = np.hstack([f for i, f in enumerate(folds) if i != k])
            mean = samples[rest].mean(axis=0)
            _, _, components = np.linalg.svd(samples[rest] - mean, full_matrices=False)
            held_out = samples[fold] - mean
            # the held-out residuals' Gram matrix for q components is G - P_q P_q^T, with P the projections
            gram = held_out @ held_out.T
            projections = held_out @ components[:n_components].T
            distinct = ~np.eye(len(fold), dtype=bool)
            for q in range(n_components + 1):
                if q > 0:
                    gram -= np.outer(projections[:, q - 1], projections[:, q - 1])
                norms[q] += np.trace(gram)
                pair_products[q] += np.sum(gram[distinct] ** 2)
            n_pairs += len(fold) * (len(fold) - 1)

        trace = norms / len(order)
        return cls(
            variance=trace / n_features,
            effective_dimensions=trace**2 / (pair_products / n_pairs),
            n_features=n_features,
        )

    @property
    def max_components(self) -> int:
        r"""
        The largest number of components the residual is known for.

        :type: `int`
        """
        return len(self.variance) - 1

    def tempered_variance(
        self, n_components: int, n_sampled: int | None = None
    ) -> float:
        r"""
        The residual variance per dimension of a fit with the first `n_components` components, tempered for the
        correlation of its residuals: :math:`\sigma^2_q\, n / d_q`, with :math:`n` the number of sampled
        dimensions.

        A fit's cost, :math:`\|r\|^2 / \sigma^2` plus its priors or other terms, treats the :math:`n` residuals as
        independent. They behave as :math:`d_q` independent ones, so the data term is tempered by :math:`d_q / n`
        (at most 1): its variance is :math:`\sigma^2_q n / d_q`. It is the weight of the priors of a MAP AAM fit
        relative to the sum of squared residuals. For a sub-sampled fit the effective number of dimensions is
        taken to be unchanged, which holds if the residual's correlation extends further than the sampling step.

        Parameters
        ----------
        n_components : `int`
            The number of components of the model that is fitted. If it is more than the residual is known for,
            the residual of the largest number known is used.
        n_sampled : `int` or ``None``, optional
            The number of dimensions the fit samples. If ``None``, all of them.

        Returns
        -------
        variance : `float`
            The tempered residual variance.
        """
        q = min(n_components, self.max_components)
        n = self.n_features if n_sampled is None else n_sampled
        return float(self.variance[q] * max(1.0, n / self.effective_dimensions[q]))


def tempered_variances(
    residuals: Sequence[HeldOutResidual | None] | None,
    interfaces: Sequence[LucasKanadeBaseInterface[Any]],
    given: float | Sequence[float] | None,
    param_name: str,
) -> list[float | None]:
    r"""
    The tempered residual variance of each scale's fit: the `given` one (one for all scales, or one per scale), or
    the held-out residual's for the fit's number of appearance components and its sampling. A scale without a
    held-out residual (a model trained on fewer than 4 images, or by an older menpofit) gets ``None``, with a
    warning.

    Parameters
    ----------
    residuals : `list` of :map:`HeldOutResidual` or ``None``, or ``None``
        The model's held-out residuals, per scale.
    interfaces : `list` of :map:`LucasKanadeBaseInterface`
        The fit's interfaces, per scale: their appearance models and sampling masks.
    given : `float` or `list` of `float` or ``None``
        The variances given by the user, if any.
    param_name : `str`
        The name of the user's parameter, for the messages.

    Returns
    -------
    variances : `list` of `float` or ``None``
        The variance per scale.
    """
    n_scales = len(interfaces)
    if given is not None:
        return list(
            checks.check_multi_scale_param(n_scales, (int, float), param_name, given)
        )
    residuals = residuals or [None] * n_scales
    if any(r is None for r in residuals):
        warnings.warn(
            "The model has no held-out residual (it was trained on fewer than 4 images, or by an older menpofit): "
            "the fit uses the appearance models' noise variance, which is the training images' residual and too "
            "small. Retrain the model, or give a {}.".format(param_name)
        )
    return [
        None
        if r is None
        else r.tempered_variance(
            i.appearance_model.n_components, n_sampled=len(i.i_mask)
        )
        for r, i in zip(residuals, interfaces)
    ]
