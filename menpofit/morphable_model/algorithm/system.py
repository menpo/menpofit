r"""The Gauss-Newton normal equations of a sum of weighted least-squares terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


class NormalEquations:
    r"""The Gauss-Newton system of a cost that is a sum of weighted terms.

    Each term is a residual :math:`r_i(\theta)` with a weight :math:`w_i`, and the
    cost is :math:`\sum_i w_i \lVert r_i \rVert^2`. A term is added with its
    residual and its Jacobian :math:`A_i = \partial r_i / \partial \theta`, and
    the step that minimises the linearised cost is

    .. math::
        \Delta\theta = -\Big(\sum_i w_i A_i^T A_i\Big)^{-1} \sum_i w_i A_i^T r_i

    The parameters are named blocks; a term gives the Jacobian of only the
    blocks it depends on.

    Parameters
    ----------
    blocks : `dict` of `str` to `int`
        The size of each block of parameters, in the order of the system.
    """

    def __init__(self, blocks: Mapping[str, int]) -> None:
        self.offsets: dict[str, slice] = {}
        start = 0
        for name, size in blocks.items():
            self.offsets[name] = slice(start, start + size)
            start += size
        self.H = np.zeros((start, start))
        self.g = np.zeros(start)
        #: :math:`\sum_i w_i \lVert r_i \rVert^2` of the terms added
        self.cost = 0.0

    def _block(self, name: str) -> slice:
        try:
            return self.offsets[name]
        except KeyError:
            raise ValueError(
                f"Unknown block {name!r}: the blocks are {list(self.offsets)}"
            ) from None

    def add(
        self,
        weight: float,
        residual: NDArray[Any],
        jacobians: Mapping[str, NDArray[Any]],
    ) -> None:
        r"""Add the term :math:`w \lVert r \rVert^2`.

        Parameters
        ----------
        weight : `float`
            The weight of the term.
        residual : ``(n,)`` `ndarray`
            The residual of the term.
        jacobians : `dict` of `str` to ``(n, block size)`` `ndarray`
            The Jacobian of the residual with respect to each block it depends
            on.
        """
        blocks = [(self._block(name), A) for name, A in jacobians.items()]
        for s, A in blocks:
            if A.shape != (len(residual), s.stop - s.start):
                raise ValueError(
                    f"Expected a Jacobian of shape {(len(residual), s.stop - s.start)}, not {A.shape}"
                )
            self.g[s] += weight * (A.T @ residual)
            for t, B in blocks:
                self.H[s, t] += weight * (A.T @ B)
        self.cost += weight * float(residual @ residual)

    def add_prior(
        self, weight: float | NDArray[Any], block: str, values: NDArray[Any]
    ) -> None:
        r"""Add :math:`\sum_j w_j \theta_{b,j}^2`, a prior on a block's values.

        Parameters
        ----------
        weight : `float` or ``(block size,)`` `ndarray`
            The weight of the prior, or a weight for each parameter of the
            block (such as identity and expression components of one shape
            model, weighted differently).
        block : `str`
            The block.
        values : ``(block size,)`` `ndarray`
            The current values of the block's parameters.
        """
        s = self._block(block)
        n = s.stop - s.start
        if values.shape != (n,):
            raise ValueError(f"Expected {n} values for {block!r}, not {values.shape}")
        w = np.broadcast_to(np.asarray(weight, dtype=float), (n,))
        idx = np.arange(s.start, s.stop)
        self.H[idx, idx] += w
        self.g[s] += w * values
        self.cost += float(w @ values**2)

    def solve(self) -> dict[str, NDArray[Any]]:
        r"""The Gauss-Newton step, per block.

        Returns
        -------
        step : `dict` of `str` to `ndarray`
            :math:`\Delta\theta` for each block.
        """
        step = -scipy.linalg.solve(self.H, self.g, assume_a="sym")
        return {name: step[s] for name, s in self.offsets.items()}
