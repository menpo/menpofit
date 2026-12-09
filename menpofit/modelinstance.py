from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast

import numpy as np

from menpo.base import Targetable, Vectorizable
from menpo.model import MeanLinearVectorModel, PCAModel
from menpo.model.vectorizable import VectorizableBackedModel
from menpo.shape import PointCloud, mean_pointcloud

from menpofit.builder import align_shapes
from menpofit.differentiable import DP

if TYPE_CHECKING:
    from collections.abc import Sequence
    from numpy.typing import NDArray


class _SimilarityModel(
    VectorizableBackedModel[PointCloud], MeanLinearVectorModel[PointCloud]
):
    # a linear model of shapes: what takes or gives an instance takes or gives a shape
    def __init__(self, components: NDArray[Any], mean: PointCloud) -> None:
        MeanLinearVectorModel.__init__(self, components, mean.as_vector())
        VectorizableBackedModel.__init__(self, mean)

    def __str__(self) -> str:
        str_out = (
            "Similarity Transform Model \n"
            " - # features:           {}\n"
            " - total # components:   {}\n"
            " - components shape:     {}\n".format(
                self.n_features, self.n_components, self.components.shape
            )
        )
        return str_out


def similarity_2d_instance_model(shape: PointCloud) -> _SimilarityModel:
    r"""
    Creates a `menpo.model.MeanLinearModel` that encodes the 2D similarity
    transforms that can be applied on a 2D shape that consists of `n_points`.

    Parameters
    ----------
    shape : `menpo.shape.PointCloud`
        The input 2D shape.

    Returns
    -------
    model : `subclass` of `menpo.model.MeanLinearModel`
        Linear model with four components, the linear combinations of which
        represent the original shape under a similarity transform. The model is
        exhaustive (that is, all possible similarity transforms can be expressed
        with the model).
    """
    shape_vector = shape.as_vector()
    components = np.zeros((4, shape_vector.shape[0]))
    components[0, :] = shape_vector  # Comp. 1 - just the shape
    rotated_ccw = shape.points[:, ::-1].copy()  # flip x,y -> y,x
    rotated_ccw[:, 0] = -rotated_ccw[:, 0]  # negate (old) y
    components[1, :] = rotated_ccw.flatten()  # C2 - the shape rotated 90 degs
    components[2, ::2] = 1  # Tx
    components[3, 1::2] = 1  # Ty
    return _SimilarityModel(components, shape)


class ModelInstance(Targetable, Vectorizable, DP):
    r"""
    Base class for creating a model that can produce a target
    `menpo.shape.PointCloud` and knows how to compute its own derivative with
    respect to its parametrisation.

    Parameters
    ----------
    model : `class`
        The trained model (e.g. `menpo.model.PCAModel`).
    """

    def __init__(self, model: PCAModel[PointCloud]) -> None:
        self.model = model
        self._target: PointCloud | None = None
        # set all weights to 0 (yielding the mean, first call to
        # from_vector_inplace() or set_target() will update this)
        self._weights = np.zeros(self.model.n_components)

    @property
    def n_weights(self) -> int:
        r"""
        The number of parameters in the linear model.

        :type: `int`
        """
        return self.model.n_components

    @property
    def weights(self) -> NDArray[Any]:
        r"""
        The weights of the model.

        :type: ``(n_weights,)`` `ndarray`
        """
        return self._weights

    @property
    def target(self) -> PointCloud:
        r"""
        The current `menpo.shape.PointCloud` that this object produces.

        :type: `menpo.shape.PointCloud`
        """
        # None until the first set_target(), which Targetable does not allow for
        return cast("PointCloud", self._target)

    def _target_setter(self, new_target: PointCloud) -> None:
        r"""
        Called by the Targetable framework when set_target() is called.
        This method **ONLY SETS THE NEW TARGET** it does no synchronisation
        logic (for that, see _sync_state_from_target())
        """
        self._target = new_target

    def _new_target_from_state(self) -> PointCloud:
        r"""
        Return the appropriate target for the parameters provided.
        Subclasses can override this.

        Returns
        -------
        new_target : model instance
        """
        return self.model.instance(self.weights)

    def _sync_state_from_target(self) -> None:
        # 1. Find the optimum parameters and set them
        self._weights = self._weights_for_target(self.target)
        # 2. Find the closest target the model can reproduce and trigger an
        # update of our transform
        self._target_setter(self._new_target_from_state())

    def _weights_for_target(self, target: PointCloud) -> NDArray[Any]:
        r"""
        Return the appropriate model weights for target provided.
        Subclasses can override this.

        Parameters
        ----------

        target: model instance
            The target that the statistical model will try to reproduce

        Returns
        -------

        weights: (P,) ndarray
            Weights of the statistical model that generate the closest
            instance to the requested target
        """
        return self.model.project(target)

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the current parameters of this transform - this is the
        just the linear model's weights

        Returns
        -------
        params : (`n_parameters`,) ndarray
            The vector of parameters
        """
        return self.weights

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        r"""
        Updates this `menpofit.modelinstance.ModelInstance` from it's
        vectorized form (in this case, simply the weights on the linear model)
        """
        self._weights = vector
        self._sync_target_from_state()


class GlobalSimilarityModel(Targetable, Vectorizable):
    r"""
    Class for creating a model that represents a global similarity transform
    (in-plane rotation, scaling, translation).

    Parameters
    ----------
    data : `list` of `menpo.shape.PointCloud`
        The `list` of shapes to use as training data.
    """

    def __init__(self, data: Sequence[PointCloud], **kwargs: Any) -> None:
        from menpofit.transform import DifferentiableAlignmentSimilarity

        aligned_shapes = align_shapes(data)
        self.mean = mean_pointcloud(aligned_shapes)
        # Default target is the mean
        self._target = self.mean
        self.transform = DifferentiableAlignmentSimilarity(self.target, self.target)

    @property
    def n_weights(self) -> int:
        r"""
        The number of parameters in the linear model.

        :type: `int`
        """
        return 4

    @property
    def weights(self) -> NDArray[Any]:
        r"""
        The weights of the model.

        :type: ``(n_weights,)`` `ndarray`
        """
        return self.transform.as_vector()

    @property
    def target(self) -> PointCloud:
        r"""
        The current `menpo.shape.PointCloud` that this object produces.

        :type: `menpo.shape.PointCloud`
        """
        return self._target

    def set_target(self, new_target: PointCloud) -> None:
        r"""
        Update this object so that it attempts to recreate the ``new_target``.

        Parameters
        ----------
        new_target : `menpo.shape.PointCloud`
            The new target that this object should try and regenerate.
        """
        self.transform.set_target(new_target)
        self._target = self.transform.apply(self.mean)

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the current parameters of this transform - this is the
        just the linear model's weights

        Returns
        -------
        params : (`n_parameters`,) ndarray
            The vector of parameters
        """
        return self.transform.as_vector()

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        self.transform._from_vector_inplace(vector)
        self._target = self.transform.apply(self.mean)

    @property
    def n_dims(self) -> int:
        r"""
        The number of dimensions of the spatial instance of the model.

        :type: `int`
        """
        return self.mean.n_dims

    def d_dp(self, _: NDArray[Any] | None) -> NDArray[Any]:
        r"""
        Returns the Jacobian of the similarity model reshaped in order to have
        the standard Jacobian shape, i.e. ``(n_points, n_weights, n_dims)``
        which maps to ``(n_features, n_components, n_dims)`` on the linear model.

        Returns
        -------
        jacobian : ``(n_features, n_components, n_dims)`` `ndarray`
            The Jacobian of the model in the standard Jacobian shape.
        """
        # Always evaluated at the mean shape
        return self.transform.d_dp(self.mean.points)


class PDM(ModelInstance):
    r"""
    Class for building a Point Distribution Model. It is a specialised version
    of :map:`ModelInstance` for use with spatial data.

    Parameters
    ----------
    data : `list` of `menpo.shape.PointCloud` or `menpo.model.PCAModel` instance
        If a `list` of `menpo.shape.PointCloud`, then a `menpo.model.PCAModel`
        will be trained from those training shapes. Otherwise, a trained
        `menpo.model.PCAModel` instance can be provided.
    max_n_components : `int` or ``None``, optional
        The maximum number of components that the model will keep. If ``None``,
        then all the components will be kept.
    """

    def __init__(
        self,
        data: Sequence[PointCloud] | PCAModel[PointCloud],
        max_n_components: int | float | None = None,
    ) -> None:
        if isinstance(data, PCAModel):
            shape_model = data
        else:
            aligned_shapes = align_shapes(data)
            shape_model = PCAModel(aligned_shapes)

        if max_n_components is not None:
            shape_model.trim_components_inplace(max_n_components)
        super(PDM, self).__init__(shape_model)
        # Default target is the mean
        self._target = self.model.mean()

    @property
    def n_components(self) -> int:
        r"""
        The number of components of the model.

        :type: `int`
        """
        return self.model.n_components

    def trim_components(self, n_components: int | float) -> PDM:
        r"""
        Returns a new instance that uses only the first ``n_components``
        components of the model, and leaves this one as it is. Its model is
        the trimmed model (see `menpo.model.PCAVectorModel.trim_components`): it
        shares the arrays of this one, so nothing large is copied, and the two
        can not change each other. It is a new instance, made from that model:
        its target is the mean, as for any new instance. (An `OrthoPDM`
        orthonormalizes the components of its model against the similarity
        model, so it has arrays of its own, the size of what it keeps.)

        Parameters
        ----------
        n_components : `int` or `float`
            The number of components to keep, or the ratio of the variance to
            keep.

        Returns
        -------
        pdm : `type(self)`
            The new instance.

        Raises
        ------
        ValueError
            Tried to use {value} as a number of components - value needs to be a
            float 0.0 < n_components < self._total_kept_variance_ratio ({}) or
            an integer 1 < n_components < self.n_components ({})
        """
        return self._from_model(self.model.trim_components(n_components))

    def _from_model(self, model: PCAModel[PointCloud]) -> PDM:
        # A new instance of this class, made from `model`
        return type(self)(model)

    @property
    def n_dims(self) -> int:
        r"""
        The number of dimensions of the spatial instance of the model

        :type: `int`
        """
        return self.model.template_instance.n_dims

    def d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        r"""
        Returns the Jacobian of the similarity model reshaped in order to have
        the standard Jacobian shape, i.e. ``(n_points, n_weights, n_dims)``
        which maps to ``(n_features, n_components, n_dims)`` on the linear model.

        Returns
        -------
        jacobian : ``(n_features, n_components, n_dims)`` `ndarray`
            The Jacobian of the model in the standard Jacobian shape.
        """
        d_dp = self.model.components.reshape(self.model.n_components, -1, self.n_dims)
        return d_dp.swapaxes(0, 1)

    def increment(
        self,
        shapes: list[PointCloud],
        n_shapes: int | None = None,
        forgetting_factor: float = 1.0,
        max_n_components: int | float | None = None,
        verbose: bool = False,
    ) -> None:
        r"""
        Update the eigenvectors, eigenvalues and mean vector of this model
        by performing incremental PCA on the given samples.

        Parameters
        ----------
        shapes : `list` of `menpo.shape.PointCloud`
            List of new shapes to update the model from.
        n_shapes : `int` or ``None``, optional
            If `int`, then `shapes`  must be an iterator that yields `n_shapes`.
            If ``None``, then `shapes` has to be a list (so we know how large
            the data matrix needs to be).
        forgetting_factor : ``[0.0, 1.0]`` `float`, optional
            Forgetting factor that weights the relative contribution of new
            samples vs old samples. If 1.0, all samples are weighted equally
            and, hence, the results is the exact same as performing batch
            PCA on the concatenated list of old and new simples. If <1.0,
            more emphasis is put on the new samples. See [1]_ for details.
        max_n_components : `int` or ``None``, optional
            The maximum number of components that the model will keep.
            If ``None``, then all the components will be kept.
        verbose : `bool`, optional
            If ``True``, then information about the progress will be printed.

        References
        ----------
        .. [1] D. Ross, J. Lim, R.S. Lin, M.H. Yang. "Incremental Learning for
            Robust Visual Tracking". International Journal on Computer Vision,
            2007.
        """
        old_target = self.target
        aligned_shapes = align_shapes(shapes)
        self.model.increment_inplace(
            aligned_shapes,
            n_samples=n_shapes,
            forgetting_factor=forgetting_factor,
            verbose=verbose,
        )
        if max_n_components is not None:
            self.model.trim_components_inplace(max_n_components)
        # Reset the target given the new model
        self.set_target(old_target)

    def __str__(self) -> str:
        str_out = (
            "Point Distribution Model \n"
            " - centred:              {}\n"
            " - # features:           {}\n"
            " - # active components:  {}\n"
            " - kept variance:        {:.2}  {:.1%}\n"
            " - noise variance:       {:.2}  {:.1%}\n"
            " - total # components:   {}\n"
            " - components shape:     {}\n".format(
                self.model.centred,
                self.model.n_features,
                self.n_components,
                self.model.variance(),
                self.model.variance_ratio(),
                self.model.noise_variance(),
                self.model.noise_variance_ratio(),
                self.model.n_components,
                self.model.components.shape,
            )
        )
        return str_out


class GlobalPDM(PDM):
    r"""
    Class for building a Point Distribution Model that also stores a Global
    Alignment transform. The final transform couples the Global Alignment
    transform to a statistical linear model, so that its weights are fully
    specified by both the weights of statistical model and the weights of the
    similarity transform.

    Parameters
    ----------
    data : `list` of `menpo.shape.PointCloud` or `menpo.model.PCAModel` instance
        If a `list` of `menpo.shape.PointCloud`, then a `menpo.model.PCAModel`
        will be trained from those training shapes. Otherwise, a trained
        `menpo.model.PCAModel` instance can be provided.
    global_transform_cls : `class`
        The Global Similarity transform class
        (e.g. :map:`DifferentiableAlignmentSimilarity`).
    max_n_components : `int` or ``None``, optional
        The maximum number of components that the model will keep. If ``None``,
        then all the components will be kept.
    """

    def __init__(
        self,
        data: Sequence[PointCloud] | PCAModel[PointCloud],
        global_transform_cls: type[Any],
        max_n_components: int | float | None = None,
    ) -> None:
        super(GlobalPDM, self).__init__(data, max_n_components=max_n_components)
        # Start the global_transform as an identity (first call to
        # from_vector_inplace() or set_target() will update this)
        mean = self.model.mean()
        self.global_transform = global_transform_cls(mean, mean)

    def _from_model(self, model: PCAModel[PointCloud]) -> PDM:
        return type(self)(model, type(self.global_transform))

    @property
    def n_global_parameters(self) -> int:
        r"""
        The number of parameters in the `global_transform`

        :type: `int`
        """
        return self.global_transform.n_parameters

    @property
    def global_parameters(self) -> NDArray[Any]:
        r"""
        The parameters for the global transform.

        :type: ``(n_global_parameters,)`` `ndarray`
        """
        return self.global_transform.as_vector()

    def _new_target_from_state(self) -> PointCloud:
        r"""
        Return the appropriate target for the model weights provided,
        accounting for the effect of the global transform

        Returns
        -------
        new_target : `menpo.shape.PointCloud`
            A new target for the weights provided
        """
        return self.global_transform.apply(self.model.instance(self.weights))

    def _weights_for_target(self, target: PointCloud) -> NDArray[Any]:
        r"""
        Return the appropriate model weights for target provided, accounting
        for the effect of the global transform. Note that this method
        updates the global transform to be in the correct state.

        Parameters
        ----------
        target : `menpo.shape.PointCloud`
            The target that the statistical model will try to reproduce

        Returns
        -------
        weights : ``(P,)`` `ndarray`
            Weights of the statistical model that generate the closest
            PointCloud to the requested target
        """
        self._update_global_transform(target)
        projected_target = self.global_transform.pseudoinverse().apply(target)
        # now we have the target in model space, project it to recover the
        # weights
        new_weights = self.model.project(projected_target)
        # TODO investigate the impact of this, could be problematic
        # the model can't perfectly reproduce the target we asked for -
        # reset the global_transform.target to what it CAN produce
        # refined_target = self._target_for_weights(new_weights)
        # self.global_transform.target = refined_target
        return new_weights

    def _update_global_transform(self, target: PointCloud) -> None:
        self.global_transform.set_target(target)

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the current parameters of this transform - this is the
        just the linear model's weights

        Returns
        -------
        params : ``(n_parameters,)`` `ndarray`
            The vector of parameters
        """
        return np.hstack([self.global_parameters, self.weights])

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        # First, update the global transform
        global_parameters = vector[: self.n_global_parameters]
        self._update_global_weights(global_parameters)
        # Now extract the weights, and let super handle the update
        weights = vector[self.n_global_parameters :]
        PDM._from_vector_inplace(self, weights)

    def _update_global_weights(self, global_weights: NDArray[Any]) -> None:
        r"""
        Hook that allows for overriding behavior when the global weights are
        set. Default implementation simply asks global_transform to
        update itself from vector.
        """
        self.global_transform._from_vector_inplace(global_weights)

    def d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        r"""
        The derivative of the target with respect to the parameters, at the
        current parameters.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray` or ``None``
            Unused: the derivative is of the target's points.

        Returns
        -------
        d_dp : ``(n_points, n_parameters, n_dims)`` `ndarray`
            The Jacobian with respect to the parametrisation.
        """
        # the target is the global transform of the model's instance: X = G(q)(S(b)), so by the chain rule
        # dX/dq is the Jacobian of the global transform at the instance and dX/db is the instance's Jacobian
        # through the linear part of the global transform: dX/db = dX/dS dS/db (per point, a matrix product)
        instance = self.model.instance(self.weights).points
        # (n_points, n_global_params, n_dims)
        dX_dq = self._global_transform_d_dp(instance)
        # (n_points, n_weights, n_dims)
        dS_db = PDM.d_dp(self, None)
        # (n_points or 1, n_dims, n_dims): dX_dS[i, j, k] = dX_j / dS_k
        dX_dS = self.global_transform.d_dx(instance)
        # (n_points, n_weights, n_dims)
        dX_db = np.einsum("ijk, idk -> idj", dX_dS, dS_db)
        # (n_points, n_params, n_dims)
        return np.hstack((dX_dq, dX_db))

    def _global_transform_d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        return self.global_transform.d_dp(points)


class OrthoPDM(GlobalPDM):
    r"""
    Class for building a Point Distribution Model that also stores a Global
    Alignment transform. The final transform couples the Global Alignment
    transform to a statistical linear model, so that its weights are fully
    specified by both the weights of statistical model and the weights of the
    similarity transform.

    This transform (in contrast to the :map`GlobalPDM`) additionally
    orthonormalises both the global and the model basis against each other,
    ensuring that orthogonality and normalization is enforced across the unified
    bases.

    Parameters
    ----------
    data : `list` of `menpo.shape.PointCloud` or `menpo.model.PCAModel` instance
        If a `list` of `menpo.shape.PointCloud`, then a `menpo.model.PCAModel`
        will be trained from those training shapes. Otherwise, a trained
        `menpo.model.PCAModel` instance can be provided.
    max_n_components : `int` or ``None``, optional
        The maximum number of components that the model will keep, of the shape
        model with the similarity projected out: the leading components of the
        orthonormalised model. If ``None``, then all the components will be kept.
    """

    def __init__(
        self,
        data: Sequence[PointCloud] | PCAModel[PointCloud],
        max_n_components: int | float | None = None,
    ) -> None:
        from menpofit.transform import DifferentiableAlignmentSimilarity

        # every component, orthonormalised against the similarity, then the leading ones: what is left of the
        # shape model once the similarity is projected out is re-diagonalised, so its leading components are not
        # those of the components that led before
        super(OrthoPDM, self).__init__(data, DifferentiableAlignmentSimilarity)
        self._construct_similarity_model()
        if max_n_components is not None:
            self._trim_components_inplace(max_n_components)
        # Set target from state (after orthonormalizing)
        self._sync_target_from_state()

    def _trim_components_inplace(self, n_components: int | float) -> None:
        self.model.trim_components_inplace(n_components)
        self._weights = np.zeros(self.model.n_components)

    def _from_model(self, model: PCAModel[PointCloud]) -> PDM:
        return type(self)(model)

    def _construct_similarity_model(self) -> None:
        # 1. Construct similarity model from the mean of the model
        model_mean = self.model.mean()
        self.similarity_model = similarity_2d_instance_model(model_mean)
        # 2. Orthonormalize model and similarity model
        self.model.orthonormalize_against_inplace(self.similarity_model)
        # The number of components may have changed. So re-create the weights
        # from the new number of active components
        self._weights = np.zeros(self.model.n_components)
        self.similarity_weights = self.similarity_model.project(model_mean)

    @property
    def global_parameters(self) -> NDArray[Any]:
        r"""
        The parameters for the global transform.

        :type: ``(n_global_parameters,)`` `ndarray`
        """
        return self.similarity_weights

    def _update_global_transform(self, target: PointCloud) -> None:
        self.similarity_weights = self.similarity_model.project(target)
        self._update_global_weights(self.similarity_weights)

    def _update_global_weights(self, global_weights: NDArray[Any]) -> None:
        self.similarity_weights = global_weights
        new_target = self.similarity_model.instance(global_weights)
        self.global_transform.set_target(new_target)

    def _global_transform_d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        # the similarity model's instance is mean + C q, a similarity of the mean, so the global transform is
        # G(q) = I + sum_k q_k G_k, with G_k the similarity that maps the mean to the component C_k: the
        # derivative of G(q)(x) with respect to q_k is G_k(x)
        assert points is not None  # d_dp passes the model's instance
        generators, translations = self._similarity_generators()
        return np.einsum("kjd, id -> ikj", generators, points) + translations[None]

    def _similarity_generators(self) -> tuple[NDArray[Any], NDArray[Any]]:
        # the linear parts (n_global_params, 2, 2) and translations (n_global_params, 2) of the similarities G_k
        # with G_k(mean) = C_k: least squares in (a, b, tx, ty), exact since C_k is a similarity of the mean
        mean = self.similarity_model.mean().points
        x, y = mean[:, 0], mean[:, 1]
        one, zero = np.ones_like(x), np.zeros_like(x)
        # rows interleaved as the shape vector is: (x', y') = (a x - b y + tx, b x + a y + ty)
        design = np.empty((2 * len(x), 4))
        design[0::2] = np.stack([x, -y, one, zero], axis=1)
        design[1::2] = np.stack([y, x, zero, one], axis=1)
        a, b, tx, ty = np.linalg.lstsq(
            design, self.similarity_model.components.T, rcond=None
        )[0]
        generators = np.stack([np.stack([a, -b], -1), np.stack([b, a], -1)], 1)
        return generators, np.stack([tx, ty], -1)

    def increment(
        self,
        shapes: list[PointCloud],
        n_shapes: int | None = None,
        forgetting_factor: float = 1.0,
        max_n_components: int | float | None = None,
        verbose: bool = False,
    ) -> None:
        r"""
        Update the eigenvectors, eigenvalues and mean vector of this model
        by performing incremental PCA on the given samples.

        Parameters
        ----------
        shapes : `list` of `menpo.shape.PointCloud`
            List of new shapes to update the model from.
        n_shapes : `int` or ``None``, optional
            If `int`, then `shapes`  must be an iterator that yields `n_shapes`.
            If ``None``, then `shapes` has to be a list (so we know how large
            the data matrix needs to be).
        forgetting_factor : ``[0.0, 1.0]`` `float`, optional
            Forgetting factor that weights the relative contribution of new
            samples vs old samples. If 1.0, all samples are weighted equally
            and, hence, the results is the exact same as performing batch
            PCA on the concatenated list of old and new simples. If <1.0,
            more emphasis is put on the new samples. See [1]_ for details.
        max_n_components : `int` or ``None``, optional
            The maximum number of components that the model will keep.
            If ``None``, then all the components will be kept.
        verbose : `bool`, optional
            If ``True``, then information about the progress will be printed.

        References
        ----------
        .. [1] D. Ross, J. Lim, R.S. Lin, M.H. Yang. "Incremental Learning for
            Robust Visual Tracking". International Journal on Computer Vision,
            2007.
        """
        old_target = self.target
        aligned_shapes = align_shapes(shapes)
        self.model.increment_inplace(
            aligned_shapes,
            n_samples=n_shapes,
            forgetting_factor=forgetting_factor,
            verbose=verbose,
        )
        # Re-orthonormalize, then keep the leading components
        self._construct_similarity_model()
        if max_n_components is not None:
            self._trim_components_inplace(max_n_components)
        # Reset the target given the new models
        self.set_target(old_target)

    def __str__(self) -> str:
        str_out = (
            "Point Distribution Model with Similarity Transform \n"
            " - total # components:      {}\n"
            " - # similarity components: {}\n"
            " - # PCA components:        {}\n"
            " - # active components:     {} + {} = {}\n"
            " - centred:                 {}\n"
            " - # features:              {}\n"
            " - kept variance:           {:.2}  {:.1%}\n"
            " - noise variance:          {:.2}  {:.1%}\n"
            " - components shape:        {}\n".format(
                self.similarity_model.n_components + self.model.n_components,
                self.similarity_model.n_components,
                self.model.n_components,
                self.similarity_model.n_components,
                self.n_components,
                self.n_parameters,
                self.model.centred,
                self.model.n_features,
                self.model.variance(),
                self.model.variance_ratio(),
                self.model.noise_variance(),
                self.model.noise_variance_ratio(),
                self.model.components.shape,
            )
        )
        return str_out
