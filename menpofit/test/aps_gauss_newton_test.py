import numpy as np
import pytest
from menpo.model import GMRFModel, PCAModel
from menpo.shape import DirectedGraph, PointCloud
from menpo.transform import Similarity

from menpofit.aps.algorithm.gn import GaussNewtonBaseInterface
from menpofit.builder import align_shapes
from menpofit.modelinstance import OrthoPDM

N_POINTS = 8


def _shapes(n=40, seed=0):
    rng = np.random.RandomState(seed)
    base = np.stack(
        [np.cos(np.arange(N_POINTS)), 1.5 * np.sin(np.arange(N_POINTS))], axis=1
    )
    shapes = []
    for _ in range(n):
        points = 50 * (base + 0.05 * rng.randn(N_POINTS, 2))
        # image frame: a different position, scale and rotation in each image
        transform = Similarity.init_identity(2)
        angle, scale = 0.2 * rng.randn(), 1 + 0.1 * rng.randn()
        c, s = scale * np.cos(angle), scale * np.sin(angle)
        transform._h_matrix[:2, :2] = [[c, -s], [s, c]]
        transform._h_matrix[:2, 2] = [250, 300] + 10 * rng.randn(2)
        shapes.append(transform.apply(PointCloud(points)))
    return shapes


def _interface(use_procrustes, weight=2.0):
    shapes = _shapes()
    aligned = align_shapes(shapes)
    graph = DirectedGraph.init_from_edges(
        np.array([[i, i + 1] for i in range(N_POINTS - 1)]), N_POINTS
    )
    deformation_model = GMRFModel(
        aligned if use_procrustes else shapes,
        graph,
        mode="subtraction",
        dtype=np.float64,
        sparse=False,
    )
    # only the attributes the deformation prior uses: no appearance needed
    interface = object.__new__(GaussNewtonBaseInterface)
    # the shape model of the same aligned shapes (OrthoPDM of a list of shapes
    # would align them again, to a slightly different frame)
    interface.transform = OrthoPDM(PCAModel(aligned))
    interface.deformation_model = deformation_model
    interface.weight = weight
    interface.use_procrustes = use_procrustes
    return interface


def _gradient(interface):
    # the gradient of the deformation term that the algorithms use
    return interface.deformation_gradient_matrix().dot(interface.deformation_residual())


@pytest.mark.parametrize("use_procrustes", [False, True])
def test_deformation_prior_is_minimised_at_the_deformation_mean(use_procrustes):
    interface = _interface(use_procrustes)
    mean = interface.deformation_model.mean()
    # any similarity of the mean, if the prior is in the aligned frame
    target = mean
    if use_procrustes:
        target = Similarity(
            np.array([[1.2, -0.3, 40.0], [0.3, 1.2, -7.0], [0, 0, 1]])
        ).apply(mean)
    interface.transform.set_target(target)
    assert interface.deformation_cost(interface.deformation_residual()) < 1e-16
    assert np.abs(_gradient(interface)).max() < 1e-9 * np.abs(interface.Q_d()).max()


@pytest.mark.parametrize("use_procrustes", [False, True])
def test_deformation_gradient_is_half_the_derivative_of_the_reported_cost(
    use_procrustes,
):
    interface = _interface(use_procrustes)
    transform = interface.transform
    # at the mean of the shape model, where U_S is the jacobian of the shape
    p0 = transform.as_vector().copy()
    # every parameter, the similarity's included: in the aligned frame the cost
    # does not depend on them, so their gradient is zero
    gradient = _gradient(interface)
    numerical = np.zeros_like(p0)
    h = 1e-4
    for i in range(p0.size):
        costs = []
        for step in (h, -h):
            p = p0.copy()
            p[i] += step
            transform._from_vector_inplace(p)
            costs.append(interface.deformation_cost(interface.deformation_residual()))
        numerical[i] = (costs[0] - costs[1]) / (2 * h)
    transform._from_vector_inplace(p0)
    assert np.allclose(numerical, 2 * gradient, rtol=1e-5, atol=1e-6)


def test_deformation_gradient_of_the_similarity_is_zero_in_the_aligned_frame():
    interface = _interface(use_procrustes=True)
    transform = interface.transform
    p = transform.as_vector().copy()
    # away from the deformation mean, where the residual is not zero
    p[4:] += 0.5
    transform._from_vector_inplace(p)
    gradient = _gradient(interface)
    assert np.abs(gradient[4:]).max() > 0
    assert np.all(gradient[:4] == 0)
