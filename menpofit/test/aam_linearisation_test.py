"""What each compositional AAM and ATM algorithm linearises, and how it updates its warp."""

from typing import Any

import numpy as np
from numpy.testing import assert_array_equal

import menpofit.aam as aam
import menpofit.atm as atm
from menpofit.aam.algorithm.linearisation import (
    LinearisedTemplate,
    LinearisedWarpedImage,
)


class Interface(object):
    # records what the linearisations ask of an interface (a stand-in, so typed Any where it is passed)
    def __init__(self):
        self.composed = []
        self.K = np.arange(9.0).reshape(3, 3)

    def gradient(self, image):
        return np.asarray(image, dtype=float) * 2

    def steepest_descent_images(self, nabla, dW_dp):
        return nabla[:, None] * dW_dp

    def compose_warp(self, dp):
        self.composed.append(dp)

    def parameter_jacobian(self):
        return self.K


def test_every_algorithm_says_what_it_linearises():
    for module, names in (
        (
            aam,
            [
                f"{family}{{}}Compositional"
                for family in (
                    "ProjectOut",
                    "Simultaneous",
                    "Alternating",
                    "ModifiedAlternating",
                    "Wiberg",
                )
            ],
        ),
        (atm, ["{}Compositional"]),
    ):
        for name in names:
            forward = getattr(module, name.format("Forward"))
            inverse = getattr(module, name.format("Inverse"))
            assert isinstance(forward.linearisation, LinearisedWarpedImage)
            assert isinstance(inverse.linearisation, LinearisedTemplate)


def test_the_forward_algorithms_linearise_the_warped_image_and_compose_with_the_increment():
    interface: Any = Interface()
    linearisation = LinearisedWarpedImage()
    image: Any = [1.0, 2.0]
    template: Any = [5.0, 7.0]
    dW_dp = np.array([1.0, -1.0, 3.0])
    assert linearisation.linearised(image, template) is image
    J = linearisation.steepest_descent_images(interface, image, template, dW_dp)
    assert_array_equal(J, np.array([[2.0, -2.0, 6.0], [4.0, -4.0, 12.0]]))
    dp = np.array([0.5, -1.0, 2.0])
    linearisation.compose_warp(interface, dp)
    assert_array_equal(interface.composed[0], dp)
    assert_array_equal(linearisation.parameter_jacobian(interface), interface.K)


def test_the_inverse_algorithms_linearise_the_template_and_compose_with_the_inverse():
    # the error is the warped image less the template, so the template's gradient enters it negated; and the
    # inverse of the increment's warp is, to first order, the warp of the negated increment
    interface: Any = Interface()
    linearisation = LinearisedTemplate()
    image: Any = [1.0, 2.0]
    template: Any = [5.0, 7.0]
    dW_dp = np.array([1.0, -1.0, 3.0])
    assert linearisation.linearised(image, template) is template
    J = linearisation.steepest_descent_images(interface, image, template, dW_dp)
    assert_array_equal(J, -np.array([[10.0, -10.0, 30.0], [14.0, -14.0, 42.0]]))
    dp = np.array([0.5, -1.0, 2.0])
    linearisation.compose_warp(interface, dp)
    assert_array_equal(interface.composed[0], -dp)
    assert_array_equal(linearisation.parameter_jacobian(interface), -interface.K)
