.. _api-aam-index:

:mod:`menpofit.aam`
===================

Active Appearance Model
-----------------------
AAM is a generative model that consists of a statistical parametric model of
the shape and the appearance of an object. MenpoFit has several AAMs which
differ in the manner that they compute the warp (thus represent the
appearance features).

.. toctree::
    :maxdepth: 1

    AAM
    HolisticAAM
    MaskedAAM
    LinearAAM
    LinearMaskedAAM
    PatchAAM

Fitters
-------
An AAM can be optimised either in a gradient descent manner (Lucas-Kanade) or
using cascaded regression (Supervised Descent).

.. toctree::
    :maxdepth: 1

    LucasKanadeAAMFitter
    SupervisedDescentAAMFitter

Lucas-Kanade Optimisation Algorithms
------------------------------------

.. toctree::
    :maxdepth: 1

    AlternatingForwardCompositional
    AlternatingInverseCompositional
    ModifiedAlternatingForwardCompositional
    ModifiedAlternatingInverseCompositional
    ProjectOutForwardCompositional
    ProjectOutInverseCompositional
    SimultaneousForwardCompositional
    SimultaneousInverseCompositional
    WibergForwardCompositional
    WibergInverseCompositional

Linearisations
--------------
What a Lucas-Kanade algorithm linearises, and how it updates its warp. The
error of every algorithm is the warped image less the template (the appearance
instance). The forward compositional algorithms linearise the warped image and
compose the warp with the increment. The inverse compositional ones linearise
the template, whose gradient enters the error negated, and compose with the
increment's inverse, which to first order is the negated increment. Each
algorithm class has a ``linearisation``. The algorithm families (project-out,
simultaneous, alternating, modified alternating, Wiberg) take their Jacobian,
their warp update and the MAP prior's parameter Jacobian ``K`` from it, never
asking which direction they are. The linearisation asks the interface, which
holds the model's warp and sampling, for the gradients and steepest descent
images and to compose the warp. The ATM's algorithms
(:ref:`api-atm-index`) are built the same way. The Lucas-Kanade image
alignment algorithms (:ref:`api-lk-index`) have linearisations too, which
their residuals ask.

.. graphviz::
    :align: center
    :alt: Each AAM algorithm has a linearisation, which asks the interface for its gradients and to compose the warp

    digraph aam {
        rankdir=TB;
        nodesep=0.3; ranksep=0.4;
        node [shape=box, style="rounded,filled", fillcolor="#f5f5f5", color="#888888",
              fontname="Helvetica", fontsize=11];
        edge [fontname="Helvetica", fontsize=9, color="#555555", fontcolor="#555555"];

        subgraph cluster_algorithms {
            label="Algorithms"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            LucasKanade [fillcolor="#e3ecf7", label=<<b>LucasKanade</b><br/><font point-size="9">updates its warp and takes the MAP prior's K<br/>through its linearisation</font>>];
            Family [label=<ProjectOut · Simultaneous · Alternating · ModifiedAlternating · Wiberg<br/><font point-size="9">each family's step, with the Jacobian through the linearisation</font>>];
            FC [label=<<i>Family</i>ForwardCompositional<br/><font point-size="9">linearisation = LinearisedWarpedImage()</font>>];
            IC [label=<<i>Family</i>InverseCompositional<br/><font point-size="9">linearisation = LinearisedTemplate(),<br/>and what it precomputes with it</font>>];
        }

        subgraph cluster_linearisations {
            label="Linearisations"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            LW [label=<LinearisedWarpedImage<br/><font point-size="9">the warped image's gradient;<br/>composes with dp; K</font>>];
            LT [label=<LinearisedTemplate<br/><font point-size="9">minus the template's gradient;<br/>composes with −dp (its inverse, to first order); −K</font>>];
            Linearisation [fillcolor="#e3ecf7", label=<<b>Linearisation</b><br/><font point-size="9">linearised(image, template) · gradient(interface, image)<br/>steepest_descent_images(interface, image, template, dW_dp)<br/>compose_warp(interface, dp) · parameter_jacobian(interface)</font>>];
        }

        subgraph cluster_interfaces {
            label="Interfaces"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            Interface [fillcolor="#e3ecf7", label=<<b>LucasKanadeBaseInterface</b><br/><font point-size="9">gradient(image) · steepest_descent_images(nabla, dW_dp)<br/>compose_warp(dp) · parameter_jacobian()</font>>];
            Standard [label="Standard (holistic)"]; Linear [label="Linear"]; Patch [label="Patch"];
        }

        LucasKanade -> Family [dir=back, arrowtail=onormal];
        Family -> FC [dir=back, arrowtail=onormal];
        Family -> IC [dir=back, arrowtail=onormal];

        FC -> LW [label=" has", style=dashed];
        IC -> LT [label=" has", style=dashed];
        LW -> Linearisation [arrowhead=onormal];
        LT -> Linearisation [arrowhead=onormal];

        Linearisation -> Interface [label=" asks", style=bold, arrowhead=vee];
        Interface -> Standard [dir=back, arrowtail=onormal];
        Interface -> Linear [dir=back, arrowtail=onormal];
        Interface -> Patch [dir=back, arrowtail=onormal];
    }

Hollow arrows point from a subclass to its base class.

.. toctree::
    :maxdepth: 1

    Linearisation
    LinearisedWarpedImage
    LinearisedTemplate

Supervised Descent Optimisation Algorithms
------------------------------------------

.. toctree::
    :maxdepth: 1

    AppearanceWeightsNewton
    AppearanceWeightsGaussNewton
    MeanTemplateNewton
    MeanTemplateGaussNewton
    ProjectOutNewton
    ProjectOutGaussNewton

Fitting Result
--------------

.. toctree::
    :maxdepth: 1

    AAMResult
    AAMAlgorithmResult

Pre-Trained Model
-----------------

.. toctree::
    :maxdepth: 1

    load_balanced_frontal_face_fitter
