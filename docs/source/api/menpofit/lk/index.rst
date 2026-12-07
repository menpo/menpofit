.. _api-lk-index:

:mod:`menpofit.lk`
==================

Lucas-Kanade Alignment
----------------------
LK performs alignment (or optical flow estimation) between a template image
and a test image with respect to an affine transformation.

.. toctree::
    :maxdepth: 1

    LucasKanadeFitter

Optimisation Algorithms
-----------------------

.. toctree::
    :maxdepth: 1

    ForwardAdditive
    ForwardCompositional
    InverseCompositional

Linearisations
--------------
What an algorithm linearises (the template, or the warped image), which the
residuals use instead of knowing the algorithm.

Each algorithm makes the linearisation of what it linearises: the inverse
compositional algorithm one :map:`LinearisedTemplate` for the whole fit, and
the forward algorithms one per iteration, of the image warped at that
iteration. A residual takes it in ``steepest_descent_images`` and
``steepest_descent_update`` and asks it for the linearised image, its gradient
and Jacobian in the template frame, the residual's features of an image (which
:map:`LinearisedTemplate` computes once for the template) and the order of the
two images in the error. So every residual works with every algorithm, and
neither needs to know the other.

.. graphviz::
    :align: center
    :alt: The Lucas-Kanade algorithms each make a linearisation, which the residuals ask what to linearise

    digraph lk {
        rankdir=TB;
        nodesep=0.25; ranksep=0.45;
        node [shape=box, style="rounded,filled", fillcolor="#f5f5f5", color="#888888",
              fontname="Helvetica", fontsize=11];
        edge [fontname="Helvetica", fontsize=9, color="#555555", fontcolor="#555555"];

        subgraph cluster_algorithms {
            label="Algorithms"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            FA [label="ForwardAdditive"];
            FC [label="ForwardCompositional"];
            IC [label="InverseCompositional"];
        }

        subgraph cluster_linearisations {
            label="Linearisations"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            Linearisation [fillcolor="#e3ecf7", label=<<b>Linearisation</b><br/><font point-size="9">warped() · gradient() · in_template_frame(dW_dp)<br/>features(image, compute) · order(image, template)</font>>];
            LI [label=<LinearisedImage<br/><font point-size="9">the warped image, in the input image's frame:<br/>the input image's gradient, warped; (dW/dx)<sup>-1</sup> dW/dp</font>>];
            LW [label=<LinearisedWarpedImage<br/><font point-size="9">the warped image, in the template frame</font>>];
            LT [label=<LinearisedTemplate<br/><font point-size="9">the template; order is (template, image);<br/>keeps the template's features</font>>];
        }

        subgraph cluster_residuals {
            label="Residuals"; fontname="Helvetica"; fontsize=12; color="#bbbbbb"; style=rounded;
            Residual [fillcolor="#e3ecf7", label=<<b>Residual</b><br/><font point-size="9">steepest_descent_images(linearisation, dW_dp)<br/>steepest_descent_update(sdi, linearisation, image, template)</font>>];
            SSD; FourierSSD; ECC; GradientImages; GradientCorrelation;
        }

        FA -> LI [label="makes, per iteration", style=dashed];
        FC -> LW [label="makes, per iteration", style=dashed];
        IC -> LT [label="makes once", style=dashed];

        LI -> Linearisation [arrowhead=onormal];
        LW -> Linearisation [arrowhead=onormal];
        LT -> Linearisation [arrowhead=onormal];

        // drawn from below: the residuals ask the linearisation, and subclass their base
        Linearisation -> Residual [label="asks", dir=back, arrowtail=vee, style=bold];
        Residual -> SSD [dir=back, arrowtail=onormal];
        Residual -> FourierSSD [dir=back, arrowtail=onormal];
        Residual -> ECC [dir=back, arrowtail=onormal];
        Residual -> GradientImages [dir=back, arrowtail=onormal];
        Residual -> GradientCorrelation [dir=back, arrowtail=onormal];
    }

Hollow arrows point from a subclass to its base class; dashed ones are what
each algorithm makes, which it passes to its residual.

.. toctree::
    :maxdepth: 1

    Linearisation
    LinearisedTemplate
    LinearisedWarpedImage
    LinearisedImage

Residuals
---------

.. toctree::
    :maxdepth: 1

    SSD
    FourierSSD
    ECC
    GradientImages
    GradientCorrelation

Fitting Result
--------------

.. toctree::
    :maxdepth: 1

    LucasKanadeResult
    LucasKanadeAlgorithmResult
