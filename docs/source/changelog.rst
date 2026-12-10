.. _changelog:

Changelog
#########

For releases before 0.9.0 see the `GitHub releases <https://github.com/menpo/menpofit/releases>`_.

0.9.0 (2026/12/10)
------------------

**Upgrading from 0.8.** Every change that can break your code or change your
results, in one line each; the details follow. Models trained with 0.8 still load,
but most of the fixes below change what is trained: retrain to get them.

*Requirements:* **Python 3.11 or newer** and **menpo 0.13 or newer** (`#146`_,
`#135`_). ``menpofit.morphable_model`` needs **menpo3d 0.11** (``pip install
menpofit[3d]``).

*Code that stops working, or does something else:*

- **A fitter no longer changes the model it is given**: it fits its own trimmed
  copy (``fitter.aam``, ``fitter.clm``...), so code that relied on a fitter setting
  the number of components of the AAM's models changes (`#135`_).
- ``PDM.n_active_components`` and ``checks.set_models_components`` are removed: use
  ``PDM.trim_components(n)`` and ``checks.trimmed_copy`` (`#135`_).
- **The initialisation noise is smaller at the same** ``noise_percentage``: the
  scale noise is uniform, ``1 ± s/2`` (it was Gaussian, up to -21% and +17% at the
  default 0.05), and the noise is applied about the target. Starts from
  ``noisy_shape_from_bounding_box`` and the training perturbations of the cascades
  change; to start as far away as before, raise ``noise_percentage`` (0.1 gives
  scale ±5%, rotation up to 18° and translation up to 10% of the box) (`#156`_).
- An ``int`` ``max_iters`` (or ``n_iterations``) is the total over the scales
  (`#190`_), and ``LucasKanadeResult.n_iters`` no longer subtracts the scales twice.
- A Lucas-Kanade fit has a cost per shape, the final one included, and the ``ECC``
  and ``GradientCorrelation`` costs are one less their correlations (`#194`_).
- The Lucas-Kanade residuals take a linearisation:
  ``steepest_descent_images(linearisation, dW_dp)`` and
  ``steepest_descent_update(sdi, linearisation, image, template)``;
  ``Residual.gradient`` no longer takes ``forward`` (`#174`_).
- ``OptimalLinearRegression``, ``NonParametricOptimalRegression`` and
  ``ParametricShapeOptimalRegression`` are removed: use the PCR classes (`#166`_).
- ``IRLRegression.V`` is removed, and a system that is not positive definite (no
  ridge penalty and fewer samples than features) raises a ``LinAlgError`` that asks
  for ``alpha > 0`` (`#138`_).
- ``alpha2`` of ``IIRLRegression`` and the Gauss-Newton SDM and AAM algorithms
  defaults to ``1e-4`` (was 0) (`#170`_).
- ``increment`` of an SDM or a supervised descent AAM raises
  ``NotImplementedError`` (it never worked) (`#168`_).
- Correlation filters: ``imosse`` and ``imccf`` lose ``n_ab`` and
  ``IncrementalCorrelationFilterThinWrapper.increment`` loses ``n_x`` (`#177`_);
  ``mccf`` and ``imccf`` give ``sXX`` as a dense array, so a CLM pickled before
  fits but cannot be incremented (`#183`_); an expert ensemble's
  ``auto_correlations`` and ``cross_correlations`` are ``cross_spectral_energies``
  and ``auto_spectral_energies`` (`#191`_).
- ``UnifiedAlgorithm`` and its subclasses no longer take ``response_covariance``
  (`#182`_).
- MAP fitting puts no prior on the global (similarity) parameters, and weighs its
  priors by the held-out residual variance (``prior_weight=`` overrides it); an AAM
  trained with 0.8 has no held-out residual, so its fitter warns and uses
  ``noise_variance()`` (`#154`_, `#185`_, `#186`_).
- Renamed parameters, for calls by keyword:
  ``compose_after_from_vector_inplace`` takes ``vector`` (was ``delta``),
  ``LinearOrthoMDTransform.set_target`` takes ``new_target`` (was ``target``) and
  ``LucasKanadePatchBaseInterface.steepest_descent_images`` takes ``dW_dp`` (was
  ``dw_dp``) (`#146`_).
- ``generate_perturbations_from_gt`` replaces the boxes of an earlier call on the
  same images (`#193`_).
- 3D Morphable Models are fitted by ``menpofit.morphable_model``, which replaces
  menpo3d 0.10's ``LucasKanadeMMFitter`` (`#201`_).

*Results that change* (the sections below say by how much): the reference shape
and shape models (`#196`_, `#158`_), the compositional AAM and ATM algorithms
(`#162`_ to `#164`_), MAP inference (`#154`_, `#185`_, `#186`_), the regressions of
the SDMs and supervised descent AAMs (`#165`_ to `#167`_, `#169`_, `#170`_), the CLM
experts (`#177`_ to `#179`_), APS (`#180`_, `#206`_), the unified AAM-CLM (`#181`_,
`#182`_), Lucas-Kanade alignment (`#172`_ to `#176`_), the initialisation noise
(`#156`_), the ERT training targets (`#195`_) and the area under the error curve
(`#192`_).

*Type checkers only:* every function is annotated and the models are typed by
their instances (`#142`_, `#147`_ to `#152`_).

**A fitter works on its own trimmed copy of the model** (`#135`_). ``n_shape`` and
``n_appearance`` of every fitter (``LucasKanadeAAMFitter``, ``SupervisedDescentAAMFitter``,
the ATM, CLM, APS and unified AAM-CLM fitters, ...) used to set the number of active
components on the models of the AAM they were given: the AAM changed, and a second fitter
made from it depended on what the first had done. Now:

- ``fitter.aam`` (``.atm``, ``.clm``, ...) is a copy whose models per scale are menpo's
  ``trim_components()`` models. They share the memory of the original models (nothing large
  is copied) and cannot change them. **The AAM you pass is left as it is**, and any number
  of fitters can be made from it with any ``n_shape`` and ``n_appearance``.
- The copy has its own models also when no number is given (all components). A fitter
  without ``n_shape`` used to use the models of the AAM itself, so fitting moved the target
  and the weights of the AAM's shape models.
- ``PDM.n_active_components`` (the getter and the setter) and ``checks.set_models_components``
  are **removed**. Use ``PDM.n_components``, the new ``PDM.trim_components(n)`` (a new
  ``PDM``, ``GlobalPDM`` or ``OrthoPDM`` made from the trimmed model, equal to one built
  with ``max_n_components=n``) and ``checks.trimmed_copy``.
- The calls on menpo's models use its ``_inplace`` names (``trim_components_inplace``,
  ``increment_inplace``). menpofit's own ``increment`` methods keep their names.

Two bugs fixed on the way: ``AAM.random_instance`` and ``UnifiedAAMCLM.random_instance``
drew the appearance weights with the number of *shape* components (a ``ValueError`` when
there were more shape than appearance components), and building a ``LinearAAM`` fitter
changed the shape model of the AAM, which ``OrthoPDM`` orthonormalized in place.

**Ridge regression: Cholesky** (`#138`_). ``IRLRegression`` (the regression of the
``SupervisedDescentFitter`` family and of the supervised descent of an AAM) solves the
normal equations ``X^T X + alpha I`` once, with a Cholesky factorisation of sums that
``increment`` adds to, instead of keeping an inverse that it updated. It computes half of
``X^T X``, factorises in place, solves the bias with a Schur complement (so ``X`` is not
copied to append a column of ones) and keeps the precision of the features: float32
features give a float32 matrix. Training 12,000 samples with 6,000 features takes 4.1 s
instead of 7.2 s, with the same weights; with 16,220 samples and 8,704 features (the SDM of
the documentation, in float32) the peak memory is 1.7 GB instead of 3.6 GB.

- A system that is not positive definite (no ridge penalty and fewer samples than features,
  for example) now raises a ``LinAlgError`` that asks for ``alpha > 0``. The LU solve
  returned numerical garbage. The examples of the user guide that trained without a penalty
  on a few images use one.
- ``IRLRegression.V`` is removed.

New:

- The user guide shows how to build and fit **every model** (the AAM family with
  Lucas-Kanade and with cascaded regression, ATM, CLM, unified AAM-CLM, APS, the SDM
  fitters, Lucas-Kanade alignment, ``DlibERT``) and the tests run the examples (`#136`_).

- **Pretrained fitters** are downloaded from the ``pretrained-v1`` release of menpofit on
  GitHub, checked against a SHA-256 and kept in ``~/.cache/menpofit``
  (``menpofit.io.load_fitter``): ``menpofit.aam.load_balanced_frontal_face_fitter()`` and the
  new ``menpofit.sdm.load_frontal_face_fitter()``, a ``RegularizedSDM`` tied to the frontal face
  detector of OpenCV. Both were trained on the 3,283 training images of 300-W, whose licence is
  for non-commercial research: **do not use them for anything commercial**. On the LFPW and
  HELEN test sets from the boxes of that detector the AAM and the SDM have the same median error
  (0.025, normalised by the face size); 99% of the faces of the SDM are fitted to below 0.1
  against 91 to 94% for the AAM. Normalised by the inter-ocular distance (the 300-W standard) the
  mean errors are 5.0% (LFPW) and 5.4% (HELEN) for the SDM and 5.7% and 7.5% for the AAM. ``tools/pretrained`` rebuilds and evaluates them (`#141`_).

Fixes:

- SDM training keeps a ``LazyList`` of images lazy (``list(images)`` made the full size
  originals resident next to the normalised copies).
- ``DlibERT`` could not be trained with NumPy 1.16 or newer: the points of a dlib detection
  were passed to ``np.vstack`` as a generator (`#137`_).

**Fitting 3D Morphable Models** (`#197`_ to `#201`_, merged together as #201). The new ``menpofit.morphable_model``
fits a menpo3d ``ColouredMorphableModel`` to an image. It needs menpo3d 0.11 or newer, whose cameras have a principal
point that a rescaling of the image maps (`#207`_), with OpenCV: ``pip install menpofit[3d]``.
Without it ``menpofit.morphable_model`` imports and is empty. It replaces menpo3d's ``LucasKanadeMMFitter``, which
menpo3d no longer has (menpo/menpo3d#127).

- The algorithms are the Gauss-Newton fitting of itwmm (Booth et al., "3D Reconstruction of 'In-the-Wild' Faces in
  Images and Videos", TPAMI 2018), which menpo3d's fitter was an older copy of. ``ProjectOutForwardAdditive``
  projects the texture model out of the texture term. ``SimultaneousForwardAdditive`` optimises the texture weights
  too, with their own prior. Both fit the shape, the camera (perspective, with or without its focal length) and the
  model's landmarks to the image's, with a prior on the shape weights (``data_weight``, ``landmarks_weight``,
  ``shape_prior_weight``, by default itwmm's).
- Two bugs of itwmm (and of menpo3d's fitter) are not carried over. The sampled texture basis was ordered vertex by
  vertex against a residual ordered channel by channel. Project-out assumed the sampled texture basis orthonormal,
  which it is not; it is now orthonormalised first. With these fixed, the first step on the 14 faces of 3dMDLab
  equals itwmm's to 1e-13.
- ``MorphableModelFitter`` works as the AAM fitters do. It takes the image as it is, rescales it so that its
  landmarks' box has the model's ``diagonal``, computes the model's features, and maps the result back.
  ``fit_from_shape`` starts from the image's landmarks: they give the initial camera (by PnP) and are the landmark
  term's target. The focal length starts at the image's larger side and is optimised unless you give it.
  ``fit_from_bb`` starts from the model's frontal landmarks in the box and is driven by the image alone; landmarks
  found first make the better fit. A ``MorphableModelFitterResult`` has the shapes (the projected model landmarks)
  and the cameras of every iteration in the image you gave, the meshes, the texture weights and, with
  ``return_costs``, each term's cost. A step that puts a vertex behind the camera ends the fit (``result.diverged``).
- On 8 faces rendered from the Basel model at known cameras, from menpo3d's start (PnP with a 500 px focal length
  against the true 1875 px), the fitter takes the shape error from 0.0166 to 0.0059 with its defaults and never ends
  worse than it started. ``LucasKanadeMMFitter`` ended at 0.0179, worse on 6 of the 8.
- ``menpofit.morphable_model.error.dense_vertex_error`` is the dense 3D error of the 3dMDLab and 4DMaja benchmarks,
  as itwmm's evaluation measures it: the inner face, aligned by a similarity, the distance of each ground-truth vertex
  to the fit's surface, over the eye distance. It keeps that evaluation's landmarks (33 for the nose, 38 and 47 for
  the eyes) so that its errors are those the benchmarks publish: 0.0349 for the reconstructions shipped with 3dMDLab,
  published as 0.0347.
- On the real 3dMDLab images the fitter, with the Basel model's RGB texture, does not beat the Basel mean face (a mean
  error of 0.0610 with the defaults, against 0.0390): the paper's results used itwmm's in-the-wild feature texture
  model, which is not part of menpofit, and an RGB texture without a lighting model cannot explain real photographs.

**Type annotations** (`#142`_). Every function of menpofit is annotated (98.5% of the parameters
and 98.9% of the return types; the rest are ``*args`` and ``**kwargs`` that pass through), and ``mypy``
(``disallow_untyped_defs``) runs in CI against the types of menpo 0.13. The abstract methods of
``ExpertEnsemble``, ``UnifiedAlgorithm`` and ``ModelDrivenTransform`` raise ``NotImplementedError`` instead of
returning ``None``; ``GlobalSimilarityModel.set_target`` returns ``None`` as ``Targetable.set_target`` does;
``menpofit.differentiable.ParametricWarp`` is the protocol the fitting algorithms need of a warp.

**Bugs fixed** (`#143`_). ``mean_pupil_68_error`` and ``mean_pupil_49_error`` raised a ``TypeError``
(they passed ``include_mapping`` to the labellers, which take ``return_mapping``);
``check_multi_scale_param`` raised an ``AttributeError`` (``collections.Iterable`` is gone since
Python 3.10) instead of its ``ValueError``; ``ConvolutionBasedExpertEnsemble.n_sample_offsets`` raised
"the truth value of an array is ambiguous" for an array of offsets; ``ModelDrivenTransform`` (and
``OrthoMDTransform``) with ``source=None`` gave ``None`` to the transform instead of the mean of the model,
as documented; and ``SupervisedDescentFitter`` with its default ``sd_algorithm_cls=None`` raised a
``TypeError`` from ``check_callable``: it is now a ``ValueError`` that names the argument. Also: the ``ECC``
residual of the Lucas-Kanade fitters called ``Image.normalize_norm_inplace``, which menpo no longer has (every ECC
fit was an ``AttributeError``), and now uses ``menpo.feature.normalize_norm``; ``MaskedATM.instance`` and
``random_instance`` gave the patch shapes of all the scales to the reference frame, not the one of the scale
(a ``TypeError``); and a plain ``int`` ``sampling`` (the sub-sampling step) was refused by ``check_sampling`` and,
given to an AAM interface directly, selected the single pixel with that index instead of every n-th pixel.

The package ships ``py.typed`` (`#144`_): mypy and other type checkers use its annotations in the code that
uses it.

Methods that override another take their parameters under the same names, so that they can be called by keyword
in the same way: ``ModelDrivenTransform.compose_after_from_vector_inplace`` and
``GlobalMDTransform.compose_after_from_vector_inplace`` take ``vector`` (was ``delta``),
``LinearOrthoMDTransform.set_target`` takes ``new_target`` (was ``target``) and ``LinearOrthoMDTransform.d_dp``
takes ``points``, and ``LucasKanadePatchBaseInterface.steepest_descent_images`` takes ``dW_dp`` (was ``dw_dp``).
Only calls that pass these by keyword change. The ``ParametricWarp`` and ``AlignmentWarp`` protocols take their
arguments positionally.

The Lucas-Kanade interfaces of the AAMs and ATMs are generic in the warp they drive (`#150`_):
``LucasKanadeStandardInterface[OrthoMDTransform]`` (what an AAM builds), ``LucasKanadeLinearInterface`` (a
``LinearOrthoMDTransform``) and ``LucasKanadePatchInterface`` (an ``OrthoPDM``), so ``interface.transform`` is
that warp to a type checker. ``shape_model`` is one method of ``LucasKanadeBaseInterface`` for all of them (the
model of the PDM of a model driven transform, or of the PDM), and a ``TypeError`` for any other warp.

``noisy_alignment_similarity_transform`` takes an ``int`` ``noise_percentage`` (it raised a ``TypeError``), and
``compute_statistical_measures`` gives Python ``float`` values rather than numpy scalars, as annotated.

CI tests Python 3.11 and 3.15, and runs ``mypy`` and ``ty`` (a second type checker) on each of them.

``holistic_sampling_from_scale`` and ``holistic_sampling_from_step`` give their mask as a menpo ``Image`` of
``bool`` pixels and read masks through ``.pixels[0]`` (`#145`_): menpo is making ``BooleanImage`` a deprecated name
for such an image (menpo/menpo#923). This works with menpo 0.13 before and after that change.

**Faster Lucas-Kanade AAM fitting** (`#153`_). Each iteration does less work, and gives the same shapes (to about
1e-11 of a pixel, rounding). Single-threaded, on a holistic AAM of LFPW at two scales, the milliseconds per iteration
go from 5.2 to 2.3 for ``WibergInverseCompositional`` (the default), 7.9 to 2.4 for
``SimultaneousInverseCompositional``, 5.2 to 3.1 for ``WibergForwardCompositional``, 4.4 to 2.3 for
``ProjectOutForwardCompositional`` and 1.0 to 0.5 for ``ProjectOutInverseCompositional``, and by about a third for
the alternating ones:

- The Hessian with the appearance projected out (Wiberg, project-out forward) is ``J^T J - M^T G M`` with
  ``M = A^+ J`` and the Gram matrix ``G = A^T A`` computed once: one product of the bases with the Jacobian, not two.
  The simultaneous Hessian is built in blocks, as ``A^T A`` does not change, instead of the product of
  ``[-A, J]`` with itself.
- The Jacobian of the inverse compositional algorithms is linear in the appearance weights, so its product with the
  bases is precomputed per component (Wiberg and simultaneous inverse compositional), a few MB per scale.
- The interface warps into the template with a precomputed matrix of barycentric weights, computes the gradient and
  the steepest descent images without building masked images or indexing through the sampling mask when there is
  none, and takes the masked vector of an image in one step (``masked_vector``).

``SimultaneousInverseCompositional`` describes itself as such (it said "Project-Out Inverse Compositional").

**Faster patch AAM fitting** (`#155`_), with the same shapes. The patch interface takes the gradient of all the
patches in one call (it was one call per patch) and builds the steepest descent images without indexing through the
sampling mask when every pixel is sampled. The inverse compositional precomputation of #153 covers patch AAMs: the
warp Jacobian is the same for every pixel of a patch, so the products with the bases are a product per patch with the
gradients, computed in about half a second per fitter. ``J^T J`` and the products with the bases of the
forward algorithms use the same structure (``jacobian_gram`` and ``left_product`` of the interface). With #153, single-threaded on a patch AAM of LFPW, the
milliseconds per iteration go from 13.0 to 5.0 for ``WibergInverseCompositional``, 20.3 to 4.9 for
``SimultaneousInverseCompositional``, 11.1 to 4.3 for ``ProjectOutForwardCompositional`` and 12.9 to 6.3 for
``WibergForwardCompositional``.

**MAP inference works** (`#154`_). ``fit_from_shape(..., map_inference=True)`` of the Lucas-Kanade AAM and ATM
fitters left the face: the shape prior pulled the global (similarity) parameters, which place the shape in the image,
towards zero, and for the inverse compositional algorithms it was on the parameters before the update instead of
after it (p - dp), so it pushed them away from the mean. The alternating algorithms raised a ``ValueError``
(a transposed basis), and the project-out inverse compositional and ATM inverse compositional algorithms added the
prior to their precomputed Hessian at every iteration, so a fit depended on the fits before it. Now there is no prior
on the global parameters (as the CLMs have), and MAP is better than ML for every algorithm: on LFPW (a holistic AAM
of 300 images, 40 test images, 20 iterations) the mean error of ``WibergInverseCompositional`` goes from 0.0321 (ML)
to 0.0304, ``SimultaneousInverseCompositional`` from 0.0321 to 0.0272 and ``ProjectOutInverseCompositional`` from
0.0797 to 0.0492 (the old MAP gave 7.2 for Wiberg and 5.9 for project-out).

**Fitting results change.** An audit of the maths found the fixes below. Most of them change what is trained or
fitted; what each does to the fits is measured below. The API changes they bring:

- ``OptimalLinearRegression``, ``NonParametricOptimalRegression`` and ``ParametricShapeOptimalRegression`` are
  removed (`#166`_): their predictions were always PCR's. Use the PCR classes.
- ``alpha2`` of ``IIRLRegression`` and of every Gauss-Newton SDM and AAM algorithm defaults to ``1e-4``, not 0
  (`#170`_).
- An SDM or supervised descent AAM ``increment`` raises ``NotImplementedError`` (`#168`_). It never worked.
- ``imosse`` and ``imccf`` lose ``n_ab``, and ``IncrementalCorrelationFilterThinWrapper.increment`` loses ``n_x``
  (`#177`_). ``mccf`` and ``imccf`` return ``sXX`` as a dense ``(k, k, h, w)`` array, not a sparse matrix (`#183`_):
  a CLM pickled before still fits, but cannot be incremented.
- ``UnifiedAlgorithm`` and its subclasses no longer take ``response_covariance`` (`#182`_).
- ``CorrelationFilterExpertEnsemble.auto_correlations`` and ``cross_correlations`` are
  ``cross_spectral_energies`` and ``auto_spectral_energies`` (`#191`_), and the ``ECC`` and ``GradientCorrelation``
  costs are one less their correlations (`#194`_).
- The Lucas-Kanade residuals take a linearisation (`#174`_): ``steepest_descent_images(linearisation, dW_dp)`` and
  ``steepest_descent_update(sdi, linearisation, image, template)``. ``Residual.gradient(image)`` no longer takes
  ``forward``.

**Compositional algorithms compose** (`#162`_, `#163`_, `#164`_). No ``*Compositional`` AAM or ATM algorithm
composed its warp: they all updated the parameters additively, ``p ± dp``, and the composition code that existed was
broken. Now:

- A model-driven warp composes to first order, as Matthews and Baker do. The template's vertices move by the shape
  model's Jacobian at rest times the increment. That displacement is carried into the image through the warp's
  spatial Jacobian, and the shape model is fitted to the moved vertices. Inverse composition uses the negated
  increment. ``Jp()`` is the composition's first order change of the parameters, and MAP inference puts its prior on
  the parameters after the update, ``p + K dp``.
- Patch AAMs move their landmarks by the increment and refit the shape model. Linear AAMs have no warp to compose,
  and stay additive.
- The Jacobians this needs were wrong. ``GlobalPDM.d_dp`` (and ``OrthoPDM``'s) away from the rest shape was 69% off
  finite differences: it multiplied by column sums, and took the global transform's derivative at the mean, not at
  the current shape. ``DifferentiablePiecewiseAffine.d_dx`` returned the identity; it is now each triangle's linear
  map, and at a vertex the mean over its triangles. ``DifferentiableThinPlateSplines.d_dx`` had the kernel's axes
  swapped, so it ran only with as many points as control points and came back transposed. All three now match
  finite differences.
- On 40 LFPW test images no algorithm is significantly worse. The forward algorithms gain most from poor starts,
  because the additive update applied the increment as if the face were at the mean pose. From a 25 degree, x1.15
  start, the forward compositional algorithms of a holistic AAM go from 0.189 to 0.173 (mean normalised error), and
  project-out inverse compositional from the normal start goes from 0.145 to 0.097. Each iteration costs about
  0.35 ms more.

Each compositional AAM and ATM algorithm now has a ``linearisation`` (`#188`_): a ``LinearisedWarpedImage``
(forward) or ``LinearisedTemplate`` (inverse), in ``menpofit.aam.algorithm.linearisation``, as the Lucas-Kanade
residuals have. The algorithm families take their Jacobian, their warp update and ``K`` from it, so a forward and an
inverse algorithm differ only in their linearisation and what the inverse one precomputes. The fits are the same.
The AAM API page draws how the classes fit together.

**MAP inference weighs its priors by the held-out residual** (`#185`_, `#186`_). The MAP cost is
``|r|^2 + s^2 p^T L_s^-1 p + s^2 c^T L_a^-1 c``, so the priors' weight ``s^2`` is the residual variance of the image
being fitted. It was ``appearance_model.noise_variance() / shape_model.noise_variance()``. The division has no
basis: it is in the units of the shape's coordinates. With menpo 0.13's Tipping-Bishop ``noise_variance()``, which
is the training images' residual, the priors almost vanished and MAP fits got up to twice as bad.

- An AAM now records each scale's held-out appearance residual (``aam.appearance_residuals``, a
  ``HeldOutResidual``) from 5-fold cross-validation of its PCA. The fitter's weight is its variance, tempered for the
  correlation of the pixels: ``sigma^2 n / d_eff``, with ``d_eff`` the participation ratio of the residual
  covariance. ``HeldOutResidual.tempered_variance`` gives it for any number of components and sampling.
  ``prior_weight=`` overrides it.
- On 40 LFPW test images, MAP fits with this weight are significantly better than with the old one from normal
  starts, for every algorithm: holistic simultaneous IC goes from 0.0277 to 0.0252, and holistic project-out IC
  from 0.0672 to 0.0561, for example. From poor starts none is significantly worse; ``prior_weight`` can make the
  prior stronger there. Training takes 0.2 to 0.5 s more.
- The unified AAM-CLM weighs its AAM term against the CLM term by the same tempered variance. Project-out goes from
  0.0396 to 0.0314 from the normal start, but from a 25 degree start it is worse (0.108 to 0.122): the old balance
  between the terms was an accident of the old ``noise_variance()``. A larger ``a`` restores it there (its docs now
  say so).
- An AAM from an older menpofit, or trained on fewer than 4 images, has no held-out residual. The fitter warns and
  uses ``noise_variance()``.

**Exact thin plate splines and re-diagonalised orthonormal models in menpo 0.13** (`#158`_). ``DifferentiableThinPlateSplines.d_dl`` uses a pseudo-inverse of the spline's system,
as menpo now solves the spline exactly. ``OrthoPDM(..., max_n_components=k)`` orthonormalises every component and
then keeps the leading ``k``, because menpo re-diagonalises a model orthonormalised against another. AAMs and the
other models built with ``max_shape_components`` change; with the default, nothing changes.

**The initialisation noise is what its docs say** (`#156`_). ``noisy_alignment_similarity_transform``, which
``noisy_shape_from_bounding_box``, ``noisy_shape_from_shape`` and the training perturbations of the SDM, supervised
descent AAM and ERT cascades use, had two bugs:

- The "uniform" scale noise was Gaussian: at the default 0.05 it ranged from -21% to +17%. It is now
  ``1 + U(-2.5%, +2.5%)``.
- The noise acted on the source before the alignment. A rotation moved the shape's centre by about 236 px on a
  1100 px face, and the translation was scaled by the alignment. It is now applied about the target.

The default initialisation from the ground-truth box of 100 LFPW test images goes from 0.138 to 0.102 mean error.
Cascades trained with these perturbations change too.

**Lucas-Kanade image alignment** (``menpofit.lk``):

- ``GradientImages`` and ``GradientCorrelation`` worked only with ``InverseCompositional`` (`#174`_). Forward
  compositional compared the warped image with itself and stopped after one iteration. Forward additive never used
  the template: it gave the same result with a template of noise. Both now compare the warped image with the
  template, and forward additive is linearised in the template frame, so for affine warps it takes forward
  compositional's steps. From 4 starts on takeo, affine forward additive with ``GradientImages`` goes from 4.74 px to
  0.000.
- Their derivatives assumed a symmetric Hessian, which their normalised gradient fields do not have (the crossed
  derivatives differ by 62%) (`#176`_). Against finite differences their steepest descent images are 0.15 and 0.16
  off instead of 0.23 and 0.35, and inverse compositional fits end closer: 1.67 to 1.42 px (``GradientImages``) and
  1.33 to 1.19 px (``GradientCorrelation``) from 8 starts at 5.3 px.
- ``ECC`` takes the exact steps of Evangelidis and Psarakis (`#173`_). The forward algorithms took the inverse
  form of the step, which in 150 of 200 random cases made the correlation worse. Inverse compositional used the
  forward ``lambda``. Forward additive normalised its gradient by the whole image, not the warped region. From 3 px,
  forward additive goes from 42-260 px (or a singular Hessian) to 1e-3 px, and forward compositional from 0.02-0.24
  px to 1e-3 px.
- ``SSD`` and ``FourierSSD`` with a kernel computed their cost with the kernel broadcast against the channels
  (`#172`_): a ``ValueError`` for a non-square template, a wrong value for a square one. It is the real quadratic
  form. The fits did not change: the cost is only computed for ``return_costs=True``.
- ``fft_convolve2d`` and ``fft_convolve2d_sum`` padded one sample too little for a linear convolution, so the outer
  ring of ``'same'`` wrapped around (`#171`_). ``'valid'`` had the wrong shape, and ``fft_filter=True`` with
  ``'same'`` or ``'valid'`` raised ``UnboundLocalError``. All modes now match ``scipy.signal.fftconvolve`` to 1e-14,
  and ``filter_shape=`` gives the shape of a frequency-domain filter.
- Each algorithm makes a linearisation, which tells the residual what it linearises (`#174`_):
  ``LinearisedTemplate`` (inverse compositional), ``LinearisedWarpedImage`` (forward compositional) and
  ``LinearisedImage`` (forward additive). The residuals no longer branch on a ``forward=`` tuple, and every
  algorithm takes the step ``-H^-1 J^T e``. The API page draws how the classes fit together. The fits are the same
  to 2e-16.
- Faster, with the same steps. Inverse compositional keeps the template's features (`#174`_):
  ``GradientImages`` and ``GradientCorrelation`` take 15-36% less time per iteration. Forward additive warps the
  image once and takes its gradient once per fit, not every iteration: 11-22% faster. The forward algorithms form
  their steepest descent images with one ``einsum``: 5-13% faster, with 36-39% less peak memory for 16 channels.
  The fixed Hessians are factorised once, and ECC's is applied by a Cholesky solve, not an explicit inverse
  (`#175`_).

**Regression and supervised descent:**

- ``IRLRegression`` with a bias centres its data and no longer penalises the intercept (`#165`_). Shifting the
  features by 100 changed its predictions by 2.9, and float32 weights were 2% off; now 3e-7. Every Newton SDM and
  supervised descent AAM changes. On held-out images, some variants improve and some get worse, by up to 0.0036.
- ``IIRLRegression`` (the Gauss-Newton regression) silently dropped its bias, and its ``increment`` gave weights of
  the wrong shape (`#169`_). It now models the bias, takes its pseudo-inverse from the SVD of ``J``, and can be
  incremented. Its ``alpha2`` defaults to ``1e-4`` (`#170`_): with 0, ``J``'s round-off singular values made the
  Gauss-Newton SDMs diverge (a held-out error of 289 for ``NonParametricGaussNewton``, now 0.133).
- ``PCRRegression``'s ``variance`` thresholded the sum of the singular values, not of their squares, and dropped
  the component that crosses the threshold: a small ``variance`` kept none (`#166`_). It now keeps the components
  that explain that fraction of the variance about the mean. Held-out error of the PCR SDMs: 0.138 to 0.119
  (non-parametric) and 0.139 to 0.123 (parametric shape).
- ``OPPRegression(whiten=True)`` trained on ``X Sigma^-1`` and predicted on unwhitened features (`#167`_). It now
  whitens in both.

**CLM and correlation filters:**

- ``imosse`` and ``imccf`` averaged the old and new spectral energies, which rescaled them against the regulariser,
  and the expert ensemble's increment double counted the images (`#177`_). The energies are summed, with the
  forgetting factor on the old ones, so incrementing equals training at once (1e-12; it was 12-38% off).
- The filters' lag zero was one index late unless the extended size was even and the filter odd: every even patch
  shape with the default context (`#178`_). An 8 x 8 expert peaked at (5, 5) instead of (4, 4).
- The experts' FFT grid was one sample short for odd patches, so the outer ring of every response map wrapped
  around, by up to 17 on random patches (`#179`_). The response maps now equal scipy's convolution.
- ``mccf`` solves its system as one batch of ``k x k`` systems per frequency, not one sparse block-diagonal system
  (`#183`_): 70 s to 1.2 s for 20 patches of 36 channels, and CLM training on 80 images 13 s to 3 s, with the same
  filters.

**APS** (`#180`_). The Gauss-Newton algorithms used ``w U^T Q_d U p`` as the gradient of the deformation prior,
which is right only if ``U p`` is the shape's offset from the deformation model's mean. Without Procrustes the
prior's minimum was a shape collapsed to a point. The gradient is now ``w U^T Q_d (s - s_d)``, in the deformation
model's frame, and the reported cost is the one optimised. With Procrustes (the default) that frame has no
similarity, so the prior has no gradient on the similarity parameters (`#206`_).

**Unified AAM-CLM** (`#181`_, `#182`_). Project-out solved with ``H_aam + H_clm``, ignoring ``a``, so both
algorithms now take their step from one cost, ``a/sigma^2 |P e_aam|^2 + (1 - a)/rho^2 |e_clm|^2`` (plus the prior),
which is also the cost they report. The mean-shift kernel's covariance was ``response_covariance / rho^2``, in
mismatched units; it is ``rho^2 I``, the landmark noise the CLM term assumes. The model now passes its
``response_covariance`` to its experts, which used their own default. On 20 LFPW test images (initial error 0.129):
project-out 0.159 to 0.111, with the prior 0.129 to 0.109, alternating with the prior 0.136 to 0.109.

**Types** (`#147`_, `#148`_, `#149`_, `#151`_, `#152`_). The shape and appearance models are typed by their
instances (a PDM's model is a ``PCAModel[PointCloud]``), following menpo 0.13's generic models. The similarity
model is a menpo linear model of shapes. ``AAM.instance`` and ``random_instance`` are typed
``Image | tuple[PointCloud, Image]``, as a ``PatchAAM`` gives a shape and its patches. mypy reads menpo's own
types. Nothing changes when the code runs.

**Iterations, costs and errors.**

- An ``int`` ``max_iters`` (or ``n_iterations``) is the total over the scales, and they now add up to it (`#190`_):
  it is split as evenly as possible, the finer scales taking the remainder. ``np.round`` split ``1`` over two
  scales into no iterations at all and ``3`` into 2 + 2. The SDM's default ``n_iterations`` is 4 (its 3 trained
  2 + 2 = 4 levels), so a default SDM trains as before.
- ``LucasKanadeResult.n_iters`` subtracted the number of scales twice: a two-scale fit of 20 iterations reported
  18 (`#190`_).
- A Lucas-Kanade fit's costs are those of its shapes, the final one included (`#194`_). It gave one cost per
  iteration, of the shape the iteration started from, and never costed the shape it ended at; every other
  fitter gives one per shape. ``Residual.cost`` gives the cost of a warped image without a step. The ``ECC`` and
  ``GradientCorrelation`` costs are one less their correlations, ``1 - rho`` (half the squared distance of the
  normalised images) and the mean of ``1 - cos`` of the orientation differences, so that every cost is 0 for a
  perfect match and falls as a fit converges; they were the correlations.
- ``area_under_curve_and_failure_rate`` takes the curve over exactly ``[min_error, max_error]`` and divides the
  area by its length (`#192`_). Its bins went past ``max_error`` when that was not a whole number of steps (0.07
  with a step of 1e-4 ended at 0.0701), and the area was divided by ``max_error``, too small for
  ``min_error > 0``. At the usual 0.08 with 1e-4 nothing changes.

**Smaller fixes.**

- The reference shape of every model (its frame, and the shape a fitter starts from in a bounding box) is the
  Procrustes mean of the training shapes (`#196`_). It was their plain mean in their images' frames, which weighs
  each face by its size there. ``align_shapes``, which the shape models use too, gives the shapes in their mean
  orientation and with their mean at their mean size: Procrustes aligned them to the first shape, so each scale's
  shape model mean was turned from the model's frame by that shape's tilt (4.2 degrees for LFPW in one order), and
  the compositional algorithms moved the frame's vertices by the model's Jacobian at its mean. Now they coincide, and
  an incremented shape model has the mean of one trained at once. On LFPW, AAM fits do not change measurably.
- ``CorrelationFilterExpertEnsemble`` keeps its experts' spectral energies as ``cross_spectral_energies``
  (``sXY``) and ``auto_spectral_energies`` (``sXX``) (`#191`_). They were ``auto_correlations`` and
  ``cross_correlations``, the other way round. A CLM pickled before loads them under the new names.
- ``generate_perturbations_from_gt`` replaces the boxes of an earlier call on the same images, whose extra boxes
  it returned too (`#193`_). The SDM and ERT fitters are not affected: they pass it copies.
- Points and boxes go to dlib rounded, not truncated towards zero, which moved every ERT training target by half
  a pixel on average (`#195`_). ty treats an installed dlib as untyped.
- ``statistics_table`` works again, and rounds its values to ``precision`` decimals (`#202`_). It set pandas'
  ``precision`` option, which every pandas since 1.3 rejects as ambiguous (so it always raised), and which would have
  changed how every other table printed.
- The links go to ``menpo.github.io`` (`#139`_): ``menpo.org`` no longer serves the Menpo website.
- The API documentation links menpo's classes to menpo's documentation (the docstrings menpofit's classes inherit
  from menpo named them without a link), and its citations link to their references (`#204`_). The docs build
  without a warning, and CI fails on any. ``docs/generate_rst.py``, which no longer ran, is deleted.

Github Pull Requests
....................
- `#207`_ Release docs install menpo3d; ``camera_in_image`` maps menpo3d 0.11.0rc2's principal point (@patricksnape)
- `#206`_ APS: no deformation-prior gradient on the similarity in the aligned frame (@patricksnape)
- `#204`_ The docs build without a warning, and CI fails on any (@patricksnape)
- `#203`_ Module-level imports go at the top of the file (ruff E402) (@patricksnape)
- `#202`_ ``statistics_table`` rounds its values instead of setting a pandas option (@patricksnape)
- `#201`_ ``menpofit.morphable_model.error``: the dense 3D error of the 3dMDLab and 4DMaja benchmarks (@patricksnape)
- `#200`_ ``menpofit.morphable_model``: ``MorphableModelFitter`` and ``MorphableModelResult`` (@patricksnape)
- `#199`_ ``menpofit.morphable_model``: project-out and simultaneous Gauss-Newton 3DMM fitting (@patricksnape)
- `#198`_ ``menpofit.morphable_model``: the terms of a 3DMM fit and their Gauss-Newton system (@patricksnape)
- `#197`_ ``menpofit.morphable_model`` (the ``3d`` extra): the camera derivatives for fitting 3D Morphable Models (@patricksnape)
- `#196`_ The reference shape is the Procrustes mean of the training shapes (@patricksnape)
- `#195`_ Points and boxes go to dlib rounded, not truncated (@patricksnape)
- `#194`_ A Lucas-Kanade fit's costs are those of its shapes; correlation costs fall to 0 (@patricksnape)
- `#193`_ Generated training boxes replace those of an earlier call on the same images (@patricksnape)
- `#192`_ The area under the error curve and the failure rate use the interval asked for (@patricksnape)
- `#191`_ The correlation filter experts' spectral energies are named for what they are (@patricksnape)
- `#190`_ A number of iterations for all the scales adds up to it; LK results count their iterations once (@patricksnape)
- `#188`_ AAM and ATM algorithms say what they linearise with a linearisation (@patricksnape)
- `#186`_ The unified AAM-CLM weighs its AAM term by the held-out residual variance (@patricksnape)
- `#185`_ MAP AAM fits weigh their priors by the held-out residual variance (@patricksnape)
- `#183`_ Solve the MCCF per frequency as a batch of k x k systems (@patricksnape)
- `#182`_ Unified AAM-CLM: mean-shift kernel from the landmark noise, experts from response_covariance (@patricksnape)
- `#181`_ Take the unified AAM-CLM step from one weighted cost (@patricksnape)
- `#180`_ Use the true deformation prior gradient in APS Gauss-Newton (@patricksnape)
- `#179`_ Pad CLM correlation filters to the full linear convolution size (@patricksnape)
- `#178`_ Centre correlation filters on the lag the experts convolve with (@patricksnape)
- `#177`_ Increment correlation filters by adding spectral energies (@patricksnape)
- `#176`_ Gradient residuals differentiate their features without symmetrising (@patricksnape)
- `#175`_ Factor the fixed Hessians once and form steepest descent images with einsum (@patricksnape)
- `#174`_ Gradient residuals compare the warped image with the template; linearisations (@patricksnape)
- `#173`_ ECC takes the exact steps of Evangelidis and Psarakis (@patricksnape)
- `#172`_ SSD and FourierSSD filter the cost with the kernel on the right axes (@patricksnape)
- `#171`_ FFT convolution uses a grid large enough for a linear convolution (@patricksnape)
- `#170`_ The Gauss-Newton regressions default to alpha2 = 1e-4 (@patricksnape)
- `#169`_ IIRLRegression models its bias and can be incremented (@patricksnape)
- `#168`_ A supervised descent cascade says plainly that it cannot be incremented (@patricksnape)
- `#167`_ OPPRegression whitens its features in training and prediction alike (@patricksnape)
- `#166`_ PCR keeps the components that explain the variance about the mean (@patricksnape)
- `#165`_ IRLRegression centres its data and leaves the bias unpenalised (@patricksnape)
- `#164`_ Compositional algorithms compose their warps (@patricksnape)
- `#163`_ The piecewise affine warp's spatial Jacobian is its own (@patricksnape)
- `#162`_ The global shape model's Jacobian is its derivative at the current shape (@patricksnape)
- `#158`_ Work with menpo 0.13.0rc4 (@patricksnape)
- `#156`_ The initialisation noise is what its docs say (@patricksnape)
- `#152`_ The differentiable transforms need no ignore for pseudoinverse (@patricksnape)
- `#151`_ mypy reads menpo's own types (@patricksnape)
- `#149`_ Type the shape and appearance models by their instances (@patricksnape)
- `#148`_ The similarity model is a linear model of shapes (@patricksnape)
- `#147`_ Resolve every import of a menpo package in the type check (@patricksnape)
- `#146`_ Require Python 3.11; check types with ty and on every tested Python (@patricksnape)
- `#155`_ Faster patch AAM fitting, with the same results (@patricksnape)
- `#154`_ Fix MAP inference of the Lucas-Kanade AAM and ATM fitters (@patricksnape)
- `#153`_ Faster Lucas-Kanade AAM fitting, with the same results (@patricksnape)
- `#150`_ The Lucas-Kanade interfaces are generic in their warp (@patricksnape)
- `#145`_ Masks are menpo Images, not BooleanImages (@patricksnape)
- `#144`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#142`_ Annotate every function and check the types in CI (@patricksnape)
- `#143`_ Fix nine bugs found while typing (@patricksnape)
- `#141`_ Pretrained fitters from GitHub releases, and a pretrained SDM (@patricksnape)
- `#139`_ Point the links at menpo.github.io (@patricksnape)
- `#135`_ Fitters work on their own truncated copy of the model; use menpo's _inplace names (@patricksnape)
- `#136`_ Docs: an example of how to build and fit every model, run by the tests (@patricksnape)
- `#137`_ DlibERT: build the points of a dlib detection from a list (@patricksnape)
- `#138`_ IRLRegression: solve the normal equations with Cholesky (@patricksnape)

.. _#135: https://github.com/menpo/menpofit/pull/135
.. _#136: https://github.com/menpo/menpofit/pull/136
.. _#137: https://github.com/menpo/menpofit/pull/137
.. _#138: https://github.com/menpo/menpofit/pull/138
.. _#143: https://github.com/menpo/menpofit/pull/143
.. _#144: https://github.com/menpo/menpofit/pull/144
.. _#145: https://github.com/menpo/menpofit/pull/145
.. _#142: https://github.com/menpo/menpofit/pull/142
.. _#150: https://github.com/menpo/menpofit/pull/150
.. _#153: https://github.com/menpo/menpofit/pull/153
.. _#154: https://github.com/menpo/menpofit/pull/154
.. _#155: https://github.com/menpo/menpofit/pull/155
.. _#146: https://github.com/menpo/menpofit/pull/146
.. _#147: https://github.com/menpo/menpofit/pull/147
.. _#148: https://github.com/menpo/menpofit/pull/148
.. _#149: https://github.com/menpo/menpofit/pull/149
.. _#151: https://github.com/menpo/menpofit/pull/151
.. _#152: https://github.com/menpo/menpofit/pull/152
.. _#156: https://github.com/menpo/menpofit/pull/156
.. _#158: https://github.com/menpo/menpofit/pull/158
.. _#162: https://github.com/menpo/menpofit/pull/162
.. _#163: https://github.com/menpo/menpofit/pull/163
.. _#164: https://github.com/menpo/menpofit/pull/164
.. _#165: https://github.com/menpo/menpofit/pull/165
.. _#166: https://github.com/menpo/menpofit/pull/166
.. _#167: https://github.com/menpo/menpofit/pull/167
.. _#168: https://github.com/menpo/menpofit/pull/168
.. _#169: https://github.com/menpo/menpofit/pull/169
.. _#170: https://github.com/menpo/menpofit/pull/170
.. _#171: https://github.com/menpo/menpofit/pull/171
.. _#172: https://github.com/menpo/menpofit/pull/172
.. _#173: https://github.com/menpo/menpofit/pull/173
.. _#174: https://github.com/menpo/menpofit/pull/174
.. _#175: https://github.com/menpo/menpofit/pull/175
.. _#176: https://github.com/menpo/menpofit/pull/176
.. _#177: https://github.com/menpo/menpofit/pull/177
.. _#178: https://github.com/menpo/menpofit/pull/178
.. _#179: https://github.com/menpo/menpofit/pull/179
.. _#180: https://github.com/menpo/menpofit/pull/180
.. _#181: https://github.com/menpo/menpofit/pull/181
.. _#182: https://github.com/menpo/menpofit/pull/182
.. _#183: https://github.com/menpo/menpofit/pull/183
.. _#185: https://github.com/menpo/menpofit/pull/185
.. _#186: https://github.com/menpo/menpofit/pull/186
.. _#188: https://github.com/menpo/menpofit/pull/188
.. _#190: https://github.com/menpo/menpofit/pull/190
.. _#191: https://github.com/menpo/menpofit/pull/191
.. _#192: https://github.com/menpo/menpofit/pull/192
.. _#193: https://github.com/menpo/menpofit/pull/193
.. _#194: https://github.com/menpo/menpofit/pull/194
.. _#195: https://github.com/menpo/menpofit/pull/195
.. _#202: https://github.com/menpo/menpofit/pull/202
.. _#196: https://github.com/menpo/menpofit/pull/196
.. _#139: https://github.com/menpo/menpofit/pull/139
.. _#141: https://github.com/menpo/menpofit/pull/141
.. _#197: https://github.com/menpo/menpofit/pull/197
.. _#198: https://github.com/menpo/menpofit/pull/198
.. _#199: https://github.com/menpo/menpofit/pull/199
.. _#200: https://github.com/menpo/menpofit/pull/200
.. _#201: https://github.com/menpo/menpofit/pull/201
.. _#203: https://github.com/menpo/menpofit/pull/203
.. _#204: https://github.com/menpo/menpofit/pull/204
.. _#206: https://github.com/menpo/menpofit/pull/206
.. _#207: https://github.com/menpo/menpofit/pull/207
