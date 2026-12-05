.. _changelog:

Changelog
#########

For releases before 0.9.0 see the `GitHub releases <https://github.com/menpo/menpofit/releases>`_.

0.9.0 (unreleased)
------------------

**Breaking changes.** menpofit 0.9 needs **Python >= 3.11**, as menpo 0.13 does, and
**menpo >= 0.13**, whose PCA models never write to their own arrays, and its fitters follow.

A fitter works on its own trimmed copy of the model (`#135`_). ``n_shape`` and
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
  mean errors are 5.0% (LFPW) and 5.4% (HELEN) for the SDM and 5.7% and 7.5% for the AAM. ``tools/pretrained`` rebuilds and evaluates them.

Fixes:

- SDM training keeps a ``LazyList`` of images lazy (``list(images)`` made the full size
  originals resident next to the normalised copies).
- ``DlibERT`` could not be trained with NumPy 1.16 or newer: the points of a dlib detection
  were passed to ``np.vstack`` as a generator (`#137`_).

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

Github Pull Requests
....................
- `#155`_ Faster patch AAM fitting, with the same results (@patricksnape)
- `#154`_ Fix MAP inference of the Lucas-Kanade AAM and ATM fitters (@patricksnape)
- `#153`_ Faster Lucas-Kanade AAM fitting, with the same results (@patricksnape)
- `#150`_ The Lucas-Kanade interfaces are generic in their warp (@patricksnape)
- `#145`_ Masks are menpo Images, not BooleanImages (@patricksnape)
- `#144`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#142`_ Annotate every function and check the types in CI (@patricksnape)
- `#143`_ Fix nine bugs found while typing (@patricksnape)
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
