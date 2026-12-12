# ISARA retrieval: theory basis (as implemented, 2026-09-03)

This documents the algorithm as it stands in this repository. The
campaign-pipeline layer (QC, windowing, PSD construction, impactor
weighting, uncertainty propagation, netCDF output) lives in the sibling
ASCENT-ACP repo (`THEORY.md` there); this document covers the
single-retrieval core: `Retr_PSD` and the forward engines.

## 1. Problem statement

Given, for one time window:
- a dry particle size distribution dN/dlogDp on arbitrary bin-center
  diameters (any units-consistent grid; NaN bins are dropped),
- dry scattering coefficients at 3 wavelengths and dry absorption
  coefficients at 3 wavelengths (m^-1),
- optionally a humidified scattering coefficient (m^-1) at a known RH,

retrieve a spectrally FLAT dry complex refractive index (RRI, IRI), and
optionally the kappa-Kohler bulk hygroscopicity, then forward-calculate
the full optical set (sca/abs/ext/SSA) for the dry, fixed-RH ("wet") and
ambient-RH states at any requested wavelengths.

Assumptions inherited from the ISARA heritage (Schlosser et al., 2025):
homogeneous spheres, one wavelength-independent CRI, one bulk kappa
applied to all sizes, volume mixing with water (1.33 + 0i) for humidified
CRI: RRI_w = (RRI_d + (gf^3-1)*1.33)/gf^3, with gf the kappa-Kohler growth
from the measured dry state: gf^3 = (1 + kappa*a(RH))/(1 + kappa*a(RH_dry)),
a(RH) = RH/(100-RH) (Sect. 4, "Dry reference"; RH_dry = 0 gives the
historical gf = (1 + kappa*RH/(100-RH))^(1/3)).

## 2. Forward model (engines)

`forward_engine` selects between two physically identical Mie forward
models; retrieval logic is engine-independent.

- **`table` (default in ASCENT-ACP):** `sphere_optics.py` integrates the
  single-sphere efficiency table `mopsmap_sphere_table/mopsmap_spheres_v1.nc`
  (extracted from the MOPSMAP v1.0 optical dataset, Gasteiger & Wiegner
  2018; 10 mreal 1.28-1.64 x 17 mimag 0-0.1376 x 2085 size parameters
  ~232 pts/decade, exact Mie point values). Evaluation: bilinear
  interpolation in (mreal, log mimag), linear in log size parameter, and
  integration of piecewise-linear dN/dlogDp between bin centers (zero
  outside) on a fine log-diameter quadrature grid — the same PSD
  representation MOPSMAP itself uses. Validated against direct
  high-resolution Mie to <= 0.21% worst case (PSDs GSD 1.05-2.0, off-node
  CRIs, 450-700 nm) and against the MOPSMAP executable to ~0.1%.
  ~0.4 ms per call. See mopsmap_sphere_table/README.md for provenance,
  GPL licensing of the data file, and the regeneration script.
- **`mopsmap`:** the historical Fortran subprocess (`mopsmap_wrapper.py`),
  ~33 ms per call; retained as the validation reference. The `optics_lut`
  hat-kernel machinery accelerates only this engine's CRI search.

Engine A/B on real windows: identical success flags; |dRRI| <= 0.0036,
|dkappa| <= 0.002 — far below retrieval uncertainty.

Notes on why the table is trustworthy: point values of exact Mie at
~232 pts/decade resolve the resonance structure that broad PSDs then
average; a 0.04 mreal grid contributes <= 0.11% even mid-cell because
ripple misalignment between nodes integrates out against any realistic
PSD width. (Basis-averaged 41-node GRASP kernels were evaluated as an
alternative and are exact after mass-matrix de-smoothing for broad PSDs,
but degrade for quasi-monodisperse PSDs; full analysis in ASCENT-ACP
`GRASP_KERNEL_PLAN.md`.)

## 3. Dry CRI grid search (`Retr_CRI`)

Candidates: the Cartesian grid RRI in [1.47, 1.56] step 0.01 (config) x
IRI in {0, 1e-7..1e-4 decades, 2.5/5/7.5e-4, 0.001..0.030 step 0.001}
(the sub-0.001 points added 2026-09-03 for clean-air resolution).
For every candidate the forward model predicts the 3+3 dry channels.

**Misfit.** Three nested options (`estimator` / sigma inputs):

1. Legacy tolerances: candidate "accepted" if ALL sca channels within
   20% relative AND all abs channels within 1 Mm^-1 (an L-infinity gate).
2. Diagonal instrument sigmas (`sca_sigma`, `abs_sigma`): reduced
   chi^2 = (1/6) sum_i (r_i/sigma_i)^2 with per-window, per-channel
   1-sigma values.
3. Full covariance (`obs_cov`, the ASCENT-ACP default): generalized
   chi^2 = r' S^-1 r / 6 where S = Sigma_meas + sum_k dy_k dy_k'. The
   rank-1 terms are the coefficient signatures of correlated model
   nuisances (PSD diameter-scale, concentration scale, impactor
   parameters) and correlated measurement modes. This MARGINALIZES the
   fit over known model uncertainty: a residual pattern lying along a
   nuisance direction is forgiven; an inconsistent spectral shape of the
   same size still fails.

**Solution.** `estimator='chi2-wmean'` (default in ASCENT-ACP):
posterior weights w_i = exp(-1/2 chi2_tot,i) times the per-candidate
GRID CELL WIDTH (quadrature measure, 2026-09-03), so the posterior
integrates against a uniform prior regardless of grid density — without
this the quasi-zero IRI cluster acted as a delta-prior at 0 and pulled
the mean IRI low (absorption under-forecast in clean air). Point
estimates: RRI = posterior mean; IRI = CONTINUOUS posterior median (piecewise-linear CDF over the
grid cells, interpolated 0.5 crossing; boundary-robust on the one-sided
IRI >= 0 axis without snapping to grid nodes). Success gate min reduced chi^2 <= 1;
reported diagnostics: min chi^2, n(chi^2<=1), posterior-weighted stds of
RRI and IRI. `estimator='linf-mean'` reproduces the historical mean of
L-infinity-accepted candidates (re-verified at the mean). The estimator
study (ASCENT-ACP `scripts/estimator_study.py`) showed the weighted mean
has the best RMSE and smallest bias of the candidates considered, and
its continuous weights remove the acceptance-boundary fragility of
binary gates. Note the flip side of continuous posterior weighting: when
the likelihood is flat along a state direction (RRI under the
marginalized covariance), the reported value is the GRID-PRIOR mean —
the grid bounds are then a prior statement, not a formality.

## 4. Kappa retrieval (`Retr_kappa`)

Scan kappa over the caller's grid (ASCENT-ACP: [-0.10, 1.4) step 0.001;
library default floor 0). For each candidate: grow all bins by gf, mix
the CRI with water by volume, forward-model the humidified scattering
channel(s). Candidates whose gf^3 (`growth_factor_cubed`) falls below
GF3_MIN = 0.3, or whose volume term is not positive at either RH, are
excluded (gf^3 <= 0 is complex; small gf^3 diverges in the
water-volume-mixing RI) — only relevant for negative-kappa grids.
Selection mirrors the CRI stage: historical = first kappa with all
channels within 1% (ascending scan; biases low); `chi2-wmean` =
posterior mean (quadrature-weighted) with sigma = `wet_sigma` (or the 1%
legacy), gate min reduced chi^2 <= 1, reporting kappa_min_chi2 and the
posterior std.

**Objective** (`kappa_fit`, 2026-09-03): `'absolute'` (library default)
fits the forward humidified coefficient to the target directly;
`'ratio'` (ASCENT-ACP default) divides the forward humidified scattering
by the DRY CLOSURE (forward dry / measured dry at the retrieved CRI)
first, so the fit constrains the ENHANCEMENT E = wet/dry. Rationale:
with the CRI bounded by its grid, kappa is otherwise the only remaining
amplitude degree of freedom and absorbs the full PSD amplitude error
(SEAC4RS: LAS dry closure ~0.61 inflated kappa ~6x vs the UHSAS run of
the same air). Because the ASCENT-ACP fitting target is SYNTHESIZED from
the same dry nephelometer channel (dry Sc550 gamma-adjusted), instrument
calibration cancels in the ratio; the appropriate wet sigma is the
gamma-parameterization uncertainty (~1%) plus the non-cancelling noise
floor — not the full instrument model. The `'ratio'` objective makes the
residual consistent with that sigma budget.

**Dry reference** (`RH_dry`, 2026-12-12; CODE_REVIEW_ISSUES #15). The
"dry" inputs are not at 0% RH: the dry scattering is measured at the
nephelometer sample RH (20-40% in the LARGE data), and the humidified
target is the enhancement from that RH to RH_wet. Kappa-Kohler gives the
particle volume relative to the 0% state as 1 + kappa*a(RH), a(RH) =
RH/(100-RH), so the growth from the measured dry state is

    gf^3 = (1 + kappa*a(RH)) / (1 + kappa*a(RH_dry)).

`Retr_kappa`, `humidified_optics` and `Retr_PSD` take `RH_dry` and count
growth this way. The measured dry state (PSD, dry scattering, retrieved
dry CRI) is taken as one state at RH_dry; its CRI already contains that
state's water, and the humidified CRI is the volume mix of it with the
water added (or, below RH_dry, removed). The fitted kappa is then
referenced to 0% RH, as kappa-Kohler defines it and as size-resolved
instruments report it.

With `RH_dry = 0` (the library default, and every ASCENT-ACP product
through V9) the measured dry state is treated as free of water. The fit
reproduces the same wet/dry size ratio g^3, so the two conventions are
related exactly by

    kappa_0 = (g^3 - 1)/a_w,     kappa = (g^3 - 1)/(a_w - g^3*a_d),

i.e. kappa/kappa_0 = a_w/(a_w - (1 + kappa_0*a_w)*a_d): 1.10 at RH_dry =
20% and 1.30 at 40% for kappa_0 = 0.10 (RH_wet = 80%), growing with kappa
(1.36 at 40% for kappa = 0.20). In the ASCENT-ACP V9 files the campaign
medians are 1.07 to 1.28. The wet state at RH_wet is the same under both
conventions (it reproduces the target either way); a state at another RH
is not: with RH_dry = 0 an ambient state at the nephelometer RH is grown
although it is the measured dry state itself. A caller that knows the RH
of its dry measurements should pass it; ASCENT-ACP does from V10 on
(`isara.kappa_dry_reference`).

Not covered: the sizers may sample at a lower RH than the nephelometer.
The PSD is then drier than the dry scattering, which this convention does
not model (it would need the sizer RH and, for consistency, the CRI fit to
grow the PSD to the nephelometer RH: the original form of issue #15).

A NEGATIVE retrieved kappa (target enhancement < 1) is an effective/
statistical value — consistent with zero growth under target noise —
not literal water loss; `Retr_PSD` skips the humidified/ambient forward
states for kappa < 0 (attempt flag still 2).

## 5. Humidified states (`humidified_optics`)

For retrieved (CRI, kappa) and any RH < 100: grow diameters by gf from the
measured dry state (`RH_dry`, Sect. 4; gf < 1 below that RH), mix
CRI with water, forward-calculate sca/abs/ext/SSA at all requested
wavelengths. Humidified absorption is model-derived (absorption is only
measured dry). The ambient state uses the window-mean ambient RH subject
to the pipeline's RH ceiling policy.

## 6. Known limitations (documented, not yet addressed here)

- Spectrally flat CRI: high-AAE absorption spectra (e.g. brown carbon,
  or PSAP spectral artifacts) cannot be fit; they fail the gate.
- LAS diameters are dry AmmSO4-optical; a particle RI different from the
  calibration produces a correlated sizing error. In ACTIVATE 2021 this
  appears as a systematic ~+4-5% preferred diameter-scale shift
  (`sizing_scale_shift` diagnostic in ASCENT-ACP V9). The planned
  raw-signal refit (fit the LAS response, not the calibrated PSD) removes
  this circularity; see ASCENT-ACP todo_reed.txt (HIGH PRIORITY).
- Single bulk kappa and sphericity weaken for coarse-mode-influenced
  windows (see Retr_PSD docstring notes).

## 7. Spectral IRI and optional gates (2026-12, for ASCENT-ACP V8)

- `iri_slope` (w) in `Retr_PSD`, `Retr_CRI`, `Retr_kappa`, `humidified_optics`:
  k(lambda) = IRI_ref (lambda / `iri_ref_nm`)^(-w), `iri_ref_nm` = 532 by default. Each CRI
  candidate's IRI is its value at the reference wavelength; w = 0 (default) is the historical
  spectrally flat CRI and is bit-identical to it (`spectral_iri` returns the scalar). Humidified
  states mix k(lambda) with water per wavelength; the reported humidified IRI is the value at
  the reference wavelength. Non-zero w needs `forward_engine='table'`
  (`sphere_optics.Model` accepts one IRI per wavelength); the LUT path is skipped.
- `gate=False` (chi2-wmean only) skips the min reduced chi^2 <= 1 acceptance of the CRI and
  kappa stages: the posterior estimate is always returned and the caller applies its own test.
- New CRI outputs: `dry_RRI/IRI_at_min_chi2_unitless` (grid-minimum candidate),
  `dry_RRI_var_unitless` and `dry_IRI_condvar_unitless` (posterior variance of IRI conditional
  on RRI, Var(I) - Cov(I,R)^2 / Var(R), same quadrature weights).
