import mopsmap_wrapper
MMModel = mopsmap_wrapper.Model
import numpy as np

def default_CRI_grid(rri_min=1.51, rri_max=1.54, rri_step=0.01):
  """
  Returns the default grid of candidate complex refractive index (CRI) values searched by Retr_CRI.
  The RRI range is parameterizable (defaults preserve the historical 1.51-1.54 grid); the IRI
  grid is 0, 1e-7..1e-4 decades, 2.5e-4/5e-4/7.5e-4 (2026-09-03: fills the former factor-10
  resolution gap between 1e-4 and 1e-3, where clean-air IRI posteriors live), then 0.001-0.030
  in 0.001 steps. Grid density does NOT act as a prior under the chi2-wmean estimator (the
  posterior weights are corrected by the per-candidate grid cell width), so the non-uniform
  ladder only sets resolution.

  :return: 2-D array of shape (N, 2) where column 0 is RRI and column 1 is IRI
  :rtype: numpy array
  """
  RRIp = np.arange(rri_min, rri_max + rri_step/2.0, rri_step).reshape(-1)
  IRIp = np.hstack((0, 10**(-7), 10**(-6), 10**(-5), 10**(-4), 2.5e-4, 5e-4, 7.5e-4,
                    np.arange(0.001, 0.031, 0.001).reshape(-1)))
  CRI_p = np.empty((len(IRIp)*len(RRIp), 2))
  io = 0
  for i1 in range(len(IRIp)):
    for i2 in range(len(RRIp)):
      CRI_p[io, :] = [RRIp[i2], IRIp[i1]]
      io += 1
  return CRI_p

def default_kappa_grid(kappa_min=0.0):
  """
  Returns the default grid of candidate hygroscopicity (kappa) values searched by Retr_kappa.

  :param kappa_min: Lower grid edge (default 0.0, the historical grid). A slightly negative
    floor (e.g. -0.1) lets windows whose humidified target implies enhancement < 1 retrieve
    an EFFECTIVE near-zero/negative kappa instead of failing, and keeps the posterior mean
    unbiased near kappa = 0. Candidates whose kappa-Kohler gf^3 would fall below GF3_MIN at
    the fit RH are excluded inside Retr_kappa (gf^3 <= 0 is complex; small gf^3 diverges in
    the water-volume-mixing RI).
  :return: 1-D array of kappa values
  :rtype: numpy array
  """
  return np.arange(kappa_min, 1.40, 0.001).reshape(-1)

## gf^3 floor for kappa candidates: below this the water-volume-mixed CRI
## (division by gf^3) is untrustworthy, and gf^3 <= 0 is outright complex
GF3_MIN = 0.3

def growth_factor_cubed(kappa, RH, RH_dry=0.0):
  """
  Volume growth factor gf^3 of kappa-Kohler growth from the measured dry state to RH.

  The measured "dry" state (the PSD, the dry scattering and absorption, the retrieved dry CRI)
  is the aerosol at the relative humidity RH_dry of the dry measurement, not at 0%. With
  a(RH) = RH/(100-RH) the volume relative to the 0% state is 1 + kappa*a(RH), so the growth
  from the measured dry state is

      gf^3 = (1 + kappa*a(RH)) / (1 + kappa*a(RH_dry)).

  RH_dry = 0 gives the historical 1 + kappa*a(RH), which treats the measured dry state as
  free of water. RH below RH_dry gives gf^3 < 1 for kappa > 0: a state drier than measured.
  Returns NaN where either volume term is not positive (complex state, negative kappa only).

  :param kappa: Hygroscopicity parameter (scalar or array)
  :param RH: Percent relative humidity of the target state (< 100)
  :param RH_dry: Percent relative humidity of the measured dry state (default 0)
  :return: gf^3, same shape as kappa
  """
  kappa = np.asarray(kappa, dtype=float)
  num = 1.0 + kappa * RH / (100.0 - RH)
  den = 1.0 + kappa * RH_dry / (100.0 - RH_dry)
  with np.errstate(invalid='ignore', divide='ignore'):
    gf3 = np.where((num > 0) & (den > 0), num / den, np.nan)
  return gf3

def _axis_cell_widths(vals):
  """Per-candidate quadrature weight along one grid axis.

  Half-distance between neighboring UNIQUE grid values (trapezoid cells, end
  cells half-width), so the chi2-wmean posterior integrates against a UNIFORM
  measure regardless of grid density. Without this, locally dense regions
  (e.g. the quasi-zero IRI decade points) act as an implicit prior spike that
  pulls the posterior mean toward them.
  """
  vals = np.asarray(vals, dtype=float)
  u = np.unique(vals)
  if u.size < 2:
    return np.ones(vals.shape, dtype=float)
  edges = np.concatenate(([u[0]], (u[:-1] + u[1:]) / 2.0, [u[-1]]))
  return np.diff(edges)[np.searchsorted(u, vals)]

def _weighted_median(vals, w):
  """CONTINUOUS weighted median: boundary-robust point estimate for one-sided
  posteriors that does not snap to grid atoms.

  Each candidate's weight is spread uniformly over its grid cell (the same
  trapezoid cells as _axis_cell_widths), giving a piecewise-linear CDF whose
  exact 0.5 crossing is returned by interpolation within the owning cell. A
  plain discrete weighted quantile always returns a grid NODE, which
  quantized the reported IRI at the local grid spacing (0.001 bands).
  """
  vals = np.asarray(vals, dtype=float)
  w = np.asarray(w, dtype=float)
  u = np.unique(vals)
  if u.size < 2:
    return float(u[0])
  wu = np.zeros(u.size)
  np.add.at(wu, np.searchsorted(u, vals), w)
  wu = wu / wu.sum()
  edges = np.concatenate(([u[0]], (u[:-1] + u[1:]) / 2.0, [u[-1]]))
  cdf = np.concatenate(([0.0], np.cumsum(wu)))
  k = int(np.clip(np.searchsorted(cdf, 0.5) - 1, 0, u.size - 1))
  c0, c1 = cdf[k], cdf[k + 1]
  if c1 <= c0:
    return float(u[k])
  return float(edges[k] + (edges[k + 1] - edges[k]) * (0.5 - c0) / (c1 - c0))

IRI_REF_NM = 532.0  # default reference wavelength of a spectral IRI

def spectral_iri(iri_ref, wvl, iri_slope=0.0, iri_ref_nm=IRI_REF_NM):
  """IRI at the wavelengths ``wvl`` (nm) for k(lambda) = iri_ref (lambda/ref)^-slope.

  Returns the scalar iri_ref when iri_slope == 0 (spectrally flat, the
  historical ISARA assumption), so flat calls stay bit-identical; otherwise an
  array with one value per wavelength, in the order of ``wvl``.
  """
  if iri_slope is None or iri_slope == 0:
    return iri_ref
  wl = np.asarray(wvl, dtype=float).reshape(-1)
  return iri_ref * (wl / float(iri_ref_nm)) ** (-float(iri_slope))

def _check_spectral(model, iri_slope):
  """Spectral IRI needs a forward model that accepts per-wavelength IRI."""
  if iri_slope and getattr(model, "__module__", "") != "sphere_optics":
    raise ValueError("a spectral IRI (iri_slope != 0) requires forward_engine='table'")

def _output_wavelengths(wvl_dry, wvl_wet, val_wvl, out_wvl):
  """Sorted union (nm, int) of every wavelength the retrieval should report."""
  wl = list(wvl_dry["sca"]) + list(wvl_dry["abs"])
  if wvl_wet is not None:
    wl += list(wvl_wet["sca"])
  if val_wvl is not None:
    wl += list(np.asarray(val_wvl).astype(int))
  if out_wvl is not None:
    wl += list(np.asarray(out_wvl).astype(int))
  return sorted(set(int(x) for x in wl))

def Retr_PSD(radii_um,
  dndlogdp_cm3,
  dry_sca_coef,
  dry_abs_coef,
  dry_wvl,
  wet_sca_coef=None,
  wet_wvl=None,
  RH_wet=80,
  RH_ambient=None,
  RH_dry=0.0,
  CRI_p=None,
  kappa_p=None,
  val_wvl=None,
  out_wvl=None,
  size_equ='cs',
  nonabs_fraction=0,
  shape='sphere',
  rho_dry=1.0,
  rho_wet=1.0,
  num_theta=2,
  path_optical_dataset='./optical_dataset/',
  path_mopsmap_executable='./mopsmap',
  lut=None,
  forward_engine='mopsmap',
  estimator='linf-mean',
  sca_sigma=None,
  abs_sigma=None,
  wet_sigma=None,
  obs_cov=None,
  sizing_corr=None,
  kappa_fit='absolute',
  iri_slope=0.0,
  iri_ref_nm=IRI_REF_NM,
  gate=True,
):

  """
  Instrument-agnostic, single-time-point ISARA retrieval from a directly supplied particle size
  distribution (PSD). Retrieves the dry complex refractive index (CRI) and, if a humidified
  scattering coefficient is supplied, the hygroscopicity parameter kappa. The PSD is passed to
  MOPSMAP as a single mode, so dN/dlogDp is interpolated between the supplied bin locations and
  integrated from the smallest to the largest bin.

  :param radii_um: Bin center locations as RADII in micrometer (converted to diameters internally)
  :type radii_um: numpy array
  :param dndlogdp_cm3: dN/dlogDp number concentrations in cm^-3 at each bin (NaN bins are dropped)
  :type dndlogdp_cm3: numpy array
  :param dry_sca_coef: Dry scattering coefficients in m^-1, one per dry_wvl["sca"] channel
  :type dry_sca_coef: numpy array
  :param dry_abs_coef: Dry absorption coefficients in m^-1, one per dry_wvl["abs"] channel
  :type dry_abs_coef: numpy array
  :param dry_wvl: Dictionary with keys "sca" and "abs" giving the channel wavelengths in nm
  :type dry_wvl: dict
  :param wet_sca_coef: Optional humidified scattering coefficients in m^-1, one per wet_wvl["sca"] channel; if provided (and the CRI retrieval succeeds) a kappa retrieval is attempted
  :type wet_sca_coef: numpy array
  :param wet_wvl: Dictionary with key "sca" giving the humidified channel wavelengths in nm; required when wet_sca_coef is provided
  :type wet_wvl: dict
  :param RH_wet: Percent relative humidity of the humidified scattering measurement (default 80)
  :type RH_wet: double
  :param RH_ambient: Optional ambient percent relative humidity; when finite (and < 100) and the
    kappa retrieval succeeds, the humidified state is also forward-calculated at this RH and
    reported under 'amb_cal_*' keys (plus 'amb_gf/RRI/IRI_unitless' and 'RH_ambient_percent')
  :type RH_ambient: double
  :param RH_dry: Percent relative humidity of the dry measurements (the nephelometer sample RH
    the dry scattering refers to; the PSD and the retrieved dry CRI are taken to be the same
    state). Growth to RH_wet and RH_ambient is counted from this state: gf^3 = (1 + kappa
    a(RH))/(1 + kappa a(RH_dry)), a = RH/(100-RH) (see growth_factor_cubed). The default 0 is
    the historical convention, which treats the measured dry state as free of water and
    returns a smaller kappa (true/returned = 1.10 at RH_dry = 20% and 1.30 at 40% for a
    returned kappa of 0.10). Pass the real RH whenever it is known.
  :type RH_dry: double
  :param out_wvl: Optional array of wavelengths (nm) at which the full dry/wet/ambient optical
    set is reported, in addition to the measured and validation wavelengths
  :type out_wvl: numpy array
  :param CRI_p: Optional 2-D array of candidate (RRI, IRI) pairs; defaults to default_CRI_grid()
  :type CRI_p: numpy array
  :param kappa_p: Optional 1-D array of candidate kappa values; defaults to default_kappa_grid()
  :type kappa_p: numpy array
  :param val_wvl: Optional array of additional output wavelengths in nm
  :type val_wvl: numpy array
  :param size_equ: Size equivalence (e.g., 'cs')
  :type size_equ: str
  :param nonabs_fraction: Non-absorbing fraction of the PSD
  :type nonabs_fraction: int
  :param shape: Particle shape string passed to MOPSMAP (e.g., 'sphere')
  :type shape: str
  :param rho_dry: Dry particle density in g cm^-3 (only affects MOPSMAP mass output, not the optics)
  :type rho_dry: double
  :param rho_wet: Humidified particle density in g cm^-3
  :type rho_wet: double
  :param num_theta: Number of phase function angles to provide
  :type num_theta: int
  :param path_optical_dataset: Path of the optical dataset required for MOPSMAP
  :type path_optical_dataset: str
  :param path_mopsmap_executable: Path of the mopsmap executable
  :type path_mopsmap_executable: str
  :param lut: Optional precomputed optics_lut.OpticsLUT for the CRI grid search. Used only when its fingerprint (bin diameters after NaN dropping, wavelengths, CRI grid, shape assumptions) matches this call; otherwise the per-candidate MOPSMAP path runs as usual, so passing a LUT never changes which retrievals are possible
  :type lut: optics_lut.OpticsLUT
  :param forward_engine: 'mopsmap' (default; Fortran subprocess per forward call) or 'table'
    (in-process NumPy integration over the extracted single-sphere efficiency table in
    mopsmap_sphere_table/ -- ~100x faster, spheres only, validated to <=0.21% vs exact Mie).
    All retrieval logic (grids, acceptance criteria, estimator) is engine-independent.
  :type forward_engine: str
  :param estimator: Solution selection for both the CRI grid search and the kappa scan.
    'linf-mean' (default, historical): CRI = mean of candidates with ALL channels inside
    tolerance (20% sca, 1 Mm-1 abs; re-verified at the mean); kappa = first grid value with
    all humidified channels within 1%. 'chi2-wmean': Gaussian-posterior weighted mean over
    the grid with sigma equal to those same tolerances, success gate min reduced chi^2 <= 1;
    adds dry_CRI_min_chi2 / kappa_min_chi2 / kappa_std outputs, and the *_accepted_std
    outputs become posterior-weighted stds. Best RMSE and ~+30% more successful retrievals
    in the ASCENT-ACP estimator study (scripts/estimator_study.py, 2026-08-31); evaluates
    the full kappa grid, so pair it with forward_engine='table'. 2026-09-03: posterior
    weights are corrected by the per-candidate grid cell width (quadrature measure), so a
    locally dense grid no longer acts as an implicit prior spike; IRI is reported as the
    posterior MEDIAN (boundary-robust against the one-sided IRI >= 0 axis, which biased the
    mean low and left absorption under-forecast in clean air), RRI and kappa remain
    posterior means.
  :type estimator: str
  :param sca_sigma: Optional per-channel 1-sigma uncertainties (m^-1, order of dry_wvl['sca'])
    used by the 'chi2-wmean' estimator in place of the default 20% relative tolerance;
    abs_sigma likewise replaces the 1 Mm-1 absolute tolerance and wet_sigma (order of
    wet_wvl['sca']) the 1% humidified tolerance. None keeps the legacy tolerances.
  :type sca_sigma: numpy array
  :param obs_cov: Optional full (2*n_ch x 2*n_ch) observation+model covariance in (m^-1)^2,
    channel order [sca channels..., abs channels...]. When given, the chi2-wmean CRI search
    uses the generalized chi^2 r' S^-1 r / n_ch, which MARGINALIZES over correlated model
    uncertainties (e.g. the LAS diameter-scale and impactor-parameter terms) encoded as
    rank-1 outer products in S: residual patterns matching a known nuisance direction are
    forgiven, inconsistent spectral shapes still fail. Overrides sca_sigma/abs_sigma in the
    CRI stage (the kappa stage keeps wet_sigma).
  :type obs_cov: numpy array
  :param sizing_corr: Optional optical-sizer RI correction: dict with 'shift' and 'wr'
    (n_candidates x n_input_bins arrays of lnD center shifts and bin-width ratios, identity
    for non-optical bins) and 'cri_grid' (the same candidate grid as CRI_p). Each CRI
    candidate is forward-modeled with its own corrected bin diameters (counts conserved via
    the width Jacobian); the kappa and humidified stages use the correction at the retrieved
    dry CRI (nearest grid candidate). Build with ASCENT-ACP sizing_correction.build_state.
  :type sizing_corr: dict
  :param kappa_fit: Objective of the kappa stage. 'absolute' (default, historical) fits the
    forward-modeled humidified scattering directly to wet_sca_coef. 'ratio' divides the
    forward-modeled humidified scattering by the DRY CLOSURE factor (forward-modeled dry
    scattering at the retrieved CRI / measured dry scattering, per wet channel wavelength)
    before comparing to wet_sca_coef — i.e. the fit constrains the scattering ENHANCEMENT
    E = wet/dry rather than the absolute coefficient. Any PSD amplitude error (sizer
    undercounting/undersizing) then cancels instead of leaking into kappa; under 'absolute',
    kappa is the only remaining amplitude degree of freedom once the CRI is bounded by its
    grid/prior, so it absorbs the full dry-closure error (a 0.6x dry closure inflates kappa
    by roughly the same factor the enhancement is overstated). 'ratio' is also the framing
    the wet_sigma budget assumes (nephelometer calibration cancelling between the wet target
    and the dry measurement). Wet channels without a finite dry closure (no matching dry
    scattering channel, or CRI-stage dry coefficients unavailable) fall back to unscaled.
    The reported wet_cal_* coefficients remain the raw forward model, so under 'ratio' the
    ratio wet_cal/dry_cal matches wet_meas/dry_meas at the selected kappa, while wet_cal
    itself differs from wet_meas by the dry closure factor. The closure factor used per wet
    channel is reported as 'kappa_dry_closure_{wvl}_unitless'.
  :type kappa_fit: str
  :param iri_slope: Spectral slope w of the dry IRI, k(lambda) = IRI (lambda/iri_ref_nm)^-w
    (0 = spectrally flat, historical); the retrieved dry_IRI is the value at iri_ref_nm.
    Non-zero values require forward_engine='table'.
  :param iri_ref_nm: Reference wavelength (nm) of the retrieved IRI when iri_slope != 0.
  :param gate: chi2-wmean only; False skips the CRI and kappa min-chi^2 <= 1 acceptance gates
    (the caller applies its own acceptance test). Default True (historical).
  :return: Dictionary with retrieved dry CRI (and kappa when attempted), calculated coefficients/SSA at the measured (and validation) wavelengths, and attempt flags (0 no attempt, 1 attempt, 2 success); failed values are NaN
  :rtype: dict

  NOTES on coarse-mode PSDs: the PSD is NOT restricted to the fine mode, but the caller must
  ensure physical consistency with the optical measurements:
  1) The optical instruments must have actually sampled the supplied size range (inlet cutpoint);
     coarse bins the optics never saw bias the retrieved CRI low in RRI.
  2) Nephelometer angular truncation (~7-170 deg) undercounts the forward-scattering peak of
     super-micrometer particles, a low bias in measured scattering that grows with coarse fraction.
  3) With substantial coarse fraction, the single wavelength-independent CRI, the spherical shape,
     and the single bulk kappa (one growth factor applied to ALL bins in Retr_kappa) become
     scattering-weighted effective values rather than intrinsic properties.
  """

  ## prepare and validate the PSD; sizes are kept in micrometer throughout
  radii = np.asarray(radii_um, dtype=float).reshape(-1)
  dndlogdp = np.asarray(dndlogdp_cm3, dtype=float).reshape(-1)
  if radii.size != dndlogdp.size:
    raise ValueError(f"radii_um (n={radii.size}) and dndlogdp_cm3 (n={dndlogdp.size}) must have the same length.")
  valid = np.isfinite(radii) & (radii > 0) & np.isfinite(dndlogdp)
  radii = radii[valid]
  dndlogdp = dndlogdp[valid]
  if radii.size < 2:
    raise ValueError("At least 2 valid (finite, positive radius) PSD bins are required.")
  order = np.argsort(radii)
  radii = radii[order]
  dndlogdp = dndlogdp[order]
  if sizing_corr is not None:
    cols = np.where(valid)[0][order]   # surviving input-bin indices, sorted
    sizing_corr = {"shift": np.asarray(sizing_corr["shift"])[:, cols],
                   "wr": np.asarray(sizing_corr["wr"])[:, cols],
                   "cri_grid": np.asarray(sizing_corr["cri_grid"])}
  if np.any(np.diff(radii) <= 0):
    raise ValueError("radii_um contains duplicate values; bin locations must be unique.")
  sd = {"PSD": np.multiply(dndlogdp, pow(10, 6))} # cm^-3 -> m^-3
  dpg = {"PSD": np.multiply(radii, 2.0)} # radius -> diameter, micrometer
  if dpg["PSD"][-1] > 2.5:
    print(f'NOTE: PSD extends to {dpg["PSD"][-1]:.2f} um diameter (coarse mode). Ensure the optical '
          'instruments sampled these sizes (inlet cutpoint) and note that nephelometer truncation, '
          'the spherical shape assumption, and the single bulk CRI/kappa weaken for coarse particles.')

  ## collect channel wavelengths and measured coefficients
  wvl_dry = {"sca": np.asarray(dry_wvl["sca"]).astype(int), "abs": np.asarray(dry_wvl["abs"]).astype(int)}
  dry_sca = np.asarray(dry_sca_coef, dtype=float).reshape(-1)
  dry_abs = np.asarray(dry_abs_coef, dtype=float).reshape(-1)
  if (dry_sca.size != wvl_dry["sca"].size) or (dry_abs.size != wvl_dry["abs"].size):
    raise ValueError("dry_sca_coef/dry_abs_coef lengths must match dry_wvl['sca']/dry_wvl['abs'].")
  optical_measurements = {}
  for i2 in range(wvl_dry["sca"].size):
    optical_measurements[f'dry_meas_sca_coef_{wvl_dry["sca"][i2]}_m-1'] = dry_sca[i2]
  for i2 in range(wvl_dry["abs"].size):
    optical_measurements[f'dry_meas_abs_coef_{wvl_dry["abs"][i2]}_m-1'] = dry_abs[i2]

  ## validate the optional humidified inputs up front, before any MOPSMAP work
  wvl_wet = None
  wet_sca = None
  if wet_sca_coef is not None:
    if wet_wvl is None:
      raise ValueError("wet_wvl must be provided when wet_sca_coef is given.")
    wvl_wet = {"sca": np.asarray(wet_wvl["sca"]).astype(int)}
    wet_sca = np.asarray(wet_sca_coef, dtype=float).reshape(-1)
    if wet_sca.size != wvl_wet["sca"].size:
      raise ValueError("wet_sca_coef length must match wet_wvl['sca'].")

  if kappa_fit not in ('absolute', 'ratio'):
    raise ValueError(f"kappa_fit must be 'absolute' or 'ratio', got '{kappa_fit}'")
  if CRI_p is None:
    CRI_p = default_CRI_grid()
  if kappa_p is None:
    kappa_p = default_kappa_grid()
  if val_wvl is not None:
    val_wvl = np.asarray(val_wvl).astype(int)

  ## per-mode parameter dictionaries for the single "PSD" mode
  Size_equ = {"PSD": size_equ}
  Nonabs_fraction = {"PSD": nonabs_fraction}
  Shape = {"PSD": shape}
  Rho_dry = {"PSD": rho_dry}
  Rho_wet = {"PSD": rho_wet}

  ## resolve the forward model callable once; every downstream stage uses it
  if forward_engine == 'table':
    import sphere_optics
    model = sphere_optics.Model
  elif forward_engine == 'mopsmap':
    model = MMModel
  else:
    raise ValueError(f"forward_engine must be 'mopsmap' or 'table', got '{forward_engine}'")

  finalout = {}
  finalout['attempt_flag_CRI_unitless'] = 1
  finalout['attempt_flag_kappa_unitless'] = 0
  Results = Retr_CRI(wvl_dry, val_wvl, optical_measurements, sd, dpg, CRI_p, Size_equ,
    Nonabs_fraction, Shape, Rho_dry, num_theta, path_optical_dataset, path_mopsmap_executable,
    lut=lut, model=model, estimator=estimator,
    sca_sigma=sca_sigma, abs_sigma=abs_sigma, obs_cov=obs_cov,
    sizing_corr=sizing_corr, iri_slope=iri_slope, iri_ref_nm=iri_ref_nm, gate=gate)
  for key in Results:
    finalout[key] = Results[key]
  cri_success = Results["dry_RRI_unitless"] is not None
  if cri_success:
    finalout['attempt_flag_CRI_unitless'] = 2
    ## complete the dry optical set: derive sca/abs from ext and SSA at every
    ## wavelength where the CRI search reported them (sca channels lack abs
    ## and vice versa); setdefault never overwrites a directly stored value
    for w in _output_wavelengths(wvl_dry, wvl_wet, val_wvl, out_wvl):
      ext = finalout.get(f'dry_cal_ext_coef_{w}_m-1')
      ssa = finalout.get(f'dry_cal_SSA_{w}_unitless')
      if ext is not None and ssa is not None:
        finalout.setdefault(f'dry_cal_sca_coef_{w}_m-1', ssa*ext)
        finalout.setdefault(f'dry_cal_abs_coef_{w}_m-1', (1.0-ssa)*ext)

  ## kappa retrieval if humidified scattering is supplied and the dry CRI was retrieved
  if wet_sca is not None:
    for i2 in range(wvl_wet["sca"].size):
      optical_measurements[f'wet_meas_sca_coef_{wvl_wet["sca"][i2]}_m-1'] = wet_sca[i2]
      finalout[f'wet_meas_sca_coef_{wvl_wet["sca"][i2]}_m-1'] = wet_sca[i2]
    finalout["kappa_unitless"] = None
    for i2 in range(wvl_wet["sca"].size):
      finalout[f'wet_cal_sca_coef_{wvl_wet["sca"][i2]}_m-1'] = None
      finalout[f'wet_cal_SSA_{wvl_wet["sca"][i2]}_unitless'] = None
      finalout[f'wet_cal_ext_coef_{wvl_wet["sca"][i2]}_m-1'] = None
    if cri_success and np.all(np.isfinite(wet_sca)) and np.all(wet_sca > 0):
      finalout['attempt_flag_kappa_unitless'] = 1
      CRI_dry = np.array([Results["dry_RRI_unitless"], Results["dry_IRI_unitless"]])
      if sizing_corr is not None:
        k = _nearest_sizing_candidate(sizing_corr, CRI_dry[0], CRI_dry[1])
        dpg = {m: dpg[m] * np.exp(sizing_corr["shift"][k]) for m in dpg}
        sd = {m: sd[m] / sizing_corr["wr"][k] for m in sd}
      dry_closure = None
      if kappa_fit == 'ratio':
        ## per-wet-channel dry closure = forward-modeled dry scattering at the
        ## retrieved CRI (same sizing-corrected PSD the kappa stage grows) over
        ## the measured dry scattering; non-finite -> that channel unscaled
        dry_closure = np.full(wvl_wet["sca"].size, np.nan)
        for i2 in range(wvl_wet["sca"].size):
          wch = wvl_wet["sca"][i2]
          cal = finalout.get(f'dry_cal_sca_coef_{wch}_m-1')
          meas = optical_measurements.get(f'dry_meas_sca_coef_{wch}_m-1')
          if (cal is not None and meas is not None
              and np.isfinite(cal) and np.isfinite(meas) and meas > 1e-10):
            dry_closure[i2] = cal / meas
          finalout[f'kappa_dry_closure_{wch}_unitless'] = dry_closure[i2]
      KResults = Retr_kappa(wvl_wet, val_wvl, optical_measurements, sd, dpg, RH_wet, kappa_p,
        CRI_dry, Size_equ, Nonabs_fraction, Shape, Rho_wet, num_theta,
        path_optical_dataset, path_mopsmap_executable, model=model,
        estimator=estimator, wet_sigma=wet_sigma, dry_closure=dry_closure,
        iri_slope=iri_slope, iri_ref_nm=iri_ref_nm, gate=gate, RH_dry=RH_dry)
      for key in KResults:
        finalout[key] = KResults[key]
      if KResults["kappa_unitless"] is not None:
        finalout['attempt_flag_kappa_unitless'] = 2
        ## report the full humidified state (all output wavelengths, humidified
        ## CRI, growth factor) at the retrieval RH, and optionally at ambient RH.
        ## A NEGATIVE retrieved kappa is an effective/statistical value
        ## (enhancement target below 1); it is not literal water uptake, so the
        ## humidified/ambient forward states are skipped (left NaN) -- this also
        ## keeps every published grown state real-valued at any RH < 100.
        kappa_ret = KResults["kappa_unitless"]
        all_wvl = _output_wavelengths(wvl_dry, wvl_wet, val_wvl, out_wvl)
        states = [("wet", RH_wet)] if kappa_ret >= 0 else []
        if (kappa_ret >= 0 and RH_ambient is not None
            and np.isfinite(RH_ambient) and 0 < RH_ambient < 100):
          states.append(("amb", RH_ambient))
          finalout['RH_ambient_percent'] = float(RH_ambient)
        for tag, rh_state in states:
          hum = humidified_optics(sd, dpg, CRI_dry, kappa_ret, rh_state, all_wvl,
            Size_equ, Nonabs_fraction, Shape, Rho_wet, num_theta,
            path_optical_dataset, path_mopsmap_executable, model=model,
            iri_slope=iri_slope, iri_ref_nm=iri_ref_nm, RH_dry=RH_dry)
          for gkey in ("gf_unitless", "RRI_unitless", "IRI_unitless"):
            finalout[f'{tag}_{gkey}'] = hum[gkey]
          for key, value in hum.items():
            if key.startswith(("sca_coef_", "abs_coef_", "ext_coef_", "SSA_")):
              finalout[f'{tag}_cal_{key}'] = value

  ## failed/unattempted retrievals are reported as NaN
  for key in finalout:
    if finalout[key] is None:
      finalout[key] = np.nan
  return finalout

def _nearest_sizing_candidate(sizing_corr, rri, iri):
  g = sizing_corr["cri_grid"]
  return int(np.argmin((g[:, 0] - rri) ** 2 + (g[:, 1] - iri) ** 2))


def Retr_CRI(wvl_dict,
  val_wvl, 
  optical_measurements,
  sd,
  dpg,
  CRI_p,
  size_equ,
  nonabs_fraction,
  shape,
  rho,
  num_theta,
  path_optical_dataset,
  path_mopsmap_executable,
  lut=None,
  model=None,
  estimator='linf-mean',
  sca_sigma=None,
  abs_sigma=None,
  obs_cov=None,
  sizing_corr=None,
  iri_slope=0.0,
  iri_ref_nm=IRI_REF_NM,
  gate=True,
):

  """
  Returns aerosol particle real and imaginary refractive index from three scattering coefficeint measurements, three absorption coefficient measurements, a measured number concentration for an aerosol size distribution. WARNINGS: 1) numpy must be installed to the python environment 2) mopsmap_wrapper.py must be present in a directory that is in your PATH
  
  :param wvl_dict: Dictionary of wavelengths associated with each of the scattering and absorption measurements
  :type wvl_dict: numpy dictionary
  :param val_wvl: Dictionary of wavelengths associated with validation measurements
  :type val_wvl: numpy dictionary
  :param optical_measurements: Dictionary containing measured dry scattering and absorption coefficients in m^-1; NOTE: There should be one key per channel (e.g., optical_measurements['dry_meas_sca_coef_450_m-1'], optical_measurements['dry_meas_abs_coef_470_m-1'], etc.)
  :type optical_measurements: numpy dictionary       
  :param sd: Dictionary containing the modal size resolved number concentrations in m^-3; NOTE: there should be one key for each measurement mode
  :type sd: numpy dictionary  
  :param dpg: Dictionary containing the modal geometric mean particle diameters of each size bin in micrometer; NOTE: there should be one key for each measurement mode
  :type dpg: numpy dictionary
  :param CRI_p: 2-D array containing the prescribed RRI and IRI range to be searched
  :type CRI_p: numpy array
  :param nonabs_fraction: Dictionary of integers indicating the desired non-absorbing fraction for each size mode; NOTE: there should be one key for each measurement mode
  :type nonabs_fraction: numpy dictionary
  :param shape: String indicating the desired particle shape(s) for each size mode; NOTE: there should be one key for each measurement mode
  :type shape: numpy dictionary
  :param rho: Double indicating the desired particle density in g cm^-3 for each size mode; NOTE: there should be one key for each measurement mode
  :type rho: numpy dictionary 
  :param num_theta: Integer indicating the number of phase function angles to provide
  :type num_theta: numpy int     
  :param path_optical_dataset: String indicating the path for the optical dataset required for MOPSMAP
  :type path_optical_dataset: str
  :param path_mopsmap_executable: String indicating the path for the mopsmap.exe file
  :type path_mopsmap_executable: str                                  
  :param iri_slope: Spectral slope w of the IRI, k(lambda) = IRI (lambda/iri_ref_nm)^-w, applied to
    every candidate (the candidate IRI is then the value at iri_ref_nm); 0 = spectrally flat
    (historical). Non-zero values require the 'table' forward engine.
  :param iri_ref_nm: Reference wavelength (nm) of the candidate IRI when iri_slope != 0.
  :param gate: chi2-wmean only. True (historical): no solution unless min reduced chi^2 <= 1.
    False: always return the posterior estimate (callers apply their own acceptance test).
    Either way the outputs also carry the grid-minimum candidate (dry_RRI/IRI_at_min_chi2_unitless)
    and the posterior variances dry_RRI_var_unitless and dry_IRI_condvar_unitless (IRI variance
    conditional on RRI under the same quadrature weights).
  :return: Dictionary (Results) with the retrieved complex refractive index, calculated scattering and absorption coefficients in native measurements, and calculated single scattering albedo and extinction coefficients in measured and validation wavelengths
  :rtype: numpy dictionary
  """

  if model is None:
    model = MMModel
  _check_spectral(model, iri_slope)
  L1 = len(CRI_p[:,0]) # length of array with all possible cri values
  L2 = len(wvl_dict["sca"]) # number of scattering channels
  L2a = len(wvl_dict["abs"]) # number of absorption channels (may differ)
  wvl = np.unique(np.concatenate([np.asarray(wvl_dict["sca"]),
                                  np.asarray(wvl_dict["abs"])]))
  ## Prepare output arrays and dictionary
  iri = np.full((L1), np.nan)
  rri = np.full((L1), np.nan)
  Results = dict()  
  Results["dry_RRI_unitless"] = None
  Results["dry_IRI_unitless"] = None
  ref_scat_coef = np.full((L2),np.nan)## measured scattering coefficients
  ref_abs_coef = np.full((L2a),np.nan) ## measured absorption coefficients
  for i2 in range(L2):
    Results[f'dry_cal_sca_coef_{wvl_dict["sca"][i2]}_m-1'] = None
    Results[f'dry_cal_SSA_{wvl_dict["sca"][i2]}_unitless'] = None
    Results[f'dry_cal_ext_coef_{wvl_dict["sca"][i2]}_m-1'] = None
    ref_scat_coef[i2] = optical_measurements[f'dry_meas_sca_coef_{wvl_dict["sca"][i2]}_m-1']
  for i2 in range(L2a):
    Results[f'dry_cal_abs_coef_{wvl_dict["abs"][i2]}_m-1'] = None
    Results[f'dry_cal_SSA_{wvl_dict["abs"][i2]}_unitless'] = None
    Results[f'dry_cal_ext_coef_{wvl_dict["abs"][i2]}_m-1'] = None
    ref_abs_coef[i2] = optical_measurements[f'dry_meas_abs_coef_{wvl_dict["abs"][i2]}_m-1']
  ## Decide whether the (optional) precomputed optics LUT can replace the
  ## per-candidate MOPSMAP subprocess calls of the grid search. The LUT is
  ## applicable only for a single-mode PSD on exactly its bin grid with the
  ## same wavelengths, CRI grid and particle assumptions; in every other case
  ## the original subprocess loop below runs unchanged.
  use_lut = False
  if lut is not None and len(sd) == 1 and sizing_corr is None and not iri_slope:
    lut_mode = next(iter(sd))
    use_lut = (
      np.all(np.isfinite(sd[lut_mode]))
      and lut.matches(wvl, CRI_p, dpg[lut_mode], size_equ[lut_mode],
                      nonabs_fraction[lut_mode], shape[lut_mode])
    )

  scat_coef_all = np.full((L1, L2), np.nan)
  abs_coef_all = np.full((L1, L2a), np.nan)
  if use_lut:
    ## vectorized grid search: coefficients for ALL candidates as dot products
    ext_all, sca_all = lut.coefficients(sd[lut_mode])  # (L1, n_wvl) each
    i_sca = [lut.wavelength_index(wvl_dict["sca"][i2]) for i2 in range(L2)]
    i_abs = [lut.wavelength_index(wvl_dict["abs"][i2]) for i2 in range(L2a)]
    scat_coef_all = sca_all[:, i_sca]
    abs_coef_all = ext_all[:, i_abs] - sca_all[:, i_abs]
  else:
   for i1 in range(L1): # loop through possible cri values; store per-candidate coefficients
    RRI_p = {}
    IRI_p = {}
    for imode in sd:
      RRI_p[imode] = CRI_p[i1,0]
      IRI_p[imode] = spectral_iri(CRI_p[i1,1], wvl, iri_slope, iri_ref_nm)
    if sizing_corr is not None:
      ## each candidate RI sees its own corrected optical-sizer diameters
      dpg_c = {m: dpg[m] * np.exp(sizing_corr["shift"][i1]) for m in dpg}
      sd_c = {m: sd[m] / sizing_corr["wr"][i1] for m in sd}
    else:
      dpg_c, sd_c = dpg, sd
    results = model(wvl,size_equ,sd_c,dpg_c,RRI_p,IRI_p,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
    for i2 in range(L2):
      scat_coef_all[i1, i2] = results[f'ssa_{wvl_dict["sca"][i2]}']*results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
    for i2 in range(L2a):
      abs_coef_all[i1, i2] = results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']-results[f'ssa_{wvl_dict["abs"][i2]}']*results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']

  ## shared misfit measures for both estimators (identical tolerances:
  ## 20% relative per sca channel, 1 Mm-1 absolute per abs channel)
  Cdif1 = np.divide(abs(ref_scat_coef - scat_coef_all), ref_scat_coef,
    out=np.full_like(scat_coef_all, np.inf), where=ref_scat_coef > 1e-10)
  Cdif2 = abs(ref_abs_coef - abs_coef_all)

  rri = None
  iri = None
  if estimator == 'linf-mean':
    ## historical ISARA selection: accept candidates with ALL channels inside
    ## tolerance, report their unweighted mean (re-verified below)
    valid = np.logical_and((Cdif1 < 0.2).all(axis=1), (Cdif2 < pow(10, -6)).all(axis=1))
    if np.any(valid):
      Results["dry_CRI_n_accepted_unitless"] = int(np.sum(valid))
      Results["dry_RRI_accepted_std_unitless"] = float(np.std(CRI_p[valid, 0]))
      Results["dry_IRI_accepted_std_unitless"] = float(np.std(CRI_p[valid, 1]))
      rri = np.mean(CRI_p[valid, 0])
      iri = np.mean(CRI_p[valid, 1])
  elif estimator == 'chi2-wmean':
    ## Gaussian-posterior mean on the grid: reduced chi^2 with sigma equal to
    ## the historical tolerances; success gate min reduced chi^2 <= 1; weights
    ## exp(-n_ch*chi2/2). Continuous weights remove the acceptance-boundary
    ## fragility of the binary gate and lower RMSE (scripts/estimator_study.py
    ## in ASCENT-ACP, 2026-08-31).
    n_ch = L2 + L2a
    if obs_cov is not None:
      ## generalized chi^2 with the full observation+model covariance:
      ## residual vector r = [sca..., abs...] per candidate
      r = np.hstack([scat_coef_all - ref_scat_coef.reshape(1, L2),
                     abs_coef_all - ref_abs_coef.reshape(1, L2a)])
      S_inv = np.linalg.inv(np.asarray(obs_cov, float))
      chi2 = np.einsum('ki,ij,kj->k', r, S_inv, r) / n_ch
    elif sca_sigma is not None:
      ## instrument-model sigmas (absolute, m^-1); Cdif1 is |dy|/ref so undo
      sig_s = np.asarray(sca_sigma, float).reshape(1, L2)
      chi2 = (((Cdif1 * ref_scat_coef) / sig_s) ** 2).sum(axis=1)
      if abs_sigma is not None:
        sig_a = np.asarray(abs_sigma, float).reshape(1, L2a)
        chi2 = chi2 + ((Cdif2 / sig_a) ** 2).sum(axis=1)
      else:
        chi2 = chi2 + ((Cdif2 / pow(10, -6)) ** 2).sum(axis=1)
      chi2 /= n_ch
    else:
      chi2 = ((Cdif1 / 0.2) ** 2).sum(axis=1)
      if abs_sigma is not None:
        sig_a = np.asarray(abs_sigma, float).reshape(1, L2a)
        chi2 = chi2 + ((Cdif2 / sig_a) ** 2).sum(axis=1)
      else:
        chi2 = chi2 + ((Cdif2 / pow(10, -6)) ** 2).sum(axis=1)
      chi2 /= n_ch
    k_best = int(np.nanargmin(chi2))
    Results["dry_CRI_min_chi2_unitless"] = float(chi2[k_best])
    Results["dry_RRI_at_min_chi2_unitless"] = float(CRI_p[k_best, 0])
    Results["dry_IRI_at_min_chi2_unitless"] = float(CRI_p[k_best, 1])
    if (not gate) or chi2[k_best] <= 1.0:
      ## quadrature weights: exp(-chi2/2) times the grid cell measure, so the
      ## non-uniform IRI ladder does not bias the posterior integrals
      w = np.exp(-0.5 * n_ch * (chi2 - chi2[k_best]))
      w = w * _axis_cell_widths(CRI_p[:, 0]) * _axis_cell_widths(CRI_p[:, 1])
      w = w / w.sum()
      rri = float(w @ CRI_p[:, 0])
      ## IRI: posterior MEDIAN, robust against the one-sided IRI >= 0 boundary
      ## (the mean of a zero-pressed posterior over-forecasts nothing, but the
      ## former density-spike-pulled mean under-forecast absorption; the
      ## median is the standard boundary-safe point estimate)
      iri = _weighted_median(CRI_p[:, 1], w)
      iri_mean = float(w @ CRI_p[:, 1])
      Results["dry_CRI_n_accepted_unitless"] = int(np.sum(chi2 <= 1.0))
      Results["dry_RRI_accepted_std_unitless"] = float(np.sqrt(w @ (CRI_p[:, 0] - rri) ** 2))
      Results["dry_IRI_accepted_std_unitless"] = float(np.sqrt(w @ (CRI_p[:, 1] - iri_mean) ** 2))
      ## posterior variances; the IRI one conditional on RRI (Gaussian-limit
      ## identity Var(I|R) = Var(I) - Cov(I,R)^2/Var(R)), for callers that
      ## combine the grid posterior with an external joint covariance
      v_r = float(w @ (CRI_p[:, 0] - rri) ** 2)
      v_i = float(w @ (CRI_p[:, 1] - iri_mean) ** 2)
      c_ri = float(w @ ((CRI_p[:, 0] - rri) * (CRI_p[:, 1] - iri_mean)))
      Results["dry_RRI_var_unitless"] = v_r
      Results["dry_IRI_condvar_unitless"] = max(v_i - (c_ri ** 2 / v_r if v_r > 0 else 0.0), 0.0)
  else:
    raise ValueError(f"estimator must be 'linf-mean' or 'chi2-wmean', got '{estimator}'")

  if rri is not None: # a solution was selected; forward-calculate at the reported CRI
    RRI_d = {}
    IRI_d = {}
    for imode in sd:
      RRI_d[imode] = rri
      IRI_d[imode] = spectral_iri(iri, wvl, iri_slope, iri_ref_nm)
    if sizing_corr is not None:
      k = _nearest_sizing_candidate(sizing_corr, rri, iri)
      sd = {m: sd[m] / sizing_corr["wr"][k] for m in sd}
      dpg = {m: dpg[m] * np.exp(sizing_corr["shift"][k]) for m in dpg}
    results = model(wvl,size_equ,sd,dpg,RRI_d,IRI_d,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
    scat_coef = np.full((L2),np.nan)
    abs_coef = np.full((L2a),np.nan)
    for i2 in range(L2):
      scat_coef[i2] = results[f'ssa_{wvl_dict["sca"][i2]}']*results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
    for i2 in range(L2a):
      abs_coef[i2] = results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']-results[f'ssa_{wvl_dict["abs"][i2]}']*results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']

    ## the linf estimator historically re-verifies that the mean CRI itself
    ## passes the acceptance test (the accepted set can be non-convex); the
    ## chi2 estimator's gate is min chi^2 and needs no re-verification
    accept = True
    if estimator == 'linf-mean':
      Cd1 = np.divide(abs(ref_scat_coef-scat_coef), ref_scat_coef, out=np.full_like(ref_scat_coef, np.inf), where=ref_scat_coef>1e-10)
      Cd2 = abs(ref_abs_coef-abs_coef)
      accept = bool((Cd1 < 0.2).all() and (Cd2 < pow(10, -6)).all())
    if accept: # store dry cri and dry calculated coefficients and SSA in all measured wavelengths
      Results["dry_RRI_unitless"] = rri
      Results["dry_IRI_unitless"] = iri
      for i2 in range(L2):
        Results[f'dry_cal_sca_coef_{wvl_dict["sca"][i2]}_m-1'] = results[f'ssa_{wvl_dict["sca"][i2]}']*results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
        Results[f'dry_cal_SSA_{wvl_dict["sca"][i2]}_unitless'] = results[f'ssa_{wvl_dict["sca"][i2]}']
        Results[f'dry_cal_ext_coef_{wvl_dict["sca"][i2]}_m-1'] = results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
      for i2 in range(L2a):
        Results[f'dry_cal_abs_coef_{wvl_dict["abs"][i2]}_m-1'] = results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']-results[f'ssa_{wvl_dict["abs"][i2]}']*results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']
        Results[f'dry_cal_SSA_{wvl_dict["abs"][i2]}_unitless'] = results[f'ssa_{wvl_dict["abs"][i2]}']
        Results[f'dry_cal_ext_coef_{wvl_dict["abs"][i2]}_m-1'] = results[f'ext_coeff_{wvl_dict["abs"][i2]}_m-1']
      if val_wvl is not None: # if validation wavelengths are requested, provide outputs for those wavelengths as well
        IRI_v = {m: spectral_iri(iri, val_wvl, iri_slope, iri_ref_nm) for m in sd}
        results = model(val_wvl,size_equ,sd,dpg,RRI_d,IRI_v,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
        for iwvl in range(len(val_wvl)):
          Results[f'dry_cal_sca_coef_{val_wvl[iwvl]}_m-1'] = results[f'ssa_{val_wvl[iwvl]}']*results[f'ext_coeff_{val_wvl[iwvl]}_m-1']
          Results[f'dry_cal_SSA_{val_wvl[iwvl]}_unitless'] = results[f'ssa_{val_wvl[iwvl]}']
          Results[f'dry_cal_ext_coef_{val_wvl[iwvl]}_m-1'] = results[f'ext_coeff_{val_wvl[iwvl]}_m-1']

  return Results # return dictionary (Results) of dry cri and dry calculated extinction, scattering, and absorption coefficients and SSA in all measured and validation wavelengths


def Retr_kappa(wvl_dict,
  val_wvl, 
  optical_measurements,
  sd,
  dpg,
  RH,
  kappa_p,
  CRI_d,
  size_equ,
  nonabs_fraction,
  shape,
  rho,
  num_theta,
  path_optical_dataset, 
  path_mopsmap_executable,
  model=None,
  estimator='linf-mean',
  wet_sigma=None,
  dry_closure=None,
  iri_slope=0.0,
  iri_ref_nm=IRI_REF_NM,
  gate=True,
  RH_dry=0.0,
):
  """
  Returns aerosol particle hygroscopic growth factor from a humdified scattering coefficeint measurement, dry complex refractive index, and a measured number concentration for an aerosol size distribution. WARNINGS: 1) numpy must be installed to the python environment 2) mopsmap_wrapper.py must be present in a directory that is in your PATH.

  When ``dry_closure`` is given (one factor per scattering channel: forward-modeled dry
  scattering at the retrieved CRI / measured dry scattering), the forward-modeled humidified
  scattering is divided by it before comparison with the measured target, so the fit
  constrains the scattering enhancement wet/dry instead of the absolute coefficient (the
  'ratio' kappa objective; see Retr_PSD's ``kappa_fit``). Non-finite or non-positive factors
  leave their channel unscaled. ``wet_sigma`` stays in measured-wet space and is unchanged.
  The returned ``wet_cal_*`` values remain the raw (unscaled) forward model at the selected
  kappa.

  ``iri_slope``/``iri_ref_nm``: spectral dry IRI, CRI_d[1] being its value at iri_ref_nm (see
  Retr_CRI). ``gate`` (chi2-wmean only): False always returns the posterior estimate instead
  of requiring min reduced chi^2 <= 1.

  ``RH_dry``: percent relative humidity of the measured dry state (PSD, dry scattering, dry
  CRI). The candidate kappa grows the PSD from that state to RH, gf^3 = (1 + kappa a(RH)) /
  (1 + kappa a(RH_dry)) (growth_factor_cubed), so the fitted kappa is referenced to 0% RH as
  kappa-Kohler defines it. The default 0 is the historical convention (measured dry state
  taken as free of water).
  
  :param wvl_dict: Dictionary of wavelengths associated with each of the scattering and absorption measurements
  :type wvl_dict: numpy dictionary
  :param val_wvl: Dictionary of wavelengths associated with validation measurements
  :type val_wvl: numpy dictionary
  :param optical_measurements: Dictionary containing measured dry scattering and absorption coefficients in m^-1; NOTE: There should be one key per channel (e.g., optical_measurements['wet_meas_sca_coef_450_m-1'] etc.)
  :type optical_measurements: numpy dictionary       
  :param sd: Dictionary containing the modal size resolved number concentrations in m^-3; NOTE: there should be one key for each measurement mode
  :type sd: numpy dictionary  
  :param dpg: Dictionary containing the modal geometric mean particle diameters of each size bin in micrometer; NOTE: there should be one key for each measurement mode
  :type dpg: numpy dictionary
  :param RH: Array containing the percent relative humidity associated with the measured humidified scattering coefficients
  :type RH: int   
  :param kappa_p: Array containing the desired kappa range to be searched.
  :type kappa_p: numpy array    
  :param CRI_d: Array containing the desired dry RRI and IRI.
  :type CRI_d: numpy array
  :param nonabs_fraction: Dictionary of integers indicating the desired non-absorbing fraction for each size mode; NOTE: there should be one key for each measurement mode
  :type nonabs_fraction: numpy dictionary
  :param shape: String indicating the desired particle shape(s) for each size mode; NOTE: there should be one key for each measurement mode
  :type shape: numpy dictionary
  :param rho: Double indicating the desired particle density in g cm^-3 for each size mode; NOTE: there should be one key for each measurement mode
  :type rho: numpy dictionary 
  :param num_theta: Integer indicating the number of phase function angles to provide
  :type num_theta: int       
  :param path_optical_dataset: String indicating the path for the optical dataset required for MOPSMAP
  :type path_optical_dataset: str
  :param path_mopsmap_executable: String indicating the path for the mopsmap.exe file
  :type path_mopsmap_executable: str                                         
  :return: Real refractive index, imaginary refractive index, calculated scattering and absorption coefficients in native measurements, and calculated single scattering albedo and extinction coefficients in all wavelengths
  :rtype: numpy dictionary
  """

  if model is None:
    model = MMModel
  _check_spectral(model, iri_slope)
  L1 = len(kappa_p) # length of array with all possible kappa values
  L2 = len(wvl_dict["sca"]) # number of measured scattering (Sc) coefficient channels

  ## collect scattering coefficient channel wavelengths (wvl) into array and sort in ascending order
  wvl = None
  for i1 in range(L2):
    if i1 == 0:
      wvl = np.array([wvl_dict["sca"][i1]])
    else:
      wvl = np.hstack((wvl,np.array([wvl_dict["sca"][i1]])))
  wvl = np.sort(wvl, axis=None)
  ##
  ## Prepare output dictionary
  Results = dict()
  Results["kappa_unitless"] = None
  for i2 in range(L2):
    Results[f'wet_cal_sca_coef_{wvl_dict["sca"][i2]}_m-1'] = None
    Results[f'wet_cal_SSA_{wvl_dict["sca"][i2]}_unitless'] = None
    Results[f'wet_cal_ext_coef_{wvl_dict["sca"][i2]}_m-1'] = None
  ##  
  RRIw = 1.33 # set rri of water
  IRIw = 0 # set iri of water

  def _wet_state(kappa_val, wl=None):
    """gf-grown diameters and water-volume-mixed CRI for one kappa."""
    wl = wvl if wl is None else wl
    gf = np.power(growth_factor_cubed(kappa_val, RH, RH_dry),1/3)
    k_dry = spectral_iri(CRI_d[1], wl, iri_slope, iri_ref_nm)
    dpg_w = {}
    RRI_w = {}
    IRI_w = {}
    for imode in sd:
      dpg_w[imode] = np.squeeze(np.multiply(gf,dpg[imode]))
      RRI_w[imode] = (CRI_d[0]+((gf**3)-1)*RRIw)/(gf**3)
      IRI_w[imode] = (k_dry+((gf**3)-1)*IRIw)/(gf**3)
    return dpg_w, RRI_w, IRI_w

  ref_scat_coef = np.array([optical_measurements[f'wet_meas_sca_coef_{wvl_dict["sca"][i2]}_m-1']
                            for i2 in range(L2)], dtype=float)

  ## 'ratio' objective: divide the forward model by the per-channel dry
  ## closure so PSD amplitude errors cancel out of the kappa fit
  fit_scale = np.ones(L2)
  if dry_closure is not None:
    dc = np.asarray(dry_closure, dtype=float).reshape(-1)
    ok = np.isfinite(dc) & (dc > 0)
    fit_scale[ok] = dc[ok]

  def _wet_sca(kappa_val):
    dpg_w, RRI_w, IRI_w = _wet_state(kappa_val)
    results = model(wvl,size_equ,sd,dpg_w,RRI_w,IRI_w,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
    return np.array([results[f'ssa_{wvl_dict["sca"][i2]}']*results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
                     for i2 in range(L2)])

  ## exclude kappa candidates whose grown state would be complex or divergent
  ## (gf^3 at or below GF3_MIN, or a non-positive volume at either RH: NaN);
  ## only relevant when the grid extends negative
  gf3_ok = growth_factor_cubed(kappa_p, RH, RH_dry) >= GF3_MIN

  kappa_sel = None
  if estimator == 'linf-mean':
    ## historical selection: ascending scan, FIRST kappa with all humidified
    ## scattering channels within 1% of the measurement
    for i1 in range(L1):
      if not gf3_ok[i1]:
        continue
      scat_coef = _wet_sca(kappa_p[i1]) / fit_scale
      Cdif = np.divide(abs(ref_scat_coef-scat_coef), ref_scat_coef, out=np.full_like(ref_scat_coef, np.inf), where=ref_scat_coef>1e-10)
      if np.all(Cdif<0.01):
        kappa_sel = kappa_p[i1]
        break
  elif estimator == 'chi2-wmean':
    ## Gaussian-posterior mean over the kappa grid, sigma = the historical 1%
    ## per-channel tolerance; success gate min reduced chi^2 <= 1. Evaluates
    ## the full grid (use the 'table' forward engine; per-candidate subprocess
    ## calls make this path slow under the 'mopsmap' engine).
    chi2 = np.full(L1, np.inf)
    if wet_sigma is not None:
      sig_w = np.asarray(wet_sigma, float).reshape(-1)
    for i1 in range(L1):
      if not gf3_ok[i1]:
        continue  # chi2 stays inf -> zero posterior weight
      scat_coef = _wet_sca(kappa_p[i1]) / fit_scale
      if wet_sigma is not None:
        chi2[i1] = np.mean(((scat_coef - ref_scat_coef) / sig_w) ** 2)
      else:
        Cdif = np.divide(abs(ref_scat_coef-scat_coef), ref_scat_coef, out=np.full_like(ref_scat_coef, np.inf), where=ref_scat_coef>1e-10)
        chi2[i1] = np.mean((Cdif/0.01)**2)
    k_best = int(np.nanargmin(chi2))
    Results["kappa_min_chi2_unitless"] = float(chi2[k_best])
    if np.isfinite(chi2[k_best]) and ((not gate) or chi2[k_best] <= 1.0):
      w = np.exp(-0.5*L2*(chi2 - chi2[k_best]))
      w = w * _axis_cell_widths(kappa_p)  # no-op on the uniform default grid
      w = w / w.sum()
      kappa_sel = float(w @ kappa_p)
      Results["kappa_std_unitless"] = float(np.sqrt(w @ (kappa_p - kappa_sel)**2))
  else:
    raise ValueError(f"estimator must be 'linf-mean' or 'chi2-wmean', got '{estimator}'")

  if kappa_sel is not None:
    Results["kappa_unitless"] = kappa_sel
    ## forward-calculate the reported humidified state at the selected kappa
    dpg_w, RRI_w, IRI_w = _wet_state(kappa_sel)
    results = model(wvl,size_equ,sd,dpg_w,RRI_w,IRI_w,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
    for i2 in range(L2):
      Results[f'wet_cal_sca_coef_{wvl_dict["sca"][i2]}_m-1'] = results[f'ssa_{wvl_dict["sca"][i2]}']*results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
      Results[f'wet_cal_SSA_{wvl_dict["sca"][i2]}_unitless'] = results[f'ssa_{wvl_dict["sca"][i2]}']
      Results[f'wet_cal_ext_coef_{wvl_dict["sca"][i2]}_m-1'] = results[f'ext_coeff_{wvl_dict["sca"][i2]}_m-1']
    if val_wvl is not None:
      dpg_w, RRI_w, IRI_w = _wet_state(kappa_sel, val_wvl)
      results = model(val_wvl,size_equ,sd,dpg_w,RRI_w,IRI_w,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
      for iwvl in range(len(val_wvl)):
        Results[f'wet_cal_sca_coef_{val_wvl[iwvl]}_m-1'] = results[f'ssa_{val_wvl[iwvl]}']*results[f'ext_coeff_{val_wvl[iwvl]}_m-1']
        Results[f'wet_cal_SSA_{val_wvl[iwvl]}_unitless'] = results[f'ssa_{val_wvl[iwvl]}']
        Results[f'wet_cal_ext_coef_{val_wvl[iwvl]}_m-1'] = results[f'ext_coeff_{val_wvl[iwvl]}_m-1']

  return Results # return dictionary (Results) of kappa and wet calculated extinction, scattering, and absorption coefficients and SSA in all measured and validation wavelengths

def humidified_optics(sd,
  dpg,
  CRI_d,
  kappa,
  RH,
  wvl,
  size_equ,
  nonabs_fraction,
  shape,
  rho,
  num_theta,
  path_optical_dataset,
  path_mopsmap_executable,
  model=None,
  iri_slope=0.0,
  iri_ref_nm=IRI_REF_NM,
  RH_dry=0.0,
):
  """
  Forward-calculate humidified optical properties at an arbitrary relative humidity.

  Grows the dry PSD by the kappa-Kohler growth factor from the measured dry state,
  gf^3 = (1 + kappa*a(RH))/(1 + kappa*a(RH_dry)), a(RH) = RH/(100-RH) (growth_factor_cubed;
  RH_dry = 0, the default, is the historical gf = (1 + kappa*RH/(100-RH))^(1/3)),
  mixes the dry CRI with water (RRI 1.33, IRI 0) by volume, and runs MOPSMAP at the
  requested wavelengths. This is the same humidification model used inside Retr_kappa,
  exposed so callers can compute the humidified state at any RH (e.g. ambient) and any
  wavelength set from an already-retrieved dry CRI and kappa.

  :param sd: Dictionary of modal size resolved number concentrations in m^-3
  :param dpg: Dictionary of DRY modal geometric mean bin diameters in micrometer
  :param CRI_d: Array [RRI_dry, IRI_dry]
  :param kappa: Retrieved (or assumed) hygroscopicity parameter
  :param RH: Percent relative humidity of the humidified state (must be < 100)
  :param RH_dry: Percent relative humidity of the measured dry state that sd, dpg and CRI_d
    describe (default 0). With RH below RH_dry the state is drier than measured (gf < 1).
  :param wvl: Array of output wavelengths in nm
  :param iri_slope: Spectral slope of the dry IRI (CRI_d[1] is its value at iri_ref_nm); the
    reported humidified 'IRI_unitless' is then the value at iri_ref_nm
  :return: Dictionary with 'gf_unitless', 'RRI_unitless', 'IRI_unitless' (humidified CRI)
    and per-wavelength 'sca_coef_{w}_m-1', 'abs_coef_{w}_m-1', 'ext_coef_{w}_m-1',
    'SSA_{w}_unitless'
  :rtype: dict
  """
  if model is None:
    model = MMModel
  _check_spectral(model, iri_slope)
  wvl = np.unique(np.asarray(wvl).astype(int))
  gf3 = float(growth_factor_cubed(kappa, RH, RH_dry))
  if not gf3 >= GF3_MIN:
    raise ValueError(f"kappa={kappa} at RH={RH}% (dry state at {RH_dry}%) gives gf^3={gf3:.3f} < {GF3_MIN}: "
                     "complex/divergent humidified state (negative kappa states "
                     "are effective values; do not forward-model them)")
  gf = np.power(gf3, 1/3)
  RRIw = 1.33 # rri of water
  IRIw = 0.0 # iri of water
  dpg_w = {}
  RRI_w = {}
  IRI_w = {}
  k_dry = spectral_iri(CRI_d[1], wvl, iri_slope, iri_ref_nm)
  for imode in sd:
    dpg_w[imode] = np.squeeze(np.multiply(gf, dpg[imode]))
    RRI_w[imode] = (CRI_d[0]+((gf**3)-1)*RRIw)/(gf**3) # volume weighted humidified rri
    IRI_w[imode] = (k_dry+((gf**3)-1)*IRIw)/(gf**3) # volume weighted humidified iri
  results = model(wvl,size_equ,sd,dpg_w,RRI_w,IRI_w,nonabs_fraction,shape,rho,0,0,num_theta,path_optical_dataset,path_mopsmap_executable)
  first_mode = next(iter(sd))
  out = {
    "gf_unitless": float(gf),
    "RRI_unitless": float(RRI_w[first_mode]),
    "IRI_unitless": float((CRI_d[1]+((gf**3)-1)*IRIw)/(gf**3)),
  }
  for w in wvl:
    ext = results[f'ext_coeff_{w}_m-1']
    ssa = results[f'ssa_{w}']
    out[f'sca_coef_{w}_m-1'] = ssa*ext
    out[f'abs_coef_{w}_m-1'] = (1.0-ssa)*ext
    out[f'ext_coef_{w}_m-1'] = ext
    out[f'SSA_{w}_unitless'] = ssa
  return out
