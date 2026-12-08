"""Spectral IRI (k = IRI_ref (lambda/ref)^-w) and the optional acceptance gates (V8)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ISARA  # noqa: E402
import sphere_optics  # noqa: E402

WVL_SCA = np.array([450, 550, 700])
WVL_ABS = np.array([470, 532, 660])


def _psd():
  dpg = np.logspace(np.log10(0.02), np.log10(1.0), 41)
  sd = 2e9 * np.exp(-0.5 * ((np.log(dpg) - np.log(0.18)) / 0.6) ** 2)  # m^-3
  return {'PSD': sd}, {'PSD': dpg}


def _model_kw():
  return dict(size_equ={'PSD': 'cs'}, nonabs_fraction={'PSD': 0},
              shape={'PSD': 'sphere'}, rho={'PSD': 1.0})


def _forward(rri, iri_ref, slope, wvl):
  sd, dpg = _psd()
  k = ISARA.spectral_iri(iri_ref, wvl, slope)
  r = sphere_optics.Model(wvl, {'PSD': 'cs'}, sd, dpg, {'PSD': rri}, {'PSD': k},
                          {'PSD': 0}, {'PSD': 'sphere'}, {'PSD': 1.0}, 0, 0, 2)
  sca = np.array([r[f'ssa_{w}'] * r[f'ext_coeff_{w}_m-1'] for w in wvl])
  ab = np.array([(1 - r[f'ssa_{w}']) * r[f'ext_coeff_{w}_m-1'] for w in wvl])
  return sca, ab


def test_flat_spectral_iri_is_scalar_identity():
  assert ISARA.spectral_iri(0.01, WVL_SCA, 0.0) == 0.01
  sd, dpg = _psd()
  base = dict(size_equ={'m': 'cs'}, dndlogdp={'m': sd['PSD']}, dpg={'m': dpg['PSD']},
              RRI={'m': 1.52}, nonabs_fraction={'m': 0}, shape={'m': 'sphere'},
              density={'m': 1.0}, RH=0, kappa=0, num_theta=2)
  a = sphere_optics.Model(WVL_SCA, IRI={'m': 0.01}, **base)
  b = sphere_optics.Model(WVL_SCA, IRI={'m': np.full(3, 0.01)}, **base)
  for w in WVL_SCA:
    assert a[f'ext_coeff_{w}_m-1'] == b[f'ext_coeff_{w}_m-1']
    assert a[f'ssa_{w}'] == b[f'ssa_{w}']


def test_array_iri_equals_per_wavelength_scalar_calls():
  sd, dpg = _psd()
  base = dict(size_equ={'m': 'cs'}, dndlogdp={'m': sd['PSD']}, dpg={'m': dpg['PSD']},
              RRI={'m': 1.52}, nonabs_fraction={'m': 0}, shape={'m': 'sphere'},
              density={'m': 1.0}, RH=0, kappa=0, num_theta=2)
  k = ISARA.spectral_iri(0.01, WVL_SCA, 2.0)
  arr = sphere_optics.Model(WVL_SCA, IRI={'m': k}, **base)
  for i, w in enumerate(WVL_SCA):
    one = sphere_optics.Model([w], IRI={'m': float(k[i])}, **base)
    assert arr[f'ssa_{w}'] == pytest.approx(one[f'ssa_{w}'], rel=1e-12)
  with pytest.raises(ValueError):
    sphere_optics.Model(WVL_SCA, IRI={'m': k[:2]}, **base)


def test_retr_cri_recovers_spectral_iri_and_reports_variances():
  rri, iri, w = 1.52, 0.012, 1.5
  sca, _ = _forward(rri, iri, w, WVL_SCA)
  _, ab = _forward(rri, iri, w, WVL_ABS)
  meas = {f'dry_meas_sca_coef_{x}_m-1': v for x, v in zip(WVL_SCA, sca)}
  meas.update({f'dry_meas_abs_coef_{x}_m-1': v for x, v in zip(WVL_ABS, ab)})
  sd, dpg = _psd()
  grid = ISARA.default_CRI_grid(1.50, 1.54, 0.01)
  kw = _model_kw()
  args = ({'sca': WVL_SCA, 'abs': WVL_ABS}, None, meas, sd, dpg, grid, kw['size_equ'],
          kw['nonabs_fraction'], kw['shape'], kw['rho'], 2, '', '')
  common = dict(model=sphere_optics.Model, estimator='chi2-wmean',
                sca_sigma=0.02 * sca, abs_sigma=0.02 * ab)
  right = ISARA.Retr_CRI(*args, iri_slope=w, **common)
  flat = ISARA.Retr_CRI(*args, iri_slope=0.0, **common)
  assert right['dry_IRI_unitless'] == pytest.approx(iri, rel=0.05)
  assert right['dry_CRI_min_chi2_unitless'] < flat['dry_CRI_min_chi2_unitless']
  assert right['dry_IRI_condvar_unitless'] >= 0
  assert right['dry_RRI_var_unitless'] >= 0
  assert right['dry_IRI_at_min_chi2_unitless'] in grid[:, 1]


def test_gate_false_always_returns_an_estimate():
  sca, _ = _forward(1.52, 0.01, 0.0, WVL_SCA)
  _, ab = _forward(1.52, 0.01, 0.0, WVL_ABS)
  meas = {f'dry_meas_sca_coef_{x}_m-1': v for x, v in zip(WVL_SCA, 2.0 * sca)}  # 2x off
  meas.update({f'dry_meas_abs_coef_{x}_m-1': v for x, v in zip(WVL_ABS, ab)})
  sd, dpg = _psd()
  grid = ISARA.default_CRI_grid(1.50, 1.54, 0.01)
  kw = _model_kw()
  args = ({'sca': WVL_SCA, 'abs': WVL_ABS}, None, meas, sd, dpg, grid, kw['size_equ'],
          kw['nonabs_fraction'], kw['shape'], kw['rho'], 2, '', '')
  common = dict(model=sphere_optics.Model, estimator='chi2-wmean',
                sca_sigma=0.02 * sca, abs_sigma=0.02 * ab)
  gated = ISARA.Retr_CRI(*args, **common)
  free = ISARA.Retr_CRI(*args, gate=False, **common)
  assert gated['dry_RRI_unitless'] is None
  assert free['dry_RRI_unitless'] is not None and np.isfinite(free['dry_IRI_unitless'])


def test_humidified_and_kappa_use_the_spectral_iri():
  sd, dpg = _psd()
  kw = _model_kw()
  cri = np.array([1.52, 0.01])
  wl = np.array([450, 550, 700])
  flat = ISARA.humidified_optics(sd, dpg, cri, 0.3, 80, wl, kw['size_equ'],
                                 kw['nonabs_fraction'], kw['shape'], kw['rho'], 2, '', '',
                                 model=sphere_optics.Model)
  spec = ISARA.humidified_optics(sd, dpg, cri, 0.3, 80, wl, kw['size_equ'],
                                 kw['nonabs_fraction'], kw['shape'], kw['rho'], 2, '', '',
                                 model=sphere_optics.Model, iri_slope=2.0)
  # same IRI at 532 nm reference -> more absorption at 450, less at 700
  assert spec['abs_coef_450_m-1'] > flat['abs_coef_450_m-1']
  assert spec['abs_coef_700_m-1'] < flat['abs_coef_700_m-1']
  assert spec['IRI_unitless'] == pytest.approx(flat['IRI_unitless'])
  # Retr_kappa's reported wet state equals humidified_optics at the same kappa
  meas = {'wet_meas_sca_coef_550_m-1': spec['sca_coef_550_m-1']}
  kr = ISARA.Retr_kappa({'sca': np.array([550])}, None, meas, sd, dpg, 80,
                        np.arange(0.0, 1.0, 0.001), cri, kw['size_equ'],
                        kw['nonabs_fraction'], kw['shape'], kw['rho'], 2, '', '',
                        model=sphere_optics.Model, estimator='chi2-wmean',
                        wet_sigma=np.array([0.001 * spec['sca_coef_550_m-1']]),
                        iri_slope=2.0, gate=False)
  assert kr['kappa_unitless'] == pytest.approx(0.3, abs=0.005)


def test_spectral_iri_rejected_by_mopsmap_engine():
  with pytest.raises(ValueError, match="table"):
    ISARA._check_spectral(ISARA.MMModel, 1.0)
