"""Dry reference of the kappa-Kohler growth (RH_dry): the measured dry state sits at the
RH of the dry measurement, and growth is counted from there (CODE_REVIEW_ISSUES #15)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ISARA  # noqa: E402
import sphere_optics  # noqa: E402

KW = dict(size_equ={'PSD': 'cs'}, nonabs_fraction={'PSD': 0}, shape={'PSD': 'sphere'}, rho={'PSD': 1.0})
CRI = np.array([1.53, 0.008])
WL = np.array([550])


def _psd():
  dpg = np.logspace(np.log10(0.02), np.log10(1.0), 41)
  sd = 2e9 * np.exp(-0.5 * ((np.log(dpg) - np.log(0.18)) / 0.6) ** 2)  # m^-3
  return {'PSD': sd}, {'PSD': dpg}


def _hum(kappa, rh, rh_dry=0.0):
  sd, dpg = _psd()
  return ISARA.humidified_optics(sd, dpg, CRI, kappa, rh, WL, KW['size_equ'], KW['nonabs_fraction'],
                                 KW['shape'], KW['rho'], 2, '', '', model=sphere_optics.Model,
                                 RH_dry=rh_dry)


def _fit(wet_sca, rh_dry):
  sd, dpg = _psd()
  kr = ISARA.Retr_kappa({'sca': WL}, None, {'wet_meas_sca_coef_550_m-1': wet_sca}, sd, dpg, 80,
                        ISARA.default_kappa_grid(-0.1), CRI, KW['size_equ'], KW['nonabs_fraction'],
                        KW['shape'], KW['rho'], 2, '', '', model=sphere_optics.Model,
                        estimator='chi2-wmean', wet_sigma=np.array([0.01 * wet_sca]), gate=False,
                        RH_dry=rh_dry)
  return kr['kappa_unitless']


def test_growth_factor_cubed():
  a = lambda rh: rh / (100.0 - rh)  # noqa: E731
  # historical convention: the dry state holds no water
  assert ISARA.growth_factor_cubed(0.2, 80) == pytest.approx(1 + 0.2 * a(80))
  # growth counted from the measured dry state
  assert ISARA.growth_factor_cubed(0.2, 80, 40) == pytest.approx((1 + 0.2 * a(80)) / (1 + 0.2 * a(40)))
  assert ISARA.growth_factor_cubed(0.2, 40, 40) == pytest.approx(1.0)
  # a state drier than measured shrinks; kappa = 0 never moves
  assert ISARA.growth_factor_cubed(0.2, 10, 40) < 1.0
  assert ISARA.growth_factor_cubed(0.0, 80, 40) == pytest.approx(1.0)
  # arrays, and NaN where a volume term is not positive
  g = ISARA.growth_factor_cubed(np.array([-0.5, 0.0, 0.3]), 80, 20)
  assert np.isnan(g[0]) and g[1] == pytest.approx(1.0) and g[2] > 1.0


def test_no_growth_at_the_dry_reference_rh():
  dry = _hum(0.0, 80)                 # kappa 0: the dry optics
  same = _hum(0.3, 40, rh_dry=40)     # at the RH of the dry measurement: unchanged state
  assert same['gf_unitless'] == pytest.approx(1.0)
  assert same['sca_coef_550_m-1'] == pytest.approx(dry['sca_coef_550_m-1'], rel=1e-10)
  assert same['RRI_unitless'] == pytest.approx(CRI[0])
  # below it the particles are smaller and the index higher than measured
  drier = _hum(0.3, 10, rh_dry=40)
  assert drier['gf_unitless'] < 1.0 and drier['RRI_unitless'] > CRI[0]
  assert drier['sca_coef_550_m-1'] < dry['sca_coef_550_m-1']


def test_kappa_is_recovered_with_the_dry_reference_and_low_without():
  k_true, rh_dry = 0.20, 40.0
  wet = _hum(k_true, 80, rh_dry=rh_dry)['sca_coef_550_m-1']
  assert _fit(wet, rh_dry) == pytest.approx(k_true, abs=0.002)
  # the historical convention fits the same size ratio with a smaller kappa:
  # 1 + k a(80) = (1 + k_true a(80)) / (1 + k_true a(40))
  a80, a40 = 4.0, 40.0 / 60.0
  k_old = ((1 + k_true * a80) / (1 + k_true * a40) - 1) / a80
  assert _fit(wet, 0.0) == pytest.approx(k_old, abs=0.002)
  assert k_true / k_old == pytest.approx(1.36, abs=0.01)


def test_default_is_the_historical_convention():
  assert _hum(0.25, 80)['gf_unitless'] == pytest.approx((1 + 0.25 * 4.0) ** (1 / 3))
  assert _hum(0.25, 80, rh_dry=0.0)['sca_coef_550_m-1'] == _hum(0.25, 80)['sca_coef_550_m-1']


def test_retr_psd_passes_the_dry_reference_through():
  sd, dpg = _psd()
  r = sphere_optics.Model(np.array([450, 470, 532, 550, 660, 700]), {'PSD': 'cs'}, sd, dpg, {'PSD': CRI[0]},
                          {'PSD': CRI[1]}, {'PSD': 0}, {'PSD': 'sphere'}, {'PSD': 1.0}, 0, 0, 2)
  sca = np.array([r[f'ssa_{w}'] * r[f'ext_coeff_{w}_m-1'] for w in (450, 550, 700)])
  ab = np.array([(1 - r[f'ssa_{w}']) * r[f'ext_coeff_{w}_m-1'] for w in (470, 532, 660)])
  wet = _hum(0.15, 80, rh_dry=30.0)['sca_coef_550_m-1']
  common = dict(wet_sca_coef=np.array([wet]), wet_wvl={'sca': np.array([550])}, RH_wet=80, RH_ambient=30.0,
                kappa_p=ISARA.default_kappa_grid(-0.1), forward_engine='table', estimator='chi2-wmean',
                kappa_fit='ratio')
  # radii in um, dN/dlogDp in cm^-3
  args = (dpg['PSD'] / 2.0, sd['PSD'] * 1e-6, sca, ab, {'sca': np.array([450, 550, 700]),
                                                        'abs': np.array([470, 532, 660])})
  new = ISARA.Retr_PSD(*args, RH_dry=30.0, **common)
  old = ISARA.Retr_PSD(*args, **common)
  assert new['kappa_unitless'] == pytest.approx(0.15, abs=0.01)
  assert old['kappa_unitless'] < new['kappa_unitless'] - 0.02
  # ambient RH equal to the dry RH: the measured dry state itself
  assert new['amb_gf_unitless'] == pytest.approx(1.0)
  assert old['amb_gf_unitless'] > 1.0
