"""Run configuration.

All scientific choices (SALT standardisation parameters, error-model terms,
quality cuts, systematics) live in one :class:`Config` object that can be
loaded from / saved to YAML.  The exact config is written next to every output
so a covariance matrix can always be regenerated bit-for-bit.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class Standardization:
    """SALT2/SALT3 Tripp standardisation:

    mu = mB - M + alpha*x1 - beta*c + delta_host - delta_bias
    """
    alpha: float = 0.148            # stretch coefficient (Pantheon+, Brout+2022)
    beta: float = 3.112             # colour coefficient (Pantheon+, Brout+2022)
    M: float = -19.253              # SN Ia absolute magnitude (SH0ES-calibrated, Riess+2022)
    gamma: float = 0.0              # host-mass step [mag]; 0 disables
    mass_step: float = 10.0         # log10(M*/Msun) location of the step
    mass_tau: float = 0.0           # width of a smooth (sigmoid) step; 0 = sharp step
    sigma_int: Union[float, Dict[str, float], str] = 0.10   # intrinsic scatter: global, per survey, or "fit"
    sigma_int_bounds: List[float] = field(default_factory=lambda: [0.0, 0.3])  # range allowed when fitting
    use_biascor: bool = True        # subtract a 'biascor' column if present
    mb_x0_offset: float = 10.635    # mB = -2.5 log10(x0) + offset (SNANA/SALT convention)


@dataclass
class Uncertainties:
    sigma_vpec_kms: float = 250.0   # peculiar-velocity dispersion [km/s]
    lensing_coeff: float = 0.055    # sigma_lens = coeff * z   (Jonsson+2010)
    use_redshift_error: bool = True # propagate measured redshift errors
    # does the redshift-error column already contain the peculiar-velocity error?
    # (true for Pantheon+ zHDERR).  "auto": yes if its median exceeds 100 km/s / c,
    # since spectroscopic measurement errors alone are far smaller.
    zerr_includes_vpec: Union[str, bool] = "auto"
    level_c_err_is_total: bool = True   # level C: mu_err already contains all stat terms
    floor: float = 0.0              # optional extra error floor added in quadrature [mag]
    # use the survey's own per-SN error model (Pantheon+/DES columns *COVSCALE and *COVADD):
    # variance = COVSCALE * light-curve + COVADD, replacing sigma_int, lensing and bias-error terms
    use_survey_error_model: bool = False


@dataclass
class Fiducial:
    """Fiducial cosmology used only for derivatives (d mu / d z) and plots."""
    H0: float = 70.0
    Om0: float = 0.3


@dataclass
class Duplicates:
    """The same SN observed by several surveys shares intrinsic scatter,
    lensing and peculiar velocity -> correlated statistical errors."""
    enabled: bool = True
    match_by_name: bool = True
    match_radius_arcsec: float = 1.0
    max_dz: float = 0.001


@dataclass
class Cuts:
    """Standard cosmology-grade SALT quality cuts (Betoule+2014, Scolnic+2022)."""
    enabled: bool = True
    x1_abs_max: float = 3.0
    c_min: float = -0.3
    c_max: float = 0.3
    x1_err_max: float = 1.5
    t0_err_max: float = 2.0
    fitprob_min: float = 0.001
    z_min: float = 0.0
    z_max: float = 10.0


@dataclass
class LightCurveFit:
    model: str = "salt3"            # sncosmo source name (salt3, salt2, salt3-nir, ...)
    band_map: Dict[str, str] = field(default_factory=dict)   # raw band -> sncosmo bandpass
    band_prefix: str = "sdss"       # used for single-letter ugriz bands not in band_map
    zpsys: str = "ab"               # magnitude system for data that does not state one
    # per-filter magnitude system, raw band name or wildcard -> sncosmo magsystem,
    # e.g. {"CSP-*": "csp", "CFA*": "vega2"}; SNANA FLUXCAL is in each survey's own system
    band_zpsys: Dict[str, str] = field(default_factory=dict)
    # SNANA's SALT2/SALT3 models carry MAG_OFFSET = 0.27 mag relative to sncosmo/snfit.
    # Fitted x0 and mB are put on the SNANA scale (Pantheon+, DES, M = -19.253);
    # set 0 for the sncosmo/snfit scale (JLA, M = -19.05)
    snana_mag_offset: float = 0.27
    n_jobs: int = 0                 # parallel light-curve fits: 0 = all cores but one, 1 = serial
    mw_dust: bool = True            # apply Milky Way CCM89 dust using MWEBV
    r_v: float = 3.1
    x1_bounds: List[float] = field(default_factory=lambda: [-5.0, 5.0])
    c_bounds: List[float] = field(default_factory=lambda: [-0.5, 1.0])
    phase_range: List[float] = field(default_factory=lambda: [-15.0, 45.0])
    # keep bands whose effective wavelength / (1+z) lies in this range [Angstrom];
    # SALT is poorly constrained outside it (DES-SN5YR uses about 3500-8000)
    rest_wave_range: List[float] = field(default_factory=lambda: [3000.0, 8000.0])
    min_points: int = 5
    min_bands: int = 2


@dataclass
class ParameterFit:
    """Fit of the cosmological and standardisation parameters with the covariance matrix:
    alpha, beta (levels A and B), M, H0, Omega_m and, for wCDM, w."""
    enabled: bool = True
    model: str = "LCDM"                     # LCDM | wCDM
    fit_alpha_beta: Union[str, bool] = "auto"   # auto: yes for levels A and B (needs m_B, x1, c)
    # build the exported distances and matrix with the fitted alpha, beta (false: keep standardization.alpha, beta)
    use_fitted_alpha_beta: bool = True
    # How H0 is measured.  Supernovae fix only M + 5 log10(H0), so H0 needs either SNe with an
    # independent distance (calibrators, e.g. Cepheid hosts: columns IS_CALIBRATOR + CEPH_DIST)
    # or a prior on M.  auto: calibrators if the data have them, else the M prior if given, else none.
    H0: str = "auto"                        # auto | calibrators | M_prior | none
    M_prior: Optional[List[float]] = None   # [mean, sigma], e.g. [-19.253, 0.027] (SH0ES, Riess+2022)
    z_min: float = 0.01                     # Hubble-flow SNe below this are not used (calibrators always are)
    min_sn: int = 20                        # fewer SNe: Omega_m, w, alpha and beta are held fixed


@dataclass
class Config:
    standardization: Standardization = field(default_factory=Standardization)
    uncertainties: Uncertainties = field(default_factory=Uncertainties)
    fiducial: Fiducial = field(default_factory=Fiducial)
    duplicates: Duplicates = field(default_factory=Duplicates)
    cuts: Cuts = field(default_factory=Cuts)
    lightcurve: LightCurveFit = field(default_factory=LightCurveFit)
    fit: ParameterFit = field(default_factory=ParameterFit)
    systematics: List[Dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SYSTEMATICS))
    columns: Dict[str, str] = field(default_factory=dict)   # canonical -> source column overrides
    prefer_level: str = "auto"      # auto | B | C
    psd_repair: bool = True         # repair tiny negative eigenvalues (reported)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Config":
        return _build(cls, d or {}, "config")

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)


#: Default systematic budget.  Each entry is skipped automatically (with a note
#: in the report) when the columns it needs are not in the data.
DEFAULT_SYSTEMATICS: List[Dict[str, Any]] = [
    {"name": "calibration", "type": "calibration", "sigma": 0.01, "per_survey": True,
     "dmb_dzp": 1.0, "dc_dzp": 0.0,
     "doc": "Photometric zero-point uncertainty, independent per survey"},
    {"name": "redshift_shift", "type": "redshift", "sigma": 4.0e-5,
     "doc": "Coherent redshift offset (Pantheon+ zHD systematic)"},
    {"name": "mw_extinction", "type": "mwebv", "fraction": 0.05, "R_B": 4.1,
     "doc": "5% scale uncertainty of Milky Way E(B-V) maps"},
    {"name": "bias_correction", "type": "biascor", "fraction": 0.10,
     "doc": "10% scale uncertainty of the selection-bias correction"},
    {"name": "host_mass_step", "type": "parameter", "parameter": "gamma", "sigma": 0.01,
     "doc": "Uncertainty in the host-mass step size"},
]


def _build(cls, data: Dict[str, Any], where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}")
    kwargs = {}
    defaults = cls()
    for name, f in known.items():
        if name not in data:
            continue
        val = data[name]
        sub = getattr(defaults, name)
        if is_dataclass(sub):
            kwargs[name] = _build(type(sub), val or {}, f"{where}.{name}")
        else:
            # fields whose declared type allows text (e.g. sigma_int: "fit") are left as given
            kwargs[name] = val if "str" in str(f.type) else _coerce(val, sub, f"{where}.{name}")
    return cls(**kwargs)


def _coerce(val: Any, default: Any, where: str) -> Any:
    """Match the type of numeric settings to their defaults.

    PyYAML reads e.g. ``1.0e9`` (no sign in the exponent) as *text*; without
    this a numeric cut would silently compare numbers with a string."""
    if isinstance(default, bool) or isinstance(val, bool):
        return val
    if isinstance(default, (int, float)) and isinstance(val, str):
        try:
            return type(default)(float(val)) if isinstance(default, int) and float(val).is_integer() else float(val)
        except ValueError:
            raise ValueError(f"{where}: expected a number, got {val!r}") from None
    if isinstance(default, list) and isinstance(val, list) and default and isinstance(default[0], (int, float)):
        return [float(v) if isinstance(v, str) else v for v in val]
    return val


def default_config() -> Config:
    return Config()
