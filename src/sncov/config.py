"""Run configuration.

All scientific choices (SALT standardisation parameters, error-model terms,
quality cuts, systematics) live in one :class:`Config` object that can be
loaded from / saved to YAML.  The exact config is written next to every output
so a covariance matrix can always be regenerated bit-for-bit.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class Standardization:
    """SALT2/SALT3 Tripp standardisation:

    mu = mB - M + alpha*x1 - beta*c + delta_host - delta_bias
    """

    # defaults: Pantheon+.  The paper (Brout+2022, Table 2) gives alpha = 0.148 +- 0.004 and beta = 3.09 +- 0.04;
    # beta = 3.112 is the value that reproduces the released distances (to 0.002 mag)
    alpha: float = 0.148  # stretch coefficient
    beta: float = 3.112  # colour coefficient
    # errors of alpha and beta when they come from other supernovae (published values); 0 = not included.
    # Not used for values fitted to the same supernovae: there the extra term would count the error twice
    alpha_err: float = 0.0
    beta_err: float = 0.0
    M: float = -19.253  # SN Ia absolute magnitude (SH0ES-calibrated, Riess+2022)
    gamma: float = 0.0  # host-mass step [mag]; 0 disables
    mass_step: float = 10.0  # log10(M*/Msun) location of the step
    mass_tau: float = 0.0  # width of a smooth (sigmoid) step; 0 = sharp step
    sigma_int: Union[float, Dict[str, float], str] = 0.10  # intrinsic scatter: global, per survey, or "fit"
    sigma_int_bounds: List[float] = field(default_factory=lambda: [0.0, 0.3])  # range allowed when fitting
    use_biascor: bool = True  # subtract a 'biascor' column if present
    mb_x0_offset: float = 10.635  # mB = -2.5 log10(x0) + offset (SNANA/SALT convention)


@dataclass
class Uncertainties:
    sigma_vpec_kms: float = 250.0  # peculiar-velocity dispersion [km/s]
    lensing_coeff: float = 0.055  # sigma_lens = coeff * z   (Jonsson+2010)
    use_redshift_error: bool = True  # propagate measured redshift errors
    # does the redshift-error column already contain the peculiar-velocity error?
    # (true for Pantheon+ zHDERR).  "auto": yes if its median exceeds 100 km/s / c,
    # since spectroscopic measurement errors alone are far smaller.
    zerr_includes_vpec: Union[str, bool] = "auto"
    level_c_err_is_total: bool = True  # level C: mu_err already contains all stat terms
    floor: float = 0.0  # optional extra error floor added in quadrature [mag]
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
    max_dz: float = 0.001  # largest difference of the redshifts at the same position
    max_dz_same_name: float = 0.02  # with the same name; more means that two surveys use one name for two supernovae
    max_dt_days: float = 10.0  # largest difference of the peak dates; more means two supernovae in one galaxy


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
    av_max: float = 1.5  # direct method: strong dust, and fast faders the model describes poorly
    delta_max: float = 0.7  # (Hicken+2009)


@dataclass
class LightCurveFit:
    # salt:   the fit gives m_B, x1, c; alpha and beta turn them into distances
    # direct: the fit gives the distance itself (MLCS2k2, sncov.direct); no alpha, beta
    method: str = "salt"
    model: str = "salt3"  # sncosmo source name (salt3, salt2, salt3-nir, ...)
    band_map: Dict[str, str] = field(default_factory=dict)  # raw band -> sncosmo bandpass
    # curves of filters sncosmo does not know: {name: {"wave": [Angstrom], "trans": [fraction]}}, or in a
    # YAML file {name: path to a curve file}; used for the raw bands of that name (see sncov.filters)
    filters: Dict[str, Any] = field(default_factory=dict)
    band_prefix: str = "sdss"  # used for single-letter ugriz bands not in band_map
    zpsys: str = "ab"  # magnitude system for data that does not state one
    # per-filter magnitude system, raw band name or wildcard -> sncosmo magsystem,
    # e.g. {"CSP-*": "csp", "CFA*": "vega2"}; SNANA FLUXCAL is in each survey's own system
    band_zpsys: Dict[str, str] = field(default_factory=dict)
    # SNANA's SALT2/SALT3 models carry MAG_OFFSET = 0.27 mag relative to sncosmo/snfit.
    # Fitted x0 and mB are put on the SNANA scale (Pantheon+, DES, M = -19.253);
    # set 0 for the sncosmo/snfit scale (JLA, M = -19.05)
    snana_mag_offset: float = 0.27
    n_jobs: int = 0  # parallel light-curve fits: 0 = all cores but one, 1 = serial
    mw_dust: bool = True  # apply Milky Way CCM89 dust using MWEBV
    r_v: float = 3.1
    x1_bounds: List[float] = field(default_factory=lambda: [-5.0, 5.0])
    c_bounds: List[float] = field(default_factory=lambda: [-0.5, 1.0])
    phase_range: List[float] = field(default_factory=lambda: [-15.0, 45.0])
    # keep bands whose effective wavelength / (1+z) lies in this range [Angstrom];
    # SALT is poorly constrained outside it (DES-SN5YR uses about 3500-8000)
    rest_wave_range: List[float] = field(default_factory=lambda: [3000.0, 8000.0])
    min_points: int = 5
    min_bands: int = 2
    # direct method only
    direct_host_rv: float = 1.9  # R_V of the host-galaxy dust; the MLCS2k2 model of sncosmo is trained with 1.9
    direct_av_scale: float = 0.33  # prior exp(-A_V / scale), A_V >= 0 [mag]; 0 = no prior, negative A_V allowed
    # beyond this redshift MLCS2k2 and SALT distances drift apart (0.1 to 0.2 mag): reported in the notes
    direct_z_max: float = 0.15
    direct_model_err: float = 0.05  # error of the model light curves [mag]; doubled far from peak and from 4000-7000 A
    direct_wave_range: List[float] = field(default_factory=lambda: [3400.0, 9000.0])  # as rest_wave_range


@dataclass
class AlphaBetaSettings:
    """Fit of alpha and beta with the covariance matrix of (m_B, x1, c).  Not used for given distances."""

    enabled: bool = True
    fit_alpha_beta: Union[str, bool] = "auto"  # auto or true: fit them; false: use standardization.alpha, beta
    # build the exported distances and matrix with the fitted alpha, beta (false: keep standardization.alpha, beta)
    use_fitted_alpha_beta: bool = True
    z_min: float = 0.01  # SNe below this redshift are not used to find alpha, beta (they stay in the matrix)
    min_sn: int = 20  # fewer SNe: standardization.alpha, beta are used


@dataclass
class Config:
    standardization: Standardization = field(default_factory=Standardization)
    uncertainties: Uncertainties = field(default_factory=Uncertainties)
    fiducial: Fiducial = field(default_factory=Fiducial)
    duplicates: Duplicates = field(default_factory=Duplicates)
    cuts: Cuts = field(default_factory=Cuts)
    lightcurve: LightCurveFit = field(default_factory=LightCurveFit)
    fit: AlphaBetaSettings = field(default_factory=AlphaBetaSettings)
    systematics: List[Dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SYSTEMATICS))
    columns: Dict[str, str] = field(default_factory=dict)  # canonical -> source column overrides
    prefer_level: str = "auto"  # auto | B | C
    psd_repair: bool = True  # repair tiny negative eigenvalues (reported)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def problems(self) -> List[str]:
        """Settings that make no sense (negative errors, reversed limits, misspelt systematics ...).

        A wrong setting must stop the run: read as it stands, ``sigma: -0.01`` or a misspelt ``sigam: 0.05``
        would give a matrix that looks right and is not."""
        return _problems(self)

    def check(self) -> "Config":
        """Raise ValueError with a list of every wrong setting; return self when all are fine."""
        bad = self.problems()
        if bad:
            raise ValueError("wrong setting(s):\n  - " + "\n  - ".join(bad))
        return self

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Config":
        cfg = _build(cls, d or {}, "config")
        _numbers_from_text(cfg)
        cfg.check()
        from .filters import clean_curve

        for name, c in (cfg.lightcurve.filters or {}).items():
            if not isinstance(c, dict) or not {"wave", "trans"} <= set(c):
                raise ValueError(
                    f"config.lightcurve.filters.{name}: expected wave and trans lists"
                    + (" (upload the curve file itself)" if isinstance(c, str) else "")
                )
            cfg.lightcurve.filters[name] = clean_curve(c["wave"], c["trans"], name)
        return cfg

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"{path} is not a valid YAML file: {e}") from None
        curves = (data.get("lightcurve") or {}).get("filters") if isinstance(data, dict) else None
        for name, c in (curves or {}).items():
            if isinstance(c, str):  # a file, relative to the YAML file
                from .filters import load_filter_file

                found = load_filter_file(Path(path).parent / c)
                if name not in found and len(found) != 1:
                    raise ValueError(f"config.lightcurve.filters.{name}: {c} holds {sorted(found)}, not '{name}'")
                curves[name] = found.get(name) or next(iter(found.values()))
        return cls.from_dict(data)


#: Default systematic budget.  Each entry is skipped automatically (with a note
#: in the report) when the columns it needs are not in the data.
DEFAULT_SYSTEMATICS: List[Dict[str, Any]] = [
    {
        "name": "calibration",
        "type": "calibration",
        "sigma": 0.01,
        "per_survey": True,
        "dmb_dzp": 1.0,
        "dc_dzp": 0.0,
        "doc": "Photometric zero-point uncertainty, independent per survey",
    },
    {
        "name": "redshift_shift",
        "type": "redshift",
        "sigma": 4.0e-5,
        "doc": "Coherent redshift offset (Pantheon+ zHD systematic)",
    },
    {
        "name": "mw_extinction",
        "type": "mwebv",
        "fraction": 0.05,
        "R_B": 4.1,
        "doc": "5% scale uncertainty of Milky Way E(B-V) maps",
    },
    {
        "name": "bias_correction",
        "type": "biascor",
        "fraction": 0.10,
        "doc": "10% scale uncertainty of the selection-bias correction",
    },
    {
        "name": "host_mass_step",
        "type": "parameter",
        "parameter": "gamma",
        "sigma": 0.01,
        "doc": "Uncertainty in the host-mass step size",
    },
]


#: keys each systematic type understands, next to the common ones (name, type, enabled, doc, scale)
SYSTEMATIC_KEYS: Dict[str, set] = {
    "calibration": {"sigma", "per_survey", "surveys", "dmb_dzp", "dc_dzp"},
    "redshift": {"sigma"},
    "mwebv": {"fraction", "R_B"},
    "biascor": {"fraction"},
    "parameter": {"parameter", "sigma"},
    "column": {"column", "shifted_mu_column"},
    "matrix": {"file"},
    "eta_derivatives": {"file", "key"},
    "alpha_beta_blocks": {"files"},
}
_COMMON_KEYS = {"name", "type", "enabled", "doc", "scale"}
_PARAMETERS = ("alpha", "beta", "gamma", "mass_step", "M")


def _numbers_from_text(cfg: "Config") -> None:
    """YAML reads 4e-5 (no decimal point) as text: turn such values of free-form settings into numbers."""

    def conv(v):
        try:
            return float(v) if isinstance(v, str) else v
        except ValueError:
            return v

    s = cfg.standardization
    s.sigma_int = {k: conv(v) for k, v in s.sigma_int.items()} if isinstance(s.sigma_int, dict) else conv(s.sigma_int)
    for d in cfg.systematics or []:
        if isinstance(d, dict):
            for k in ("sigma", "fraction", "scale", "dmb_dzp", "dc_dzp", "R_B"):
                if k in d:
                    d[k] = conv(d[k])
            if isinstance(d.get("surveys"), dict):
                d["surveys"] = {k: conv(v) for k, v in d["surveys"].items()}


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _problems(cfg: "Config") -> List[str]:
    out: List[str] = []

    def need(ok: bool, where: str, what: str, value: Any) -> None:
        if not ok:
            out.append(f"{where} = {value!r}: {what}")

    def at_least(section: str, names: str, low: float, strict: bool = False) -> None:
        for n in names.split():
            v = getattr(getattr(cfg, section), n)
            need(
                _number(v) and (v > low if strict else v >= low),
                f"{section}.{n}",
                f"must be a number {'above' if strict else 'of at least'} {low:g}",
                v,
            )

    def interval(section: str, name: str) -> None:
        v = getattr(getattr(cfg, section), name)
        ok = isinstance(v, (list, tuple)) and len(v) == 2 and all(map(_number, v)) and v[0] < v[1]
        need(ok, f"{section}.{name}", "must be two increasing numbers [low, high]", v)

    s, u, c, lc, f = cfg.standardization, cfg.uncertainties, cfg.cuts, cfg.lightcurve, cfg.fit
    for n in ("alpha", "beta", "M", "gamma", "mass_step", "mb_x0_offset"):
        need(_number(getattr(s, n)), f"standardization.{n}", "must be a number", getattr(s, n))
    at_least("standardization", "alpha_err beta_err mass_tau", 0)
    if isinstance(s.sigma_int, str):
        need(
            s.sigma_int.strip().lower() == "fit",
            "standardization.sigma_int",
            "must be a number, 'fit' or one number per survey",
            s.sigma_int,
        )
    else:
        for k, v in s.sigma_int.items() if isinstance(s.sigma_int, dict) else [("", s.sigma_int)]:
            need(
                _number(v) and v >= 0,
                "standardization.sigma_int" + (f".{k}" if k else ""),
                "must be a number of at least 0",
                v,
            )
    interval("standardization", "sigma_int_bounds")
    if not any("sigma_int_bounds" in x for x in out):
        need(s.sigma_int_bounds[0] >= 0, "standardization.sigma_int_bounds", "must not be negative", s.sigma_int_bounds)

    at_least("uncertainties", "sigma_vpec_kms lensing_coeff floor", 0)
    need(
        isinstance(u.zerr_includes_vpec, bool) or u.zerr_includes_vpec == "auto",
        "uncertainties.zerr_includes_vpec",
        "must be auto, true or false",
        u.zerr_includes_vpec,
    )
    at_least("fiducial", "H0", 0, strict=True)
    need(
        _number(cfg.fiducial.Om0) and 0 < cfg.fiducial.Om0 <= 1,
        "fiducial.Om0",
        "must be between 0 and 1",
        cfg.fiducial.Om0,
    )
    at_least("duplicates", "match_radius_arcsec max_dz max_dz_same_name max_dt_days", 0)

    at_least("cuts", "x1_abs_max x1_err_max t0_err_max", 0, strict=True)
    for lo, hi in (("c_min", "c_max"), ("z_min", "z_max")):
        a, b = getattr(c, lo), getattr(c, hi)
        need(_number(a) and _number(b) and a < b, f"cuts.{lo}, cuts.{hi}", "the first must be below the second", (a, b))

    need(lc.method in ("salt", "direct"), "lightcurve.method", "expected salt or direct", lc.method)
    for n in ("x1_bounds", "c_bounds", "phase_range", "rest_wave_range", "direct_wave_range"):
        interval("lightcurve", n)
    at_least("lightcurve", "min_points min_bands", 1)
    at_least("lightcurve", "n_jobs direct_av_scale direct_model_err direct_z_max", 0)
    at_least("lightcurve", "r_v direct_host_rv", 0, strict=True)

    need(
        isinstance(f.fit_alpha_beta, bool) or f.fit_alpha_beta == "auto",
        "fit.fit_alpha_beta",
        "must be auto, true or false",
        f.fit_alpha_beta,
    )
    at_least("fit", "min_sn", 1)
    need(cfg.prefer_level in ("auto", "B", "C"), "prefer_level", "must be auto, B or C", cfg.prefer_level)

    for par in ("alpha", "beta"):
        if (
            _number(getattr(s, par + "_err"))
            and getattr(s, par + "_err") > 0
            and any(
                isinstance(d, dict)
                and d.get("type") == "parameter"
                and d.get("parameter") == par
                and d.get("enabled", True)
                for d in cfg.systematics or []
            )
        ):
            out.append(
                f"standardization.{par}_err and a systematic for {par} are both given: the error would be counted twice"
            )
    for i, d in enumerate(cfg.systematics or []):
        where = f"systematics[{i + 1}]"
        if not isinstance(d, dict):
            out.append(f"{where}: expected a mapping such as {{name: ..., type: ...}}, got {d!r}")
            continue
        where += f" ({d.get('name', d.get('type', 'no name'))})"
        kind = d.get("type")
        if kind not in SYSTEMATIC_KEYS:
            out.append(f"{where}: unknown type {kind!r}; known types: {', '.join(SYSTEMATIC_KEYS)}")
            continue
        extra = set(d) - _COMMON_KEYS - SYSTEMATIC_KEYS[kind]
        if extra:
            out.append(
                f"{where}: unknown key(s) {sorted(extra)}; allowed for {kind}: "
                f"{sorted(SYSTEMATIC_KEYS[kind] | _COMMON_KEYS)}"
            )
        for k in ("sigma", "fraction", "scale"):
            if k in d:
                need(_number(d[k]) and d[k] >= 0, f"{where}.{k}", "must be a number of at least 0", d[k])
        for k in ("dmb_dzp", "dc_dzp", "R_B"):
            if k in d:
                need(_number(d[k]), f"{where}.{k}", "must be a number", d[k])
        for k, v in (d.get("surveys") or {}).items():
            need(_number(v) and v >= 0, f"{where}.surveys.{k}", "must be a number of at least 0", v)
        if kind == "parameter":
            need(
                d.get("parameter") in _PARAMETERS,
                f"{where}.parameter",
                f"must be one of {', '.join(_PARAMETERS)}",
                d.get("parameter"),
            )
        if kind == "column" and not (d.get("column") or d.get("shifted_mu_column")):
            out.append(f"{where}: needs 'column' or 'shifted_mu_column'")
        if kind in ("matrix", "eta_derivatives") and not d.get("file"):
            out.append(f"{where}: needs 'file'")
    return out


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
