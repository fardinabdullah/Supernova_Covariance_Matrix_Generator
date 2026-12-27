"""Direct distance method: distances straight from the light curves with MLCS2k2 (Jha, Riess & Kirshner 2007).

SALT needs two steps: the fit gives m_B, x1, c, and alpha, beta turn them into a distance.  MLCS2k2 is
trained on supernovae of known relative distance, so its fit has the distance modulus mu itself as a free
parameter and needs no alpha, beta.  Per supernova, four numbers are fitted:

    mu      distance modulus (the overall brightness)
    Delta   light-curve shape: > 0 fades fast and is faint, < 0 fades slowly and is bright
    A_V     dimming by dust in the host galaxy [mag], with prior p(A_V) ~ exp(-A_V / tau), A_V >= 0
    t0      time of peak brightness

The brightness enters linearly, so mu is solved exactly at every point of a (t0, Delta, A_V) grid; the
grid is then summed with the weights exp(-chi2/2) * prior.  This gives the mean of mu, Delta, A_V and
their 3 x 3 covariance.  It is a plain sum: no MCMC, no random numbers, the same answer every time.

The zero point of MLCS2k2 distances is a convention: only their differences carry information.
They therefore cannot be mixed with distances from another method.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np

from .config import LightCurveFit
from .readers import LightCurve

SOURCE = "mlcs2k2"
DELTA_COL, AV_COL = "mlcs_delta", "mlcs_av"
K = 0.4 * np.log(10.0)
AV_NODES = np.arange(-1.0, 4.0001, 0.1)  # table nodes; log flux is almost linear in A_V between them
_cache: Dict[str, object] = {}


def source():
    """The MLCS2k2 model (sncosmo downloads it once, 95 MB, then keeps it)."""
    if SOURCE not in _cache:
        from .lightcurve import _require_sncosmo

        try:
            _cache[SOURCE] = _require_sncosmo().get_source(SOURCE)
        except Exception as e:  # no internet, or a download that was cut off
            from sncosmo.builtins import get_cache_dir

            raise RuntimeError(
                "cannot load the MLCS2k2 model (downloaded once, 95 MB). Check the internet connection and "
                f"try again; if a broken file is left in {get_cache_dir()}, in sncosmo/models/mlcs2k2, "
                f"delete it first. ({type(e).__name__}: {e})"
            ) from e
    return _cache[SOURCE]


def make_model(cfg: LightCurveFit):
    """The same model as a sncosmo.Model, with dust in the host galaxy and in the Milky Way."""
    from .lightcurve import _require_sncosmo

    sncosmo = _require_sncosmo()
    m = sncosmo.Model(
        source=source(),
        effects=[sncosmo.CCM89Dust(), sncosmo.CCM89Dust()],
        effect_names=["host", "mw"],
        effect_frames=["rest", "obs"],
    )
    m.set(hostr_v=cfg.direct_host_rv, mwr_v=cfg.r_v)
    return m


def _dust_curve(wave: np.ndarray, r_v: float) -> np.ndarray:
    """A(wave) / A_V of the CCM89 law."""
    from .lightcurve import _require_sncosmo

    d = _require_sncosmo().CCM89Dust()
    d.set(ebv=1.0 / r_v, r_v=r_v)  # A_V = 1
    return -2.5 * np.log10(d.propagate(np.asarray(wave, float), np.ones((1, len(wave))))[0])


def _wave_eff(band: str) -> float:
    from .lightcurve import _require_sncosmo

    return float(_require_sncosmo().get_bandpass(band).wave_eff)


class _BandTables:
    """ln(flux) of the model in each band for mu = 0, on the nodes (Delta, phase, A_V)."""

    def __init__(self, bands: List[Tuple[str, str]], zhel: float, mwebv: float, cfg: LightCurveFit):
        from .lightcurve import _require_sncosmo

        sncosmo = _require_sncosmo()
        grid, values = source()._3d_model_flux.grid, source()._3d_model_flux.values
        self.delta, self.phase, wave = (np.asarray(g, float) for g in grid)
        self.zhel, self.tables = zhel, {}
        for band, zpsys in bands:
            b = sncosmo.get_bandpass(band)
            n = max(int(np.ceil((b.maxwave() - b.minwave()) / 5.0)), 2)
            dw = (b.maxwave() - b.minwave()) / n
            w = b.minwave() + (np.arange(n) + 0.5) * dw  # observer frame
            rest = w / (1 + zhel)
            weight = b(w) * w * dw / sncosmo.constants.HC_ERG_AA / (1 + zhel)
            if cfg.mw_dust and mwebv:
                weight = weight * 10 ** (-0.4 * mwebv * cfg.r_v * _dust_curve(w, cfg.r_v))
            weight = weight / sncosmo.get_magsystem(zpsys).zpbandflux(b)
            dust = 10 ** (-0.4 * np.outer(_dust_curve(rest, cfg.direct_host_rv), AV_NODES))  # (wave, A_V)
            i = np.clip(np.searchsorted(wave, rest) - 1, 0, len(wave) - 2)
            f = (rest - wave[i]) / (wave[i + 1] - wave[i])
            lo, hi = i.min(), i.max() + 2
            W = np.where((rest >= wave[0]) & (rest <= wave[-1]), weight, 0.0)[:, None] * dust
            onto = np.zeros((hi - lo, len(AV_NODES)))  # the same integral as weights on the model's own wavelengths
            np.add.at(onto, i - lo, W * (1 - f)[:, None])
            np.add.at(onto, i + 1 - lo, W * f[:, None])
            flux = values[:, :, lo:hi].astype(float) @ onto  # (Delta, phase, A_V)
            self.tables[(band, zpsys)] = np.clip(flux, 0.0, None)

    def flux(self, key, time, zp, t0, delta, av) -> np.ndarray:
        """Model flux (t0, observation, Delta, A_V) for mu = 0 on the zero points ``zp``."""
        T = self.tables[key]

        def lin(nodes, x):
            i = np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2)
            return i, (x - nodes[i]) / (nodes[i + 1] - nodes[i])

        j, g = lin(self.delta, delta)
        D = T[j] * (1 - g)[:, None, None] + T[j + 1] * g[:, None, None]
        k, h = lin(AV_NODES, av)
        with np.errstate(divide="ignore", invalid="ignore"):  # log-linear in A_V, exact zeros kept
            A = np.where(
                D[:, :, k] > 0,
                np.exp(
                    np.log(np.maximum(D[:, :, k], 1e-300)) * (1 - h) + np.log(np.maximum(D[:, :, k + 1], 1e-300)) * h
                ),
                0.0,
            )
        ph = (time[None, :] - np.asarray(t0)[:, None]) / (1 + self.zhel)
        early = ph < self.phase[0]
        i, f = lin(self.phase, np.clip(ph, self.phase[0], self.phase[-1]))
        out = A[:, i, :] * (1 - f)[None, :, :, None] + A[:, i + 1, :] * f[None, :, :, None]
        out = np.where(early[None, :, :, None], 0.0, out)  # before the model starts: not yet exploded
        return np.moveaxis(out, 0, 2) * (10 ** (0.4 * zp))[None, :, None, None]


def _posterior(tab, groups, flux, err, zp, time, axes, tau):
    """Weights and the conditional mu (mean, variance) on the grid ``axes`` = (t0, Delta, A_V)."""
    t0, dl, av = axes
    shape = (len(t0), len(dl), len(av))
    Sff, Sfd = np.zeros(shape), np.zeros(shape)
    for key, sel in groups:
        m = tab.flux(key, time[sel], zp[sel], t0, dl, av)
        iv = 1.0 / err[sel] ** 2
        Sff += np.einsum("tnda,tnda,n->tda", m, m, iv, optimize=True)
        Sfd += np.einsum("tnda,n->tda", m, flux[sel] * iv, optimize=True)
    ok = (Sff > 0) & (Sfd > 0)
    amp = np.where(ok, Sfd / np.where(Sff > 0, Sff, 1), 1e-300)
    chi2 = np.sum((flux / err) ** 2) - np.where(ok, Sfd**2 / np.where(Sff > 0, Sff, 1), 0.0)
    mu = -2.5 * np.log10(amp)
    s_mu = np.where(ok, 1.0 / (K * amp * np.sqrt(np.where(Sff > 0, Sff, 1))), np.inf)
    # flat prior in mu: integrating exp(-chi2/2) over mu leaves the factor s_mu
    lnw = np.where(ok, -0.5 * chi2 + np.log(np.where(ok, s_mu, 1.0)), -np.inf)
    if tau > 0:
        lnw = np.where(av[None, None, :] >= 0, lnw - av / tau, -np.inf)
    w = np.exp(lnw - lnw.max())
    if tau > 0 and av[0] == 0.0:
        w[:, :, 0] *= 0.5  # trapezoid rule at the hard edge A_V = 0
    for ax in (1, 2):  # half weight at the last grid point as well
        idx = [slice(None)] * 3
        idx[ax] = -1
        w[tuple(idx)] *= 0.5
    return w / w.sum(), mu, np.where(ok, s_mu, 0.0), chi2


def _moments(w, mu, s_mu, axes):
    """Mean and covariance of (mu, Delta, A_V, t0)."""
    t0, dl, av = np.meshgrid(*axes, indexing="ij")
    q = np.stack([x.ravel() for x in (np.where(w > 0, mu, 0.0), dl, av, t0)])
    p = w.ravel()
    mean = q @ p
    d = q - mean[:, None]
    C = (d * p) @ d.T
    C[0, 0] += float(np.sum(p * s_mu.ravel() ** 2))
    return mean, C


def _solve(tab, groups, flux, err, zp, time, axes, limits, tau, size=(13, 21, 21), max_iter=12):
    """Zoom the grid onto the solution until it resolves it, then return its moments and last grid."""
    order = (3, 1, 2)  # position of t0, Delta, A_V in the moments
    for _ in range(max_iter):
        w, mu, s, chi2 = _posterior(tab, groups, flux, err, zp, time, axes, tau)
        mean, C = _moments(w, mu, s, axes)
        new, done = [], True
        for ax, k, (lo, hi), n in zip(axes, order, limits, size, strict=True):
            step, sd = ax[1] - ax[0], float(np.sqrt(max(C[k, k], 0.0)))
            edge = 4.5 * max(sd, 0.35 * step)
            a, b = max(lo, mean[k] - edge), min(hi, mean[k] + edge)
            # resolved: more than one point per sigma (enough for sums over a smooth peak), and the grid reaches beyond 4 sigma or a limit
            fine = (
                step <= 0.85 * sd
                and ax[0] <= max(lo, mean[k] - 3.8 * sd) + 1e-9
                and ax[-1] >= min(hi, mean[k] + 3.8 * sd) - 1e-9
            )
            done &= fine
            new.append(np.linspace(a, max(b, a + 1e-4), n))
        if done:
            break
        axes = new
    return mean, C, axes, float(chi2.min()), mu.ravel()[int(np.argmin(chi2))], done


def fit_one_direct(lc: LightCurve, cfg: LightCurveFit) -> Dict:
    """Distance of one supernova.  Returns a flat dict: a distance row (z, mu, mu_err) + diagnostics."""
    from scipy import stats

    from .lightcurve import prepare

    row, d, zhel = prepare(lc, cfg, make_model(cfg), cfg.direct_wave_range)
    if d is None:
        return row
    mwebv = float(lc.meta.get("mwebv", 0.0) or 0.0) if cfg.mw_dust else 0.0
    keys = sorted(set(zip(d["band"], d["zpsys"], strict=True)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = _BandTables(keys, zhel, mwebv, cfg)

    def arrays(d):
        k = list(zip(d["band"], d["zpsys"], strict=True))
        groups = [(key, np.array([i for i, x in enumerate(k) if x == key])) for key in keys if key in k]
        return groups, *(d[c].to_numpy(float) for c in ("flux", "fluxerr", "zp", "time"))

    tau = float(cfg.direct_av_scale)
    av_lim = (0.0, AV_NODES[-1]) if tau > 0 else (AV_NODES[0], AV_NODES[-1])
    dl_lim = (float(tab.delta[0]), float(tab.delta[-1]))

    # 1. coarse search on all points.  The errors are widened so that one point cannot hide the solution.
    groups, flux, err, zp, time = arrays(d)
    guess = float(lc.meta.get("t0_guess", time[int(np.argmax(flux / err))]))
    wide = np.hypot(err, 0.05 * np.max(np.abs(flux)))
    coarse = (guess + np.arange(-30, 30.1, 1.5), np.linspace(*dl_lim, 12), np.linspace(av_lim[0], 3.0, 13))
    w, *_ = _posterior(tab, groups, flux, wide, zp, time, coarse, tau)
    t_best = float(coarse[0][np.unravel_index(int(np.argmax(w)), w.shape)[0]])
    # 2. points inside the phase window
    lo, hi = max(cfg.phase_range[0], tab.phase[0]), min(cfg.phase_range[1], tab.phase[-1])
    for step in (1.5, 0.3):
        ph = (d["time"] - t_best) / (1 + zhel)
        sub = d[(ph >= lo) & (ph <= hi)]
        if len(sub) < cfg.min_points or sub["band"].nunique() < cfg.min_bands:
            row["message"] += (
                f"too few points/bands between day {lo:g} and {hi:g} ({len(sub)} pts, {sub['band'].nunique()} bands)"
            )
            return row
        groups, flux, err, zp, time = arrays(sub)
        t_lim = (t_best - 8.0, t_best + 8.0)
        axes = (t_best + step * np.arange(-6, 7), np.linspace(*dl_lim, 25), np.linspace(av_lim[0], 3.0, 25))
        mean, C, axes, _, _, _ = _solve(tab, groups, flux, err, zp, time, axes, (t_lim, dl_lim, av_lim), tau)
        t_best = float(mean[3])

    # 3. add the model's own error (a fraction of the fitted flux) and repeat.  Measured on the 185 CfA3 light
    #    curves: about 0.05 mag at 4000-7000 A from day -7 to 30, and twice that outside
    centre = {key: _wave_eff(key[0]) / (1 + zhel) for key, _ in groups}
    m_err = np.zeros(len(flux))
    for key, sel in groups:
        ph = (time[sel] - t_best) / (1 + zhel)
        good = (ph >= -7) & (ph <= 30) & (4000 <= centre[key] <= 7000)
        m_err[sel] = cfg.direct_model_err * np.where(good, 1.0, 2.0)

    def model_flux(tab, m):
        out = np.zeros(len(flux))
        for key, sel in groups:
            out[sel] = tab.flux(key, time[sel], zp[sel], [m[3]], np.array([m[1]]), np.array([m[2]]))[0, :, 0, 0]
        return out * 10 ** (-0.4 * m[0])

    for _ in range(2):
        tot = np.hypot(err, K * m_err * model_flux(tab, mean))
        mean, C, axes, chi2, _, done = _solve(tab, groups, flux, tot, zp, time, axes, (t_lim, dl_lim, av_lim), tau)
    if not done or not np.all(np.isfinite(C)) or C[0, 0] <= 0:
        row["message"] += "the fit did not converge"
        return row
    if abs(mean[3] - t_lim[0]) < 0.5 or abs(mean[3] - t_lim[1]) < 0.5:
        row["message"] += "the time of peak brightness is not determined"
        return row

    # 4. shift of mu per magnitude of Milky Way E(B-V): used by the Milky Way dust systematic
    dmu = 0.0
    if cfg.mw_dust:
        eps = 0.02
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tab2 = _BandTables(keys, zhel, mwebv + eps, cfg)
        w, mu, s, _ = _posterior(tab2, groups, flux, tot, zp, time, axes, tau)
        dmu = (_moments(w, mu, s, axes)[0][0] - mean[0]) / eps

    ndof = len(flux) - 4
    sd = np.sqrt(np.diag(C))
    row.update(
        {
            "mu": float(mean[0]),
            "mu_err": float(sd[0]),
            DELTA_COL: float(mean[1]),
            DELTA_COL + "_err": float(sd[1]),
            AV_COL: float(mean[2]),
            AV_COL + "_err": float(sd[2]),
            "cov_mu_delta": float(C[0, 1]),
            "cov_mu_av": float(C[0, 2]),
            "cov_delta_av": float(C[1, 2]),
            "t0": float(mean[3]),
            "t0_err": float(sd[3]),
            "dmu_debv": float(dmu),
            "npts": len(flux),
            "nbands": len(groups),
            "chi2": chi2,
            "ndof": ndof,
            "fitprob": float(stats.chi2.sf(chi2, ndof)) if ndof > 0 else np.nan,
            "status": "ok",
        }
    )
    row["message"] = (row["message"] or "").strip() or "ok"
    return row


def set_row(model, row: Dict) -> None:
    """Put a fitted row into a model made by :func:`make_model` (for drawing the light curve)."""
    model.set(
        z=float(row["zhel"]),
        t0=float(row["t0"]),
        amplitude=10 ** (-0.4 * float(row["mu"])),
        delta=float(row[DELTA_COL]),
        hostebv=float(row[AV_COL]) / model["hostr_v"],
    )
