"""Poincare small-circle tilt test (ordinary Faraday rotation vs a tilted rotation axis, e.g. GFR).

Ordinary Faraday rotation rotates the polarisation vector about the V axis, so the frequency spectrum
traces a small circle of constant latitude. Generalised Faraday rotation (GFR) tilts the rotation axis,
so the latitude oscillates once per turn in longitude. The test bins the time-averaged spectrum in
frequency and fits latitude(longitude) with

  (A) a constant                      -> rotation axis at the V pole;
  (B) constant + first harmonic       -> axis tilted by delta towards longitude phi0,

lat(lon) ~ lat0 + delta cos(lon - phi0) for small delta.

Each channel is derotated at ``rm`` before binning (so that there is no bandwidth depolarisation within
a bin), then each bin is rotated back by (rm + rm_applied) at its mean lambda^2, so that the longitudes
span the full Faraday rotation. ``rm_applied`` is the RM already removed from the input data (0 for a
cube that has not been derotated).

Used by ``frbop rm --time-avg --poincare-tilt [NBINS]``.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
from scipy import stats

C_LIGHT = 299792458.0


def _wls(A, y, w):
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - A @ p) ** 2))
    return p, cov, chi2


def poincare_tilt_test(freq_hz, stokes_i, stokes_q, stokes_u, stokes_v, sigma_q, sigma_u, sigma_v,
                       rm: float, n_bins: int = 50, exclude_edge_bins: int = 2,
                       rm_applied: float = 0.0, seed: int = 1) -> Optional[Dict]:
    """Bin the channel spectrum and fit the two rotation-axis models.

    Parameters
    ----------
    freq_hz, stokes_i, stokes_q, stokes_u, stokes_v : (nchan,) time-averaged channel spectra.
    sigma_q, sigma_u, sigma_v : (nchan,) 1-sigma noise of the time-averaged Q, U, V per channel.
    rm : RM [rad m^-2] used to derotate each channel before binning.
    n_bins : number of frequency bins over the good channels; ``exclude_edge_bins`` are dropped at each end.
    rm_applied : RM already removed from the input data; bins are rotated back by ``rm + rm_applied``.

    Returns a dict with the binned points and the fit results, or None if there are too few points.
    """
    f = np.asarray(freq_hz, float)
    I, Q, U = (np.asarray(a, float) for a in (stokes_i, stokes_q, stokes_u))
    V = np.asarray(stokes_v, float)
    sq, su, sv = (np.asarray(a, float) for a in (sigma_q, sigma_u, sigma_v))
    good = (np.isfinite(f) & np.isfinite(I) & np.isfinite(Q) & np.isfinite(U) & np.isfinite(V)
            & np.isfinite(sq) & np.isfinite(su) & np.isfinite(sv) & (sq > 0) & (su > 0) & (sv > 0))
    order = np.argsort(f)
    gidx = order[good[order]]
    if gidx.size < n_bins:
        n_bins = gidx.size
    l2 = (C_LIGHT / f) ** 2
    zder = (Q + 1j * U) * np.exp(-2j * rm * l2)            # channel-level derotation
    groups = np.array_split(gidx, n_bins)
    if exclude_edge_bins > 0:
        groups = groups[exclude_edge_bins:len(groups) - exclude_edge_bins]
    rows = []
    for ii in groups:
        if ii.size == 0:
            continue
        n = ii.size
        Ib, Vb = I[ii].mean(), V[ii].mean()
        zb = zder[ii].mean()
        sQ = np.sqrt(np.sum(sq[ii] ** 2)) / n
        sU = np.sqrt(np.sum(su[ii] ** 2)) / n
        sV = np.sqrt(np.sum(sv[ii] ** 2)) / n
        l2b = l2[ii].mean()
        z = zb * np.exp(2j * (rm + rm_applied) * l2b)        # rotate back at the bin's mean lambda^2
        Qr, Ur = z.real, z.imag
        L = np.hypot(Qr, Ur)
        P = np.hypot(L, Vb)
        if not (L > 0 and P > 0):
            continue
        sL = np.sqrt((Qr * sQ) ** 2 + (Ur * sU) ** 2) / L
        rows.append((f[ii].mean() / 1e6, np.degrees(np.arctan2(Ur, Qr)), np.degrees(np.arctan2(Vb, L)),
                     np.degrees(0.5 * (sQ + sU) / L),
                     np.degrees(np.sqrt((L * sV) ** 2 + (Vb * sL) ** 2) / P ** 2), P / Ib))
    if len(rows) < 5:
        print("Poincare tilt test: fewer than 5 usable bins; skipping.")
        return None
    fr, lon, lat, slon, slat, pfrac = np.array(rows).T
    ok = np.isfinite(lat) & np.isfinite(slat) & (slat > 0)
    fr, lon, lat, slon, slat, pfrac = (a[ok] for a in (fr, lon, lat, slon, slat, pfrac))
    w = 1.0 / slat ** 2
    ph = np.radians(lon)
    pA, CA, chiA = _wls(np.ones((lat.size, 1)), lat, w)
    pB, CB, chiB = _wls(np.vstack([np.ones_like(ph), np.cos(ph), np.sin(ph)]).T, lat, w)
    nb = lat.size
    dofA, dofB = nb - 1, nb - 3
    d = float(np.hypot(pB[1], pB[2]))
    J = np.array([0.0, pB[1] / d, pB[2] / d])
    smp = np.random.default_rng(seed).multivariate_normal(pB, CB, 20000)
    return dict(
        freq_mhz=fr, lon=lon, lat=lat, slon=slon, slat=slat, pfrac=pfrac, pA=pA, pB=pB,
        summary=dict(
            nbins=int(nb), rm=float(rm), rm_applied=float(rm_applied),
            lat0=float(pA[0]), lat0_err=float(np.sqrt(CA[0, 0])),
            chi2_A=chiA, dof_A=int(dofA), p_A=float(stats.chi2.sf(chiA, dofA)),
            chi2_B=chiB, dof_B=int(dofB), p_B=float(stats.chi2.sf(chiB, dofB)),
            dchi2=chiA - chiB, p_dchi2=float(stats.chi2.sf(chiA - chiB, 2)),
            tilt_deg=d, tilt_err_deg=float(np.sqrt(J @ CB @ J)),
            tilt_phi0_deg=float(np.degrees(np.arctan2(pB[2], pB[1]))),
            tilt_95_deg=float(np.percentile(np.hypot(smp[:, 1], smp[:, 2]), 95)),
            median_slat_deg=float(np.median(slat)),
        ),
    )


def print_tilt_summary(res: Dict) -> None:
    s = res["summary"]
    print("\nPoincare small-circle tilt test:")
    print(f"  {s['nbins']} frequency bins; channels derotated at RM = {s['rm']:.3f}, "
          f"bins rotated back by RM = {s['rm'] + s['rm_applied']:.3f} rad/m^2")
    print(f"  (A) axis at V pole: lat0 = {s['lat0']:.2f} ± {s['lat0_err']:.2f} deg, "
          f"chi2 = {s['chi2_A']:.1f} for {s['dof_A']} dof (p = {s['p_A']:.2g})")
    print(f"  (B) tilted axis:    tilt = {s['tilt_deg']:.2f} ± {s['tilt_err_deg']:.2f} deg towards "
          f"lon {s['tilt_phi0_deg']:.0f} deg, chi2 = {s['chi2_B']:.1f} for {s['dof_B']} dof (p = {s['p_B']:.2g})")
    print(f"  Delta chi2 = {s['dchi2']:.1f} for 2 extra parameters (p = {s['p_dchi2']:.2g}); "
          f"95% upper bound on the tilt {s['tilt_95_deg']:.2f} deg")


def plot_poincare_tilt(res: Dict, output_file: str, lat_lim=None) -> None:
    """Latitude against longitude of the binned spectrum with both models; writes a JSON summary too.

    lat_lim : optional (lo, hi) latitude limits [deg] (``--pcrop-lat``); default from the data spread.
    """
    import matplotlib.pyplot as plt
    from frbop.utils.plotting import pub_width, savefig

    lon, lat, slat, fr = res["lon"], res["lat"], res["slat"], res["freq_mhz"]
    pA, pB = res["pA"], res["pB"]
    w_ = pub_width()
    fig, ax = plt.subplots(figsize=(w_, w_ * 0.62))
    ax.errorbar(lon, lat, slat, fmt="none", ecolor="0.75", elinewidth=0.6, zorder=1)
    sc = ax.scatter(lon, lat, c=fr, cmap="plasma", s=9, zorder=2, edgecolors="none")
    edges = np.linspace(-180, 180, 13)
    wt = 1.0 / slat ** 2
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lon >= lo) & (lon < hi)
        if m.sum() < 2:
            continue
        mu = np.sum(wt[m] * lat[m]) / np.sum(wt[m])
        ax.errorbar(0.5 * (lo + hi), mu, 1.0 / np.sqrt(np.sum(wt[m])), fmt="D", color="k", ms=4,
                    capsize=0, lw=1.0, zorder=4)
    xx = np.linspace(-180, 180, 361)
    ph = np.radians(xx)
    ax.plot(xx, np.full_like(xx, pA[0]), color="0.4", ls="--", lw=1.0, zorder=3, label="Rotation about $V$")
    ax.plot(xx, pB[0] + pB[1] * np.cos(ph) + pB[2] * np.sin(ph), color="k", lw=1.2, zorder=3,
            label="Tilted axis")
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    lo_, hi_ = np.percentile(lat - slat, 1), np.percentile(lat + slat, 99)
    if lat_lim is not None:
        ax.set_ylim(float(lat_lim[0]), float(lat_lim[1]))
    else:
        ax.set_ylim(np.floor(lo_ - 1), np.ceil(hi_ + 3))
    ax.set_xlabel("Longitude [deg.]")
    ax.set_ylabel("Latitude [deg.]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    cb = fig.colorbar(sc, ax=ax, pad=0.005, fraction=0.04, aspect=30)
    cb.set_label("Frequency [MHz]")
    savefig(output_file, dpi=600, fig=fig)
    plt.close(fig)
    print(f"Poincare tilt plot saved to {output_file}")
    js = os.path.splitext(output_file)[0] + ".json"
    with open(js, "w", encoding="utf-8") as fh:
        json.dump(res["summary"], fh, indent=1)
    print(f"  Tilt-test summary saved to {js}")
