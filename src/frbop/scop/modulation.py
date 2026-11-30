"""Time-resolved scintillation modulation index."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from frbop.scop.models import lorentzian
from frbop.scop.power import correct_spectrum_powerlaw


def _acf_1d(x):
    """Unbiased autocovariance of 1D array x (zero-lag and positive lags)."""
    n = len(x)
    xc = x - np.nanmean(x)
    xc[~np.isfinite(xc)] = 0.0
    result = np.correlate(xc, xc, mode="full")[n - 1 :]
    counts = np.arange(n, 0, -1)
    return result / counts


def _weighted_linear_fit(x, y, yerr):
    """Weighted least-squares line y = a + b*x with weights w = 1/yerr**2.

    Returns (a, a_err, b, b_err, chi2_red, r) or None when the fit is not
    possible.  chi2_red is the reduced chi-square (per degree of freedom,
    N - 2) and r is Pearson's correlation coefficient between x and y.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    if np.count_nonzero(finite) < 2:
        return None
    w = 1.0 / yerr[finite] ** 2
    xf, yf = x[finite], y[finite]
    X = np.column_stack([np.ones_like(xf), xf])
    WX = X * w[:, None]
    A = X.T @ WX
    try:
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(cov)):
        return None
    a, b = cov @ (WX.T @ yf)

    yfit = a + b * xf
    chi2 = float(np.sum(w * (yf - yfit) ** 2))
    dof = max(int(finite.sum()) - 2, 1)
    chi2_red = chi2 / dof
    if xf.std() > 0 and yf.std() > 0:
        r = float(np.corrcoef(xf, yf)[0, 1])
    else:
        r = np.nan
    return a, float(np.sqrt(cov[0, 0])), b, float(np.sqrt(cov[1, 1])), chi2_red, r


def compute_modulation_index(ds_onpulse, off_pulse, freq, i_sigma=3.0, nbins=None,
                             min_snr=1.0, raw_acf=False, freq_mask=None,
                             max_lag_mhz=None, max_err=None):
    """Compute time-resolved modulation index from ACF Lorentzian fits per time bin.

    Each time bin applies the same processing as the full-band measurement: the mean
    spectrum is power-law corrected to the fractional residual (S - S̄)/S̄ via
    correct_spectrum_powerlaw, its ACF computed, and a 1-component Lorentzian
    A(Δν) = C + A/(1 + (Δν/d)²) fitted. The modulation index for that bin is then
    m = √A (dimensionless, since the spectrum is already normalised). With
    raw_acf=True the raw spectrum is used and m = √A/⟨I⟩.

    Parameters
    ----------
    ds_onpulse : ndarray, shape (nfreq, ntime)
        Baseline-subtracted on-pulse dynamic spectrum.
    off_pulse : ndarray, shape (nfreq, n_off)
        Baseline-subtracted off-pulse data for noise estimation.
    freq : ndarray, shape (nfreq,)
        Channel frequencies in MHz.
    i_sigma : float
        Number of off-pulse standard deviations for the I threshold.
    nbins : int or None
        If set, average the time axis into nbins before computing.
    min_snr : float
        Minimum per-channel SNR for the power-law correction (matches --threshold-sigma).
    raw_acf : bool
        Skip the power-law residual correction and use the raw spectrum (matches --raw-acf).
    freq_mask : ndarray of bool or None
        Channel mask applied to the ACF fit, matching --fmin/--fmax (default: all channels).
    max_lag_mhz : float or None
        Maximum ACF lag of the per-bin Lorentzian fit (matches --fit-max-lag). Default:
        min(20 MHz, 15% of the fitted bandwidth).
    max_err : float or None
        Discard bins whose modulation-index error is >= max_err or whose m >= 1 (failed
        fits in low-S/N bins). They are set to NaN and excluded from the mean and slope.

    Returns
    -------
    dict with keys: i_profile, mod_index, mod_err, weighted_mean,
                    weighted_mean_err, mask, i_cut, t_centers
    """
    nfreq = ds_onpulse.shape[0]
    if freq_mask is None:
        freq_mask = np.ones(nfreq, dtype=bool)
    freq_fit = np.asarray(freq, dtype=float)[freq_mask]
    df = float(np.abs(freq_fit[1] - freq_fit[0])) if freq_fit.size > 1 else 1.0
    total_bw = float(np.abs(freq_fit[-1] - freq_fit[0]))
    if max_lag_mhz is None:
        max_lag_mhz = min(20.0, 0.15 * total_bw)

    # I threshold from off-pulse noise
    i_off_std = np.nanstd(off_pulse) if off_pulse is not None and off_pulse.size > 0 else 1.0
    i_cut = i_sigma * i_off_std / np.sqrt(nfreq)
    off_pulse_rms = np.nanstd(off_pulse, axis=1) \
        if off_pulse is not None and off_pulse.size > 0 else None

    # Time binning
    ntime = ds_onpulse.shape[1]
    t_centers = None
    if nbins is not None and nbins > 1:
        bin_edges = np.linspace(0, ntime, nbins + 1).astype(int)
    else:
        nbins = ntime
        bin_edges = np.arange(ntime + 1)

    i_prof = np.zeros(nbins)
    mod_idx = np.full(nbins, np.nan)
    mod_err = np.full(nbins, np.nan)
    dnu_d = np.full(nbins, np.nan)
    dnu_d_err = np.full(nbins, np.nan)
    t_centers = np.zeros(nbins)

    for k in range(nbins):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        t_centers[k] = 0.5 * (lo + hi - 1)
        spectrum = np.nanmean(ds_onpulse[:, lo:hi], axis=1)
        i_prof[k] = np.nanmean(spectrum)

        # Skip bins below the I threshold
        if i_prof[k] < i_cut or not np.isfinite(i_prof[k]):
            continue

        # Identical processing to the full-band path, applied per time bin:
        # power-law residual correction (unless raw_acf) before the ACF fit
        try:
            if raw_acf:
                fit_spectrum = spectrum[freq_mask]
            else:
                corrected, _, _, _, _ = correct_spectrum_powerlaw(
                    freq, spectrum, off_pulse_rms, min_snr=min_snr)
                fit_spectrum = corrected[freq_mask]

            # ACF and Lorentzian fit
            acf = _acf_1d(fit_spectrum)
            lags = np.arange(len(acf)) * df
            fit_ok = (lags > 0) & (lags < max_lag_mhz) & np.isfinite(acf)
            lag_fit = lags[fit_ok]
            acf_fit = acf[fit_ok]
            if lag_fit.size < 5:
                continue

            d_guess = max_lag_mhz / 4.0
            A_guess = float(acf[0]) if np.isfinite(acf[0]) else 0.1
            C_guess = float(np.nanmedian(acf_fit[-min(5, len(acf_fit)):]))
            popt, pcov = curve_fit(
                lorentzian, lag_fit, acf_fit, p0=[d_guess, A_guess, C_guess],
                bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]),
                maxfev=2000,
            )
            A_val = float(popt[1])
            d_val = float(popt[0])
            if A_val <= 0 or d_val <= 0:
                continue
            m_val = np.sqrt(A_val)
            if raw_acf:
                m_val /= i_prof[k]
            mod_idx[k] = m_val
            dnu_d[k] = d_val
            if pcov is not None and np.isfinite(pcov[1, 1]):
                mod_err[k] = np.sqrt(max(0.0, pcov[1, 1])) / (2.0 * mod_idx[k])
            if pcov is not None and np.isfinite(pcov[0, 0]):
                dnu_d_err[k] = np.sqrt(max(0.0, pcov[0, 0]))
        except Exception:
            continue

    if max_err is not None:
        bad = ~(np.isfinite(mod_err) & (mod_err < max_err) & (mod_idx < 1.0))
        mod_idx[bad] = np.nan
        mod_err[bad] = np.nan
        dnu_d[bad] = np.nan
        dnu_d_err[bad] = np.nan

    mask = i_prof >= i_cut

    # Weighted mean over masked bins
    good = mask & np.isfinite(mod_idx) & (mod_err > 0)
    wmean = np.nan
    wmean_err = np.nan
    if np.any(good):
        w = 1.0 / mod_err[good] ** 2
        wsum = np.nansum(w)
        if wsum > 0:
            wmean = np.nansum(mod_idx[good] * w) / wsum
            wmean_err = 1.0 / np.sqrt(wsum)

    # Weighted linear fit over the same good bins (t_centers in sample units)
    fit = _weighted_linear_fit(t_centers[good], mod_idx[good], mod_err[good]) if np.any(good) else None

    return {
        "i_profile": i_prof,
        "mod_index": mod_idx,
        "mod_err": mod_err,
        "dnu_d": dnu_d,
        "dnu_d_err": dnu_d_err,
        "weighted_mean": wmean,
        "weighted_mean_err": wmean_err,
        "fit_ok": fit is not None,
        "fit_intercept": fit[0] if fit is not None else np.nan,
        "fit_intercept_err": fit[1] if fit is not None else np.nan,
        "fit_slope": fit[2] if fit is not None else np.nan,
        "fit_slope_err": fit[3] if fit is not None else np.nan,
        "fit_chi2_red": fit[4] if fit is not None else np.nan,
        "fit_r": fit[5] if fit is not None else np.nan,
        "mask": mask,
        "i_cut": i_cut,
        "t_centers": t_centers,
    }
