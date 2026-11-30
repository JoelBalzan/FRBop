"""Scattering-index estimation utilities."""

import numpy as np
from scipy.optimize import curve_fit

from frbop.scop.models import scattered_gaussian


def fit_scattering_index_from_frequencies(
    ds,
    freq,
    time,
    onpulse_mask,
    ref_freq=None,
    band_regions=None,
    return_details=False,
):
    """Fit the scattering index by fitting tau at each frequency or frequency band.

    Parameters
    ----------
    ds : ndarray, shape (nfreq, ntime)
        Dynamic spectrum (on-pulse only).
    freq : ndarray, shape (nfreq,)
        Frequency axis.
    time : ndarray, shape (ntime,)
        Time axis.
    onpulse_mask : ndarray, shape (ntime,), bool
        Mask for on-pulse region.
    ref_freq : float, optional
        Reference frequency. Defaults to min frequency.
    band_regions : list of (int, int), optional
        List of (start, stop) index pairs defining frequency bands.
        When provided, profiles within each band are averaged before fitting.
        When None (default), each frequency channel is fitted independently.

    Returns (fitted_index, tau_at_ref, index_err, n_freq_fitted) or
    (None, None, None, 0) if the fit fails.
    """
    nfreq, ntime_burst = ds.shape
    t_burst = time[onpulse_mask]
    tau_values = []
    tau_err_values = []
    freq_values = []

    dt_ms = float(np.abs(time[1] - time[0])) if time.size > 1 else 1e-3
    burst_duration = float(t_burst[-1] - t_burst[0])

    if band_regions is not None:
        iterations = [(np.nanmean(ds[s:e, :], axis=0), float(np.nanmean(freq[s:e])))
                      for s, e in band_regions if e > s]
    else:
        iterations = [(ds[i, :], float(freq[i])) for i in range(nfreq)]

    fit_details = None
    if return_details:
        fit_details = {'freq': [], 'tau': [], 'tau_err': [], 'profile': [], 'popt': []}

    for profile, freq_val in iterations:
        if profile.size < 5:
            continue

        prof_max_idx = int(np.argmax(profile))
        mu0 = float(t_burst[prof_max_idx])
        p_low = np.percentile(profile, 5)
        p_high = np.percentile(profile, 95)
        amp0 = max(1e-6, float(p_high - p_low))
        offset0 = float(p_low)
        width_guess = max(
            float(np.abs(t_burst[-1] - t_burst[0])) / 20.0, dt_ms
        )
        sigma0 = width_guess
        tau0 = width_guess

        # Bounds: [amp, mu, sigma, tau, offset]
        lower = [0.0, float(t_burst[0]), dt_ms * 0.5, dt_ms * 0.5, -np.inf]
        upper = [np.inf, float(t_burst[-1]), burst_duration * 0.5, burst_duration * 0.5, np.inf]

        try:
            popt, pcov = curve_fit(
                scattered_gaussian,
                t_burst,
                profile,
                p0=[amp0, mu0, sigma0, tau0, offset0],
                bounds=(lower, upper),
                maxfev=5000,
            )
            tau_fit = float(popt[3])
            tau_err = float(np.sqrt(np.diag(pcov))[3]) if np.isfinite(pcov).all() else np.nan
            if tau_fit > 0:
                tau_values.append(tau_fit)
                tau_err_values.append(tau_err)
                freq_values.append(freq_val)
                if return_details and fit_details is not None:
                    fit_details['freq'].append(freq_val)
                    fit_details['tau'].append(tau_fit)
                    fit_details['tau_err'].append(tau_err)
                    fit_details['profile'].append(profile.copy())
                    fit_details['popt'].append(popt.copy())
        except Exception:
            continue

    if len(tau_values) < 3:
        print("Warning: could not fit tau at enough frequencies to estimate index")
        if return_details:
            return None, None, None, 0, None
        return None, None, None, 0

    if ref_freq is None:
        ref_freq = float(np.nanmin(freq_values))

    tau_values = np.array(tau_values)
    freq_values = np.array(freq_values)

    # Compute geometric mean frequency for stable evaluation
    freq_geom_mean = float(np.exp(np.mean(np.log(freq_values))))

    # Power law tau = tau_0 nu^alpha is a straight line in log-log space, so a weighted linear
    # least-squares fit gives the exact best fit and its covariance (uncertainties taken as absolute).
    # This replaces an unseeded emcee run whose "best" sample, and so alpha, changed run to run.
    log_freq = np.log(freq_values)
    log_tau = np.log(tau_values)

    # sigma(log tau) ~ sigma_tau / tau; 0.2 where a channel's tau error is unusable
    tau_err_values = np.array(tau_err_values)
    log_err = np.where(
        np.isfinite(tau_err_values) & (tau_err_values > 0) & (tau_values > 0),
        tau_err_values / tau_values,
        0.2,
    )

    w = 1.0 / log_err ** 2
    design = np.column_stack([log_freq, np.ones_like(log_freq)])
    try:
        cov = np.linalg.inv(design.T @ (design * w[:, None]))
    except np.linalg.LinAlgError:
        print("Warning: scattering-index fit is singular (all bands at one frequency?)")
        if return_details:
            return None, None, None, 0, None
        return None, None, None, 0
    alpha_fitted, intercept_fitted = cov @ (design.T @ (w * log_tau))
    alpha_err = float(np.sqrt(cov[0, 0]))

    if alpha_fitted > 0:
        print(
            f"Warning: fitted alpha = {alpha_fitted:.3f} is positive (unphysical). "
            "Scattering index should be negative."
        )

    # Evaluate at the geometric-mean frequency (best constrained), then scale to ref_freq
    log_tau_at_geom_mean = alpha_fitted * np.log(freq_geom_mean) + intercept_fitted
    tau_at_geom_mean = np.exp(np.clip(log_tau_at_geom_mean, -700, 700))
    tau_at_ref = tau_at_geom_mean * (ref_freq / freq_geom_mean) ** alpha_fitted

    if return_details:
        return float(alpha_fitted), float(tau_at_ref), alpha_err, len(tau_values), fit_details
    return float(alpha_fitted), float(tau_at_ref), alpha_err, len(tau_values)
