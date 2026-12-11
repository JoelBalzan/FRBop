"""Plotting helpers for scintillation workflows."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from frbop.scop.fit_utils import _decode_lorentzian_components
from frbop.scop.modulation import _weighted_linear_fit
from frbop.scop.models import (lorentzian, lorentzian_2c, lorentzian_3c,
                               scattered_gaussian)
from frbop.utils.plotting import (IBM_PALETTE, pub_figsize, pub_width, savefig,
                                  set_pub_col, set_pub_style)

PA_PROFILE_COLOR = "#009e73"


def _pa_profile_colour(n_bands: int):
    """Return the PA profile colour, offset from the IBM band palette when <=4 bands."""
    if n_bands <= 4:
        return IBM_PALETTE[n_bands % len(IBM_PALETTE)]
    return PA_PROFILE_COLOR


def _band_colours(n_bands: int):
    """Return a per-band colour list using the IBM palette for <=4 bands."""
    if n_bands <= 4:
        return [IBM_PALETTE[i % len(IBM_PALETTE)] for i in range(n_bands)]
    cmap = plt.get_cmap("tab10" if n_bands <= 10 else "viridis", n_bands)
    return [cmap(i) for i in range(n_bands)]


def _apply_publication_style() -> dict:
    set_pub_style(use_latex=True)
    return {
        "title": float(plt.rcParams.get("axes.titlesize", 11)),
        "label": float(plt.rcParams.get("axes.labelsize", 10)),
        "tick": float(plt.rcParams.get("xtick.labelsize", 10)),
        "legend": float(plt.rcParams.get("legend.fontsize", 10)),
        "line": float(plt.rcParams.get("lines.linewidth", 1.4)),
    }

def plot_spectrum_powerlaw_fit(
    freq_mhz,
    spectrum,
    mean_model,
    spectral_index: float | None = None,
    output=None,
):
    styles = _apply_publication_style()
    fig, axs = plt.subplots(2, 1, figsize=pub_figsize(height_ratio=0.8))
    freq_mhz = np.asarray(freq_mhz, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    mean_model = np.asarray(mean_model, dtype=float)

    finite = np.isfinite(freq_mhz) & np.isfinite(spectrum)
    if np.any(finite):
        axs[0].plot(freq_mhz[finite], spectrum[finite], color='0.25', lw=0.8, label='Spectrum')

    model_mask = np.isfinite(freq_mhz) & np.isfinite(mean_model)
    if np.any(model_mask):
        idx_str = "" if spectral_index is None else f" ($\\alpha_s$={float(spectral_index):.2f})"
        axs[0].plot(
            freq_mhz[model_mask],
            mean_model[model_mask],
            color='tab:orange',
            lw=1,
            ls='--',
            label=f"Power-law fit{idx_str}",
        )

    #axs[0].set_title('Spectrum power-law fit', fontsize=styles['title'])
    axs[0].set_xlabel('Frequency [MHz]', fontsize=styles['label'])
    axs[0].set_ylabel(r'S [arb.]', fontsize=styles['label'])
    axs[0].tick_params(labelsize=styles['tick'], labelleft=False)
    axs[0].grid(alpha=0.25)
    axs[0].legend(fontsize=styles['legend'])

    corrected = np.full_like(spectrum, np.nan, dtype=float)
    corr_mask = np.isfinite(mean_model) & (mean_model > 0) & np.isfinite(spectrum)
    if np.any(corr_mask):
        corrected[corr_mask] = (spectrum[corr_mask] - mean_model[corr_mask]) / mean_model[corr_mask]
        axs[1].plot(freq_mhz[corr_mask], corrected[corr_mask], color='k', lw=0.8)
    else:
        axs[1].text(0.5, 0.5, "No valid corrected spectrum", ha='center', va='center', transform=axs[1].transAxes)

    #axs[1].set_title('Corrected spectrum', fontsize=styles['title'])
    axs[1].set_xlabel('Frequency [MHz]', fontsize=styles['label'])
    axs[1].set_ylabel('Corrected '+r'S [arb.]', fontsize=styles['label'])
    axs[1].tick_params(labelsize=styles['tick'], labelleft=False)
    axs[1].grid(alpha=0.25)
    plt.tight_layout()

    if output:
        base, ext = os.path.splitext(output)
        out = base + '_spectrum_powerlaw' + (ext if ext else '.pdf')
        savefig(out, dpi=600, fig=fig)
        print(f"Saved spectrum power-law plot to {out}")
    plt.close(fig)


def plot_lorentzian_diagnostics(
    lags_plot_sym,
    acf_plot_sym,
    lags_lorentz_fit,
    acf_lorentz_fit,
    fit_models,
    lag_zoom,
    output=None,
):
    styles = _apply_publication_style()
    fig, axs = plt.subplots(2, 3, figsize=pub_figsize(1, height_ratio=1.05))
    xabs = np.abs(lags_plot_sym)

    panel_cfg = [
        ("1-Component Lorentzian", fit_models[0], lorentzian, 'tab:blue', axs[0, 0]),
        ("2-Component Lorentzian", fit_models[1], lorentzian_2c, 'tab:red', axs[0, 1]),
        ("3-Component Lorentzian", fit_models[2], lorentzian_3c, 'tab:orange', axs[0, 2]),
    ]

    comp_colors = [
        ['tab:cyan', 'tab:purple', 'tab:brown'],
        ['tab:red', 'tab:pink', 'tab:brown'],
        ['tab:orange', 'tab:pink', 'tab:brown'],
    ]

    for i, (title, (name, result, _), model_fn, sum_color, ax) in enumerate(panel_cfg):
        ax.plot(lags_plot_sym, acf_plot_sym, color='k', lw=1.3, label='ACF data')
        if "popt" in result:
            n_comp = i + 1
            components, A, C = _decode_lorentzian_components(n_comp, result["popt"])
            sum_curve = model_fn(xabs, *result["popt"])
            ax.plot(lags_plot_sym, sum_curve, lw=1.6, color=sum_color, label=f'{n_comp}c sum')
            for j, (w, d) in enumerate(components):
                comp = A * w / (1.0 + (xabs / d) ** 2)
                ax.plot(
                    lags_plot_sym,
                    comp,
                    ls='--',
                    lw=1.1,
                    alpha=0.9,
                    color=comp_colors[i][j],
                    label=f'comp {j+1} (d={d:.3f} MHz)',
                )
            ax.plot(
                lags_plot_sym,
                np.full_like(lags_plot_sym, C),
                ls=':',
                lw=1.0,
                alpha=0.8,
                color='tab:gray',
                label='offset',
            )
        ax.set_xlim(-lag_zoom, lag_zoom)
        ax.set_title(title, fontsize=styles['title'])
        ax.set_xlabel("Delta nu [MHz]", fontsize=styles['label'])
        ax.set_ylabel("ACF", fontsize=styles['label'])
        ax.tick_params(labelsize=styles['tick'])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=styles['legend'])

    # Residuals
    ax1 = axs[1, 0]
    ax1.axhline(0.0, color='0.5', lw=1)
    for name, result, _ in fit_models:
        if "ymod" in result:
            ax1.plot(lags_lorentz_fit, acf_lorentz_fit - result["ymod"], lw=1.3, label=name)
    ax1.set_title("Residuals (positive lags)", fontsize=styles['title'])
    ax1.set_xlabel("Delta nu [MHz]", fontsize=styles['label'])
    ax1.set_ylabel("ACF residual", fontsize=styles['label'])
    ax1.tick_params(labelsize=styles['tick'])
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=styles['legend'])

    # Delta AIC bar
    valid_names = [n for n, r, _ in fit_models if "aic" in r and np.isfinite(r["aic"])]
    valid_aic = [r["aic"] for _, r, _ in fit_models if "aic" in r and np.isfinite(r["aic"])]
    valid_bic = [r["bic"] for _, r, _ in fit_models if "bic" in r and np.isfinite(r["bic"])]

    ax2 = axs[1, 1]
    if valid_names:
        daic = [a - min(valid_aic) for a in valid_aic]
        x = np.arange(len(valid_names))
        ax2.bar(x, daic, color='tab:blue', alpha=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(valid_names, rotation=15)
        ax2.set_ylabel("Delta AIC")
        ax2.grid(axis='y', alpha=0.25)
    else:
        ax2.text(0.5, 0.5, "No valid AIC values", ha='center', va='center', transform=ax2.transAxes)

    ax3 = axs[1, 2]
    if valid_names:
        dbic = [b - min(valid_bic) for b in valid_bic]
        x = np.arange(len(valid_names))
        ax3.bar(x, dbic, color='tab:green', alpha=0.8)
        ax3.set_xticks(x)
        ax3.set_xticklabels(valid_names, rotation=15)
        ax3.set_ylabel("Delta BIC")
        ax3.grid(axis='y', alpha=0.25)
    else:
        ax3.text(0.5, 0.5, "No valid BIC values", ha='center', va='center', transform=ax3.transAxes)

    plt.tight_layout()
    if output:
        base, ext = os.path.splitext(output)
        out = base + '_lorentzian_diagnostics' + (ext if ext else '.pdf')
        savefig(out, dpi=600, fig=fig)
        print(f"Saved Lorentzian diagnostics plot to {out}")
    plt.close(fig)


def plot_scintillation_band_power_law(
    band_results,
    power_law_fit,
    *,
    output=None,
    fit_max_lag_mhz: float | None = None,
):
    styles = _apply_publication_style()
    # Top row: power-law plot + residual ratio
    # Bottom rows: per-band spectra + ACF Lorentzian fits
    n_bands = len(band_results)
    base_width, _ = pub_figsize(1, 0.5)
    fig_height = max(6.0, 2.5 + 1.8 * n_bands)
    fig = plt.figure(figsize=(base_width, fig_height), constrained_layout=False)
    # Top gridspec: power-law + residual ratio
    gs_top = fig.add_gridspec(1, 2, top=0.93, bottom=0.62, wspace=0.3)
    # Bottom gridspec: per-band spectra + ACF fits
    gs_bot = fig.add_gridspec(2, n_bands, top=0.56, bottom=0.07, hspace=0.4, wspace=0.35)

    ax0 = fig.add_subplot(gs_top[0, 0])
    ax1 = fig.add_subplot(gs_top[0, 1])

    centers = np.array([r["center_mhz"] for r in band_results], dtype=float)
    dnus = np.array([r["dnu_mhz"] for r in band_results], dtype=float)
    errs = np.array([r.get("dnu_err_mhz", np.nan) for r in band_results], dtype=float)
    finite = np.isfinite(centers) & np.isfinite(dnus) & (centers > 0) & (dnus > 0)
    centers, dnus, errs = centers[finite], dnus[finite], errs[finite]

    if centers.size > 0:
        order = np.argsort(centers)
        centers, dnus, errs = centers[order], dnus[order], errs[order]
        has_err = np.isfinite(errs)
        if np.any(has_err):
            ax0.errorbar(
                centers[has_err],
                dnus[has_err],
                yerr=errs[has_err],
                fmt='o',
                color='tab:blue',
                capsize=3,
                label='Measured bands',
            )
            if np.any(~has_err):
                ax0.loglog(centers[~has_err], dnus[~has_err], 'o', color='tab:blue')
        else:
            ax0.loglog(centers, dnus, 'o', color='tab:blue', label='Measured bands')
        ax0.set_xscale('log')
        ax0.set_yscale('log')

    if power_law_fit is not None and centers.size > 0:
        x_fit = np.asarray(power_law_fit["fit_freq_mhz"], dtype=float)
        grid = np.logspace(
            np.log10(float(np.nanmin(x_fit)) * 0.9),
            np.log10(float(np.nanmax(x_fit)) * 1.1),
            256,
        )
        ax0.loglog(
            grid,
            np.exp(power_law_fit["log_norm_fit"] + power_law_fit["alpha_fit"] * np.log(grid)),
            color='tab:orange',
            lw=1.8,
            label=f"Fit: alpha={power_law_fit['alpha_fit']:.2f}",
        )
        ax0.loglog(
            grid,
            np.exp(power_law_fit["log_norm_44"] + power_law_fit["comparison_alpha"] * np.log(grid)),
            color='tab:green',
            lw=1.5,
            ls='--',
            label='Kolmogorov alpha=4.4',
        )
        ax0.axvline(
            power_law_fit["reference_freq_mhz"],
            color='0.45',
            lw=1.0,
            ls=':',
            label=f"nu_c={power_law_fit['reference_freq_mhz']:.1f} MHz",
        )

        fit_at = np.exp(power_law_fit["log_norm_fit"] + power_law_fit["alpha_fit"] * np.log(centers))
        fit_44 = np.exp(
            power_law_fit["log_norm_44"] + power_law_fit["comparison_alpha"] * np.log(centers)
        )
        ax1.axhline(1.0, color='0.5', lw=1.0, ls=':')
        ax1.plot(centers, dnus / fit_at, 'o-', color='tab:orange', lw=1.5, label='Data / fit')
        ax1.plot(centers, dnus / fit_44, 's--', color='tab:green', lw=1.2, label='Data / Kolmogorov')
        ax1.axvline(power_law_fit["reference_freq_mhz"], color='0.45', lw=1.0, ls=':')
        ax1.set_ylim(0.2, 2.5)

    ax0.set_xlabel('Frequency [MHz]', fontsize=styles['label'])
    ax0.set_ylabel(r'$\Delta\nu_d$ [MHz]', fontsize=styles['label'])
    ax0.set_title('Scintillation bandwidth vs frequency', fontsize=styles['title'])
    ax0.tick_params(labelsize=styles['tick'])
    ax0.grid(alpha=0.25, which='both')
    ax0.legend(fontsize=styles['legend'])
    ax1.set_xlabel('Frequency [MHz]', fontsize=styles['label'])
    ax1.set_ylabel('Observed / model', fontsize=styles['label'])
    ax1.set_title('Residual ratio diagnostic', fontsize=styles['title'])
    ax1.tick_params(labelsize=styles['tick'])
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=styles['legend'])

    # Per-band spectrum + ACF panels
    for k, row in enumerate(band_results):
        ax_spec = fig.add_subplot(gs_bot[0, k])
        ax = fig.add_subplot(gs_bot[1, k])
        spec_freq = row.get("_spec_freq")
        spec_flux = row.get("_spec_flux")

        if spec_freq is not None and spec_flux is not None:
            spec_freq = np.asarray(spec_freq, dtype=float)
            spec_flux = np.asarray(spec_flux, dtype=float)
            mask = np.isfinite(spec_freq) & np.isfinite(spec_flux)
            if np.any(mask):
                ax_spec.plot(spec_freq[mask], spec_flux[mask], color='0.25', lw=1.2)
            else:
                ax_spec.text(0.5, 0.5, "No spectrum", ha='center', va='center', transform=ax_spec.transAxes)
        else:
            ax_spec.text(0.5, 0.5, "No spectrum", ha='center', va='center', transform=ax_spec.transAxes)

        ax_spec.set_title(f"Band {row['band_idx']}  ({row['center_mhz']:.0f} MHz)", fontsize=8)
        ax_spec.set_xlabel('Frequency [MHz]', fontsize=7)
        ax_spec.set_ylabel('Flux', fontsize=7)
        ax_spec.tick_params(labelsize=7)
        ax_spec.grid(alpha=0.25)

        lags = row.get("_lags")
        acf = row.get("_acf")
        lf = row.get("_lags_fit")
        ym = row.get("_ymod")

        # x-axis limit: the tighter of fit_max_lag_mhz and half the band width
        half_bw = row.get("band_width_mhz", np.nan) / 2.0
        if fit_max_lag_mhz is not None and np.isfinite(half_bw):
            x_max = min(float(fit_max_lag_mhz), half_bw)
        elif fit_max_lag_mhz is not None:
            x_max = float(fit_max_lag_mhz)
        elif np.isfinite(half_bw):
            x_max = half_bw
        else:
            x_max = None

        if lags is not None and acf is not None:
            lags_sym = np.concatenate((-lags[1:][::-1], lags))
            acf_sym = np.concatenate((acf[1:][::-1], acf))
            ax.plot(lags_sym, acf_sym, color='0.3', lw=1.2, label='ACF')
        if lf is not None and ym is not None:
            lf_sym = np.concatenate((-lf[::-1], lf))
            ym_sym = np.concatenate((ym[::-1], ym))
            ax.plot(
                lf_sym,
                ym_sym,
                color='tab:orange',
                lw=1.6,
                ls='--',
                label=f"Lorentzian\nDelta nu_d={row['dnu_mhz']:.3f} MHz",
            )
        ax.axhline(0, color='0.6', lw=0.8)
        ax.axvline(0, color='0.6', lw=0.8)
        if x_max is not None:
            ax.set_xlim(-x_max, x_max)
        ax.set_xlabel('Delta nu [MHz]', fontsize=7)
        ax.set_ylabel('ACF', fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)

    if output:
        base, ext = os.path.splitext(output)
        out = base + '_scint_bw_powerlaw' + (ext if ext else '.pdf')
        savefig(out, dpi=600, fig=fig)
        print(f"Saved scintillation bandwidth power-law plot to {out}")
    plt.close(fig)


def plot_subband_diagnostic(
    fit_details,
    t_burst,
    output,
    scattering_index,
    fitted_index_err,
    tau_at_ref,
    ref_freq,
):
    """Two-column subband diagnostic: per-band profiles (left) and τ vs frequency (right)."""
    n_bands = len(fit_details["freq"])
    fig = plt.figure(figsize=(pub_width(ncol=1), max(4, n_bands * 1.5)))
    gs = plt.GridSpec(n_bands, 2, width_ratios=[1, 1], hspace=0.3, wspace=0.2)

    colours = _band_colours(n_bands)

    ax_left = None
    for i in range(n_bands):
        if ax_left is None:
            ax = fig.add_subplot(gs[i, 0])
            ax_left = ax
        else:
            ax = fig.add_subplot(gs[i, 0], sharex=ax_left)
        profile = fit_details["profile"][i]
        popt = fit_details["popt"][i]
        tau_val = fit_details["tau"][i]
        tau_err = fit_details["tau_err"][i]
        freq_val = fit_details["freq"][i]
        fit_curve = scattered_gaussian(t_burst, *popt)
        band_color = colours[i]

        tau_label = (
            f"$\\tau={tau_val:.3f}\\pm{tau_err:.3f}$ ms"
            if np.isfinite(tau_err) and tau_err > 0
            else f"$\\tau={tau_val:.3f}$ ms"
        )
        ax.plot(t_burst, profile, "k-", linewidth=1.0)
        ax.plot(t_burst, fit_curve, color=band_color, linewidth=1.5, label=tau_label)
        ax.set_ylabel(r"S [arb.]")
        ax.set_yticklabels([])
        ax.set_ylim(bottom=np.nanmin(profile) * 1.1, top=np.nanmax(profile) * 1.3)
        ax.text(0.02, 0.95, f"{freq_val:.1f} MHz", transform=ax.transAxes, va="top", fontsize=8)
        if i == n_bands - 1:
            ax.set_xlabel("Time [ms]")
        else:
            ax.tick_params(labelbottom=False)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    ax_tau = fig.add_subplot(gs[:, 1])
    band_freqs = np.array(fit_details["freq"])
    band_taus = np.array(fit_details["tau"])
    for i in range(n_bands):
        ax_tau.plot(band_freqs[i], band_taus[i], "o", color=colours[i], markersize=4,
                    label=f"{band_freqs[i]:.1f} MHz")
    freq_grid = np.linspace(band_freqs.min(), band_freqs.max(), 200)
    tau_grid = tau_at_ref * (freq_grid / ref_freq) ** scattering_index
    ax_tau.plot(
        freq_grid,
        tau_grid,
        "k-",
        linewidth=1.5,
        label=f"α={scattering_index:.2f}±{fitted_index_err:.2f}",
    )
    ax_tau.set_xlabel("Frequency [MHz]")
    ax_tau.set_ylabel("τ [ms]")
    ax_tau.legend(fontsize=7, ncol=2)
    ax_tau.grid(True, alpha=0.3)

    if output:
        base, ext = os.path.splitext(output)
        out = base + "_subbands" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"Scattering fit subband diagnostic plot saved to {out}")
    plt.close(fig)


def plot_subband_diagnostic_pa(
    fit_details,
    t_burst,
    output,
    scattering_index,
    fitted_index_err,
    tau_at_ref,
    ref_freq,
    sorted_bands,
    burst_ds,
    burst_ds_q,
    burst_ds_u,
    freq,
    ds,
    ntime,
    ds_q_full=None,
    ds_u_full=None,
):
    """Two-column subband diagnostic with PA: per-band profiles+PA (left) and tau vs frequency (right)."""
    band_rows = [band for band in sorted_bands if band[2] > band[1]]
    fit_rows = []
    if fit_details is not None:
        fit_rows = sorted(
            zip(
                fit_details["freq"],
                fit_details["popt"],
                fit_details["tau"],
                fit_details["tau_err"],
            ),
            key=lambda row: -row[0],
        )

    n_bands = len(band_rows)
    fig = plt.figure(figsize=(pub_width(ncol=1), max(4, n_bands * 1.5)))
    gs = plt.GridSpec(n_bands, 2, width_ratios=[1, 1], hspace=0.3, wspace=0.35)

    colours = _band_colours(n_bands)

    ax_share = None
    twin_axes = []
    pa_smoothed = []
    pa_band_info = []

    for i, (freq_val, lo, hi) in enumerate(band_rows):
        fit_info = fit_rows[i] if i < len(fit_rows) else None
        band_color = colours[i]
        prof_i = np.nanmean(burst_ds[lo:hi, :], axis=0)
        q_prof = np.nanmean(burst_ds_q[lo:hi, :], axis=0)
        u_prof = np.nanmean(burst_ds_u[lo:hi, :], axis=0)
        pa = 0.5 * np.degrees(np.arctan2(u_prof, q_prof))
        pa_smooth = gaussian_filter1d(pa, sigma=2.0, mode="nearest")

        off_n = max(1, ntime // 10)
        I_off = ds[lo:hi, :off_n]
        I_mean_off = np.nanmean(I_off)
        sigma_I = np.nanstd(I_off)
        pa_masked = pa_smooth.copy()
        pa_masked[prof_i < I_mean_off + 0.5 * sigma_I] = np.nan
        pa_smoothed.append(pa_masked)

        if ds_q_full is not None and ds_u_full is not None:
            off_n = max(1, ntime // 10)
            q_off_band = np.nanmean(ds_q_full[lo:hi, :off_n], axis=0)
            u_off_band = np.nanmean(ds_u_full[lo:hi, :off_n], axis=0)
            sigma_q = float(np.nanstd(q_off_band))
            sigma_u = float(np.nanstd(u_off_band))
            denom = np.square(q_prof) + np.square(u_prof)
            pa_err_rad = np.full_like(pa_smooth, np.nan, dtype=float)
            valid = np.isfinite(denom) & (denom > 0) & np.isfinite(q_prof) & np.isfinite(u_prof)
            pa_err_rad[valid] = 0.5 * np.sqrt(
                (np.square(u_prof[valid]) * sigma_q ** 2 + np.square(q_prof[valid]) * sigma_u ** 2)
            ) / denom[valid]
            pa_err_deg = np.degrees(pa_err_rad)
            pa_err_deg[~np.isfinite(pa_masked)] = np.nan
        else:
            finite_pa = np.isfinite(pa_masked)
            scatter = float(np.nanstd(pa_masked[finite_pa])) if np.any(finite_pa) else np.nan
            pa_err_deg = np.full_like(pa_masked, scatter, dtype=float)

        pa_band_info.append((freq_val, pa_masked, pa_err_deg))

        ax = fig.add_subplot(gs[i, 0], sharex=ax_share)
        if ax_share is None:
            ax_share = ax
        ax.plot(t_burst, prof_i, "k-", linewidth=1.0)

        if fit_info is not None:
            fit_freq, popt_j, tau_j, tau_err_j = fit_info
            tau_label = (
                f"$\\tau={tau_j:.3f}\\pm{tau_err_j:.3f}$ ms"
                if np.isfinite(tau_err_j) and tau_err_j > 0
                else f"$\\tau={tau_j:.3f}$ ms"
            )
            fit_curve = scattered_gaussian(t_burst, *popt_j)
            ax.plot(t_burst, fit_curve, color=band_color, linewidth=1.5, label=tau_label)

        ax_twin = ax.twinx()
        pa_colour = _pa_profile_colour(n_bands)
        pa_finite = np.isfinite(pa_masked) & np.isfinite(pa_err_deg)
        ax_twin.plot(t_burst[pa_finite], pa_masked[pa_finite], color=pa_colour,
                     linewidth=1.0, alpha=0.9)
        ax_twin.fill_between(
            t_burst[pa_finite],
            pa_masked[pa_finite] - pa_err_deg[pa_finite],
            pa_masked[pa_finite] + pa_err_deg[pa_finite],
            color=pa_colour,
            alpha=0.25,
            linewidth=0,
        )
        ax_twin.set_ylabel("PA [deg.]")
        twin_axes.append(ax_twin)

        ax.set_ylabel(r"S [arb.]")
        ax.tick_params(labelleft=False)
        i0 = np.nanmin(prof_i)
        i1 = np.nanmax(prof_i)
        dy = i1 - i0
        if dy > 0:
            ax.set_ylim(i0 - 0.1 * dy, i1 * 1.3)
        ax.text(0.02, 0.95, f"{freq_val:.1f} MHz",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.legend(loc="upper right")
        if i == n_bands - 1:
            ax.set_xlabel("Time [ms]")
        else:
            ax.tick_params(labelbottom=False)

    if pa_smoothed:
        all_pa = np.concatenate(pa_smoothed)
        pa_min, pa_max = np.nanmin(all_pa), np.nanmax(all_pa)
        pa_range = pa_max - pa_min
        if pa_range > 0:
            pa_pad = 0.1 * pa_range
            for ax_t in twin_axes:
                ax_t.set_ylim(pa_min - pa_pad, pa_max + pa_pad)

    ax_tau = fig.add_subplot(gs[:, 1])
    band_freqs = np.array(fit_details["freq"])
    band_taus = np.array(fit_details["tau"])
    for i in range(n_bands):
        ax_tau.plot(band_freqs[i], band_taus[i], "o", color=colours[i], markersize=4,
                    label=f"{band_freqs[i]:.1f} MHz")
    freq_grid = np.linspace(band_freqs.min(), band_freqs.max(), 200)
    tau_grid = tau_at_ref * (freq_grid / ref_freq) ** scattering_index
    ax_tau.plot(
        freq_grid,
        tau_grid,
        "k-",
        linewidth=1.5,
        label=f"α={scattering_index:.2f}±{fitted_index_err:.2f}",
    )
    ax_tau.set_xlabel("Frequency [MHz]")
    ax_tau.set_ylabel("τ [ms]")
    ax_tau.legend(fontsize=7, ncol=2)
    ax_tau.grid(True, alpha=0.3)

    if output:
        base, ext = os.path.splitext(output)
        out = base + "_subbands_diagnostic_pa" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"Subband diagnostic PA plot saved to {out}")
    plt.close(fig)
    return pa_band_info


def plot_subband_pa(
    sorted_bands,
    burst_ds,
    burst_ds_q,
    burst_ds_u,
    t_burst,
    fit_details,
    freq,
    fig_width,
    ds,
    ntime,
    output,
    ds_q_full=None,
    ds_u_full=None,
):
    """Single-column subband PA overplot. Returns pa_band_info for summary use."""
    band_rows = [band for band in sorted_bands if band[2] > band[1]]
    fit_rows = []
    if fit_details is not None:
        fit_rows = sorted(
            zip(
                fit_details["freq"],
                fit_details["popt"],
                fit_details["tau"],
                fit_details["tau_err"],
            ),
            key=lambda row: -row[0],
        )

    if fit_rows and len(band_rows) != len(fit_rows):
        print(
            "Warning: subband PA band count does not match fitted profile count "
            f"({len(band_rows)} bands vs {len(fit_rows)} fits)"
        )

    n_bands = len(band_rows)
    fig = plt.figure(figsize=(fig_width * 0.85, max(4, n_bands * 2.0)), constrained_layout=False)
    gs = plt.GridSpec(n_bands, 1, hspace=0)
    ax_share = None
    twin_axes = []
    pa_smoothed = []
    pa_band_info = []

    cmap = _band_colours(n_bands)

    for i, (freq_val, lo, hi) in enumerate(band_rows):
        fit_info = fit_rows[i] if i < len(fit_rows) else None
        band_color = cmap[i]
        prof_i = np.nanmean(burst_ds[lo:hi, :], axis=0)
        q_prof = np.nanmean(burst_ds_q[lo:hi, :], axis=0)
        u_prof = np.nanmean(burst_ds_u[lo:hi, :], axis=0)
        pa = 0.5 * np.degrees(np.arctan2(u_prof, q_prof))
        pa_smooth = gaussian_filter1d(pa, sigma=2.0, mode="nearest")

        off_n = max(1, ntime // 10)
        I_off = ds[lo:hi, :off_n]
        I_mean_off = np.nanmean(I_off)
        sigma_I = np.nanstd(I_off)
        pa_masked = pa_smooth.copy()
        pa_masked[prof_i < I_mean_off + 0.5 * sigma_I] = np.nan
        pa_smoothed.append(pa_masked)

        if ds_q_full is not None and ds_u_full is not None:
            off_n = max(1, ntime // 10)
            q_off_band = np.nanmean(ds_q_full[lo:hi, :off_n], axis=0)
            u_off_band = np.nanmean(ds_u_full[lo:hi, :off_n], axis=0)
            sigma_q = float(np.nanstd(q_off_band))
            sigma_u = float(np.nanstd(u_off_band))
            denom = np.square(q_prof) + np.square(u_prof)
            pa_err_rad = np.full_like(pa_smooth, np.nan, dtype=float)
            valid = np.isfinite(denom) & (denom > 0) & np.isfinite(q_prof) & np.isfinite(u_prof)
            pa_err_rad[valid] = 0.5 * np.sqrt(
                (np.square(u_prof[valid]) * sigma_q ** 2 + np.square(q_prof[valid]) * sigma_u ** 2)
            ) / denom[valid]
            pa_err_deg = np.degrees(pa_err_rad)
            pa_err_deg[~np.isfinite(pa_masked)] = np.nan
        else:
            finite_pa = np.isfinite(pa_masked)
            scatter = float(np.nanstd(pa_masked[finite_pa])) if np.any(finite_pa) else np.nan
            pa_err_deg = np.full_like(pa_masked, scatter, dtype=float)

        pa_band_info.append((freq_val, pa_masked, pa_err_deg))

        ax = fig.add_subplot(gs[i, 0], sharex=ax_share)
        if ax_share is None:
            ax_share = ax
        ax.plot(t_burst, prof_i, "k-", linewidth=1.0)

        if fit_info is not None:
            fit_freq, popt_j, tau_j, tau_err_j = fit_info
            if not np.isclose(freq_val, fit_freq, atol=1e-3, rtol=1e-6):
                print(
                    "Warning: subband PA frequency mismatch between band and fit "
                    f"({freq_val:.6f} vs {fit_freq:.6f} MHz)"
                )

            tau_label = (
                f"$\\tau={tau_j:.3f}\\pm{tau_err_j:.3f}$ ms"
                if np.isfinite(tau_err_j) and tau_err_j > 0
                else f"$\\tau={tau_j:.3f}$ ms"
            )
            fit_curve = scattered_gaussian(t_burst, *popt_j)
            ax.plot(t_burst, fit_curve, color=band_color, linewidth=1.5, label=tau_label)

        ax_twin = ax.twinx()
        pa_colour = _pa_profile_colour(n_bands)
        pa_finite = np.isfinite(pa_masked) & np.isfinite(pa_err_deg)
        ax_twin.plot(t_burst[pa_finite], pa_masked[pa_finite], color=pa_colour,
                     linewidth=1.0, alpha=0.9)
        ax_twin.fill_between(
            t_burst[pa_finite],
            pa_masked[pa_finite] - pa_err_deg[pa_finite],
            pa_masked[pa_finite] + pa_err_deg[pa_finite],
            color=pa_colour,
            alpha=0.25,
            linewidth=0,
        )
        ax_twin.set_ylabel("PA [deg.]")
        twin_axes.append(ax_twin)

        ax.set_ylabel(r"S [arb.]")
        ax.tick_params(labelleft=False)
        i0 = np.nanmin(prof_i)
        i1 = np.nanmax(prof_i)
        dy = i1 - i0
        if dy > 0:
            ax.set_ylim(i0 - 0.1 * dy, i1 * 1.3)
        ax.text(0.02, 0.95, f"{freq_val:.1f} MHz",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.legend(loc="upper right")
        if i == n_bands - 1:
            ax.set_xlabel("Time [ms]")
        else:
            ax.tick_params(labelbottom=False)

    if pa_smoothed:
        all_pa = np.concatenate(pa_smoothed)
        pa_min, pa_max = np.nanmin(all_pa), np.nanmax(all_pa)
        pa_range = pa_max - pa_min
        if pa_range > 0:
            pa_pad = 0.1 * pa_range
            for ax_t in twin_axes:
                ax_t.set_ylim(pa_min - pa_pad, pa_max + pa_pad)

    if output:
        base, ext = os.path.splitext(output)
        out = base + "_subbands_pa" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"Subband PA plot saved to {out}")
    plt.close(fig)
    return pa_band_info


def plot_pa_summary(pa_band_info, t_burst, fig_width, output):
    """Single-panel PA summary: all subbands overplotted."""
    if not pa_band_info:
        return
    pa_band_info_sorted = sorted(pa_band_info, key=lambda x: -x[0])
    fig = plt.figure(figsize=(fig_width, fig_width))
    ax = fig.add_subplot(111)
    colours = _band_colours(len(pa_band_info_sorted))
    for k, band_info in enumerate(pa_band_info_sorted):
        color = colours[k]
        if len(band_info) == 3:
            fv, pa_vals, pa_errs = band_info
            finite = np.isfinite(pa_vals) & np.isfinite(pa_errs)
            if np.any(finite):
                ax.plot(t_burst[finite], pa_vals[finite], color=color, linewidth=1.0,
                        label=f"{fv:.1f} MHz")
                ax.fill_between(
                    t_burst[finite],
                    pa_vals[finite] - pa_errs[finite],
                    pa_vals[finite] + pa_errs[finite],
                    color=color,
                    alpha=0.25,
                    linewidth=0,
                )
        else:
            fv, pa_vals = band_info
            ax.plot(t_burst, pa_vals, color=color, linewidth=1.0, label=f"{fv:.1f} MHz")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("PA [deg.]")
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    if output:
        base, ext = os.path.splitext(output)
        out = base + "_pa_summary" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"PA summary plot saved to {out}")
    plt.close(fig)


def plot_cn2_profile(s, cn2, ldeg, bdeg, lg_peak, lg_eff_kpc, output=None):
    """Single-panel C_n^2 profile with peak and effective-distance markers."""
    fig, ax = plt.subplots(figsize=pub_figsize(height_ratio=0.65))
    ax.plot(s, cn2, color="tab:blue", lw=1.2, label=r"$C_n^2$")
    ax.set_xlabel("Distance from observer (kpc)")
    ax.set_ylabel(r"$C_n^2$ (m$^{-20/3}$)")
    ax.set_title(f"NE2025  (l={ldeg:.2f} deg, b={bdeg:.2f} deg)")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.axvline(
        lg_peak,
        color="tab:green",
        lw=1.0,
        ls="--",
        label=rf"$L_g$ peak = {lg_peak:.3f} kpc",
    )
    if lg_eff_kpc is not None:
        ax.axvline(
            lg_eff_kpc,
            color="tab:orange",
            lw=1.0,
            ls="-.",
            label=rf"$L_g$ (weighted) = {lg_eff_kpc:.3f} kpc",
        )
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    if output:
        base, ext = os.path.splitext(output)
        out = base + "_Cn2" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"Saved Cn2 profile plot to {out}")
    plt.close(fig)


def plot_acf_fit(
    lags_sym,
    acf_sym,
    best_fit,
    best_n_comp,
    component_noise_errs,
    lag_zoom,
    delta_nu_d,
    dnu_err,
    output,
    figsize=None,
):
    """Single-panel ACF fit with best Lorentzian model and component overlays."""
    if figsize is None:
        figsize = pub_figsize(height_ratio=1.0)
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    xabs = np.abs(lags_sym)
    comp_colors = IBM_PALETTE[::-1]
    labels = ["Lorentzian", "Double Lorentzian", "Triple Lorentzian"]

    ax.plot(lags_sym, acf_sym, label="ACF", color="k", lw=2)
    if delta_nu_d is not None and best_fit and "popt" in best_fit:
        model_fn = [lorentzian, lorentzian_2c, lorentzian_3c][best_n_comp - 1]
        label = (
            f"{labels[best_n_comp - 1]}"
            #+ rf"\n$\Delta \nu_{{\rm d}} = {delta_nu_d:.4f} \pm {dnu_err:.3f}$ MHz"
            if best_n_comp == 1
            else f"{labels[best_n_comp - 1]} fit"
        )
        ax.plot(
            lags_sym,
            model_fn(xabs, *best_fit["popt"]),
            "-",
            label=label,
            lw=1.5,
            color=comp_colors[0],
        )
        if best_n_comp > 1:
            components, A_fit, C_fit = _decode_lorentzian_components(best_n_comp, best_fit["popt"])
            for i, (w, d) in enumerate(components, start=1):
                errs = component_noise_errs[i - 1] if (i - 1) < len(component_noise_errs) else {}
                dnu_err_i = errs.get("dnu_err", np.nan)
                comp = A_fit * w / (1.0 + (xabs / d) ** 2)
                ax.plot(
                    lags_sym,
                    comp,
                    ls="--",
                    lw=1.5,
                    alpha=0.9,
                    label=rf"$\Delta \nu_{{\rm d}} = {d:.2f} \pm {dnu_err_i:.2f}$ MHz",
                    color=comp_colors[i],
                )
    ax.set_xlim(-lag_zoom, lag_zoom)
    ax.set_xlabel("Frequency lag [MHz]")
    ax.set_ylabel("ACF power")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    if output:
        savefig(output, dpi=600, fig=fig)
        print(f"\nSaved spectrum+ACF plot to {output}")
    plt.close(fig)


def plot_modulation_index(t_mod, t_profile, mod_index, mod_err, i_profile,
                          weighted_mean, weighted_mean_err=0.0,
                          dnu_d=None, dnu_d_err=None,
                          i_cut=None, output=None, fig_width=None,
                          max_err_frac=0.5, ncol=None):
    """Three-panel: modulation index (top), scintillation bandwidth (middle),
    and pulse profile (bottom)."""
    if fig_width is None:
        fig_width, _ = pub_figsize(ncol=ncol)
    fig = plt.figure(figsize=(fig_width, fig_width * 0.7), constrained_layout=False)
    gs = plt.GridSpec(2, 1, hspace=0)

    # Mask unreliable points
    with np.errstate(divide='ignore', invalid='ignore'):
        good = np.isfinite(mod_index) & (mod_index > 0) & np.isfinite(mod_err) & (mod_err > 0) & (mod_err / mod_index < max_err_frac)
    if dnu_d is not None:
        good &= np.isfinite(dnu_d) & (dnu_d > 0)
        if dnu_d_err is not None:
            good &= np.isfinite(dnu_d_err) & (dnu_d_err > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                good &= (dnu_d_err / dnu_d < max_err_frac)

    # Top panel: modulation index
    ax_m = fig.add_subplot(gs[0, 0])
    if np.any(good):
        ax_m.errorbar(t_mod[good], mod_index[good], yerr=mod_err[good],
                      fmt='o', color=IBM_PALETTE[2], ecolor=IBM_PALETTE[2],
                      markersize=2, capsize=0, linewidth=0.5)

        peak_idx = np.argmax(mod_index[good])
        m_peak = mod_index[good][peak_idx]
        m_peak_err = mod_err[good][peak_idx]
        # mean over the plotted points, so that the mean and the slope use the same bins
        _w = 1.0 / mod_err[good] ** 2
        weighted_mean = float(np.sum(_w * mod_index[good]) / np.sum(_w))
        weighted_mean_err = float(1.0 / np.sqrt(np.sum(_w)))
        print(f"  m_g(t) over {int(np.count_nonzero(good))} plotted bins: weighted mean = "
              f"{weighted_mean:.4f} ± {weighted_mean_err:.4f}, peak = {m_peak:.4f} ± {m_peak_err:.4f} "
              f"at t = {float(t_mod[good][peak_idx]):+.3f} ms")

    ax_m.axhline(weighted_mean, color=IBM_PALETTE[2], alpha=0.7, linewidth=1.5, linestyle='--',
                 label=rf'$\langle m_g \rangle = {weighted_mean:.4f} \pm {weighted_mean_err:.4f}$')
    #if np.any(good):
    #    mean_unw = float(np.nanmean(mod_index[good]))
    #    n_good   = int(np.count_nonzero(good))
    #    mean_unw_err = float(np.nanstd(mod_index[good], ddof=1) / np.sqrt(n_good)) if n_good > 1 else float('nan')
    #    ax_m.axhline(mean_unw, color='k', alpha=0.6, linewidth=1.0, linestyle='-.',
    #                 label=rf'$\overline{{m_g}} = {mean_unw:.4f} \pm {mean_unw_err:.4f}$')
    fit = _weighted_linear_fit(t_mod[good], mod_index[good], mod_err[good]) if np.any(good) else None
    fit_line = None
    if fit is not None:
        a, a_err, b, b_err, chi2_red, r = fit
        x_line = np.array([float(np.min(t_mod[good])), float(np.max(t_mod[good]))])
        fit_line, = ax_m.plot(x_line, a + b * x_line, color=IBM_PALETTE[3], alpha=0.8,
                              linewidth=1.5, linestyle=':',
                              #label=rf'$m_g(t) = {a:.3f} + ({b:.3f}\pm{b_err:.3f})\,t$'
                              )
        from scipy import stats as _st
        _n = int(np.count_nonzero(np.isfinite(t_mod[good]) & np.isfinite(mod_index[good])
                                  & np.isfinite(mod_err[good]) & (mod_err[good] > 0)))
        _dof = max(_n - 2, 1)
        _chi2 = chi2_red * _dof
        print(f"  m_g(t) weighted linear fit: intercept = {a:.4f} ± {a_err:.4f}, "
              f"slope = {b:.4f} ± {b_err:.4f} per ms, "
              f"chi2 = {_chi2:.1f} for {_dof} dof (chi2_red = {chi2_red:.3f}, p = {_st.chi2.sf(_chi2, _dof):.2g}), "
              f"r = {r:.4f}")
    if np.any(good):
        ax_m.plot([], [], ' ', label=rf'$m_g^{{\rm peak}} = {m_peak:.4f} \pm {m_peak_err:.4f}$')
    ax_m.set_ylabel(r'$m_g$')
    ax_m.tick_params(labelbottom=False)
    ax_m.legend(loc='upper right', fontsize=8)
    ax_m.grid(True, alpha=0.3)

    ## Middle panel: scintillation bandwidth
    #ax_d = fig.add_subplot(gs[1, 0], sharex=ax_m)
    #if dnu_d is not None and np.any(good):
    #    y = dnu_d[good]
    #    yerr = dnu_d_err[good] if dnu_d_err is not None else None
    #    ax_d.errorbar(t_mod[good], y, yerr=yerr,
    #                  fmt='o', color=IBM_PALETTE[1],
    #                  markersize=2, capsize=2, capthick=0.5, linewidth=0.5)
    #    if np.any(np.isfinite(y)):
    #        dnu_mean = np.nanmean(y)
    #        dnu_sem = np.nanstd(y, ddof=1) / np.sqrt(np.sum(np.isfinite(y)))
    #        ax_d.axhline(dnu_mean, color=IBM_PALETTE[1], alpha=0.7,
    #                     linewidth=1.5, linestyle='--',
    #                     label=rf'$\langle \delta\nu_d \rangle = {dnu_mean:.3f} \pm {dnu_sem:.3f}$ MHz')
    #        ax_d.legend(loc='upper right', fontsize=8)
#
    #ax_d.set_ylabel(r'$\delta\nu_d$ [MHz]')
    #ax_d.tick_params(labelbottom=False)
    #ax_d.grid(True, alpha=0.3)

    # Bottom panel: pulse profile (full resolution)
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_m)
    ax_p.plot(t_profile, i_profile, 'k-', linewidth=1.0)
    ax_p.set_xlabel('Time [ms]')
    ax_p.set_yticklabels([])
    ax_p.set_ylabel(r'S [arb.]')
    ax_p.grid(True, alpha=0.3)

    # Extend the fitted line across the full width of the (shared) axes
    if fit_line is not None:
        x_bounds = np.asarray(ax_m.get_xlim())
        fit_line.set_xdata(x_bounds)
        fit_line.set_ydata(a + b * x_bounds)

    if output:
        base, ext = os.path.splitext(output)
        out = base + '_modulation' + (ext if ext else '.pdf')
        savefig(out, dpi=600, fig=fig)
        print(f"Modulation index plot saved to {out}")
    plt.close(fig)


def plot_pa_joint_fit(res, fig_width, output, n_example=4, post_line=True):
    """Subband PA joint fit psi_k(t) = psi0(t) + RM(t) lambda_k^2.

    (a) per-sample fits of the subband PAs against lambda^2 at ``n_example`` times in the window;
    (b) per-subband straight-line PA slopes over the window against lambda^2;
    (c) subband PAs (unsmoothed, decimated) with straight-line fits over the window;
    (d), (e) psi0(t) and RM(t) with straight-line fits over the window.
    If ``res`` has ``post_emission_t`` (end of the intrinsic emission) and ``post_line``, it is marked on (c)-(e).
    """
    if not res:
        print("PA joint fit: too few samples above the L S/N threshold")
        return
    t, l2 = res["t"], np.asarray(res["lambda_sq"])
    pa, epa = res["pa_deg"], res["pa_err_deg"]
    w = (t >= res["tail_start"] - 1e-9) & (t <= res["tail_end"] + 1e-9)
    cols = _band_colours(len(res["freq"]))

    def _wline(x, y, e):
        W = 1.0 / e ** 2
        A = np.vstack([np.ones_like(x), x]).T
        return np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * y))

    fig = plt.figure(figsize=(fig_width, fig_width * 2.0))
    fig.set_layout_engine("none")              # explicit spacing so (c)-(e) touch; bbox_inches="tight" trims margins
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 3.2], hspace=0.16)
    top = outer[0].subgridspec(1, 2, wspace=0.45)
    bot = outer[1].subgridspec(3, 1, height_ratios=[1.3, 1, 1], hspace=0)
    axa, axb = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    ax0 = fig.add_subplot(bot[0]); ax1 = fig.add_subplot(bot[1], sharex=ax0); ax2 = fig.add_subplot(bot[2], sharex=ax0)

    # (a) per-sample fits across frequency
    idx = np.where(w)[0]
    pick = idx[np.linspace(0, len(idx) - 1, min(n_example, len(idx))).astype(int)]
    xx = np.linspace(0.0, l2.max() * 1.05, 50)
    # teal shades for the example times (not in the IBM palette used for the subbands); psi0 in the same teal,
    # RM in the IBM yellow used for RM elsewhere
    col_psi, col_psi_fit = "#1b9e77", "#0e6b50"
    col_rm, col_rm_fit = IBM_PALETTE[-1], "#b07800"
    shades = plt.cm.BuGn(np.linspace(0.45, 1.0, len(pick)))
    for g, i in zip(shades, pick):
        axa.errorbar(l2, pa[i], epa[i], fmt="o", ms=2.5, color=g, capsize=0, linewidth=0.8)
        axa.plot(xx, res["psi0_deg"][i] + np.degrees(res["rm"][i] * xx), color=g, linewidth=0.8,
                 label=f"{t[i]:+.1f}")
    axa.set_xlabel(r"$\lambda^2$ [m$^2$]"); axa.set_ylabel("PA [deg.]")
    axa.legend(loc="upper left", bbox_to_anchor=(0.025, 0.85), fontsize=7, title=r"$t$ [ms]", title_fontsize=7,
               handlelength=1.0, handletextpad=0.3, borderpad=0.3, labelspacing=0.2, borderaxespad=0.3)

    # (b) subband slopes against lambda^2
    sl, esl = np.asarray(res["slopes_deg_per_ms"]), np.asarray(res["slopes_err_deg_per_ms"])
    for j in range(len(sl)):
        axb.errorbar(l2[j], sl[j], esl[j], fmt="o", ms=3, color=cols[j], capsize=0,
                     label=f"{res['freq'][j]:.1f}")
    bb = _wline(l2, sl, esl)
    axb.plot(xx, bb[0] + bb[1] * xx, color="k", linewidth=0.8)
    axb.set_xlabel(r"$\lambda^2$ [m$^2$]"); axb.set_ylabel(r"$d$PA$_k/dt$ [deg. ms$^{-1}$]")

    # (c) subband PAs with straight-line fits over the window
    for j, fv in enumerate(res["freq"]):
        y, e = pa[:, j], epa[:, j]
        ax0.errorbar(t, y, e, fmt="o", ms=2.5, color=cols[j], capsize=0, linewidth=0.7, alpha=0.85,
                     label=f"{fv:.1f} MHz")
        bj = _wline(t[w], y[w], e[w])
        ax0.plot(t[w], bj[0] + bj[1] * t[w], color=cols[j], linewidth=1.2)
    # (d), (e) psi0(t) and RM(t) with straight-line fits over the window
    for ax, y, e, cp, cf in ((ax1, res["psi0_deg"], res["psi0_err_deg"], col_psi, col_psi_fit),
                             (ax2, res["rm"], res["rm_err"], col_rm, col_rm_fit)):
        ax.errorbar(t, y, e, fmt="o", ms=2.5, color=cp, ecolor=cp, capsize=0, linewidth=0.7)
        bk = _wline(t[w], y[w], e[w])
        ax.plot(t[w], bk[0] + bk[1] * t[w], color=cf, linewidth=1.2, zorder=0)
    for ax in (ax0, ax1, ax2):
        ax.axvspan(res["tail_start"], res["tail_end"], color="0.5", alpha=0.08, lw=0)
        if post_line and res.get("post_emission_t") is not None:
            ax.axvline(res["post_emission_t"], color="0.35", ls="--", lw=0.7)
    for ax in (axa, axb, ax0, ax1, ax2):
        ax.grid(True, alpha=0.3)
    for ax, lab in zip((axa, axb, ax0, ax1, ax2), "abcde"):
        x0, ha = (0.97, "right") if lab == "b" else (0.03, "left")
        ax.text(x0, 0.95, f"({lab})", transform=ax.transAxes, ha=ha, va="top", fontsize=10, weight="bold")
    ax0.set_ylabel("PA [deg.]"); ax1.set_ylabel(r"$\psi_0$ [deg.]")
    ax2.set_ylabel(r"RM [rad m$^{-2}$]"); ax2.set_xlabel("Time [ms]")
    ax2.set_ylim(res["rm"].min() - 0.3 * (res["rm"].max() - res["rm"].min()),
                 res["rm"].max() + 0.55 * (res["rm"].max() - res["rm"].min()))
    axb.legend(loc="lower left", ncol=1, fontsize=7, title=r"$\nu$ [MHz]", title_fontsize=7,
               handlelength=1.0, handletextpad=0.3, borderpad=0.3, labelspacing=0.2, borderaxespad=0.3, bbox_to_anchor=(0.025, 0.025))
    for ax in (ax0, ax1):
        ax.tick_params(labelbottom=False)
    if output:
        base, ext = os.path.splitext(output)
        out = base + "_pa_joint_fit" + (ext if ext else ".pdf")
        savefig(out, dpi=600, fig=fig)
        print(f"PA joint-fit plot saved to {out}")
        with open(base + "_pa_joint_fit.txt", "w") as fh:
            for k in ("tail_start", "tail_end", "equal_slope_chi2", "equal_slope_dof", "equal_slope_p",
                      "dpsi0_dt_deg_per_ms", "dpsi0_dt_err", "drm_dt", "drm_dt_err",
                      "lambda_sq_linear_chi2", "lambda_sq_linear_dof",
                      "panel_dpsi0_dt_deg_per_ms", "panel_dpsi0_dt_err", "panel_drm_dt", "panel_drm_dt_err",
                      "window_ms", "lambda0_sq",
                      "dpa_band_deg", "dpa_intrinsic_deg", "dpa_intrinsic_err_deg",
                      "dpa_faraday_deg", "dpa_faraday_err_deg"):
                fh.write(f"{k} = {res[k]}\n")
            for k in ("post_emission_t", "post_emission_frac", "post_emission_model"):
                if k in res:
                    fh.write(f"{k} = {res[k]}\n")
            for fv, s, e in zip(res["freq"], res["slopes_deg_per_ms"], res["slopes_err_deg_per_ms"]):
                fh.write(f"slope {fv:.1f} MHz = {s:.3f} +/- {e:.3f} deg/ms\n")
        # Per-sample arrays (subband PAs etc.), e.g. for the observed fits in examples/frb20250607a/plot_sim_intrinsic.py
        np.savez(base + "_pa_joint_fit.npz",
                 **{k: np.asarray(v) for k, v in res.items() if isinstance(v, (np.ndarray, float, int, np.floating))})
    plt.close(fig)


def plot_joint_scattering(fit, t, prof, tau_sub, tau_sub_err, output, pub_col=1,
                          show_window=(-1.6, 8.0), show_comps=None):
    """Joint multi-component scattering fit (see ``frbop.scop.joint_scattering``).

    Left: subband profiles (highest frequency on top) with the joint model and the
    scattered components ``show_comps`` (default: all but the first) dashed.
    Right: tau per subband with the shape fixed, and the joint power law.
    """
    from frbop.scop.joint_scattering import joint_model

    n_sub = len(fit.nu_c)
    model, parts = joint_model(fit.x, t, fit.nu_c, fit.nu_ref, fit.n_comp, components=True,
                               screen=getattr(fit, "screen", "thin"))
    if show_comps is None:
        show_comps = list(range(1, fit.n_comp))
    set_pub_col(pub_col)
    set_pub_style()
    w = pub_width()
    fig = plt.figure(figsize=(w, w * 0.62))
    gs = fig.add_gridspec(n_sub, 2, width_ratios=[1, 1.15], wspace=0.14, hspace=0.0)
    show = (t > show_window[0]) & (t < show_window[1])
    order = list(np.argsort(fit.nu_c)[::-1])
    for row, k in enumerate(order):
        ax = fig.add_subplot(gs[row, 0])
        col = IBM_PALETTE[row % len(IBM_PALETTE)]
        sc = prof[k].max()
        ax.plot(t[show], prof[k][show] / sc, color="k", lw=0.6)
        ax.plot(t[show], model[k][show] / sc, color=col, lw=1.2,
                label=r"%.1f MHz, $\tau=%.2f$ ms" % (fit.nu_c[k], fit.tau(fit.nu_c[k])))
        for c in show_comps:
            ax.plot(t[show], parts[k, c][show] / sc, color=col, lw=0.7, ls="--")
        ax.legend(loc="upper right", fontsize=6.5, handlelength=1.2)
        ax.set_yticklabels([])
        ax.set_ylabel(r"$S$ [arb.]")
        ax.grid(True, alpha=0.3)
        if row < n_sub - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time [ms]")
    axr = fig.add_subplot(gs[:, 1])
    span = fit.nu_c.max() - fit.nu_c.min()
    nn = np.linspace(fit.nu_c.min() - 0.15 * span, fit.nu_c.max() + 0.15 * span, 300)
    axr.plot(nn, fit.tau(nn), color="k", lw=1.0,
             label=r"$\alpha=%.2f\pm%.2f$" % (fit.alpha, fit.e_alpha))
    for row, k in enumerate(order):
        axr.errorbar(fit.nu_c[k], tau_sub[k], yerr=tau_sub_err[k], fmt="o", ms=4,
                     color=IBM_PALETTE[row % len(IBM_PALETTE)], label="%.1f MHz" % fit.nu_c[k])
    axr.set_xlabel("Frequency [MHz]")
    axr.set_ylabel(r"$\tau$ [ms]")
    axr.grid(True, alpha=0.3)
    axr.legend(fontsize=7, loc="lower left")
    savefig(output, dpi=600, fig=fig)
    plt.close(fig)
