"""Time-averaged RM, Burn's-law and polarisation-fraction correlation figures."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

from frbop.utils.plotting import pub_figsize
from frbop.utils.significance import l_significance_mask

from ..constants import plot_style
from ..fitter import RMFitter
from ..physics import depolarising_medium_delta_ne_b_parallel, sigma_rm_detection_threshold, sigma_rm_detection_threshold_snr
from ._save import _savefig


def plot_rm_results(fitter: RMFitter, rm_synthesis_result: Dict,
					output_file: str = 'rm_fitting_results.png',
					pol_frac_err: Optional[np.ndarray] = None,
					valid_mask: Optional[np.ndarray] = None,
					circ_frac_err: Optional[np.ndarray] = None,
					circ_valid_mask: Optional[np.ndarray] = None,
					show_frac_panel: bool = True):
	"""
	Create comprehensive plots of RM fitting results.

	Parameters:
	-----------
	fitter : RMFitter
		RMFitter object with data
	rm_synthesis_result : dict
		Results from RM synthesis
	output_file : str
		Output filename for plot
	pol_frac_err : array, optional
		Per-channel uncertainty for linear fraction (L/I).
	valid_mask : array, optional
		Boolean mask for valid linear-fraction channels.
	circ_frac_err : array, optional
		Per-channel uncertainty for circular fraction (V/I).
	circ_valid_mask : array, optional
		Boolean mask for valid circular-fraction channels.
	show_frac_panel : bool
		If False, omit the third (polarisation-fraction) panel.

	Note
	----
	The Poincaré sphere is no longer produced automatically from here – it
	depends only on time-series information.  Callers who require one should
	invoke :func:`plot_poincare_sphere` explicitly with the appropriate
	``time_series_data``.
	"""
	style = plot_style()
	n_rows = 3 if show_frac_panel else 2
	fig, axes = plt.subplots(
		n_rows,
		1,
		figsize=pub_figsize(),
		sharex=False,
		constrained_layout=False,
	)
	fig.subplots_adjust(left=0.18)
	pol_frac_err_arr = None if pol_frac_err is None else np.asarray(pol_frac_err, dtype=float)
	valid_mask_arr = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
	circ_frac_err_arr = None if circ_frac_err is None else np.asarray(circ_frac_err, dtype=float)
	circ_valid_mask_arr = None if circ_valid_mask is None else np.asarray(circ_valid_mask, dtype=bool)

	def _robust_channel_noise(series: np.ndarray) -> float:
		arr = np.asarray(series, dtype=float)
		arr = arr[np.isfinite(arr)]
		if arr.size < 3:
			return float(np.nanstd(arr)) if arr.size > 0 else np.nan
		diffs = np.diff(arr)
		mad = np.nanmedian(np.abs(diffs - np.nanmedian(diffs)))
		if np.isfinite(mad) and mad > 0:
			return float((1.4826 * mad) / np.sqrt(2.0))
		return float(np.nanstd(diffs) / np.sqrt(2.0))

	sigma_i = _robust_channel_noise(fitter.stokes_i)
	sigma_q = _robust_channel_noise(fitter.stokes_q)
	sigma_u = _robust_channel_noise(fitter.stokes_u)
	sigma_v = _robust_channel_noise(fitter.stokes_v) if fitter.stokes_v is not None else 0.0
	if not np.isfinite(sigma_i) or sigma_i <= 0:
		sigma_i = float(rm_synthesis_result.get('noise_estimate', 1e-10))
	if not np.isfinite(sigma_q) or sigma_q <= 0:
		sigma_q = sigma_i
	if not np.isfinite(sigma_u) or sigma_u <= 0:
		sigma_u = sigma_i
	if fitter.stokes_v is not None and (not np.isfinite(sigma_v) or sigma_v <= 0):
		sigma_v = sigma_i

	used_external_li_err = pol_frac_err_arr is not None and pol_frac_err_arr.shape == np.asarray(fitter.stokes_i).shape
	used_external_vi_err = (
		fitter.stokes_v is not None
		and circ_frac_err_arr is not None
		and circ_frac_err_arr.shape == np.asarray(fitter.stokes_i).shape
	)
	print(
		f"  RM plot uncertainty source: L/I={'Burn-law propagated' if used_external_li_err else 'local fallback'}"
		f", V/I={'Burn-law propagated' if used_external_vi_err else ('local fallback' if fitter.stokes_v is not None else 'N/A')}"
	)

	# Plot 1: Polarisation angle vs λ²
	ax1 = axes[0]
	pol_angle_deg = np.degrees(np.unwrap(fitter.pol_angle))
	pol_angle_deg = ((pol_angle_deg + 90.0) % 180.0) - 90.0
	q_vals = np.asarray(fitter.stokes_q, dtype=float)
	u_vals = np.asarray(fitter.stokes_u, dtype=float)
	i_vals = np.asarray(fitter.stokes_i, dtype=float)
	l_meas = np.sqrt(q_vals**2 + u_vals**2)
	lin_sq = q_vals**2 + u_vals**2 + 1e-20
	sigma_l = np.sqrt((q_vals**2 * sigma_q**2 + u_vals**2 * sigma_u**2) / (lin_sq + 1e-20))
	pa_sigma_rad = 0.5 * np.sqrt((u_vals**2 * sigma_q**2 + q_vals**2 * sigma_u**2) / (lin_sq**2))
	pa_sigma_deg = np.degrees(pa_sigma_rad)

	pa_mask = np.isfinite(pol_angle_deg) & np.isfinite(pa_sigma_deg)
	pa_mask &= np.isfinite(l_meas) & np.isfinite(sigma_l) & (sigma_l > 0)
	pa_mask &= l_significance_mask(l_meas, sigma_l)
	if valid_mask_arr is not None and valid_mask_arr.shape == i_vals.shape:
		pa_mask &= valid_mask_arr
	else:
		pa_mask &= i_vals > 0
	pa_mask &= pa_sigma_deg <= 50.0

	if np.any(pa_mask):
		ax1.errorbar(fitter.lambda_sq[pa_mask], pol_angle_deg[pa_mask], yerr=pa_sigma_deg[pa_mask],
					 fmt='o', color='k', markersize=4, ecolor='gray',
					 elinewidth=0.9, capsize=2, alpha=0.8)

	rm_peak = rm_synthesis_result.get('rm_clean_peak', rm_synthesis_result.get('rm_peak'))
	lambda_sq_model = np.linspace(fitter.lambda_sq.min(), fitter.lambda_sq.max(), 100)

	if np.nansum(pa_mask) >= 2:
		coeffs = np.polyfit(fitter.lambda_sq[pa_mask], np.unwrap(fitter.pol_angle)[pa_mask], 1)
		rm_fit = coeffs[0]
		pol_angle_0 = coeffs[1]
		pol_angle_model = np.degrees(pol_angle_0 + rm_fit * lambda_sq_model)
		pol_angle_model = ((pol_angle_model + 90.0) % 180.0) - 90.0
	else:
		rm_fit = np.nan
		pol_angle_model = None
	rm_err = rm_synthesis_result.get('rm_clean_err', rm_synthesis_result.get('noise_estimate', 0) * 2)
	if pol_angle_model is not None:
		if rm_err > 0:
			label_line = f'RM = {rm_peak:.2f} ± {rm_err:.2f} rad/m² (fit: {rm_fit:.2f})'
		else:
			label_line = f'RM = {rm_peak:.2f} rad/m² (fit: {rm_fit:.2f})'
		ax1.plot(lambda_sq_model, pol_angle_model, 'r-', linewidth=style['line'], label=label_line)
	else:
		if rm_err > 0:
			label_line = f'RM = {rm_peak:.2f} ± {rm_err:.2f} rad/m² (insufficient masked PA points for fit)'
		else:
			label_line = f'RM = {rm_peak:.2f} rad/m² (insufficient masked PA points for fit)'
		ax1.plot([], [], 'r-', linewidth=style['line'], label=label_line)

	ax1.set_xlabel('λ² (m²)', fontsize=style['label'])
	ax1.set_ylabel('Polarisation Angle (deg.)', fontsize=style['label'])
	ax1.legend(fontsize=style['legend'])
	ax1.grid(True, alpha=0.3)
	ax1.tick_params(axis='both', labelsize=style['tick'])

	# Plot 2: RM Spectrum
	ax2 = axes[1]
	ax2.plot(rm_synthesis_result['rm_values'],
			 rm_synthesis_result['rm_amplitude'],
			 'k-', linewidth=style['line'])
	rm_err = rm_synthesis_result.get('rm_clean_err', rm_synthesis_result.get('noise_estimate', 0) * 2)
	if rm_err > 0:
		ax2.axvspan(rm_peak - rm_err, rm_peak + rm_err, color='red', alpha=0.1,
					label=f'RM error ≈ ±{rm_err:.2f}')
	ax2.axvline(rm_peak, color='r', linestyle='--', linewidth=2,
				label=f'Peak RM = {rm_peak:.2f} rad/m²')
	ax2.axhline(rm_synthesis_result['noise_estimate'], color='gray',
				linestyle=':', linewidth=1, label='Noise level')

	ax2.set_xlabel(r'RM [rad m$^{{-2}}$]', fontsize=style['label'])
	ax2.set_ylabel('|F(RM)|', fontsize=style['label'])
	ax2.legend(fontsize=style['legend'])
	ax2.grid(True, alpha=0.3)
	ax2.tick_params(axis='both', labelsize=style['tick'])

	if show_frac_panel:
		ax3 = axes[2]
		freq_mhz = fitter.freq_hz / 1e6
		l_vals = np.sqrt(q_vals**2 + u_vals**2)
		l_over_i = l_vals / (i_vals + 1e-10)
		if pol_frac_err_arr is not None and pol_frac_err_arr.shape == l_over_i.shape:
			sigma_l_over_i = pol_frac_err_arr
		else:
			sigma_l = np.sqrt((q_vals**2 * sigma_q**2 + u_vals**2 * sigma_u**2) / (l_vals**2 + 1e-20))
			sigma_l_over_i = np.sqrt((sigma_l / (i_vals + 1e-10))**2 +
									 ((l_vals * sigma_i) / ((i_vals + 1e-10)**2))**2)

		l_plot_mask = np.isfinite(freq_mhz) & np.isfinite(l_over_i) & np.isfinite(sigma_l_over_i)
		if valid_mask_arr is not None and valid_mask_arr.shape == l_over_i.shape:
			l_plot_mask &= valid_mask_arr
		order = np.argsort(freq_mhz)
		freq_sorted = freq_mhz[order]
		l_sorted = l_over_i[order]
		sigma_l_sorted = sigma_l_over_i[order]
		l_mask_sorted = l_plot_mask[order]
		l_plot = np.where(l_mask_sorted, l_sorted, np.nan)
		l_low = np.where(l_mask_sorted, l_sorted - sigma_l_sorted, np.nan)
		l_high = np.where(l_mask_sorted, l_sorted + sigma_l_sorted, np.nan)

		ax3.plot(freq_sorted, l_plot, 'r-', linewidth=style['line'], label=r'$\Pi_L$')
		ax3.fill_between(freq_sorted, l_low, l_high, color='r', alpha=0.18, linewidth=0)

		if fitter.stokes_v is not None:
			v_vals = np.asarray(fitter.stokes_v, dtype=float)
			circ_pol_fraction = v_vals / (i_vals + 1e-10)
			if circ_frac_err_arr is not None and circ_frac_err_arr.shape == circ_pol_fraction.shape:
				sigma_v_over_i = circ_frac_err_arr
			else:
				sigma_v_over_i = np.sqrt((sigma_v / (i_vals + 1e-10))**2 +
										 ((np.abs(v_vals) * sigma_i) / ((i_vals + 1e-10)**2))**2)

			v_plot_mask = np.isfinite(freq_mhz) & np.isfinite(circ_pol_fraction) & np.isfinite(sigma_v_over_i)
			if circ_valid_mask_arr is not None and circ_valid_mask_arr.shape == circ_pol_fraction.shape:
				v_plot_mask &= circ_valid_mask_arr
			elif valid_mask_arr is not None and valid_mask_arr.shape == circ_pol_fraction.shape:
				v_plot_mask &= valid_mask_arr

			v_sorted = circ_pol_fraction[order]
			sigma_v_sorted = sigma_v_over_i[order]
			v_mask_sorted = v_plot_mask[order]
			v_plot = np.where(v_mask_sorted, v_sorted, np.nan)
			v_low = np.where(v_mask_sorted, v_sorted - sigma_v_sorted, np.nan)
			v_high = np.where(v_mask_sorted, v_sorted + sigma_v_sorted, np.nan)

			ax3.plot(freq_sorted, v_plot, 'b-', linewidth=style['line'], label=r'$\Pi_V$')
			ax3.fill_between(freq_sorted, v_low, v_high, color='b', alpha=0.14, linewidth=0)

		ax3.set_xlabel('Frequency [MHz]', fontsize=style['label'])
		ax3.set_ylabel('Polarisation Fraction', fontsize=style['label'])
		ax3.legend(fontsize=style['legend'])
		ax3.grid(True, alpha=0.3)
		ax3.tick_params(axis='both', labelsize=style['tick'])

	_savefig(output_file, dpi=600, bbox_inches=None)
	print(f"Plot saved to {output_file}")
	plt.close()


def plot_burns_law_fits(fitter: RMFitter,
						output_file: str = 'burns_law_fit.png',
						pol_frac_err: Optional[np.ndarray] = None,
						valid_mask: Optional[np.ndarray] = None,
						circ_frac_err: Optional[np.ndarray] = None,
						circ_valid_mask: Optional[np.ndarray] = None,
						turbulent_radius_pc: float = 21.0,
						screen_scale_cm: float = 1e15):
	"""
	Fit and plot Burn-law depolarisation models for the linear polarisation spectrum.

	Models:
	- P_Burn(λ)       = exp(-2 * sigma_RM^2 * λ^4)
	- P_mod-Burn(λ)   = P_i * exp(-2 * sigma_RM'^2 * λ^4)
	- P_const(λ)      = P_i
	where P is the linear polarisation fraction (L/I).

	Returns a dict with the P_Burn sigma_RM fit and its uncertainty
	(``sigma_rm``, ``sigma_rm_err``) in rad/m^2, or ``None`` if the fit
	could not be performed.
	"""
	from scipy.constants import c as _c  # avoid shadowing the module-level name

	style = plot_style()

	lambda_sq = np.asarray(fitter.lambda_sq, dtype=float)
	freq_hz_arr = np.asarray(fitter.freq_hz, dtype=float)
	pol_frac = np.asarray(fitter.pol_fraction, dtype=float)
	circ_frac = None
	if fitter.stokes_v is not None:
		circ_frac = np.asarray(fitter.stokes_v / (fitter.stokes_i + 1e-10), dtype=float)
	pol_frac_err_arr = None if pol_frac_err is None else np.asarray(pol_frac_err, dtype=float)
	valid_mask_arr = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
	circ_frac_err_arr = None if circ_frac_err is None else np.asarray(circ_frac_err, dtype=float)
	circ_valid_mask_arr = None if circ_valid_mask is None else np.asarray(circ_valid_mask, dtype=bool)

	valid = np.isfinite(lambda_sq) & np.isfinite(freq_hz_arr) & (freq_hz_arr > 0) & np.isfinite(pol_frac) & (pol_frac > 0)
	if valid_mask_arr is not None and valid_mask_arr.shape == pol_frac.shape:
		valid &= valid_mask_arr
	if pol_frac_err_arr is not None and pol_frac_err_arr.shape == pol_frac.shape:
		valid &= np.isfinite(pol_frac_err_arr) & (pol_frac_err_arr > 0)
	if np.nansum(valid) < 5:
		print("Warning: insufficient valid points for Burn-law fitting; skipping plot.")
		return None

	sigma_rm_thresh = None
	sigma_rm_thresh_snr = None
	pol_snr_eff = np.nan
	meas_nsigma = 3.0
	freq_center_mhz = np.nan
	try:
		freq_valid = freq_hz_arr[valid]
		freq_center_hz = float(np.nanmedian(freq_valid))
		freq_center_mhz = freq_center_hz / 1e6
		sigma_rm_thresh = sigma_rm_detection_threshold(freq_center_hz)
	except Exception:
		sigma_rm_thresh = None

	x = lambda_sq[valid]
	freq_mhz = freq_hz_arr[valid] / 1e6
	y = pol_frac[valid]
	yerr = pol_frac_err_arr[valid] if (pol_frac_err_arr is not None and pol_frac_err_arr.shape == pol_frac.shape) else None
	order = np.argsort(freq_mhz)
	x = x[order]
	freq_mhz = freq_mhz[order]
	y = y[order]
	if yerr is not None:
		yerr = yerr[order]

	if yerr is not None:
		snr_arr = y / (yerr + 1e-20)
		snr_arr = snr_arr[np.isfinite(snr_arr) & (snr_arr > 0)]
		if snr_arr.size > 0:
			pol_snr_eff = float(np.nanmedian(snr_arr))
	else:
		dy = np.diff(y)
		sigma_y = np.nanstd(dy) / np.sqrt(2.0) if dy.size > 1 else np.nanstd(y)
		if np.isfinite(sigma_y) and sigma_y > 0:
			pol_snr_eff = float(np.nanmedian(y) / sigma_y)

	if sigma_rm_thresh is not None and np.isfinite(pol_snr_eff) and pol_snr_eff > 0:
		try:
			sigma_rm_thresh_snr = sigma_rm_detection_threshold_snr(
				freq_center_hz=freq_center_hz,
				pol_snr=pol_snr_eff,
				nsigma=meas_nsigma,
			)
		except Exception:
			sigma_rm_thresh_snr = None

	x_full = lambda_sq
	freq_mhz_full = freq_hz_arr / 1e6

	def burn_model(l2, sigma_rm):
		return np.exp(-2.0 * (sigma_rm ** 2) * (l2 ** 2))

	def modified_burn_model(l2, p_i, sigma_rm_prime):
		return p_i * np.exp(-2.0 * (sigma_rm_prime ** 2) * (l2 ** 2))

	def constant_model(l2, p_i):
		return np.full_like(l2, p_i, dtype=float)

	def circ_const_model(l2, c0):
		return np.full_like(l2, c0, dtype=float)

	def circ_linear_model(l2, c0, c1):
		return c0 + c1 * l2

	def circ_sine_model(l2, c0, amp, phi0, beta):
		return c0 + amp * np.sin(2.0 * (phi0 + beta * l2))

	def _log10_evidence_bic(y_obs: np.ndarray,
							y_model: np.ndarray,
							n_params: int,
							sigma_obs: Optional[np.ndarray] = None) -> float:
		n = len(y_obs)
		if n <= max(1, n_params):
			return np.nan

		residual = y_obs - y_model
		if sigma_obs is None:
			sigma_level = np.nanstd(y_obs)
			if not np.isfinite(sigma_level) or sigma_level <= 0:
				sigma_level = 1e-10
			sigma = np.full_like(y_obs, sigma_level, dtype=float)
		else:
			sigma = np.array(sigma_obs, dtype=float)
			finite = np.isfinite(sigma) & (sigma > 0)
			if not np.any(finite):
				sigma = np.full_like(y_obs, 1e-10, dtype=float)
			else:
				fallback = np.nanmedian(sigma[finite])
				if not np.isfinite(fallback) or fallback <= 0:
					fallback = 1e-10
				sigma[~finite] = fallback

		ln_like = -0.5 * np.nansum((residual / sigma) ** 2 + np.log(2.0 * np.pi * sigma ** 2))
		bic = n_params * np.log(n) - 2.0 * ln_like
		ln_z = -0.5 * bic
		return ln_z

	def _trotta_strength(delta_lnB):
		if delta_lnB < 1:
			return "inconclusive"
		elif delta_lnB < 2.5:
			return "weak"
		elif delta_lnB < 5:
			return "moderate"
		else:
			return "strong"

	p0_guess = float(np.nanmax(y)) if np.nanmax(y) > 0 else 0.1
	p0_guess = min(max(p0_guess, 1e-6), 1.0)
	sigma_guess = 10.0

	def _wfit(model, xd, yd, ed, **kw):
		"""Weighted least squares when per-point errors exist (falls back to unweighted).
		Parameter errors use the given errors and are inflated by sqrt(chi2_r) when chi2_r > 1."""
		if ed is not None and np.all(np.isfinite(ed)) and np.all(ed > 0):
			popt, pcov = curve_fit(model, xd, yd, sigma=ed, absolute_sigma=True, **kw)
			dof = max(len(yd) - len(popt), 1)
			chi2_r = float(np.sum(((yd - model(xd, *popt)) / ed) ** 2) / dof)
			pcov = pcov * max(chi2_r, 1.0)
			return popt, pcov, chi2_r
		popt, pcov = curve_fit(model, xd, yd, **kw)
		return popt, pcov, np.nan
	burn_chi2r = mod_chi2r = const_chi2r = np.nan

	burn_popt = burn_perr = mod_popt = mod_perr = None
	const_popt = const_perr = None
	circ_const_popt = circ_const_perr = None
	circ_lin_popt = circ_lin_perr = None
	circ_sin_popt = circ_sin_perr = None

	try:
		burn_popt, burn_pcov, burn_chi2r = _wfit(burn_model, x, y, yerr, p0=[sigma_guess],
										 bounds=([0.0], [1e5]), maxfev=20000)
		burn_perr = np.sqrt(np.diag(burn_pcov))
	except Exception:
		burn_popt = None

	try:
		mod_popt, mod_pcov, mod_chi2r = _wfit(modified_burn_model, x, y, yerr,
										p0=[p0_guess, sigma_guess],
										bounds=([0.0, 0.0], [1.02, 1e5]), maxfev=30000)
		mod_perr = np.sqrt(np.diag(mod_pcov))
	except Exception:
		mod_popt = None

	try:
		const_popt, const_pcov, const_chi2r = _wfit(constant_model, x, y, yerr, p0=[p0_guess],
											bounds=([0.0], [1.02]), maxfev=10000)
		const_perr = np.sqrt(np.diag(const_pcov))
	except Exception:
		const_popt = None

	burn_y_fit = burn_model(x, *burn_popt) if burn_popt is not None else None
	mod_y_fit = None #modified_burn_model(x, *mod_popt) if mod_popt is not None else None
	const_y_fit = constant_model(x, *const_popt) if const_popt is not None else None

	x_c = freq_c = y_c = yerr_c = None
	if circ_frac is not None:
		valid_c = np.isfinite(x_full) & np.isfinite(freq_mhz_full) & np.isfinite(circ_frac)
		if circ_valid_mask_arr is not None and circ_valid_mask_arr.shape == circ_frac.shape:
			valid_c &= circ_valid_mask_arr
		if circ_frac_err_arr is not None and circ_frac_err_arr.shape == circ_frac.shape:
			valid_c &= np.isfinite(circ_frac_err_arr) & (circ_frac_err_arr > 0)
		if np.nansum(valid_c) >= 5:
			x_c = x_full[valid_c]
			freq_c = freq_mhz_full[valid_c]
			y_c = circ_frac[valid_c]
			yerr_c = circ_frac_err_arr[valid_c] if (circ_frac_err_arr is not None and circ_frac_err_arr.shape == circ_frac.shape) else None
			order_c = np.argsort(freq_c)
			x_c = x_c[order_c]; freq_c = freq_c[order_c]; y_c = y_c[order_c]
			if yerr_c is not None:
				yerr_c = yerr_c[order_c]

			c0_guess = float(np.nanmedian(y_c))
			amp_guess = max(0.01, 0.5 * float(np.nanmax(y_c) - np.nanmin(y_c)))
			beta_guess = 100.0

			try:
				circ_const_popt, circ_const_pcov, _ = _wfit(circ_const_model, x_c, y_c, yerr_c,
															  p0=[c0_guess], bounds=([-1.0], [1.0]), maxfev=20000)
				circ_const_perr = np.sqrt(np.diag(circ_const_pcov))
			except Exception:
				circ_const_popt = None

			try:
				circ_lin_popt, circ_lin_pcov, _ = _wfit(circ_linear_model, x_c, y_c, yerr_c,
														  p0=[c0_guess, 0.0],
														  bounds=([-1.0, -1e5], [1.0, 1e5]), maxfev=30000)
				circ_lin_perr = np.sqrt(np.diag(circ_lin_pcov))
			except Exception:
				circ_lin_popt = None

			if np.nansum(np.isfinite(y_c)) >= 8:
				try:
					circ_sin_popt, circ_sin_pcov, _ = _wfit(
						circ_sine_model, x_c, y_c, yerr_c,
						p0=[c0_guess, amp_guess, 0.0, beta_guess],
						bounds=([-1.0, 0.0, -np.pi, -1e5], [1.0, 1.0, np.pi, 1e5]), maxfev=60000)
					circ_sin_perr = np.sqrt(np.diag(circ_sin_pcov))
				except Exception:
					circ_sin_popt = None

	circ_const_y_fit = None #circ_const_model(x_c, *circ_const_popt) if (x_c is not None and circ_const_popt is not None) else None
	circ_lin_y_fit = circ_linear_model(x_c, *circ_lin_popt) if (x_c is not None and circ_lin_popt is not None) else None
	circ_sin_y_fit = None #circ_sine_model(x_c, *circ_sin_popt) if (x_c is not None and circ_sin_popt is not None) else None

	# ---- Terminal summary + text file ----
	summary_lines: List[str] = []
	summary_lines.append("Depolarisation fit summary:")
	summary_lines.append(f"  Output plot: {output_file}")
	print("\nDepolarisation fit summary:")
	print(f"  Output plot: {output_file}")

	def _print_and_store(line: str) -> None:
		print(line)
		summary_lines.append(line)

	if burn_popt is not None:
		if burn_perr is not None and burn_perr.size == 1:
			_print_and_store(f"  P_Burn: sigma_RM = {burn_popt[0]:.6f} ± {burn_perr[0]:.6f} rad/m^2"
							  + ("" if not np.isfinite(burn_chi2r) else f"  (weighted; chi2_r = {burn_chi2r:.2f})"))
		else:
			_print_and_store(f"  P_Burn: sigma_RM = {burn_popt[0]:.6f} rad/m^2")
	else:
		_print_and_store("  P_Burn: fit failed")

	if burn_popt is not None:
		try:
			delta_burn = depolarising_medium_delta_ne_b_parallel(
				float(burn_popt[0]), turbulent_radius_pc, screen_scale_cm)
			if burn_perr is not None and burn_perr.size == 1 and np.isfinite(burn_perr[0]) and burn_popt[0] > 0:
				frac_err = float(burn_perr[0] / burn_popt[0])
				delta_burn_err = abs(delta_burn) * frac_err
				_print_and_store(f"    delta(n_e, B_parallel) = {delta_burn:.6e} ± {delta_burn_err:.6e} uG/cm^3 "
								  f"(R={turbulent_radius_pc:.3g} pc, l_screen={screen_scale_cm:.3e} cm)")
			else:
				_print_and_store(f"    delta(n_e, B_parallel) = {delta_burn:.6e} uG/cm^3 "
								  f"(R={turbulent_radius_pc:.3g} pc, l_screen={screen_scale_cm:.3e} cm)")
		except Exception as exc:
			_print_and_store(f"    delta(n_e, B_parallel): not computed ({exc})")

	if sigma_rm_thresh_snr is not None and burn_popt is not None:
		if np.isfinite(sigma_rm_thresh_snr):
			burn_measurable = bool(burn_popt[0] >= sigma_rm_thresh_snr)
			_print_and_store(f"    measurability (S/N-aware @ {freq_center_mhz:.2f} MHz): "
							  f"SNR_eff={pol_snr_eff:.2f}, nsigma={meas_nsigma:.1f}, "
							  f"threshold={sigma_rm_thresh_snr:.6f} rad/m^2, "
							  f"fitted={burn_popt[0]:.6f} -> {'measurable' if burn_measurable else 'not measurable'}")
		else:
			_print_and_store(f"    measurability (S/N-aware @ {freq_center_mhz:.2f} MHz): "
							  f"SNR_eff={pol_snr_eff:.2f} is too low for a {meas_nsigma:.1f}σ depolarisation detection")
	elif sigma_rm_thresh is not None and burn_popt is not None:
		burn_measurable = bool(burn_popt[0] >= sigma_rm_thresh)
		_print_and_store(f"    measurability (fallback e-fold @ {freq_center_mhz:.2f} MHz): "
						  f"threshold={sigma_rm_thresh:.6f} rad/m^2, "
						  f"fitted={burn_popt[0]:.6f} -> {'measurable' if burn_measurable else 'not measurable'}")

	if mod_popt is not None:
		if mod_perr is not None and mod_perr.size == 2:
			_print_and_store(f"  P_mod-Burn: P_i = {mod_popt[0]:.6f} ± {mod_perr[0]:.6f}, "
							  f"sigma_RM' = {mod_popt[1]:.6f} ± {mod_perr[1]:.6f} rad/m^2")
		else:
			_print_and_store(f"  P_mod-Burn: P_i = {mod_popt[0]:.6f}, sigma_RM' = {mod_popt[1]:.6f} rad/m^2")
	else:
		_print_and_store("  P_mod-Burn: fit failed")

	if mod_popt is not None:
		try:
			delta_mod = depolarising_medium_delta_ne_b_parallel(
				float(mod_popt[1]), turbulent_radius_pc, screen_scale_cm)
			if mod_perr is not None and mod_perr.size == 2 and np.isfinite(mod_perr[1]) and mod_popt[1] > 0:
				frac_err = float(mod_perr[1] / mod_popt[1])
				delta_mod_err = abs(delta_mod) * frac_err
				_print_and_store(f"    delta(n_e, B_parallel) = {delta_mod:.6e} ± {delta_mod_err:.6e} uG/cm^3 "
								  f"(R={turbulent_radius_pc:.3g} pc, l_screen={screen_scale_cm:.3e} cm)")
			else:
				_print_and_store(f"    delta(n_e, B_parallel) = {delta_mod:.6e} uG/cm^3 "
								  f"(R={turbulent_radius_pc:.3g} pc, l_screen={screen_scale_cm:.3e} cm)")
		except Exception as exc:
			_print_and_store(f"    delta(n_e, B_parallel): not computed ({exc})")

	if sigma_rm_thresh_snr is not None and mod_popt is not None:
		if np.isfinite(sigma_rm_thresh_snr):
			mod_measurable = bool(mod_popt[1] >= sigma_rm_thresh_snr)
			_print_and_store(f"    measurability (S/N-aware @ {freq_center_mhz:.2f} MHz): "
							  f"SNR_eff={pol_snr_eff:.2f}, nsigma={meas_nsigma:.1f}, "
							  f"threshold={sigma_rm_thresh_snr:.6f} rad/m^2, "
							  f"fitted={mod_popt[1]:.6f} -> {'measurable' if mod_measurable else 'not measurable'}")
		else:
			_print_and_store(f"    measurability (S/N-aware @ {freq_center_mhz:.2f} MHz): "
							  f"SNR_eff={pol_snr_eff:.2f} is too low for a {meas_nsigma:.1f}σ depolarisation detection")
	elif sigma_rm_thresh is not None and mod_popt is not None:
		mod_measurable = bool(mod_popt[1] >= sigma_rm_thresh)
		_print_and_store(f"    measurability (fallback e-fold @ {freq_center_mhz:.2f} MHz): "
						  f"threshold={sigma_rm_thresh:.6f} rad/m^2, "
						  f"fitted={mod_popt[1]:.6f} -> {'measurable' if mod_measurable else 'not measurable'}")

	if const_popt is not None:
		if const_perr is not None and const_perr.size == 1:
			_print_and_store(f"  P_const: P_i = {const_popt[0]:.6f} ± {const_perr[0]:.6f}")
		else:
			_print_and_store(f"  P_const: P_i = {const_popt[0]:.6f}")
	else:
		_print_and_store("  P_const: fit failed")

	if y_c is None:
		_print_and_store("  Circular fraction models: skipped (no valid V/I data)")
	else:
		#if circ_const_popt is not None:
		#	if circ_const_perr is not None and circ_const_perr.size == 1:
		#		_print_and_store(f"  mC const: C0 = {circ_const_popt[0]:.6f} ± {circ_const_perr[0]:.6f}")
		#	else:
		#		_print_and_store(f"  mC const: C0 = {circ_const_popt[0]:.6f}")
		#else:
		#	_print_and_store("  mC const: fit failed")

		if circ_lin_popt is not None:
			if circ_lin_perr is not None and circ_lin_perr.size == 2:
				_print_and_store(f"  mC linear: C0 = {circ_lin_popt[0]:.6f} ± {circ_lin_perr[0]:.6f}, "
								  f"C1 = {circ_lin_popt[1]:.6f} ± {circ_lin_perr[1]:.6f}")
			else:
				_print_and_store(f"  mC linear: C0 = {circ_lin_popt[0]:.6f}, C1 = {circ_lin_popt[1]:.6f}")
		else:
			_print_and_store("  mC linear: fit failed")

		#if circ_sin_popt is not None:
		#    if circ_sin_perr is not None and circ_sin_perr.size == 4:
		#        _print_and_store(f"  mC sinusoid: C0 = {circ_sin_popt[0]:.6f} ± {circ_sin_perr[0]:.6f}, "
		#                          f"A = {circ_sin_popt[1]:.6f} ± {circ_sin_perr[1]:.6f}, "
		#                          f"phi0 = {circ_sin_popt[2]:.6f} ± {circ_sin_perr[2]:.6f}, "
		#                          f"beta = {circ_sin_popt[3]:.6f} ± {circ_sin_perr[3]:.6f}")
		#    else:
		#        _print_and_store(f"  mC sinusoid: C0 = {circ_sin_popt[0]:.6f}, A = {circ_sin_popt[1]:.6f}, "
		#                          f"phi0 = {circ_sin_popt[2]:.6f}, beta = {circ_sin_popt[3]:.6f}")
		#else:
		#    _print_and_store("  mC sinusoid: fit failed")

	# Model comparison via BIC
	linear_lnz = {}
	if burn_y_fit is not None:
		linear_lnz['P_Burn'] = _log10_evidence_bic(y, burn_y_fit, 1, yerr)
	if mod_y_fit is not None:
		linear_lnz['P_mod-Burn'] = _log10_evidence_bic(y, mod_y_fit, 2, yerr)
	if const_y_fit is not None:
		linear_lnz['P_const'] = _log10_evidence_bic(y, const_y_fit, 1, yerr)

	if len(linear_lnz) > 0:
		_print_and_store("  Linear models ln evidence (BIC approximation):")
		for name, val in linear_lnz.items():
			_print_and_store(f"    {name}: ln(Z) ≈ {val:.6f}")
		if len(linear_lnz) >= 2:
			ranking = sorted(linear_lnz.items(), key=lambda item: item[1], reverse=True)
			best_name, best_val = ranking[0]
			second_name, second_val = ranking[1]
			delta = best_val - second_val
			strength = _trotta_strength(delta)
			_print_and_store(f"  Preferred linear model: {best_name} over {second_name} (ΔlnB={delta:.3f}, {strength})")

	best_linear_model = None
	if len(linear_lnz) > 0:
		best_linear_model = max(linear_lnz, key=linear_lnz.get)

	circular_lnz= {}
	if y_c is not None:
		if circ_const_y_fit is not None:
			circular_lnz['mC_const'] = _log10_evidence_bic(y_c, circ_const_y_fit, 1, yerr_c)
		if circ_lin_y_fit is not None:
			circular_lnz['mC_linear'] = _log10_evidence_bic(y_c, circ_lin_y_fit, 2, yerr_c)
		if circ_sin_y_fit is not None:
			circular_lnz['mC_sinusoid'] = _log10_evidence_bic(y_c, circ_sin_y_fit, 4, yerr_c)

	if len(circular_lnz) > 0:
		_print_and_store("  Circular models ln evidence (BIC approximation):")
		for name, val in circular_lnz.items():
			_print_and_store(f"    {name}: ln(Z) ≈ {val:.6f}")
		if len(circular_lnz) >= 2:
			ranking_c = sorted(circular_lnz.items(), key=lambda item: item[1], reverse=True)
			best_name_c, best_val_c = ranking_c[0]
			second_name_c, second_val_c = ranking_c[1]
			delta_c = best_val_c - second_val_c
			strength_c = _trotta_strength(delta_c)
			_print_and_store(f"  Preferred circular model: {best_name_c} over {second_name_c} (ΔlnB={delta_c:.3f}, {strength_c})")

	best_circular_model = None
	if len(circular_lnz) > 0:
		best_circular_model = max(circular_lnz, key=circular_lnz.get)

	import os as _os
	summary_txt = _os.path.splitext(output_file)[0] + "_fit_summary.txt"
	with open(summary_txt, 'w', encoding='utf-8') as summary_file:
		summary_file.write("\n".join(summary_lines) + "\n")
	print(f"  Fit summary saved to {summary_txt}")

	freq_model_mhz = np.linspace(np.nanmin(freq_mhz), np.nanmax(freq_mhz), 500)
	freq_model_hz = freq_model_mhz * 1e6
	x_model = (_c / freq_model_hz) ** 2

	# Main panel: Pi_L and Pi_V against frequency with the preferred model; lower panel:
	# Pi_L residuals from that model. Top axis gives lambda^2 (Burn's law is a function of lambda^4).
	col_l, col_v = "red", "blue"
	fig = plt.figure(figsize=pub_figsize(height_ratio=0.9))
	gs = GridSpec(2, 1, figure=fig, height_ratios=[3, 1], hspace=0)
	ax = fig.add_subplot(gs[0])
	ax_res = fig.add_subplot(gs[1], sharex=ax)
	ebkw = dict(fmt='o', markersize=2.5, elinewidth=0.6, capsize=0, alpha=0.5, zorder=5)

	y_best = None
	if burn_popt is not None and best_linear_model == 'P_Burn':
		y_burn = burn_model(x_model, *burn_popt)
		y_best = burn_model(x, *burn_popt)
		burn_label = r"Burn's law"
		ax.plot(freq_model_mhz, y_burn, color='k', linewidth=1.0, linestyle='-', label=burn_label, zorder=20)
		if burn_perr is not None and np.all(np.isfinite(burn_perr)):
			lo = burn_model(x_model, burn_popt[0] + burn_perr[0])
			hi = burn_model(x_model, max(burn_popt[0] - burn_perr[0], 0.0))
			ax.fill_between(freq_model_mhz, lo, hi, color='k', alpha=0.15, linewidth=0, zorder=19)

	if mod_popt is not None and best_linear_model == 'P_mod-Burn':
		y_mod = modified_burn_model(x_model, *mod_popt)
		y_best = modified_burn_model(x, *mod_popt)
		mod_label = r"$P_i\exp(-2\sigma_{\mathrm{RM}}^{\prime\,2}\lambda^4)$"
		ax.plot(freq_model_mhz, y_mod, color='k', linewidth=1.0, linestyle='-', label=mod_label, zorder=20)

	if const_popt is not None and best_linear_model == 'P_const':
		y_const = constant_model(x_model, *const_popt)
		y_best = constant_model(x, *const_popt)
		ax.plot(freq_model_mhz, y_const, color='k', linewidth=1.0, linestyle='-',
				label=r"$P_{\mathrm{const}}$", zorder=20)

	if yerr is not None:
		ax.errorbar(freq_mhz, y, yerr=yerr, color=col_l, ecolor=col_l, label=r'$\Pi_L$', **ebkw)
	else:
		ax.plot(freq_mhz, y, 'o', ms=2.5, color=col_l, label=r'$\Pi_L$', zorder=5)

	if y_c is not None and freq_c is not None:
		if yerr_c is not None:
			ax.errorbar(freq_c, y_c, yerr=yerr_c, color=col_v, ecolor=col_v, label=r'$\Pi_V$', **ebkw)
		else:
			ax.plot(freq_c, y_c, 'o', ms=2.5, color=col_v, label=r'$\Pi_V$', zorder=5)

	ax.set_ylabel('Polarisation fraction', fontsize=style['label'])
	ymax = np.nanmax(np.concatenate([y + (yerr if yerr is not None else 0), [1.0]]))
	ax.set_ylim(min(0.0, np.nanmin(y_c) - 0.05) if y_c is not None else 0.0, min(ymax + 0.05, 1.1))
	ax.legend(fontsize=style['legend'], loc='center right', frameon=False, handletextpad=0.3)
	ax.tick_params(axis='both', labelsize=style['tick'], labelbottom=False)

	# Top axis: lambda^2 in m^2
	_l2_ticks = np.array([0.08, 0.10, 0.12, 0.14, 0.16])
	_f_ticks = _c / np.sqrt(_l2_ticks) / 1e6
	ax_top = ax.twiny()
	ax_top.set_xlim(ax.get_xlim())
	_ok = (_f_ticks >= ax.get_xlim()[0]) & (_f_ticks <= ax.get_xlim()[1])
	ax_top.set_xticks(_f_ticks[_ok])
	ax_top.set_xticklabels([f"{v:.2f}" for v in _l2_ticks[_ok]])
	ax_top.set_xlabel(r'$\lambda^2$ [m$^2$]', fontsize=style['label'])
	ax_top.tick_params(axis='x', labelsize=style['tick'])
	ax_top.minorticks_off()

	if y_best is not None:
		res = y - y_best
		if yerr is not None:
			ax_res.errorbar(freq_mhz, res, yerr=yerr, color=col_l, ecolor=col_l, **ebkw)
		else:
			ax_res.plot(freq_mhz, res, 'o', ms=2.5, color=col_l)
		ax_res.axhline(0.0, color='k', linewidth=1.0)
		lim = np.nanmax(np.abs(res) + (yerr if yerr is not None else 0))
		ax_res.set_ylim(-1.1 * lim, 1.1 * lim)
	ax_res.set_ylabel('Resid.', fontsize=style['label'])
	ax_res.set_xlabel('Frequency [MHz]', fontsize=style['label'])
	ax_res.tick_params(axis='both', labelsize=style['tick'])
	fig.align_ylabels([ax, ax_res])

	_savefig(output_file, dpi=600, bbox_inches='tight')
	print(f"Burn-law fit plot saved to {output_file}")
	plt.close()

	return {
		"sigma_rm": float(burn_popt[0]) if burn_popt is not None else None,
		"sigma_rm_err": (
			float(burn_perr[0])
			if (burn_perr is not None and burn_perr.size == 1 and np.isfinite(burn_perr[0]))
			else None
		),
	}


def plot_polarisation_fraction_acf_ccf(
		fitter: RMFitter,
		output_file: str = 'polarisation_fraction_acf_ccf.png') -> None:
	"""Plot ACFs for L/I and V/I (computed on the original fractions), plus their cross-correlation on a common frequency grid.
	A linear trend is still shown as an overlay but ACF/CCF are computed from the raw interpolated fraction series.
	"""
	freq_hz = np.asarray(fitter.freq_hz, dtype=float)
	freq_mhz = freq_hz / 1e6
	stokes_i = np.asarray(fitter.stokes_i, dtype=float)
	stokes_q = np.asarray(fitter.stokes_q, dtype=float)
	stokes_u = np.asarray(fitter.stokes_u, dtype=float)
	stokes_v = None if fitter.stokes_v is None else np.asarray(fitter.stokes_v, dtype=float)

	valid = np.isfinite(freq_mhz) & np.isfinite(freq_hz) & (freq_hz > 0)
	valid &= np.isfinite(stokes_i) & (stokes_i > 0)
	valid &= np.isfinite(stokes_q) & np.isfinite(stokes_u)
	if stokes_v is not None:
		valid &= np.isfinite(stokes_v)

	if np.nansum(valid) < 8:
		print("Warning: insufficient valid points for fraction ACF/CCF diagnostic; skipping plot.")
		return

	x = np.asarray(freq_mhz[valid], dtype=float)
	order = np.argsort(x)
	x = x[order]
	q_frac = stokes_q[valid] / (stokes_i[valid] + 1e-10)
	u_frac = stokes_u[valid] / (stokes_i[valid] + 1e-10)
	l_frac = np.sqrt(stokes_q[valid] ** 2 + stokes_u[valid] ** 2) / (stokes_i[valid] + 1e-10)
	q_frac = np.asarray(q_frac, dtype=float)[order]
	u_frac = np.asarray(u_frac, dtype=float)[order]
	l_frac = np.asarray(l_frac, dtype=float)[order]
	v_frac = None if stokes_v is None else (stokes_v[valid] / (stokes_i[valid] + 1e-10))[order]

	n_grid = int(min(512, max(64, 4 * x.size)))
	grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), n_grid)
	q_grid = np.interp(grid, x, q_frac)
	u_grid = np.interp(grid, x, u_frac)
	l_grid = np.interp(grid, x, l_frac)
	v_grid = np.interp(grid, x, v_frac) if v_frac is not None else None

	def _detrend(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
		coeffs = np.polyfit(grid, values, deg=1)
		trend = np.polyval(coeffs, grid)
		resid = values - trend
		resid = resid - np.nanmean(resid)
		return resid, trend

	def _norm_acf(values: np.ndarray) -> np.ndarray:
		centered = values - np.nanmean(values)
		corr = np.correlate(centered, centered, mode='full')
		mid = corr.size // 2
		denom = corr[mid]
		if not np.isfinite(denom) or denom <= 0:
			return np.full_like(corr, np.nan, dtype=float)
		return corr / denom

	def _norm_ccf(left: np.ndarray, right: np.ndarray) -> np.ndarray:
		left_c = left - np.nanmean(left)
		right_c = right - np.nanmean(right)
		corr = np.correlate(left_c, right_c, mode='full')
		denom = np.sqrt(np.nansum(left_c ** 2) * np.nansum(right_c ** 2))
		if not np.isfinite(denom) or denom <= 0:
			return np.full_like(corr, np.nan, dtype=float)
		return corr / denom

	q_resid, q_trend = _detrend(q_grid)
	u_resid, u_trend = _detrend(u_grid)
	l_resid, l_trend = _detrend(l_grid)
	v_resid = v_trend = None
	if v_grid is not None:
		v_resid, v_trend = _detrend(v_grid)

	dx = float(grid[1] - grid[0]) if grid.size > 1 else 1.0
	lags = np.arange(-grid.size + 1, grid.size, dtype=float) * dx
	acf_q = _norm_acf(q_resid)
	acf_u = _norm_acf(u_resid)
	acf_l = _norm_acf(l_resid)
	acf_v = _norm_acf(v_resid) if v_resid is not None else None
	ccf_qu = _norm_ccf(q_resid, u_resid)
	ccf_lv = _norm_ccf(l_resid, v_resid) if v_resid is not None else None


	if acf_l.size != lags.size:
		print("Warning: unexpected ACF size mismatch; skipping fraction ACF/CCF plot.")
		return

	conf = 1.96 / np.sqrt(grid.size)

	style = plot_style()
	fig, axes = plt.subplots(
		3,
		1,
		figsize=pub_figsize(height_ratio=1.05),
		sharex=False,
	)

	axes[0].axhline(0.0, color='0.7', linewidth=1.0, linestyle=':')
	axes[0].plot(grid, q_grid, color='#6a3d9a', linewidth=style['line'], label='Q/I')
	axes[0].plot(grid, u_grid, color='#ff7f00', linewidth=style['line'], label='U/I')
	axes[0].plot(grid, q_trend, color='#6a3d9a', linewidth=style['line'], linestyle='--', alpha=0.45, label='Q/I trend')
	axes[0].plot(grid, u_trend, color='#ff7f00', linewidth=style['line'], linestyle='--', alpha=0.45, label='U/I trend')
	axes[0].set_ylabel('Q/I, U/I', fontsize=style['label'])
	axes[0].legend(fontsize=style['legend'], loc='best')
	axes[0].grid(True, alpha=0.3)
	axes[0].tick_params(axis='both', labelsize=style['tick'])

	axes[1].axhline(0.0, color='0.7', linewidth=1.0, linestyle=':')
	if v_grid is not None and v_resid is not None and v_trend is not None:
		axes[1].plot(grid, l_grid, color='r', linewidth=style['line'], label=r'$\Pi_L$')
		axes[1].plot(grid, v_grid, color='b', linewidth=style['line'], label=r'$\Pi_V$')
		axes[1].plot(grid, l_trend, color='r', linewidth=style['line'], linestyle='--', alpha=0.45, label='L/I trend')
		axes[1].plot(grid, v_trend, color='b', linewidth=style['line'], linestyle='--', alpha=0.45, label='V/I trend')
		axes[1].set_ylabel('L/I, V/I', fontsize=style['label'])
		axes[1].legend(fontsize=style['legend'], loc='best')
	else:
		axes[1].plot(grid, l_grid, color='r', linewidth=style['line'], label=r'$\Pi_L$')
		axes[1].plot(grid, l_trend, color='r', linewidth=style['line'], linestyle='--', alpha=0.45, label='L/I trend')
		axes[1].text(0.02, 0.88, 'No valid V/I data', ha='left', va='top', transform=axes[1].transAxes)
		axes[1].set_ylabel(r'$\Pi_L$', fontsize=style['label'])
	axes[1].grid(True, alpha=0.3)
	axes[1].tick_params(axis='both', labelsize=style['tick'])

	axes[2].axhline(0.0, color='0.7', linewidth=1.0, linestyle=':')
	axes[2].plot(lags, acf_q, color='#6a3d9a', linewidth=style['line'], label='ACF Q/I')
	axes[2].plot(lags, acf_u, color='#ff7f00', linewidth=style['line'], label='ACF U/I')
	axes[2].plot(lags, acf_l, color='r', linewidth=style['line'], label='ACF L/I')
	axes[2].axhline(conf, color='0.4', linestyle=':', linewidth=1.0, label='95% band')
	axes[2].axhline(-conf, color='0.4', linestyle=':', linewidth=1.0)
	if acf_v is not None:
		axes[2].plot(lags, acf_v, color='b', linewidth=style['line'], label='ACF V/I')
	if ccf_qu is not None:
		axes[2].plot(lags, ccf_qu, color='#4d4d4d', linewidth=style['line'], linestyle='--', label='CCF Q/I vs U/I')
	if ccf_lv is not None:
		axes[2].plot(lags, ccf_lv, color='k', linewidth=style['line'], linestyle='--', label='CCF L/I vs V/I')
	axes[2].set_xlabel(r'Lag in Frequency [MHz]', fontsize=style['label'])
	axes[2].set_ylabel('Correlation', fontsize=style['label'])
	axes[2].grid(True, alpha=0.3)
	axes[2].legend(fontsize=style['legend'], loc='best')
	axes[2].tick_params(axis='both', labelsize=style['tick'])

	plt.tight_layout()
	import os as _os
	stem, ext = _os.path.splitext(output_file)
	out_file = output_file if ext else f"{output_file}.png"
	_savefig(out_file, dpi=600, bbox_inches='tight')
	print(f"Polarisation fraction correlation plot saved to {out_file}")
	plt.close()
