"""
sigma_RM / |RM| vs tau correlation plots.

Implements the Feng+ (2022) comparison sample of FRBs with measured
rotation-measure dispersion (sigma_RM) and scattering timescale (tau), adds an
optional burst of your own, and over-plots two linear (power-law) fits:

	* one to the Feng+ (2022) sample only
	* one to the combined Feng + your data set

Fits are performed in log-log space. For the sigma_RM panel the fit follows
the convention of Feng+ (2022), who regress tau on sigma_RM and report
tau ~ sigma_RM^0.81: we fit ln(tau) = a + b*ln(sigma_RM). The FRB 121102
upper limit is plotted but excluded from the regression. The |RM| panel uses
a direct regression of |RM| on sigma_RM. Slopes / intercepts (with
uncertainties) are reported and annotated on the figure.

Reference samples combined into the fit/plot: Feng+ (2022), Uttarkar+
(2024/2026), and Pandhi+ (2026) [FRB 20220529A].

The plotting follows the FRBop publication conventions: pub_figsize,
set_pub_style, IBM_PALETTE and the _savefig wrapper used across the rmop
module.

The terminal output includes a complete observer-frame table showing the
input values and frequency-rescaled tau values. The host-frame wrapper
additionally prints a complete table containing the Galactic foreground
correction and all rest-frame quantities.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from frbop.utils.plotting import IBM_PALETTE, pub_figsize

from ..constants import plot_style
from ..plotting import _savefig
from .galactic_rm import (
	DEFAULT_SCATTER_WARN_THRESHOLD,
	DEFAULT_SKYMAP_DIR,
	SpiceRacsSkymaps,
	host_frame_correct_sample,
	host_frame_correct_source,
)
from .host_frame import _rm_host_err, filter_reliable_foreground, rm_host_significance
from .samples import FENG2022_SAMPLE, PANDHI2026_SAMPLE, UTTARKAR2024_SAMPLE, UTTARKAR2026_SAMPLE
from .tables import _print_host_frame_table, _print_observer_frame_table


def _asym(lo, hi):
	"""Return a symmetric error from asymmetric low/high errors."""
	if lo is not None and hi is not None:
		return (float(lo) + float(hi)) / 2.0
	if lo is not None:
		return float(lo)
	if hi is not None:
		return float(hi)
	return None


def _append_simple_group(
	out: List[Dict],
	group: str,
	rlist: List[Dict],
) -> None:
	"""Append a sample using symmetric errors."""
	for r in rlist:
		out.append(
			{
				"name": r["name"],
				"group": group,
				"nu_centre": r.get("nu_centre", 1300.0),
				"sigma_rm": r.get("sigma_rm"),
				"sigma_rm_err": r.get("sigma_rm_err"),
				"sigma_rm_upper": None,
				"rm": r.get("rm"),
				"rm_err": r.get("rm_err"),
				"tau": r.get("tau"),
				"tau_err": r.get("tau_err"),
				"ra": r.get("ra"),
				"dec": r.get("dec"),
				"z": r.get("z"),
			}
		)


def _unified_sources() -> List[Dict]:
	"""Flatten all reference samples into a common schema."""
	out: List[Dict] = []

	_append_simple_group(out, "feng", FENG2022_SAMPLE)
	_append_simple_group(out, "pandhi2026", PANDHI2026_SAMPLE)

	for grp, rlist in (
		("uttarkar2024", UTTARKAR2024_SAMPLE),
		("uttarkar2026", UTTARKAR2026_SAMPLE),
	):
		for r in rlist:
			sig = r.get("sigma_rm")

			sig_err = (
				_asym(
					r.get("sigma_rm_err_low"),
					r.get("sigma_rm_err_high"),
				)
				if sig is not None
				else None
			)

			tau = r.get("tau")

			out.append(
				{
					"name": r["name"],
					"group": grp,
					"nu_centre": r.get("nu_centre", 1300.0),
					"sigma_rm": sig,
					"sigma_rm_err": sig_err,
					"sigma_rm_upper": (
						r.get("sigma_rm_upper")
						if sig is None
						else None
					),
					"rm": r.get("rm"),
					"rm_err": r.get("rm_err"),
					"tau": tau,
					"tau_err": (
						_asym(
							r.get("tau_err_low"),
							r.get("tau_err_high"),
						)
						if tau is not None
						else None
					),
					"ra": r.get("ra"),
					"dec": r.get("dec"),
					"z": r.get("z"),
				}
			)

	return out


def feng2022_sample() -> List[Dict]:
	"""Return the unified reference sample."""
	return _unified_sources()


def _extract(sample: List[Dict]) -> Tuple[np.ndarray, ...]:
	"""Split a sample into parallel arrays of raw values."""
	names = [r["name"] for r in sample]
	group = np.array([r.get("group", "feng") for r in sample])

	rm = np.array(
		[r["rm"] if r["rm"] is not None else np.nan for r in sample],
		dtype=float,
	)

	rm_err = np.array(
		[r["rm_err"] if r.get("rm_err") is not None else np.nan for r in sample],
		dtype=float,
	)

	sigma_rm = np.array(
		[
			r["sigma_rm"] if r["sigma_rm"] is not None else np.nan
			for r in sample
		],
		dtype=float,
	)

	sigma_rm_err = np.array(
		[
			r["sigma_rm_err"]
			if r["sigma_rm_err"] is not None
			else np.nan
			for r in sample
		],
		dtype=float,
	)

	sigma_rm_upper = np.array(
		[
			r["sigma_rm_upper"]
			if r["sigma_rm_upper"] is not None
			else np.nan
			for r in sample
		],
		dtype=float,
	)

	has_rm = np.array(
		[r["rm"] is not None for r in sample],
		dtype=bool,
	)

	tau = np.array(
		[r["tau"] if r["tau"] is not None else np.nan for r in sample],
		dtype=float,
	)

	tau_err = np.array(
		[
			r["tau_err"] if r["tau_err"] is not None else np.nan
			for r in sample
		],
		dtype=float,
	)

	nu_centre = np.array(
		[r.get("nu_centre", 1300.0) for r in sample],
		dtype=float,
	)

	return (
		names,
		group,
		rm,
		rm_err,
		sigma_rm,
		sigma_rm_err,
		sigma_rm_upper,
		has_rm,
		tau,
		tau_err,
		nu_centre,
	)


def _tau_arrays(
	tau: np.ndarray,
	tau_err: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Resolve negative tau values into positive upper limits."""
	upper = tau < 0
	t = np.where(upper, -tau, tau)
	t_err = np.where(upper, np.nan, tau_err)
	return t, t_err, upper


def _linear(
	logx: np.ndarray,
	a: float,
	b: float,
) -> np.ndarray:
	"""Linear model in log space: ln(y) = a + b*ln(x)."""
	return a + b * logx


def _loglog_fit(
	x: np.ndarray,
	y: np.ndarray,
	yerr: Optional[np.ndarray] = None,
) -> Optional[Dict[str, float]]:
	"""
	Fit ln(y) = a + b*ln(x).

	When y errors are available and positive, they are propagated into
	fractional log-space errors and used as weights.
	"""
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=float)

	finite = (
		np.isfinite(x)
		& (x > 0)
		& np.isfinite(y)
		& (y > 0)
	)

	if np.nansum(finite) < 2:
		return None

	logx = np.log(x[finite])
	logy = np.log(y[finite])

	sigma = None

	if yerr is not None:
		yerr = np.asarray(yerr, dtype=float)[finite]
		frac = yerr / y[finite]
		ok = np.isfinite(frac) & (frac > 0)

		if np.any(ok):
			sigma = np.ones_like(logy)
			sigma[ok] = frac[ok]
			sigma[~ok] = 10.0

	try:
		if sigma is not None:
			popt, pcov = curve_fit(
				_linear,
				logx,
				logy,
				p0=[0.0, 1.0],
				sigma=sigma,
				absolute_sigma=False,
				maxfev=20000,
			)
		else:
			popt, pcov = curve_fit(
				_linear,
				logx,
				logy,
				p0=[0.0, 1.0],
				maxfev=20000,
			)
	except Exception:
		return None

	perr = np.sqrt(np.diag(pcov))

	return {
		"a": float(popt[0]),
		"b": float(popt[1]),
		"a_err": float(perr[0]),
		"b_err": float(perr[1]),
	}


def _logrange(
	vals: np.ndarray,
	pad: float = 0.3,
) -> Tuple[float, float]:
	"""Decade-padded log limits for positive values."""
	vals = np.asarray(vals, dtype=float)
	finite = vals[np.isfinite(vals) & (vals > 0)]

	if finite.size == 0:
		return 1e-3, 1e3

	return (
		float(np.nanmin(finite) * 10 ** (-pad)),
		float(np.nanmax(finite) * 10 ** pad),
	)


def _fit_summary(
	tag: str,
	fit: Optional[Dict[str, float]],
	lines: List[str],
	tau_first: bool = False,
	absrm_first: bool = False,
) -> None:
	if fit is None:
		lines.append(f"  {tag}: fit failed / insufficient points")
		return

	if np.isfinite(fit["b_err"]):
		if tau_first:
			lines.append(
				f"  {tag}: tau ~ sigma_RM^{fit['b']:.3f} "
				f"± {fit['b_err']:.3f} "
				f"(a = {fit['a']:.3f} ± {fit['a_err']:.3f})"
			)
		elif absrm_first:
			lines.append(
				f"  {tag}: |RM| ~ sigma_RM^{fit['b']:.3f} "
				f"± {fit['b_err']:.3f} "
				f"(a = {fit['a']:.3f} ± {fit['a_err']:.3f})"
			)
		else:
			lines.append(
				f"  {tag}: b = {fit['b']:.3f} ± {fit['b_err']:.3f} "
				f"(a = {fit['a']:.3f} ± {fit['a_err']:.3f})"
			)
	else:
		if tau_first:
			lines.append(
				f"  {tag}: tau ~ sigma_RM^{fit['b']:.3f} "
				f"(a = {fit['a']:.3f})"
			)
		elif absrm_first:
			lines.append(
				f"  {tag}: |RM| ~ sigma_RM^{fit['b']:.3f} "
				f"(a = {fit['a']:.3f})"
			)
		else:
			lines.append(
				f"  {tag}: b = {fit['b']:.3f} "
				f"(a = {fit['a']:.3f})"
			)


def _slope_text(
	fit: Optional[Dict[str, float]],
	tag: str,
	tau_first: bool,
	absrm_first: bool = False,
) -> Optional[str]:
	"""Format a slope annotation."""
	if fit is None:
		return None

	prefix = tag

	if tau_first:
		prefix += r"$\tau \propto \sigma_{\mathrm{RM}}^{"
	elif absrm_first:
		prefix += r"$|\mathrm{RM}| \propto \sigma_{\mathrm{RM}}^{"
	else:
		prefix += "$b = "

	if np.isfinite(fit["b_err"]):
		if tau_first or absrm_first:
			return (
				prefix
				+ f"{fit['b']:.2f} \\pm {fit['b_err']:.2f}"
				+ "}$"
			)
		return prefix + f"{fit['b']:.2f} \\pm {fit['b_err']:.2f}$"

	if tau_first or absrm_first:
		return prefix + f"{fit['b']:.2f}" + "}$"

	return prefix + f"{fit['b']:.2f}$"


def _annotate_slope(
	ax,
	text: Optional[str],
	color: str,
	yfrac: float,
	style: Dict,
) -> None:
	"""Add an annotation box to an axis."""
	if text is None:
		return

	ax.text(
		0.04,
		yfrac,
		text,
		transform=ax.transAxes,
		fontsize=9,
		color=color,
		va="top",
		bbox=dict(
			boxstyle="round,pad=0.25",
			fc="white",
			ec="none",
			alpha=0.75,
		),
	)


_GROUP_STYLE = (
	("feng", IBM_PALETTE[0], "Feng+ (2022)"),
	("uttarkar2024", IBM_PALETTE[1], "Uttarkar+ (2024)"),
	("uttarkar2026", IBM_PALETTE[3], "Uttarkar+ (2026)"),
	("pandhi2026", "#009E73", "Pandhi+ (2026)"),
)


def plot_rm_tau_correlation(
	sigma_rm: float,
	sigma_rm_err: float,
	rm: float,
	tau: float,
	tau_err: Optional[float] = None,
    rm_err: Optional[float] = None,
	sample: Optional[List[Dict]] = None,
	output_file: str = "rm_tau_correlation.png",
	name: str = "This work",
	freq_mhz: Optional[float] = None,
	ref_freq_mhz: float = 1300.0,
	scattering_index: Optional[float] = None,
	scattering_index_err: Optional[float] = None,
	label_suffix: str = "",
	exclude_upper_limits: bool = False,
	print_table: bool = True,
) -> Dict:
	"""
	Plot tau vs sigma_RM (top) and |RM| vs sigma_RM (bottom).

	Reference tau values are rescaled from their central observing frequency
	to ref_freq_mhz using alpha = -4.

	The user's tau is rescaled from freq_mhz using scattering_index, defaulting
	to -4 when no index is supplied.
	"""
	if sample is None:
		sample = feng2022_sample()

	if tau <= 0:
		raise ValueError("tau must be > 0 (log-scale axes)")

	if sigma_rm <= 0:
		raise ValueError("sigma_rm must be > 0 (log-scale axes)")

	if rm == 0:
		raise ValueError("rm must be non-zero (|RM| axis is log-scale)")

	(
		names,
		group,
		rm_arr,
		rm_err_arr,
		sigma_rm_arr,
		sigma_rm_err_arr,
		sigma_rm_upper,
		has_rm,
		tau_raw,
		tau_err_raw,
		nu_centre,
	) = _extract(sample)

	# Make table rows before modifying the plotting arrays.
	table_rows = [dict(src) for src in sample]

	for row in table_rows:
		row["rm_obs"] = row.get("rm")
		row["rm_err_obs"] = row.get("rm_err")
		row["sigma_rm_obs"] = row.get("sigma_rm")
		row["sigma_rm_err_obs"] = row.get("sigma_rm_err")
		row["tau_obs"] = row.get("tau")
		row["tau_err_obs"] = row.get("tau_err")

	# Reference-sample frequency rescaling.
	ref_alpha = -4.0
	ref_scale = (ref_freq_mhz / nu_centre) ** ref_alpha

	tau_raw = np.where(
		np.isfinite(tau_raw),
		tau_raw * ref_scale,
		tau_raw,
	)
	tau_err_raw = tau_err_raw * ref_scale

	taus, taus_err, upper = _tau_arrays(
		tau_raw,
		tau_err_raw,
	)

	for row, used_tau, used_err in zip(
		table_rows,
		taus,
		taus_err,
	):
		row["tau_used"] = (
			float(used_tau) if np.isfinite(used_tau) else None
		)
		row["tau_used_err"] = (
			float(used_err) if np.isfinite(used_err) else None
		)

	# Rescale the user burst tau.
	user_tau_input = tau
	user_tau_err_input = tau_err

	if freq_mhz is not None and freq_mhz != ref_freq_mhz:
		if freq_mhz <= 0 or ref_freq_mhz <= 0:
			raise ValueError("frequencies must be > 0 (MHz)")

		alpha = (
			-4.0
			if scattering_index is None
			else scattering_index
		)

		scale = (ref_freq_mhz / freq_mhz) ** alpha

		tau = tau * scale

		if tau_err is not None and tau_err > 0:
			frac_tau = tau_err / user_tau_input
			frac_alpha = np.log(ref_freq_mhz / freq_mhz) * (
				scattering_index_err
				if scattering_index_err is not None
				else 0.0
			)

			tau_err = tau * np.sqrt(
				frac_tau**2 + frac_alpha**2
			)

	user_row = {
		"name": name,
		"group": "user",
		"nu_centre": ref_freq_mhz,
		"rm_obs": rm,
		"rm_err_obs": rm_err_arr[-1]
		if rm_err_arr.size
		else None,
		"rm": rm,
		"rm_err": None,
		"sigma_rm_obs": sigma_rm,
		"sigma_rm_err_obs": sigma_rm_err,
		"sigma_rm": sigma_rm,
		"sigma_rm_err": sigma_rm_err,
		"sigma_rm_upper": None,
		"tau_obs": user_tau_input,
		"tau_err_obs": user_tau_err_input,
		"tau_used": tau,
		"tau_used_err": tau_err,
	}

	# Append the user burst.
	names = names + [name]
	group = np.append(group, "user")
	rm_arr = np.append(rm_arr, rm)
	rm_err_arr = np.append(
		rm_err_arr,
		np.nan if rm_err is None else rm_err,
	)
	sigma_rm_arr = np.append(sigma_rm_arr, sigma_rm)
	sigma_rm_err_arr = np.append(sigma_rm_err_arr, sigma_rm_err)
	sigma_rm_upper = np.append(sigma_rm_upper, np.nan)
	has_rm = np.append(has_rm, True)

	taus = np.append(taus, tau)
	taus_err = np.append(
		taus_err,
		tau_err if tau_err is not None else np.nan,
	)
	upper = np.append(upper, False)

	tau_raw = np.append(tau_raw, tau)
	tau_err_raw = np.append(
		tau_err_raw,
		tau_err if tau_err is not None else np.nan,
	)
	nu_centre = np.append(nu_centre, ref_freq_mhz)

	table_rows.append(user_row)

	# User is always retained by the normal input validation.
	user_mask = np.zeros_like(taus, dtype=bool)
	if len(user_mask) > 0:
		user_mask[-1] = True

	abs_rm = np.abs(rm_arr)

	# ---- Fits -------------------------------------------------------------

	has_tau = np.isfinite(taus) & (taus > 0)
	sig_det = np.isfinite(sigma_rm_arr) & (sigma_rm_arr > 0)

	feng_g = group == "feng"

	# ---- Upper-limit exclusion (per panel) --------------------------------

	# The tau panel needs a sigma_RM detection and a tau detection; the
	# |RM| panel does not use tau at all, so a missing or limiting tau
	# must not remove a source from it. The exclusion is therefore
	# applied when plotting, not by discarding rows up front, so both
	# panels keep every source they can actually show.
	tau_usable = (
		sig_det
		& np.isfinite(tau_raw)
		& (tau_raw > 0)
	)

	drop_mask = {
		0: np.zeros(taus.shape, dtype=bool),
		1: np.zeros(taus.shape, dtype=bool),
	}

	if exclude_upper_limits:
		drop_mask[0] = ~tau_usable
		drop_mask[1] = ~sig_det

	# Sigma_RM / tau:
	# tau upper limits are plotted but excluded from the regression.
	sigma_fit_members = (
		has_tau
		& sig_det
		& ~upper
	)

	feng_sigma = sigma_fit_members & feng_g

	feng_sigma_fit = (
		_loglog_fit(
			sigma_rm_arr[feng_sigma],
			taus[feng_sigma],
		)
		if np.any(feng_sigma)
		else None
	)

	all_sigma_fit = _loglog_fit(
		sigma_rm_arr[sigma_fit_members],
		taus[sigma_fit_members],
	)

	# |RM| / sigma_RM.
	absrm_fit_members = (
		has_rm
		& np.isfinite(abs_rm)
		& (abs_rm > 0)
		& sig_det
	)

	feng_absrm = absrm_fit_members & feng_g

	feng_absrm_fit = (
		_loglog_fit(
			sigma_rm_arr[feng_absrm],
			abs_rm[feng_absrm],
		)
		if np.any(feng_absrm)
		else None
	)

	all_absrm_fit = _loglog_fit(
		sigma_rm_arr[absrm_fit_members],
		abs_rm[absrm_fit_members],
	)

	# ---- Terminal summary -------------------------------------------------

	summary: List[str] = [
		"RM vs tau correlation fit summary:"
	]

	_fit_summary(
		"Feng only sigma_RM ",
		feng_sigma_fit,
		summary,
		tau_first=True,
	)
	_fit_summary(
		"All data sigma_RM  ",
		all_sigma_fit,
		summary,
		tau_first=True,
	)
	_fit_summary(
		"Feng only |RM|     ",
		feng_absrm_fit,
		summary,
		absrm_first=True,
	)
	_fit_summary(
		"All data |RM|      ",
		all_absrm_fit,
		summary,
		absrm_first=True,
	)

	for line in summary:
		print(line)

	# ---- Figure -----------------------------------------------------------

	style = plot_style()

	sig_is_upper = np.isfinite(sigma_rm_upper)

	sig_plot = np.where(
		sig_is_upper,
		sigma_rm_upper,
		sigma_rm_arr,
	)

	sigma_lim = _logrange(sig_plot)

	fig_w, _ = pub_figsize(
		height_ratio=1.0,
		ncol=2,
	)

	fig, axes = plt.subplots(
		2,
		1,
		sharex=True,
		figsize=(fig_w, fig_w * 0.62 * 2),
	)

	fig.subplots_adjust(
		left=0.16,
		right=0.97,
		top=0.96,
		bottom=0.14,
		hspace=0.08,
	)

	_tau_sub = (
		r"\tau"
		if not label_suffix
		else rf"\tau_{{\mathrm{{{label_suffix}}}}}"
	)

	_rm_sub = (
		r"|\mathrm{RM}|"
		if not label_suffix
		else rf"|\mathrm{{RM}}_{{\mathrm{{{label_suffix}}}}}|"
	)

	_sigma_sub = (
		r"\sigma_{\mathrm{RM}}"
		if not label_suffix
		else rf"\sigma_{{\mathrm{{RM}},\mathrm{{{label_suffix}}}}}"
	)

	panels = [
		(
			0,
			taus,
			taus_err,
			_logrange(taus),
			rf"${_tau_sub}$ [ms]",
			feng_sigma_fit,
			all_sigma_fit,
			True,
			False,
		),
		(
			1,
			abs_rm,
			None,
			_logrange(abs_rm),
			rf"${_rm_sub}$ [rad m$^{{-2}}$]",
			feng_absrm_fit,
			all_absrm_fit,
			False,
			True,
		),
	]

	for (
		idx,
		y,
		yerr,
		y_lim,
		ylabel,
		feng_fit,
		all_fit,
		tau_first,
		absrm_first,
	) in panels:

		ax = axes[idx]
		feng = ~user_mask

		need_tau = idx == 0

		if need_tau:
			has_xy = (
				np.isfinite(y)
				& np.isfinite(taus)
			)
		else:
			has_xy = has_rm & np.isfinite(y)

		ref = feng & has_xy & ~drop_mask[idx]

		for grp, grp_color, grp_label in _GROUP_STYLE:
			sig_det_mask = (
				ref
				& (group == grp)
				& ~sig_is_upper
				& np.isfinite(sigma_rm_arr)
				& (sigma_rm_arr > 0)
			)

			sig_up = (
				ref
				& (group == grp)
				& sig_is_upper
				& (sigma_rm_upper > 0)
			)

			tau_up_det = (
				sig_det_mask
				& upper
				& need_tau
			)

			tau_up_sigu = (
				sig_up
				& upper
				& need_tau
			)

			sig_det_plot = sig_det_mask & (
				~upper | (not need_tau)
			)

			sig_up_plot = sig_up & (
				~upper | (not need_tau)
			)

			if np.any(sig_det_plot):
				ax.errorbar(
					sigma_rm_arr[sig_det_plot],
					y[sig_det_plot],
					xerr=(
						sigma_rm_err_arr[sig_det_plot]
						if np.all(
							np.isfinite(
								sigma_rm_err_arr[sig_det_plot]
							)
						)
						else None
					),
					yerr=(
						yerr[sig_det_plot]
						if (
							yerr is not None
							and np.all(
								np.isfinite(
									yerr[sig_det_plot]
								)
							)
						)
						else None
					),
					fmt="o",
					ms=6,
					color=grp_color,
					markeredgecolor="white",
					markeredgewidth=0.8,
					ecolor="0.4",
					elinewidth=1,
					capsize=2.5,
					zorder=3,
					label=grp_label if idx == 0 else None,
				)

			if np.any(sig_up_plot):
				ax.errorbar(
					sigma_rm_upper[sig_up_plot],
					y[sig_up_plot],
					fmt="<",
					ms=6,
					color=grp_color,
					markeredgecolor="white",
					markeredgewidth=0.5,
					ecolor="0.4",
					elinewidth=1,
					capsize=2.5,
					zorder=3,
				)

			if np.any(tau_up_det):
				ax.errorbar(
					sigma_rm_arr[tau_up_det],
					y[tau_up_det],
					fmt="v",
					ms=6,
					color=grp_color,
					markeredgecolor="white",
					markeredgewidth=0.5,
					zorder=3,
				)

			if np.any(tau_up_sigu):
				ax.errorbar(
					sigma_rm_upper[tau_up_sigu],
					y[tau_up_sigu],
					fmt="v",
					ms=6,
					color=grp_color,
					markeredgecolor="white",
					markeredgewidth=0.5,
					zorder=3,
				)

		if np.any(user_mask):
			user_yerr = None

			if yerr is not None:
				user_yerr_values = yerr[user_mask]
				if np.all(np.isfinite(user_yerr_values)):
					user_yerr = user_yerr_values

			ax.errorbar(
				sigma_rm_arr[user_mask],
				y[user_mask],
				xerr=sigma_rm_err_arr[user_mask],
				yerr=user_yerr,
				marker=(10, 1, 0),
				ms=8,
				color=IBM_PALETTE[-1],
				markeredgecolor="white",
				markeredgewidth=0.5,
				ecolor="0.4",
				elinewidth=1,
				capsize=2.5,
				zorder=4,
				label=name,
			)

		grid_x = np.logspace(
			np.log10(sigma_lim[0]),
			np.log10(sigma_lim[1]),
			400,
		)

		if feng_fit is not None:
			line_y = np.exp(
				_linear(
					np.log(grid_x),
					feng_fit["a"],
					feng_fit["b"],
				)
			)

			ax.plot(
				grid_x,
				line_y,
				color="0.35",
				lw=style["line"],
				ls="--",
				zorder=2,
			)

			_annotate_slope(
				ax,
				_slope_text(
					feng_fit,
					"Feng+ (2022): ",
					tau_first,
					absrm_first,
				),
				"0.35",
				0.88,
				style,
			)

		if all_fit is not None:
			line_y = np.exp(
				_linear(
					np.log(grid_x),
					all_fit["a"],
					all_fit["b"],
				)
			)

			lo_y = np.exp(
				_linear(
					np.log(grid_x),
					all_fit["a"] - all_fit["a_err"],
					all_fit["b"] - all_fit["b_err"],
				)
			)

			hi_y = np.exp(
				_linear(
					np.log(grid_x),
					all_fit["a"] + all_fit["a_err"],
					all_fit["b"] + all_fit["b_err"],
				)
			)

			ax.fill_between(
				grid_x,
				lo_y,
				hi_y,
				color=IBM_PALETTE[2],
				alpha=0.15,
				zorder=1,
			)

			ax.plot(
				grid_x,
				line_y,
				color=IBM_PALETTE[2],
				lw=style["line"],
				ls="-",
				zorder=2,
			)

			_annotate_slope(
				ax,
				_slope_text(
					all_fit,
					"",
					tau_first,
					absrm_first,
				),
				IBM_PALETTE[2],
				0.70,
				style,
			)

		ax.set_xscale("log")
		ax.set_yscale("log")
		ax.set_xlim(*sigma_lim)
		ax.set_ylim(*y_lim)

		ax.grid(
			True,
			which="major",
			alpha=0.3,
		)

		ax.tick_params(
			axis="both",
			labelsize=style["tick"],
		)

		ax.set_ylabel(
			ylabel,
			fontsize=style["label"],
		)

		if idx == 0:
			ax.legend(
				fontsize=style["legend"],
				loc="best",
			)

		if idx == 1:
			ax.set_xlabel(
				rf"${_sigma_sub}$ [rad m$^{{-2}}$]",
				fontsize=style["label"],
			)

	_savefig(
		output_file,
		dpi=600,
		bbox_inches="tight",
	)

	print(
		f"RM-tau correlation plot saved to {output_file}"
	)

	plt.close(fig)

	if print_table:
		_print_observer_frame_table(table_rows)

	return {
		"x": taus,
		"xerr": taus_err,
		"sigma_rm": sigma_rm_arr,
		"sigma_rm_err": sigma_rm_err_arr,
		"abs_rm": abs_rm,
		"upper": upper,
		"user_mask": user_mask,
		"names": names,
		"feng_sigma_fit": feng_sigma_fit,
		"all_sigma_fit": all_sigma_fit,
		"feng_absrm_fit": feng_absrm_fit,
		"all_absrm_fit": all_absrm_fit,
	}


# ---------------------------------------------------------------------------
# Host-frame correction
# ---------------------------------------------------------------------------


def plot_rm_tau_correlation_host_frame(
	sigma_rm: float,
	sigma_rm_err: float,
	rm: float,
	tau: float,
	ra: float,
	dec: float,
	z: float,
	tau_err: Optional[float] = None,
	rm_err: Optional[float] = None,
	sample: Optional[List[Dict]] = None,
	skymap_dir: Path = DEFAULT_SKYMAP_DIR,
	output_file: str = "rm_tau_correlation_host_frame.png",
	name: str = "This work",
	scatter_warn_threshold: float = DEFAULT_SCATTER_WARN_THRESHOLD,
	exclude_upper_limits: bool = False,
	rm_host_sigma_min: Optional[float] = None,
	print_table: bool = True
) -> Dict:
	"""
	Apply Galactic-RM subtraction and rest-frame corrections before plotting.

	RM_host = (RM_obs - RM_galactic) * (1 + z)^2
	sigma_RM_host = sigma_RM_obs * (1 + z)^2
	tau_host = tau_obs * (1 + z)^3

	Sources without the required coordinates/redshift/RM are skipped.
	The Hutschenreuter et al. (2022) reconstruction is used only where
	SPICE-RACS DR2 has no coverage; a high neighbour scatter keeps the
	measured SPICE-RACS value and is reported as a note.

	When rm_host_sigma_min is set, reference sources are additionally
	dropped by filter_reliable_foreground() if |RM_host| falls below
	that many times the Galactic RM error. That error is the formal
	SPICE-RACS pixel error, except for the positions whose local
	neighbour scatter exceeds scatter_warn_threshold, where the scatter
	is used instead. A high scatter therefore never rejects a source on
	its own: it only changes which error the significance is measured
	against. A source with a very large RM passes either way, while a
	small RM sitting in a noisy foreground correctly fails. Your own
	burst is never dropped, following the same convention as
	exclude_upper_limits; a warning is printed if it fails the check.
	"""
	if sample is None:
		sample = feng2022_sample()

	skymaps = SpiceRacsSkymaps(
		skymap_dir=skymap_dir
	)

	print("Applying host-frame correction to reference sample:")

	corrected_sample = host_frame_correct_sample(
		sample,
		skymaps=skymaps,
		scatter_warn_threshold=scatter_warn_threshold,
	)

	print("Applying host-frame correction to your burst:")

	user_src = host_frame_correct_source(
		{
			"name": name,
			"ra": ra,
			"dec": dec,
			"z": z,
			"rm": rm,
			"rm_err": rm_err,
			"sigma_rm": sigma_rm,
			"sigma_rm_err": sigma_rm_err,
			"tau": tau,
			"tau_err": tau_err,
		},
		skymaps,
		scatter_warn_threshold,
	)

	if user_src is None:
		raise ValueError(
			f"Could not apply host-frame correction to your burst "
			f"'{name}' -- check ra/dec/z/rm are all provided and "
			f"valid."
		)

	if rm_host_sigma_min is not None:
		corrected_sample = filter_reliable_foreground(
			corrected_sample,
			rm_host_sigma_min,
		)

		user_sig = rm_host_significance(user_src)

		if not np.isfinite(user_sig) or user_sig < rm_host_sigma_min:
			print(
				f"  WARNING: your burst '{name}' is kept in this plot "
				f"but does not pass the reliable-foreground check: "
				f"|RM_host| = {abs(float(user_src['rm'])):.2f} rad/m^2 "
				f"is only {user_sig:.1f}x the Galactic RM error "
				f"({_rm_host_err(user_src):.2f} rad/m^2 in the host frame) "
				f"(< {rm_host_sigma_min:g} sigma). Treat its host RM "
				f"as consistent with zero."
			)

	corrected_sample_with_user = [
		dict(src) for src in corrected_sample
	]
	corrected_sample_with_user.append(user_src)

	# Freeze nu_centre so plot_rm_tau_correlation performs no additional
	# observing-frequency correction. Tau has already been corrected into
	# the host rest frame.
	for src in corrected_sample_with_user:
		src["nu_centre"] = 1300.0

	result = plot_rm_tau_correlation(
		sigma_rm=user_src["sigma_rm"],
		sigma_rm_err=user_src["sigma_rm_err"],
		rm=user_src["rm"],
		rm_err=user_src.get("rm_err"),
		tau=abs(user_src["tau"]),
		tau_err=user_src.get("tau_err"),
		sample=corrected_sample,
		output_file=output_file,
		name=name,
		freq_mhz=None,
		ref_freq_mhz=1300.0,
		label_suffix="host",
		exclude_upper_limits=exclude_upper_limits,
		print_table=print_table,
	)

	# Print the complete host-frame table last, after the plot and fit output.
	_print_host_frame_table(corrected_sample_with_user)

	return result


def main() -> None:
	"""CLI entry point for the RM-tau correlation plot."""
	parser = argparse.ArgumentParser(
		description=(
			"Plot sigma_RM and |RM| vs tau with the Feng+ (2022)/Pandhi+ "
			"(2026)/Uttarkar+ (2024/2026) sample plus your own burst, "
			"with power-law fits."
		)
	)

	parser.add_argument(
		"--sigma-rm",
		type=float,
		required=True,
		help="Your burst's sigma_RM (rad/m^2)",
	)

	parser.add_argument(
		"--sigma-rm-err",
		type=float,
		required=True,
		help="Uncertainty on sigma_RM (rad/m^2)",
	)

	parser.add_argument(
		"--rm",
		type=float,
		required=True,
		help="Your burst's RM (rad/m^2)",
	)

	parser.add_argument(
		"--tau",
		type=float,
		required=True,
		help="Your burst's scattering timescale tau (ms)",
	)

	parser.add_argument(
		"--tau-err",
		type=float,
		default=None,
		help="Uncertainty on tau (ms)",
	)

	parser.add_argument(
		"--freq",
		type=float,
		required=True,
		help=(
			"Observing frequency (MHz) at which --tau was measured; "
			"tau is rescaled from it to --ref-freq"
		),
	)

	parser.add_argument(
		"--ref-freq",
		type=float,
		default=1300.0,
		help=(
			"Reference frequency (MHz) for tau rescaling "
			"(default: 1300)"
		),
	)

	parser.add_argument(
		"--scattering-index",
		type=float,
		default=None,
		help="Scattering index alpha in tau ~ nu**alpha",
	)

	parser.add_argument(
		"--scattering-index-err",
		type=float,
		default=None,
		help="Uncertainty on the scattering index",
	)

	parser.add_argument(
		"--name",
		default="This work",
		help="Legend label for your burst",
	)

	parser.add_argument(
		"-o",
		"--output",
		default="rm_tau_correlation.png",
		help="Output PNG filename",
	)

	parser.add_argument(
		"--pub-col",
		type=float,
		default=2,
		help="Publication figure column count (default: 2)",
	)

	args = parser.parse_args()

	from frbop.utils.plotting import (
		set_pub_col,
		set_pub_style,
	)

	set_pub_col(args.pub_col)
	set_pub_style(use_latex=False)

	plot_rm_tau_correlation(
		sigma_rm=args.sigma_rm,
		sigma_rm_err=args.sigma_rm_err,
		rm=args.rm,
		tau=args.tau,
		tau_err=args.tau_err,
		output_file=args.output,
		name=args.name,
		freq_mhz=args.freq,
		ref_freq_mhz=args.ref_freq,
		scattering_index=args.scattering_index,
		scattering_index_err=args.scattering_index_err,
	)


if __name__ == "__main__":
	main()