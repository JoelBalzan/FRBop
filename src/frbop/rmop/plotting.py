"""
Plotting functions for RM analysis:
  - plot_rm_results
  - plot_burns_law_fits
  - plot_rm_time_series
  - plot_poincare_sphere
	- plot_poincare_sphere_frequency
		- plot_poincare_projections_frequency
  - plot_poincare_projections

Also contains the Poincaré-sphere helper functions that are shared between
the sphere and projections plots.
"""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit
from scipy.special import erfc

from frbop.utils.peaks import (select_frequency_bands_manual,
                               split_frequency_bands_equal,
                               split_frequency_bands_equal_snr)
from frbop.utils.plotting import (FULL_PAGE_WIDTH_IN, IBM_PALETTE, pub_figsize,
                                  savefig)
from frbop.utils.scrunch import tscrunch_array
from frbop.utils.significance import (l_significance_mask,
                                      snr_mask_with_fallback)

from .constants import plot_style
from .fitter import RMFitter
from .physics import (depolarising_medium_delta_ne_b_parallel,
                      sigma_rm_detection_threshold,
                      sigma_rm_detection_threshold_snr)

# ---------------------------------------------------------------------------
# Internal save wrapper
# ---------------------------------------------------------------------------

def _savefig(save_path: str,
						dpi: int = 300,
						bbox_inches: str = 'tight') -> None:
	"""Compatibility wrapper for rasterized plot saving used in RM plotting."""
	savefig(save_path, dpi=dpi, bbox_inches=bbox_inches)


# ---------------------------------------------------------------------------
# Poincaré-sphere helpers
# ---------------------------------------------------------------------------

def _compute_poincare_point_errors(time_series_data: Dict,
								   point_times: np.ndarray,
								   noise_fraction: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Estimate q/u/v uncertainties per plotted point using off-pulse full dspec noise."""
	if time_series_data is None:
		raise ValueError("time_series_data is required for Poincare error estimates")

	I_cube = np.asarray(time_series_data['I'], dtype=float)
	Q_cube = np.asarray(time_series_data['Q'], dtype=float)
	U_cube = np.asarray(time_series_data['U'], dtype=float)
	V_cube = np.asarray(time_series_data.get('V', np.zeros_like(I_cube)), dtype=float)
	times = np.asarray(time_series_data['time'], dtype=float)
	if I_cube.ndim != 2:
		raise ValueError("time_series_data['I'] must be 2D")

	n_time = len(times)
	time_axis = 0 if I_cube.shape[0] == n_time else 1

	if time_axis == 0:
		I_t = np.nanmean(I_cube, axis=1)
		Q_t = np.nanmean(Q_cube, axis=1)
		U_t = np.nanmean(U_cube, axis=1)
		V_t = np.nanmean(V_cube, axis=1)
	else:
		I_t = np.nanmean(I_cube, axis=0)
		Q_t = np.nanmean(Q_cube, axis=0)
		U_t = np.nanmean(U_cube, axis=0)
		V_t = np.nanmean(V_cube, axis=0)

	n_off = max(1, int(n_time * noise_fraction))

	def _robust_sigma(arr: np.ndarray) -> float:
		sig = float(np.nanstd(arr[:n_off]))
		if np.isfinite(sig) and sig > 0:
			return sig
		mad = np.nanmedian(np.abs(arr[:n_off] - np.nanmedian(arr[:n_off])))
		if np.isfinite(mad) and mad > 0:
			return float(mad / 0.6745)
		return 1e-10

	sigma_i0 = _robust_sigma(I_t)
	sigma_q0 = _robust_sigma(Q_t)
	sigma_u0 = _robust_sigma(U_t)
	sigma_v0 = _robust_sigma(V_t)

	centers = np.asarray(point_times, dtype=float)
	n_pts = centers.size
	sigma_q = np.full(n_pts, np.nan, dtype=float)
	sigma_u = np.full(n_pts, np.nan, dtype=float)
	sigma_v = np.full(n_pts, np.nan, dtype=float)

	if n_pts == 0:
		return sigma_q, sigma_u, sigma_v

	if n_pts == 1:
		boundaries = np.array([-np.inf, np.inf], dtype=float)
	else:
		mids = 0.5 * (centers[:-1] + centers[1:])
		boundaries = np.concatenate(([-np.inf], mids, [np.inf]))

	for i in range(n_pts):
		left = boundaries[i]
		right = boundaries[i + 1]
		if i < n_pts - 1:
			mask_t = (times >= left) & (times < right)
		else:
			mask_t = (times >= left) & (times <= right)

		if not np.any(mask_t):
			idx = int(np.argmin(np.abs(times - centers[i])))
			mask_t = np.zeros_like(times, dtype=bool)
			mask_t[idx] = True

		n_bin = int(np.nansum(mask_t))
		n_bin = max(1, n_bin)

		I_m = float(np.nanmean(I_t[mask_t]))
		Q_m = float(np.nanmean(Q_t[mask_t]))
		U_m = float(np.nanmean(U_t[mask_t]))
		V_m = float(np.nanmean(V_t[mask_t]))

		sI = sigma_i0 / np.sqrt(n_bin)
		sQ = sigma_q0 / np.sqrt(n_bin)
		sU = sigma_u0 / np.sqrt(n_bin)
		sV = sigma_v0 / np.sqrt(n_bin)

		denom = I_m + 1e-10
		sigma_q[i] = np.sqrt((sQ / denom) ** 2 + ((Q_m * sI) / (denom ** 2)) ** 2)
		sigma_u[i] = np.sqrt((sU / denom) ** 2 + ((U_m * sI) / (denom ** 2)) ** 2)
		sigma_v[i] = np.sqrt((sV / denom) ** 2 + ((V_m * sI) / (denom ** 2)) ** 2)

	return sigma_q, sigma_u, sigma_v


def _poincare_angle_errors_deg(q: np.ndarray,
							   u: np.ndarray,
							   v: np.ndarray,
							   sigma_q: np.ndarray,
							   sigma_u: np.ndarray,
							   sigma_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	"""Propagate q/u/v errors to lon/lat errors (degrees)."""
	q = np.asarray(q, dtype=float)
	u = np.asarray(u, dtype=float)
	v = np.asarray(v, dtype=float)
	sq = np.asarray(sigma_q, dtype=float)
	su = np.asarray(sigma_u, dtype=float)
	sv = np.asarray(sigma_v, dtype=float)

	qu2 = q ** 2 + u ** 2 + 1e-20
	r = np.sqrt(q ** 2 + u ** 2 + v ** 2 + 1e-20)

	sigma_lon_rad = np.sqrt((u ** 2 * sq ** 2 + q ** 2 * su ** 2) / (qu2 ** 2))

	x = np.clip(v / r, -1.0, 1.0)
	dxdq = -v * q / (r ** 3)
	dxdu = -v * u / (r ** 3)
	dxdv = (q ** 2 + u ** 2) / (r ** 3)
	dlatdx = 1.0 / np.sqrt(1.0 - x ** 2 + 1e-20)
	sigma_lat_rad = np.sqrt(
		(dlatdx * dxdq * sq) ** 2 +
		(dlatdx * dxdu * su) ** 2 +
		(dlatdx * dxdv * sv) ** 2
	)

	return np.degrees(sigma_lon_rad), np.degrees(sigma_lat_rad)


def _build_circle_segments(n_points: int,
						   segment_pairs: Optional[List[Tuple[int, int]]],
						   filtered_indices: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
	"""Create valid inclusive [start, end] segments over plotted points."""
	if n_points <= 0:
		return []

	if segment_pairs == []:
		if filtered_indices is None or len(filtered_indices) == 0:
			return [(0, n_points - 1)]
		idx = np.asarray(filtered_indices, dtype=int)
		runs: List[Tuple[int, int]] = []
		run_start = 0
		for i in range(1, len(idx)):
			if idx[i] != (idx[i - 1] + 1):
				if (i - run_start) >= 3:
					runs.append((run_start, i - 1))
				run_start = i
		if (len(idx) - run_start) >= 3:
			runs.append((run_start, len(idx) - 1))
		return runs if runs else [(0, n_points - 1)]

	if not segment_pairs:
		return [(0, n_points - 1)]

	out: List[Tuple[int, int]] = []
	for s_raw, e_raw in segment_pairs:
		s = max(0, min(int(s_raw), n_points - 1))
		e = max(0, min(int(e_raw), n_points - 1))
		if e < s:
			s, e = e, s
		if (e - s + 1) >= 3:
			out.append((s, e))
	return out if out else [(0, n_points - 1)]


def _fit_circle_on_sphere(points_xyz: np.ndarray,
						  mode: str = 'auto',
						  sample_points: int = 240,
						  weights: Optional[np.ndarray] = None) -> Optional[Dict[str, np.ndarray]]:
	"""Fit a great/small circle to 3D points and return an arc on the unit sphere."""
	pts = np.asarray(points_xyz, dtype=float)
	if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
		return None

	r = np.linalg.norm(pts, axis=1)
	r[r == 0] = 1.0
	X = pts / r[:, None]

	if weights is None:
		w = None
	else:
		w = np.asarray(weights, dtype=float)
		if w.ndim != 1 or w.size != X.shape[0]:
			w = None
		else:
			w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
			if np.nansum(w) <= 0:
				w = None

	if w is None:
		evals_g, evecs_g = np.linalg.eigh(X.T @ X)
	else:
		w_norm = w / np.nansum(w)
		evals_g, evecs_g = np.linalg.eigh(X.T @ (X * w_norm[:, None]))
	n_g = evecs_g[:, np.argmin(evals_g)]
	d_g = 0.0
	if w is None:
		res_g = np.nanstd(X @ n_g)
		mu = np.nanmean(X, axis=0)
		C = (X - mu).T @ (X - mu)
	else:
		res_g = np.sqrt(np.nansum(w_norm * (X @ n_g) ** 2))
		mu = np.nansum(X * w_norm[:, None], axis=0)
		C = (X - mu).T @ ((X - mu) * w_norm[:, None])
	evals_s, evecs_s = np.linalg.eigh(C)
	n_s = evecs_s[:, np.argmin(evals_s)]
	d_s = float(np.clip(np.dot(n_s, mu), -0.999, 0.999))
	if w is None:
		res_s = np.nanstd((X @ n_s) - d_s)
	else:
		res_s = np.sqrt(np.nansum(w_norm * ((X @ n_s) - d_s) ** 2))

	mode_l = str(mode).lower()
	if mode_l == 'great':
		n, d, fit_type = n_g, d_g, 'great'
	elif mode_l == 'small':
		n, d, fit_type = n_s, d_s, 'small'
	else:
		if res_g <= (res_s + 1e-12):
			n, d, fit_type = n_g, d_g, 'great'
		else:
			n, d, fit_type = n_s, d_s, 'small'

	n_norm = np.linalg.norm(n)
	if not np.isfinite(n_norm) or n_norm <= 0:
		return None
	n = n / n_norm
	d = float(np.clip(d / n_norm, -0.999, 0.999))

	center = d * n
	radius = float(np.sqrt(max(1.0 - d ** 2, 1e-10)))

	ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
	e1 = np.cross(n, ref)
	e1_norm = np.linalg.norm(e1)
	if e1_norm <= 0:
		return None
	e1 = e1 / e1_norm
	e2 = np.cross(n, e1)

	proj = X - center[None, :]
	t_data = np.arctan2(proj @ e2, proj @ e1)
	t_data = np.unwrap(t_data)
	t_min = float(np.min(t_data))
	t_max = float(np.max(t_data))
	if not np.isfinite(t_min) or not np.isfinite(t_max):
		return None
	if abs(t_max - t_min) < 1e-6:
		t_min -= 0.05
		t_max += 0.05

	tt = np.linspace(t_min, t_max, max(50, int(sample_points)))
	arc = center[None, :] + radius * (np.cos(tt)[:, None] * e1[None, :] + np.sin(tt)[:, None] * e2[None, :])
	arc_r = np.linalg.norm(arc, axis=1)
	arc_r[arc_r == 0] = 1.0
	arc = arc / arc_r[:, None]

	# Goodness of fit: perpendicular plane deviation r_i = n.X_i - d for the
	# (unit) data points.  RMS residual is reported in degrees (small-angle
	# approx. on the unit sphere); chi2 uses the input weights as 1/var.
	r_fit = np.asarray(X @ n, dtype=float) - d
	x_fin = X[np.isfinite(r_fit)]
	r_fin = r_fit[np.isfinite(r_fit)]
	n_data = int(x_fin.shape[0])
	rms_rad = float(np.sqrt(np.nanmean(r_fin ** 2)))
	rms_deg = float(np.degrees(rms_rad)) if np.isfinite(rms_rad) else float('nan')
	n_fit = 2 if fit_type == 'great' else 3
	if w is not None and n_data > n_fit:
		w_data = np.asarray(w, dtype=float)
		if x_fin.shape[0] == w_data.shape[0]:
			chi2 = float(np.nansum(w_data * r_fin ** 2))
			chi2_red = float(chi2 / (n_data - n_fit))
		else:
			chi2 = float('nan')
			chi2_red = float('nan')
	else:
		chi2 = float('nan')
		chi2_red = float('nan')

	return {
		'arc_xyz': arc,
		'fit_type': np.array([fit_type]),
		'n_data': n_data,
		'n_fit': n_fit,
		'rms_deg': rms_deg,
		'chi2': chi2,
		'chi2_red': chi2_red,
	}


# ---------------------------------------------------------------------------
# Public plot functions
# ---------------------------------------------------------------------------
def _cap_size_deg(dlon: float, dlat: float) -> float:
	scale = 0.25 * max(dlon, dlat)
	return max(0.5, min(2.5, scale))


def _poincare_circle_weights(sigma_q: np.ndarray,
							 sigma_u: np.ndarray,
							 sigma_v: np.ndarray) -> np.ndarray:
	sq = np.asarray(sigma_q, dtype=float)
	su = np.asarray(sigma_u, dtype=float)
	sv = np.asarray(sigma_v, dtype=float)
	var = sq ** 2 + su ** 2 + sv ** 2
	w = 1.0 / (var + 1e-12)
	w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
	return w


def _report_circle_fit(fit: Dict, i_seg: int) -> None:
	"""Print a short goodness-of-fit summary for a fitted circle segment."""
	ft = str(np.asarray(fit['fit_type']).flat[0])
	rms = float(fit.get('rms_deg', float('nan')))
	chi2 = float(fit.get('chi2', float('nan')))
	chi2_red = float(fit.get('chi2_red', float('nan')))
	n_data = int(fit.get('n_data', 0))
	n_fit = int(fit.get('n_fit', 0))
	fit_str = ("chi2/dof = %.2f" % chi2_red) if np.isfinite(chi2_red) else "chi2/dof = n/a"
	rms_str = ("%.2f" % rms) if np.isfinite(rms) else "n/a"
	dof = max(n_data - n_fit, 0)
	chi2s = ("%.1f" % chi2) if np.isfinite(chi2) else "n/a"
	print(f"  circle fit seg {i_seg + 1} [{ft}]: rms = {rms_str} deg, "
		  f"{fit_str} (chi2 = {chi2s}, dof = {dof}, n = {n_data})")


def _split_lon_lat_segments(lon_deg: np.ndarray,
							lat_deg: np.ndarray,
							lon0_deg: float,
							jump_deg: float = 180.0) -> List[Tuple[np.ndarray, np.ndarray]]:
	lon = np.asarray(lon_deg, dtype=float)
	lat = np.asarray(lat_deg, dtype=float)
	if lon.size == 0:
		return []

	lon_shift = lon - lon0_deg
	lon_shift = (lon_shift + 180.0) % 360.0 - 180.0
	lon_plot = lon_shift + lon0_deg

	if lon_plot.size < 2:
		return [(lon_plot, lat)]

	jumps = np.abs(np.diff(lon_shift)) > jump_deg
	if not np.any(jumps):
		return [(lon_plot, lat)]

	split_idx = np.flatnonzero(jumps) + 1
	lon_parts = np.split(lon_plot, split_idx)
	lat_parts = np.split(lat, split_idx)
	return list(zip(lon_parts, lat_parts))
	
def plot_poincare_sphere(
		time_series_data: Dict,
		output_file: str = 'poincare_sphere.png',
		snr_threshold: float = 5.0,
		n_time_bins: Optional[int] = None,
		noise_fraction: float = 0.1,
		time_unit: str = 's',
		interactive: bool = False,
		force_surface: bool = False,
		rm_results: Optional[Dict] = None,
		offpulse_std: Optional[Dict] = None,
		circle_fit_mode: Optional[str] = None,
		circle_fit_segments: Optional[List[Tuple[int, int]]] = None):
	"""
	Plot polarisation states on the Poincaré sphere vs. **time only**.

	Frequency-dependent colouring and axes have been removed – this
	routine now _requires_ a time-series data dictionary and will
	average over frequency (or bins) to build the track.  The goal is to
	visualise the temporal evolution of the polarisation state.

	Parameters
	----------
	time_series_data : dict
		Dictionary with keys ``'time'``, ``'I'``, ``'Q'``, ``'U'`` (and
		optionally ``'V'``) containing 2‑D arrays with shape
		``(n_time, n_freq)`` or ``(n_freq, n_time)``.  Time is always used
		to colour the points.
	output_file : str
		Output filename for the plot.
	snr_threshold : float
		Minimum linear-polarisation SNR for a point to be plotted.
	n_time_bins : int, optional
		Number of time bins to average over. If ``None`` or ``<=0`` each
		time sample is used individually.
	noise_fraction : float
		Fraction of the time axis used to estimate the off‑pulse noise
		(default ``0.1`` = first 10 % of samples).
	"""
	if time_series_data is None:
		raise ValueError("plot_poincare_sphere now requires ``time_series_data``; "
						 "frequency colouring has been removed.")

	I_cube = time_series_data['I']
	Q_cube = time_series_data['Q']
	U_cube = time_series_data['U']
	V_cube = time_series_data.get('V', None)
	times  = time_series_data['time']

	n_time = len(times)
	noise_ref = offpulse_std if offpulse_std is not None else time_series_data

	use_rm = rm_results is not None and 'q_bin' in rm_results
	if use_rm:
		q_norm = np.array(rm_results['q_bin'])
		u_norm = np.array(rm_results['u_bin'])
		v_norm = np.array(rm_results.get('v_bin', np.zeros_like(q_norm)))
		color_axis = np.array(rm_results['time'])
		orig_idx = np.arange(q_norm.size, dtype=int)
		pol_list = np.sqrt(q_norm**2 + u_norm**2)
		rm_arr = np.asarray(rm_results.get('rm', np.full_like(q_norm, np.nan)), dtype=float)
		mask = np.isfinite(q_norm) & np.isfinite(u_norm) & np.isfinite(v_norm) & np.isfinite(rm_arr)

		if not np.all(mask):
			q_norm = q_norm[mask]
			u_norm = u_norm[mask]
			v_norm = v_norm[mask]
			color_axis = color_axis[mask]
			pol_list = pol_list[mask]
			orig_idx = orig_idx[mask]
		notnan = (~np.isnan(q_norm)) & (~np.isnan(u_norm)) & (~np.isnan(v_norm))
		if not np.all(notnan):
			q_norm = q_norm[notnan]
			u_norm = u_norm[notnan]
			v_norm = v_norm[notnan]
			color_axis = color_axis[notnan]
			pol_list = pol_list[notnan]
			orig_idx = orig_idx[notnan]
		if q_norm.size < 2:
			print("Warning: too few finite Poincare points from RM results.")
			return

	if not use_rm:
		if I_cube.ndim == 2:
			time_axis = 0 if I_cube.shape[0] == n_time else 1
		else:
			raise ValueError("Time-series data must be 2D (time × frequency).")

		if n_time_bins is None or n_time_bins <= 0:
			bin_size = 1
			n_bins = n_time
		else:
			bin_size = max(1, n_time // n_time_bins)
			n_bins = (n_time + bin_size - 1) // bin_size

		q_list, u_list, v_list = [], [], []
		pol_list, time_list = [], []

		for i in range(n_bins):
			start = i * bin_size
			end   = min((i + 1) * bin_size, n_time)
			if end <= start:
				continue
			time_list.append(np.nanmean(times[start:end]))
			if time_axis == 0:
				I_sl = I_cube[start:end, :]
				Q_sl = Q_cube[start:end, :]
				U_sl = U_cube[start:end, :]
				V_sl = V_cube[start:end, :] if V_cube is not None else None
			else:
				I_sl = I_cube[:, start:end]
				Q_sl = Q_cube[:, start:end]
				U_sl = U_cube[:, start:end]
				V_sl = V_cube[:, start:end] if V_cube is not None else None
			I_m = np.nanmean(I_sl)
			Q_m = np.nanmean(Q_sl)
			U_m = np.nanmean(U_sl)
			V_m = np.nanmean(V_sl) if V_sl is not None else 0.0
			q_list.append(Q_m / (I_m + 1e-10))
			u_list.append(U_m / (I_m + 1e-10))
			v_list.append(V_m / (I_m + 1e-10))
			pol_list.append(np.sqrt(Q_m**2 + U_m**2))

		q_norm = np.array(q_list)
		u_norm = np.array(u_list)
		v_norm = np.array(v_list)
		color_axis = np.array(time_list)
		orig_idx = np.arange(q_norm.size, dtype=int)

	unit = time_unit.lower()
	if unit == 'ms':
		color_axis = color_axis * 1e3
		color_label = "Time [ms]"
	elif unit == 'us' or unit == 'µs':
		color_axis = color_axis * 1e6
		color_label = "Time (µs)"
	else:
		color_label = "Time (s)"

	n_frac = max(1, int(len(pol_list) * noise_fraction))
	sigma_pol = np.nanstd(pol_list[:n_frac])
	if sigma_pol <= 0:
		sigma_pol = 1e-10
	snr = np.array(pol_list) / (sigma_pol + 1e-10)

	if rm_results is not None and 'valid_bins' in rm_results:
		mask = np.ones(q_norm.shape[0], dtype=bool)
	else:
		mask = snr_mask_with_fallback(snr, primary_threshold=snr_threshold, fallback_threshold=2.0, min_points=2)
		if np.nansum(mask) < 2:
			print("Error: fewer than 2 points survive SNR cut. Cannot plot.")
			return

	filtered_idx = np.asarray(orig_idx[mask], dtype=int)
	q_filt = q_norm[mask]
	u_filt = u_norm[mask]
	v_filt = v_norm[mask]
	color_filt = color_axis[mask]

	p_frac = np.sqrt(q_filt ** 2 + u_filt ** 2 + v_filt ** 2)

	if force_surface:
		vecs = np.vstack([q_filt, u_filt, v_filt])
		norms = np.linalg.norm(vecs, axis=0)
		norms[norms == 0] = 1.0
		q_filt = q_filt / norms
		u_filt = u_filt / norms
		v_filt = v_filt / norms
		q_filt *= 1.002
		u_filt *= 1.002
		v_filt *= 1.002

	point_sizes = 40.0

	sigma_q, sigma_u, sigma_v = _compute_poincare_point_errors(
		noise_ref,
		point_times=np.asarray(color_filt, dtype=float) / (1e3 if unit == 'ms' else (1e6 if unit in ('us', 'µs') else 1.0)),
		noise_fraction=noise_fraction,
	)
	sigma_lon_deg, sigma_lat_deg = _poincare_angle_errors_deg(
		q_filt, u_filt, v_filt, sigma_q, sigma_u, sigma_v
	)

	style = plot_style()

	fig = plt.figure(figsize=pub_figsize(height_ratio=0.92))
	ax  = fig.add_subplot(111, projection='3d')

	u_s = np.linspace(0, 2 * np.pi, 100)
	v_s = np.linspace(0,     np.pi, 100)
	xs  = np.outer(np.cos(u_s), np.sin(v_s))
	ys  = np.outer(np.sin(u_s), np.sin(v_s))
	zs  = np.outer(np.ones_like(u_s), np.cos(v_s))

	ax.plot_surface(xs, ys, zs, color='lightgray', alpha=0.2, rstride=4, cstride=4,
					linewidth=0, antialiased=True, zorder=1)
	n_grid = 12
	for lat in np.linspace(0, np.pi, n_grid, endpoint=False)[1:]:
		x_lat = np.cos(u_s) * np.sin(lat)
		y_lat = np.sin(u_s) * np.sin(lat)
		z_lat = np.full_like(u_s, np.cos(lat))
		ax.plot(x_lat, y_lat, z_lat, color='gray', alpha=0.3, linewidth=0.5)
	for lon in np.linspace(0, 2*np.pi, n_grid, endpoint=False):
		x_lon = np.cos(lon) * np.sin(v_s)
		y_lon = np.sin(lon) * np.sin(v_s)
		z_lon = np.cos(v_s)
		ax.plot(x_lon, y_lon, z_lon, color='gray', alpha=0.3, linewidth=0.5)

	sc = ax.scatter(q_filt, u_filt, v_filt,
					c=color_filt, cmap='plasma',
					s=point_sizes, alpha=1,
					edgecolors='black', linewidth=0.6, zorder=200,
					depthshade=True)

	lon_deg = np.degrees(np.arctan2(u_filt, q_filt))
	r_vec = np.sqrt(q_filt**2 + u_filt**2 + v_filt**2)
	lat_deg = np.degrees(np.arcsin(np.clip(v_filt / (r_vec + 1e-20), -1.0, 1.0)))

	def _sph_to_cart(lon_d: float, lat_d: float, radius: float) -> Tuple[float, float, float]:
		lon_r = np.radians(lon_d)
		lat_r = np.radians(lat_d)
		x = radius * np.cos(lat_r) * np.cos(lon_r)
		y = radius * np.cos(lat_r) * np.sin(lon_r)
		z = radius * np.sin(lat_r)
		return float(x), float(y), float(z)

	def _cap_size_deg(dlon: float, dlat: float) -> float:
		scale = 0.25 * max(dlon, dlat)
		return max(0.5, min(2.5, scale))

	for i in range(len(q_filt)):
		if not (np.isfinite(lon_deg[i]) and np.isfinite(lat_deg[i]) and np.isfinite(r_vec[i])):
			continue

		dlon = float(sigma_lon_deg[i]) if np.isfinite(sigma_lon_deg[i]) else 0.0
		dlat = float(sigma_lat_deg[i]) if np.isfinite(sigma_lat_deg[i]) else 0.0
		rr = float(r_vec[i])

		cap_deg = _cap_size_deg(dlon, dlat)
		if dlon > 0:
			x1, y1, z1 = _sph_to_cart(lon_deg[i] - dlon, lat_deg[i], rr)
			x2, y2, z2 = _sph_to_cart(lon_deg[i] + dlon, lat_deg[i], rr)
			ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			y1a, y1b = lat_deg[i] - cap_deg, lat_deg[i] + cap_deg
			xa1, ya1, za1 = _sph_to_cart(lon_deg[i] - dlon, y1a, rr)
			xb1, yb1, zb1 = _sph_to_cart(lon_deg[i] - dlon, y1b, rr)
			xa2, ya2, za2 = _sph_to_cart(lon_deg[i] + dlon, y1a, rr)
			xb2, yb2, zb2 = _sph_to_cart(lon_deg[i] + dlon, y1b, rr)
			ax.plot([xa1, xb1], [ya1, yb1], [za1, zb1], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			ax.plot([xa2, xb2], [ya2, yb2], [za2, zb2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)

		if dlat > 0:
			lat_lo = max(-89.9, lat_deg[i] - dlat)
			lat_hi = min(89.9, lat_deg[i] + dlat)
			x1, y1, z1 = _sph_to_cart(lon_deg[i], lat_lo, rr)
			x2, y2, z2 = _sph_to_cart(lon_deg[i], lat_hi, rr)
			ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			x1a, y1a, z1a = _sph_to_cart(lon_deg[i] - cap_deg, lat_lo, rr)
			x1b, y1b, z1b = _sph_to_cart(lon_deg[i] + cap_deg, lat_lo, rr)
			x2a, y2a, z2a = _sph_to_cart(lon_deg[i] - cap_deg, lat_hi, rr)
			x2b, y2b, z2b = _sph_to_cart(lon_deg[i] + cap_deg, lat_hi, rr)
			ax.plot([x1a, x1b], [y1a, y1b], [z1a, z1b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			ax.plot([x2a, x2b], [y2a, y2b], [z2a, z2b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)

	if circle_fit_mode is not None and len(q_filt) >= 3:
		segments = _build_circle_segments(len(q_filt), circle_fit_segments, filtered_indices=filtered_idx)
		weights = _poincare_circle_weights(sigma_q, sigma_u, sigma_v)
		points_xyz = np.column_stack([q_filt, u_filt, v_filt])
		for i_seg, (s_idx, e_idx) in enumerate(segments):
			fit = _fit_circle_on_sphere(
				points_xyz[s_idx:e_idx + 1],
				mode=circle_fit_mode,
				weights=weights[s_idx:e_idx + 1],
			)
			if fit is None:
				continue
			_report_circle_fit(fit, i_seg)
			arc = fit['arc_xyz']
			ax.plot(arc[:, 0], arc[:, 1], arc[:, 2],
					linestyle='-', linewidth=style['line'], alpha=0.95,
					color='black', zorder=140)

	if len(q_filt) >= 1:
		mean_vec = np.array([np.nanmean(q_filt), np.nanmean(u_filt), np.nanmean(v_filt)])
		norm = np.linalg.norm(mean_vec)
		if norm > 0:
			azim = np.degrees(np.arctan2(mean_vec[1], mean_vec[0]))
			elev = np.degrees(np.arcsin(mean_vec[2] / norm))
			ax.view_init(elev=elev, azim=azim)

	cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02,
						orientation='horizontal', fraction=0.04)
	cbar.set_label(color_label, fontsize=style['label'], labelpad=5)
	cbar.ax.tick_params(labelsize=style['tick'])

	ax.set_xlabel('Q', fontsize=style['label'], labelpad=-6)
	ax.set_ylabel('U', fontsize=style['label'], labelpad=-6)
	ax.set_zlabel('V', fontsize=style['label'], labelpad=-6)
	try:
		ax.xaxis.set_label_position('left')
		ax.yaxis.set_label_position('right')
	except Exception:
		pass
	ax.set_xlim([-1.1, 1.1])
	ax.set_ylim([-1.1, 1.1])
	ax.set_zlim([-1.1, 1.1])
	ax.set_box_aspect([1, 1, 1])
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])

	plt.subplots_adjust(left=0.06, right=0.94, top=0.94, bottom=0.06)
	if interactive:
		plt.show()
	_savefig(output_file, dpi=600, bbox_inches='tight')
	print(f"Poincaré sphere plot saved to {output_file}")
	plt.close()


def plot_poincare_sphere_frequency(
		freq_hz: np.ndarray,
		stokes_i: np.ndarray,
		stokes_q: np.ndarray,
		stokes_u: np.ndarray,
		stokes_v: Optional[np.ndarray] = None,
		output_file: str = 'poincare_sphere_frequency.png',
		sigma_i: Optional[np.ndarray] = None,
		sigma_q: Optional[np.ndarray] = None,
		sigma_u: Optional[np.ndarray] = None,
		sigma_v: Optional[np.ndarray] = None,
		snr_threshold: float = 2.0,
		exclude_edge_bins: int = 0,
		interactive: bool = False,
		force_surface: bool = False,
		circle_fit_mode: Optional[str] = None,
		circle_fit_segments: Optional[List[Tuple[int, int]]] = None) -> None:
	"""Plot the Poincare sphere for a time-averaged spectrum as a function of frequency."""
	freq_hz = np.asarray(freq_hz, dtype=float)
	i_val = np.asarray(stokes_i, dtype=float)
	q_val = np.asarray(stokes_q, dtype=float)
	u_val = np.asarray(stokes_u, dtype=float)
	v_val = np.asarray(stokes_v, dtype=float) if stokes_v is not None else np.zeros_like(i_val)

	if freq_hz.ndim != 1 or i_val.ndim != 1 or q_val.ndim != 1 or u_val.ndim != 1:
		raise ValueError("Frequency Poincare plotting requires 1D Stokes arrays.")

	n_data = min(freq_hz.size, i_val.size, q_val.size, u_val.size, v_val.size)
	if n_data == 0:
		print("Warning: no frequency channels available for Poincare plot.")
		return
	if freq_hz.size != n_data or i_val.size != n_data or q_val.size != n_data or u_val.size != n_data or v_val.size != n_data:
		print("Warning: trimming frequency Poincare inputs to the common channel count.")

	freq_hz = freq_hz[:n_data]
	i_val = i_val[:n_data]
	q_val = q_val[:n_data]
	u_val = u_val[:n_data]
	v_val = v_val[:n_data]

	valid = np.isfinite(freq_hz) & np.isfinite(i_val) & np.isfinite(q_val) & np.isfinite(u_val) & np.isfinite(v_val)
	if exclude_edge_bins > 0:
		if (2 * exclude_edge_bins) >= n_data:
			print(
				"Warning: exclude_edge_bins removes all channels for Poincare frequency plot; skipping."
			)
			return
		edge_mask = np.zeros(n_data, dtype=bool)
		edge_mask[exclude_edge_bins:n_data - exclude_edge_bins] = True
		valid &= edge_mask
	if sigma_i is not None:
		sigma_i = np.asarray(sigma_i, dtype=float)[:n_data]
		sigma_q = np.asarray(sigma_q if sigma_q is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		sigma_u = np.asarray(sigma_u if sigma_u is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		sigma_v = np.asarray(sigma_v if sigma_v is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		i_snr = i_val / (sigma_i + 1e-10)
		valid &= i_snr >= snr_threshold
		if np.nansum(valid) < 2:
			print(
				f"Warning: only {np.nansum(valid)} channels above SNR threshold {snr_threshold:.1f}. "
				"Lowering the threshold to 1.0."
			)
			valid = np.isfinite(freq_hz) & np.isfinite(i_val) & np.isfinite(q_val) & np.isfinite(u_val) & np.isfinite(v_val)
			valid &= i_snr >= 1.0

		sigma_q_norm = np.sqrt((sigma_q / (i_val + 1e-10)) ** 2 + ((q_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
		sigma_u_norm = np.sqrt((sigma_u / (i_val + 1e-10)) ** 2 + ((u_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
		sigma_v_norm = np.sqrt((sigma_v / (i_val + 1e-10)) ** 2 + ((v_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
	else:
		sigma_q_norm = np.zeros_like(i_val)
		sigma_u_norm = np.zeros_like(i_val)
		sigma_v_norm = np.zeros_like(i_val)

	if np.nansum(valid) < 2:
		print("Error: fewer than 2 frequency channels survive the Poincare plot cut. Cannot plot.")
		return

	filtered_idx = np.flatnonzero(valid)
	q_filt = q_val[valid] / (i_val[valid] + 1e-10)
	u_filt = u_val[valid] / (i_val[valid] + 1e-10)
	v_filt = v_val[valid] / (i_val[valid] + 1e-10)
	freq_mhz = freq_hz[valid] / 1e6
	sigma_q_filt = sigma_q_norm[valid]
	sigma_u_filt = sigma_u_norm[valid]
	sigma_v_filt = sigma_v_norm[valid]

	p_frac = np.sqrt(q_filt ** 2 + u_filt ** 2 + v_filt ** 2)

	if force_surface:
		vecs = np.vstack([q_filt, u_filt, v_filt])
		norms = np.linalg.norm(vecs, axis=0)
		norms[norms == 0] = 1.0
		q_filt = q_filt / norms
		u_filt = u_filt / norms
		v_filt = v_filt / norms
		q_filt *= 1.002
		u_filt *= 1.002
		v_filt *= 1.002

	point_sizes = 40.0

	sigma_lon_deg, sigma_lat_deg = _poincare_angle_errors_deg(
		q_filt, u_filt, v_filt, sigma_q_filt, sigma_u_filt, sigma_v_filt
	)

	style = plot_style()

	fig = plt.figure(figsize=pub_figsize(height_ratio=0.92))
	ax = fig.add_subplot(111, projection='3d')

	u_s = np.linspace(0, 2 * np.pi, 100)
	v_s = np.linspace(0, np.pi, 100)
	xs = np.outer(np.cos(u_s), np.sin(v_s))
	ys = np.outer(np.sin(u_s), np.sin(v_s))
	zs = np.outer(np.ones_like(u_s), np.cos(v_s))

	ax.plot_surface(xs, ys, zs, color='lightgray', alpha=0.2, rstride=4, cstride=4,
					linewidth=0, antialiased=True, zorder=1)
	n_grid = 12
	for lat in np.linspace(0, np.pi, n_grid, endpoint=False)[1:]:
		x_lat = np.cos(u_s) * np.sin(lat)
		y_lat = np.sin(u_s) * np.sin(lat)
		z_lat = np.full_like(u_s, np.cos(lat))
		ax.plot(x_lat, y_lat, z_lat, color='gray', alpha=0.3, linewidth=0.5)
	for lon in np.linspace(0, 2 * np.pi, n_grid, endpoint=False):
		x_lon = np.cos(lon) * np.sin(v_s)
		y_lon = np.sin(lon) * np.sin(v_s)
		z_lon = np.cos(v_s)
		ax.plot(x_lon, y_lon, z_lon, color='gray', alpha=0.3, linewidth=0.5)

	sc = ax.scatter(q_filt, u_filt, v_filt,
					c=freq_mhz, cmap='plasma',
					s=point_sizes, alpha=1,
					edgecolors='black', linewidth=0.6, zorder=200,
					marker='s', depthshade=True)

	lon_deg = np.degrees(np.arctan2(u_filt, q_filt))
	r_vec = np.sqrt(q_filt ** 2 + u_filt ** 2 + v_filt ** 2)
	lat_deg = np.degrees(np.arcsin(np.clip(v_filt / (r_vec + 1e-20), -1.0, 1.0)))

	def _sph_to_cart(lon_d: float, lat_d: float, radius: float) -> Tuple[float, float, float]:
		lon_r = np.radians(lon_d)
		lat_r = np.radians(lat_d)
		x = radius * np.cos(lat_r) * np.cos(lon_r)
		y = radius * np.cos(lat_r) * np.sin(lon_r)
		z = radius * np.sin(lat_r)
		return float(x), float(y), float(z)

	for i in range(len(q_filt)):
		if not (np.isfinite(lon_deg[i]) and np.isfinite(lat_deg[i]) and np.isfinite(r_vec[i])):
			continue

		dlon = float(sigma_lon_deg[i]) if np.isfinite(sigma_lon_deg[i]) else 0.0
		dlat = float(sigma_lat_deg[i]) if np.isfinite(sigma_lat_deg[i]) else 0.0
		rr = float(r_vec[i])

		cap_deg = _cap_size_deg(dlon, dlat)
		if dlon > 0:
			x1, y1, z1 = _sph_to_cart(lon_deg[i] - dlon, lat_deg[i], rr)
			x2, y2, z2 = _sph_to_cart(lon_deg[i] + dlon, lat_deg[i], rr)
			ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			y1a, y1b = lat_deg[i] - cap_deg, lat_deg[i] + cap_deg
			xa1, ya1, za1 = _sph_to_cart(lon_deg[i] - dlon, y1a, rr)
			xb1, yb1, zb1 = _sph_to_cart(lon_deg[i] - dlon, y1b, rr)
			xa2, ya2, za2 = _sph_to_cart(lon_deg[i] + dlon, y1a, rr)
			xb2, yb2, zb2 = _sph_to_cart(lon_deg[i] + dlon, y1b, rr)
			ax.plot([xa1, xb1], [ya1, yb1], [za1, zb1], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			ax.plot([xa2, xb2], [ya2, yb2], [za2, zb2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)

		if dlat > 0:
			lat_lo = max(-89.9, lat_deg[i] - dlat)
			lat_hi = min(89.9, lat_deg[i] + dlat)
			x1, y1, z1 = _sph_to_cart(lon_deg[i], lat_lo, rr)
			x2, y2, z2 = _sph_to_cart(lon_deg[i], lat_hi, rr)
			ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			x1a, y1a, z1a = _sph_to_cart(lon_deg[i] - cap_deg, lat_lo, rr)
			x1b, y1b, z1b = _sph_to_cart(lon_deg[i] + cap_deg, lat_lo, rr)
			x2a, y2a, z2a = _sph_to_cart(lon_deg[i] - cap_deg, lat_hi, rr)
			x2b, y2b, z2b = _sph_to_cart(lon_deg[i] + cap_deg, lat_hi, rr)
			ax.plot([x1a, x1b], [y1a, y1b], [z1a, z1b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			ax.plot([x2a, x2b], [y2a, y2b], [z2a, z2b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)

	if circle_fit_mode is not None and len(q_filt) >= 3:
		segments = _build_circle_segments(len(q_filt), circle_fit_segments, filtered_indices=filtered_idx)
		weights = _poincare_circle_weights(sigma_q_filt, sigma_u_filt, sigma_v_filt)
		points_xyz = np.column_stack([q_filt, u_filt, v_filt])
		for i_seg, (s_idx, e_idx) in enumerate(segments):
			fit = _fit_circle_on_sphere(
				points_xyz[s_idx:e_idx + 1],
				mode=circle_fit_mode,
				weights=weights[s_idx:e_idx + 1],
			)
			if fit is None:
				continue
			_report_circle_fit(fit, i_seg)
			arc = fit['arc_xyz']
			ax.plot(arc[:, 0], arc[:, 1], arc[:, 2],
					linestyle='-', linewidth=style['line'], alpha=0.95,
					color='black', zorder=140)

	if len(q_filt) >= 1:
		mean_vec = np.array([np.nanmean(q_filt), np.nanmean(u_filt), np.nanmean(v_filt)])
		norm = np.linalg.norm(mean_vec)
		if norm > 0:
			azim = np.degrees(np.arctan2(mean_vec[1], mean_vec[0]))
			elev = np.degrees(np.arcsin(mean_vec[2] / norm))
			ax.view_init(elev=elev, azim=azim)

	cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02,
						orientation='horizontal', fraction=0.04)
	cbar.set_label("Frequency [MHz]", fontsize=style['label'], labelpad=5)
	cbar.ax.tick_params(labelsize=style['tick'])

	ax.set_xlabel('Q', fontsize=style['label'], labelpad=-6)
	ax.set_ylabel('U', fontsize=style['label'], labelpad=-6)
	ax.set_zlabel('V', fontsize=style['label'], labelpad=-6)
	try:
		ax.xaxis.set_label_position('left')
		ax.yaxis.set_label_position('right')
	except Exception:
		pass
	ax.set_xlim([-1.1, 1.1])
	ax.set_ylim([-1.1, 1.1])
	ax.set_zlim([-1.1, 1.1])
	ax.set_box_aspect([1, 1, 1])
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])

	plt.subplots_adjust(left=0.06, right=0.94, top=0.94, bottom=0.06)
	fig.canvas.draw()
	_savefig(output_file, dpi=600, bbox_inches='tight')
	if interactive:
		plt.show()
	print(f"Poincare frequency sphere plot saved to {output_file}")
	plt.close()


def plot_poincare_projections_frequency(
		freq_hz: np.ndarray,
		stokes_i: np.ndarray,
		stokes_q: np.ndarray,
		stokes_u: np.ndarray,
		stokes_v: Optional[np.ndarray] = None,
		output_file: str = 'poincare_projections_frequency.png',
		projection_type: str = 'all',
		sigma_i: Optional[np.ndarray] = None,
		sigma_q: Optional[np.ndarray] = None,
		sigma_u: Optional[np.ndarray] = None,
		sigma_v: Optional[np.ndarray] = None,
		snr_threshold: float = 2.0,
		exclude_edge_bins: int = 0,
		force_surface: bool = False,
		center: Optional[Tuple[float, float, float]] = None,
		circle_fit_mode: Optional[str] = None,
		circle_fit_segments: Optional[List[Tuple[int, int]]] = None,
		pcrop: bool = False,
		pcrop_lat: Optional[Tuple[float, float]] = None,
		pcrop_lon: Optional[Tuple[float, float]] = None,
		zoom_pad: float = 1.20,
		min_half_deg: Optional[float] = None,
		rect_xlim: Optional[Tuple[float, float]] = None,
		rect_ylim: Optional[Tuple[float, float]] = None) -> None:
	"""Project a time-averaged Poincare track as a function of frequency."""
	style = plot_style()

	freq_hz = np.asarray(freq_hz, dtype=float)
	i_val = np.asarray(stokes_i, dtype=float)
	q_val = np.asarray(stokes_q, dtype=float)
	u_val = np.asarray(stokes_u, dtype=float)
	v_val = np.asarray(stokes_v, dtype=float) if stokes_v is not None else np.zeros_like(i_val)

	if freq_hz.ndim != 1 or i_val.ndim != 1 or q_val.ndim != 1 or u_val.ndim != 1:
		raise ValueError("Frequency Poincare projection requires 1D Stokes arrays.")

	n_data = min(freq_hz.size, i_val.size, q_val.size, u_val.size, v_val.size)
	if n_data == 0:
		print("Warning: no frequency channels available for Poincare projections.")
		return
	if freq_hz.size != n_data or i_val.size != n_data or q_val.size != n_data or u_val.size != n_data or v_val.size != n_data:
		print("Warning: trimming frequency Poincare inputs to the common channel count.")

	freq_hz = freq_hz[:n_data]
	i_val = i_val[:n_data]
	q_val = q_val[:n_data]
	u_val = u_val[:n_data]
	v_val = v_val[:n_data]

	valid = np.isfinite(freq_hz) & np.isfinite(i_val) & np.isfinite(q_val) & np.isfinite(u_val) & np.isfinite(v_val)
	if exclude_edge_bins > 0:
		if (2 * exclude_edge_bins) >= n_data:
			print(
				"Warning: exclude_edge_bins removes all channels for Poincare projections; skipping."
			)
			return
		edge_mask = np.zeros(n_data, dtype=bool)
		edge_mask[exclude_edge_bins:n_data - exclude_edge_bins] = True
		valid &= edge_mask
	if sigma_i is not None:
		sigma_i = np.asarray(sigma_i, dtype=float)[:n_data]
		sigma_q = np.asarray(sigma_q if sigma_q is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		sigma_u = np.asarray(sigma_u if sigma_u is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		sigma_v = np.asarray(sigma_v if sigma_v is not None else np.zeros_like(i_val), dtype=float)[:n_data]
		i_snr = i_val / (sigma_i + 1e-10)
		valid &= i_snr >= snr_threshold
		if np.nansum(valid) < 2:
			print(
				f"Warning: only {np.nansum(valid)} channels above SNR threshold {snr_threshold:.1f}. "
				"Lowering the threshold to 1.0."
			)
			valid = np.isfinite(freq_hz) & np.isfinite(i_val) & np.isfinite(q_val) & np.isfinite(u_val) & np.isfinite(v_val)
			valid &= i_snr >= 1.0

		sigma_q_norm = np.sqrt((sigma_q / (i_val + 1e-10)) ** 2 + ((q_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
		sigma_u_norm = np.sqrt((sigma_u / (i_val + 1e-10)) ** 2 + ((u_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
		sigma_v_norm = np.sqrt((sigma_v / (i_val + 1e-10)) ** 2 + ((v_val * sigma_i) / ((i_val + 1e-10) ** 2)) ** 2)
	else:
		sigma_q_norm = np.zeros_like(i_val)
		sigma_u_norm = np.zeros_like(i_val)
		sigma_v_norm = np.zeros_like(i_val)

	if np.nansum(valid) < 2:
		print("Error: fewer than 2 frequency channels survive the Poincare projection cut.")
		return

	filtered_idx = np.flatnonzero(valid)
	q_f = q_val[valid] / (i_val[valid] + 1e-10)
	u_f = u_val[valid] / (i_val[valid] + 1e-10)
	v_f = v_val[valid] / (i_val[valid] + 1e-10)
	freq_mhz = freq_hz[valid] / 1e6
	sigma_q_f = sigma_q_norm[valid]
	sigma_u_f = sigma_u_norm[valid]
	sigma_v_f = sigma_v_norm[valid]

	p_frac = np.sqrt(q_f**2 + u_f**2 + v_f**2)

	if force_surface:
		vecs = np.vstack([q_f, u_f, v_f])
		norms = np.linalg.norm(vecs, axis=0)
		norms[norms == 0] = 1.0
		q_f = q_f / norms
		u_f = u_f / norms
		v_f = v_f / norms
		q_f *= 1.002
		u_f *= 1.002
		v_f *= 1.002

	r_f = np.sqrt(q_f**2 + u_f**2 + v_f**2)
	r_f = np.where(r_f < 1e-10, 1e-10, r_f)
	lon_f = np.degrees(np.arctan2(u_f, q_f))
	lat_f = np.degrees(np.arcsin(np.clip(v_f / r_f, -1.0, 1.0)))

	sigma_lon_deg, sigma_lat_deg = _poincare_angle_errors_deg(
		q_f, u_f, v_f, sigma_q_f, sigma_u_f, sigma_v_f
	)

	max_err_deg = 60.0
	err_mask = (
		np.isfinite(sigma_lon_deg)
		& np.isfinite(sigma_lat_deg)
		& (sigma_lon_deg <= max_err_deg)
		& (sigma_lat_deg <= max_err_deg)
	)
	if not np.all(err_mask):
		q_f = q_f[err_mask]
		u_f = u_f[err_mask]
		v_f = v_f[err_mask]
		freq_mhz = freq_mhz[err_mask]
		p_frac = p_frac[err_mask]
		sigma_q_f = sigma_q_f[err_mask]
		sigma_u_f = sigma_u_f[err_mask]
		sigma_v_f = sigma_v_f[err_mask]
		sigma_lon_deg = sigma_lon_deg[err_mask]
		sigma_lat_deg = sigma_lat_deg[err_mask]
		filtered_idx = filtered_idx[err_mask]
		lon_f = lon_f[err_mask]
		lat_f = lat_f[err_mask]
		if q_f.size < 2:
			print("Warning: too few points remain after error-bar masking; skipping projections.")
			return

	circle_fits = []
	if circle_fit_mode is not None and len(q_f) >= 3:
		segments = _build_circle_segments(len(q_f), circle_fit_segments, filtered_indices=filtered_idx)
		points_xyz = np.column_stack([q_f, u_f, v_f])
		for i_seg, (s_idx, e_idx) in enumerate(segments):
			weights = _poincare_circle_weights(
				sigma_q_f[s_idx:e_idx + 1],
				sigma_u_f[s_idx:e_idx + 1],
				sigma_v_f[s_idx:e_idx + 1],
			)
			fit = _fit_circle_on_sphere(
				points_xyz[s_idx:e_idx + 1],
				mode=circle_fit_mode,
				weights=weights,
			)
			if fit is None:
				continue
			#_report_circle_fit(fit, i_seg)
			arc = fit['arc_xyz']
			lon_arc = np.degrees(np.arctan2(arc[:, 1], arc[:, 0]))
			lat_arc = np.degrees(np.arcsin(np.clip(arc[:, 2], -1.0, 1.0)))
			circle_fits.append((i_seg, lon_arc, lat_arc))

	if center is not None:
		cx, cy, cz = np.array(center, dtype=float)
		cn = np.sqrt(cx**2 + cy**2 + cz**2)
		cx, cy, cz = (cx / cn, cy / cn, cz / cn) if cn > 1e-10 else (0., 0., 1.)
	else:
		cx, cy, cz = (0., 0., 1.)

	lon0 = np.degrees(np.arctan2(cy, cx))
	lat0 = np.degrees(np.arcsin(np.clip(cz, -1.0, 1.0)))

	proj_key_check = str(projection_type).lower()
	needs_basemap = proj_key_check != 'rect'

	_Basemap = None
	if needs_basemap:
		try:
			from mpl_toolkits.basemap import Basemap as _Basemap
		except ImportError:
			print("Warning: mpl_toolkits.basemap not available; skipping projection panel.")
			return

	if needs_basemap:
		_btest = _Basemap(projection='gnom', lat_0=lat0, lon_0=lon0,
						  width=2e7, height=2e7, rsphere=1.0)
		mx_f, my_f = _btest(lon_f, lat_f)
		mx_f = np.array(mx_f, dtype=float); my_f = np.array(my_f, dtype=float)
		fin = np.isfinite(mx_f) & np.isfinite(my_f)
		if not np.any(fin):
			print("Warning: no finite projected points; skipping projection panel.")
			return
		span = max(np.ptp(mx_f[fin]), np.ptp(my_f[fin]))
		half = max(span * 0.5 * zoom_pad, 1e-4)
		if min_half_deg is not None and min_half_deg > 0:
			half = max(half, np.tan(np.radians(min_half_deg)))

		ang_half = np.degrees(np.arctan(half))
		# Scale the parallel/meridian grid spacing to the zoom level so a tight
		# zoom on a small circle doesn't just show one 60 deg wedge of blank sky.
		_nice_steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 60]
		_target = max(ang_half * 2.0 / 4.0, 1e-3)
		grid_step = min(_nice_steps, key=lambda s: abs(s - _target))
	else:
		half = None
		ang_half = None
		grid_step = None

	projection_map = {
		'gnom': ('gnom', 'Gnomonic\n(great circles → straight lines)'),
		'stere': ('stere', 'Stereographic\n(conformal / angle-preserving)'),
		'aeqd': ('aeqd', 'Azimuthal Equidistant\n(arc-length preserved)'),
		'ortho': ('ortho', 'Orthographic\n(hemisphere view)'),
		'equirect': ('cyl', 'Equirectangular\n(Plate Carrée)'),
		'robin': ('robin', 'Robinson\n(pseudocylindrical)'),
		'rect': ('rect', 'Longitude vs. Latitude\n(linear, freely croppable)'),
	}
	proj_key = str(projection_type).lower()
	if proj_key == 'all':
		projections = [
			projection_map['gnom'],
			projection_map['stere'],
			projection_map['aeqd'],
			projection_map['ortho'],
			projection_map['equirect'],
			projection_map['robin'],
		]
		n_proj = len(projections)
		ncols = 3 if n_proj > 4 else 2
		nrows = int(np.ceil(n_proj / ncols))
		fig, axes = plt.subplots(
			nrows, ncols,
			figsize=pub_figsize(height_ratio=1.0),
		)
		axes = np.atleast_1d(axes).ravel()
		is_all = True
	else:
		if proj_key not in projection_map:
			raise ValueError(
				"Invalid projection_type. Choose from: all, gnom, stere, aeqd, ortho, equirect, robin, rect"
			)
		projections = [projection_map[proj_key]]
		fig, ax_single = plt.subplots(1, 1, figsize=pub_figsize(height_ratio=0.75))
		axes = [ax_single]
		is_all = False

	if is_all and len(axes) > len(projections):
		for ax in axes[len(projections):]:
			ax.axis('off')

	norm = plt.Normalize(vmin=np.nanmin(freq_mhz), vmax=np.nanmax(freq_mhz))

	for ax, (proj, _title) in zip(axes, projections):
		#lon0_use = 0.0 if proj == 'robin' else lon0
		lon0_use = lon0
		pa_crop_ylim = None
		pa_crop_xlim = None

		if proj == 'rect':
			# Plain linear lon/lat scatter -- no projection, no curvature, no
			# aspect-lock. Crop with rect_xlim/rect_ylim (or pcrop for an
			# automatic tight crop around the data) exactly like a normal
			# matplotlib axis, since there's no sphere-wrap concern for a
			# track that stays at ~constant latitude.
			sx = np.asarray(lon_f, dtype=float)
			sy = np.asarray(lat_f, dtype=float)
			fin_s = np.isfinite(sx) & np.isfinite(sy)
			if np.any(fin_s):
				ax.scatter(sx[fin_s], sy[fin_s],
						   c=freq_mhz[fin_s], cmap='plasma', norm=norm,
						   s=25.0, edgecolors='black', linewidths=0.6,
						   zorder=4, alpha=1.0, marker='s')
				for j in np.where(fin_s)[0]:
					dx = sigma_lon_deg[j] if j < len(sigma_lon_deg) else np.nan
					dy = sigma_lat_deg[j] if j < len(sigma_lat_deg) else np.nan
					if np.isfinite(dx) and np.isfinite(dy):
						ax.errorbar(sx[j], sy[j], xerr=dx, yerr=dy, fmt='none',
									ecolor='gray', elinewidth=0.7, alpha=0.5,
									capsize=2.5, capthick=0.7, zorder=3)

			if circle_fits:
				for i_seg, lon_arc, lat_arc in circle_fits:
					arc_segments = _split_lon_lat_segments(lon_arc, lat_arc, lon0_use)
					for seg_lon, seg_lat in arc_segments:
						ok = np.isfinite(seg_lon) & np.isfinite(seg_lat)
						if np.nansum(ok) >= 2:
							ax.plot(np.asarray(seg_lon)[ok], np.asarray(seg_lat)[ok],
									linestyle='-', linewidth=style['line']*2,
									color='black', alpha=0.95, zorder=2)

			ax.set_xlabel('Longitude [deg]', fontsize=style['label'])
			ax.set_ylabel('Latitude [deg]', fontsize=style['label'])
			ax.grid(True, linestyle=':', linewidth=0.5, color='lightgray', zorder=1)

			if rect_xlim is not None:
				ax.set_xlim(*rect_xlim)
			elif pcrop_lon is not None:
				ax.set_xlim(float(pcrop_lon[0]), float(pcrop_lon[1]))
			elif pcrop and np.any(fin_s):
				lo, hi = float(np.nanmin(sx[fin_s])), float(np.nanmax(sx[fin_s]))
				pad = 0.10 * (hi - lo) if hi > lo else 1.0
				ax.set_xlim(lo - pad, hi + pad)

			if rect_ylim is not None:
				ax.set_ylim(*rect_ylim)
			elif pcrop_lat is not None:
				ax.set_ylim(float(pcrop_lat[0]), float(pcrop_lat[1]))
			elif pcrop and np.any(fin_s):
				lo, hi = float(np.nanmin(sy[fin_s])), float(np.nanmax(sy[fin_s]))
				pad = 0.10 * (hi - lo) if hi > lo else 1.0
				ax.set_ylim(lo - pad, hi + pad)

			ax.tick_params(axis='both', labelsize=style['tick'])
			continue

		if proj == 'ortho':
			bsmp = _Basemap(
				projection='ortho', lat_0=lat0, lon_0=lon0_use,
				ax=ax, rsphere=1.0,
			)
		elif proj == 'cyl':
			bsmp = _Basemap(
				projection='cyl', lon_0=lon0_use,
				llcrnrlon=-180, urcrnrlon=180,
				llcrnrlat=-90, urcrnrlat=90,
				ax=ax, rsphere=1.0,
			)
		elif proj == 'robin':
			bsmp = _Basemap(projection='robin', lon_0=lon0_use,
							ax=ax, rsphere=1.0)
		else:
			bsmp = _Basemap(
				projection=proj, lat_0=lat0, lon_0=lon0_use,
				width=2 * half, height=2 * half,
				ax=ax, rsphere=1.0,
			)

		if pcrop or pcrop_lat is not None or pcrop_lon is not None:
			lat_fin = lat_f[np.isfinite(lat_f)]
			lon_fin = lon_f[np.isfinite(lon_f) & np.isfinite(lat_f)]

			if pcrop_lat is not None:
				lat_lo, lat_hi = float(pcrop_lat[0]), float(pcrop_lat[1])
			elif lat_fin.size:
				lat_lo = float(np.nanmin(lat_fin))
				lat_hi = float(np.nanmax(lat_fin))
				lat_pad = 0.10 * (lat_hi - lat_lo)
				if lat_pad <= 0:
					lat_pad = 5.0
				lat_lo = max(-90.0, lat_lo - lat_pad)
				lat_hi = min(90.0, lat_hi + lat_pad)
			else:
				lat_lo, lat_hi = None, None

			if pcrop_lon is not None:
				lon_lo, lon_hi = float(pcrop_lon[0]), float(pcrop_lon[1])
			elif lon_fin.size:
				lon_lo = float(np.nanmin(lon_fin))
				lon_hi = float(np.nanmax(lon_fin))
				lon_pad = 0.10 * (lon_hi - lon_lo)
				if lon_pad <= 0:
					lon_pad = 5.0
				lon_lo = lon_lo - lon_pad
				lon_hi = lon_hi + lon_pad
			else:
				lon_lo, lon_hi = None, None

			if lat_lo is not None and lon_lo is not None:
				try:
					# Project the corners of the padded lon/lat box rather than
					# just the poles, since meridians curve in most projections.
					corner_lons = [lon_lo, lon_lo, lon_hi, lon_hi]
					corner_lats = [lat_lo, lat_hi, lat_lo, lat_hi]
					cx_proj, cy_proj = bsmp(corner_lons, corner_lats)
					cx_proj = np.asarray(cx_proj, dtype=float)
					cy_proj = np.asarray(cy_proj, dtype=float)
					ok = np.isfinite(cx_proj) & np.isfinite(cy_proj)
					if np.any(ok):
						x_min = float(np.min(cx_proj[ok])); x_max = float(np.max(cx_proj[ok]))
						y_min = float(np.min(cy_proj[ok])); y_max = float(np.max(cy_proj[ok]))
						if x_max > x_min and y_max > y_min:
							cxm = 0.5 * (x_min + x_max)
							cym = 0.5 * (y_min + y_max)
							half_x_data = 0.5 * (x_max - x_min)
							half_y_data = 0.5 * (y_max - y_min)

							# Match the crop box to the panel's physical aspect
							# ratio so it actually fills the panel (a real zoom)
							# instead of leaving the box the same on-screen size
							# with the surrounding whitespace just relabelled.
							bbox = ax.get_position()
							fig_w, fig_h = fig.get_size_inches()
							phys_w = bbox.width * fig_w
							phys_h = bbox.height * fig_h
							aspect = phys_w / phys_h if phys_h > 0 else 1.0

							if half_x_data / max(half_y_data, 1e-12) > aspect:
								half_x = half_x_data
								half_y = half_x_data / aspect
							else:
								half_y = half_y_data
								half_x = half_y_data * aspect

							pa_crop_xlim = (cxm - half_x, cxm + half_x)
							pa_crop_ylim = (cym - half_y, cym + half_y)
				except Exception:
					pa_crop_xlim = None
					pa_crop_ylim = None

		bsmp.drawmapboundary(fill_color='white', zorder=0)
		if proj == 'ortho':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[False, False, False, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, False, False, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
		elif proj == 'cyl':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
		elif proj == 'robin':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step/2),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1,
				rotation=35)
		else:
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)

		pole_labels = {
			'+Q': (0.0, 0.0), '-Q': (180.0, 0.0),
			'+U': (90.0, 0.0), '-U': (-90.0, 0.0),
			'+V': (0.0, 90.0), '-V': (0.0, -90.0),
		}
		for lbl, (plon, plat) in pole_labels.items():
			try:
				px, py = bsmp(plon, plat)
				if np.isfinite(px) and np.isfinite(py):
					ax.annotate(lbl, (px, py), fontsize=style['annotation'], color='royalblue',
								ha='center', va='center',
								bbox=dict(boxstyle='round,pad=0.1', fc='white',
										  ec='none', alpha=0.6), zorder=5)
			except Exception:
				pass

		sx, sy = bsmp(lon_f, lat_f)
		sx = np.array(sx, dtype=float); sy = np.array(sy, dtype=float)
		n_plot = min(
			sx.size,
			sy.size,
			len(lon_f),
			len(lat_f),
			len(freq_mhz),
			len(p_frac),
			len(sigma_lon_deg),
			len(sigma_lat_deg),
		)
		if n_plot == 0:
			continue
		if (
			sx.size != n_plot
			or sy.size != n_plot
			or len(lon_f) != n_plot
			or len(lat_f) != n_plot
			or len(freq_mhz) != n_plot
			or len(p_frac) != n_plot
			or len(sigma_lon_deg) != n_plot
			or len(sigma_lat_deg) != n_plot
		):
			print(
				"Warning: mismatched Poincare projection arrays; truncating to "
				f"{n_plot} samples."
			)
			sx = sx[:n_plot]
			sy = sy[:n_plot]
			lon_f = lon_f[:n_plot]
			lat_f = lat_f[:n_plot]
			freq_mhz = freq_mhz[:n_plot]
			p_frac = p_frac[:n_plot]
			sigma_lon_deg = sigma_lon_deg[:n_plot]
			sigma_lat_deg = sigma_lat_deg[:n_plot]
		fin_s = np.isfinite(sx) & np.isfinite(sy)
		if np.any(fin_s):
			scatter_sizes = 25.0
			ax.scatter(sx[fin_s], sy[fin_s],
					   c=freq_mhz[fin_s], cmap='plasma', norm=norm,
					   s=scatter_sizes, edgecolors='black', linewidths=0.6,
					   zorder=4, alpha=1.0, marker='s')

			x_span = bsmp.xmax - bsmp.xmin
			y_span = bsmp.ymax - bsmp.ymin
			dx_max = 0.25 * x_span
			dy_max = 0.25 * y_span
			for j in np.where(fin_s)[0]:
				try:
					x0, y0 = bsmp(lon_f[j], lat_f[j])
					x_lon, y_lon = bsmp(lon_f[j] + sigma_lon_deg[j], lat_f[j])
					x_lat, y_lat = bsmp(lon_f[j], lat_f[j] + sigma_lat_deg[j])
					if not (np.isfinite(x0) and np.isfinite(y0)):
						continue
					dx = np.sqrt((x_lon - x0) ** 2 + (x_lat - x0) ** 2)
					dy = np.sqrt((y_lon - y0) ** 2 + (y_lat - y0) ** 2)
					if np.isfinite(dx) and np.isfinite(dy) and dx <= dx_max and dy <= dy_max:
						ax.errorbar(x0, y0, xerr=dx, yerr=dy, fmt='none',
									ecolor='gray', elinewidth=0.7, alpha=0.5,
									capsize=2.5, capthick=0.7, zorder=3)
				except Exception:
					continue

		if circle_fits:
			for i_seg, lon_arc, lat_arc in circle_fits:
				arc_segments = _split_lon_lat_segments(lon_arc, lat_arc, lon0_use)
				for seg_lon, seg_lat in arc_segments:
					tx, ty = bsmp(seg_lon, seg_lat)
					tx = np.asarray(tx, dtype=float)
					ty = np.asarray(ty, dtype=float)
					ok = np.isfinite(tx) & np.isfinite(ty)
					if np.nansum(ok) >= 2:
						ax.plot(tx[ok], ty[ok], linestyle='-', linewidth=style['line']*2,
								color='black', alpha=0.95, zorder=2)

		if (pcrop or pcrop_lat is not None or pcrop_lon is not None) \
				and pa_crop_ylim is not None and pa_crop_xlim is not None:
			ax.set_xlim(*pa_crop_xlim)
			ax.set_ylim(*pa_crop_ylim)
			# Drop the raw matplotlib axis ticks (projected-unit numbers) that
			# otherwise reappear once xlim/ylim are set explicitly; Basemap's
			# own drawparallels/drawmeridians labels are separate annotations
			# and are unaffected by this.
			ax.set_xticks([])
			ax.set_yticks([])

		ax.tick_params(axis='both', labelsize=style['tick'])

	if is_all:
		fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.08,
							hspace=0.15, wspace=0.15)
		cax = fig.add_axes([0.25, 0.035, 0.50, 0.016])
	else:
		# Single-panel output: set the main axes and the colour bar positions
		# explicitly so the colour bar never sits on top of the plot. For the
		# plain lon/lat 'rect' panel the colour bar is placed on the right;
		# for the other projections it sits below the plot.
		is_rect = (proj_key == 'rect')
		if is_rect:
			for _ax in fig.axes:
				try:
					_ax.set_position([0.12, 0.14, 0.70, 0.72])
				except Exception:
					pass
			cax = fig.add_axes([0.86, 0.14, 0.025, 0.72])
			cb_orientation = 'vertical'
		else:
			for _ax in fig.axes:
				try:
					_ax.set_position([0.12, 0.18, 0.76, 0.70])
				except Exception:
					pass
			cax = fig.add_axes([0.30, 0.10, 0.40, 0.025])
			cb_orientation = 'horizontal'
	sm = plt.cm.ScalarMappable(cmap='plasma', norm=norm)
	sm.set_array([])
	cb = fig.colorbar(sm, cax=cax, orientation=cb_orientation)
	cb.set_label("Frequency [MHz]", fontsize=style['label'])
	cb.ax.tick_params(labelsize=style['tick'])

	_savefig(output_file, dpi=600, bbox_inches='tight')
	print(f"Poincare frequency projection panel saved to {output_file}")
	plt.close()

def plot_poincare_sphere_subbands(
		time_series_data: Dict,
		freq_hz: np.ndarray,
		output_file: str = 'poincare_sphere_subbands.png',
		n_subbands: int = 2,
		n_time_bins: Optional[int] = None,
		noise_fraction: float = 0.1,
		time_unit: str = 's',
		interactive: bool = False,
		force_surface: bool = False,
		offpulse_std: Optional[Dict] = None,
		rm_results: Optional[Dict] = None,
		circle_fit_mode: Optional[str] = None,
		circle_fit_segments: Optional[List[Tuple[int, int]]] = None,
		band_method: str = 'equal',
		band_regions: Optional[List[Tuple[int, int]]] = None,
		snr_weights: Optional[np.ndarray] = None) -> None:
	"""
	Plot Poincaré tracks for multiple frequency bands on a single sphere.

	Parameters
	----------
	time_series_data : dict
		Dictionary with keys ``'time'``, ``'I'``, ``'Q'``, ``'U'`` (and optionally ``'V'``)
		containing 2-D arrays (time × frequency or frequency × time).
	freq_hz : array
		Frequency axis in Hz matching the frequency dimension of the data.
	n_subbands : int
		Number of bands when ``band_regions`` is not provided.
	band_method : str
		Band selection method: ``'equal'``, ``'equal_snr'``, or ``'manual'``.
	band_regions : list of tuple, optional
		Explicit (start, stop) index regions to use instead of auto selection.
	"""
	if time_series_data is None:
		raise ValueError("plot_poincare_sphere_subbands requires time_series_data.")
	if freq_hz is None:
		raise ValueError("plot_poincare_sphere_subbands requires freq_hz.")

	I_cube = np.asarray(time_series_data['I'], dtype=float)
	Q_cube = np.asarray(time_series_data['Q'], dtype=float)
	U_cube = np.asarray(time_series_data['U'], dtype=float)
	V_cube = np.asarray(time_series_data.get('V', None), dtype=float) if 'V' in time_series_data else None
	times = np.asarray(time_series_data['time'], dtype=float)

	if I_cube.ndim != 2:
		raise ValueError("Time-series data must be 2D (time × frequency).")

	n_time = len(times)
	time_axis = 0 if I_cube.shape[0] == n_time else 1
	n_freq_data = I_cube.shape[1] if time_axis == 0 else I_cube.shape[0]

	freq_hz_arr = np.asarray(freq_hz, dtype=float)
	if freq_hz_arr.size != n_freq_data:
		n_min = min(freq_hz_arr.size, n_freq_data)
		print(
			"Warning: freq_hz length does not match data; trimming to "
			f"{n_min} channels."
		)
		freq_hz_arr = freq_hz_arr[:n_min]
		if time_axis == 0:
			I_cube = I_cube[:, :n_min]
			Q_cube = Q_cube[:, :n_min]
			U_cube = U_cube[:, :n_min]
			if V_cube is not None:
				V_cube = V_cube[:, :n_min]
		else:
			I_cube = I_cube[:n_min, :]
			Q_cube = Q_cube[:n_min, :]
			U_cube = U_cube[:n_min, :]
			if V_cube is not None:
				V_cube = V_cube[:n_min, :]

	freq_mhz = freq_hz_arr / 1e6

	if band_regions is None:
		method = str(band_method).lower()
		if method == 'manual':
			spectrum = np.nanmean(I_cube, axis=0 if time_axis == 0 else 1)
			band_regions = select_frequency_bands_manual(freq_mhz, spectrum, dspec=I_cube)
		elif method == 'equal_snr':
			if snr_weights is None:
				n_off = max(1, int(n_time * noise_fraction))
				if time_axis == 0:
					i_off = I_cube[:n_off, :]
					q_mean = np.nanmean(Q_cube, axis=0)
					u_mean = np.nanmean(U_cube, axis=0)
				else:
					i_off = I_cube[:, :n_off]
					q_mean = np.nanmean(Q_cube, axis=1)
					u_mean = np.nanmean(U_cube, axis=1)
				sigma_i_chan = np.nanstd(i_off, axis=0 if time_axis == 0 else 1)
				sigma_i_chan = np.where(
					np.isfinite(sigma_i_chan) & (sigma_i_chan > 0), sigma_i_chan, 1e-10
				)
				l_mean = np.sqrt(q_mean**2 + u_mean**2)
				snr_weights = l_mean / (sigma_i_chan + 1e-10)
			band_regions = split_frequency_bands_equal_snr(freq_mhz, snr_weights, n_subbands)
		else:
			band_regions = split_frequency_bands_equal(freq_mhz, n_subbands)

	if not band_regions:
		print("Warning: no frequency bands selected; skipping Poincaré subbands plot.")
		return

	unit = time_unit.lower()
	time_scale = 1e3 if unit == 'ms' else (1e6 if unit in ('us', 'µs') else 1.0)
	color_label = "Time [ms]" if unit == 'ms' else ("Time (µs)" if unit in ('us', 'µs') else "Time (s)")
	noise_ref = offpulse_std if offpulse_std is not None else time_series_data

	band_tracks = []
	for band_idx, (b_start, b_stop) in enumerate(band_regions):
		b_start = int(max(0, b_start))
		b_stop = int(min(n_freq_data, b_stop))
		if b_stop <= b_start:
			continue

		if n_time_bins is None or n_time_bins <= 0:
			bin_size = 1
			n_bins = n_time
		else:
			bin_size = max(1, n_time // n_time_bins)
			n_bins = (n_time + bin_size - 1) // bin_size

		rm_mask_idx = None
		if rm_results is not None and 'rm' in rm_results:
			rm_arr = np.asarray(rm_results['rm'], dtype=float)
			rm_mask_idx = np.isfinite(rm_arr)

		q_list, u_list, v_list, pol_list, time_list = [], [], [], [], []
		for i in range(n_bins):
			if rm_mask_idx is not None:
				if i >= rm_mask_idx.size:
					continue
				if not rm_mask_idx[i]:
					continue
			s = i * bin_size
			e = min((i + 1) * bin_size, n_time)
			if e <= s:
				continue
			time_list.append(float(np.nanmean(times[s:e])))
			if time_axis == 0:
				I_sl = I_cube[s:e, b_start:b_stop]
				Q_sl = Q_cube[s:e, b_start:b_stop]
				U_sl = U_cube[s:e, b_start:b_stop]
				V_sl = V_cube[s:e, b_start:b_stop] if V_cube is not None else None
			else:
				I_sl = I_cube[b_start:b_stop, s:e]
				Q_sl = Q_cube[b_start:b_stop, s:e]
				U_sl = U_cube[b_start:b_stop, s:e]
				V_sl = V_cube[b_start:b_stop, s:e] if V_cube is not None else None
			I_m = np.nanmean(I_sl)
			Q_m = np.nanmean(Q_sl)
			U_m = np.nanmean(U_sl)
			V_m = np.nanmean(V_sl) if V_sl is not None else 0.0
			q_list.append(Q_m / (I_m + 1e-10))
			u_list.append(U_m / (I_m + 1e-10))
			v_list.append(V_m / (I_m + 1e-10))
			pol_list.append(np.sqrt(Q_m**2 + U_m**2))

		if not q_list:
			continue

		q_norm = np.array(q_list)
		u_norm = np.array(u_list)
		v_norm = np.array(v_list)
		color_axis = np.array(time_list) * time_scale
		pol_arr = np.array(pol_list)

		n_frac = max(1, int(len(pol_arr) * noise_fraction))
		sigma_pol = np.nanstd(pol_arr[:n_frac])
		sigma_pol = sigma_pol if (np.isfinite(sigma_pol) and sigma_pol > 0) else 1e-10
		snr = pol_arr / (sigma_pol + 1e-10)
		mask = snr_mask_with_fallback(snr, primary_threshold=5.0, fallback_threshold=2.0, min_points=2)
		if np.nansum(mask) < 2:
			print(f"Warning: band {band_idx + 1} has too few SNR points; skipping.")
			continue

		q_filt = q_norm[mask]
		u_filt = u_norm[mask]
		v_filt = v_norm[mask]
		color_filt = color_axis[mask]
		time_filt_s = np.array(time_list)[mask]

		p_frac = np.sqrt(q_filt ** 2 + u_filt ** 2 + v_filt ** 2)

		if force_surface:
			vecs = np.vstack([q_filt, u_filt, v_filt])
			norms = np.linalg.norm(vecs, axis=0)
			norms[norms == 0] = 1.0
			q_filt = q_filt / norms
			u_filt = u_filt / norms
			v_filt = v_filt / norms
			q_filt *= 1.002
			u_filt *= 1.002
			v_filt *= 1.002

		sigma_q, sigma_u, sigma_v = _compute_poincare_point_errors(
			noise_ref,
			point_times=np.asarray(time_filt_s, dtype=float),
			noise_fraction=noise_fraction,
		)
		sigma_lon_deg, sigma_lat_deg = _poincare_angle_errors_deg(
			q_filt, u_filt, v_filt, sigma_q, sigma_u, sigma_v
		)

		band_tracks.append({
			'band_idx': band_idx,
			'b_start': b_start,
			'b_stop': b_stop,
			'q': q_filt,
			'u': u_filt,
			'v': v_filt,
			'color': color_filt,
			'time_s': time_filt_s,
			'sigma_lon': sigma_lon_deg,
			'sigma_lat': sigma_lat_deg,
			'sigma_q': sigma_q,
			'sigma_u': sigma_u,
			'sigma_v': sigma_v,
			'p_frac': p_frac,
		})

	if not band_tracks:
		print("Warning: no valid subband tracks to plot.")
		return

	style = plot_style()
	fig = plt.figure(figsize=pub_figsize(height_ratio=0.92))
	ax = fig.add_subplot(111, projection='3d')

	u_s = np.linspace(0, 2 * np.pi, 100)
	v_s = np.linspace(0,     np.pi, 100)
	xs  = np.outer(np.cos(u_s), np.sin(v_s))
	ys  = np.outer(np.sin(u_s), np.sin(v_s))
	zs  = np.outer(np.ones_like(u_s), np.cos(v_s))

	ax.plot_surface(xs, ys, zs, color='lightgray', alpha=0.2, rstride=4, cstride=4,
					linewidth=0, antialiased=True, zorder=1)
	n_grid = 12
	for lat in np.linspace(0, np.pi, n_grid, endpoint=False)[1:]:
		x_lat = np.cos(u_s) * np.sin(lat)
		y_lat = np.sin(u_s) * np.sin(lat)
		z_lat = np.full_like(u_s, np.cos(lat))
		ax.plot(x_lat, y_lat, z_lat, color='gray', alpha=0.3, linewidth=0.5)
	for lon in np.linspace(0, 2*np.pi, n_grid, endpoint=False):
		x_lon = np.cos(lon) * np.sin(v_s)
		y_lon = np.sin(lon) * np.sin(v_s)
		z_lon = np.cos(v_s)
		ax.plot(x_lon, y_lon, z_lon, color='gray', alpha=0.3, linewidth=0.5)

	all_colors = np.concatenate([track['color'] for track in band_tracks])
	norm = plt.Normalize(vmin=np.nanmin(all_colors), vmax=np.nanmax(all_colors))
	band_colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(band_tracks))))

	def _sph_to_cart(lon_d: float, lat_d: float, radius: float) -> Tuple[float, float, float]:
		lon_r = np.radians(lon_d)
		lat_r = np.radians(lat_d)
		x = radius * np.cos(lat_r) * np.cos(lon_r)
		y = radius * np.cos(lat_r) * np.sin(lon_r)
		z = radius * np.sin(lat_r)
		return float(x), float(y), float(z)

	legend_handles = []
	for i_track, track in enumerate(band_tracks):
		edge_color = band_colors[i_track]
		point_sizes = 40.0
		sc = ax.scatter(
			track['q'], track['u'], track['v'],
			c=track['color'], cmap='plasma', norm=norm,
			s=point_sizes, alpha=1,
			edgecolors=edge_color, linewidth=0.8, zorder=200,
			depthshade=True,
		)

		lon_deg = np.degrees(np.arctan2(track['u'], track['q']))
		r_vec = np.sqrt(track['q']**2 + track['u']**2 + track['v']**2)
		lat_deg = np.degrees(np.arcsin(np.clip(track['v'] / (r_vec + 1e-20), -1.0, 1.0)))

		for i in range(len(track['q'])):
			if not (np.isfinite(lon_deg[i]) and np.isfinite(lat_deg[i]) and np.isfinite(r_vec[i])):
				continue
			dlon = float(track['sigma_lon'][i]) if np.isfinite(track['sigma_lon'][i]) else 0.0
			dlat = float(track['sigma_lat'][i]) if np.isfinite(track['sigma_lat'][i]) else 0.0
			rr = float(r_vec[i])
			cap_deg = _cap_size_deg(dlon, dlat)
			if dlon > 0:
				x1, y1, z1 = _sph_to_cart(lon_deg[i] - dlon, lat_deg[i], rr)
				x2, y2, z2 = _sph_to_cart(lon_deg[i] + dlon, lat_deg[i], rr)
				ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
				y1a, y1b = lat_deg[i] - cap_deg, lat_deg[i] + cap_deg
				xa1, ya1, za1 = _sph_to_cart(lon_deg[i] - dlon, y1a, rr)
				xb1, yb1, zb1 = _sph_to_cart(lon_deg[i] - dlon, y1b, rr)
				xa2, ya2, za2 = _sph_to_cart(lon_deg[i] + dlon, y1a, rr)
				xb2, yb2, zb2 = _sph_to_cart(lon_deg[i] + dlon, y1b, rr)
				ax.plot([xa1, xb1], [ya1, yb1], [za1, zb1], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
				ax.plot([xa2, xb2], [ya2, yb2], [za2, zb2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
			if dlat > 0:
				lat_lo = max(-89.9, lat_deg[i] - dlat)
				lat_hi = min(89.9, lat_deg[i] + dlat)
				x1, y1, z1 = _sph_to_cart(lon_deg[i], lat_lo, rr)
				x2, y2, z2 = _sph_to_cart(lon_deg[i], lat_hi, rr)
				ax.plot([x1, x2], [y1, y2], [z1, z2], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
				x1a, y1a, z1a = _sph_to_cart(lon_deg[i] - cap_deg, lat_lo, rr)
				x1b, y1b, z1b = _sph_to_cart(lon_deg[i] + cap_deg, lat_lo, rr)
				x2a, y2a, z2a = _sph_to_cart(lon_deg[i] - cap_deg, lat_hi, rr)
				x2b, y2b, z2b = _sph_to_cart(lon_deg[i] + cap_deg, lat_hi, rr)
				ax.plot([x1a, x1b], [y1a, y1b], [z1a, z1b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)
				ax.plot([x2a, x2b], [y2a, y2b], [z2a, z2b], color='0.45', linewidth=0.7, alpha=0.6, zorder=150)

		if circle_fit_mode is not None and len(track['q']) >= 3:
			points_xyz = np.column_stack([track['q'], track['u'], track['v']])
			segments = _build_circle_segments(len(track['q']), circle_fit_segments)
			for i_seg, (s_idx, e_idx) in enumerate(segments):
				weights = _poincare_circle_weights(
					track['sigma_q'][s_idx:e_idx + 1],
					track['sigma_u'][s_idx:e_idx + 1],
					track['sigma_v'][s_idx:e_idx + 1],
				)
				fit = _fit_circle_on_sphere(
					points_xyz[s_idx:e_idx + 1],
					mode=circle_fit_mode,
					weights=weights,
				)
				if fit is None:
					continue
				_report_circle_fit(fit, i_seg)
				arc = fit['arc_xyz']
				ax.plot(arc[:, 0], arc[:, 1], arc[:, 2],
						linestyle='-', linewidth=style['line'], alpha=0.95,
						color='black', zorder=140)

		label = (
			f"Band {track['band_idx'] + 1}: "
			f"{freq_mhz[track['b_start']]:.1f}-"
			f"{freq_mhz[track['b_stop'] - 1]:.1f} MHz"
		)
		legend_handles.append(
			plt.Line2D([0], [0], marker='o', color='none',
					   markerfacecolor='none', markeredgecolor=edge_color,
					   markeredgewidth=1.3, markersize=7, label=label)
		)

	if len(legend_handles) > 0:
		ax.legend(handles=legend_handles, fontsize=style['legend'], loc='upper left')

	mean_q = np.concatenate([track['q'] for track in band_tracks])
	mean_u = np.concatenate([track['u'] for track in band_tracks])
	mean_v = np.concatenate([track['v'] for track in band_tracks])
	mean_vec = np.array([np.nanmean(mean_q), np.nanmean(mean_u), np.nanmean(mean_v)])
	norm_vec = np.linalg.norm(mean_vec)
	if norm_vec > 0:
		azim = np.degrees(np.arctan2(mean_vec[1], mean_vec[0]))
		elev = np.degrees(np.arcsin(mean_vec[2] / norm_vec))
		ax.view_init(elev=elev, azim=azim)

	cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02,
						orientation='horizontal', fraction=0.04)
	cbar.set_label(color_label, fontsize=style['label'], labelpad=5)
	cbar.ax.tick_params(labelsize=style['tick'])

	ax.set_xlabel('Q', fontsize=style['label'], labelpad=-6)
	ax.set_ylabel('U', fontsize=style['label'], labelpad=-6)
	ax.set_zlabel('V', fontsize=style['label'], labelpad=-6)
	try:
		ax.xaxis.set_label_position('left')
		ax.yaxis.set_label_position('right')
	except Exception:
		pass
	ax.set_xlim([-1.1, 1.1])
	ax.set_ylim([-1.1, 1.1])
	ax.set_zlim([-1.1, 1.1])
	ax.set_box_aspect([1, 1, 1])
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])

	plt.subplots_adjust(left=0.06, right=0.94, top=0.94, bottom=0.06)
	if interactive:
		plt.show()
	_savefig(output_file, dpi=600, bbox_inches='tight')
	print(f"Poincaré subband sphere plot saved to {output_file}")
	plt.close()


def plot_poincare_projections(
		time_series_data: Dict,
		output_file: str = 'poincare_projections.png',
		projection_type: str = 'all',
		n_time_bins: Optional[int] = None,
		noise_fraction: float = 0.1,
		snr_threshold: float = 5.0,
		time_unit: str = 's',
		force_surface: bool = False,
		rm_results: Optional[Dict] = None,
		center: Optional[Tuple[float, float, float]] = None,
		offpulse_std: Optional[Dict] = None,
		circle_fit_mode: Optional[str] = None,
		circle_fit_segments: Optional[List[Tuple[int, int]]] = None,
		pcrop: bool = False):
	"""
	Generate a 2×2 panel of 2-D cropped projections of the Poincaré sphere.

	The projections are:

	* **Gnomonic** (central/tangent-plane) – every great-circle arc (Faraday
	  rotation path) maps to a straight line, making it ideal for measuring the
	  PA rotation rate at a glance.
	* **Stereographic** – conformal (angle-preserving), so the local shape of
	  the polarisation ellipse trajectory is faithfully rendered.  Points near
	  the projection centre look exactly as they do on the sphere.
	* **Azimuthal equidistant** – preserves arc-length from the projection
	  centre, useful for comparing radial excursions in different directions.
		* **Orthographic** – the "view from outside" hemisphere projection.
			Intuitive because it mimics a photograph of the sphere from far away; the
			equatorial Q–U plane shows the linear-polarisation disc.
		* **Equirectangular** – simple longitude/latitude mapping (Plate Carrée).
		* **Robinson** – pseudocylindrical world projection with balanced distortion.

	All four projections are centred on the mean Stokes vector of the data so
	the track is always near the centre where distortion is smallest.  The
	gnomonic projection is additionally cropped to ±45° from the tangent point
	(a reasonable half-sky for most FRB/pulsar PA swings); the others show the
	full visible hemisphere.

	Colour encodes time (same plasma palette as ``plot_poincare_sphere``).

	Parameters
	----------
	time_series_data : dict
		Dictionary with keys ``'time'``, ``'I'``, ``'Q'``, ``'U'`` (and
		optionally ``'V'``) containing 2-D arrays (time × frequency or
		frequency × time).
	output_file : str
		Path for the saved PNG.
	n_time_bins : int, optional
		Number of time bins to average into before projecting.  ``None`` keeps
		all samples.
	noise_fraction : float
		Fraction of the time axis used to estimate off-pulse noise.
	snr_threshold : float
		Minimum linear-polarisation SNR threshold.
	time_unit : str
		Time unit label (``'s'``, ``'ms'``, or ``'us'``).
	force_surface : bool
		If ``True`` normalise all vectors to the unit sphere surface before
		projecting.
	rm_results : dict, optional
		Pre-computed binned Stokes parameters from ``fit_rm_time_series``.
		When supplied the function uses the pre-computed ``q_bin``/``u_bin``
		values instead of re-binning from the raw cubes.
	center : tuple(float, float, float), optional
		(x, y, z) unit vector used as the projection centre for all four
		projections.  Defaults to the mean Stokes vector of the data.
	"""
	style = plot_style()

	if time_series_data is None:
		raise ValueError("plot_poincare_projections requires time_series_data.")

	I_cube = time_series_data['I']
	Q_cube = time_series_data['Q']
	U_cube = time_series_data['U']
	V_cube = time_series_data.get('V', None)
	times  = time_series_data['time']
	n_time = len(times)
	noise_ref = offpulse_std if offpulse_std is not None else time_series_data

	use_rm = rm_results is not None and 'q_bin' in rm_results
	if use_rm:
		q_norm     = np.array(rm_results['q_bin'])
		u_norm     = np.array(rm_results['u_bin'])
		v_norm     = np.array(rm_results.get('v_bin', np.zeros_like(q_norm)))
		color_axis = np.array(rm_results['time'])
		orig_idx = np.arange(q_norm.size, dtype=int)
		pol_list   = np.sqrt(q_norm**2 + u_norm**2)
		rm_arr = np.asarray(rm_results.get('rm', np.full_like(q_norm, np.nan)), dtype=float)
		mask = np.isfinite(q_norm) & np.isfinite(u_norm) & np.isfinite(v_norm) & np.isfinite(rm_arr)

		if not np.all(mask):
			q_norm, u_norm, v_norm = q_norm[mask], u_norm[mask], v_norm[mask]
			color_axis = color_axis[mask]
			pol_list   = pol_list[mask]
			orig_idx = orig_idx[mask]
		notnan = (~np.isnan(q_norm)) & (~np.isnan(u_norm)) & (~np.isnan(v_norm))
		q_norm, u_norm, v_norm = q_norm[notnan], u_norm[notnan], v_norm[notnan]
		color_axis = color_axis[notnan]
		pol_list   = pol_list[notnan]
		orig_idx = orig_idx[notnan]

	if not use_rm:
		if I_cube.ndim != 2:
			raise ValueError("Time-series data must be 2D.")
		time_axis = 0 if I_cube.shape[0] == n_time else 1
		bin_size  = max(1, n_time // n_time_bins) if (n_time_bins and n_time_bins > 0) else 1
		n_bins    = (n_time + bin_size - 1) // bin_size
		q_list, u_list, v_list, pol_list, time_list = [], [], [], [], []
		for i in range(n_bins):
			s, e = i * bin_size, min((i + 1) * bin_size, n_time)
			if e <= s:
				continue
			time_list.append(np.nanmean(times[s:e]))
			sl = (slice(s, e), slice(None)) if time_axis == 0 else (slice(None), slice(s, e))
			I_m = np.nanmean(I_cube[sl]);  Q_m = np.nanmean(Q_cube[sl])
			U_m = np.nanmean(U_cube[sl])
			V_m = np.nanmean(V_cube[sl]) if V_cube is not None else 0.0
			q_list.append(Q_m / (I_m + 1e-10)); u_list.append(U_m / (I_m + 1e-10))
			v_list.append(V_m / (I_m + 1e-10))
			pol_list.append(np.sqrt(Q_m**2 + U_m**2))
		q_norm     = np.array(q_list)
		u_norm     = np.array(u_list)
		v_norm     = np.array(v_list)
		color_axis = np.array(time_list)
		orig_idx = np.arange(q_norm.size, dtype=int)

	unit = time_unit.lower()
	if unit == 'ms':
		color_axis *= 1e3; color_label = "Time [ms]"
	elif unit in ('us', 'µs'):
		color_axis *= 1e6; color_label = "Time (µs)"
	else:
		color_label = "Time (s)"

	n_frac   = max(1, int(len(pol_list) * noise_fraction))
	sigma_p  = np.nanstd(pol_list[:n_frac]) or 1e-10
	snr      = np.array(pol_list) / sigma_p
	if rm_results is not None and 'valid_bins' in rm_results:
		mask = np.ones(q_norm.shape[0], dtype=bool)
	else:
		mask = snr_mask_with_fallback(snr, primary_threshold=snr_threshold, fallback_threshold=2.0, min_points=2)
		if np.nansum(mask) < 2:
			print("Error: fewer than 2 points survive SNR cut in projections.")
			return

	filtered_idx = np.asarray(orig_idx[mask], dtype=int)
	q_f = q_norm[mask]
	u_f = u_norm[mask]
	v_f = v_norm[mask]
	c_f = color_axis[mask]

	p_frac = np.sqrt(q_f**2 + u_f**2 + v_f**2)

	if force_surface:
		r = np.sqrt(q_f**2 + u_f**2 + v_f**2) 
		r[r == 0] = 1.0

		q_f /= r
		u_f /= r
		v_f /= r

	r_f   = np.sqrt(q_f**2 + u_f**2 + v_f**2)
	r_f   = np.where(r_f < 1e-10, 1e-10, r_f)
	lon_f = np.degrees(np.arctan2(u_f, q_f))
	lat_f = np.degrees(np.arcsin(np.clip(v_f / r_f, -1.0, 1.0)))

	point_times_s = np.asarray(c_f, dtype=float) / (1e3 if unit == 'ms' else (1e6 if unit in ('us', 'µs') else 1.0))
	sigma_q, sigma_u, sigma_v = _compute_poincare_point_errors(
		noise_ref,
		point_times=point_times_s,
		noise_fraction=noise_fraction,
	)
	sigma_lon_deg, sigma_lat_deg = _poincare_angle_errors_deg(
		q_f, u_f, v_f, sigma_q, sigma_u, sigma_v
	)

	circle_fits = []
	if circle_fit_mode is not None and len(q_f) >= 3:
		segments = _build_circle_segments(len(q_f), circle_fit_segments, filtered_indices=filtered_idx)
		points_xyz = np.column_stack([q_f, u_f, v_f])
		for i_seg, (s_idx, e_idx) in enumerate(segments):
			weights = _poincare_circle_weights(
				sigma_q[s_idx:e_idx + 1],
				sigma_u[s_idx:e_idx + 1],
				sigma_v[s_idx:e_idx + 1],
			)
			fit = _fit_circle_on_sphere(
				points_xyz[s_idx:e_idx + 1],
				mode=circle_fit_mode,
				weights=weights,
			)
			if fit is None:
				continue
			_report_circle_fit(fit, i_seg)
			arc = fit['arc_xyz']
			lon_arc = np.degrees(np.arctan2(arc[:, 1], arc[:, 0]))
			lat_arc = np.degrees(np.arcsin(np.clip(arc[:, 2], -1.0, 1.0)))
			circle_fits.append((i_seg, lon_arc, lat_arc))

	if center is not None:
		cx, cy, cz = np.array(center, dtype=float)
		cn = np.sqrt(cx**2 + cy**2 + cz**2)
		cx, cy, cz = (cx/cn, cy/cn, cz/cn) if cn > 1e-10 else (0., 0., 1.)
	else:
		cx, cy, cz = (0., 0., 1.)

	lon0 = np.degrees(np.arctan2(cy, cx))
	lat0 = np.degrees(np.arcsin(np.clip(cz, -1.0, 1.0)))

	try:
		from mpl_toolkits.basemap import Basemap as _Basemap
	except ImportError:
		print("Warning: mpl_toolkits.basemap not available; skipping projection panel.")
		return

	_btest = _Basemap(projection='gnom', lat_0=lat0, lon_0=lon0,
					  width=2e7, height=2e7, rsphere=1.0)
	mx_f, my_f = _btest(lon_f, lat_f)
	mx_f = np.array(mx_f, dtype=float); my_f = np.array(my_f, dtype=float)
	fin   = np.isfinite(mx_f) & np.isfinite(my_f)
	if not np.any(fin):
		print("Warning: no finite projected points; skipping projection panel.")
		return
	span  = max(np.ptp(mx_f[fin]), np.ptp(my_f[fin]))
	half  = max(span * 0.5 * 1.20, 0.05)
	half = max(half, np.tan(np.radians(30)))

	ang_half  = np.degrees(np.arctan(half))
	grid_step = 10 if ang_half < 45 else 30

	projection_map = {
		'gnom': ('gnom', 'Gnomonic\n(great circles → straight lines)'),
		'stere': ('stere', 'Stereographic\n(conformal / angle-preserving)'),
		'aeqd': ('aeqd', 'Azimuthal Equidistant\n(arc-length preserved)'),
		'ortho': ('ortho', 'Orthographic\n(hemisphere view)'),
		'equirect': ('cyl', 'Equirectangular\n(Plate Carrée)'),
		'robin': ('robin', 'Robinson\n(pseudocylindrical)'),
	}
	proj_key = str(projection_type).lower()
	if proj_key == 'all':
		projections = [
			projection_map['gnom'],
			projection_map['stere'],
			projection_map['aeqd'],
			projection_map['ortho'],
			projection_map['equirect'],
			projection_map['robin'],
		]
		n_proj = len(projections)
		ncols = 3 if n_proj > 4 else 2
		nrows = int(np.ceil(n_proj / ncols))
		fig, axes = plt.subplots(
			nrows, ncols,
			figsize=pub_figsize(height_ratio=1.0),
		)
		axes = np.atleast_1d(axes).ravel()
		is_all = True
	else:
		if proj_key not in projection_map:
			raise ValueError(
				"Invalid projection_type. Choose from: all, gnom, stere, aeqd, ortho, equirect, robin"
			)
		projections = [projection_map[proj_key]]
		fig, ax_single = plt.subplots(1, 1, figsize=pub_figsize(height_ratio=0.75))
		axes = [ax_single]
		is_all = False

	if is_all and len(axes) > len(projections):
		for ax in axes[len(projections):]:
			ax.axis('off')

	norm = plt.Normalize(vmin=np.nanmin(c_f), vmax=np.nanmax(c_f))

	for ax, (proj, _title) in zip(axes, projections):
		#lon0_use = 0.0 if proj == 'robin' else lon0
		lon0_use = lon0
		pa_crop_ylim = None
		if proj == 'ortho':
			bsmp = _Basemap(
				projection='ortho', lat_0=lat0, lon_0=lon0_use,
				ax=ax, rsphere=1.0,
			)
		elif proj == 'cyl':
			bsmp = _Basemap(
				projection='cyl', lon_0=lon0_use,
				llcrnrlon=-180, urcrnrlon=180,
				llcrnrlat=-90, urcrnrlat=90,
				ax=ax, rsphere=1.0,
			)
		elif proj == 'robin':
			bsmp = _Basemap(projection='robin', lon_0=lon0_use,
							ax=ax, rsphere=1.0)
			if pcrop:
				lat_fin = lat_f[np.isfinite(lat_f)]
				if lat_fin.size:
					lat_lo = float(np.nanmin(lat_fin))
					lat_hi = float(np.nanmax(lat_fin))
					pad = 0.10 * (lat_hi - lat_lo)
					if pad <= 0:
						pad = 5.0
					lat_lo = max(-90.0, lat_lo - pad)
					lat_hi = min(90.0, lat_hi + pad)
					_, y_lo = bsmp(lon0_use, lat_lo)
					_, y_hi = bsmp(lon0_use, lat_hi)
					pa_crop_ylim = (float(y_lo), float(y_hi))
		else:
			bsmp = _Basemap(
				projection=proj, lat_0=lat0, lon_0=lon0_use,
				width=2*half, height=2*half,
				ax=ax, rsphere=1.0,
			)

		bsmp.drawmapboundary(fill_color='white', zorder=0)
		if proj == 'ortho':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[False, False, False, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, False, False, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
		elif proj == 'cyl':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
		elif proj == 'robin':
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1,
				rotation=35)
		else:
			bsmp.drawparallels(
				np.arange(-90, 91, grid_step),
				labels=[True, False, False, True],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)
			bsmp.drawmeridians(
				np.arange(-180, 181, grid_step),
				labels=[False, True, True, False],
				fontsize=style['annotation'], linewidth=0.5, color='lightgray', zorder=1)

		pole_labels = {
			'+Q': ( 0.0,  0.0), '-Q': (180.0,  0.0),
			'+U': (90.0,  0.0), '-U': (-90.0,  0.0),
			'+V': ( 0.0, 90.0), '-V': (  0.0, -90.0),
		}
		for lbl, (plon, plat) in pole_labels.items():
			try:
				px, py = bsmp(plon, plat)
				if np.isfinite(px) and np.isfinite(py):
					ax.annotate(lbl, (px, py), fontsize=style['annotation'], color='steelblue',
								ha='center', va='center',
								bbox=dict(boxstyle='round,pad=0.1', fc='white',
										  ec='none', alpha=0.6), zorder=5)
			except Exception:
				pass

		sx, sy = bsmp(lon_f, lat_f)
		sx = np.array(sx, dtype=float); sy = np.array(sy, dtype=float)
		fin_s = np.isfinite(sx) & np.isfinite(sy)
		if np.any(fin_s):
			scatter_sizes = 40.0
			ax.scatter(sx[fin_s], sy[fin_s],
					   c=c_f[fin_s], cmap='plasma', norm=norm,
					   s=scatter_sizes, edgecolors='black', linewidths=0.6,
					   zorder=4, alpha=1.0, marker='o')

			x_span = bsmp.xmax - bsmp.xmin
			y_span = bsmp.ymax - bsmp.ymin
			dx_max = 0.25 * x_span
			dy_max = 0.25 * y_span
			for j in np.where(fin_s)[0]:
				try:
					x0, y0 = bsmp(lon_f[j], lat_f[j])
					x_lon, y_lon = bsmp(lon_f[j] + sigma_lon_deg[j], lat_f[j])
					x_lat, y_lat = bsmp(lon_f[j], lat_f[j] + sigma_lat_deg[j])
					if not (np.isfinite(x0) and np.isfinite(y0)):
						continue
					dx = np.sqrt((x_lon - x0) ** 2 + (x_lat - x0) ** 2)
					dy = np.sqrt((y_lon - y0) ** 2 + (y_lat - y0) ** 2)
					if np.isfinite(dx) and np.isfinite(dy) and dx <= dx_max and dy <= dy_max:
						ax.errorbar(x0, y0, xerr=dx, yerr=dy, fmt='none',
									ecolor='gray', elinewidth=0.7, alpha=0.5,
									capsize=2.5, capthick=0.7, zorder=3)
				except Exception:
					continue

		if circle_fits:
			for i_seg, lon_arc, lat_arc in circle_fits:
				arc_segments = _split_lon_lat_segments(lon_arc, lat_arc, lon0_use)
				for seg_lon, seg_lat in arc_segments:
					tx, ty = bsmp(seg_lon, seg_lat)
					tx = np.asarray(tx, dtype=float)
					ty = np.asarray(ty, dtype=float)
					ok = np.isfinite(tx) & np.isfinite(ty)
					if np.nansum(ok) >= 2:
						ax.plot(tx[ok], ty[ok], linestyle='-', linewidth=style['line'],
								color='black', alpha=0.95, zorder=2)

		if pcrop and pa_crop_ylim is not None:
			ax.set_ylim(*pa_crop_ylim)

		ax.tick_params(axis='both', labelsize=style['tick'])

	if is_all:
		fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.08,
							hspace=0.15, wspace=0.15)
		cax = fig.add_axes([0.25, 0.035, 0.50, 0.016])
	else:
		fig.subplots_adjust(left=0.10, right=0.93, top=0.90, bottom=0.14)
		cax = fig.add_axes([0.22, -0.05, 0.56, 0.025])
	sm  = plt.cm.ScalarMappable(cmap='plasma', norm=norm)
	sm.set_array([])
	cb  = fig.colorbar(sm, cax=cax, orientation='horizontal')
	cb.set_label(color_label, fontsize=style['label'])
	cb.ax.tick_params(labelsize=style['tick'])

	_savefig(output_file, dpi=600, bbox_inches='tight')
	print(f"Poincaré projection panel saved to {output_file}")
	plt.close()


def plot_rm_time_series(time_array: np.ndarray, 
						rm_results: Dict,
						output_file: str = 'rm_time_series.png',
						time_profile: Optional[np.ndarray] = None,
						separate_peaks: bool = False,
						min_gap_bins: int = 3,
						min_peak_bins: int = 3,
						max_merge_gap: int = 0,
						time_series_data: Optional[Dict] = None,
						freq_hz: Optional[np.ndarray] = None,
						n_rm_bins: int = 20,
						pa_scrunch: int = 1,
						noise_fraction: float = 0.1,
						offpulse_std: Optional[np.ndarray] = None,
						full_time_series: Optional[np.ndarray] = None,
						peak_mask_bounds: Optional[List[Tuple[int, int]]] = None,
						show_full_time: bool = True,
						show_legends: bool = True,
						rm_fit_start_ms: Optional[float] = None,
						):
	"""
	Plot RM as a function of time.

	rm_fit_start_ms : if set, overlay the weighted straight-line fit to the binned RMs with
		t > rm_fit_start_ms (ms), i.e. dRM/dt as computed by ``frbop rm-evol --fit-start``.
	"""
	from .data_io import find_peak_regions  # local import to avoid circular

	_xlim_full_time = full_time_series  # save before local variable overwrites it
	_peak_bounds = peak_mask_bounds  # save before local variable overwrites it

	style = plot_style()

	if separate_peaks and time_profile is not None:
		snr_array = rm_results.get('snr', None)
		peak_regions = find_peak_regions(time_profile, snr_array, min_gap_bins,
										 min_peak_bins, max_merge_gap)
		n_peaks = len(peak_regions)
		print(f"\nIdentified {n_peaks} separate peak region(s):")
		for i, (start, end) in enumerate(peak_regions):
			print(f"  Peak {i+1}: bins {start}-{end} ({end-start+1} bins)")
	else:
		peak_regions = [(0, len(time_array) - 1)]
		n_peaks = 1

	fig = plt.figure(
		figsize=pub_figsize(height_ratio=1.45),
		constrained_layout=False,
	)
	gs = GridSpec(4, n_peaks, figure=fig, height_ratios=[1, 1, 1, 1], hspace=0, wspace=0.3)
	fig.subplots_adjust(left=0.18, right=0.95, top=0.98, bottom=0.07)
	axes = np.empty((4, n_peaks), dtype=object)
	for col in range(n_peaks):
		for row in range(4):
			if row == 0:
				axes[row, col] = fig.add_subplot(gs[row, col])
			else:
				axes[row, col] = fig.add_subplot(gs[row, col], sharex=axes[0, col])

	if 'snr' in rm_results and np.any(rm_results['snr'] > 0):
		snr_threshold = 5.0
		good_signal = rm_results['snr'] >= snr_threshold
	else:
		good_signal = np.ones(len(time_array), dtype=bool)

	for peak_idx, (start_idx, end_idx) in enumerate(peak_regions):
		peak_mask = np.zeros(len(time_array), dtype=bool)
		peak_mask[start_idx:end_idx+1] = True

		time_peak = time_array[peak_mask]
		good_signal_peak = good_signal[peak_mask]

		full_time = None
		snr_full = None
		P_frac_full = None
		L_frac_full = None
		V_frac_full = None
		if time_series_data is not None and 'time' in time_series_data:
			full_time = np.asarray(time_series_data['time'])
			if time_series_data['I'].ndim == 2:
				if time_series_data['I'].shape[0] == len(full_time):
					time_axis_dim = 0
				elif time_series_data['I'].shape[1] == len(full_time):
					time_axis_dim = 1
				else:
					time_axis_dim = 0
			else:
				time_axis_dim = 0
			_time_axis_dim = time_axis_dim

			if time_axis_dim == 0:
				I_full = np.nanmean(time_series_data['I'], axis=1)
				Q_full = np.nanmean(time_series_data['Q'], axis=1)
				U_full = np.nanmean(time_series_data['U'], axis=1)
				V_full = np.nanmean(time_series_data['V'], axis=1) if 'V' in time_series_data else np.zeros_like(I_full)
			else:
				I_full = np.nanmean(time_series_data['I'], axis=0)
				Q_full = np.nanmean(time_series_data['Q'], axis=0)
				U_full = np.nanmean(time_series_data['U'], axis=0)
				V_full = np.nanmean(time_series_data['V'], axis=0) if 'V' in time_series_data else np.zeros_like(I_full)

			pol_int_full = np.sqrt(Q_full**2 + U_full**2)
			P_frac_full = np.sqrt(Q_full**2 + U_full**2 + V_full**2) / (I_full + 1e-10)
			L_full = np.sqrt(Q_full**2 + U_full**2)
			L_frac_full = L_full / (I_full + 1e-10)
			V_frac_full = V_full / (I_full + 1e-10)

			if len(full_time) > 0:
				if separate_peaks:
					dt = np.median(np.diff(full_time)) if len(full_time) > 1 else 0.0
					pad = dt / 2.0
					full_mask = (full_time >= (full_time[start_idx] - pad)) & (full_time <= (full_time[end_idx] + pad))
				else:
					full_mask = np.ones_like(full_time, dtype=bool)
			else:
				full_mask = np.ones_like(full_time, dtype=bool)

			if not np.any(full_mask):
				if len(full_time) > 0:
					centre = 0.5 * (full_time[start_idx] + full_time[end_idx]) if separate_peaks else full_time[0]
					idx = int(np.argmin(np.abs(full_time - centre)))
					full_mask = np.zeros_like(full_time, dtype=bool)
					full_mask[idx] = True
				else:
					full_mask = np.ones_like(full_time, dtype=bool)

			if offpulse_std is not None:
				n_freq_plot = offpulse_std.shape[1] if offpulse_std.ndim > 1 else 1
				noise_i_full = float(np.nanmedian(offpulse_std[0])) / np.sqrt(n_freq_plot)
				noise_est = noise_i_full if noise_i_full > 0 else max(np.nanmedian(I_full) * 0.1, 1e-10)
			else:
				n_frac = max(1, int(len(I_full) * noise_fraction))
				noise_est = np.nanstd(I_full[:n_frac])
			if noise_est <= 0:
				mad = np.nanmedian(np.abs(I_full - np.nanmedian(I_full)))
				if mad > 0:
					noise_est = mad / 0.6745
				else:
					noise_est = max(np.nanmedian(I_full) * 0.1, 1e-10)

			snr_full = pol_int_full / (noise_est + 1e-10)

		# ── Row 0: PA / EA (TOP panel) ─────────────────────────────────────
		ax_pa = axes[0, peak_idx]
		if time_series_data is not None and full_time is not None:
			Q_vals = Q_full[full_mask]
			U_vals = U_full[full_mask]
			V_vals = V_full[full_mask] if 'V' in time_series_data else np.zeros_like(Q_vals)
			times_ms = full_time[full_mask] * 1e3

			pa_rad = 0.5 * np.arctan2(U_vals, Q_vals)
			pa_deg = np.degrees(np.unwrap(pa_rad))

			P_amp = np.sqrt(Q_vals**2 + U_vals**2 + V_vals**2) + 1e-10
			sin_arg = np.clip(V_vals / P_amp, -1.0, 1.0)
			ea_rad = 0.5 * np.arcsin(sin_arg)
			ea_deg = np.degrees(ea_rad)

			n_frac_pa = max(1, int(len(I_full) * noise_fraction))
			if offpulse_std is not None:
				# Per-channel noise; take median across channels for scalar estimate,
				# then scale for frequency averaging over n_freq channels
				n_freq_plot = offpulse_std.shape[1] if offpulse_std.ndim > 1 else 1
				sigma_Q = float(np.nanmedian(offpulse_std[1])) / np.sqrt(n_freq_plot)
				sigma_U = float(np.nanmedian(offpulse_std[2])) / np.sqrt(n_freq_plot)
				sigma_V = float(np.nanmedian(offpulse_std[3])) / np.sqrt(n_freq_plot) if offpulse_std.shape[0] > 3 else 0.0
			else:
				n_frac_pa = max(1, int(len(I_full) * noise_fraction))
				sigma_Q = np.nanstd(Q_full[:n_frac_pa])
				sigma_U = np.nanstd(U_full[:n_frac_pa])
				sigma_V = np.nanstd(V_full[:n_frac_pa]) if 'V' in time_series_data else 0.0
				if sigma_Q <= 0:
					mad_q = np.nanmedian(np.abs(Q_full - np.nanmedian(Q_full)))
					sigma_Q = mad_q / 0.6745 if mad_q > 0 else 1e-10
				if sigma_U <= 0:
					mad_u = np.nanmedian(np.abs(U_full - np.nanmedian(U_full)))
					sigma_U = mad_u / 0.6745 if mad_u > 0 else 1e-10
				if sigma_V <= 0 and 'V' in time_series_data:
					mad_v = np.nanmedian(np.abs(V_full - np.nanmedian(V_full)))
					sigma_V = mad_v / 0.6745 if mad_v > 0 else 1e-10

			P_lin_sq = Q_vals**2 + U_vals**2 + 1e-20
			pa_sigma_rad = 0.5 * np.sqrt((U_vals**2 * sigma_Q**2 + Q_vals**2 * sigma_U**2) / (P_lin_sq**2))
			pa_sigma_deg = np.degrees(pa_sigma_rad)

			sigma_P = np.sqrt((Q_vals**2 * sigma_Q**2 + U_vals**2 * sigma_U**2)) / (P_amp + 1e-10)
			sigma_VoverP = np.sqrt((sigma_V**2 / (P_amp**2)) + ((V_vals**2) * (sigma_P**2) / (P_amp**2 + 1e-20)))
			denom = np.sqrt(1.0 - (V_vals / P_amp)**2 + 1e-20)
			ea_sigma_rad = 0.5 * (sigma_VoverP / denom)
			ea_sigma_deg = np.degrees(ea_sigma_rad)

			snr_i_full_pa = I_full / (noise_est + 1e-10)
			badi_pa = snr_i_full_pa < 2.0
			combined_pa = ~badi_pa[full_mask]
			bad_pa_err = pa_sigma_deg > 5.0
			bad_ea_err = ea_sigma_deg > 5.0
			mask_pa = combined_pa & ~bad_pa_err & ~bad_ea_err
			if _peak_bounds is not None:
				_peak_sel = np.zeros(len(times_ms), dtype=bool)
				for si, ei in _peak_bounds:
					_clip_ei = min(ei, len(full_time) - 1)
				_peak_sel |= (times_ms >= full_time[si] * 1e3 - 1.0) & (times_ms <= full_time[_clip_ei] * 1e3 + 1.0)
				mask_pa &= _peak_sel

			if pa_scrunch > 1 and np.any(mask_pa):
				t_good = times_ms[mask_pa]
				pa_good = pa_deg[mask_pa]
				ea_good = ea_deg[mask_pa]
				pa_sig_good = pa_sigma_deg[mask_pa]
				ea_sig_good = ea_sigma_deg[mask_pa]

				n_keep = len(t_good) // pa_scrunch
				bc, pa_b, pa_be, ea_b, ea_be, counts = [], [], [], [], [], []
				for g in range(n_keep):
					sel = slice(g * pa_scrunch, (g + 1) * pa_scrunch)
					w_pa = 1.0 / (pa_sig_good[sel]**2 + 1e-20)
					w_ea = 1.0 / (ea_sig_good[sel]**2 + 1e-20)
					bc.append(0.5 * (t_good[sel].min() + t_good[sel].max()))
					pa_b.append(np.nansum(w_pa * pa_good[sel]) / np.nansum(w_pa))
					pa_be.append(1.0 / np.sqrt(np.nansum(w_pa)))
					ea_b.append(np.nansum(w_ea * ea_good[sel]) / np.nansum(w_ea))
					ea_be.append(1.0 / np.sqrt(np.nansum(w_ea)))
					counts.append(pa_scrunch)

				bc      = np.array(bc)
				pa_b    = np.array(pa_b)
				pa_be   = np.array(pa_be)
				ea_b    = np.array(ea_b)
				ea_be   = np.array(ea_be)
				counts  = np.array(counts)
				MIN_BIN_POINTS = 2
				PA_ERR_MAX    = 20.0

				bin_ok = (
					np.isfinite(bc)
					& np.isfinite(pa_b) & np.isfinite(pa_be)
					& np.isfinite(ea_b) & np.isfinite(ea_be)
					& (pa_be <= PA_ERR_MAX) & (ea_be <= PA_ERR_MAX)
					& (counts >= MIN_BIN_POINTS)
				)
				if np.any(bin_ok):
					ax_pa.errorbar(bc[bin_ok], pa_b[bin_ok], yerr=pa_be[bin_ok], fmt='o', color=IBM_PALETTE[3], ecolor=IBM_PALETTE[3],
								   markersize=3, capsize=0, label='PA', zorder=2)
					ax_pa.errorbar(bc[bin_ok], ea_b[bin_ok], yerr=ea_be[bin_ok], fmt='s', color=IBM_PALETTE[0], ecolor=IBM_PALETTE[0],
								   markersize=3, capsize=0, label='EA', zorder=1)

			else:
				def scatter_runs(x, y, axis, **kwargs):
					if len(x) == 0:
						return
					idx = np.arange(len(x))
					splits = np.where(np.diff(idx) != 1)[0] + 1
					for seg in np.split(idx, splits):
						if len(seg) > 0:
							axis.scatter(x[seg], y[seg], **kwargs)

				scatter_runs(times_ms[mask_pa], pa_deg[mask_pa], ax_pa, color=IBM_PALETTE[3], s=8, label='PA', zorder=3)
				scatter_runs(times_ms[mask_pa], ea_deg[mask_pa], ax_pa, color=IBM_PALETTE[0], s=8, marker='s', label='EA', zorder=3)
				if np.any(mask_pa):
					ax_pa.errorbar(times_ms[mask_pa], pa_deg[mask_pa], yerr=pa_sigma_deg[mask_pa],
								   fmt='none', ecolor=IBM_PALETTE[3], alpha=0.6, capsize=0, zorder=2)
					ax_pa.errorbar(times_ms[mask_pa], ea_deg[mask_pa], yerr=ea_sigma_deg[mask_pa],
								   fmt='none', ecolor=IBM_PALETTE[0], alpha=0.6, capsize=0, zorder=1)

		ax_pa.set_ylabel('Angle [deg.]', fontsize=style['label'])
		if n_peaks > 1:
			ax_pa.set_title(f'Peak {peak_idx+1}: PA & EA', fontsize=style['title'], fontweight='bold')
		ax_pa.grid(True, alpha=0.3)
		if show_legends:
			ax_pa.legend(loc='upper right', fontsize=style['legend'], borderaxespad=0.9)
		ax_pa.tick_params(axis='both', labelsize=style['tick'], labelbottom=False)

		# ── Row 1: Pulse Profile + RM (MIDDLE panel) ────────────────────────
		ax_top_twin = axes[1, peak_idx]          # RM panel
		ax_top = axes[2, peak_idx]               # pulse profile panel
		ax_top_twin.set_ylabel(r'RM [rad m$^{{-2}}$]', fontsize=style['label'])
		ax_top_twin.tick_params(axis='both', labelsize=style['tick'], labelbottom=False)
		ax_top_twin.grid(True, alpha=0.3)

		rm_peak = rm_results['rm'][peak_mask]
		tms = time_peak * 1e3
		rm_err_peak = rm_results.get('rm_err', None)
		if rm_err_peak is not None:
			rm_err_peak = rm_err_peak[peak_mask]
			xerr_half = None
			if (full_time is not None and 'time_bin_start' in rm_results
					and 'time_bin_end' in rm_results):
				bs = rm_results['time_bin_start'][peak_mask]
				be = rm_results['time_bin_end'][peak_mask]
				xerr_half = (full_time[np.maximum(be - 1, 0)] - full_time[bs]) / 2 * 1e3
			ax_top_twin.errorbar(tms, rm_peak, yerr=rm_err_peak, xerr=xerr_half,
								 fmt='o', color=IBM_PALETTE[-1], markersize=5,
								 capsize=0, alpha=1,
								 markeredgecolor='white', markeredgewidth=1,
								 label='RM')
		else:
			ax_top_twin.plot(tms, rm_peak, 
			'o', color=IBM_PALETTE[-1], markersize=5, 
			markeredgecolor='white', markeredgewidth=1,
			label='RM')

		if rm_fit_start_ms is not None and rm_err_peak is not None:
			_sel = (tms > rm_fit_start_ms) & np.isfinite(rm_peak) & np.isfinite(rm_err_peak) & (rm_err_peak > 0)
			if _sel.sum() >= 3:
				_w = 1.0 / rm_err_peak[_sel] ** 2
				_A = np.vstack([np.ones(_sel.sum()), tms[_sel]]).T
				_cov = np.linalg.inv(_A.T @ (_A * _w[:, None]))
				_b = _cov @ (_A.T @ (_w * rm_peak[_sel]))
				_chi2 = float(np.sum(_w * (rm_peak[_sel] - _A @ _b) ** 2))
				_x = np.array([tms[_sel].min(), tms[_sel].max()])
				ax_top_twin.plot(_x, _b[0] + _b[1] * _x, color='k', linewidth=1.0, zorder=4,
								 label=rf'$d{{\rm RM}}/dt={_b[1]:.2f}\pm{np.sqrt(_cov[1, 1]):.2f}$')
				print(f"  dRM/dt (t > {rm_fit_start_ms} ms) = {_b[1]:+.3f} ± {np.sqrt(_cov[1, 1]):.3f} rad m^-2 ms^-1 "
					  f"(chi2 = {_chi2:.1f} for {int(_sel.sum()) - 2} dof)")

		rm_valid = rm_peak[np.isfinite(rm_peak)]
		if len(rm_valid) > 0:
			rm_avg = np.nanmean(rm_valid)
			ax_top_twin.axhline(y=rm_avg, color=IBM_PALETTE[-1], linestyle='--',
								linewidth=0.8, alpha=0.6, zorder=0)

		ax_top.plot(full_time[full_mask] * 1e3, I_full[full_mask], 'k-', linewidth=style['line']*.8, label='I')
		ax_top.set_ylabel(r'S [arb.]', fontsize=style['label'])
		ax_top.tick_params(axis='y', labelsize=style['tick'], labelleft=False)
		ax_top.plot(full_time[full_mask] * 1e3, L_full[full_mask], 'r-', linewidth=style['line']*.5, label='L', alpha=0.8)
		ax_top.plot(full_time[full_mask] * 1e3, V_full[full_mask], 'b-', linewidth=style['line']*.5, label='V', alpha=0.8)

		if time_series_data is not None and freq_hz is not None and not rm_results.get('is_binned', False):
			if time_series_data['I'].shape[0] == len(time_array):
				time_axis_dim = 0
			else:
				time_axis_dim = 1

			n_time = np.nansum(peak_mask)
			bin_size = max(1, n_time // n_rm_bins)
			n_bins_actual = (n_time + bin_size - 1) // bin_size

			binned_rm = []
			binned_rm_err = []
			binned_time = []

			if time_axis_dim == 0:
				I_full_tmp = np.nanmean(time_series_data['I'], axis=1)
				Q_tmp = time_series_data['Q']
				U_tmp = time_series_data['U']
			else:
				I_full_tmp = np.nanmean(time_series_data['I'], axis=0)
				Q_tmp = time_series_data['Q']
				U_tmp = time_series_data['U']
			n_frac_tmp = max(1, int(len(I_full_tmp) * noise_fraction))
			if time_axis_dim == 0:
				q_off_tmp = Q_tmp[:n_frac_tmp, :]
				u_off_tmp = U_tmp[:n_frac_tmp, :]
			else:
				q_off_tmp = Q_tmp[:, :n_frac_tmp]
				u_off_tmp = U_tmp[:, :n_frac_tmp]
			q_std_chan_tmp = np.nanstd(q_off_tmp, axis=0 if time_axis_dim == 0 else 1)
			u_std_chan_tmp = np.nanstd(u_off_tmp, axis=0 if time_axis_dim == 0 else 1)
			noise_q_tmp = np.nanmedian(q_std_chan_tmp) if np.nanmedian(q_std_chan_tmp) > 0 else (np.nanmean(q_std_chan_tmp) if np.nanmean(q_std_chan_tmp) > 0 else 1e-10)
			noise_u_tmp = np.nanmedian(u_std_chan_tmp) if np.nanmedian(u_std_chan_tmp) > 0 else (np.nanmean(u_std_chan_tmp) if np.nanmean(u_std_chan_tmp) > 0 else 1e-10)
			noise_i_tmp = np.nanstd(I_full_tmp[:n_frac_tmp])
			if noise_i_tmp <= 0:
				mad_tmp = np.nanmedian(np.abs(I_full_tmp - np.nanmedian(I_full_tmp)))
				if mad_tmp > 0:
					noise_i_tmp = mad_tmp / 0.6745
				else:
					noise_i_tmp = max(np.nanmedian(I_full_tmp) * 0.1, 1e-10)

			print(f"  Computing binned RM with {n_bins_actual} bins...")

			for bin_idx in range(n_bins_actual):
				bin_start = start_idx + bin_idx * bin_size
				bin_end = min(start_idx + (bin_idx + 1) * bin_size, end_idx + 1)
				if bin_end <= bin_start:
					continue
				if time_axis_dim == 0:
					i_avg = np.nanmean(time_series_data['I'][bin_start:bin_end, :], axis=0)
					q_avg = np.nanmean(time_series_data['Q'][bin_start:bin_end, :], axis=0)
					u_avg = np.nanmean(time_series_data['U'][bin_start:bin_end, :], axis=0)
					v_avg = np.nanmean(time_series_data['V'][bin_start:bin_end, :], axis=0) if 'V' in time_series_data else None
				else:
					i_avg = np.nanmean(time_series_data['I'][:, bin_start:bin_end], axis=1)
					q_avg = np.nanmean(time_series_data['Q'][:, bin_start:bin_end], axis=1)
					u_avg = np.nanmean(time_series_data['U'][:, bin_start:bin_end], axis=1)
					v_avg = np.nanmean(time_series_data['V'][:, bin_start:bin_end], axis=1) if 'V' in time_series_data else None

				fitter = RMFitter(freq_hz, i_avg, q_avg, u_avg, v_avg)
				result = fitter._fit_rm_with_rmtools(rm_range=(-1000, 1000), n_rm=500,
													 noise_i=noise_i_tmp,
													 noise_q=noise_q_tmp, noise_u=noise_u_tmp)
				rm_fit = result.get('rm_clean_peak', result.get('rm_peak', np.nan))
				rm_err = result.get('rm_clean_err', result.get('rm_err', result.get('noise_estimate', 0) * 2))
				binned_rm.append(rm_fit)
				binned_rm_err.append(rm_err)
				binned_time.append(time_array[(bin_start + bin_end) // 2])

			binned_xerr = None
			if full_time is not None and len(binned_time) > 0:
				binned_xerr = np.zeros(len(binned_time))
				for bin_idx in range(n_bins_actual):
					bs = start_idx + bin_idx * bin_size
					be = min(start_idx + (bin_idx + 1) * bin_size, end_idx + 1)
					if be > bs:
						binned_xerr[bin_idx] = (full_time[be - 1] - full_time[bs]) / 2 * 1e3
			ax_top_twin.errorbar(np.array(binned_time) * 1e3, binned_rm, yerr=binned_rm_err, xerr=binned_xerr,
								 fmt='o', color='red', ecolor='red', markersize=5, capsize=0,
								 label=f'Binned RM ({n_bins_actual} bins)')
			ax_top_twin.set_ylabel(r'RM [rad m$^{{-2}}$]', fontsize=style['label'], color='red')
			ax_top_twin.tick_params(axis='y', labelcolor='red', labelsize=style['tick'])

		if n_peaks > 1:
			ax_top.set_title(f'Peak {peak_idx+1}: Pulse Profile & RM', fontsize=style['title'], fontweight='bold')
		ax_top.grid(True, alpha=0.3)
		if ax_top.get_legend() is not None:
			ax_top.get_legend().remove()
		if ax_top_twin.get_legend() is not None:
			ax_top_twin.get_legend().remove()

		handles1, labels1 = ax_top.get_legend_handles_labels()
		handles2, labels2 = ax_top_twin.get_legend_handles_labels()
		if peak_idx == 0:
			all_handles = list(handles1) + list(handles2)
			all_labels = list(labels1) + list(labels2)
			final_handles = []
			final_labels = []
			seen = set()
			for h, lab in zip(all_handles, all_labels):
				if not lab or lab in seen:
					continue
				if 'Binned RM' in lab or 'Binned' in lab:
					continue
				if lab.strip() == 'RM':
					pass
				final_handles.append(h)
				final_labels.append(lab)
				seen.add(lab)
			prof = [(h, l) for h, l in zip(final_handles, final_labels) if l in ('I', 'L', 'V')]
			if prof and show_legends:
				ax_top.legend([h for h, _ in prof], [l for _, l in prof], fontsize=style['legend'],
							  loc='upper right', borderaxespad=0.9)
		ax_top.tick_params(axis='x', labelbottom=False)

		# ── Row 2: Polarisation fractions ────────────────────────────────────
		ax3 = axes[3, peak_idx]

		if time_series_data is not None and full_time is not None:
			err_frac = noise_est / (I_full + 1e-10)

			times_ms = full_time[full_mask] * 1e3
			snr_i_full = I_full / (noise_est + 1e-10)
			badi_full = snr_i_full < 2.0
			P_frac_full[badi_full] = np.nan
			L_frac_full[badi_full] = np.nan
			V_frac_full[badi_full] = np.nan

			signal_mask = ~badi_full[full_mask]
			if not np.any(signal_mask):
				signal_mask = np.ones_like(signal_mask, dtype=bool)
			combined = signal_mask

			full_indices = np.where(full_mask)[0]
			bin_mask = None

			if 'P_frac_bin' in rm_results:
				bt = np.asarray(rm_results['time']) * 1e3
				pf_bin = np.asarray(rm_results['P_frac_bin'])
				lf_bin = np.asarray(rm_results['L_frac_bin'])
				vf_bin = np.asarray(rm_results.get('V_frac_bin', []))

				frac_time_ms = full_time[full_mask] * 1e3
				p_full_masked = P_frac_full[full_mask]
				l_full_masked = L_frac_full[full_mask]
				v_full_masked = V_frac_full[full_mask] if 'V' in time_series_data else None
				err_frac_masked = err_frac[full_mask]

				def _bin_frac_err(bt_ms: np.ndarray, frac_masked: np.ndarray) -> np.ndarray:
					if bt_ms.size == 0 or frac_masked.size == 0:
						return np.array([], dtype=float)
					dt_ms = np.nan
					if frac_time_ms.size > 1:
						dt_ms = np.nanmedian(np.diff(frac_time_ms))
					if bt_ms.size > 1:
						dt_bt = np.nanmedian(np.diff(bt_ms))
						if np.isfinite(dt_bt) and dt_bt > 0:
							dt_ms = dt_bt
					if not np.isfinite(dt_ms) or dt_ms <= 0:
						dt_ms = 0.0
					half = dt_ms / 2.0
					errs = np.full(bt_ms.shape, np.nan, dtype=float)
					for idx, t in enumerate(bt_ms):
						if half > 0:
							sel = (frac_time_ms >= (t - half)) & (frac_time_ms <= (t + half))
						else:
							nearest = int(np.argmin(np.abs(frac_time_ms - t)))
							sel = np.zeros_like(frac_time_ms, dtype=bool)
							sel[nearest] = True
						vals = frac_masked[sel]
						vals = vals[np.isfinite(vals)]
						if vals.size >= 2:
							errs[idx] = np.nanstd(vals) / np.sqrt(vals.size)
						elif vals.size == 1:
							fallback = err_frac_masked[sel]
							fallback = fallback[np.isfinite(fallback)]
							errs[idx] = fallback[0] if fallback.size else np.nan
					return errs

				combined_idx = full_indices[combined]
				if combined_idx.size > 0:
					seg_splits = np.where(np.diff(combined_idx) != 1)[0] + 1
					segs = np.split(combined_idx, seg_splits) if len(seg_splits) > 0 else [combined_idx]
					pass  # full-resolution fraction traces omitted (noise-dominated); binned values below

				if full_time is not None:
					idx = np.argmin(np.abs(full_time[:, None] - (bt / 1e3)[None, :]), axis=0)
					lookup = np.full(len(full_time), -1)
					lookup[full_indices] = np.arange(len(full_indices))
					mask_pos = lookup[idx]
					bin_mask = (mask_pos >= 0) & combined[mask_pos.clip(0)]
				else:
					bin_mask = np.ones_like(bt, dtype=bool)

				if np.any(bin_mask):
					pf_err = _bin_frac_err(bt, p_full_masked)
					lf_err = _bin_frac_err(bt, l_full_masked)
					vf_err = _bin_frac_err(bt, v_full_masked) if v_full_masked is not None else None
					ax3.plot(bt[bin_mask], lf_bin[bin_mask], 'r--', linewidth=style['line'], zorder=1)
					ax3.errorbar(bt[bin_mask], lf_bin[bin_mask], yerr=lf_err[bin_mask], fmt='o', label=r'$\Pi_L$',
								 color='r', ecolor='r', markersize=2, capsize=0, linestyle='none', zorder=10)
					ax3.scatter(bt[bin_mask], lf_bin[bin_mask], 10, 'r', label=None, zorder=20)
					if 'V_frac_bin' in rm_results and vf_bin.size:
						ax3.plot(bt[bin_mask], vf_bin[bin_mask], 'b--', linewidth=style['line'], zorder=1)
						if vf_err is not None:
							ax3.errorbar(bt[bin_mask], vf_bin[bin_mask], yerr=vf_err[bin_mask], fmt='o', label=r'$\Pi_V$',
										 color='b', ecolor='b', markersize=2, capsize=0, linestyle='none', zorder=10)
						ax3.scatter(bt[bin_mask], vf_bin[bin_mask], 10, 'b', label=None, zorder=20)

			def _finite_minmax(arrs: List[np.ndarray]) -> Optional[Tuple[float, float]]:
				vals = []
				for arr in arrs:
					arr = np.asarray(arr, dtype=float)
					if arr.size == 0:
						continue
					finite = arr[np.isfinite(arr)]
					if finite.size:
						vals.append(finite)
				if not vals:
					return None
				flat = np.concatenate(vals)
				return float(np.nanmin(flat)), float(np.nanmax(flat))

			use_arrays: List[np.ndarray] = []
			if bin_mask is not None and np.any(bin_mask):
				use_arrays.extend([pf_bin[bin_mask], lf_bin[bin_mask]])
				if 'V_frac_bin' in rm_results and vf_bin.size:
					use_arrays.append(vf_bin[bin_mask])

			minmax = _finite_minmax(use_arrays)
			if minmax is not None:
				min_frac, max_frac = minmax
				ax3.set_ylim(min_frac - 0.1, max_frac + 0.3)   # headroom for the upper-right legend

		ax3.set_ylabel('Pol. Frac.', fontsize=style['label'])
		ax3.set_xlabel('Time [ms]', fontsize=style['label'])
		if n_peaks > 1:
			ax3.set_title(f'Peak {peak_idx+1}: Polarisation Fractions', fontsize=style['title'], fontweight='bold')
		ax3.grid(True, alpha=0.3)
		if show_legends:
			ax3.legend(loc='upper right', fontsize=style['legend'], borderaxespad=0.5, ncol=2)
		ax3.tick_params(axis='both', labelsize=style['tick'])

		# ── Row 3: disabled ──────────────────────────────────────────────

	if show_full_time and _xlim_full_time is not None and len(_xlim_full_time) > 1:
		tlo, thi = _xlim_full_time[0] * 1e3, _xlim_full_time[-1] * 1e3
		for col in range(n_peaks):
			axes[0, col].set_xlim(tlo, thi)
	elif not show_full_time and _peak_bounds is not None and _xlim_full_time is not None:
		si = max(0, _peak_bounds[0][0])
		ei = min(_peak_bounds[0][1], len(_xlim_full_time) - 1)
		tlo = _xlim_full_time[si] * 1e3 - 1.0
		thi = _xlim_full_time[ei] * 1e3 + 1.0
		for col in range(n_peaks):
			axes[0, col].set_xlim(tlo, thi)

	_savefig(output_file, dpi=600, bbox_inches=None)
	print(f"Time series plot saved to {output_file}")
	plt.close()


def plot_rm_corrected_time_series(time_array: np.ndarray,
                                   rm_results: Dict,
                                   output_file: str = 'rm_corrected_time_series.png',
                                   time_series_data: Optional[Dict] = None,
                                   full_res_time: Optional[np.ndarray] = None,
                                   pa_scrunch: int = 1,
                                   show_full_time: bool = True,
                                   show_legends: bool = True
                                   ):
	"""
	Plot derotated (RM-corrected) PA and polarisation fraction time series.

	Q/U are derotated per time sample using the binned RM, reconstructing the
	corrected dynamic spectrum, then full-resolution PA and L/I are computed.
	"""
	time_peak = np.asarray(time_array, dtype=float)
	good = np.isfinite(time_peak) & np.isfinite(rm_results.get('rm', np.full_like(time_peak, np.nan)))
	tms_good = time_peak[good] * 1e3

	style = plot_style()
	fig = plt.figure(figsize=pub_figsize(height_ratio=1.5), constrained_layout=False)
	gs = GridSpec(3, 1, figure=fig, height_ratios=[1, 1, 0.8], hspace=0, wspace=0.3)
	fig.subplots_adjust(left=0.18, right=0.82)

	ax_pa = fig.add_subplot(gs[0, 0])
	ax_top = fig.add_subplot(gs[1, 0], sharex=ax_pa)
	ax_bot = fig.add_subplot(gs[2, 0], sharex=ax_pa)

	# -- Full-resolution data for context --
	full_time = None
	I_full = L_full = V_full = None
	if time_series_data is not None and 'time' in time_series_data:
		full_time = np.asarray(time_series_data['time'])
		if time_series_data['I'].ndim == 2:
			if time_series_data['I'].shape[0] == len(full_time):
				time_axis_dim = 0
			else:
				time_axis_dim = 1
		else:
			time_axis_dim = 0

		if time_axis_dim == 0:
			I_full = np.nanmean(time_series_data['I'], axis=1)
			Q_full = np.nanmean(time_series_data['Q'], axis=1)
			U_full = np.nanmean(time_series_data['U'], axis=1)
			V_full = np.nanmean(time_series_data['V'], axis=1) if 'V' in time_series_data else np.zeros_like(I_full)
		else:
			I_full = np.nanmean(time_series_data['I'], axis=0)
			Q_full = np.nanmean(time_series_data['Q'], axis=0)
			U_full = np.nanmean(time_series_data['U'], axis=0)
			V_full = np.nanmean(time_series_data['V'], axis=0) if 'V' in time_series_data else np.zeros_like(I_full)
		L_full = np.sqrt(Q_full**2 + U_full**2)

	# -- Full-resolution data for error computation (not plotted) --
	pa_corr_full = rm_results.get('pa_corr_full')
	l_corr_full = rm_results.get('l_corr_full')

	# -- PA scrunching via -pscr (masked to good RM-bin windows) --
	tbin_start = rm_results.get('time_bin_start')
	tbin_end = rm_results.get('time_bin_end')
	good_mask = None
	if full_res_time is not None and tbin_start is not None and tbin_end is not None:
		good_mask = np.zeros(len(full_res_time), dtype=bool)
		for i in np.where(good)[0]:
			s, e = int(tbin_start[i]), int(tbin_end[i])
			good_mask[s:e] = True

	if full_time is not None and Q_full is not None and U_full is not None:
		pa_orig_full = 0.5 * np.degrees(np.arctan2(U_full, Q_full))
		mask_orig = np.isfinite(pa_orig_full)
		if full_res_time is not None and good_mask is not None:
			idx = np.searchsorted(full_time, full_res_time)
			idx = idx[(idx >= 0) & (idx < len(full_time))]
			orig_slice = np.zeros(len(full_time), dtype=bool)
			orig_slice[idx] = good_mask[:len(idx)]
			mask_orig &= orig_slice
		if np.any(mask_orig) and pa_scrunch > 1 and np.sum(mask_orig) > pa_scrunch:
			t_orig = full_time[mask_orig] * 1e3
			pa_orig = np.degrees(np.unwrap(np.radians(pa_orig_full[mask_orig])))
			bc_o = tscrunch_array(t_orig, pa_scrunch)
			pa_o = tscrunch_array(pa_orig, pa_scrunch)
			pa_o_sq = tscrunch_array(pa_orig**2, pa_scrunch)
			pa_oe = np.sqrt(np.clip(pa_o_sq - pa_o**2, 0.0, None)) / np.sqrt(pa_scrunch)
			ok_o = np.isfinite(bc_o) & np.isfinite(pa_o) & np.isfinite(pa_oe) & (pa_oe <= 20.0)
			if np.any(ok_o):
				ax_pa.errorbar(bc_o[ok_o], pa_o[ok_o], yerr=pa_oe[ok_o],
							   fmt='o', color='cornflowerblue', ecolor='gray',
							   markersize=3, capsize=2, label=r'PA$_{\rm orig}$', zorder=3)
		else:
			pa_orig_bin = rm_results.get('pa_deg', np.full_like(time_peak, np.nan))
			pa_orig_err = rm_results.get('pa_err_deg', np.full_like(time_peak, np.nan))
			if np.any(np.isfinite(pa_orig_bin[good])):
				pa_orig_unw = np.degrees(np.unwrap(np.radians(pa_orig_bin[good])))
				ax_pa.errorbar(tms_good, pa_orig_unw, yerr=pa_orig_err[good],
							   fmt='o', color='cornflowerblue', ecolor='gray',
							   markersize=3, capsize=2, label=r'PA$_{\rm orig}$', zorder=3)

	if pa_corr_full is not None and full_res_time is not None:
		frt = np.asarray(full_res_time, dtype=float)
		mask_corr = np.isfinite(pa_corr_full)
		if good_mask is not None:
			mask_corr &= good_mask
		if np.any(mask_corr) and pa_scrunch > 1 and np.sum(mask_corr) > pa_scrunch:
			t_corr = frt[mask_corr] * 1e3
			pa_corr_u = np.degrees(np.unwrap(np.radians(pa_corr_full[mask_corr])))
			bc_c = tscrunch_array(t_corr, pa_scrunch)
			pa_c = tscrunch_array(pa_corr_u, pa_scrunch)
			pa_c_sq = tscrunch_array(pa_corr_u**2, pa_scrunch)
			pa_ce = np.sqrt(np.clip(pa_c_sq - pa_c**2, 0.0, None)) / np.sqrt(pa_scrunch)
			# Add the RM-uncertainty term of the RM bin each scrunched point falls in.
			# It is common to all points in a bin (fully correlated), not independent.
			pa_rm_err = rm_results.get('pa_corr_rm_err_deg')
			if pa_rm_err is not None and tbin_start is not None and tbin_end is not None:
				bin_lo = frt[np.asarray(tbin_start, dtype=int)] * 1e3
				bin_hi = frt[np.maximum(np.asarray(tbin_end, dtype=int) - 1, 0)] * 1e3
				rm_term = np.zeros_like(pa_ce)
				for j in range(len(bin_lo)):
					inbin = (bc_c >= bin_lo[j]) & (bc_c <= bin_hi[j])
					if np.isfinite(pa_rm_err[j]):
						rm_term[inbin] = pa_rm_err[j]
				pa_ce = np.hypot(pa_ce, rm_term)
			ok_c = np.isfinite(bc_c) & np.isfinite(pa_c) & np.isfinite(pa_ce)
			if np.any(ok_c):
				ax_pa.errorbar(bc_c[ok_c], pa_c[ok_c], yerr=pa_ce[ok_c], fmt='o',
							   color='red', ecolor='gray',
							   markersize=3, capsize=2, label=r'PA$_{\rm corr}$', zorder=4)
		else:
			pa_corr_bin = rm_results.get('pa_corr_deg', np.full_like(time_peak, np.nan))
			pa_corr_err = rm_results.get('pa_corr_err_deg', np.full_like(time_peak, np.nan))
			pa_corr_unw = np.degrees(np.unwrap(np.radians(pa_corr_bin[good])))
			if len(pa_corr_unw) > 0:
				ax_pa.errorbar(tms_good, pa_corr_unw, yerr=pa_corr_err[good],
							   fmt='o', color='red', ecolor='gray',
							   markersize=3, capsize=2, label=r'PA$_{\rm corr}$', zorder=4)

	ax_pa.set_ylabel(r'PA [deg.]', fontsize=style['label'])
	ax_pa.grid(True, alpha=0.3)
	ax_pa.tick_params(axis='both', labelsize=style['tick'], labelbottom=False)
	if show_legends:
		ax_pa.legend(fontsize=style['legend'], loc='best')

	# -- Middle panel: pulse profile + RM --
	ax_twin = ax_top.twinx()
	ax_top.spines['right'].set_visible(False)
	ax_twin.spines['left'].set_visible(False)
	ax_twin.spines['top'].set_visible(False)
	ax_twin.spines['bottom'].set_visible(False)
	ax_twin.yaxis.set_label_position('right')
	ax_twin.yaxis.tick_right()
	ax_twin.set_ylabel(r'RM [rad m$^{{-2}}$]', fontsize=style['label'])
	ax_twin.tick_params(axis='y', labelsize=style['tick'])

	if I_full is not None and full_time is not None:
		ax_top.plot(full_time * 1e3, I_full, 'k-', linewidth=style['line'], label='I')
		ax_top.plot(full_time * 1e3, L_full, 'r-', linewidth=style['line'], label='L', alpha=0.7)
		ax_top.plot(full_time * 1e3, V_full, 'b-', linewidth=style['line'], label='V', alpha=0.7)

	ax_top.set_ylabel(r'S [arb.]', fontsize=style['label'])
	ax_top.tick_params(axis='y', labelsize=style['tick'], right=False, labelright=False, labelleft=False)

	rm_good = rm_results['rm'][good]
	rm_err_good = rm_results.get('rm_err', np.full_like(rm_good, np.nan))[good]

	xerr_half = None
	if (full_time is not None and 'time_bin_start' in rm_results
			and 'time_bin_end' in rm_results):
		bs = rm_results['time_bin_start'][good]
		be = rm_results['time_bin_end'][good]
		xerr_half = (full_time[np.maximum(be.astype(int) - 1, 0)] - full_time[bs.astype(int)]) / 2 * 1e3

	ax_twin.errorbar(tms_good, rm_good, yerr=rm_err_good, xerr=xerr_half,
					 fmt='o', color='cornflowerblue', markersize=5, capsize=2,
					 markeredgecolor='white', markeredgewidth=1, label='RM')
	rm_valid = rm_good[np.isfinite(rm_good)]
	if len(rm_valid) > 0:
		rm_avg = np.nanmean(rm_valid)
		ax_twin.axhline(y=rm_avg, color='cornflowerblue', linestyle='--',
						linewidth=0.8, alpha=0.6, zorder=0)

	rm_corr = rm_results.get('rm_corr')
	rm_corr_err = rm_results.get('rm_corr_err')
	if rm_corr is not None and rm_corr_err is not None:
		rm_corr_good = rm_corr[good]
		rm_corr_err_good = rm_corr_err[good]
		corr_finite = np.isfinite(rm_corr_good)
		if np.any(corr_finite):
			xerr_corr = xerr_half[corr_finite] if xerr_half is not None else None
			ax_twin.errorbar(tms_good[corr_finite], rm_corr_good[corr_finite],
							 yerr=rm_corr_err_good[corr_finite],
							 xerr=xerr_corr,
							 fmt='o', color=IBM_PALETTE[-1], markersize=5, capsize=2,
							 markeredgecolor='white', markeredgewidth=1,
							 label=r'RM$_{\rm corr}$', zorder=5)
			ax_twin.axhline(y=np.nanmean(rm_corr_good[corr_finite]), color=IBM_PALETTE[-1], linestyle='--',
							linewidth=0.8, alpha=0.6, zorder=0)

	ax_top.grid(True, alpha=0.3)
	ax_top.tick_params(axis='x', labelbottom=False)
	#ax_top.legend(fontsize=style['legend'], loc='upper left')
	if show_legends:
		ax_twin.legend(fontsize=style['legend'], loc='upper right')

	bt = np.asarray(rm_results.get('time', time_peak)) * 1e3

	# Original L/I per-bin markers (RM-binned only)
	l_orig_bin = rm_results.get('L_frac_bin', np.full_like(time_peak, np.nan))
	l_orig_good = l_orig_bin[good]
	l_orig_ok = np.isfinite(tms_good) & np.isfinite(l_orig_good)
	if np.any(l_orig_ok):
		ax_bot.errorbar(tms_good[l_orig_ok], l_orig_good[l_orig_ok],
						fmt='o', color='cornflowerblue', ecolor='gray',
						markersize=3, capsize=2, label=r'$\Pi_{L,{\rm orig}}$',
						zorder=5)

	# Corrected L/I fraction (RM-bin markers only)
	l_corr_frac = rm_results.get('l_corr_frac', np.full_like(time_peak, np.nan))
	lf_bin = np.asarray(l_corr_frac)

	# Error from scatter of full-res samples within each RM-bin window
	tbin_start = rm_results.get('time_bin_start')
	tbin_end = rm_results.get('time_bin_end')
	errs = np.full(len(bt), np.nan)
	if l_corr_full is not None and tbin_start is not None and tbin_end is not None:
		for idx in range(min(len(tbin_start), len(bt))):
			s, e = int(tbin_start[idx]), int(tbin_end[idx])
			if e <= s:
				continue
			vals = l_corr_full[s:e]
			vals = vals[np.isfinite(vals)]
			if len(vals) >= 2:
				errs[idx] = np.nanstd(vals) / np.sqrt(len(vals))

	bin_ok = np.isfinite(bt) & np.isfinite(lf_bin) & np.isfinite(errs)
	if np.any(bin_ok):
		ax_bot.errorbar(bt[bin_ok], lf_bin[bin_ok], yerr=errs[bin_ok],
						fmt='o', color='red', ecolor='gray', markersize=3,
						capsize=2, label=r'$\Pi_{L,{\rm corr}}$', zorder=10)

		ylow = np.nanmin(lf_bin[bin_ok])
		yhigh = np.nanmax(lf_bin[bin_ok])
		ax_bot.set_ylim(ylow - 0.1, yhigh + 0.1)

	ax_bot.set_ylabel(r'$\Pi_{L}$', fontsize=style['label'])
	ax_bot.set_xlabel('Time [ms]', fontsize=style['label'])
	ax_bot.grid(True, alpha=0.3)
	ax_bot.tick_params(axis='both', labelsize=style['tick'])
	if show_legends:
		ax_bot.legend(fontsize=style['legend'], loc='best')

	if show_full_time and full_time is not None and len(full_time) > 1:
		ax_pa.set_xlim(full_time[0] * 1e3, full_time[-1] * 1e3)

	_savefig(output_file, dpi=600, bbox_inches=None)
	print(f"Corrected time series plot saved to {output_file}")
	plt.close()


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