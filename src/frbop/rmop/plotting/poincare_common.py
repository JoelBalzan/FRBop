"""Poincare-sphere helpers: point errors, circle segments and small/great-circle fits."""

from typing import Dict, List, Optional, Tuple

import numpy as np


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


def _cap_size_deg(dlon: float, dlat: float) -> float:
	scale = 0.25 * max(dlon, dlat)
	return max(0.5, min(2.5, scale))


def _sph_to_cart(lon_d: float, lat_d: float, radius: float) -> Tuple[float, float, float]:
	"""Longitude / latitude [deg] on a sphere of the given radius to Cartesian (x, y, z)."""
	lon_r = np.radians(lon_d)
	lat_r = np.radians(lat_d)
	return (float(radius * np.cos(lat_r) * np.cos(lon_r)), float(radius * np.cos(lat_r) * np.sin(lon_r)),
			float(radius * np.sin(lat_r)))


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
