"""3-D Poincare-sphere figures (time, frequency and subband coloured)."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from frbop.utils.peaks import select_frequency_bands_manual, split_frequency_bands_equal, split_frequency_bands_equal_snr
from frbop.utils.plotting import pub_figsize
from frbop.utils.significance import snr_mask_with_fallback

from ..constants import plot_style
from .poincare_common import _build_circle_segments, _cap_size_deg, _compute_poincare_point_errors, _fit_circle_on_sphere, _poincare_angle_errors_deg, _poincare_circle_weights, _report_circle_fit, _sph_to_cart
from ._save import _savefig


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
