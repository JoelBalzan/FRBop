"""Map projections of the Poincare sphere."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from frbop.utils.plotting import pub_figsize
from frbop.utils.significance import snr_mask_with_fallback

from ..constants import plot_style
from .poincare_common import _build_circle_segments, _compute_poincare_point_errors, _fit_circle_on_sphere, _poincare_angle_errors_deg, _poincare_circle_weights, _report_circle_fit, _split_lon_lat_segments
from ._save import _savefig


def _windowed_basemap(basemap_cls, half, **kwargs):
	"""Basemap with a square window of half-width ``half`` (map units), shrunk until the projection accepts it.

	Gnomonic and similar projections refuse windows that reach past their horizon, which happens when the
	Poincare points spread over more than a hemisphere around the centre. Returns None if no window fits."""
	for _ in range(30):
		try:
			return basemap_cls(width=2 * half, height=2 * half, **kwargs)
		except ValueError:
			half *= 0.7
	return None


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
			bsmp = _windowed_basemap(_Basemap, half, projection=proj, lat_0=lat0, lon_0=lon0_use,
									 ax=ax, rsphere=1.0)
			if bsmp is None:
				print(f"Warning: the points span more than the {proj} projection can show; skipping that panel.")
				ax.set_axis_off()
				continue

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
		cb_orientation = 'horizontal'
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
			bsmp = _windowed_basemap(_Basemap, half, projection=proj, lat_0=lat0, lon_0=lon0_use,
									 ax=ax, rsphere=1.0)
			if bsmp is None:
				print(f"Warning: the points span more than the {proj} projection can show; skipping that panel.")
				ax.set_axis_off()
				continue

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
