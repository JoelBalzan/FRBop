"""RM, PA and polarisation-fraction time-series figures."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from frbop.utils.plotting import IBM_PALETTE, pub_figsize
from frbop.utils.scrunch import tscrunch_array

from ..constants import plot_style
from ..fitter import RMFitter
from ._save import _savefig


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
						show_derot_pa: bool = False,
						derot_pa_max_err: Optional[float] = None,
						derot_pa_hide_masked: bool = False,
						):
	"""
	Plot RM as a function of time.

	rm_fit_start_ms : if set, overlay the weighted straight-line fit to the binned RMs with
		t > rm_fit_start_ms (ms), i.e. dRM/dt as computed by ``frbop rm-evol --fit-start``.
	show_derot_pa : if True and the RMs are binned, add to the top panel the PA of each RM time bin
		after derotating that bin by its own RM (``rm_results['pa_corr_deg']``, referenced to
		lambda = 0, RM uncertainty propagated in ``pa_corr_err_deg``), as used by ``frbop rm-evol``.
	derot_pa_max_err : if set, derotated-PA points whose uncertainty exceeds this (deg) are drawn
		faint (open, semi-transparent) and do not set the y-range. Display only: the bins stay in
		rm_results and in every statistic.
	derot_pa_hide_masked : leave those points out entirely instead of drawing them faint.
	"""
	from frbop.utils.windows import find_peak_regions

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

		# Per-bin derotated PA (each RM bin derotated by its own RM, referenced to lambda = 0)
		if show_derot_pa and 'pa_corr_deg' in rm_results:
			_pc = np.asarray(rm_results['pa_corr_deg'], float)[peak_mask]
			_pce = np.asarray(rm_results.get('pa_corr_err_deg', np.full(len(time_array), np.nan)), float)[peak_mask]
			_tc = time_peak * 1e3
			_fin = np.isfinite(_pc) & np.isfinite(_tc)
			_ok = _fin.copy()
			if derot_pa_max_err is not None:
				_ok &= np.isfinite(_pce) & (_pce <= derot_pa_max_err)
				_n_low = int(np.sum(_fin & ~_ok))
				if _n_low:
					print(f"  Derotated PA: {_n_low} bin(s) with error > {derot_pa_max_err} deg "
						  f"{'not plotted' if derot_pa_hide_masked else 'drawn faint'}")
			_faint = _fin & ~_ok & (not derot_pa_hide_masked)
			if np.any(_fin):
				_pc_u = np.full_like(_pc, np.nan)
				_pc_u[_fin] = np.rad2deg(np.unwrap(np.deg2rad(_pc[_fin]) * 2) / 2)  # 180 deg PA period
				_xe_all = np.zeros_like(_pc)
				if (full_time is not None and 'time_bin_start' in rm_results
						and 'time_bin_end' in rm_results):
					_bs = np.asarray(rm_results['time_bin_start'])[peak_mask]
					_be = np.asarray(rm_results['time_bin_end'])[peak_mask]
					_xe_all = (full_time[np.maximum(_be - 1, 0)] - full_time[_bs]) / 2 * 1e3
				_kw = dict(fmt='D', color=IBM_PALETTE[2], ecolor=IBM_PALETTE[2], markersize=3.5,
						   capsize=0, elinewidth=0.8, zorder=3)
				if np.any(_ok):
					ax_pa.errorbar(_tc[_ok], _pc_u[_ok], yerr=_pce[_ok], xerr=_xe_all[_ok],
								   markeredgecolor='white', markeredgewidth=0.6,
								   label=r'PA$_{\rm derot}$', **_kw)
				if np.any(_faint):
					ax_pa.errorbar(_tc[_faint], _pc_u[_faint], yerr=_pce[_faint], xerr=_xe_all[_faint],
								   markerfacecolor='white', markeredgewidth=0.8, alpha=0.45, **_kw)
				_ylo, _yhi = ax_pa.get_ylim()
				if np.any(_ok):
					_ylo = min(_ylo, np.nanmin(_pc_u[_ok] - np.nan_to_num(_pce[_ok])) - 4)
					_yhi = max(_yhi, np.nanmax(_pc_u[_ok] + np.nan_to_num(_pce[_ok])) + 4)
				if np.any(_faint):  # faint points: keep the marker in view, let the error bar run off
					_ylo = min(_ylo, np.nanmin(_pc_u[_faint]) - 6)
					_yhi = max(_yhi, np.nanmax(_pc_u[_faint]) + 6)
				ax_pa.set_ylim(_ylo, _yhi)

		ax_pa.set_ylabel('Angle [deg.]', fontsize=style['label'])
		if n_peaks > 1:
			ax_pa.set_title(f'Peak {peak_idx+1}: PA & EA', fontsize=style['title'], fontweight='bold')
		ax_pa.grid(True, alpha=0.3)
		if show_legends:
			_derot_shown = show_derot_pa and 'pa_corr_deg' in rm_results
			ax_pa.legend(loc='lower right' if _derot_shown else 'upper right', fontsize=style['legend'],
						 borderaxespad=0.9, ncol=3 if _derot_shown else 1)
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
