from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from frbop.utils.plotting import pub_figsize


def select_peaks_manual(
    time_axis: np.ndarray,
    profile: np.ndarray,
    *,
    title: str = "Click start/end bounds for each peak (close window when done)",
    x_label: str = "Time [ms]",
    y_label: str = r"S [arb.]",
    exclusive_end: bool = True,
    dspec: Optional[np.ndarray] = None,
    freq_axis: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Interactively select peak regions from a 1D profile.

    Parameters
    ----------
    time_axis : 1D array of time values [ms], ascending
    profile   : 1D profile (e.g. collapsed time series)
    dspec     : optional 2D dynamic spectrum (n_freq, n_time).
                When provided, shows the dspec in a panel below the profile
                with a shared time axis.
    freq_axis : 1D frequency array [MHz], required if dspec is provided.
    """
    time_axis = np.asarray(time_axis, float)
    profile = np.asarray(profile, float)

    if time_axis.ndim != 1:
        raise ValueError(f"time_axis must be 1D, got shape={time_axis.shape}")
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1D, got shape={profile.shape}")
    if time_axis.size != profile.size:
        raise ValueError(
            f"time_axis length ({time_axis.size}) does not match profile length ({profile.size})"
        )

    if dspec is not None:
        dspec = np.asarray(dspec, float)
        if dspec.ndim != 2:
            raise ValueError(f"dspec must be 2D, got shape={dspec.shape}")
        if dspec.shape[1] != time_axis.size:
            raise ValueError(
                f"dspec time dimension ({dspec.shape[1]}) does not match time_axis ({time_axis.size})"
            )
        if freq_axis is None:
            raise ValueError("freq_axis is required when dspec is provided")
        freq_axis = np.asarray(freq_axis, float)
        if freq_axis.ndim != 1:
            raise ValueError(f"freq_axis must be 1D, got shape={freq_axis.shape}")
        if freq_axis.size != dspec.shape[0]:
            raise ValueError(
                f"freq_axis length ({freq_axis.size}) does not match dspec n_freq ({dspec.shape[0]})"
            )

    clicks: List[float] = []

    if dspec is not None:
        fig, (ax, ax_spec) = plt.subplots(
            2, 1, figsize=pub_figsize(height_ratio=0.9),
            sharex=True,
            gridspec_kw={'height_ratios': [1, 2], 'hspace': 0},
        )
        ax.plot(time_axis, profile, color='k', linewidth=1)
        ax.set_title(title)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)

        extent = [time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]]
        ax_spec.imshow(dspec, aspect='auto', extent=extent, origin='lower', cmap='plasma')
        ax_spec.set_xlabel(x_label)
        ax_spec.set_ylabel('Frequency [MHz]')
        ax_spec.grid(True, alpha=0.3)

        cursor_line = ax.axvline(time_axis[0] if time_axis.size else 0.0, color='tab:blue', alpha=0.4, linewidth=1)
        cursor_line_spec = ax_spec.axvline(time_axis[0] if time_axis.size else 0.0, color='tab:blue', alpha=0.4, linewidth=1)

        def on_move(event):
            if event.inaxes is None or event.xdata is None:
                return
            x = float(event.xdata)
            cursor_line.set_xdata([x, x])
            cursor_line_spec.set_xdata([x, x])
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes is None or event.xdata is None:
                return
            x = float(event.xdata)
            clicks.append(x)
            for a in (ax, ax_spec):
                a.axvline(x, color='tab:red', alpha=0.7, linewidth=1)
            if len(clicks) % 2 == 0:
                start_t, end_t = sorted((clicks[-2], clicks[-1]))
                for a in (ax, ax_spec):
                    a.axvspan(start_t, end_t, color='tab:orange', alpha=0.2)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('motion_notify_event', on_move)
        fig.canvas.mpl_connect('button_press_event', on_click)
    else:
        fig, ax = plt.subplots(figsize=pub_figsize(height_ratio=0.55))
        ax.plot(time_axis, profile, color='k', linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        cursor_line = ax.axvline(time_axis[0] if time_axis.size else 0.0, color='tab:blue', alpha=0.4, linewidth=1)

        def on_move(event):
            if event.inaxes != ax or event.xdata is None:
                return
            cursor_line.set_xdata([event.xdata, event.xdata])
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes != ax or event.xdata is None:
                return
            x = float(event.xdata)
            clicks.append(x)
            ax.axvline(x, color='tab:red', alpha=0.7, linewidth=1)
            if len(clicks) % 2 == 0:
                start_t, end_t = sorted((clicks[-2], clicks[-1]))
                ax.axvspan(start_t, end_t, color='tab:orange', alpha=0.2)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('motion_notify_event', on_move)
        fig.canvas.mpl_connect('button_press_event', on_click)

    plt.show()

    if not clicks:
        return [(0, time_axis.size)]

    if len(clicks) % 2 != 0:
        clicks = clicks[:-1]

    regions: List[Tuple[int, int]] = []
    for i in range(0, len(clicks), 2):
        start_t, end_t = sorted((clicks[i], clicks[i + 1]))
        start_idx = int(np.argmin(np.abs(time_axis - start_t)))
        end_idx = int(np.argmin(np.abs(time_axis - end_t)))
        start = min(start_idx, end_idx)
        stop = max(start_idx, end_idx) + (1 if exclusive_end else 0)
        stop = min(time_axis.size, stop)
        if stop <= start:
            stop = min(time_axis.size, start + 1)
        regions.append((start, stop))
    print(f"Parsed {len(regions)} peak regions: {regions}")

    return regions if regions else [(0, time_axis.size)]


def select_peak_fwhm_manual(
    time_axis: np.ndarray,
    profile: np.ndarray,
    *,
    title: str = "Click peak to measure FWHM (close window when done)",
    x_label: str = "Time [ms]",
    y_label: str = "Flux",
    baseline_percentile: float = 10.0,
    local_max_window: int = 3,
    exclusive_end: bool = True,
) -> tuple[tuple[int, int], float]:
    """Select a peak with one click and return (start, stop) at its FWHM."""
    time_axis = np.asarray(time_axis, float)
    profile = np.asarray(profile, float)

    if time_axis.ndim != 1:
        raise ValueError(f"time_axis must be 1D, got shape={time_axis.shape}")
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1D, got shape={profile.shape}")
    if time_axis.size != profile.size:
        raise ValueError(
            f"time_axis length ({time_axis.size}) does not match profile length ({profile.size})"
        )

    fig, ax = plt.subplots(figsize=pub_figsize( height_ratio=0.55))
    ax.plot(time_axis, profile, color="k", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    cursor_line = ax.axvline(time_axis[0] if time_axis.size else 0.0, color="tab:blue", alpha=0.4, linewidth=1)

    click_x: list[float] = []
    fwhm_region: list[int] = []
    fwhm_ms: list[float] = []

    def _find_peak_index(idx: int) -> int:
        if local_max_window <= 0:
            return idx
        lo = max(0, idx - local_max_window)
        hi = min(profile.size, idx + local_max_window + 1)
        local = profile[lo:hi]
        if local.size == 0:
            return idx
        return int(lo + np.nanargmax(local))

    def _measure_fwhm(idx: int) -> tuple[int, int, float, float]:
        (start, stop), width_ms, half_level = measure_fwhm_region(
            time_axis,
            profile,
            idx,
            baseline_percentile=baseline_percentile,
            exclusive_end=False,
        )
        return start, stop, half_level, width_ms

    def on_move(event):
        if event.inaxes != ax or event.xdata is None:
            return
        cursor_line.set_xdata([event.xdata, event.xdata])
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or click_x:
            return
        x = float(event.xdata)
        click_x.append(x)
        idx = int(np.argmin(np.abs(time_axis - x)))
        peak_idx = _find_peak_index(idx)
        start, stop, half_level, width_ms = _measure_fwhm(peak_idx)

        ax.axvline(time_axis[peak_idx], color="tab:red", alpha=0.7, linewidth=1)
        ax.axhline(half_level, color="tab:orange", alpha=0.8, linewidth=1)
        ax.axvspan(time_axis[start], time_axis[stop], color="tab:orange", alpha=0.2)
        fig.canvas.draw_idle()

        fwhm_region[:] = [start, stop]
        fwhm_ms[:] = [width_ms]

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.show()

    if not fwhm_region:
        return (0, time_axis.size), float("nan")

    start, stop = fwhm_region
    if exclusive_end:
        stop = min(time_axis.size, stop + 1)
    if stop <= start:
        stop = min(time_axis.size, start + 1)

    print(f"Selected FWHM region: ({start}, {stop}) width={fwhm_ms[0]:.4f} ms")
    return (start, stop), fwhm_ms[0]


def measure_fwhm_region(
    time_axis: np.ndarray,
    profile: np.ndarray,
    peak_idx: int,
    *,
    baseline_percentile: float = 10.0,
    exclusive_end: bool = True,
) -> tuple[tuple[int, int], float, float]:
    """Return ((start, stop), fwhm_ms, half_level) around peak_idx."""
    time_axis = np.asarray(time_axis, float)
    profile = np.asarray(profile, float)

    if time_axis.ndim != 1:
        raise ValueError(f"time_axis must be 1D, got shape={time_axis.shape}")
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1D, got shape={profile.shape}")
    if time_axis.size != profile.size:
        raise ValueError(
            f"time_axis length ({time_axis.size}) does not match profile length ({profile.size})"
        )
    if time_axis.size == 0:
        return (0, 0), float("nan"), float("nan")

    peak_idx = int(np.clip(peak_idx, 0, profile.size - 1))
    baseline = float(np.nanpercentile(profile, baseline_percentile))
    peak_val = float(profile[peak_idx])
    half_level = baseline + 0.5 * (peak_val - baseline)

    left = peak_idx
    while left > 0 and np.isfinite(profile[left]) and profile[left] > half_level:
        left -= 1
    right = peak_idx
    while right < profile.size - 1 and np.isfinite(profile[right]) and profile[right] > half_level:
        right += 1

    start = max(0, left)
    stop = min(profile.size - 1, right)
    if stop <= start:
        stop = min(profile.size - 1, start + 1)

    start_t = float(time_axis[start])
    stop_t = float(time_axis[stop])
    width_ms = abs(stop_t - start_t)

    if exclusive_end:
        stop = min(time_axis.size, stop + 1)
    if stop <= start:
        stop = min(time_axis.size, start + 1)

    return (start, stop), width_ms, half_level


def select_frequency_bands_manual(
    freq_axis: np.ndarray,
    spectrum: np.ndarray,
    *,
    dspec: np.ndarray | None = None,
    title: str = "Click start/end bounds for each frequency band (close window when done)",
    x_label: str = "Frequency [MHz]",
    y_label: str = "Flux",
    exclusive_end: bool = True,
) -> List[Tuple[int, int]]:
    """Interactively select frequency bands from a 1D spectrum.

    Parameters
    ----------
    freq_axis : 1D array of frequencies [MHz], ascending
    spectrum  : 1D spectrum values
    dspec     : optional 2D dynamic spectrum with shape (n_freq, n_time).
                When provided, shows a 2D dspec panel alongside the 1D spectrum
                with aligned frequency axes. Clicks are accepted only on the
                dspec panel.
    """
    freq_axis = np.asarray(freq_axis, float)
    spectrum = np.asarray(spectrum, float)

    if freq_axis.ndim != 1:
        raise ValueError(f"freq_axis must be 1D, got shape={freq_axis.shape}")
    if spectrum.ndim != 1:
        raise ValueError(f"spectrum must be 1D, got shape={spectrum.shape}")
    if freq_axis.size != spectrum.size:
        raise ValueError(
            f"freq_axis length ({freq_axis.size}) does not match spectrum length ({spectrum.size})"
        )

    if dspec is not None:
        dspec = np.asarray(dspec, float)
        if dspec.ndim != 2:
            raise ValueError(f"dspec must be 2D, got shape={dspec.shape}")
        if dspec.shape[0] != freq_axis.size:
            raise ValueError(
                f"dspec first dimension ({dspec.shape[0]}) does not match freq_axis ({freq_axis.size})"
            )

    if dspec is not None:
        fig, (ax0, ax1) = plt.subplots(
            1, 2, figsize=pub_figsize( height_ratio=0.55),
            sharey=True,
            gridspec_kw={'width_ratios': [3, 1]},
        )
        n_time = dspec.shape[1]
        extent = [0, n_time - 1, freq_axis[0], freq_axis[-1]]
        ax0.imshow(dspec, aspect='auto', extent=extent, origin='lower')
        ax0.set_title(title)
        ax0.set_xlabel("Time [sample]")
        ax0.set_ylabel("Frequency [MHz]")
        ax0.grid(True, alpha=0.3)
        ax0.invert_yaxis()

        ax1.plot(spectrum, freq_axis, color='k', linewidth=1)
        ax1.set_xlabel(y_label)
        ax1.grid(True, alpha=0.3)

        cursor_line0 = ax0.axhline(
            freq_axis[0] if freq_axis.size else 0.0,
            color='tab:blue', alpha=0.4, linewidth=1,
        )
        cursor_line1 = ax1.axhline(
            freq_axis[0] if freq_axis.size else 0.0,
            color='tab:blue', alpha=0.4, linewidth=1,
        )

        clicks: List[float] = []

        def on_move(event):
            if event.inaxes is None or event.ydata is None:
                return
            y = float(event.ydata)
            cursor_line0.set_ydata([y, y])
            cursor_line1.set_ydata([y, y])
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes != ax0 or event.ydata is None:
                return
            y = float(event.ydata)
            clicks.append(y)
            ax0.axhline(y, color='tab:red', alpha=0.7, linewidth=1)
            ax1.axhline(y, color='tab:red', alpha=0.7, linewidth=1)
            if len(clicks) % 2 == 0:
                start_f, end_f = sorted((clicks[-2], clicks[-1]))
                ax0.axhspan(start_f, end_f, color='tab:orange', alpha=0.2)
                ax1.axhspan(start_f, end_f, color='tab:orange', alpha=0.2)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('motion_notify_event', on_move)
        fig.canvas.mpl_connect('button_press_event', on_click)
    else:
        fig, ax = plt.subplots(figsize=pub_figsize( height_ratio=0.55))
        ax.plot(freq_axis, spectrum, color='k', linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        cursor_line = ax.axvline(freq_axis[0] if freq_axis.size else 0.0, color='tab:blue', alpha=0.4, linewidth=1)

        clicks: List[float] = []

        def on_move(event):
            if event.inaxes != ax or event.xdata is None:
                return
            cursor_line.set_xdata([event.xdata, event.xdata])
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes != ax or event.xdata is None:
                return
            x = float(event.xdata)
            clicks.append(x)
            ax.axvline(x, color='tab:red', alpha=0.7, linewidth=1)
            if len(clicks) % 2 == 0:
                start_f, end_f = sorted((clicks[-2], clicks[-1]))
                ax.axvspan(start_f, end_f, color='tab:orange', alpha=0.2)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('motion_notify_event', on_move)
        fig.canvas.mpl_connect('button_press_event', on_click)

    plt.show()

    if not clicks:
        return [(0, freq_axis.size)]

    if len(clicks) % 2 != 0:
        clicks = clicks[:-1]

    regions: List[Tuple[int, int]] = []
    for i in range(0, len(clicks), 2):
        start_f, end_f = sorted((clicks[i], clicks[i + 1]))
        start_idx = int(np.argmin(np.abs(freq_axis - start_f)))
        end_idx = int(np.argmin(np.abs(freq_axis - end_f)))
        start = min(start_idx, end_idx)
        stop = max(start_idx, end_idx) + (1 if exclusive_end else 0)
        stop = min(freq_axis.size, stop)
        if stop <= start:
            stop = min(freq_axis.size, start + 1)
        regions.append((start, stop))

    return regions if regions else [(0, freq_axis.size)]


def split_frequency_bands_equal(freq_axis: np.ndarray, n_bands: int) -> list[tuple[int, int]]:
    """Split a 1D frequency axis into n approximately equal contiguous bands."""
    freq_axis = np.asarray(freq_axis, dtype=float)
    if freq_axis.ndim != 1:
        raise ValueError(f"freq_axis must be 1D, got shape={freq_axis.shape}")
    if n_bands <= 0:
        raise ValueError("n_bands must be > 0")
    if freq_axis.size == 0:
        return []

    n_bands = min(int(n_bands), int(freq_axis.size))
    regions: list[tuple[int, int]] = []
    for chunk in np.array_split(np.arange(freq_axis.size), n_bands):
        if chunk.size == 0:
            continue
        regions.append((int(chunk[0]), int(chunk[-1]) + 1))
    return regions


def split_frequency_bands_equal_snr(
    freq_axis: np.ndarray,
    snr_weights: np.ndarray | None,
    n_bands: int,
    *,
    min_channels: int = 4,
) -> list[tuple[int, int]]:
    """Split a 1D frequency axis into contiguous bands with equal total SNR weight.

    Parameters
    ----------
    freq_axis   : 1D array of frequencies [MHz], ascending
    snr_weights : per-channel SNR weights (same shape as freq_axis). Non-positive
                  or non-finite values are treated as zero.
    n_bands     : number of bands to split into
    min_channels: minimum channels per band (best-effort). If too strict,
                  n_bands will be reduced.
    """
    freq_axis = np.asarray(freq_axis, dtype=float)
    if freq_axis.ndim != 1:
        raise ValueError(f"freq_axis must be 1D, got shape={freq_axis.shape}")
    if n_bands <= 0:
        raise ValueError("n_bands must be > 0")
    if freq_axis.size == 0:
        return []

    n_channels = int(freq_axis.size)
    min_channels = max(1, int(min_channels))
    max_bands = max(1, n_channels // min_channels)
    n_bands = min(int(n_bands), max_bands, n_channels)

    if snr_weights is None:
        return split_frequency_bands_equal(freq_axis, n_bands)

    snr_weights = np.asarray(snr_weights, dtype=float)
    if snr_weights.shape != freq_axis.shape:
        raise ValueError("snr_weights must match freq_axis shape")

    weights = np.where(np.isfinite(snr_weights) & (snr_weights > 0), snr_weights, 0.0)
    total = float(np.sum(weights))
    if total <= 0:
        return split_frequency_bands_equal(freq_axis, n_bands)

    cumulative = np.cumsum(weights)
    targets = [(total * i) / n_bands for i in range(1, n_bands)]

    boundaries = [0]
    for target in targets:
        idx = int(np.searchsorted(cumulative, target, side="left"))
        idx = max(boundaries[-1] + min_channels, idx)
        idx = min(idx, n_channels - min_channels * (n_bands - len(boundaries)))
        boundaries.append(idx)
    boundaries.append(n_channels)

    regions: list[tuple[int, int]] = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop > start:
            regions.append((int(start), int(stop)))
    return regions


def parse_peak_index_pairs(
    peak_indices: Sequence[int] | None,
    n_time: int,
    *,
    label: str = "--peak-indices",
) -> List[Tuple[int, int]]:
    """Normalise a flat list of indices into clipped start/end regions."""
    if peak_indices is None:
        return []

    values = list(peak_indices)
    if len(values) == 0:
        raise ValueError(f"{label} requires at least one pair of start/end indices")
    if len(values) % 2 != 0:
        raise ValueError(f"{label} requires an even number of values (pairs of start/end indices)")
    if n_time <= 0:
        raise ValueError("Cannot normalise peak indices for an empty time axis")

    regions: List[Tuple[int, int]] = []
    for i in range(0, len(values), 2):
        start_idx = int(values[i])
        end_idx = int(values[i + 1])
        start = int(np.clip(min(start_idx, end_idx), 0, n_time - 1))
        stop = int(np.clip(max(start_idx, end_idx), 0, n_time))
        if stop <= start:
            stop = min(n_time, start + 1)
        regions.append((start, stop))

    return regions
