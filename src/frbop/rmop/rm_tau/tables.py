"""Terminal tables of the observer-frame and host-frame RM-tau inputs."""

from typing import Dict, List

import numpy as np

from .galactic_rm import DEFAULT_SCATTER_WARN_THRESHOLD
from .host_frame import rm_host_significance


def _fmt(
	x,
	digits: int = 2,
) -> str:
	"""Compact formatting for terminal tables."""
	if x is None:
		return "—"

	try:
		if not np.isfinite(x):
			return "—"
	except TypeError:
		return str(x)

	return f"{x:.{digits}f}"


def _fmt_signed_with_err(
	value,
	err=None,
	digits: int = 2,
) -> str:
	if value is None:
		return "—"

	if err is None or not np.isfinite(err):
		return _fmt(value, digits)

	return f"{value:.{digits}f} ± {err:.{digits}f}"


def _fmt_limit_or_value(
	value,
	err=None,
	digits: int = 2,
) -> str:
	"""Format a detection or upper limit."""
	if value is None:
		return "—"

	if value < 0:
		return f"<{abs(value):.{digits}f}"

	return _fmt_signed_with_err(value, err, digits)


def _fmt_tau(
	value,
	err=None,
) -> str:
	"""Format tau, preserving negative-value upper-limit convention."""
	if value is None:
		return "—"

	prefix = "<" if value < 0 else ""
	value = abs(value)

	if err is None or not np.isfinite(err):
		return f"{prefix}{value:.3f}"

	return f"{prefix}{value:.3f} ± {err:.3f}"


def _print_observer_frame_table(
	rows: List[Dict],
) -> None:
	"""Print the complete observer-frame sample and tau rescaling table."""
	columns = [
		("Source", 18),
		("Group", 14),
		("nu_c [MHz]", 11),
		("RM [rad m^-2]", 17),
		("sigma_RM", 17),
		("tau obs [ms]", 15),
		("tau used [ms]", 15),
	]

	header = "  ".join(
		f"{name:>{width}}" for name, width in columns
	)
	separator = "-" * len(header)

	print()
	print("=" * len(header))
	print("OBSERVER-FRAME SAMPLE / TAU FREQUENCY RESCALING")
	print("=" * len(header))
	print(header)
	print(separator)

	for src in rows:
		rm = _fmt_signed_with_err(
			src.get("rm_obs", src.get("rm")),
			src.get("rm_err_obs", src.get("rm_err")),
			2,
		)

		sigma = _fmt_limit_or_value(
			src.get("sigma_rm_obs", src.get("sigma_rm")),
			src.get("sigma_rm_err_obs", src.get("sigma_rm_err")),
			2,
		)

		tau_obs = _fmt_tau(
			src.get("tau_obs", src.get("tau")),
			src.get("tau_err_obs", src.get("tau_err")),
		)

		tau_used = _fmt_tau(
			src.get("tau_used"),
			src.get("tau_used_err"),
		)

		row = [
			f"{src.get('name', '?'):<18}",
			f"{src.get('group', 'user'):>14}",
			f"{_fmt(src.get('nu_centre'), 1):>11}",
			f"{rm:>17}",
			f"{sigma:>17}",
			f"{tau_obs:>15}",
			f"{tau_used:>15}",
		]

		print("  ".join(row))

	print(separator)
	print(
		"Reference tau values: tau_used = tau_obs * "
		"(1300 / nu_centre)^(-4)."
	)
	print(
		"Negative tau values denote upper limits; the displayed limit "
		"is the absolute value."
	)
	print()


def _print_host_frame_table(sample: List[Dict]) -> None:
	"""Print observer-frame and host-frame products for the corrected sample."""
	columns = [
		("Source", 18),
		("z", 6),
		("RM obs", 19),
		("RM Gal", 20),
		("RM host", 19),
		("RM host sig", 12),
		("sigmaRM obs", 17),
		("sigmaRM host", 17),
		("tau obs [ms]", 17),
		("tau host [ms]", 17),
		("Galactic RM source", 20),
		("scatter", 9),
	]

	header = "  ".join(
		f"{name:>{width}}" for name, width in columns
	)
	separator = "-" * len(header)

	print()
	print("=" * len(header))
	print("HOST-FRAME CORRECTED SAMPLE")
	print("=" * len(header))
	print(header)
	print(separator)

	for src in sample:
		rm_obs = _fmt_signed_with_err(
			src.get("rm_obs"),
			src.get("rm_err_obs"),
			2,
		)

		rm_gal = _fmt_signed_with_err(
			src.get("rm_galactic"),
			src.get("rm_galactic_err"),
			2,
		)

		rm_host = _fmt_signed_with_err(
			src.get("rm"),
			src.get("rm_err"),
			2,
		)

		sigma_obs = _fmt_limit_or_value(
			src.get("sigma_rm_obs"),
			src.get("sigma_rm_err_obs"),
			2,
		)

		sigma_host = _fmt_limit_or_value(
			src.get("sigma_rm"),
			src.get("sigma_rm_err"),
			2,
		)

		tau_obs = _fmt_tau(
			src.get("tau_obs"),
			src.get("tau_err_obs"),
		)

		tau_host = _fmt_tau(
			src.get("tau"),
			src.get("tau_err"),
		)

		row = [
			f"{src.get('name', '?'):<18}",
			f"{_fmt(src.get('z'), 3):>6}",
			f"{rm_obs:>19}",
			f"{rm_gal:>20}",
			f"{rm_host:>19}",
			f"{_fmt(rm_host_significance(src), 1):>12}",
			f"{sigma_obs:>17}",
			f"{sigma_host:>17}",
			f"{tau_obs:>17}",
			f"{tau_host:>17}",
			f"{src.get('rm_galactic_source', '—'):>20}",
			f"{_fmt(src.get('rm_galactic_scatter'), 2):>9}",
		]

		print("  ".join(row))

	print(separator)
	print(
		"RM_host = (RM_obs − RM_Gal) × (1+z)^2    "
		"sigmaRM_host = sigmaRM_obs × (1+z)^2    "
		"tau_host = tau_obs * (1+z)^3"
	)
	print(
		"RM host sig = |RM_host| / (Galactic RM error scaled to the host "
		"frame). The error is the formal SPICE-RACS pixel error, except "
		"where the local neighbour scatter exceeds "
		f"{DEFAULT_SCATTER_WARN_THRESHOLD:g} rad/m^2, in which case the "
		"scatter is used instead. Values of order unity mean the host RM "
		"is consistent with zero and the foreground correction is "
		"unreliable."
	)
	print(
		"Negative tau values and sigma_RM values denote upper limits; "
		"displayed limits are absolute values."
	)
	print()
