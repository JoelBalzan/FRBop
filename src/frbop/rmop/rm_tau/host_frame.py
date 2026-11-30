"""Significance of host-frame RMs and the reliable-foreground filter for the RM-tau sample."""

from typing import Dict, List

import numpy as np

from .galactic_rm import DEFAULT_SCATTER_WARN_THRESHOLD

# Minimum significance of the host-frame RM, |RM_host| / sigma(RM_gal) *
# (1 + z)^2, for a source to be kept by the reliable-foreground filter.
# Sources whose Galactic RM error is a substantial fraction of RM_obs have a
# host RM that is consistent with no RM at all, so both its magnitude and
# its sign are untrustworthy. See rm_host_significance() and
# filter_reliable_foreground().
DEFAULT_RM_HOST_SIGMA_MIN = 3.0


def _uses_scatter_err(src: Dict) -> bool:
	"""
	Return whether the local SPICE-RACS scatter, rather than the formal
	pixel error, is the appropriate uncertainty for this source.

	Two SPICE-RACS DR2 products describe different things:

		rm_galactic_err     the formal error on the pixel's weighted
		                    mean, i.e. how well that mean is measured.

		rm_galactic_scatter the MAD scatter of the neighbouring sources,
		                    i.e. how much the foreground varies from one
		                    line of sight to the next.

	Normally the formal error is the right figure: the target is close
	enough to the pixel mean that the mean describes it. The scatter only
	becomes the limiting term once it is large compared to the formal
	error, which is what DEFAULT_SCATTER_WARN_THRESHOLD marks. Below that
	the structure is a sub-dominant detail and the formal error stands.
	Above it, the target's line of sight can plausibly sit well away from
	the pixel mean, so the scatter is used instead.
	"""
	scatter = src.get("rm_galactic_scatter")

	if scatter is None or not np.isfinite(scatter):
		return False

	return float(scatter) > DEFAULT_SCATTER_WARN_THRESHOLD


def _rm_host_err(src: Dict) -> float:
	"""
	Return the 1-sigma uncertainty on the Galactic RM at the source's own
	position, scaled to the host frame [rad m^-2].

	This is the formal SPICE-RACS pixel error in the ordinary case, and
	the local neighbour scatter for the high-scatter positions identified
	by _uses_scatter_err(). See that function for why the choice is
	conditional rather than always taking the larger of the two.
	"""
	z = src.get("z")

	if z is None:
		return float("nan")

	if _uses_scatter_err(src):
		sigma = float(src.get("rm_galactic_scatter"))
	else:
		sigma = src.get("rm_galactic_err")

		if sigma is None:
			return float("nan")

		sigma = float(sigma)

		if not np.isfinite(sigma) or sigma <= 0:
			return float("nan")

	return sigma * (1.0 + z) ** 2


def rm_host_significance(src: Dict) -> float:
	"""
	Return |RM_host| / sigma(RM_gal,host) for a host-frame-corrected source.

	NaN when the significance cannot be evaluated (no z, no usable
	uncertainty, or RM_host = 0).

	A large uncertainty on the Galactic line-of-sight RM only matters if it
	is large compared to RM_obs. Where RM_obs is very large -- e.g. FRB
	20121102A, whose RM exceeds 8e4 rad/m^2 -- even a +/-40 rad/m^2
	foreground leaves RM_host overwhelmingly significant, so the source
	is safe to keep however noisy the local foreground is. The failure
	case is the opposite extreme: a small RM_obs combined with a large
	foreground uncertainty gives a host RM consistent with zero, whose
	magnitude and sign are both meaningless.
	"""
	rm = src.get("rm")

	if rm is None:
		return float("nan")

	err = _rm_host_err(src)

	if not np.isfinite(err) or err <= 0:
		return float("nan")

	return abs(float(rm)) / err


def filter_reliable_foreground(
	sample: List[Dict],
	sigma_min: float = DEFAULT_RM_HOST_SIGMA_MIN,
) -> List[Dict]:
	"""
	Drop sources whose host-frame RM is not significantly non-zero.

	A single criterion: |RM_host| must reach sigma_min times the Galactic RM
	uncertainty, keeping sources whose host RM is indistinguishable from
	zero. Which uncertainty that is depends on the position: the formal
	SPICE-RACS pixel error normally, and the local neighbour scatter for
	positions flagged by _uses_scatter_err(). There is no blanket
	rejection for a high scatter, because a noisy foreground is not by
	itself a defect -- it only becomes one when it is large compared with
	RM_obs, and the significance test already measures exactly that. A
	source with a very large RM survives a very noisy foreground, which is
	the correct outcome.

	Every excluded source is reported with its significance and the error
	that produced it, so the decision is auditable.
	"""
	kept: List[Dict] = []

	for src in sample:
		name = src.get("name", "?")

		# Name the error actually used, so the two regimes are not confused.
		if _uses_scatter_err(src):
			err_name = "local SPICE-RACS scatter"
			err_note = (
				" (scatter exceeds "
				f"{DEFAULT_SCATTER_WARN_THRESHOLD:g} rad/m^2, so the "
				"scatter is used rather than the formal error)"
			)
		else:
			err_name = "Galactic RM error"
			err_note = ""

		sig = rm_host_significance(src)

		if not np.isfinite(sig) or sig < sigma_min:
			if np.isfinite(sig):
				print(
					f"  [host-frame] excluding {name}: "
					f"|RM_host| = {abs(float(src['rm'])):.2f} rad/m^2 "
					f"is only {sig:.1f}x the {err_name} "
					f"({_rm_host_err(src):.2f} rad/m^2 in the host "
					f"frame), below the required {sigma_min:g} "
					f"sigma{err_note}"
				)
			else:
				print(
					f"  [host-frame] excluding {name}: significance "
					f"cannot be evaluated (no usable Galactic RM "
					f"uncertainty)"
				)

			continue

		kept.append(src)

	if len(kept) < len(sample):
		print(
			f"  [host-frame] reliable-foreground filter kept "
			f"{len(kept)}/{len(sample)} sources at "
			f"{sigma_min:g} sigma"
		)

	return kept
