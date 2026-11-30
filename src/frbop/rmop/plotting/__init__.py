"""RM figures: Poincare spheres and projections, RM / PA time series, Burn's-law and polarisation-fraction plots.

The functions live in the submodules below and are re-exported here, so
``from frbop.rmop.plotting import ...`` keeps working.
"""

from ._save import _savefig
from .poincare_projections import plot_poincare_projections, plot_poincare_projections_frequency
from .poincare_sphere import (plot_poincare_sphere, plot_poincare_sphere_frequency,
                              plot_poincare_sphere_subbands)
from .spectra import plot_burns_law_fits, plot_polarisation_fraction_acf_ccf, plot_rm_results
from .time_series import plot_rm_corrected_time_series, plot_rm_time_series

__all__ = [
    "plot_burns_law_fits", "plot_poincare_projections", "plot_poincare_projections_frequency",
    "plot_poincare_sphere", "plot_poincare_sphere_frequency", "plot_poincare_sphere_subbands",
    "plot_polarisation_fraction_acf_ccf", "plot_rm_corrected_time_series", "plot_rm_results",
    "plot_rm_time_series",
]
