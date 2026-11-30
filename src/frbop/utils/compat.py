"""Compatibility shims for third-party packages."""

import logging
from typing import Optional

# bilby's Beta prior imports btdtr / btdtri from scipy.special, which SciPy 1.14 removed.
# They are the regularised incomplete beta function and its inverse, i.e. betainc / betaincinv
# (not bdtr / bdtri, which are the binomial CDF and its inverse).
_SCIPY_ALIASES = {"btdtr": "betainc", "btdtri": "betaincinv"}


def patch_scipy_for_bilby(logger: Optional[logging.Logger] = None) -> None:
    """Restore scipy.special.btdtr / btdtri for older bilby releases."""
    try:
        import scipy.special as special
        import scipy.special._ufuncs as ufuncs
    except Exception:
        return
    for missing, replacement in _SCIPY_ALIASES.items():
        for mod in (ufuncs, special):
            if not hasattr(mod, missing) and hasattr(special, replacement):
                setattr(mod, missing, getattr(special, replacement))
                if logger:
                    logger.warning("Applied scipy compatibility shim: scipy.special.%s -> %s", missing, replacement)
