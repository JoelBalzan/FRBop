"""Import FRBop's RM fitter (FRBop must be installed).
RM-Tools imports a Tk plotting module at import time; it is stubbed only if Tk is unavailable."""
import sys, types, os
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import tkinter  # noqa: F401
except ImportError:
    class _Stub(types.ModuleType):
        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **kw: None
    _m = _Stub("RMutils.util_plotTk"); _m.__file__ = __file__
    sys.modules["RMutils.util_plotTk"] = _m
from frbop.rmop.fitter import RMFitter, fit_rm_time_series  # noqa: F401,E402
