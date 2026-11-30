"""Save wrapper used by the RM figures."""


from frbop.utils.plotting import savefig


def _savefig(save_path: str,
						dpi: int = 300,
						bbox_inches: str = 'tight') -> None:
	"""Compatibility wrapper for rasterized plot saving used in RM plotting."""
	savefig(save_path, dpi=dpi, bbox_inches=bbox_inches)
