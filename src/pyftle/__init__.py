"""pyftle: finite-time Lyapunov exponents and Lagrangian coherent structures.

Computes FTLE fields from gridded ocean velocities (e.g. Copernicus Marine
``uo``/``vo``) by particle advection, and extracts LCS candidates as the
high-stretching regions of the field:

    import pyftle
    import numpy as np

    f = pyftle.ftle(ds, duration=np.timedelta64(10, "D"),
                    t0="2015-06-01", direction="backward")
    lcs = pyftle.lcs_mask(f, percentile=95)
"""

from .advect import advect
from .ftle import ftle
from .ridges import lcs_mask

__all__ = ["ftle", "advect", "lcs_mask"]
__version__ = "0.1.0"
