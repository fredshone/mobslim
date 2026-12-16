"""Compiled kernels for :class:`mobslim.mobsim.dsim.DSim` with passing links
or kinematic waves.

The same source as ``mobslim_dsim`` (rust/mobslim-dsim), built with its
``variants`` feature: ``mobslim_dsim`` holds only the default kernel (FIFO
links, queue traffic), which runs faster alone in its binary. ``run`` takes
the same arguments and refuses the default dynamics.
"""

from mobslim_dsim_variants._kernel import run

__all__ = ["run"]
