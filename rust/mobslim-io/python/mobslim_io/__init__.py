"""Compiled file readers for :mod:`mobslim.formats`.

``read_population_columns`` reads a MATSim ``plans_v4``/``population_v6``
file into the columns ``mobslim.formats.matsim_plans.read_population_xml``
builds; it raises ``FallBack`` for anything it does not read exactly as that
reader does (which then reads the file itself).

``format_events`` writes the kernel mobsims' recorded events as MATSim
``events_v1`` lines, gzipped on several threads, for
``mobslim.events.EventsXMLWriter``; it raises ``FallBack`` for anything it
does not write exactly as that writer does.
"""

from mobslim_io._kernel import FallBack, format_events, read_population_columns

__all__ = ["FallBack", "format_events", "read_population_columns"]
