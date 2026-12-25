"""Plots new hiking routes in Lahemaa from open map data, as tools for agents."""

import os

# numpy starts a busy thread for each processor on import. Nothing here needs them, and every agent session starts one
# of these servers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
