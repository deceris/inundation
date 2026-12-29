"""Stands in for Kompute in a run that is declared to need no GPU.

The validation report puts this folder first on ``PYTHONPATH`` for a suite with
``needs_gpu=False`` (``inundation/bench/report.py``), so such a suite cannot open a GPU
device beside the suite that holds it: the solver modules import ``kp`` first, and that
import ends here.
"""

raise ImportError(
    "this run is declared to need no GPU (needs_gpu=False in inundation/bench/report.py) "
    "and tried to import kp, the Vulkan binding; set needs_gpu=True for its suite"
)
