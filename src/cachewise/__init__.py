"""cachewise: find out why Claude prompt caching misses, and what each miss costs."""

from .analyze import Report, analyze
from .diagnose import Finding
from .recorder import Recorder
from .simulate import CacheSimulator, Outcome
from .trace import Call, load_trace

__version__ = "0.1.0"
__all__ = [
    "CacheSimulator",
    "Call",
    "Finding",
    "Outcome",
    "Recorder",
    "Report",
    "analyze",
    "load_trace",
]
