"""odsblick: browse ASAM ODS servers and plot large submatrices with Panel and hvPlot."""

from .connections import Config, ConnectionConfigError, connect, parse_profile_text, portable_file
from .controller import WorkbenchController
from .data import DataStore, LoadRequest, SubmatrixInfo, estimate, load, read_submatrix_info
from .hierarchy import HierarchyBrowser, NodeRef, Window

__all__ = [
    "Config",
    "ConnectionConfigError",
    "DataStore",
    "HierarchyBrowser",
    "LoadRequest",
    "NodeRef",
    "SubmatrixInfo",
    "Window",
    "WorkbenchController",
    "connect",
    "create_app",
    "estimate",
    "load",
    "parse_profile_text",
    "portable_file",
    "read_submatrix_info",
]


def create_app(**kwargs):  # type: ignore[no-untyped-def]
    """Create the Panel application (imported lazily to keep the core usable without UI imports)."""
    from .app import create_app as _create_app

    return _create_app(**kwargs)
