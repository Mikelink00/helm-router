"""
helm — a cost-aware multi-LLM router/orchestrator.

Route every LLM call to the cheapest backend that can handle it.
"""

__version__ = "0.1.0"

__all__ = ["ask", "route", "__version__"]


def __getattr__(name):
    # Lazy re-export so `from helm import route` works without eagerly importing
    # the router module (which avoids a runpy warning under `python3 -m helm.router`).
    if name in ("ask", "route"):
        from . import router
        return getattr(router, name)
    raise AttributeError(f"module 'helm' has no attribute {name!r}")
