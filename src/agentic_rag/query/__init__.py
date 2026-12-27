"""Load legacy QueryGraph exports only when a caller requests one."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_rag.query.fast_rag import FastRagDependencies, run_fast_rag
    from agentic_rag.query.router import (
        MemoryContextLoader,
        QueryRuntimeDependencies,
        build_query_entry_graph,
        route_query,
    )
    from agentic_rag.query.state import QueryState, new_query_state

__all__ = [
    "FastRagDependencies",
    "MemoryContextLoader",
    "QueryRuntimeDependencies",
    "QueryState",
    "build_query_entry_graph",
    "new_query_state",
    "route_query",
    "run_fast_rag",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    if name in {"FastRagDependencies", "run_fast_rag"}:
        module = "fast_rag"
    elif name in {"QueryState", "new_query_state"}:
        module = "state"
    else:
        module = "router"
    return getattr(import_module(f"{__name__}.{module}"), name)
