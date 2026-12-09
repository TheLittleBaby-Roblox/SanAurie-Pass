"""Solver registry: each module in this package registers its class with @register."""

import importlib
import pkgutil

from app.solvers.base import BaseSolver

SOLVERS: dict[str, type[BaseSolver]] = {}


def register(cls: type[BaseSolver]) -> type[BaseSolver]:
    """Class decorator: makes the solver available under its `name`."""
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a `name` attribute")
    if cls.name in SOLVERS and SOLVERS[cls.name] is not cls:
        raise ValueError(f"Duplicate solver name: {cls.name!r}")
    SOLVERS[cls.name] = cls
    return cls


def discover() -> dict[str, type[BaseSolver]]:
    """Import every module in the package so their @register decorators run."""
    for module in pkgutil.iter_modules(__path__):
        if module.name != "base":
            importlib.import_module(f"{__name__}.{module.name}")
    return dict(SOLVERS)
