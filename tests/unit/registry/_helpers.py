"""Shared helpers for registry bundle tests (numerical evaluation of registered expressions)."""

import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation

from progenax.registry import registry_root


def equation(source_id, equation_id):
    return build_equation(load_source(registry_root(), source_id), equation_id)


def value(eq, **kwargs):
    """Evaluate a registered expression at numeric keyword values (mpmath-backed float)."""
    subs = {eq.symbols[k]: v for k, v in kwargs.items()}
    return float(eq.expression.subs(subs).evalf(30))


def fn(eq, *names, modules="mpmath"):
    """Lambdified callable of the named symbols."""
    return sp.lambdify([eq.symbols[n] for n in names], eq.expression, modules=modules)
