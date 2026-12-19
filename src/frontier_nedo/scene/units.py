# SPDX-License-Identifier: Apache-2.0
"""Values with units in scene files: ``"1.2 MPa"``, ``"1100 kg/m^3"``, ``"35 deg"``.

A plain number is taken as SI, except lengths, which are in the scene's ``units``."""

from __future__ import annotations

import math
import re
from typing import Any

# unit -> (factor to SI, dimension)
UNITS: dict[str, tuple[float, str]] = {
    "pa": (1.0, "pressure"),
    "kpa": (1e3, "pressure"),
    "mpa": (1e6, "pressure"),
    "gpa": (1e9, "pressure"),
    "psi": (6894.757293168, "pressure"),
    "bar": (1e5, "pressure"),
    "n/m^2": (1.0, "pressure"),
    "kg/m^3": (1.0, "density"),
    "g/cm^3": (1e3, "density"),
    "kg/m^2": (1.0, "areal_density"),
    "g/m^2": (1e-3, "areal_density"),
    "m": (1.0, "length"),
    "cm": (1e-2, "length"),
    "mm": (1e-3, "length"),
    "um": (1e-6, "length"),
    "in": (0.0254, "length"),
    "ft": (0.3048, "length"),
    "kg": (1.0, "mass"),
    "g": (1e-3, "mass"),
    "s": (1.0, "time"),
    "ms": (1e-3, "time"),
    "n": (1.0, "force"),
    "kn": (1e3, "force"),
    "n/m": (1.0, "stiffness"),
    "n/mm": (1e3, "stiffness"),
    "n*s/m": (1.0, "damping"),
    "n*m": (1.0, "torque"),
    "n*m/rad": (1.0, "rotational_stiffness"),
    "n*m/deg": (180.0 / math.pi, "rotational_stiffness"),
    "n*m*s/rad": (1.0, "rotational_damping"),
    "rad": (1.0, "angle"),
    "deg": (math.pi / 180.0, "angle"),
    "m/s^2": (1.0, "acceleration"),
    "g0": (9.80665, "acceleration"),
    "kg*m^2": (1.0, "inertia"),
}

_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


class UnitError(ValueError):
    pass


def _normalise(unit: str) -> str:
    u = unit.strip().lower().replace(" ", "").replace("·", "*").replace("**", "^")
    u = u.replace("³", "^3").replace("²", "^2").replace("µm", "um")
    return u.replace("m3", "m^3").replace("m2", "m^2").replace("^^", "^")


def quantity(value: Any, dimension: str | None = None, *, length_scale: float = 1.0) -> float:
    """``value`` in SI. A number is SI, or for ``dimension='length'`` in scene units
    (``length_scale`` metres each). A string ``"<number> <unit>"`` is converted; the unit's
    dimension must match ``dimension`` when one is given."""
    if isinstance(value, bool):
        raise UnitError(f"expected a number, got {value!r}")
    if isinstance(value, int | float):
        return float(value) * (length_scale if dimension == "length" else 1.0)
    if not isinstance(value, str):
        raise UnitError(f"expected a number or '<number> <unit>', got {value!r}")
    m = _NUMBER.match(value)
    if m is None:
        raise UnitError(f"cannot read {value!r} as '<number> <unit>'")
    number, unit = float(m.group(1)), m.group(2)
    if not unit:
        return quantity(number, dimension, length_scale=length_scale)
    key = _normalise(unit)
    if key not in UNITS:
        raise UnitError(f"unknown unit {unit!r} in {value!r}")
    factor, dim = UNITS[key]
    if dimension is not None and dim != dimension:
        raise UnitError(f"{value!r} is a {dim.replace('_', ' ')}, expected a {dimension}")
    return number * factor


def vector(
    value: Any, n: int = 3, *, length_scale: float = 1.0, dimension: str = "length"
) -> list[float]:
    """A list of ``n`` quantities (lengths in scene units by default)."""
    if not isinstance(value, list | tuple) or len(value) != n:
        raise UnitError(f"expected a list of {n} values, got {value!r}")
    return [quantity(v, dimension, length_scale=length_scale) for v in value]
