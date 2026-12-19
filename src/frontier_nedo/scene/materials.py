# SPDX-License-Identifier: Apache-2.0
"""The material library: names a scene file may use, and explicit material values."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .units import quantity

_LIBRARY: dict[str, dict[str, Any]] = {}


@dataclass
class Material:
    """SI values. ``model``: ``neo_hookean`` (``young``, ``poisson``) or ``mooney_rivlin``
    (``c10``, ``c01``, ``kappa``). ``thickness`` for shells, ``radius`` for rods."""

    name: str = "custom"
    model: str = "neo_hookean"
    young: float = 1e6
    poisson: float = 0.3
    density: float = 1000.0
    c10: float = 0.0
    c01: float = 0.0
    kappa: float = 0.0
    thickness: float | None = None
    radius: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if v is not None}


_FIELDS = {
    "young": "pressure",
    "c10": "pressure",
    "c01": "pressure",
    "kappa": "pressure",
    "density": "density",
    "thickness": "length",
    "radius": "length",
}


def _library() -> dict[str, dict[str, Any]]:
    if not _LIBRARY:
        import yaml

        path = Path(__file__).with_name("materials.yaml")
        _LIBRARY.update(yaml.safe_load(path.read_text()))
    return _LIBRARY


def register_materials(materials: Mapping[str, Mapping[str, Any]]) -> None:
    """Add named materials (values as in a scene file) for scenes to refer to."""
    _library().update({k: dict(v) for k, v in materials.items()})


def material_names() -> list[str]:
    return sorted(_library())


def material(spec: str | Mapping[str, Any]) -> Material:
    """A material from a library name or explicit values (``base: <name>`` overrides some).
    Lengths given as plain numbers here are metres."""
    if isinstance(spec, str):
        lib = _library()
        if spec not in lib:
            raise ValueError(f"unknown material {spec!r}; known: {', '.join(sorted(lib))}")
        values: dict[str, Any] = dict(lib[spec])
        name = spec
    else:
        values = dict(spec)
        name = str(values.pop("name", "custom"))
        base = values.pop("base", None)
        if base is not None:
            merged = material(str(base)).as_dict()
            merged.pop("name", None)
            merged.update(values)
            values = merged
            name = name if name != "custom" else str(base)
    out = Material(name=name)
    for key, value in values.items():
        if key == "model":
            if value not in ("neo_hookean", "mooney_rivlin"):
                raise ValueError(f"material model {value!r}: use neo_hookean or mooney_rivlin")
            out.model = str(value)
        elif key == "poisson":
            out.poisson = float(value)
            if not 0.0 <= out.poisson < 0.5:
                raise ValueError(f"poisson must be in [0, 0.5), got {value}")
        elif key in _FIELDS:
            setattr(out, key, quantity(value, _FIELDS[key]))
        else:
            raise ValueError(f"unknown material field {key!r}")
    if out.model == "mooney_rivlin" and out.c10 + out.c01 <= 0:
        raise ValueError("a mooney_rivlin material needs c10 and c01")
    return out
