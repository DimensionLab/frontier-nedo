# SPDX-License-Identifier: Apache-2.0
"""Prescribed motion and time signals of a scene: keyframes and named signals.

A *motion* is a rigid transform over time (4x4, SI); a *signal* a scalar over time (a
pressure, an acceleration, a joint target). Extensions add named functions with
:func:`register_signal`; ``f(t, **params)`` returns a float, a (3,) displacement or a (4, 4)
transform.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .units import quantity, vector

SignalFn = Callable[..., Any]
_SIGNALS: dict[str, SignalFn] = {}


def register_signal(name: str, fn: SignalFn) -> None:
    """Make ``fn(t, **params)`` available to scene files as ``{signal: name}``."""
    _SIGNALS[name] = fn


def signal_names() -> list[str]:
    return sorted(_SIGNALS)


def _ramp(t: float, value: float = 1.0, duration: float = 1.0, start: float = 0.0) -> float:
    return value * min(max((t - start) / max(duration, 1e-12), 0.0), 1.0)


def _sine(
    t: float,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    phase: float = 0.0,
    offset: float = 0.0,
) -> float:
    return offset + amplitude * math.sin(2.0 * math.pi * frequency * t + phase)


def _half_sine_pulse(
    t: float, peak: float = 1.0, duration: float = 0.1, start: float = 0.0
) -> float:
    tau = t - start
    return peak * math.sin(math.pi * tau / duration) if 0.0 <= tau <= duration else 0.0


register_signal("ramp", _ramp)
register_signal("sine", _sine)
register_signal("half_sine_pulse", _half_sine_pulse)


def rotation(spec: Any) -> np.ndarray:
    """3x3 rotation from ``{axis, angle}``, ``{euler_xyz: [rx, ry, rz]}`` (degrees unless
    given with units) or ``{quat: [w, x, y, z]}``."""
    if spec is None:
        return np.eye(3)
    if not isinstance(spec, Mapping):
        raise ValueError(f"rotate: expected a mapping, got {spec!r}")
    if "axis" in spec:
        axis = np.asarray([float(v) for v in spec["axis"]], np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-300)
        angle = _angle(spec.get("angle", 0.0))
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    if "euler_xyz" in spec:
        rx, ry, rz = (_angle(v) for v in spec["euler_xyz"])
        cx, sx, cy, sy, cz, sz = (
            math.cos(rx),
            math.sin(rx),
            math.cos(ry),
            math.sin(ry),
            math.cos(rz),
            math.sin(rz),
        )
        mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return mz @ my @ mx
    if "quat" in spec:
        w, x, y, z = (float(v) for v in spec["quat"])
        return quat_matrix(np.array([x, y, z, w]))
    raise ValueError(f"rotate: give axis/angle, euler_xyz or quat, got {dict(spec)}")


def _angle(value: Any) -> float:
    """Degrees when a plain number (scene files), else the value's unit."""
    if isinstance(value, int | float):
        return math.radians(float(value))
    return quantity(value, "angle")


def quat_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw / max(float(np.linalg.norm(q_xyzw)), 1e-300))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(m: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of a rotation matrix (Shepperd)."""
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return np.asarray(q, np.float64)


def _slerp(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + s * (b - a)
        return q / np.linalg.norm(q)
    theta = math.acos(d)
    return (math.sin((1 - s) * theta) * a + math.sin(s * theta) * b) / math.sin(theta)


def transform(spec: Mapping[str, Any] | None, length_scale: float = 1.0) -> np.ndarray:
    """4x4 from ``{scale, rotate, translate}`` (applied in that order); translations are in
    scene units (``length_scale`` metres each)."""
    out = np.eye(4)
    if not spec:
        return out
    scale = spec.get("scale", 1.0)
    s = np.diag([float(scale)] * 3 if isinstance(scale, int | float) else [float(v) for v in scale])
    out[:3, :3] = rotation(spec.get("rotate")) @ s
    if "translate" in spec:
        out[:3, 3] = vector(spec["translate"], length_scale=length_scale)
    return out


@dataclass
class Keyframe:
    t: float
    rotation: np.ndarray  # quaternion (x, y, z, w)
    translation: np.ndarray  # (3,) m


@dataclass
class Motion:
    """A rigid motion over time, relative to the rest pose: keyframes or a named signal."""

    keyframes: list[Keyframe] = field(default_factory=list)
    interpolation: str = "linear"  # linear | smooth | step
    signal: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    direction: np.ndarray | None = None
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))  # rotations act about it

    def at(self, t: float) -> np.ndarray:
        """4x4 transform at time ``t`` (identity at the rest pose)."""
        out = np.eye(4)
        if self.signal is not None:
            value = np.asarray(_SIGNALS[self.signal](t, **self.params), np.float64)
            if value.shape == (4, 4):
                return value
            if value.ndim == 0:
                if self.direction is None:
                    raise ValueError(f"signal {self.signal!r} is a scalar: give motion.direction")
                value = float(value) * self.direction
            out[:3, 3] = value
            return out
        keys = self.keyframes
        if not keys:
            return out
        if t <= keys[0].t:
            k0 = k1 = keys[0]
            s = 0.0
        elif t >= keys[-1].t:
            k0 = k1 = keys[-1]
            s = 0.0
        else:
            i = max(i for i, k in enumerate(keys) if k.t <= t)
            k0, k1 = keys[i], keys[i + 1]
            s = (t - k0.t) / max(k1.t - k0.t, 1e-12)
            if self.interpolation == "smooth":
                s = s * s * (3.0 - 2.0 * s)
            elif self.interpolation == "step":
                s = 0.0
        r = quat_matrix(_slerp(k0.rotation, k1.rotation, s))
        out[:3, :3] = r
        out[:3, 3] = (1 - s) * k0.translation + s * k1.translation + self.pivot - r @ self.pivot
        return out


def motion(spec: Mapping[str, Any] | None, length_scale: float, pivot: np.ndarray) -> Motion | None:
    if not spec:
        return None
    if "signal" in spec:
        name = str(spec["signal"])
        if name not in _SIGNALS:
            raise ValueError(f"unknown signal {name!r}; known: {', '.join(signal_names())}")
        direction = spec.get("direction")
        return Motion(
            signal=name,
            params=dict(spec.get("params") or {}),
            direction=None if direction is None else np.asarray(direction, np.float64),
            pivot=pivot,
        )
    keys = []
    for k in spec.get("keyframes") or []:
        rot = rotation(k.get("rotate")) if k.get("rotate") else np.eye(3)
        tr = vector(k["translate"], length_scale=length_scale) if "translate" in k else [0, 0, 0]
        keys.append(Keyframe(quantity(k["t"], "time"), matrix_quat(rot), np.asarray(tr)))
    keys.sort(key=lambda k: k.t)
    interp = str(spec.get("interpolation", "linear"))
    if interp not in ("linear", "smooth", "step"):
        raise ValueError(f"interpolation {interp!r}: use linear, smooth or step")
    if not keys:
        raise ValueError("motion needs keyframes or a signal")
    return Motion(keys, interp, pivot=pivot)


@dataclass
class Signal:
    """A scalar over time: a constant, keyframes ``[[t, v], ...]`` (linear) or a signal."""

    constant: float = 0.0
    times: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def at(self, t: float) -> float:
        if self.name is not None:
            return float(_SIGNALS[self.name](t, **self.params))
        if self.times:
            return float(np.interp(t, self.times, self.values))
        return self.constant


def signal(spec: Any, dimension: str | None) -> Signal:
    """A scalar signal; values may carry units of ``dimension``."""
    if isinstance(spec, Mapping):
        if "signal" in spec:
            name = str(spec["signal"])
            if name not in _SIGNALS:
                raise ValueError(f"unknown signal {name!r}; known: {', '.join(signal_names())}")
            return Signal(name=name, params=dict(spec.get("params") or {}))
        if "keyframes" in spec:
            rows = sorted(spec["keyframes"], key=lambda r: float(quantity(r[0], "time")))
            return Signal(
                times=[quantity(r[0], "time") for r in rows],
                values=[_scalar(r[1], dimension) for r in rows],
            )
        raise ValueError(f"expected a value, keyframes or a signal, got {dict(spec)}")
    return Signal(constant=_scalar(spec, dimension))


def _scalar(value: Any, dimension: str | None) -> float:
    if dimension == "angle" and isinstance(value, int | float):
        return float(value)  # joint values in sidecars are SI (rad) unless given with units
    return quantity(value, dimension)
