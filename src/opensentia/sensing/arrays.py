"""Device-independent directional receptor layouts and quadrature tables."""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..geometry.vectors import unit
from ..specs import normalize_fields, number
from ..storage import sha


@dataclass(frozen=True)
class ReceptorArray:
    """Full acceptance angle in degrees. Origins and unit axes are local to the sensor."""

    directions: tuple
    origins_m: tuple = (0.0, 0.0, 0.0)
    acceptance_deg: object = 0.0
    samples: int = 1
    weights: tuple = ()
    gain: object = 1.0
    sensitivity: tuple = (1.0, 1.0, 1.0)
    channels: int = 3
    exposure_ticks: object = 0
    noise_std: object = 0.0
    method: str = "direct"
    face_px: int = 128

    def __post_init__(self):
        normalize_fields(self)
        d = np.asarray(self.directions, float)
        require(
            d.ndim == 2
            and d.shape[1] == 3
            and len(d) > 0
            and np.isfinite(d).all()
            and np.all(np.linalg.norm(d, axis=-1) > 1e-9),
            "directions",
            "Provide nonzero finite 3D directions.",
        )
        require(
            self.method in ("direct", "environment") and self.channels in (1, 3),
            "method",
            "Choose direct or environment and one or three channels.",
        )
        number(self.samples, "samples", 1, 256, integer=True)
        number(self.face_px, "face_px", 32, 4096, integer=True)
        object.__setattr__(self, "directions", tuple(map(tuple, d.tolist())))
        for key in (
            "origins_m",
            "acceptance_deg",
            "gain",
            "sensitivity",
            "weights",
            "exposure_ticks",
            "noise_std",
        ):
            v = np.asarray(getattr(self, key), float)
            if v.ndim:
                object.__setattr__(self, key, v.tolist())
        self.layout()
        self.timing()

    def timing(self):
        """Return exposure lengths in ticks and noise standard deviations, one value per receptor."""
        n = len(self.directions)
        try:
            span = np.broadcast_to(self.exposure_ticks, (n,))
            noise = np.broadcast_to(self.noise_std, (n,))
        except ValueError:
            require(False, "receptors", "Supply a scalar or one parameter per receptor.")
        require(
            np.isfinite(span).all()
            and np.all(span >= 0)
            and np.all(span == np.floor(span))
            and np.isfinite(noise).all()
            and np.all(noise >= 0),
            "receptors",
            "Use nonnegative integer windows and finite noise.",
        )
        return span, noise

    @classmethod
    def dome(cls, count, coverage_deg=180, *, radius_m=0.0, **kw):
        """Build a golden-angle distribution about local +Y over a cone of full width coverage_deg.

        360 covers the sphere. Each origin is radius_m metres along its axis (zero at
        the sensor center). Other keywords configure ReceptorArray response and sampling.
        """
        number(count, "count", 1, 10**6, integer=True)
        number(coverage_deg, "coverage_deg", 0.01, 360)
        number(radius_m, "radius_m", 0, 100)
        i = np.arange(count)
        y = 1 - (i + 0.5) * (1 - math.cos(math.radians(coverage_deg / 2))) / count
        t = i * math.pi * (3 - math.sqrt(5))
        r = np.sqrt(1 - y * y)
        axes = np.column_stack((r * np.cos(t), y, r * np.sin(t)))
        return cls(axes, origins_m=radius_m * axes, **kw)

    @classmethod
    def grid(cls, columns, rows, span_deg=(120, 80), **kw):
        """Place cell centers on a horizontal and vertical angular grid around local +Y.

        span_deg gives the two full angles in degrees. The result is row-major, left to
        right and top to bottom. Additional keywords are ReceptorArray parameters.
        """
        number(columns, "columns", 1, 10000, integer=True)
        number(rows, "rows", 1, 10000, integer=True)
        a, b = [
            np.deg2rad(((np.arange(n) + 0.5) / n - 0.5) * span)
            for n, span in zip((columns, rows), span_deg, strict=True)
        ]
        x: np.ndarray
        y: np.ndarray
        x, y = np.meshgrid(a, -b)
        axes = np.stack((np.sin(x) * np.cos(y), np.cos(x) * np.cos(y), np.sin(y)), axis=-1)
        return cls(axes.reshape(-1, 3), **kw)

    def layout(self):
        """Return local unit axes, origins (m), RGB gain, half angles (rad) and normalized weights.

        The leading axis indexes receptors. Environment sampling requires a common origin.
        """
        n = len(self.directions)
        axes = unit(np.asarray(self.directions, float))
        try:
            o = np.broadcast_to(self.origins_m, (n, 3))
            gain = (
                np.broadcast_to(self.gain, (n, 1))
                if np.ndim(self.gain) == 0
                else np.asarray(self.gain).reshape(n, 1)
            )
            sensitivity = np.broadcast_to(self.sensitivity, (n, 3))
            theta = np.deg2rad(np.broadcast_to(self.acceptance_deg, (n,))) / 2
            weights = np.broadcast_to(self.weights if len(self.weights) else 1.0, (n, self.samples))
        except ValueError:
            require(False, "layout", "Match per-receptor parameters to the number of axes.")
        require(
            all(np.isfinite(x).all() for x in (o, gain, sensitivity, theta, weights))
            and np.all(weights >= 0)
            and np.all(weights.sum(axis=1) > 0)
            and np.all(gain >= 0)
            and np.all(sensitivity >= 0)
            and np.all((theta >= 0) & (theta <= np.pi / 2)),
            "layout",
            "Use finite origins, nonnegative responses and acceptance angles up to 180 degrees.",
        )
        require(
            self.samples > 1 or not np.any(theta),
            "samples",
            "Use at least two rays for finite acceptance angles.",
        )
        require(
            self.method == "direct" or np.all(o == o[0]),
            "origins_m",
            "Environment sampling requires one optical center.",
        )
        return axes, o, gain * sensitivity, theta, weights / weights.sum(axis=1, keepdims=True)

    def calibration(self):
        """Describe the sampling method, response units, ray counts, longest exposure and layout hash."""
        axes, origins, sensitivity, theta, weights = self.layout()
        return dict(
            method=self.method,
            max_exposure_ticks=int(self.timing()[0].max()),
            units="relative linear response",
            receptors=len(axes),
            rays_per_receptor=self.samples,
            layout_sha256=sha(
                b"".join(
                    np.asarray(a, "<f8").tobytes()
                    for a in (axes, origins, sensitivity, theta, weights, *self.timing())
                )
            ),
        )

    def rays(self):
        """Return float32 [receptor, sample, 3, 4] rows in sensor coordinates.

        The three vectors store origin in metres, unit direction and RGB response.
        The fourth component of the origin stores the normalized ray weight.
        """
        d, o, g, theta, weights = self.layout()
        u = unit(np.cross(d, np.where((abs(d[:, 2]) < 0.95)[:, None], [0, 0, 1], [1, 0, 0])))
        v = np.cross(d, u)
        i = np.arange(self.samples)
        a = i * math.pi * (3 - math.sqrt(5))
        z = 1 - (i + 0.5) / self.samples * (1 - np.cos(theta[:, None]))
        b = np.sqrt(np.maximum(0, 1 - z * z))
        vectors = (
            z[:, :, None] * d[:, None]
            + (b * np.cos(a))[:, :, None] * u[:, None]
            + (b * np.sin(a))[:, :, None] * v[:, None]
        )
        rays: np.ndarray = np.empty((len(d), self.samples, 3, 4), "f4")
        rays[:, :, 0, :3] = o[:, None]
        rays[:, :, 1, :3] = vectors
        rays[:, :, 2, :3] = g[:, None]
        rays[:, :, 0, 3] = weights
        rays[:, :, 1:, 3] = 0
        return rays
