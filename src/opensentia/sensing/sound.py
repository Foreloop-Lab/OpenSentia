"""Small causal contact synthesizer, not a calibrated room acoustics model."""

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from ..core.clock import CLOCK_HZ
from ..errors import require
from ..geometry.vectors import as_tuple
from ..specs import number, vector

SPEED_M_S = 343.0
MODES = {
    "hard": (1320.0, 0.040),
    "soft": (260.0, 0.009),
    "elastic": (740.0, 0.035),
    "damped": (420.0, 0.014),
}
SUPPORT_S = 0.25


@dataclass(frozen=True)
class Excitation:
    """Private onset measured at the source, before propagation."""

    tick: int
    pair: tuple
    position_m: tuple
    impulse_ns: float
    frequency_hz: float
    decay_s: float

    def __post_init__(self):
        number(self.tick, "tick", 0, 10**14, integer=True)
        number(self.impulse_ns, "impulse_ns", 0, 1e12)
        number(self.frequency_hz, "frequency_hz", 1, 20000)
        number(self.decay_s, "decay_s", 1e-6, 5)
        object.__setattr__(self, "position_m", vector(self.position_m, "position_m", 3, -1e6, 1e6))
        require(
            len(self.pair) == 2 and all(isinstance(item, str) for item in self.pair),
            "pair",
            "Identify both surfaces.",
        )
        object.__setattr__(self, "pair", tuple(self.pair))


class Transducer:
    """Keep true contact, mount pressure and raw wave generation separate."""

    def __init__(self, spec):
        self.spec = spec
        self.sources = []
        self.previous = {}
        self.pressure_pa = 0.0

    def observe(self, tick, contacts, world):
        dt = 1 / world.physics_hz
        if self.spec.kind == "touch":
            normal = sum(
                c.force_n for c in contacts if c.force_n > 0 and self.spec.contact_mount in c.pair
            )
            self.pressure_pa += (normal / self.spec.pressure_area_m2 - self.pressure_pa) * (
                -math.expm1(-dt / self.spec.response_s)
            )
            return
        by_pair = defaultdict(list)
        for impact in contacts:
            if impact.force_n > 0:
                by_pair[tuple(sorted(impact.pair))].append(impact)
        current = {}
        for pair, group in sorted(by_pair.items()):
            force = sum(item.force_n for item in group)
            current[pair] = force
            # Positive load increments drive the material modes. Steady gravity
            # contributes to pressure without a continuous impact sound.
            rise = force - self.previous.get(pair, 0.0)
            if rise * dt < 1e-5:
                continue
            point = np.average(
                [p.position_m for p in group], axis=0, weights=[p.force_n for p in group]
            )
            modes = [
                MODES[world.objects[surface].profile if surface != "floor" else "hard"]
                for surface in pair
            ]
            freq = math.sqrt(modes[0][0] * modes[1][0])
            decay = math.sqrt(modes[0][1] * modes[1][1])
            self.sources.append(
                Excitation(tick, pair, as_tuple(point), float(rise * dt), freq, decay)
            )
        self.previous = current

    def expire(self, tick):
        # Older events cannot reach any receiver inside the declared range.
        horizon = SUPPORT_S + (
            self.spec.audio_range_m / SPEED_M_S if self.spec.kind == "sound" else 0
        )
        if self.sources and self.sources[0].tick < tick - CLOCK_HZ * horizon:
            self.sources = [s for s in self.sources if s.tick >= tick - CLOCK_HZ * horizon]

    def audio(self, ticks, ears):
        """Sample each moving receiver independently. Receivers have shape [N,M,3]."""
        ticks = np.asarray(ticks)
        ears = np.broadcast_to(ears, (len(ticks), ears.shape[-2], 3))
        waves = np.zeros(ears.shape[:2])
        for source in self.sources:
            first = int(np.searchsorted(ticks, source.tick))
            if first >= len(ticks):
                continue
            # Bound work by the elapsed time and the farthest receiver.
            distance = np.linalg.norm(ears[first:] - source.position_m, axis=2)
            age = (ticks[first:, None] - source.tick) / CLOCK_HZ - distance / SPEED_M_S
            active = (age >= 0) & (age < SUPPORT_S) & (distance <= self.spec.audio_range_m)
            t = age[active]
            phase = 2 * math.pi * source.frequency_hz * t
            signal = (np.sin(phase) + 0.22 * np.sin(phase * 1.57)) * np.exp(-t / source.decay_s)
            waves[first:][active] += signal * source.impulse_ns / (0.15 + distance[active])
        return waves

    def vibration(self, ticks):
        """Single local damped acceleration mode on the selected mounting surface."""
        ticks = np.asarray(ticks)
        result = np.zeros((len(ticks), 1))
        for source in self.sources:
            if self.spec.contact_mount not in source.pair:
                continue
            age = (ticks - source.tick) / CLOCK_HZ
            active = (age >= 0) & (age < SUPPORT_S)
            t = age[active]
            freq = source.frequency_hz * 0.18
            result[active, 0] += (
                40
                * source.impulse_ns
                * np.sin(2 * math.pi * freq * t)
                * np.exp(-t / source.decay_s)
            )
        return result

    def snapshot(self):
        return dict(
            sources=[asdict(s) for s in self.sources],
            previous=[[list(k), v] for k, v in sorted(self.previous.items())],
            pressure_pa=self.pressure_pa,
        )

    def restore(self, data):
        self.sources = [Excitation(**s) for s in data["sources"]]
        self.previous = {tuple(k): v for k, v in data["previous"]}
        self.pressure_pa = data["pressure_pa"]
        return self
