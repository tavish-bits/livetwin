"""Streaming replay harness: dataset -> timestamped feed -> kernel API.

Generic (per plan section 11.2): any recorded dataset is replayed as if live.
The kernel consumes ``TimeStep`` records one at a time and never sees the
future or the hidden truth.
"""

from dataclasses import dataclass
from typing import Iterator


@dataclass
class TimeStep:
    k: int              # step index
    t: float            # timestamp [s]
    u: float            # known input (current [A], discharge positive)
    z: float            # measurement (terminal voltage [V])
    cycle_start: bool   # asset returned to reference condition (full charge)


class ReplayStream:
    """Replays recorded arrays as a live feed."""

    def __init__(self, t, u, z, cycle_start=None):
        n = len(t)
        assert len(u) == n and len(z) == n
        self._t, self._u, self._z = t, u, z
        self._cs = cycle_start if cycle_start is not None else [False] * n

    def __len__(self):
        return len(self._t)

    def __iter__(self) -> Iterator[TimeStep]:
        for k in range(len(self._t)):
            yield TimeStep(
                k=k,
                t=float(self._t[k]),
                u=float(self._u[k]),
                z=float(self._z[k]),
                cycle_start=bool(self._cs[k]),
            )

    @classmethod
    def from_sim(cls, sim):
        return cls(sim.t, sim.current, sim.v_meas, sim.cycle_start)
