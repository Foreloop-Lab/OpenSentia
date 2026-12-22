"""Stable random domains and independent delivery routing identities."""

import re
from secrets import token_hex
from typing import NamedTuple

from ..errors import require
from ..storage import canonical, sha


class FrameKey(NamedTuple):
    """One routed exposure, including the channel, selected views and provenance."""

    branch_id: str
    world: int
    generation: int
    end_tick: int
    views: tuple
    observer: str
    stream: str
    source: str
    start_tick: int


def new_branch_id() -> str:
    """A short host routing identifier independent of all simulation random streams."""
    return token_hex(12)


def seed_for(seed: int, *names: object) -> int:
    return int(sha(canonical([seed, *names]))[:8], 16)


def identifier(name: str) -> str:
    require(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,62}", name),
        "name",
        "Choose an identifier starting with a letter.",
    )
    return name
