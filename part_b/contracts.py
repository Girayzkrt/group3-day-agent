"""Implement Agent in Part A. All IDs are scoped to one scenario."""
from dataclasses import dataclass, field
from typing import Literal, Protocol

Level = Literal["low", "medium", "high", "very_high", "unknown"]


@dataclass(frozen=True)
class Person:
    person_id: str
    description: str


@dataclass(frozen=True)
class PhotoSeed:
    photo_id: str
    event_label: str
    what: list[str]
    where: list[str]
    people: list[Person]
    question: str
    target_person_id: str | None
    when: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Turn:
    turn_id: int
    photo_id: str | None
    person_id: str | None
    original_text: str
    text: str
    score: float | None
    level: Level
    source: str
    question: str = ""


@dataclass(frozen=True)
class Reply:
    text: str = ""
    photo_id: str | None = None
    person_id: str | None = None
    finished: bool = False


@dataclass(frozen=True)
class DaySnapshot:
    day: dict
    photo_events: dict[str, str]
    person_entities: dict[str, str] = field(default_factory=dict)


class Agent(Protocol):
    def on_photo(self, session_id: str, seed: PhotoSeed) -> Reply: ...
    def on_turn(self, session_id: str, turn: Turn) -> Reply: ...
    def finalize(self, session_id: str) -> DaySnapshot:
        """Return a non-destructive snapshot, including after each accepted input."""
        ...
