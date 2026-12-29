"""Official UNO card parsing, scoring, and move-validation utilities."""

from __future__ import annotations

from typing import Iterable

VALID_COLORS = ("red", "yellow", "green", "blue")
ACTION_VALUES = ("skip", "reverse", "draw two")


def parse_card_label(label: str) -> tuple[str | None, str]:
    """Parse a readable card label into ``(color, value)``.

    Examples:
        >>> parse_card_label("red 7")
        ('red', '7')
        >>> parse_card_label("blue Draw two")
        ('blue', 'draw two')
        >>> parse_card_label("Wild draw 4")
        (None, 'wild draw 4')
    """
    normalized = label.strip().lower()
    if normalized == "wild":
        return None, "wild"
    if normalized == "wild draw 4":
        return None, "wild draw 4"

    parts = normalized.split(maxsplit=1)
    if len(parts) == 2 and parts[0] in VALID_COLORS:
        return parts[0], parts[1]

    return None, normalized


def get_card_points(label: str) -> int:
    """Return the official UNO point value for a card label."""
    _, value = parse_card_label(label)
    if value.isdigit():
        return int(value)
    if value in ACTION_VALUES:
        return 20
    if value in ("wild", "wild draw 4"):
        return 50
    return 0


def calculate_hand_score(labels: Iterable[str]) -> int:
    """Calculate the total official UNO point value of a collection of cards."""
    return sum(get_card_points(label) for label in labels)


def is_valid_play(card_label: str, top_card_label: str) -> bool:
    """Return True if ``card_label`` can legally be played on ``top_card_label``."""
    card_color, card_value = parse_card_label(card_label)
    top_color, top_value = parse_card_label(top_card_label)

    # Wild cards are always playable.
    if card_value in ("wild", "wild draw 4"):
        return True

    # If the top card is wild (no active color specified here), any card matches.
    if top_value in ("wild", "wild draw 4"):
        return True

    if card_color is not None and card_color == top_color:
        return True
    if card_value == top_value:
        return True
    return False


def find_playable_cards(hand_labels: Iterable[str], top_card_label: str) -> list[str]:
    """Filter ``hand_labels`` to cards legally playable on ``top_card_label``."""
    return [card for card in hand_labels if is_valid_play(card, top_card_label)]
