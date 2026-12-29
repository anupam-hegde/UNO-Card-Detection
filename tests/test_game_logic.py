"""Unit tests for UNO card mappings, scoring, and move validation."""

import unittest

from uno_detector.config import NAME_MAPPING
from uno_detector.game_logic import (
    calculate_hand_score,
    find_playable_cards,
    get_card_points,
    is_valid_play,
    parse_card_label,
)


class TestUnoConfigAndGameLogic(unittest.TestCase):
    def test_name_mapping_has_54_classes(self):
        self.assertEqual(len(NAME_MAPPING), 54)
        self.assertEqual(NAME_MAPPING["lcolor-40"], "Wild")
        self.assertEqual(NAME_MAPPING["lcolor-400"], "Wild draw 4")
        self.assertEqual(NAME_MAPPING["lred-7"], "red 7")

    def test_parse_card_label(self):
        self.assertEqual(parse_card_label("red 7"), ("red", "7"))
        self.assertEqual(parse_card_label("blue Draw two"), ("blue", "draw two"))
        self.assertEqual(parse_card_label("Wild"), (None, "wild"))
        self.assertEqual(parse_card_label("Wild draw 4"), (None, "wild draw 4"))
        self.assertEqual(parse_card_label("unknown"), (None, "unknown"))

    def test_get_card_points(self):
        self.assertEqual(get_card_points("green 0"), 0)
        self.assertEqual(get_card_points("yellow 9"), 9)
        self.assertEqual(get_card_points("blue skip"), 20)
        self.assertEqual(get_card_points("red reverse"), 20)
        self.assertEqual(get_card_points("green Draw two"), 20)
        self.assertEqual(get_card_points("Wild"), 50)
        self.assertEqual(get_card_points("Wild draw 4"), 50)
        self.assertEqual(get_card_points("unknown"), 0)

    def test_calculate_hand_score(self):
        hand = ["red 5", "blue skip", "Wild", "green Draw two", "yellow 0"]
        # 5 + 20 + 50 + 20 + 0 = 95
        self.assertEqual(calculate_hand_score(hand), 95)
        self.assertEqual(calculate_hand_score([]), 0)

    def test_is_valid_play(self):
        self.assertTrue(is_valid_play("red 2", "red 9"))
        self.assertTrue(is_valid_play("blue 9", "red 9"))
        self.assertTrue(is_valid_play("green skip", "red skip"))
        self.assertTrue(is_valid_play("Wild", "yellow 3"))
        self.assertTrue(is_valid_play("Wild draw 4", "blue 1"))
        self.assertTrue(is_valid_play("green 4", "Wild"))
        self.assertFalse(is_valid_play("blue 2", "red 9"))
        self.assertFalse(is_valid_play("yellow reverse", "green skip"))

    def test_find_playable_cards(self):
        hand = ["blue 2", "red 4", "yellow 9", "Wild", "green skip"]
        self.assertEqual(
            find_playable_cards(hand, "red 9"),
            ["red 4", "yellow 9", "Wild"],
        )


if __name__ == "__main__":
    unittest.main()
