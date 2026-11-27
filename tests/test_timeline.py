"""Timeline label formatting tests."""

from __future__ import annotations

import unittest

from drearcut.ui.timeline import format_clock


class TimelineClockTest(unittest.TestCase):
    def test_short_positions(self) -> None:
        self.assertEqual(format_clock(0), "0:00")
        self.assertEqual(format_clock(5.4), "0:05")

    def test_precise_positions(self) -> None:
        self.assertEqual(format_clock(11.79, precise=True), "0:11.8")
        self.assertEqual(format_clock(59.97, precise=True), "1:00.0")

    def test_hour_positions(self) -> None:
        self.assertEqual(format_clock(3661), "1:01:01")
        self.assertEqual(format_clock(-4), "0:00")


if __name__ == "__main__":
    unittest.main()
