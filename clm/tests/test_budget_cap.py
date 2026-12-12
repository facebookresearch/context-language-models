# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model-free tests for BudgetController.cap_newest_output."""

import unittest

from clm_harness.utils import tokens as tk
from clm_harness.utils.budget import BudgetController

MARKER = "elided to respect the"


def _setup(ratio):
    b = BudgetController(budget_tokens=4096, reserve_tokens=0)
    b.tok_ratio = ratio
    messages = [{"role": "user", "content": "word " * 2500}]
    raw_room = b.strict_target - tk.count_tokens(messages)[0]
    return b, messages, raw_room


def _output(n_raw):
    text = "word " * n_raw
    while tk.count_tokens([{"role": "tool", "content": text}])[0] > n_raw:
        text = text[:-5]
    return text


class CapNewestOutputTests(unittest.TestCase):
    def test_fits_in_calibrated_units_is_not_truncated(self):
        b, messages, raw_room = _setup(0.8)
        out = _output(raw_room + 300)
        body = tk.count_tokens([{"role": "tool", "content": out}])[0]
        self.assertGreater(body, raw_room)
        self.assertLessEqual(b.count(messages) + body * b.tok_ratio, b.strict_target)
        self.assertEqual(b.cap_newest_output(messages, out), out)

    def test_too_big_keeps_calibrated_room_in_raw_tokens(self):
        b, messages, raw_room = _setup(0.8)
        room_cal = b.strict_target - b.count(messages)
        big = "word " * 5000
        capped = b.cap_newest_output(messages, big)
        self.assertIn(MARKER, capped)
        self.assertEqual(capped, tk.head_tail_truncate(big, int(room_cal / 0.8), b.budget))
        self.assertNotEqual(capped, tk.head_tail_truncate(big, raw_room, b.budget))

    def test_ratio_one_unchanged(self):
        b, messages, raw_room = _setup(1.0)
        fits = _output(raw_room)
        self.assertEqual(b.cap_newest_output(messages, fits), fits)
        big = "word " * 5000
        self.assertEqual(
            b.cap_newest_output(messages, big),
            tk.head_tail_truncate(big, max(raw_room, 128), b.budget),
        )


if __name__ == "__main__":
    unittest.main()
