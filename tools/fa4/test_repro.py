# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the Ascend 910 FA4 metadata checks."""

import unittest

from tools.fa4.repro import check_tiling


class TestTiling(unittest.TestCase):
    def setUp(self):
        self.words = [0] * (34 + 20 * 12)
        self.words[31:33] = [13, 1]
        self.words[34 + 12 * 12 + 4] = 7

    def test_ignores_idle_cores(self):
        self.words[34 + 13 * 12] = 8
        self.assertEqual(check_tiling(self.words, 20, 8), 0)

    def test_unpublished_count(self):
        self.words[31] = 0
        self.assertEqual(check_tiling(self.words, 20, 8), 10)

    def test_invalid_live_row(self):
        self.words[31] = 14
        self.words[34 + 13 * 12] = 8
        self.words[34 + 13 * 12 + 4] = 7
        self.assertEqual(check_tiling(self.words, 20, 8), 10)

    def test_non_split_and_unknown_layout_are_inconclusive(self):
        self.words[31:33] = [0, 0]
        self.assertEqual(check_tiling(self.words, 20, 8), 2)
        self.assertEqual(check_tiling([], 20, 8), 2)
