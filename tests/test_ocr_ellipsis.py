import unittest

import numpy as np

from ocr_ellipsis import restore_ellipsis


class EllipsisTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 100), 255, np.uint8)
        for x in (20, 34, 48):
            self.image[34:40, x:x+6] = 0
        self.image[2:40, 65:72] = 0
        self.image[:12, :5] = self.image[:12, 9:14] = 0

    def recover(self, word):
        rows = [dict(text="A"), dict(text=word, left=0, top=0, width=100, height=40)]
        return restore_ellipsis("A " + word + "\n", self.image, rows)

    def test_dropped_and_misread_dots(self):
        for token in ("“go", "“,,.go", "“,.go", "“...go"):
            self.assertEqual(self.recover(token), "A “...go\n")

    def test_unquoted_choice(self):
        self.image[:12, :15] = 255
        self.assertEqual(self.recover(",,.go"), "A ...go\n")

    def test_no_change_without_three_clear_dots(self):
        self.image[10:25, 34:40] = 0
        self.assertEqual(self.recover("“go"), "A “go\n")
        self.image[:] = 255
        self.assertEqual(self.recover("“,,.go"), "A “,,.go\n")

    def test_no_change_to_numbers_or_misaligned_text(self):
        self.assertEqual(self.recover("1,234.50"), "A 1,234.50\n")
        self.assertEqual(restore_ellipsis("“go", self.image, []), "“go")
