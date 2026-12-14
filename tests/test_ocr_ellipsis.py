import unittest

import numpy as np

from ocr_handler import _restore_words


class EllipsisTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 100), 255, np.uint8)
        for x in (20, 34, 48):
            self.image[34:40, x:x+6] = 0
        self.image[2:40, 65:72] = 0
        self.image[:12, :5] = self.image[:12, 9:14] = 0

    def recover(self, word):
        rows = [dict(text="A"), dict(text=word, left=0, top=0, width=100, height=40)]
        return _restore_words("A " + word + "\n", self.image, rows)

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
        self.assertEqual(_restore_words("“go", self.image, []), "“go")

    def test_both_repairs_use_original_word_offsets(self):
        img = np.hstack([self.image, np.full((40, 36), 255, np.uint8)])
        img[1:38, 122:126] = 0
        img[1:4, 118:130] = img[35:38, 118:130] = 0
        rows = [dict(text="“go", left=0, top=0, width=100, height=40),
                dict(text="“T", left=100, top=0, width=30, height=40)]
        for times in (1, 2):
            text = "“go “T\n" * times
            self.assertEqual(_restore_words(text, img, rows * times), "“...go “I\n" * times)
