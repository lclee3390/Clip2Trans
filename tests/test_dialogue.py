import unittest

import numpy as np

from ocr_handler import _restore_pronoun, merge_lines


class DialogueTests(unittest.TestCase):
    def test_quotes_do_not_join_speakers_or_choices(self):
        self.assertEqual(merge_lines("“Wait.”\n“Why?”\nHe left."), "“Wait.”\n“Why?”\nHe left.")
        self.assertEqual(merge_lines("A “One!”\nB “Two!”"), "A “One!”\nB “Two!”")
        self.assertEqual(merge_lines("“So—”\n“Yes?”"), "“So—”\n“Yes?”")

    def test_choices_following_a_comma(self):
        text = "She replied,\nA “Not now.”\nB “Tomorrow.”"
        self.assertEqual(merge_lines(text), text)
        self.assertEqual(merge_lines("Pick\nA “red” one."), "Pick A “red” one.")

    def test_narration_before_quote(self):
        self.assertEqual(merge_lines("She said.“Hi.”"), "She said. “Hi.”")

    def test_wrapped_dialogue_and_quoted_words(self):
        self.assertEqual(merge_lines("“Take a\nbreak.”"), "“Take a break.”")
        self.assertEqual(merge_lines("The word ‘time’\nwas missing."), "The word ‘time’ was missing.")
        self.assertEqual(merge_lines("「好！」\n「等一下。」"), "「好！」\n「等一下。」")

    def test_quoted_pronoun_needs_a_bottom_serif_and_aligned_boxes(self):
        image = np.full((36, 36), 255, np.uint8)
        image[:9, 1:4] = image[:9, 7:10] = 0
        image[2:32, 22:26] = image[2:5, 18:30] = 0
        word = dict(text="“T", left=0, top=0, width=30, height=32)
        self.assertEqual(_restore_pronoun("“T", image, [word]), "“T")
        image[29:32, 18:30] = 0
        self.assertEqual(_restore_pronoun("“T", image, [word]), "“I")
        self.assertEqual(_restore_pronoun("“T X", image, [word]), "“T X")
        self.assertEqual(_restore_pronoun("T", image, [dict(word, text="T")]), "T")
