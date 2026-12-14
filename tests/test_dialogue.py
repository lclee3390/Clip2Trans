import unittest

from ocr_handler import merge_lines


class DialogueTests(unittest.TestCase):
    def test_quotes_do_not_join_speakers_or_choices(self):
        self.assertEqual(merge_lines("“Wait.”\n“Why?”\nHe left."), "“Wait.”\n“Why?”\nHe left.")
        self.assertEqual(merge_lines("A “One!”\nB “Two!”"), "A “One!”\nB “Two!”")
        self.assertEqual(merge_lines("“So—”\n“Yes?”"), "“So—”\n“Yes?”")

    def test_narration_before_quote(self):
        self.assertEqual(merge_lines("She said.“Hi.”"), "She said. “Hi.”")

    def test_wrapped_dialogue_and_quoted_words(self):
        self.assertEqual(merge_lines("“Take a\nbreak.”"), "“Take a break.”")
        self.assertEqual(merge_lines("The word ‘time’\nwas missing."), "The word ‘time’ was missing.")
        self.assertEqual(merge_lines("「好！」\n「等一下。」"), "「好！」\n「等一下。」")
