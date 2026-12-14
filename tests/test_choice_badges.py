import unittest

import cv2
import numpy as np

from choice_badges import _aligned_badges, restore_choices

BLANK = np.full((60, 200), 255, np.uint8)


def badge_image(rows=3, height=200):
    """White page with aligned black pills (letter hole) followed by text."""
    img = np.full((height, 300), 255, np.uint8)
    for row in range(rows):
        y = 20 + 60 * row
        cv2.rectangle(img, (20, y), (68, y + 24), 0, -1)
        cv2.rectangle(img, (38, y + 6), (50, y + 18), 255, -1)
        cv2.rectangle(img, (90, y + 2), (250, y + 22), 0, -1)
    return img


class ChoiceBadgeTests(unittest.TestCase):
    def test_cent_sign_after_a_and_b(self):
        text = "Choose one.\nA Read\nB Write\n¢ Leave\n\x0c"
        self.assertEqual(restore_choices(text, BLANK), text.replace("¢ ", "C "))

    def test_lowercase_c_with_wrapped_options(self):
        text = "A Follow the\nlong path.\nB Stop and\nwait.\nc Turn back.\n"
        self.assertEqual(restore_choices(text, BLANK), text.replace("c Turn", "C Turn"))

    def test_article_in_wrapped_option_is_kept(self):
        text = "A “...let’s play\na rhyming game!”\nB “...go!”\n© “...fight!”"
        self.assertEqual(restore_choices(text, BLANK),
                         "A “...let’s play\na rhyming game!”\nB “...go!”\nC “...fight!”")

    def test_preserves_crlf_and_spacing(self):
        text = "A  one\r\nB  two\r\n¢  three\r\n"
        self.assertEqual(restore_choices(text, BLANK), "A  one\r\nB  two\r\nC  three\r\n")

    def test_badge_glued_to_quote_gets_space(self):
        text = "A “x”\nB “y”\n¢“z”"
        self.assertEqual(restore_choices(text, BLANK), "A “x”\nB “y”\nC “z”")

    def test_prose_and_lone_tokens_unchanged(self):
        for text in ("c ya later, she said.\n",
                     "I address my opponent.\nnaturally mean...”\n",
                     "8 apples fell.\nc est la vie\n",
                     "a dog barked.\nB is for bee.\n"):
            self.assertEqual(restore_choices(text, BLANK), text)

    def test_article_and_number_are_not_choices(self):
        text = "A new day\n8 hours later"
        self.assertEqual(restore_choices(text, BLANK), text)

    def test_stray_angle_requires_aligned_badges(self):
        text = "A first\nB second\n¢ <Another choice"
        self.assertIn("C <Another", restore_choices(text, BLANK))
        self.assertIn("C Another", restore_choices(text, badge_image()))
        tag = text + ">"
        self.assertIn("<Another choice>", restore_choices(tag, badge_image()))

    def test_never_skips_missing_option(self):
        text = "A first option\n¢ third option\n"
        self.assertEqual(restore_choices(text, badge_image()), text)

    def test_unanchored_sequence_needs_image(self):
        text = "@ one\n8 two\n© three\n"
        self.assertEqual(restore_choices(text, BLANK), text)
        self.assertEqual(restore_choices("A) one\nB) two\nC) three", BLANK),
                         "A) one\nB) two\nC) three")
        self.assertEqual(restore_choices(text, badge_image()), "A one\nB two\nC three\n")

    def test_image_must_show_enough_badges(self):
        text = "@ one\n8 two\n© three\n"
        self.assertEqual(restore_choices(text, badge_image(rows=2)), text)

    def test_badge_detection(self):
        self.assertEqual(_aligned_badges(badge_image()), 3)
        self.assertEqual(_aligned_badges(BLANK), 0)
        solid = badge_image()
        solid[:, 30:60] = 0  # pills merge into one tall bar
        self.assertEqual(_aligned_badges(solid), 0)
        shifted = badge_image(rows=1)
        cv2.rectangle(shifted, (120, 80), (168, 104), 0, -1)
        cv2.rectangle(shifted, (138, 86), (150, 98), 255, -1)
        cv2.rectangle(shifted, (190, 82), (290, 102), 0, -1)
        self.assertEqual(_aligned_badges(shifted), 0)


if __name__ == "__main__":
    unittest.main()
