import unittest

from src.cot_positions import cot_steps_before_answer


class CotPositionTests(unittest.TestCase):
    def test_excludes_prompt_and_answer_trigger(self):
        pieces = [" We", " calculate", " 42", ".", " The", " answer", " is", " "]
        self.assertEqual(cot_steps_before_answer(pieces, "The answer is "), [1, 2, 3, 4])

    def test_preserves_whitespace_token_positions(self):
        pieces = [" Reason", " ", ".", " The", " answer", " is"]
        self.assertEqual(cot_steps_before_answer(pieces, "The answer is"), [1, 2, 3])

    def test_uses_last_trigger(self):
        pieces = [" The", " answer", " is", " unknown", ".", " The", " answer", " is"]
        self.assertEqual(cot_steps_before_answer(pieces, "The answer is"), [1, 2, 3, 4, 5])

    def test_missing_trigger_or_reasoning_fails(self):
        for pieces in ([" Reason"], [" The", " answer", " is"]):
            with self.subTest(pieces=pieces), self.assertRaises(ValueError):
                cot_steps_before_answer(pieces, "The answer is")


if __name__ == "__main__":
    unittest.main()
