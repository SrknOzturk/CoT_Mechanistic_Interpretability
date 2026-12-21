import unittest
from unittest.mock import patch

import torch

from src.ablation import _generate_with_ablation
from src.generation_limits import validate_generation_limit


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def reset_hooks(self):
        pass

    def to_tokens(self, prompt, prepend_bos=True):
        return torch.tensor([[1]])


class FakeTask:
    def __init__(self, trigger):
        self.trigger = trigger

    def ends_reasoning(self, text):
        return self.trigger and text == "trigger"

    def is_answer_continuation(self, text):
        return True


class GenerationLimitTests(unittest.TestCase):
    def test_invalid_limits_are_rejected(self):
        for value in (0, 257, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_generation_limit(value)

    def test_reasoning_and_answer_both_count_toward_limit(self):
        model = FakeModel()
        with patch("src.ablation._decode", side_effect=lambda model, tokens:
                   "trigger" if tokens.shape[1] >= 3 else "reason"), \
             patch("src.ablation._decode_single_token", return_value="1"), \
             patch("src.ablation.last_position_logits", return_value=torch.tensor([0., 1.])), \
             patch("src.ablation.apply_decoding_penalties", side_effect=lambda logits, ids, cfg: logits), \
             patch("src.ablation._decode_generated_only", side_effect=lambda model, initial, final:
                   final.shape[1] - initial.shape[1]):
            for triggered in (False, True):
                with self.subTest(triggered=triggered):
                    self.assertEqual(_generate_with_ablation(model, "prompt", task=FakeTask(triggered)), 256)


if __name__ == "__main__":
    unittest.main()
