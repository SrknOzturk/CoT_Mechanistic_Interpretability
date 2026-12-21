import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

from src.mean_ablation import compute_nocot_means, mean_ablation_hooks


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.cfg = SimpleNamespace(n_layers=2)

    def to_tokens(self, prompt, prepend_bos=True):
        return torch.tensor([[int(prompt)]])

    def reset_hooks(self):
        pass

    def forward(self, tokens, return_type="logits"):
        logits = torch.zeros((1, tokens.shape[1], 12))
        logits[0, -1, int(tokens[0, -1]) + 1] = 10
        return logits

    def run_with_cache(self, tokens, names_filter, return_type):
        number = int(tokens[0, -1])
        cache = {(name, layer): torch.full((1, 1, 2, 3), float(number + layer))
                 for name in ("z",) for layer in range(2)}
        return None, cache


class MeanAblationTests(unittest.TestCase):
    def test_question_average_and_selected_head_replacement(self):
        frame = pd.DataFrame({"prompt": ["1", "3", "5"]})
        with patch("src.mean_ablation.make_nocot_prompt_from_row",
                   side_effect=lambda row, **kwargs: row["prompt"]):
            means = compute_nocot_means(FakeModel(), frame, None, None)
        self.assertEqual(tuple(means.shape), (2, 2, 3))
        self.assertTrue(torch.equal(means[0], torch.full((2, 3), 4.0)))
        self.assertTrue(torch.equal(means[1], torch.full((2, 3), 5.0)))
        hooks = mean_ablation_hooks([(1, 0)], means)
        self.assertEqual(hooks[0][0], "blocks.1.attn.hook_z")
        output = hooks[0][1](torch.ones(1, 4, 2, 3), None)
        self.assertTrue(torch.equal(output[:, :, 0], torch.full((1, 4, 3), 5.0)))
        self.assertTrue(torch.equal(output[:, :, 1], torch.ones(1, 4, 3)))

    def test_missing_mean_fails(self):
        with self.assertRaises(ValueError):
            mean_ablation_hooks([(0, 0)], None)


if __name__ == "__main__":
    unittest.main()
