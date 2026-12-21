import unittest

import torch

from experiments.activation_helpers import steering_hooks
from experiments.run_cot_activation_steering import ALPHA, selected_sources


class CotSteeringTests(unittest.TestCase):
    def test_selection_recovers_best_source_step(self):
        record = {"patching_results": {
            "token_level": [
                {"step": 1, "pos_tag": "NN", "hm_matrix": [[0.3, 0.5]]},
                {"step": 2, "pos_tag": "NN", "hm_matrix": [[0.1, 0.4]]},
            ],
            "final_multi_head": {"selected_heads": [
                {"layer": 0, "head": 0, "pos_label": "NN", "patch_score": 0.1}]},
        }}
        self.assertEqual(selected_sources(record), [{"layer": 0, "head": 0, "step": 2}])

    def test_positive_half_step_moves_toward_nocot(self):
        cot = torch.tensor([4., 2.])
        nocot = torch.tensor([2., 6.])
        direction = nocot - cot
        z = torch.tensor([[[[4., 2.], [8., 8.]]]])
        hook = steering_hooks([{(0, 0): direction}], ALPHA)[0][1]
        result = hook(z, None)
        self.assertTrue(torch.equal(result[0, 0, 0], (cot + nocot) / 2))
        self.assertTrue(torch.equal(result[0, 0, 1], torch.tensor([8., 8.])))


if __name__ == "__main__":
    unittest.main()
