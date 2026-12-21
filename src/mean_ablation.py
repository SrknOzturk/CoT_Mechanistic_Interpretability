"""Dataset-level No-CoT mean activations and replacement hooks."""

from collections import defaultdict

import torch

from src.templates import make_nocot_prompt_from_row

MEAN_METHOD = "mean_nocot_tok1_layer_matched_control"


@torch.inference_mode()
def compute_nocot_means(model, dataframe, task, template, component="head", context_window=2048):
    """Average activations at the first generated No-CoT token, one vote per question."""
    if dataframe.empty:
        raise ValueError("Cannot compute a mean from an empty question set")
    device = next(model.parameters()).device
    names = {f"blocks.{layer}.attn.hook_z" if component == "head"
             else f"blocks.{layer}.hook_mlp_out" for layer in range(model.cfg.n_layers)}
    total = None
    model.eval()
    model.reset_hooks()
    for _, row in dataframe.iterrows():
        prompt = make_nocot_prompt_from_row(row, template=template, task=task)
        tokens = model.to_tokens(prompt, prepend_bos=True)[:, -context_window:].to(device)
        logits = model(tokens, return_type="logits")
        first_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens = torch.cat((tokens, first_token), dim=1)[:, -context_window:]
        _, cache = model.run_with_cache(tokens, names_filter=names.__contains__, return_type=None)
        if component == "head":
            sample = torch.stack([cache["z", layer][0, -1].float().cpu()
                                  for layer in range(model.cfg.n_layers)])
        elif component == "mlp":
            sample = torch.stack([cache["mlp_out", layer][0, -1].float().cpu()
                                  for layer in range(model.cfg.n_layers)])
        else:
            raise ValueError(f"Unknown component: {component}")
        total = sample if total is None else total + sample
        del cache
    return total / len(dataframe)


def mean_ablation_hooks(heads, means, component="head"):
    """Replace each selected unit at every processed position with its mean."""
    if means is None:
        raise ValueError("Mean activations are required for an ablation intervention")
    layers = defaultdict(set)
    for layer, head in heads:
        layers[int(layer)].add(int(head))
    hooks = []
    for layer, selected in layers.items():
        if component == "head":
            if means.ndim != 3 or layer >= means.shape[0] or min(selected) < 0 or max(selected) >= means.shape[1]:
                raise ValueError("Mean tensor does not match selected attention heads")
            indices = sorted(selected)
            vectors = means[layer, indices].detach()

            def replace(z, hook, indices=indices, vectors=vectors):
                z = z.clone()
                z[:, :, indices, :] = vectors.to(device=z.device, dtype=z.dtype)
                return z
            hooks.append((f"blocks.{layer}.attn.hook_z", replace))
        elif component == "mlp":
            if means.ndim != 2 or layer >= means.shape[0]:
                raise ValueError("Mean tensor does not match selected MLP layers")
            vector = means[layer].detach()

            def replace(value, hook, vector=vector):
                return torch.ones_like(value) * vector.to(device=value.device, dtype=value.dtype)
            hooks.append((f"blocks.{layer}.hook_mlp_out", replace))
        else:
            raise ValueError(f"Unknown component: {component}")
    return hooks
