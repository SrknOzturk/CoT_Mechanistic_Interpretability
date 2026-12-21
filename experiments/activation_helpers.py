"""Shared activation capture, steering and generation helpers."""

import json
from collections import defaultdict

import torch
from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache
from src.utils import logits_from_final_residual
from src.generation_limits import validate_generation_limit


def load_cot_traces(path, example_ids):
    """Read the token IDs used to assign source steps during patching."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    traces = {}
    for row in rows:
        if row.get("skipped"):
            continue
        tokens = row["patching_results"]["token_level"]
        if any(int(token["step"]) != step for step, token in enumerate(tokens)):
            raise ValueError(f"Noncontiguous CoT steps for {row['example_id']}")
        traces[str(row["example_id"])] = [int(token["token_id"]) for token in tokens]
    if traces.keys() != example_ids:
        raise ValueError("CoT trace and reference question IDs differ")
    return traces


@torch.inference_mode()
def capture_vectors(model, prompts, head_lists, continuations=None, context_window=2048,
                    first_token_position=False):
    device = next(model.parameters()).device
    names = {f"blocks.{head['layer']}.attn.hook_z"
             for heads in head_lists for head in heads}
    result = []
    continuations = continuations or [""] * len(prompts)
    for prompt, continuation, heads in zip(prompts, continuations, head_lists):
        prefix = model.to_tokens(prompt, prepend_bos=True).to(device)
        prompt_length = prefix.shape[1]
        if isinstance(continuation, list):
            last_step = max(head["step"] for head in heads)
            if not 0 <= last_step < len(continuation) or continuation[0] != prefix[0, -1].item():
                raise ValueError("CoT trace does not align with the prompt or selected source steps")
            tokens = torch.cat((prefix, prefix.new_tensor([continuation[1:last_step + 1]])), dim=1)
        else:
            tokens = model.to_tokens(prompt + continuation, prepend_bos=True).to(device)
        _, cache = model.run_with_cache(tokens[:, -context_window:],
                                        names_filter=names.__contains__, return_type=None)
        vectors = {}
        for head in heads:
            position = prompt_length - 1 if first_token_position else prompt_length - 1 + head["step"]
            position -= max(0, tokens.shape[1] - context_window)
            if not 0 <= position < min(tokens.shape[1], context_window):
                raise ValueError("CoT source token is outside the cached context")
            layer, index = head["layer"], head["head"]
            vectors[layer, index] = cache["z", layer][0, position, index].float().cpu()
        result.append(vectors)
    return result


def steering_hooks(directions, alpha, *, replace=False):
    by_layer = defaultdict(list)
    for row, head_directions in enumerate(directions):
        for (layer, head), vector in head_directions.items():
            by_layer[layer].append((row, head, vector))
    hooks = []
    for layer, entries in by_layer.items():
        rows, heads, vectors = zip(*entries)
        vectors = torch.stack(vectors)
        def steer(z, hook, rows=rows, heads=heads, vectors=vectors):
            values = vectors.to(z.device, z.dtype)
            if replace:
                z[rows, -1, heads, :] = values
            else:
                z[rows, -1, heads, :] += alpha * values
            return z
        hooks.append((f"blocks.{layer}.attn.hook_z", steer))
    return hooks


@torch.inference_mode()
def generate(model, task, prompts, directions, alpha, limit, context_window=2048, *,
             answer_only=False, replace=False, free_response=False):
    validate_generation_limit(limit)
    device = next(model.parameters()).device
    sequences = [model.to_tokens(prompt, prepend_bos=True)[0].to(device) for prompt in prompts]
    width = max(sequence.numel() for sequence in sequences)
    if width + limit > min(model.cfg.n_ctx, context_window):
        raise ValueError("Prompt and token budget exceed context window")
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    tokens = torch.full((len(sequences), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    for i, sequence in enumerate(sequences):
        tokens[i, -sequence.numel():] = sequence
        mask[i, -sequence.numel():] = 1
    cache = TransformerLensKeyValueCache.init_cache(model.cfg, device, len(sequences))
    if width > 1:
        model(tokens[:, :-1], return_type=None, past_kv_cache=cache, attention_mask=mask[:, :-1])
    current, current_mask = tokens[:, -1:], mask[:, -1:]
    hooks = steering_hooks(directions, alpha, replace=replace)
    generated = [[] for _ in sequences]
    reached, answer_started = [answer_only] * len(sequences), [False] * len(sequences)
    active = [True] * len(sequences)
    for _ in range(limit):
        with model.hooks(fwd_hooks=hooks):
            residual = model(current, return_type=None, stop_at_layer=model.cfg.n_layers,
                             past_kv_cache=cache, attention_mask=current_mask)
        logits = logits_from_final_residual(model, residual)[:, -1]
        step_ids = logits.argmax(dim=-1)
        next_ids = step_ids.tolist()
        if free_response:
            for i, token in enumerate(next_ids):
                if active[i]:
                    active[i] = token != model.tokenizer.eos_token_id
                    if active[i]:
                        generated[i].append(token)
            if not any(active):
                break
            current = step_ids[:, None]
            current_mask = torch.tensor(active, device=device, dtype=mask.dtype)[:, None]
            continue
        pieces = model.tokenizer.batch_decode([[token] for token in next_ids])
        for i, (token, piece) in enumerate(zip(next_ids, pieces)):
            if not active[i]:
                continue
            if reached[i]:
                space = not answer_started[i] and not piece.strip(" ")
                continuation = task.is_answer_continuation(piece)
                if ((not answer_started[i] and not space and not piece.strip())
                        or (answer_started[i] and not continuation)):
                    active[i] = False
                    continue
                answer_started[i] = not space or answer_started[i]
                if answer_started[i] and not continuation:
                    active[i] = False
            generated[i].append(token)
        texts = model.tokenizer.batch_decode(generated)
        for i, text in enumerate(texts):
            if active[i] and not reached[i]:
                reached[i] = task.ends_reasoning(text)
        if not any(active):
            break
        current = torch.tensor(next_ids, device=device)[:, None]
        current_mask = torch.tensor(active, device=device, dtype=mask.dtype)[:, None]
    texts = model.tokenizer.batch_decode(generated)
    if free_response:
        return [{"generated_text": text, "n_generated_tokens": len(ids),
                 "hit_token_limit": unfinished}
                for text, ids, unfinished in zip(texts, generated, active)]
    return [{"generated_text": text, "n_generated_tokens": len(ids),
             "hit_token_limit": len(ids) == limit, "answer_trigger_reached": hit,
             "prediction": task.extract(text) if hit and started
             and (not answer_only or len(ids) < limit) else None}
            for text, ids, hit, started in zip(texts, generated, reached, answer_started)]

