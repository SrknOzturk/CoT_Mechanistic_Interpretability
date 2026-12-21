"""Shared maximum for newly generated tokens per trajectory."""

MAX_NEW_TOKENS = 256


def validate_generation_limit(value):
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_NEW_TOKENS:
        raise ValueError(f"Generation limit must be between 1 and {MAX_NEW_TOKENS} new tokens")
    return value
