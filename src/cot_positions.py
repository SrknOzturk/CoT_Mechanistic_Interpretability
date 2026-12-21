"""Select the generated CoT positions used by Murat1 Best Token."""

POSITION_POLICY = "murat1_best_token_v1"


def cot_steps_before_answer(token_pieces, answer_trigger):
    """Return one-based generated-token steps before the answer trigger.

    Match the original position sweep's stripped, space-joined token strings.
    Tokens without visible text still retain their original step number.
    """
    pieces, spans = [], []
    length = 0
    for step, piece in enumerate(token_pieces, 1):
        piece = piece.strip()
        if not piece:
            continue
        if pieces:
            length += 1
        start = length
        length += len(piece)
        pieces.append(piece)
        spans.append((start, length, step))
    joined = " ".join(pieces)
    trigger = answer_trigger.strip()
    start = joined.rfind(trigger)
    if not trigger or start < 0:
        raise ValueError(f"Could not locate answer trigger {trigger!r} in generated token strings")
    trigger_step = next((step for left, right, step in spans if left <= start < right), None)
    if trigger_step is None:
        raise ValueError("Could not map the answer trigger to a generated token")
    steps = list(range(1, trigger_step))
    if not steps:
        raise ValueError("No generated CoT positions found before the answer trigger")
    return steps
