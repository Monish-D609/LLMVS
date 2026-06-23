"""
All prompt templates exactly as described in the paper (Figure 3 / Appendix B).
"""

# ──────────────────────────────────────────────────────────────────────────────
# System instruction for Llama-2-chat
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_INSTRUCTION = (
    "You are an intelligent chatbot designed to critically assess the importance "
    "of a central frame within a specific context. "
    "Assign an importance score to the central frame on a scale from 1 to 10, "
    "where 1 represents the least important and 10 represents the most important. "
    "Evaluate the frame using the following criteria:\n"
    "1. Narrative Significance: Does the frame contribute meaningfully to the "
    "overall story or message of the video?\n"
    "2. Uniqueness and Novelty: Does the frame present unique information or a "
    "perspective not seen in adjacent frames?\n"
    "3. Action and Dynamics: Does the frame capture significant movement, "
    "activity, or change that is central to the video content?\n"
    "Respond with only: score: <number>"
)

# ──────────────────────────────────────────────────────────────────────────────
# Few-shot examples (from the training set of SumMe; populated at runtime)
# These are FIXED for all queries within a fold.
# ──────────────────────────────────────────────────────────────────────────────
EXAMPLE_TEMPLATE = (
    "Please evaluate the importance score of the central frame "
    "#{center} in following {n} frames.\n"
    "{captions}\n"
    "score: {score}"
)

QUERY_TEMPLATE = (
    "Please evaluate the importance score of the central frame "
    "#{center} in following {n} frames.\n"
    "{captions}"
)

CAPTION_LINE = "#{idx} frame's caption: {caption}"


# ──────────────────────────────────────────────────────────────────────────────
# Helper builders
# ──────────────────────────────────────────────────────────────────────────────

def build_caption_block(captions: list[str]) -> str:
    """Turn a list of captions into numbered lines."""
    return "\n".join(
        CAPTION_LINE.format(idx=i + 1, caption=c) for i, c in enumerate(captions)
    )


def build_example(captions: list[str], center_idx: int, score: int) -> str:
    """center_idx is 1-based."""
    return EXAMPLE_TEMPLATE.format(
        center=center_idx,
        n=len(captions),
        captions=build_caption_block(captions),
        score=score,
    )


def build_query(captions: list[str], center_idx: int) -> str:
    """center_idx is 1-based."""
    return QUERY_TEMPLATE.format(
        center=center_idx,
        n=len(captions),
        captions=build_caption_block(captions),
    )


def build_full_prompt(
    examples: list[dict],   # [{"captions": [...], "center": int, "score": int}, ...]
    query_captions: list[str],
    query_center: int,
) -> tuple[str, int, int]:
    """
    Returns (full_prompt_string, query_start_char, query_end_char).
    The Llama-2 chat format is applied here.
    """
    B_INST, E_INST = "[INST]", "[/INST]"
    B_SYS,  E_SYS  = "<<SYS>>\n", "\n<</SYS>>\n\n"

    # ── build example turns ──
    ex_turns = ""
    for ex in examples:
        user_msg = build_example(ex["captions"], ex["center"], ex["score"])
        # Strip off "score: X" from user message; answer is separate
        lines     = user_msg.split("\n")
        user_part = "\n".join(lines[:-1])          # everything before "score: X"
        ans_part  = lines[-1]                       # "score: X"
        ex_turns += f"{user_part} {E_INST} {ans_part} </s><s>{B_INST} "

    # ── build query ──
    query_str = build_query(query_captions, query_center)

    # ── assemble ──
    prompt = (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}"
        f"{ex_turns}"
        f"{query_str} {E_INST}"
    )

    # Locate the query start / end character positions
    # (used to identify which tokens are query tokens)
    prefix_no_query = (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}"
        f"{ex_turns}"
    )
    query_start_char = len(prefix_no_query)
    query_end_char   = query_start_char + len(query_str)

    return prompt, query_start_char, query_end_char

"""
All prompt templates exactly as described in the paper (Figure 3 / Appendix B).
"""

SYSTEM_INSTRUCTION = (
    "You are an intelligent chatbot designed to critically assess the importance "
    "of a central frame within a specific context. "
    "Assign an importance score to the central frame on a scale from 1 to 10, "
    "where 1 represents the least important and 10 represents the most important. "
    "Evaluate the frame using the following criteria:\n"
    "1. Narrative Significance: Does the frame contribute meaningfully to the "
    "overall story or message of the video?\n"
    "2. Uniqueness and Novelty: Does the frame present unique information or a "
    "perspective not seen in adjacent frames?\n"
    "3. Action and Dynamics: Does the frame capture significant movement, "
    "activity, or change that is central to the video content?\n"
    "Respond with only: score: <number>"
)

EXAMPLE_TEMPLATE = (
    "Please evaluate the importance score of the central frame "
    "#{center} in following {n} frames.\n"
    "{captions}\n"
    "score: {score}"
)

QUERY_TEMPLATE = (
    "Please evaluate the importance score of the central frame "
    "#{center} in following {n} frames.\n"
    "{captions}"
)

CAPTION_LINE = "#{idx} frame's caption: {caption}"

B_INST = "[INST]"
E_INST = "[/INST]"
B_SYS  = "<<SYS>>\n"
E_SYS  = "\n<</SYS>>\n\n"


def build_caption_block(captions: list) -> str:
    return "\n".join(
        CAPTION_LINE.format(idx=i + 1, caption=c)
        for i, c in enumerate(captions)
    )


def build_example(captions: list, center_idx: int, score: int) -> str:
    return EXAMPLE_TEMPLATE.format(
        center   = center_idx,
        n        = len(captions),
        captions = build_caption_block(captions),
        score    = score,
    )


def build_query(captions: list, center_idx: int) -> str:
    return QUERY_TEMPLATE.format(
        center   = center_idx,
        n        = len(captions),
        captions = build_caption_block(captions),
    )


def build_prefix_text(examples: list) -> str:
    """
    Build the FIXED prefix: system instruction + 3 in-context examples.
    Cached as KV once per video in extract_embeddings.py.
    """
    ex_turns = ""
    for ex in examples:
        user_part = build_query(ex["captions"], ex["center"])
        ans_part  = f"score: {ex['score']}"
        ex_turns += f"{user_part} {E_INST} {ans_part} </s><s>{B_INST} "

    return (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}"
        f"{ex_turns}"
    )


def build_query_text(captions: list, center_idx: int) -> str:
    """
    Build the per-frame query string (without BOS — prefix already has it).
    """
    return build_query(captions, center_idx) + f" {E_INST}"


def build_full_prompt(examples: list, query_captions: list, query_center: int):
    """
    Returns (full_prompt_string, query_start_char, query_end_char).
    """
    ex_turns = ""
    for ex in examples:
        user_msg  = build_example(ex["captions"], ex["center"], ex["score"])
        lines     = user_msg.split("\n")
        user_part = "\n".join(lines[:-1])
        ans_part  = lines[-1]
        ex_turns += f"{user_part} {E_INST} {ans_part} </s><s>{B_INST} "

    query_str = build_query(query_captions, query_center)
    prompt    = (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}"
        f"{ex_turns}"
        f"{query_str} {E_INST}"
    )
    prefix_no_query  = (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}{ex_turns}"
    )
    query_start_char = len(prefix_no_query)
    query_end_char   = query_start_char + len(query_str)
    return prompt, query_start_char, query_end_char