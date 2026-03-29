"""Teacher-forcing forward pass for attention extraction.

Runs a single forward pass with known prompt+response to extract attention
matrices, then computes attention and Laplacian diagonals using lapeigvals
existing functions.
"""

import logging

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from hallucinations.features.attention_weights import (
    attention_diagonal,
    laplacian_diagonal_from_attn,
)

logger = logging.getLogger(__name__)


def tokenize_prompt_response(
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    response_text: str,
    max_length: int | None = None,
) -> tuple[Tensor, int] | None:
    """Tokenize prompt and response into a single input sequence.

    Uses the model's chat template for the prompt portion, then appends
    raw response tokens.

    Args:
        tokenizer: The model's tokenizer.
        prompt_text: The source prompt text.
        response_text: The model-generated response text.
        max_length: Maximum total token length (truncate from end if exceeded).

    Returns:
        (input_ids [1, seq_len], prompt_length) or None if response is too short.
    """
    # Encode prompt with chat template
    messages = [{"role": "user", "content": prompt_text}]
    try:
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
    except Exception:
        # Fallback: encode without chat template
        prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True).input_ids

    prompt_length = prompt_ids.shape[1]

    # Encode response (no special tokens — as if the model generated it)
    response_ids = tokenizer(
        response_text, return_tensors="pt", add_special_tokens=False
    ).input_ids

    if response_ids.shape[1] < 2:
        return None  # Response too short for meaningful features

    # Concatenate
    input_ids = torch.cat([prompt_ids, response_ids], dim=1)

    # Truncate if needed
    if max_length is not None and input_ids.shape[1] > max_length:
        input_ids = input_ids[:, :max_length]
        # If truncation removes all response tokens, skip
        if input_ids.shape[1] <= prompt_length + 1:
            return None

    return input_ids, prompt_length


@torch.inference_mode()
def extract_attention_diags(
    model: PreTrainedModel,
    input_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run teacher-forcing forward pass and extract attention/Laplacian diagonals.

    Args:
        model: The loaded LLM (must use attn_implementation="eager").
        input_ids: Token IDs [1, seq_len], already on the correct device.

    Returns:
        (attn_diag, laplacian_diag):
            attn_diag shape: [num_layers, num_heads, seq_len]
            laplacian_diag shape: [num_layers, num_heads, seq_len]
    """
    output = model(input_ids, output_attentions=True, use_cache=False)

    # output.attentions: tuple of num_layers tensors, each [batch=1, heads, seq, seq]
    item_attn: list[Tensor] = [layer_attn.squeeze(0) for layer_attn in output.attentions]

    # Compute diagonals using lapeigvals functions
    attn_diag = attention_diagonal(item_attn)
    laplacian_diag = laplacian_diagonal_from_attn(item_attn, vertical_edges=False)

    # Free attention tensors
    del output, item_attn
    torch.cuda.empty_cache()

    return attn_diag, laplacian_diag