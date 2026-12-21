"""Runs target-model forwards with the same shapes as the reference oracle.

The oracle processes one request per forward, prefills in 128-token chunks and
decodes one token at a time. FP16 results can depend on tensor shape, so these
two methods are the bit-exact baseline that faster paths are compared against.
"""

from __future__ import annotations

import torch
from transformers import DynamicCache

from engine.state import RequestState

CHUNK_TOKENS = 128


def lowest_argmax(logits: torch.Tensor) -> int:
    """Index of the largest logit; the lowest index wins a tie.

    torch.argmax does not promise which tied index it returns, so ties are
    resolved explicitly.
    """
    size = logits.shape[-1]
    indices = torch.arange(size, device=logits.device)
    token = int(torch.where(logits == logits.max(), indices, size).min())
    if token == size:
        raise FloatingPointError("Logits contain NaN; no valid argmax.")
    return token


class Executor:
    def __init__(self, target, device: str):
        self.target = target
        self.device = device

    def _forward(self, state: RequestState, token_ids: list[int]) -> torch.Tensor:
        """Append token_ids to the request's cache; return last-position logits."""
        if state.cache is None:
            state.cache = DynamicCache()
        with torch.inference_mode():
            output = self.target(
                input_ids=torch.tensor([token_ids], device=self.device),
                past_key_values=state.cache,
                use_cache=True,
                logits_to_keep=1,
            )
        return output.logits[0, -1]

    def prefill_chunk(self, state: RequestState) -> torch.Tensor | None:
        """Process the next prompt chunk; return logits only for the final one."""
        chunk = state.prompt_ids[state.prefilled : state.prefilled + CHUNK_TOKENS]
        logits = self._forward(state, chunk)
        state.prefilled += len(chunk)
        return None if state.in_prefill else logits

    def decode(self, state: RequestState) -> torch.Tensor:
        """Feed the last committed token; return logits for the next one."""
        return self._forward(state, [state.committed[-1]])
