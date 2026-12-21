"""Reuses cached prompt chunks between requests of one replay."""

from __future__ import annotations

from array import array
from dataclasses import dataclass

import torch

from engine.executor import CHUNK_TOKENS


@dataclass
class Entry:
    cache: torch.Tensor  # the cache of the request that computed this prefix
    first_token: int | None = None  # set if some prompt ended exactly here


class PrefixCache:
    """Maps prompt prefixes, cut at the oracle's chunk boundaries, to cached state.

    A prefix is reused only if all its tokens match and it was processed in the
    same chunks, so the copied state is bit-identical to recomputing it.
    """

    def __init__(self):
        self.entries: dict[bytes, Entry] = {}

    @staticmethod
    def boundaries(length: int) -> list[int]:
        """Where chunks end for a prompt: every 128 tokens, then its full length."""
        return [*range(CHUNK_TOKENS, length, CHUNK_TOKENS), length]

    @staticmethod
    def key(prompt_ids: list[int], length: int) -> bytes:
        return array("q", prompt_ids[:length]).tobytes()

    def store(self, state) -> None:
        """Register the prefix a request has just finished processing."""
        self.entries.setdefault(self.key(state.prompt_ids, state.prefilled), Entry(state.cache))

    def store_first_token(self, state, token: int) -> None:
        self.entries[self.key(state.prompt_ids, state.prefilled)].first_token = token

    def longest_match(self, state) -> tuple[int, Entry] | None:
        """Longest reusable prefix beyond what the request already has.

        A full-prompt match also needs the first token, as there would be no
        forward left to produce it.
        """
        total = len(state.prompt_ids)
        for length in reversed(self.boundaries(total)):
            if length <= state.prefilled:
                return None
            entry = self.entries.get(self.key(state.prompt_ids, length))
            if entry and (length < total or entry.first_token is not None):
                return length, entry
        return None
