"""Per-request state owned by an engine."""

from __future__ import annotations

from dataclasses import dataclass, field

from transformers import DynamicCache


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int
    prefilled: int = 0  # prompt tokens already in the KV cache
    committed: list[int] = field(default_factory=list)
    cache: DynamicCache = field(default_factory=DynamicCache)

    @classmethod
    def from_request(cls, request: dict) -> RequestState:
        return cls(
            request_id=request["request_id"],
            arrival_ms=request["arrival_ms"],
            prompt_ids=list(request["prompt_ids"]),
            output_tokens=request["output_tokens"],
        )

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < len(self.prompt_ids)

    @property
    def done(self) -> bool:
        return len(self.committed) >= self.output_tokens

    @property
    def decoding(self) -> bool:
        return not self.in_prefill and not self.done
