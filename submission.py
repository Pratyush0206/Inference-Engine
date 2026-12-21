from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


from engine.forward import GraphForward, LeanForward, SegmentedForward
from engine.optimized import ABLATION, OPTIMIZED, EngineConfig, OptimizedEngine


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Return a fresh engine. Only weights and recorded graphs outlive it."""
    return build_engine(context, {"optimized": OPTIMIZED, "ablation": ABLATION}[variant])


def build_engine(context: Context, config: EngineConfig) -> OptimizedEngine:
    return OptimizedEngine(_forward(context.target, config.graphs), context.max_active, config)


_forwards: dict = {}


def _forward(target, graphs: str):
    """Build each forward once per process; recording full graphs takes about 30 s."""
    if _forwards.get("target") is not target:
        _forwards.clear()
        _forwards.update(target=target, none=LeanForward(target))
    if graphs not in _forwards:
        kind = {"full": GraphForward, "segmented": SegmentedForward}[graphs]
        _forwards[graphs] = kind(_forwards["none"])
        _forwards[graphs].prepare_all()
    return _forwards[graphs]
