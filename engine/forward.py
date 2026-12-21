"""Low-overhead target forwards with the reference model's exact shapes.

On the T4, about 34 of 36 ms per reference decode is spent launching GPU work
from Python. LeanForward issues the same tensor operations without the module,
mask and cache layers around them. GraphForward records those operations once
per exact shape and replays them with a single launch. Neither pads or batches,
because the probe showed that changing shapes flips near-tied tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.executor import CHUNK_TOKENS

MAX_PROMPT = 768
MAX_CACHED = MAX_PROMPT + 64  # longest prompt plus longest output
RESERVE_MIB = 1200  # left free for request caches and working memory


def repeat_heads(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """Repeat key/value heads as the reference does for masked attention."""
    batch, heads, length, dim = x.shape
    x = x[:, :, None].expand(batch, heads, repeats, length, dim)
    return x.reshape(batch, heads * repeats, length, dim)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class LeanForward:
    """Qwen2 forward for one request, mirroring Transformers operation by operation."""

    def __init__(self, target, max_cached: int = MAX_CACHED):
        config, model = target.config, target.model
        self.device = target.lm_head.weight.device
        self.dtype = target.lm_head.weight.dtype
        self.max_cached = max_cached
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.repeats = config.num_attention_heads // config.num_key_value_heads
        self.scale = self.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.embedding = model.embed_tokens.weight
        self.final_norm = model.norm.weight
        self.lm_head = target.lm_head.weight
        self.layers = [
            (
                layer.input_layernorm.weight,
                layer.self_attn.q_proj.weight,
                layer.self_attn.q_proj.bias,
                layer.self_attn.k_proj.weight,
                layer.self_attn.k_proj.bias,
                layer.self_attn.v_proj.weight,
                layer.self_attn.v_proj.bias,
                layer.self_attn.o_proj.weight,
                layer.post_attention_layernorm.weight,
                layer.mlp.gate_proj.weight,
                layer.mlp.up_proj.weight,
                layer.mlp.down_proj.weight,
            )
            for layer in model.layers
        ]
        with torch.inference_mode():
            positions = torch.arange(max_cached, device=self.device)[None]
            cos, sin = model.rotary_emb(self.embedding[:1], positions)
            self.cos, self.sin = cos[:, None], sin[:, None]  # broadcast over heads
            # The reference concatenates onto this empty tensor for the first chunk.
            self.empty = torch.tensor([], dtype=self.dtype, device=self.device)

    def new_cache(self) -> torch.Tensor:
        """One request's cache: [layer, key/value, head, position, head_dim]."""
        shape = (len(self.layers), 2, self.kv_heads, self.max_cached, self.head_dim)
        return torch.empty(shape, dtype=self.dtype, device=self.device)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return weight * x.to(self.dtype)

    def compute(self, ids: torch.Tensor, cache: torch.Tensor, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Process ids of shape [1, n] after `start` cached tokens.

        Returns last-position logits and the new cache rows, without storing them.
        """
        count = ids.shape[1]
        end = start + count
        cos, sin = self.cos[:, :, start:end], self.sin[:, :, start:end]

        # The reference omits the mask, and lets SDPA repeat the heads, except
        # when several tokens follow an existing cache.
        mask = None
        if count > 1 and start > 0:
            queries = torch.arange(start, end, device=self.device)
            keys = torch.arange(end, device=self.device)
            mask = (keys[None] <= queries[:, None])[None, None]
        causal = count > 1 and mask is None

        x = F.embedding(ids, self.embedding)
        rows = []
        for index, layer in enumerate(self.layers):
            norm1, q_w, q_b, k_w, k_b, v_w, v_b, o_w, norm2, gate, up, down = layer
            h = self._norm(x, norm1)
            shape = (1, count, -1, self.head_dim)
            q = F.linear(h, q_w, q_b).view(shape).transpose(1, 2)
            k = F.linear(h, k_w, k_b).view(shape).transpose(1, 2)
            v = F.linear(h, v_w, v_b).view(shape).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            rows += (k, v)

            past = cache[index, :, :, :start]
            k = torch.cat([past[0][None] if start else self.empty, k], dim=-2)
            v = torch.cat([past[1][None] if start else self.empty, v], dim=-2)
            if mask is not None and self.repeats > 1:
                k, v = repeat_heads(k, self.repeats), repeat_heads(v, self.repeats)
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=causal,
                scale=self.scale,
                enable_gqa=mask is None and self.repeats > 1,
            )
            attended = attended.transpose(1, 2).contiguous().reshape(1, count, -1)
            x = x + F.linear(attended, o_w)

            h = self._norm(x, norm2)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)

        logits = F.linear(self._norm(x, self.final_norm)[:, -1:], self.lm_head)[0, -1]
        new_rows = torch.cat(rows).view(len(self.layers), 2, self.kv_heads, count, self.head_dim)
        return logits, new_rows

    def run(self, token_ids: list[int], cache: torch.Tensor, start: int) -> torch.Tensor:
        """Process tokens, store their cache rows and return last-position logits."""
        with torch.inference_mode():
            ids = torch.tensor([token_ids], device=self.device)
            logits, rows = self.compute(ids, cache, start)
            cache[:, :, :, start : start + len(token_ids)] = rows
        return logits


class GraphForward:
    """Replays CUDA graphs recorded per exact (cached length, token count).

    A graph always uses the memory it was recorded with, so each request's cache
    is copied into one shared staging buffer before a replay and the new rows
    are copied back afterwards.
    """

    def __init__(self, lean: LeanForward):
        self.lean = lean
        self.graphs = {}
        self.inputs: dict[int, torch.Tensor] = {}
        self.rows: dict[int, torch.Tensor] = {}
        self.pool = None
        with torch.inference_mode():
            self.stage = lean.new_cache()
            self.logits = torch.empty(
                lean.lm_head.shape[0], dtype=lean.dtype, device=lean.device
            )

    def _record(self, body):
        """Record body's GPU work. Graphs share memory, as only one runs at a time."""
        # torch.cuda.graph() also collects garbage on every use, which is too slow
        # for hundreds of graphs, so the capture calls are made directly.
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
            self.stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            graph.capture_begin(pool=self.pool)
            try:
                body()
            finally:
                graph.capture_end()
        return graph

    def prepare(self, start: int, count: int) -> None:
        """Record the forward for `count` tokens after `start` cached tokens."""
        if (start, count) in self.graphs:
            return
        lean = self.lean
        with torch.inference_mode():
            if count not in self.inputs:
                self.inputs[count] = torch.zeros((1, count), dtype=torch.long, device=lean.device)
                shape = (len(lean.layers), 2, lean.kv_heads, count, lean.head_dim)
                self.rows[count] = torch.empty(shape, dtype=lean.dtype, device=lean.device)
            ids, rows = self.inputs[count], self.rows[count]

            def body():
                logits, new_rows = lean.compute(ids, self.stage, start)
                self.logits.copy_(logits)
                rows.copy_(new_rows)

            self.graphs[start, count] = self._record(body)

    def prepare_all(self) -> None:
        """Record full prefill chunks and every decode length, while memory lasts.

        Decode lengths are recorded in an evenly spread order, so if memory runs
        short every request still finds graphs for most of its steps.
        """
        warm = self.lean.new_cache()
        for start, count in ((0, CHUNK_TOKENS), (CHUNK_TOKENS, CHUNK_TOKENS), (256, 1)):
            self.lean.run([0] * count, warm, start)  # load kernels before recording
        shapes = [(start, CHUNK_TOKENS) for start in range(0, MAX_PROMPT, CHUNK_TOKENS)]
        stride = 8
        for offset in range(stride):
            shapes += [(cached, 1) for cached in range(offset or stride, self.lean.max_cached, stride)]
        for shape in shapes:
            if self._free_mib() < RESERVE_MIB:
                break
            self.prepare(*shape)

    @staticmethod
    def _free_mib() -> float:
        return torch.cuda.mem_get_info()[0] / 2**20

    def new_cache(self) -> torch.Tensor:
        return self.lean.new_cache()

    def run(self, token_ids: list[int], cache: torch.Tensor, start: int) -> torch.Tensor:
        """Same contract as LeanForward.run, which handles shapes with no graph.

        Logits from a graph are overwritten by the next replay.
        """
        count = len(token_ids)
        graph = self.graphs.get((start, count))
        if graph is None:
            return self.lean.run(token_ids, cache, start)
        with torch.inference_mode():
            if count == 1:
                self.inputs[1].fill_(token_ids[0])
            else:
                self.inputs[count].copy_(torch.tensor([token_ids]))
            if start:
                self.stage[:, :, :, :start].copy_(cache[:, :, :, :start])
            graph.replay()
            cache[:, :, :, start : start + count] = self.rows[count]
        return self.logits
