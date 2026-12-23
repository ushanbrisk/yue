"""Head + frozen stock NAR as a differentiable flow teacher.

The AR backbone is frozen and the prefix never depends on the head, so the
prefix K/V is computed once per step under `no_grad` and only the codec tail
(`T` codec rows + one `MUSIC_END` row) runs with autograd.  That is
mathematically identical to the community `flow_loss` (joint.py:262-298) and to
`yue2.nar.CachedNAR`, at roughly half the FLOPs — see `flow_loss_naive` for the
reference path the selftest compares against.

`no_grad`, never `inference_mode`: inference tensors cannot enter the tail's
autograd graph.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import attention as nar_attention
from yue2.protocol import CODEC_OFFSET, MUSIC_END
from yue2.tokenization_yue2 import YuE2TextTokenizer

from .common import D, H, L, MERT_DIM, NBR_COS, NBR_IDX, VOCAB, WIN, load_ckpt, snapshot


def load_model(dev: str = "cuda", dtype=torch.bfloat16, offload_lm_head: bool = True):
    """Official YuE2 weights, frozen, bf16 (vae2llm/llm2vae stay bf16 as in CachedNAR)."""
    snap = snapshot("YuE2-3B")
    model = YuE2ForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=dtype, low_cpu_mem_usage=True
    ).eval().to(dev)
    model.requires_grad_(False)
    if offload_lm_head:  # never used on this path; 0.75 GB of the 24 GB budget
        model.lm_head.to("cpu")
    tok = YuE2TextTokenizer(snap + "/qwen.tiktoken")
    return model, tok


class Tok(nn.Module):
    """Community tokenizer head (joint.py:140-153), geometry from common.py."""

    def __init__(self, din):
        super().__init__()
        self.inp = nn.Linear(din, D)
        self.pos = nn.Parameter(torch.zeros(1, WIN, D))
        layer = nn.TransformerEncoderLayer(
            D, H, 4 * D, dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, L)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)

    def forward(self, x):
        return self.head(self.norm(self.enc(self.inp(x) + self.pos[:, :x.shape[1]])))


def load_head(path: str, dev: str = "cuda") -> Tok:
    head = Tok(MERT_DIM).to(dev)
    head.load_state_dict(load_ckpt(path, dev)["model"])
    return head


def save_head(head: Tok, path: str, cfg: dict) -> None:
    torch.save({"model": {k: v.detach().cpu() for k, v in head.state_dict().items()}, "cfg": cfg}, path)


class Neighbors:
    """`sem_nbr_idx/cos.npy`: the 16 nearest LM-embedding neighbours of every code."""

    def __init__(self, dev: str = "cuda", tau: float = 0.05, idx: str = NBR_IDX, cos: str = NBR_COS):
        self.idx = torch.tensor(np.load(idx).astype(np.int64), device=dev)
        self.w = torch.softmax(torch.tensor(np.load(cos), device=dev) / tau, dim=1)


def soft_ce(lg: torch.Tensor, y: torch.Tensor, nb: Neighbors, alpha: float = 0.25) -> torch.Tensor:
    """Minted soft cross-entropy (joint.py:237-245): 25% of the mass on the neighbours."""
    m = y != -100
    lg = lg[m].float()
    y = y[m]
    logp = F.log_softmax(lg, -1)
    return (
        (1 - alpha) * (-logp.gather(1, y[:, None])[:, 0])
        + alpha * (-(logp.gather(1, nb.idx[y]) * nb.w[y]).sum(1))
    ).mean()


def st_embed(logits: torch.Tensor, ecodec: torch.Tensor):
    """Straight-through argmax -> codec embedding (joint.py:301-305)."""
    p = torch.softmax(logits.float(), -1)
    idx = p.argmax(-1)
    hard = F.one_hot(idx, VOCAB).float()
    return ((hard + (p - p.detach())).to(ecodec.dtype)) @ ecodec, idx


# ── AR prefix (no grad) + codec tail (grad) ─────────────────────────────────

def prefix_kv(model, prefix_ids: torch.Tensor):
    """Causal AR prefill of the prefix only; per layer (K,V) [P, kv_heads, head_dim].

    RoPE positions 0..P-1.  The last layer's output is not needed — only its K/V.
    """
    bb = model.model
    dev = prefix_ids.device
    P = prefix_ids.shape[-1]
    with torch.no_grad():
        x = bb.embed_tokens(prefix_ids[None])
        cos, sin = bb.rotary_emb(torch.arange(P, device=dev)[None])
        out = []
        last = len(bb.layers) - 1
        for i, layer in enumerate(bb.layers):
            q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
            out.append((k[0], v[0]))
            if i == last:
                break
            h = nar_attention(q[0], k[0], v[0], causal=True)
            x = x + layer.self_attn.o_proj(h.flatten(1)[None])
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    return out


def ar_tail_attention(q, k, v, n_prefix):
    """Causal attention where tail queries [Lq, H, D] also see a frozen prefix.

    `yue2.nar.attention(causal=True)` needs len(q) == len(k), so the tail gets an
    explicit bottom-right mask: row i (absolute position n_prefix+i) sees keys <= n_prefix+i.
    """
    Lq = q.shape[0]
    keep = (torch.arange(n_prefix + Lq, device=q.device)[None, :]
            <= torch.arange(Lq, device=q.device)[:, None] + n_prefix)
    o = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        attn_mask=keep[None, None], enable_gqa=q.shape[1] != k.shape[1],
    )
    return o[0].transpose(0, 1)


def tail_ar(model, codec_emb: torch.Tensor, pkv):
    """AR over the codec tail; returns the per-layer (K,V) over prefix+tail.

    `codec_emb` [T, 2048] (straight-through, differentiable).  RoPE positions P..P+T.
    """
    bb = model.model
    dev = codec_emb.device
    end = bb.embed_tokens(torch.tensor([MUSIC_END], device=dev))
    x = torch.cat((codec_emb.to(end.dtype), end), 0)[None]
    Tt = x.shape[1]
    P = pkv[0][0].shape[0]
    cos, sin = bb.rotary_emb(torch.arange(P, P + Tt, device=dev)[None])
    cache = []
    for layer, (pk, pv) in zip(bb.layers, pkv):
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        kk, vv = torch.cat((pk, k[0])), torch.cat((pv, v[0]))
        h = ar_tail_attention(q[0], kk, vv, P)
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        cache.append((kk, vv))
    return cache


def nar_velocity(model, cache, xt: torch.Tensor, t: float):
    """NAR velocity for a cached AR sequence. `xt` [T, 64] fp32, `t` in (0, 1).

    Matches `CachedNAR.velocity` / joint.py:279-298: NAR rows sit at RoPE
    Lq..Lq+N-1, the latent position embedding stays chunk-local 0..N-1.
    """
    bb = model.model
    dev = xt.device
    N = xt.shape[0] + 2
    Lq = cache[0][0].shape[0]
    ncos, nsin = bb.rotary_emb(torch.arange(Lq, Lq + N, device=dev)[None])
    pe = model.latent_pos_embed(torch.arange(N, device=dev).clamp(max=model.config.max_latent_frames - 1))[None]
    sh = model._shift_t_value(float(np.clip(np.log(t / (1 - t)), -20, 20)), dev, model.vae2llm.weight.dtype)
    h = model.vae2llm(F.pad(xt, (0, 0, 1, 1))[None].to(model.vae2llm.weight.dtype))
    h = h + model.time_embedder(sh.expand(N))[None] + pe
    for layer, (ak, av) in zip(bb.layers, cache):
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(h), ncos, nsin)
        a = nar_attention(q[0], torch.cat((ak, k[0])), torch.cat((av, v[0])))
        h = h + layer.nar_self_attn.o_proj(a.flatten(1)[None])
        h = h + layer.nar_mlp(layer.nar_pre_mlp_layernorm(h))
    return model.llm2vae(bb.norm(h))[0, 1:-1]


def flow_loss(model, prefix_ids: torch.Tensor, codec_emb: torch.Tensor,
              x1: torch.Tensor, t: float, noise: torch.Tensor) -> torch.Tensor:
    """Flow-matching MSE against the true latent: xt = t*noise + (1-t)*x1, target = noise - x1."""
    cache = tail_ar(model, codec_emb, prefix_kv(model, prefix_ids))
    v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t)
    return F.mse_loss(v.float(), noise - x1)


def flow_loss_naive(model, prefix_ids: torch.Tensor, codec_emb: torch.Tensor,
                    x1: torch.Tensor, t: float, noise: torch.Tensor) -> torch.Tensor:
    """Reference: one causal AR pass over prefix+codec+MUSIC_END (joint.py:262-298). Selftest only."""
    bb = model.model
    dev = prefix_ids.device
    pre = bb.embed_tokens(prefix_ids[None])[0]
    end = bb.embed_tokens(torch.tensor([MUSIC_END], device=dev))
    x = torch.cat((pre, codec_emb.to(pre.dtype), end), 0)[None]
    Lq = x.shape[1]
    cos, sin = bb.rotary_emb(torch.arange(Lq, device=dev)[None])
    cache = []
    for layer in bb.layers:
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        cache.append((k[0], v[0]))
        h = nar_attention(q[0], k[0], v[0], causal=True)
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t)
    return F.mse_loss(v.float(), noise - x1)


@torch.no_grad()
def predict(head: Tok, x: np.ndarray, dev: str = "cuda", win: int = WIN) -> np.ndarray:
    """Whole-track argmax tokens, 50% overlap, WIN//4 trimmed at the seams (joint.py:431-448)."""
    T = len(x)
    out = np.zeros(T, dtype=np.int64)
    starts = list(range(0, max(1, T - win + 1), win // 2))
    if starts[-1] + win < T:
        starts.append(max(0, T - win))
    for s0 in starts:
        xw = x[s0:s0 + win]
        n = len(xw)
        if n < win:
            xw = np.pad(xw, ((0, win - n), (0, 0)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = head(torch.tensor(xw[None], device=dev))[0, :n].float().argmax(-1).cpu().numpy()
        lo = s0 + (0 if s0 == 0 else win // 4)
        hi = s0 + n - (0 if s0 + n >= T else win // 4)
        out[lo:hi] = pred[lo - s0:hi - s0]
    return out
