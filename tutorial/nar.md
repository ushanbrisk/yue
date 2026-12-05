# YuE2 声学流匹配推理引擎（`nar.py`）：把 latent 从噪声里"流"出来

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/nar.py`（全文 262 行）
> 前置阅读：[`tutorial/synthesize.md`](./synthesize.md)（Stage 3 的整体流程）、[`tutorial/modeling_yue2.md`](./modeling_yue2.md)（模型结构）、[`tutorial/cross_attention.md`](./cross_attention.md)（条件注入的原理）
> 读者假设：知道 flow matching 的大致思路（从噪声 ODE 积分到数据），但不清楚这个仓库怎么把它做成"能跑在 24 GB 卡上"的工程
> 本文所有数值结论均在本机 `conda env yue2` 实测验证

---

## 目录

- [0. 这篇要回答什么](#0-这篇要回答什么)
- [1. 一句话定位](#1-一句话定位)
- [2. ★ 文件头 docstring 的四条"不变量"](#2--文件头-docstring-的四条不变量)
- [3. 全景地图](#3-全景地图)
- [4. ★★ `song_chunks`：噪声必须一次性抽完](#4--song_chunks噪声必须一次性抽完)
- [5. ★★★ `attention()`：手写 SDPA 的四个理由](#5--attention手写-sdpa-的四个理由)
- [6. ★★★ `CachedNAR`：prefill → cache → cat](#6--cachednarprefill--cache--cat)
- [7. `velocity`：一次前向的六步](#7-velocity一次前向的六步)
- [8. ★★ `solve`：32 步中点法](#8--solve32-步中点法)
- [9. ★★★ 内存工程：三处关键设计](#9--内存工程三处关键设计)
- [10. `synthesize`：编排、取消与进度](#10-synthesize编排取消与进度)
- [11. 排查手册](#11-排查手册)
- [12. 速查表](#12-速查表)

---

## 0. 这篇要回答什么

`nar.py` 是 Stage 3 的全部实现。它做的事情听起来很简单：

> 拿一段噪声，用一个神经网络反复迭代 32 步，让它变成声学 latent。

但真正读过之后会发现，**这个文件 90% 的代码在处理"怎么在有限显存里做完这件事"**：

| 挑战 | 解法 | 位置 |
|---|---|---|
| 一首歌有 4500 帧，一次算不下 | 切成 chunk，逐块求解 | `song_chunks` / `synthesize` |
| 每个 chunk 的条件前缀很长，每步都重算太慢 | **AR 前缀只 prefill 一次**，K/V 缓存复用 | `CachedNAR._prefill` |
| attention 的中间张量太大 | **query 分块**，只切 query 不切 key | `attention()` |
| AR 专家在 NAR 阶段用不到，却占着 4 GB 显存 | **临时搬到 CPU** | `_offload_ar` |
| 显存峰值在"恢复权重"那一刻爆掉 | **先释放 cache 再恢复权重** | `synthesize` 的 `finally` 顺序 |
| 切块会不会改变噪声实现？ | **整首歌抽一次噪声**，块只是视图 | `song_chunks` |

**这些设计有一条统一的哲学**：

> **可以改变"临时存储"，绝不能改变"可见的计算结果"。**

文件头 docstring 把它写成了四个词："**the reference 32-step midpoint solver, full-song CPU FP32 noise draw, boundary positions, and original context chunks are preserved**"。

本文就是逐条解释这四条不变量是怎么被守住的。

---

## 1. 一句话定位

> **`nar.py` 是 YuE2 的 Stage 3 引擎：它把"AR 前缀 + 语义 codec token"的条件，
> 缓存成 KV，然后在声学 latent 空间里做 32 步中点法 ODE 积分，
> 输出 `[总帧数, 64]` 的 FP32 latent。**

```
   prefix (instruction + tags + lyrics + ABC)     ← AR 阶段（Stage 1/2）的产物
   semantic codec tokens (整首歌)                  ← Stage 2 的产物
                    │
                    ▼
        ┌───────────────────────────┐
        │  song_chunks()            │  切块 + 一次抽噪声
        │  · chunk_ranges()         │  ← protocol.py:141
        │  · noise[a:b] (视图)       │
        └───────────────────────────┘
                    │
        ┌───────────────────────────┐
        │  CachedNAR._prefill()     │  AR 前缀过一遍 AR 专家，存下每层 K/V
        │  （每个 chunk 只做一次）    │
        └───────────────────────────┘
                    │
        ┌───────────────────────────┐
        │  CachedNAR.solve(32)      │  32 步中点法
        │    └─ velocity() × 64     │  每次 = 一次 NAR 前向
        │         · cat(AR的KV, NAR的KV)  ← 条件注入点
        └───────────────────────────┘
                    │
                    ▼
        latent [T_total, 64]  (CPU, FP32)
                    │
                    ▼
        VAE 解码 → 48 kHz 波形
```

**Stage 3 在整条流水线里的位置**（`pipeline.py:285-304`）：

```python
def synthesize(self, semantic, *, cancelled=None):
    from .nar import synthesize
    ...
    model = self._load_model(for_nar=True)
    with self._status("Synthesizing audio", unit="steps") as status:
        report = (lambda completed, total: status.update(completed, total=total)) if self.progress else None
        result = synthesize(model, semantic.plan.prefix, semantic.tokens,
                            semantic.plan.request.seed, steps=self.generation_config.ode_steps,
                            context=self.generation_config.context, offload_ar=self.offload_ar,
                            cancelled=cancelled, on_progress=report)
        return result.detach().float().cpu().numpy()
```

注意 `for_nar=True`——**NAR 阶段可能需要恢复被 FP8 量化的 AR 权重**
（`pipeline.py:294-296`）。

---

## 2. ★ 文件头 docstring 的四条"不变量"

```python
# nar.py:1-6
"""Memory-bounded acoustic flow matching with one AR prefill per original chunk.

Only PyTorch is required. The reference 32-step midpoint solver, full-song CPU
FP32 noise draw, boundary positions, and original context chunks are preserved.
Attention query tiling changes temporary storage, never the visible key set.
"""
```

逐条拆解：

| 不变量 | 含义 | 由谁保证 |
|---|---|---|
| **reference 32-step midpoint solver** | 求解器必须是 32 步中点法，不能改成别的 | `solve()`（§8） |
| **full-song CPU FP32 noise draw** | 噪声必须**整首歌一次抽取**，在 CPU 上，FP32 | `song_chunks()`（§4） |
| **boundary positions** | 块边界上的位置编码不能错位 | `visible_length` / RoPE 位置（§6） |
| **original context chunks** | 不能为了省显存而缩小上下文 | `chunk_ranges()`（`protocol.py:141`） |
| *（补充）* query tiling 只改临时存储，不改可见 key 集合 | `attention()`（§5） |

**"Only PyTorch is required"** 也很重要：
`nar.py` **不 import `transformers`**，只 import `torch` 和本地的 `.protocol`。
所以它可以在任何有 PyTorch 的环境里跑（包括 MPS、CPU-only）。

---

## 3. 全景地图

| 行号 | 组件 | 一句话职责 |
|---|---|---|
| 20-24 | `Chunk` | 一个声学块的数据结构 |
| 27-31 | `_integers` | 严格的整数校验（注意 `bool` 是 `int` 的子类！） |
| 34-48 | `song_chunks` | ★ 一次抽噪声 → 切块 → 构造 AR token 序列 |
| 51-99 | `attention()` | ★★★ 手写 SDPA：query 分块 + 因果对齐 + GQA |
| 102-202 | `CachedNAR` | ★★★ 一个 chunk 的完整求解引擎 |
| 105-127 | `__init__` | 校验、位置编码、触发 prefill |
| 132-149 | `_prefill` | AR 前缀过一遍，缓存每层 K/V |
| 151-167 | `velocity` | 一次 NAR 前向 = 一次速度场求值 |
| 169-198 | `solve` | ★★ 32 步中点法 ODE 积分 |
| 200-202 | `close` | 释放缓存 |
| 205-224 | `_offload_ar` | ★★★ 临时把 AR 专家搬到 CPU |
| 227-261 | `synthesize` | 编排：切块 → 逐块求解 → 拼接 |

**文件只有 262 行**，但密度很高。建议按
`song_chunks` → `attention` → `CachedNAR` → `solve` → `synthesize` 的顺序读。

---

## 4. ★★ `song_chunks`：噪声必须一次性抽完

### 4.1 `Chunk` 数据结构

```python
# nar.py:20-24
@dataclass
class Chunk:
    ar_tokens: list[int]
    noise: torch.Tensor
    nar_cond_end: int = 0
```

| 字段 | 含义 |
|---|---|
| `ar_tokens` | 这个 chunk 的完整 AR 序列（前缀 + 本块 codec + 结束符） |
| `noise` | 这个 chunk 的初始噪声 `[帧数, 64]` |
| `nar_cond_end` | 若 > 0，NAR 只能看到 AR 的前这么多个 token（codec dropout） |

> **`nar_cond_end` 在生产路径里永远是 0**（`song_chunks` 不设置它）。
> 它是**训练/研究用的旋钮**：对应 `modeling_yue2.py:676-680` 的 codec dropout 分支。
> 实测确认：全仓库只有 `tests/test_nar.py` 构造过非零的 `nar_cond_end`。

### 4.2 `_integers`：一个容易忽略的 Python 陷阱

```python
# nar.py:27-31
def _integers(values, name):
    result = list(values)
    if not result or any(isinstance(v, bool) or not isinstance(v, Integral) for v in result):
        raise ValueError(f"{name} must be a nonempty sequence of integer token IDs")
    return [int(v) for v in result]
```

**`isinstance(v, bool)` 写在前面不是冗余。**

Python 里 `bool` 是 `int` 的子类：

```python
isinstance(True, int)          # True  ← 如果只检查 Integral，True 会被放行
isinstance(True, Integral)     # True
```

所以 `prefix=[True]` 会被当成 `[1]` 悄悄接受。
**显式排除 `bool` 是一个真实的 bug 防线**——`True` 悄悄变成 token id 1
会让整首歌的条件前缀错位，而且极难排查。

`Integral`（而不是 `int`）来自 `numbers` 模块，这样 `numpy.int64` 也能通过。✓

### 4.3 ★ 主函数

```python
# nar.py:34-48
def song_chunks(prefix, codec, seed, context=CONTEXT):
    """Draw the complete noise tensor once, then take views at historical cuts."""
    prefix = _integers(prefix, "prefix")
    codec = _integers(codec, "codec")
    if min(prefix) < 0 or min(codec) < 0 or max(codec) >= CODEC_SIZE:
        raise ValueError("Token IDs are outside their allowed vocabulary")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    if isinstance(context, bool) or not isinstance(context, Integral) or not 1 <= context <= CONTEXT:
        raise ValueError(f"context must be an integer in 1..{CONTEXT}")
    ranges = chunk_ranges(len(codec), len(prefix), int(context))
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)
    return [Chunk(prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END], noise[a:b])
            for a, b in ranges]
```

#### ① 切块大小由 `protocol.py` 决定

```python
# protocol.py:141-145
def chunk_ranges(frames, prefix_tokens, context=CONTEXT):
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        raise ValueError("Empty codec or prefix leaves no acoustic context")
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]
```

**注意 `// 2`**：AR 前缀和 NAR 段要共享 `max_position_embeddings = 24576` 的上下文，
所以每块的 codec 帧数只能占一半左右。详细推导见
[`tutorial/chunk.md`](./chunk.md) §5。

#### ② ★ 噪声：整首歌抽一次，然后取视图

```python
generator = torch.Generator(device="cpu").manual_seed(int(seed))
noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)
...
Chunk(..., noise[a:b])
```

**`noise[a:b]` 是视图，不是拷贝。** 实测确认：

```
chunk noise lens: [5, 5, 1]
distinct storages: 1          ← 所有块共享同一块内存
cat == single draw: True      ← 拼起来 == 一次抽的完整张量
global RNG untouched: True    ← 全局 RNG 状态完全没动
```

三个细节都有讲究：

| 细节 | 为什么 |
|---|---|
| **整张一次抽** | 如果每块单独抽，切块方式会改变噪声实现 → 同一首歌在不同 `context` 下结果不同 |
| **`device="cpu"`** | 噪声张量是 FP32 CPU，**不受 GPU 上其他随机操作影响** |
| **显式 `generator`** | 用独立的 RNG 流，**不污染全局 RNG** |

> **这就是 docstring 里 "full-song CPU FP32 noise draw" 这条不变量的全部含义。**
>
> 好处：给定 `(prefix, codec, seed)`，无论 `context` 设成多少，
> 得到的噪声实现是**同一张**。切块只影响"怎么分组求解"，不影响"初始条件"。

`tests/test_nar.py:56-65` 专门验证了这一点。

#### ③ AR token 序列的构造

```python
prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END]
```

实测一个块的完整结构：

```
chunk1 ar_tokens = [2, 3, 151858, 151859, 151860, 151861, 151862, 151852]
                   └─┬─┘ └────────────┬─────────────┘ └───┬───┘
                   prefix      codec + CODEC_OFFSET    MUSIC_END
```

- `CODEC_OFFSET = 151853`（`protocol.py:10`）：把 0~32767 的 codec id 平移到词表的另一段，
  避免和文本 token 冲突；
- `MUSIC_END = 151852`（`protocol.py:9`）：块结束符。

**关键点：每块的 AR 序列都以 `MUSIC_END` 结尾。**
AR 前缀（instruction / lyrics / ABC）+ **本块**的 codec + 结束符，
构成这个 chunk 的全部条件。

---

## 5. ★★★ `attention()`：手写 SDPA 的四个理由

```python
# nar.py:51-99
def attention(q, k, v, *, causal=False, backend="sdpa", query_chunk_size=None):
    """Attend [tokens, heads, dim] tensors without materializing a song mask.

    CPU/MPS bound the number of query rows for a potential math SDPA fallback.
    CUDA normally uses PyTorch's fused SDPA without an external flash package.
    """
```

### 5.1 形状约定：和 `modeling_yue2.py` 不同

```
这里：      [tokens, heads, dim]        （无 batch 维）
modeling_yue2.py： [B, T, heads, dim]
```

因为 NAR 阶段**始终是 batch=1**（一次只解一块），
省掉 batch 维能让代码更直接。

转换在函数开头：

```python
# nar.py:71-73
query = q.transpose(0, 1).unsqueeze(0)    # [tokens,heads,dim] → [1,heads,tokens,dim]
key   = k.transpose(0, 1).unsqueeze(0)
value = v.transpose(0, 1).unsqueeze(0)
```

返回时再转回去：

```python
# nar.py:99
return torch.cat(outputs, dim=-2)[0].transpose(0, 1)   # → [tokens,heads,dim]
```

### 5.2 六道校验

```python
# nar.py:57-69
if backend not in {"sdpa", "math", "flash"}:
    raise ValueError("attention must be sdpa, math, or flash")
if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.shape[-1] != k.shape[-1]:
    raise ValueError("Expected Q/K/V [tokens, heads, dim] with matching K/V")
if min(q.shape) < 1 or min(k.shape) < 1 or q.shape[1] % k.shape[1]:
    raise ValueError("Invalid attention lengths or grouped-query head count")
if causal and len(q) != len(k):
    raise ValueError("Causal prefill requires matching Q/K sequence lengths")
if backend == "flash" and q.device.type != "cuda":
    raise ValueError("Explicit flash SDPA requires a CUDA device")
if query_chunk_size is not None and (isinstance(query_chunk_size, bool) or
                                    not isinstance(query_chunk_size, Integral) or query_chunk_size < 1):
    raise ValueError("query_chunk_size must be a positive integer")
```

三条值得注意：

- **`q.shape[1] % k.shape[1]`**：GQA 的整除性检查（16 % 8 == 0 ✓）。
- **`causal and len(q) != len(k)`**：因果注意力要求 Q/K 等长——
  这正是 §5.4 那个"矩形问题"的**前提条件**。
- **`query_chunk_size` 又一次排除了 `bool`**（和 `_integers` 同一个套路）。

### 5.3 分块大小的选择

```python
# nar.py:70
block = query_chunk_size or (len(q) if q.device.type == "cuda" and backend != "math" else 256)
```

| 情况 | `block` | 理由 |
|---|---|---|
| 显式指定 `query_chunk_size` | 该值 | 用户控制 |
| CUDA + `sdpa`/`flash` | `len(q)`（**不切**） | PyTorch 的融合 SDPA 内部已有分块，不需要外层再切 |
| CPU / MPS / `math` | **256** | 这些后端会真的物化 `[block, keys]` 的分数矩阵，必须限制行数 |

> **注意 "CUDA 上不切" 不是偷懒**：
> PyTorch 的 `scaled_dot_product_attention` 在 CUDA 上会选 flash / mem-efficient 内核，
> 它们**内部就分块**，根本不会物化完整的注意力矩阵。
> 外层再切反而多几次 kernel launch。

### 5.4 ★ 因果 + 分块：右下三角对齐

这是整个函数最 tricky 的部分。

```python
# nar.py:83-98
outputs = []
with context:
    for start in range(0, len(q), block):
        end = min(start + block, len(q))
        used_key = key[..., :end, :] if causal else key
        used_value = value[..., :end, :] if causal else value
        # is_causal on a rectangular Q/K uses an upper-left triangle, so a
        # later query block needs its absolute query positions explicitly.
        mask = None
        if causal and start:
            mask = (torch.arange(end, device=q.device)[None, :] <=
                    torch.arange(start, end, device=q.device)[:, None])
        outputs.append(F.scaled_dot_product_attention(
            query[..., start:end, :], used_key, used_value,
            attn_mask=mask, is_causal=causal and start == 0, enable_gqa=grouped,
        ))
```

#### 问题

假设 Q 有 7 行，K 有 7 行，因果注意力，`block = 3`：

- 第 0 块：query[0:3], key[0:3] → **方阵**，`is_causal=True` 正确 ✓
- 第 1 块：query[3:6], key[0:6] → **矩形**！`is_causal=True` 会用**左上三角**

```
       K0 K1 K2 K3 K4 K5
Q3      ✓  ✓  ✓  ✓  ✓  ✓    ← 错！Q3 应该只能看到 K0..K3
Q4      ·  ✓  ✓  ✓  ✓  ✓    ← 错！
Q5      ·  ·  ✓  ✓  ✓  ✓    ← 错！
```

#### 解法

**① K/V 截断到 `end`**

```python
used_key = key[..., :end, :] if causal else key
```

query 在位置 `i ≤ end−1`，它能看到的 key 最多到 `end−1`。
所以 K/V 只需要前 `end` 个。**省内存**。

**② 后面几块显式给掩码**

```python
mask = (torch.arange(end, device=q.device)[None, :] <=
        torch.arange(start, end, device=q.device)[:, None])
```

形状 `[end, end−start]`：

- 行 = 当前块的 query 的**绝对位置** `start..end−1`
- 列 = key 的**绝对位置** `0..end−1`
- `key_pos <= query_pos` → **右下三角对齐** ✓

```
       K0 K1 K2 K3 K4 K5
Q3      ✓  ✓  ✓  ✓  ·  ·
Q4      ✓  ✓  ✓  ✓  ✓  ·
Q5      ✓  ✓  ✓  ✓  ✓  ✓
```

**③ 第一块仍走 `is_causal=True` 快路径**

```python
is_causal=causal and start == 0
```

第一块的 Q/K 都是 `[0:end]`，方阵，左上三角 == 右下三角。✓

> **这和 `modeling_yue2.py:38` 的 `_causal_mask` 是同一个思想**，
> 只是这里的查询/键都在同一个序列里（自注意力），
> 而 `_causal_mask` 处理的是"缓存 + 新块"的情形。

#### 实测验证

```
non-causal tiled maxdiff: 2.98e-07
causal block=1 maxdiff:   2.38e-07
causal block=2 maxdiff:   2.38e-07
causal block=3 maxdiff:   2.38e-07
causal block=7 maxdiff:   2.38e-07
```

**分块不改变结果**（差异纯属浮点求和顺序）。这正是 docstring 承诺的
"query tiling changes temporary storage, never the visible key set"。

`tests/test_nar.py:38-53` 还验证了**可见的 key 集合**：

```python
assert [row.args[1].shape[-2] for row in call.call_args_list] == ([3, 6, 7] if causal else [11, 11, 11])
```

因果时 key 长度随块增长（3, 6, 7），非因果时始终是全部 11。✓

### 5.5 GQA 与 MPS fallback

```python
# nar.py:74-78
grouped = query.shape[1] != key.shape[1]
if grouped and q.device.type == "mps":
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    grouped = False
```

和 `modeling_yue2.py:22-28` **完全相同的逻辑**（同一个仓库里写了两遍，
因为 `nar.py` 不依赖 `transformers`）。

### 5.6 后端选择

```python
# nar.py:79-82
context = nullcontext()
if backend != "sdpa":
    from torch.nn.attention import SDPBackend, sdpa_kernel
    context = sdpa_kernel(SDPBackend.MATH if backend == "math" else SDPBackend.FLASH_ATTENTION)
```

| `backend` | 含义 |
|---|---|
| `"sdpa"`（默认） | 让 PyTorch 自己选最优内核 |
| `"math"` | 强制朴素实现（**参考基准**，用于数值对拍） |
| `"flash"` | 强制 flash attention（需 CUDA） |

> **`"math"` 是这个仓库的"可审计性"设计**：
> 用 `backend="math"` 跑一遍，和默认的 `"sdpa"` 对比，
> 就能确认 fused 内核没有引入 bug。`tests/test_nar.py:49` 就是这么做的。

---

## 6. ★★★ `CachedNAR`：prefill → cache → cat

这是本文件的核心。**三段式：**

```
_prefill()   每个 chunk 一次   →  缓存 AR 前缀的 K/V
   ↓
velocity()   每个 ODE 步一次   →  cat(AR的KV, NAR的KV) 后做注意力
   ↓
solve()      32 步            →  调用 velocity 64 次
```

### 6.1 `__init__`：校验与位置编码

```python
# nar.py:105-127
def __init__(self, model, chunk: Chunk, attention="sdpa", query_chunk_size=None):
    self.model, self.chunk = model, chunk
    self.backend, self.query_chunk_size = attention, query_chunk_size
    weight = next(model.vae2llm.parameters())
    self.device, self.dtype = weight.device, weight.dtype
```

**设备和 dtype 从模型拿**（用 `vae2llm` 这个 NAR 专有层当"体温计"）。

```python
# nar.py:110-120
if chunk.noise.ndim != 2 or chunk.noise.shape[1] != 64 or len(chunk.noise) < 1:
    raise ValueError("Expected nonempty acoustic noise [frames,64]")
if not torch.isfinite(chunk.noise).all():
    raise ValueError("Acoustic noise contains non-finite values")
self.ar_length, self.nar_length = len(chunk.ar_tokens), len(chunk.noise) + 2
if self.ar_length < 1 or min(chunk.ar_tokens) < 0 or max(chunk.ar_tokens) >= model.config.vocab_size:
    raise ValueError("AR prefix is empty or outside the model vocabulary")
if self.ar_length + self.nar_length > model.config.max_position_embeddings:
    raise ValueError("Original acoustic chunk exceeds the model context")
if chunk.nar_cond_end < 0:
    raise ValueError("nar_cond_end must be nonnegative")
```

#### ★ `nar_length = len(noise) + 2` 的两个额外位置

```
AR 段                                        NAR 段
[prefix | codec | MUSIC_END]        [LATENT_START | 内容帧 × T | LATENT_END]
                                     ↑              ↑                ↑
                                     └──────────────┴────────────────┘
                                     这 2 个哨兵位
```

这和 `modeling_yue2.py:648` 的 `N_nar = nar_indices.shape[0]`（"START + T_lat + END"）**完全对应**。

`ar_length + nar_length > max_position_embeddings` 是硬约束——
AR 和 NAR 共享同一个 24576 的位置空间（`nar.py:122` 把 NAR 的 RoPE 位置接在 AR 之后）。

#### `visible_length`：NAR 能看到多少 AR token

```python
# nar.py:121
self.visible_length = min(chunk.nar_cond_end, self.ar_length) if chunk.nar_cond_end else self.ar_length
```

- `nar_cond_end == 0`（生产路径）：**全部可见**
- `nar_cond_end > 0`（训练/研究）：只能看到前 `nar_cond_end` 个

#### ★ 两套位置编码：RoPE 全局，latent 位置局部

```python
# nar.py:122-125
positions = torch.arange(self.ar_length, self.ar_length + self.nar_length, device=self.device)[None]
self.cos, self.sin = model.model.rotary_emb(positions)
local = torch.arange(self.nar_length, device=self.device).clamp(max=model.config.max_latent_frames - 1)
self.pos_emb = model.latent_pos_embed(local)[None]
```

| 位置编码 | 取值范围 | 语义 |
|---|---|---|
| **RoPE**（`self.cos/self.sin`） | `ar_length .. ar_length+nar_length-1` | **全局**：NAR 帧接在 AR 之后，AR 和 NAR 在同一个位置空间里 |
| **latent 位置**（`self.pos_emb`） | `0 .. nar_length-1` | **局部**：这一帧在**本声学块内**的位置 |

**为什么一个全局一个局部？**

- RoPE 要让 AR 和 NAR 的 K/V 处在同一个旋转坐标系里，
  这样 NAR 的 query 才能正确地"比较"AR 的 key → 必须全局连续。
- 而 `AudioPositionEmbedding` 编码的是**声学块内的相对结构**
  （"这是本块第 5 帧"）→ 从 0 开始。

**这个区分在 `modeling_yue2.py:661` 也是一样的**：
`pos_ids = torch.arange(N_nar)` 从 0 开始，和 RoPE 的 `arange(S)` 全局编号并存。

### 6.2 ★ `_prefill`：AR 前缀只算一次

```python
# nar.py:132-149
@torch.inference_mode()
def _prefill(self):
    backbone = self.model.model
    ids = torch.tensor([self.chunk.ar_tokens], dtype=torch.long, device=self.device)
    positions = torch.arange(self.ar_length, device=self.device)[None]
    cos, sin = backbone.rotary_emb(positions)
    x = backbone.embed_tokens(ids)
    for layer in backbone.layers:
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        # Clone only for restricted visibility; a slice would retain the
        # storage of invisible codec tokens for every layer.
        cached = (k[0, :self.visible_length], v[0, :self.visible_length])
        if self.visible_length != self.ar_length:
            cached = tuple(t.clone() for t in cached)
        self.cache.append(cached)
        h = self._attention(q[0], k[0], v[0], causal=True)
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
```

#### 三个关键点

**① 用的是 AR 专家（`layer.self_attn`），不是 NAR 专家**

```python
q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
```

这决定了缓存下来的 K/V 是**"AR 专家视角"**的条件表示。
`nar.py:163` 里 `torch.cat((ar_k, k[0]))` 拼的就是它们。

> 这一点在 [`tutorial/cross_attention.md`](./cross_attention.md) §3 有专门讨论。

**② ★ `.clone()` 的必要性**

```python
cached = (k[0, :self.visible_length], v[0, :self.visible_length])
if self.visible_length != self.ar_length:
    cached = tuple(t.clone() for t in cached)
```

**`k[0, :visible_length]` 是视图**，它保持着对整个 `k[0]` storage 的引用。
如果 `visible_length < ar_length`（即 `nar_cond_end > 0`），
那么**那些"不可见"的 codec token 的 K/V 也会一直被这块内存占着**——
而且是**每一层都占一份**。

28 层 × 2（K/V）× `ar_length` × 8 头 × 128 维 × 2 字节
= 112 KB × `ar_length` 的额外浪费。

`.clone()` 把 storage 切断，只保留需要的那一段。

> **在生产路径下 `visible_length == ar_length`，所以不会触发 clone。**
> 这个分支是为训练/研究路径准备的。但它体现了作者对"Python 切片语义"的清醒认知。

**③ prefill 跑的是完整的 AR 前向，不是只算 K/V**

```python
h = self._attention(q[0], k[0], v[0], causal=True)
x = x + layer.self_attn.o_proj(h.flatten(1)[None])
x = x + layer.mlp(layer.post_attention_layernorm(x))
```

因为**第 2 层的输入依赖第 1 层的输出**。
只算 K/V 是不够的——必须跑完整个 AR 前向，才能拿到每层正确的 K/V。

**注意 `h.flatten(1)[None]`**：
`h` 是 `[tokens, heads, dim]` → `flatten(1)` → `[tokens, heads*dim]` → `[None]` → `[1, tokens, hidden]`。
而 `o_proj` 的输入维度是 `num_heads * head_dim = 2048`。✓

#### 缓存的形状

```
self.cache[i] = (ar_k, ar_v)
   ar_k: [ar_length, 8, 128]     ← 8 = num_key_value_heads
   ar_v: [ar_length, 8, 128]
```

**只有 KV 头（8 个），不是 Q 头（16 个）**——这是 GQA 的直接结果：
**缓存量只有 MHA 的一半**。

实测：`28 层 × 2 × ar_length × 8 × 128 × 2 字节 = 112 KB × ar_length`

| `ar_length` | 缓存大小 |
|---|---|
| 1000 | 112 MB |
| 2000 | 224 MB |
| 4000 | 448 MB |

---

## 7. `velocity`：一次前向的六步

```python
# nar.py:151-167
@torch.inference_mode()
def velocity(self, state, raw_t):
    model = self.model
    if tuple(state.shape) != tuple(self.chunk.noise.shape):
        raise ValueError("ODE state shape changed")
    x_nar = F.pad(state, (0, 0, 1, 1))
    shifted = model._shift_t_value(raw_t, self.device, self.dtype)
    x = model.vae2llm(x_nar[None])
    x = x + model.time_embedder(shifted.expand(self.nar_length))[None]
    x = x + self.pos_emb
    for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
        k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))
        h = self._attention(q[0], k, v)
        x = x + layer.nar_self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
    return model.llm2vae(model.model.norm(x))[0, 1:-1]
```

### 7.1 逐步拆解

#### ① 形状守卫

```python
if tuple(state.shape) != tuple(self.chunk.noise.shape):
    raise ValueError("ODE state shape changed")
```

ODE 迭代过程中状态张量的形状**必须**保持不变。
这是一道廉价但有效的护栏（形状变了说明上层出了 bug）。

#### ② `F.pad` 加哨兵

```python
x_nar = F.pad(state, (0, 0, 1, 1))
```

`F.pad` 的 pad 顺序是**从最后一个维度往前**：
`(0, 0, 1, 1)` = 最后一维不补，倒数第二维（时间）前后各补 1。

```
[T, 64]  →  [T+2, 64]
            ↑  ↑
          START END （全 0）
```

**和 `modeling_yue2.py:651-652` 完全一致**：

```python
x_nar = torch.zeros(N_nar, x_t.shape[1], device=device, dtype=dtype)
x_nar[1:1 + T_lat] = x_t.to(dtype)
```

两个哨兵位的 latent 是全 0，但它们**仍然会被 `vae2llm` 投影**，
得到非零的 hidden state（因为 `vae2llm` 有 bias）。
这和 `nar_velocity` 的"训练时 START/END 也要被污染"是对称的。✓

#### ③ 时间嵌入

```python
shifted = model._shift_t_value(raw_t, self.device, self.dtype)
x = x + model.time_embedder(shifted.expand(self.nar_length))[None]
```

- `raw_t` 是 **logit 空间**的（§8 会讲）
- `shifted` 是标量，`expand(nar_length)` 广播到所有 NAR 位置
  （**所有帧共享同一个时间步**——这正是 NAR 的定义）

#### ④ 位置嵌入

```python
x = x + self.pos_emb
```

局部位置（§6.1），`[1, nar_length, 2048]` 广播加上去。

#### ⑤ ★ 层循环：条件注入的核心

```python
for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
    q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
    k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))
    h = self._attention(q[0], k, v)
    x = x + layer.nar_self_attn.o_proj(h.flatten(1)[None])
    x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
```

**逐行读懂 `cat` 的语义：**

```
AR 位置 (ar_length 个)          NAR 位置 (nar_length 个)
┌──────────────────────┐       ┌──────────────────────┐
│ k_ar  (AR 专家算的)    │  cat  │ k_nar (NAR 专家算的)  │
│ v_ar                  │  ───► │ v_nar                │
└──────────────────────┘       └──────────────────────┘
              ↓
   h = attention(q_nar, [k_ar; k_nar], [v_ar; v_nar])
              ↓
   NAR 的 query 同时看到「AR 条件」和「其他 NAR 帧」
```

**这是整个 Stage 3 最关键的一行。**

三个必须注意的点：

1. **AR 的 K/V 来自 AR 专家**（`self_attn`），NAR 的来自 NAR 专家（`nar_self_attn`）。
   两套权重，完全独立。

2. **注意力是全连接的（非因果）**：
   ```python
   h = self._attention(q[0], k, v)     # 没有 causal=True
   ```
   NAR 的每一帧都能看到：全部 AR 条件 + 全部 NAR 帧（含自己未来的帧）。
   **这正是 NAR 的定义**——双向依赖。

3. **用的是 NAR 专家的 o_proj 和 nar_mlp**：
   ```python
   x = x + layer.nar_self_attn.o_proj(...)
   x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
   ```
   AR 专家的 o_proj / mlp 在这一步**完全不参与**——
   这正是 §9 的 `offload_ar` 能省下 4 GB 的原因。

> **对照 `modeling_yue2.py:269-272` 的 MoT 合并**：
> ```python
> query = torch.where(mask_4d, q_ar,  q_nar)
> key   = torch.where(mask_4d, k_ar,  k_nar)
> value = torch.where(mask_4d, v_ar,  v_nar)
> ```
> 在联合前向里，AR 位置的 K/V 就是 `k_ar`（AR 专家），
> NAR 位置的 K/V 就是 `k_nar`（NAR 专家），
> 掩码允许 NAR 查询看全部 AR 键值。
> **两边算的是同一个注意力。** ✓
> （实测两者在 `atol=1e-6` 下一致，见 `tests/test_nar.py:79`）

#### ⑥ 输出

```python
return model.llm2vae(model.model.norm(x))[0, 1:-1]
```

- `model.model.norm`：Backbone 末尾的 RMSNorm（`modeling_yue2.py:415`）
- `llm2vae`：`hidden_size → latent_dim(64)` 的线性层
- `[0]`：去掉 batch 维
- `[1:-1]`：**丢掉 START 和 END 两个哨兵位** → `[T, 64]`

---

## 8. ★★ `solve`：32 步中点法

```python
# nar.py:169-198
@torch.inference_mode()
def solve(self, steps=32, cancelled=None, on_progress=None):
    """Solve a chunk, reporting each submitted midpoint step without syncing.

    CUDA work may still be executing when ``on_progress`` runs. The existing
    CPU result transfer completes that work before this method returns.
    Callback exceptions propagate to the caller.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("steps must be a positive integer")
    state = self.chunk.noise.to(device=self.device, dtype=self.dtype)
    dt = 1.0 / steps
    for step in range(steps):
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled during acoustic flow matching")
        t = 1.0 - step * dt
        raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
        first = self.velocity(state, raw)
        mid = state - first * (dt / 2)
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled during acoustic flow matching")
        raw_mid = torch.logit(torch.tensor(t - dt / 2, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
        state = state - self.velocity(mid, raw_mid) * dt
        if on_progress is not None:
            on_progress(step + 1, int(steps))
    result = state.float().cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError("Acoustic flow matching produced non-finite latents")
    return result
```

### 8.1 中点法（Heun 二阶）

```
x_{n+1/2} = x_n − v(x_n, t_n) · dt/2        ← 试探步
x_{n+1}   = x_n − v(x_{n+1/2}, t_n − dt/2) · dt   ← 校正步
```

**为什么是减号？**

Flow matching 的 ODE 是 `dx/dt = v(x, t)`，
但我们**从 t=1（噪声）走向 t=0（数据）**，是**时间倒流**：

```
∫_{t=1}^{0} v dt  =  ∫_{0}^{1} (−v) dt
```

所以离散步长要乘 `−1`。✓

**为什么是中点而不是 Euler？**

Euler（一阶）：`x_{n+1} = x_n − v(x_n, t_n)·dt`，只用起点的速度。
中点（二阶）：先试探到半步，用**半步处的速度**走完整步。
二阶精度的误差是 O(dt²)，32 步就够；Euler 需要约 2 倍的步数。

> **`ode_method="midpoint"` 在 `protocol.py:49` 是硬编码的**：
> ```python
> if self.context != CONTEXT or self.ode_method != "midpoint" or type(self.ode_steps) is not int or self.ode_steps < 1:
>     raise ValueError("Require context=24576 and midpoint with positive integer steps")
> ```
> **发布协议不允许改求解器。** 这就是 docstring 第一条不变量的强制方式。

### 8.2 时间调度

```
step = 0:      t = 1 - 0·dt      = 1.0        （纯噪声）
step = 1:      t = 1 - dt        = 0.96875
...
step = 31:     t = 1 - 31/32     = 0.03125    （最后一个求值点）
```

**注意：最后一个求值点在 t = 1/32，不是 t = 0。**
终点 `x` 被当作 t→0 的极限。

### 8.3 ★ `logit` 往返

```python
raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
```

**为什么绕一圈 logit？**

因为 `model._shift_t_value` 的接口约定是"接收 logit 空间的值"：

```python
# modeling_yue2.py:603-606
def _shift_t_value(self, t_value, device, dtype):
    t_sig = torch.sigmoid(torch.tensor(t_value, dtype=dtype, device=device))
    shift = self.config.timestep_shift
    return shift * t_sig / (1 + (shift - 1) * t_sig)
```

```
sigmoid(logit(t)) = t                            ← 还原成 [0,1]
shift·t / (1 + (shift−1)·t)                     ← shift 调度（发布值 shift=1 → 恒等）
```

实测（`shift=1.0`）：

```
t=0.9 → 0.900000    t=0.5 → 0.500000    t=0.1 → 0.100000
```

**三个实现细节：**

| 细节 | 理由 |
|---|---|
| `dtype=torch.float64` | logit 在 0 附近变化剧烈，FP32 精度不够 |
| `device="cpu"` | 这是个标量计算，放 CPU 避免无谓的 GPU 往返 |
| `.clamp(-20, 20)` | 数值保护：`logit(1e-9) ≈ −20.7`，clamp 后 `sigmoid(−20) ≈ 2.06e-9` |

`.item()` 会把张量变成 Python float——这**确实会同步**，但因为张量本来就在 CPU 上，
没有 GPU 排队可等。

> **接口约定的一致性很重要**：`nar.py` 传 logit 空间的值，
> `modeling_yue2.py:643` 的 `nar_velocity` 也接收 logit 空间的值。
> `tests/test_nar.py:34` 直接把 `raw_t` 透传，确保两边一致。
> **如果一边传 t、一边传 logit(t)，ODE 积分的 t 全错，输出是纯噪声。**

### 8.4 取消检查：每步两次

```python
for step in range(steps):
    if cancelled is not None and cancelled():
        raise InterruptedError("Cancelled during acoustic flow matching")
    ...
    first = self.velocity(state, raw)
    mid = state - first * (dt / 2)
    if cancelled is not None and cancelled():
        raise InterruptedError("Cancelled during acoustic flow matching")
    ...
```

**两次检查之间的窗口恰好是"一次 velocity 求值"**——
也就是取消请求的最大响应延迟 ≈ 一次前向的时间。

### 8.5 ★ 进度回调的语义

```python
if on_progress is not None:
    on_progress(step + 1, int(steps))
```

docstring 说得很精确：

> "reporting each submitted midpoint step **without syncing**.
>  CUDA work may still be executing when `on_progress` runs.
>  The existing CPU result transfer completes that work before this method returns."

**翻译**：回调在"这一批 GPU 任务**提交**完成"时触发，
**不保证 GPU 已经算完**。真正保证算完的是最后的 `state.float().cpu()`。

**为什么要这样？** 因为每次强制同步都会打断 CUDA 的流水线，
把 32 步的连续 GPU 执行拆成 32 个同步点，吞吐会明显下降。

> **注意 `on_progress` 在 `velocity` 之后、`state` 更新之前**，
> 也就是"这一步的两个 velocity 都提交了"。测试验证了这一点：
> ```python
> # tests/test_nar.py:128
> assert velocity.call_count == completed * 2
> ```
> 每完成 1 步，velocity 被调用 2 次。✓

**异常传播**：`on_progress` 抛出的异常**会直接冒泡**给调用方，
`solve` 不做捕获。测试 `test_midpoint_progress_exception_stops_further_steps` 验证了这点。

### 8.6 收尾

```python
result = state.float().cpu()
if not torch.isfinite(result).all():
    raise FloatingPointError("Acoustic flow matching produced non-finite latents")
return result
```

- **`.float()`**：从 BF16 转回 FP32（下游 VAE 要 FP32）
- **`.cpu()`**：搬到 CPU（下游 `pipeline.py:304` 直接 `.numpy()`）
- **`isfinite` 检查**：flow matching 数值发散时会产生 NaN/Inf，
  必须在这里拦住，否则会一路传到 VAE 解码出垃圾音频

`tests/test_nar.py:108` 验证了返回值的三个性质：
`dtype == float32`、`device == cpu`、`not requires_grad`。

---

## 9. ★★★ 内存工程：三处关键设计

### 9.1 设计的 ①：AR 前缀只 prefill 一次

**这是本文件最重要的性能优化。**

| | 每步要算的前缀长度 | 32 步总计 |
|---|---|---|
| 联合前向（`nar_velocity`） | `ar_length` | `32 × ar_length` |
| 缓存路径（`CachedNAR`） | 0（只算 `nar_length`） | `ar_length`（一次性） |

对于 `ar_length = 2000`、`nar_length = 1000` 的典型块：

```
联合前向：32 × (2000 + 1000) = 96,000 个位置的注意力
缓存路径：32 × 1000 + 2000    = 34,000 个位置的注意力
```

**约 2.8 倍的加速。** 而且前缀越长，优势越大。

### 9.2 设计的 ②：`_offload_ar` —— 把用不到的 4 GB 搬走

```python
# nar.py:205-224
@contextmanager
def _offload_ar(model, enabled):
    """Temporarily move unused AR modules; this model cannot serve concurrently."""
    modules = [model.model.embed_tokens, model.lm_head]
    for layer in model.model.layers:
        modules.extend((layer.input_layernorm, layer.self_attn, layer.post_attention_layernorm, layer.mlp))
    moved = []
    try:
        if enabled:
            for module in modules:
                device = next(module.parameters()).device
                if device.type != "cpu":
                    module.to(device="cpu")
                    moved.append((module, device))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        yield
    finally:
        for module, device in moved:
            module.to(device=device)
```

#### 搬走了什么

| 模块 | NAR 阶段用吗 |
|---|---|
| `model.embed_tokens` | ❌（NAR 用 `vae2llm`，不用 embedding） |
| `model.lm_head` | ❌（NAR 用 `llm2vae`） |
| `layer.input_layernorm` | ❌（NAR 用 `nar_input_layernorm`） |
| `layer.self_attn` | ❌（NAR 用 `nar_self_attn`） |
| `layer.post_attention_layernorm` | ❌（NAR 用 `nar_pre_mlp_layernorm`） |
| `layer.mlp` | ❌（NAR 用 `nar_mlp`） |

**搬走的正好是 AR 侧的六个模块。**

#### 省了多少

实测（`YuE2-3B` 的默认配置）：

```
AR-side params: 2.166B   (BF16 = 4.03 GB)
total params:   3.580B
AR share:       60.5%
```

**`offload_ar=True` 在 NAR 阶段省出约 4.03 GB 显存。**
在 24 GB 的卡上，这决定了能不能跑得动。

#### 三个纪律

**① `finally` 保证异常时也会恢复**

```python
finally:
    for module, device in moved:
        module.to(device=device)
```

测试 `test_offload_restores_modules_when_generation_raises` 专门验证了这点。

**② docstring 明确警告："this model cannot serve concurrently"**

在 `with` 块里，模型处于**混合设备状态**（AR 在 CPU，NAR 在 GPU）。
此时不能跑 AR 生成。`synthesize` 是**独占**使用模型的。

**③ 空出来的碎片要手动回收**

```python
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

搬走参数后，PyTorch 的 caching allocator 里还留着碎片。
`empty_cache()` 把它们还给驱动。

### 9.3 ★ 设计的 ③：释放顺序 —— 先放 cache，再恢复权重

这是本文件里最精细的一处工程。**注意 `synthesize` 里的嵌套顺序**：

```python
# nar.py:248-260
engine = CachedNAR(model, chunk, attention, query_chunk_size)
# Drop the prefix cache before restoring AR weights, including on
# cancellation/failure, to keep the restoration memory peak bounded.
with _offload_ar(model, offload_ar):
    try:
        ...
        output.append(engine.solve(steps, cancelled, on_progress=progress))
    finally:
        engine.close()      # ← ① 先释放 K/V 缓存
del engine
# ← ② 退出 with 时，_offload_ar 的 finally 才把 AR 权重搬回 GPU
```

**为什么这个顺序至关重要？**

```
退出时的显存峰值 = 恢复 AR 权重需要的 4.03 GB + 当时还占着的其他东西
```

如果 `engine.close()` 在**外面**（权重恢复之后），那么恢复权重的那一刻，
K/V 缓存（`112 KB × ar_length`，ar_length=2000 时是 224 MB）还占着显存。
峰值就会高出 224 MB。

在 24 GB 卡上，这个 224 MB 可能是压垮骆驼的最后一根稻草。

**`finally` 保证了无论正常结束、取消、还是抛异常，顺序都不变。** ✓

> **这是"释放顺序"这类问题的一般化教训**：
> 当你需要"腾出空间 → 装入大件"时，
> **腾空间的 `finally` 必须嵌套在装大件的 `finally` 的内侧**。
> Python 的 `with` 天然支持这个语义。

### 9.4 显存账总表

NAR 阶段（单个 chunk，BF16 模型）：

| 项 | 大小 | 说明 |
|---|---|---|
| NAR 专家权重 | 1.41 B × 2 B ≈ 2.7 GB | 常驻 GPU |
| AR 专家权重 | 2.17 B × 2 B ≈ 4.03 GB | `offload_ar=True` 时搬走 |
| K/V 缓存 | 112 KB × `ar_length` | `ar_length=2000` → 224 MB |
| NAR 激活 | O(`nar_length × 2048`) | 每步重算 |
| 输出 latent | `T × 64 × 4` 字节（CPU） | 累积在 CPU，不占显存 |

**输出累积在 CPU** 是另一个关键设计：`synthesize` 最后
`torch.cat(output, dim=0)` 拼出的 `[T_total, 64]` FP32 张量在 CPU 上，
一整首歌才 `4500 × 64 × 4 = 1.15 MB`。✓

---

## 10. `synthesize`：编排、取消与进度

```python
# nar.py:227-261
@torch.inference_mode()
def synthesize(model, prefix, codec, seed, steps=32, context=CONTEXT,
               attention="sdpa", offload_ar=False, cancelled=None,
               query_chunk_size=None, on_progress=None):
    """Return CPU FP32 [frames,64] latents, solving original chunks serially.

    Defaults preserve the release protocol. Explicit steps/context overrides
    belong in the caller's effective configuration record. ``offload_ar`` is
    an optional memory tradeoff and requires exclusive access to ``model``.
    Progress counts submitted midpoint steps across all original chunks; it
    introduces no device synchronization. Callback exceptions propagate after
    the current chunk's cache is released and any offloaded weights restored.
    """
    if model.training:
        raise ValueError("synthesize requires model.eval()")
    chunks = song_chunks(prefix, codec, seed, context)
    output = []
    for chunk_index, chunk in enumerate(chunks):
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled before acoustic prefill")
        engine = CachedNAR(model, chunk, attention, query_chunk_size)
        with _offload_ar(model, offload_ar):
            try:
                progress = None
                if on_progress is not None:
                    def progress(completed, total):
                        on_progress(chunk_index * total + completed, total * len(chunks))
                output.append(engine.solve(steps, cancelled, on_progress=progress))
            finally:
                engine.close()
        del engine
    return torch.cat(output, dim=0)
```

### 10.1 五个设计点

**① `model.training` 检查**

```python
if model.training:
    raise ValueError("synthesize requires model.eval()")
```

**推理必须在 eval 模式。** 这里没有 dropout，但这是纪律：
`eval()` 还影响 `nn.Module` 的其他行为分支。

**② ★ prefill 在 offload 之前**

```python
engine = CachedNAR(model, chunk, attention, query_chunk_size)   # ← prefill 在这行发生
with _offload_ar(model, offload_ar):                             # ← 然后才搬走 AR 权重
```

**必须的**——prefill 要用 AR 专家（`self_attn`）算 K/V，
AR 权重必须还在 GPU 上。

**③ 串行求解**

```python
for chunk_index, chunk in enumerate(chunks):
```

**一块一块解，不并发。** 因为：
- 显存本来就紧（并发会翻倍）；
- `offload_ar` 要求独占模型。

**④ 进度的全局聚合**

```python
def progress(completed, total):
    on_progress(chunk_index * total + completed, total * len(chunks))
```

- `total`（来自 `solve`）= **单块的步数**
- 全局进度 = `chunk_index × 单块步数 + 本块已完成步数`
- 全局总数 = `单块步数 × 块数`

实测（3 块 × 2 步）：`events == [(step, 6) for step in range(1, 7)]` ✓

> **Python 闭包小技巧**：`progress = None` 先绑一个空值，
> 然后 `def progress(...)` 重新绑定同名变量。
> 当 `on_progress is None` 时，`progress` 保持 `None`，
> `solve` 收到的就是 `on_progress=None`。
> 写法不常见但完全有效。

**⑤ 输出拼接**

```python
return torch.cat(output, dim=0)
```

每块是 `[T_i, 64]`，沿 **dim 0**（时间/帧）拼接 → `[ΣT_i, 64]`。
**帧序保持不变。** ✓

下游 `pipeline.py:334-337` 负责转成 VAE 需要的 `[1, 64, T]`：

```python
z = torch.as_tensor(latents, dtype=torch.float32)
if z.ndim == 2 and z.shape[1] == 64:
    z = z.T.unsqueeze(0)
```

### 10.2 异常安全性总表

| 异常点 | 保证 |
|---|---|
| 取消（块前） | `raise InterruptedError`，还没分配任何东西 |
| 取消（步中） | `solve` 抛出 → `finally: engine.close()` → `with` 退出 → 权重恢复 |
| 进度回调抛异常 | 同上，冒泡给调用方 |
| `solve` 内部异常 | 同上 |
| `offload` 恢复时异常 | `_offload_ar` 的 `finally` 保证恢复 |

测试 `test_synthesis_progress_exception_releases_current_cache` 验证了：
回调在第 3 步抛异常时，**前 2 块的 cache 都已释放**（`len(closed) == 2`），
且所有参数都回到了 CPU（`offload_ar=True` 时的最终状态）。

> **注意测试里的这个断言**：
> ```python
> assert all(parameter.device.type == "cpu" for parameter in model.parameters())
> ```
> 因为测试用的是 CPU-only 的小模型，`offload_ar` 不会真的搬动任何东西
> （`device.type != "cpu"` 才搬）。这个断言验证的是"没有把 CPU 模型的参数搞乱"。

---

## 11. 排查手册

| 症状 | 最可能的原因 | 定位 |
|---|---|---|
| `Acoustic noise contains non-finite values` | 噪声张量有 NaN/Inf | 检查 `song_chunks` 的 `torch.randn`；正常情况下不会发生 |
| `AR prefix is empty or outside the model vocabulary` | token id 越界 | 检查 `prefix`（来自 `protocol.token_prefixes`） |
| `Original acoustic chunk exceeds the model context` | `ar_length + nar_length > 24576` | 缩短 prefix 或减小 `context` |
| `synthesize requires model.eval()` | 忘了 `model.eval()` | `pipeline.py:217` 已经调了 |
| `InterruptedError: Cancelled during acoustic flow matching` | 正常的取消路径 | 捕获它，不要当 bug |
| `FloatingPointError: Acoustic flow matching produced non-finite latents` | 数值发散 | 检查模型 dtype（BF16）、`timestep_shift`、输入 latent |
| 结果是纯噪声 | **`t_value` 的 logit 空间搞错了** | 检查 `raw = torch.logit(t)` 有没有做 |
| 结果是纯噪声（另一种） | `context` 太大导致 chunk 太小 | 检查 `chunk_ranges` 的 `// 2` |
| 同一首歌两次结果不同 | 有别的地方改了全局 RNG | `song_chunks` 用独立 generator，不受影响；检查别处 |
| 显存 OOM | 没开 `offload_ar` | `pipeline.py:149` / CLI 的 `--offload_ar` |
| 显存 OOM（开了还是爆） | `ar_length` 太长（前缀太 verbose） | 缩短 style/lyrics/ABC |
| 显存峰值超预期 | 释放顺序被改动了 | 检查 `engine.close()` 是否在 `with` 块**内** |
| `attention must be sdpa, math, or flash` | backend 拼错了 | 只有这三个值 |
| `Explicit flash SDPA requires a CUDA device` | 在 CPU 上用了 `backend="flash"` | 改用 `"sdpa"` |
| 进度条不动 | `on_progress` 抛异常被吞了 | 它会冒泡，不会被吞 |
| MPS 上 GQA 报错 | 旧版 PyTorch | `nar.py:75-78` 的 fallback 会处理 |

### 一个自检脚本

```python
import torch
from yue2 import nar

# 1. 噪声一次性抽取，所有块共享 storage
chunks = nar.song_chunks([2, 3], list(range(11)), 812, context=15)
print([len(c.noise) for c in chunks])                                   # [5, 5, 1]
print(len({c.noise.untyped_storage().data_ptr() for c in chunks}))       # 1

# 2. 拼起来 == 一次抽的完整张量
g = torch.Generator(device="cpu").manual_seed(812)
print(torch.equal(torch.cat([c.noise for c in chunks]),
                   torch.randn((11, 64), generator=g)))                   # True

# 3. 全局 RNG 未被污染
before = torch.get_rng_state().clone()
nar.song_chunks([2, 3], list(range(11)), 812, context=15)
print(torch.equal(torch.get_rng_state(), before))                       # True

# 4. 分块不改变注意力结果
import torch.nn.functional as F
torch.manual_seed(3)
q, k, v = torch.randn(7, 4, 8), torch.randn(11, 2, 8), torch.randn(11, 2, 8)
ref = F.scaled_dot_product_attention(
    q.transpose(0, 1)[None], k.repeat_interleave(2, 1).transpose(0, 1)[None],
    v.repeat_interleave(2, 1).transpose(0, 1)[None])[0].transpose(0, 1)
print((ref - nar.attention(q, k, v, backend="math", query_chunk_size=3)).abs().max().item())
# ≈ 3e-07
```

实测输出：

```
[5, 5, 1]
1
True
True
2.980232238769531e-07
```

---

## 12. 速查表

### 关键常量

| 量 | 值 | 位置 |
|---|---|---|
| latent 维度 | 64 | `nar.py:46`、`:110` |
| 默认 ODE 步数 | 32 | `nar.py:170` |
| 默认求解器 | midpoint | `protocol.py:49`（硬编码） |
| 默认 context | 24576 | `protocol.py:12` |
| `CODEC_OFFSET` / `CODEC_SIZE` | 151853 / 32768 | `protocol.py:10` |
| `MUSIC_END` | 151852 | `protocol.py:9` |

### 张量形状

| 张量 | 形状 | 位置 |
|---|---|---|
| 噪声（整首） | `[总帧数, 64]` FP32 CPU | `nar.py:46` |
| 噪声（单块） | `[块帧数, 64]`（**视图**） | `nar.py:47` |
| `ar_tokens` | `[prefix + 块codec + 1]` | `nar.py:47` |
| AR K/V 缓存（每层） | `[ar_length, 8, 128]` | `nar.py:143` |
| NAR 输入（补哨兵后） | `[nar_length, 64]` | `nar.py:156` |
| NAR hidden | `[1, nar_length, 2048]` | `nar.py:158` |
| 拼接后的 K/V | `[ar_length + nar_length, 8, 128]` | `nar.py:163` |
| 速度场输出 | `[块帧数, 64]` | `nar.py:167` |
| 最终输出 | `[总帧数, 64]` FP32 CPU | `nar.py:261` |

### 关键行号

| 主题 | 位置 |
|---|---|
| 一次抽噪声 | `nar.py:45-46` |
| 块切分（外部） | `protocol.py:141` |
| query 分块 + 因果对齐 | `nar.py:85-98` |
| GQA MPS fallback | `nar.py:74-78` |
| `visible_length` | `nar.py:121` |
| RoPE 位置（全局） | `nar.py:122` |
| latent 位置（局部） | `nar.py:124-125` |
| K/V 缓存 + clone | `nar.py:143-145` |
| AR prefill | `nar.py:132-149` |
| 条件注入（`cat`） | `nar.py:163` |
| 哨兵裁剪 | `nar.py:167` |
| 中点法求解 | `nar.py:186-192` |
| logit 往返 | `nar.py:186`、`:191` |
| 取消检查 | `nar.py:183`、`:189` |
| 进度回调 | `nar.py:193-194` |
| `offload_ar` | `nar.py:205-224` |
| 释放顺序 | `nar.py:251-259` |

### 显存账

| 项 | 大小 |
|---|---|
| AR 专家权重（`offload_ar` 可搬走） | 2.166 B 参数 ≈ 4.03 GB (BF16) |
| NAR 专家权重（常驻） | 1.41 B 参数 ≈ 2.7 GB (BF16) |
| K/V 缓存 | 112 KB × `ar_length` |
| 输出 latent（CPU） | `T × 64 × 4` 字节（整首 ≈ 1.15 MB） |

### 延伸阅读

- [`tutorial/synthesize.md`](./synthesize.md) —— Stage 3 的整体流程与 ODE 背景
- [`tutorial/modeling_yue2.md`](./modeling_yue2.md) —— `nar_velocity` 的联合前向对照
- [`tutorial/cross_attention.md`](./cross_attention.md) —— `cat` 这一行的学术谱系
- [`tutorial/chunk.md`](./chunk.md) —— chunk 大小的推导
- [`tutorial/modeling_vae.md`](./modeling_vae.md) —— latent 的下游消费者
