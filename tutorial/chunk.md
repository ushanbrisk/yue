# YuE2 声学分块（chunk）机制详解：帧、prefix 与 codec 的关系

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/protocol.py:141` 的 `chunk_ranges`
> 读者假设：知道 Transformer 有上下文长度限制，但不清楚"帧"是什么

---

## 目录

- [0. 问题是什么](#0-问题是什么)
- [1. 全局：YuE2 的三个阶段](#1-全局yue2-的三个阶段)
- [2. 什么是"帧"（frame）](#2-什么是帧frame)
- [3. prefix 是什么，codec 是什么](#3-prefix-是什么codec-是什么)
- [4. Stage 3 在干什么（flow matching）](#4-stage-3-在干什么flow-matching)
- [5. 长度账本（核心推导）](#5-长度账本核心推导)
- [6. 回头读 chunk_ranges](#6-回头读-chunk_ranges)
- [7. 数值例子](#7-数值例子)
- [8. 两个容易忽略的设计点](#8-两个容易忽略的设计点)
- [9. 速查表](#9-速查表)

---

## 0. 问题是什么

`src/yue2/protocol.py:141` 有这么一个函数：

```python
def chunk_ranges(frames, prefix_tokens, context=CONTEXT):
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        raise ValueError("Empty codec or prefix leaves no acoustic context")
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]
```

它只有 5 行，但两个参数 `frames` / `prefix_tokens` 的含义不直观：

- `frames` 是什么的帧？是音频帧还是别的？
- 它和 `prefix`、`codec` 是什么关系？
- 为什么公式里有个 `// 2` 和一个 `- 3`？

本文从头讲清。

---

## 1. 全局：YuE2 的三个阶段

代码在 `src/yue2/pipeline.py` 里分成三个阶段：

```
style + lyrics
     │
     ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1  plan()               AR 自回归                   │  →  ABC 乐谱文本
│         (protocol.py:115 token_prefixes)                │
└──────────────────────────────────────────────────────────┘
     │
     │  拼成 prefix
     ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2  generate_semantic()  AR 自回归                  │  →  semantic codec tokens（离散）
│         (sampling.py:57 generate_tokens)                 │
└──────────────────────────────────────────────────────────┘
     │
     ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 3  synthesize()         NAR + flow matching        │  →  声学 latent [frames, 64]
│         (nar.py:228 synthesize)                          │
└──────────────────────────────────────────────────────────┘
     │
     ▼
   VAE decoder  →  波形音频（48kHz）
```

**`chunk_ranges` 属于 Stage 3。** Stage 1/2 是标准的自回归生成，一次吐一个 token，不会爆内存。Stage 3 才是那个"一次性处理整首歌"、所以必须切块的阶段。

---

## 2. 什么是"帧"（frame）

### 2.1 从波形说起

一首 3 分钟的立体声音频，采样率 48kHz：

```
3 × 60 × 48000 = 8,640,000 个浮点数
```

这是一个 864 万维的向量，神经网络没法直接处理。

### 2.2 压缩成"帧"

所以先用 VAE encoder 把波形压成一条低维连续向量序列。参数在 `src/yue2/modeling_vae.py:292`：

```python
sample_rate=48000,          # 输入采样率
latent_dim=64,              # 每帧 64 个浮点数
downsampling_ratio=1920,    # 压缩比
# decoder_config 的 strides=[2, 2, 4, 4, 5, 6]，乘积 = 1920 ✓
```

于是：

```
帧率 = 48000 / 1920 = 25 帧/秒
每帧时长 = 40ms
```

> **"一帧" = 40ms 的音频，被表示成一个 64 维浮点向量。**

3 分钟的歌 → `180 × 25 = 4500` 帧 → 一个 `[4500, 64]` 的矩阵。

### 2.3 帧号就是时间刻度

```
时间轴:  0ms    40ms    80ms   120ms  ...
帧号:    [0]    [1]     [2]    [3]    ...
向量:   64维   64维    64维   64维
```

说"第 100 帧"就是"第 4 秒"。

---

## 3. prefix 是什么，codec 是什么

这是最容易困惑的地方。三个东西分属**三个不同的东西**：

| 名字 | 是什么 | 有几帧？ | 在代码哪 |
|---|---|---|---|
| **prefix** | 一串**文字 token**：指令 + 风格 + 歌词 + ABC 乐谱 | **0 帧**（纯文字） | `protocol.py:115` |
| **codec** | 一串**语义 token**（离散整数） | **N 帧**（1 token = 1 帧） | Stage 2 输出 |
| **noise / latent** | 一个 `[N, 64]` 的**浮点矩阵** | **N 帧** | Stage 3 的 ODE 状态 |

### 3.1 prefix 的构造

`protocol.py:115-126`：

```python
def token_prefixes(request, tokenizer, abc_ids=None):
    base = [EOD] + tokenizer.encode(request.text())   # 指令 + [Tags] + 风格 + [Lyrics] + 歌词
    if request.cot == "off":
        return base + [ABC_START, ABC_END, MUSIC_START]
    ...
    return base + [ABC_START] + abc_ids + [ABC_END, MUSIC_START]
```

展开看就是：

```
prefix = [EOD]
       + "Generate a chord-annotated ABC transcription, then generate music..."
       + "\n[Tags]\n" + "pop rock, 120bpm"          ← 风格
       + "\n[Lyrics]\n" + "Verse 1..."               ← 歌词
       + [ABC_START]
       + "C Am F G | C Am F G | ..." 的 token         ← ABC 乐谱
       + [ABC_END, MUSIC_START]
```

**prefix 完全不含音频信息**，它只是"文字条件"。它是 Stage 2 和 Stage 3 的共同条件。

（CFG 的 negative 分支 `protocol.py:129 negative_prefix` 用同样的结构，但去掉 `[Tags]`/`[Lyrics]` 段，保留指令与完全相同的 ABC。）

### 3.2 codec 的产生

Stage 2（`sampling.py:57`）以 `prefix` 为提示，自回归地吐出 `codec` token：

```
prefix + [codec_0] [codec_1] [codec_2] ... [codec_{N-1}] + [MUSIC_END]
```

每个 codec token 是 32768 种离散编码之一（`CODEC_SIZE = 32768`，`protocol.py:10`），代表"这 40ms 的音乐内容"。

### 3.3 ★ 关键：1 个 codec token = 1 帧 = 40ms

这一点直接从代码就能看出来。`nar.py:46-47`：

```python
noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)
return [Chunk(prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END], noise[a:b])
        for a, b in ranges]
```

- `noise` 形状是 `(len(codec), 64)` → **N 个 codec token 对应 N 个 64 维噪声向量**
- `noise[a:b]` → 第 a 到第 b 帧的噪声

三者严格 1:1：

```
codec token:  c₀  c₁  c₂  c₃  ...  c_{N-1}
帧号:         0   1   2   3  ...   N-1
时间:        0ms 40ms 80ms 120ms ...  40(N-1)ms
noise 行:     0   1   2   3  ...   N-1
```

> **换句话说：`codec` 的长度就是帧数。**

在 `chunk_ranges` 里：
- `frames` = `len(codec)` = 帧数
- `prefix_tokens` = `len(prefix)` = 文字条件的长度（token 数）

---

## 4. Stage 3 在干什么（flow matching）

### 4.1 目标

Stage 2 只给出了"音乐内容的离散描述"。要听出声音，还得有音色、乐器、力度、混响——这些**连续**信息。Stage 3 负责把连续声学 latent 从纯噪声里"解"出来。

### 4.2 flow matching（流匹配）视角

不直接预测 x0，而是学速度场 v_θ，积分 ODE：

```
dx/dt = v_θ(x_t, t, 条件)
```

从 t=1（纯噪声）走到 t=0（干净 latent）。`nar.py:182-192`：

```python
state = self.chunk.noise.to(...)          # 初始 x_1 = 噪声
dt = 1.0 / steps
for step in range(steps):
    t = 1.0 - step * dt
    first = self.velocity(state, raw)           # v_θ(x_t, t)
    mid   = state - first * (dt / 2)            # midpoint 法
    state = state - self.velocity(mid, raw_mid) * dt
```

默认 `steps=32`（`protocol.py:48` `ode_steps = 32`），所以每个 chunk 要跑 32 步。

### 4.3 v_θ 的输入是什么

`nar.py:152-167` `CachedNAR.velocity`：

```python
x_nar = F.pad(state, (0, 0, 1, 1))         # 左右各补一帧 → n+2
x = model.vae2llm(x_nar[None])              # 64 维 → hidden
x = x + model.time_embedder(shifted...)     # 加时间 t
x = x + self.pos_emb                        # 加位置嵌入
for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
    q, k, v = layer.nar_self_attn.project_qkv(...)
    k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))   # ← AR 的 KV 拼在前面
    h = self._attention(q[0], k, v)
    x = x + layer.nar_mlp(...)
return model.llm2vae(model.model.norm(x))[0, 1:-1]           # 去掉两个 padding
```

**核心机制：NAR 的 query 去 attend AR 的 KV**（`torch.cat((ar_k, k[0]))`）。也就是说：

> AR 段（prefix + codec）是"条件"，NAR 段（声学 latent）是"被去噪的内容"，两者拼在**同一条序列**里做一次注意力。

attention mask 的语义见 `modeling_yue2.py:669`：

```
AR→AR: causal（因果）   NAR→AR: full（全看）   NAR→NAR: 双向   AR→NAR: 屏蔽
```

NAR 段在序列中的 RoPE 位置也接在 AR 段之后，见 `nar.py:122`：

```python
positions = torch.arange(self.ar_length, self.ar_length + self.nar_length, ...)
```

---

## 5. 长度账本（核心推导）

现在来数一个 chunk 在 Transformer 序列里占多少位置。

### 5.1 AR 段（离散的 token）

`nar.py:47`：

```python
Chunk(prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END], noise[a:b])
```

若 chunk 覆盖第 a 到第 b-1 帧，共 `n = b - a` 帧：

```
[ prefix_tokens 个 ] [ n 个 codec token ] [ MUSIC_END ]
      prefix_tokens          n                1
```

```
AR 段长度 = prefix_tokens + n + 1
```

### 5.2 NAR 段（连续的 latent 槽位）

`nar.py:114`：

```python
self.ar_length, self.nar_length = len(chunk.ar_tokens), len(chunk.noise) + 2
```

NAR 段的结构（对应 `modeling_yue2.py:642` 的注释 `START=0, content=[1..T_lat], END=T_lat+1`）：

```
[ LATENT_START ] [ frame a ] [ frame a+1 ] ... [ frame b-1 ] [ LATENT_END ]
        1              n 帧                                   1
```

```
NAR 段长度 = n + 2
```

那两个 padding 帧就是 `F.pad(state, (0, 0, 1, 1))` 补的，`llm2vae(...)[0, 1:-1]` 再切掉。

### 5.3 加起来

```
总位置数 = (prefix_tokens + n + 1) + (n + 2)
         = prefix_tokens + 2n + 3
```

而 `nar.py:117` 有硬约束：

```python
if self.ar_length + self.nar_length > model.config.max_position_embeddings:
    raise ValueError("Original acoustic chunk exceeds the model context")
```

`max_position_embeddings = 24576`（`modeling_yue2.py:90`），也就是 `CONTEXT`（`protocol.py:12`）。

要求：

```
prefix_tokens + 2n + 3 ≤ 24576
```

解出 n 的上界：

```
n ≤ (24576 - prefix_tokens - 3) / 2
n ≤ (24576 - prefix_tokens - 3) // 2      ← 整数除法
```

> **这就是 `chunk_ranges` 里 `size` 的全部来历。**

---

## 6. 回头读 chunk_ranges

```python
def chunk_ranges(frames, prefix_tokens, context=CONTEXT):
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        raise ValueError("Empty codec or prefix leaves no acoustic context")
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]
```

| 片段 | 含义 |
|---|---|
| `(context - prefix_tokens - 3) // 2` | **一个 chunk 最多能放多少帧**。`//2` = 每帧占 2 个位置（1 个 AR 语义 token + 1 个 NAR latent）；`-3` = 1 个 `MUSIC_END` + 2 个 NAR padding |
| `min(..., CONTEXT)` | 冗余保险（`song_chunks` 在 `nar.py:42` 已保证 `1 <= context <= CONTEXT`） |
| `frames < 1` | 歌是空的 → 报错 |
| `size < 1` | 前缀太长，挤不出位置放帧 → 报错 |
| `[(a, min(a+size, frames))] for a in range(0, frames, size)` | 把 `[0, frames)` 按 `size` 切成不重叠的连续段，最后一段裁到 `frames` |

返回值是半开区间列表 `(start, end)`，用于 `codec[a:b]` 与 `noise[a:b]` 的切片。

---

## 7. 数值例子

### 例 1：3 分钟的歌（不切块）

假设一首歌 3 分钟（4500 帧），prefix 有 400 个 token：

```
size   = (24576 - 400 - 3) // 2 = 24173 // 2 = 12086
frames = 4500
ranges = [(0, 4500)]        # ← 只有 1 个 chunk！
```

验证位置账：

```
AR 段  = 400 + 4500 + 1 = 4901
NAR 段 = 4500 + 2       = 4502
合计   = 9403  ≤ 24576   ✓
```

**所以对绝大多数普通长度的歌，根本不会切块。**

### 例 2：什么时候会切

```
需要切:  frames > 12086  →  12086 / 25 帧每秒 ≈ 483 秒 ≈ 8 分钟
```

8 分钟以上的歌才会触发多 chunk。

### 例 3：10 分钟的歌（切 2 块）

10 分钟 = 600 秒 × 25 = 15000 帧，prefix 400 token：

```
size   = 12086
ranges = [(0, 12086), (12086, 15000)]
```

第二个 chunk 只有 2914 帧（被 `min(a+size, frames)` 裁短）。

验证第二个 chunk：

```
AR 段  = 400 + 2914 + 1 = 3315
NAR 段 = 2914 + 2       = 2916
合计   = 6231  ≤ 24576   ✓
```

---

## 8. 两个容易忽略的设计点

### 8.1 噪声全局只抽一次

`nar.py:45-47`：

```python
generator = torch.Generator(device="cpu").manual_seed(int(seed))
noise = torch.randn((len(codec), 64), ...)     # ← 一次性抽完整张
... noise[a:b]                                  # ← 再切片
```

如果每个 chunk 单独抽噪声，切块会改变结果（噪声实现不同）。先抽完整张再取视图，保证**切块与不切块的噪声实现完全一致**。这对复现很关键——`nar.py` 文件头就写着 "preserved"。

### 8.2 每个 chunk 单独 prefill AR

`nar.py:132-149` `CachedNAR._prefill`：对每个 chunk，把 `[prefix + codec_chunk + MUSIC_END]` 完整过一遍 AR 层，把每层的 KV 缓存下来。

然后 32 步 ODE 期间，**AR 部分一次都不重算**，只有 NAR 分支在跑。这就是文件头那句 "one AR prefill per original chunk"。

代价：chunk 越多，prefix 被重复 prefill 的次数越多（4096 token 的 prefix × 2 个 chunk = 8192 token 的无用计算）。

### 8.3 `nar_cond_end`：NAR 能看到多少 AR 前缀

`nar.py:121`：

```python
self.visible_length = min(chunk.nar_cond_end, self.ar_length) if chunk.nar_cond_end else self.ar_length
```

- `nar_cond_end == 0`（默认，`song_chunks` 不设）→ NAR 能看到全部 AR 位置
- `nar_cond_end > 0` → NAR 只能看到位置 `< nar_cond_end` 的 AR 内容（text-only / codec dropout 模式，见 `modeling_yue2.py:676-680`）

这与分块正交：它限制的是**可见性**，不改变位置总数。

---

## 9. 速查表

### 术语对照

| 术语 | 含义 | 数量 |
|---|---|---|
| 帧 (frame) | 40ms 音频的 64 维压缩向量 | `frames` |
| 帧率 | 25 帧/秒（48000 / 1920） | — |
| prefix | 文字条件 token 列表（指令+风格+歌词+ABC） | `prefix_tokens` |
| codec | Stage 2 输出的离散语义 token | `len(codec) == frames` |
| AR 段 | prefix + codec[a:b] + MUSIC_END | `prefix_tokens + n + 1` |
| NAR 段 | LATENT_START + n 帧 + LATENT_END | `n + 2` |

### 关键常量

| 常量 | 值 | 位置 |
|---|---|---|
| `CONTEXT` | 24576 | `protocol.py:12` |
| `max_position_embeddings` | 24576 | `modeling_yue2.py:90` |
| `CODEC_SIZE` | 32768 | `protocol.py:10` |
| 采样率 | 48000 | `modeling_vae.py:292` |
| 压缩比 | 1920 | `modeling_vae.py:292` |
| 潜变量维度 | 64 | `modeling_vae.py:292` |
| ODE 步数 | 32 | `protocol.py:48` |

### 核心不等式

```
prefix_tokens + 2n + 3 ≤ 24576
        ↓
n ≤ (24576 - prefix_tokens - 3) // 2
        ↓
size = min((context - prefix_tokens - 3) // 2, CONTEXT)
```

### 相关调用链

```
pipeline.synthesize()                        pipeline.py:285
  └─ nar.synthesize()                        nar.py:228
       └─ nar.song_chunks()                   nar.py:34
            ├─ protocol.chunk_ranges()       protocol.py:141
            └─ torch.randn((len(codec), 64)) nar.py:46
       └─ CachedNAR(...)                     nar.py:102
            └─ .solve()  (32 步 ODE)         nar.py:169
```

### 一句话总结

> 给定"文字条件有多长"（`prefix_tokens`）和"歌有多长"（`frames`），
> 算出**每块能装多少帧**（`size`），使得
> `prefix_tokens + 2×size + 3 ≤ 24576`，
> 然后把歌切成若干这样的块。
> 那个 `// 2` 和 `- 3`，就是"一帧要在 Transformer 序列里占两个位置"和"额外要占三个特殊 token"这两件事的代数表达。
