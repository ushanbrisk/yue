# YuE2 Stage 3：`synthesize()` —— 语义 token 如何变成 64 维声学帧

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/nar.py`（全部）+ `src/yue2/modeling_yue2.py` 的 NAR 部分
> 前置阅读：[`tutorial/chunk.md`](./chunk.md)（chunk 切分与长度账本）
> 读者假设：知道什么是 flow matching / ODE，但不清楚 YuE2 具体怎么把条件喂进去

---

## 目录

- [0. 问题是什么](#0-问题是什么)
- [1. 一句话定位](#1-一句话定位)
- [2. 输入契约：prefix 与 semantic tokens 的确切形状](#2-输入契约prefix-与-semantic-tokens-的确切形状)
- [3. ★ 1 token = 1 frame：三重证明](#3--1-token--1-frame三重证明)
- [4. ★ 关键澄清：token 不是"喂进去解码"的](#4--关键澄清token-不是喂进去解码的)
- [5. 噪声从哪里来](#5-噪声从哪里来)
- [6. 三套"位置"系统（最容易搞混的地方）](#6-三套位置系统最容易搞混的地方)
- [7. chunk 切分回顾](#7-chunk-切分回顾)
- [8. `CachedNAR`：每个 chunk 一次 AR prefill](#8-cachednar每个-chunk-一次-ar-prefill)
- [9. ★ `velocity` 的完整数据流：v_θ 的 5 个输入](#9--velocity-的完整数据流v_θ-的-5-个输入)
- [10. MoT 双专家：AR expert 与 NAR expert](#10-mot-双专家ar-expert-与-nar-expert)
- [11. 注意力掩码的 4 条规则](#11-注意力掩码的-4-条规则)
- [12. 推理实现与训练参考实现的等价性（已数值验证）](#12-推理实现与训练参考实现的等价性已数值验证)
- [13. ODE 求解器细节](#13-ode-求解器细节)
- [14. ★★ 条件从哪来：歌词/风格/语义 token 如何"影响"速度场](#14--条件从哪来歌词风格语义-token-如何影响速度场)
- [15. 思想实验：换掉语义 token 会发生什么](#15-思想实验换掉语义-token-会发生什么)
- [16. 观察：多 chunk 下的位置编码](#16-观察多-chunk-下的位置编码)
- [17. 常见误解与排查](#17-常见误解与排查)
- [18. 速查表](#18-速查表)

---

## 0. 问题是什么

`pipeline.py:387-392` 是整条流水线的最后两步：

```python
latents = self.synthesize(semantic, cancelled=cancelled)
audio   = self.decode(latents)
```

而 `synthesize()` 这一个词背后藏着两个很不一样的问题：

**问题 A（对应你的第一个疑问）**
> Stage 2 产出的一串离散 semantic token，到了 Stage 3 是不是就变成一串 64 维的"帧"？
> 是不是一个 token 对应一个 frame？

**问题 B（对应你的第二个疑问，也是你说"最大的一个问题"）**
> 这个 frame sequence 是 ODE 从高斯噪声积分出来的。
> 但"纯噪声 + 一个神经网络"怎么可能知道歌词唱了什么、是什么 genre？
> 那些变量是在哪一步、以什么机制影响 velocity 的？

本文把这两个问题讲透。**答案是：A 是严格 1:1；B 的机制是"AR KV cache + 注意力"**，而不是"把 token 喂进去解码"。

---

## 1. 一句话定位

```
Stage 2 输出：semantic token 序列（离散，1 token = 40ms 的"音乐内容"）
                      │
                      │  ┌────────────────────────────────────────────┐
                      ▼  │  同时提供两样东西：                          │
              ┌───────────────┐                                      │
              │ ① 作为 AR 上下文 │ ← 歌词/风格/ABC/semantic token       │
              │ ② 作为"帧数"     │ ← len(codec) = 帧数                  │
              └───────────────┘                                      │
                      │                                            │
                      ▼                                            │
        高斯噪声 [N, 64]  ──ODE(32步)──►  声学 latent [N, 64]      │
                │          条件来自 AR 注意力                        │
                └────────────────────────────────────────────────────┘
```

**注意 ① 和 ② 是两条完全不同的通路**：
- ② 只是决定"要生成多少行"（张量的行数）。
- ① 才是"生成什么内容"（通过注意力影响每一步的 velocity）。

把这两条通路分开看，剩下的一切都顺理成章。

---

## 2. 输入契约：prefix 与 semantic tokens 的确切形状

### 2.1 `synthesize()` 拿到什么

`pipeline.py:285-304`：

```python
def synthesize(self, semantic, *, cancelled=None):
    from .nar import synthesize
    ...
    result = synthesize(model, semantic.plan.prefix, semantic.tokens,
                        semantic.plan.request.seed, steps=self.generation_config.ode_steps,
                        context=self.generation_config.context, offload_ar=self.offload_ar,
                        cancelled=cancelled, on_progress=report)
    return result.detach().float().cpu().numpy()
```

三个入参：

| 参数 | 类型 | 内容 |
|---|---|---|
| `semantic.plan.prefix` | `list[int]` | 文字条件：`[EOD] + 指令 + [Tags]风格 + [Lyrics]歌词 + [ABC_START] + ABC + [ABC_END, MUSIC_START]` |
| `semantic.tokens` | `list[int]` | Stage 2 生成的 semantic codec token（**已减掉 `CODEC_OFFSET`**） |
| `seed` | `int` | 用于抽取噪声 |

### 2.2 prefix 的末尾一定是 `MUSIC_START`

`protocol.py:115-126`：

```python
def token_prefixes(request, tokenizer, abc_ids=None):
    base = [EOD] + tokenizer.encode(request.text())
    ...
    return base + [ABC_START] + abc_ids + [ABC_END, MUSIC_START]
```

所以：

```
prefix = [EOD, "Generate a chord-annotated...", "\n[Tags]\n", "pop rock, 120bpm",
          "\n[Lyrics]\n", "Verse 1...", ABC_START, <ABC tokens...>, ABC_END, MUSIC_START]
                                                              ▲                       ▲
                                                     乐谱开始              音乐开始（Stage 2 从这之后吐 token）
```

### 2.3 `semantic.tokens` 恰好是 MUSIC_START 与 MUSIC_END **之间**的那些 token

`pipeline.py:283`：

```python
return SemanticResult(plan, [int(t) - CODEC_OFFSET for t in ids], timing, truncated)
```

`ids` 来自 `sampling.py` 的 `generate_tokens`，返回值是 `history`。看 `sampling.py:119-127`：

```python
token = int(next_id.item())
...
if token == end:              # end = MUSIC_END (sampling.py:104)
    eos = True
    break                     # ← 直接 break，没有 append
history.append(token)
```

> **关键细节：终止符 `MUSIC_END` 本身不会被放进 `history`。**
> 所以 `semantic.tokens` = 严格位于 `MUSIC_START` 与 `MUSIC_END` 之间的 semantic token，不含两端。

减掉 `CODEC_OFFSET`（`protocol.py:10`，`CODEC_OFFSET = 151853`）是为了把它们变回 0..32767 的"裸"语义 id；在 `nar.py` 里会再加回去。

---

## 3. ★ 1 token = 1 frame：三重证明

### 证明 1：噪声张量的形状由 `len(codec)` 决定

`nar.py:45-47`：

```python
generator = torch.Generator(device="cpu").manual_seed(int(seed))
noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)
return [Chunk(prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END], noise[a:b])
        for a, b in ranges]
```

`len(codec)` 个 token → `(len(codec), 64)` 的噪声 → `len(codec)` 行。

> **行数 = token 数 = 帧数。** 64 维来自 VAE 的 `latent_dim`（`modeling_vae.py:292`）。

### 证明 2：token 切片和噪声切片用的是**同一个** `[a:b]`

上面那行里，`codec[a:b]` 和 `noise[a:b]` 是同一个区间。所以：

```
codec token:  c₀  c₁  c₂  c₃  ...  c_{N-1}
帧号:         0   1   2   3  ...   N-1
噪声行:        0   1   2   3  ...   N-1
```

索引天然一一对应，**不是事后对齐的，是构造时同一行代码保证的**。

### 证明 3：AR 段里的语义 token 数量 = 该 chunk 的帧数

`nar.py:47`：

```python
Chunk(prefix + [value + CODEC_OFFSET for value in codec[a:b]] + [MUSIC_END], noise[a:b])
```

设该 chunk 覆盖 `n = b - a` 帧，则它的 AR 段是：

```
[ prefix_tokens 个 ][ n 个 semantic token ][ MUSIC_END ]
```

正好 `n` 个语义 token 对应 `n` 帧。

### 帧的时间含义

VAE 压缩比 1920（`modeling_vae.py:292`），采样率 48000：

```
帧率 = 48000 / 1920 = 25 帧/秒     →  每帧 = 40ms
```

所以 `len(semantic.tokens)` 个 token = `len(semantic.tokens) × 40ms` 的音乐。

> **结论：是的，一个 semantic token 对应一个 64 维声学帧（40ms）。这个关系是 YuE2 的"时间轴公约"，Stage 2 和 Stage 3 都遵守它。**

---

## 4. ★ 关键澄清：token 不是"喂进去解码"的

这里有一个非常常见的误解需要先拔掉：

> ❌ 误解："把 semantic token 喂给网络，网络输出对应的帧。"
> ✅ 事实：帧**不是**从 token 解码出来的。帧是从**纯高斯噪声**解出来的。

看 `nar.py:180`：

```python
state = self.chunk.noise.to(device=self.device, dtype=self.dtype)   # x_1 = 纯噪声
```

`state` 的**初值**完全来自噪声，**不含任何 token 信息**。token 信息在别的地方起作用。

那 token 在哪起作用？**在 velocity 网络的输入里，通过注意力进入。**

```
                ┌──────────────┐
   x_t (噪声) ──►│              │
   t       ────►│  v_θ 网络     │──► v_θ(x_t, t)  ──► 积分 32 步 ──► 声学 latent
   位置     ────►│              │
                └──────┬───────┘
                       │  ← 注意力读入
                ┌──────┴───────┐
                │  AR KV cache │  ← prefix(歌词/风格/ABC) + 本 chunk 的 semantic token
                └──────────────┘
```

所以：

| | token 的作用 |
|---|---|
| ❌ | 不是"token → 帧"的解码映射 |
| ✅ | 是"条件"：通过注意力改变速度场，从而改变从噪声出发的**轨迹终点** |

**这正是 flow matching 的标准范式**：噪声是随机的，条件是"往哪走"的指引。

---

## 5. 噪声从哪里来

`song_chunks`（`nar.py:34-49`）：

```python
generator = torch.Generator(device="cpu").manual_seed(int(seed))
noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)
```

三个要点：

1. **CPU 上、固定 generator、FP32** —— 保证跨设备（CUDA/CPU/MPS）可复现。
2. **一次性抽完整张**（`[N, 64]`），再按 chunk 切 `noise[a:b]`。
   > 为什么不在 chunk 内部抽？因为那样"切块"和"不切块"会得到不同的噪声实现，破坏复现性。`nar.py` 文件头明确说 *"The reference 32-step midpoint solver, full-song CPU FP32 noise draw ... are preserved."* 先抽完整张再取视图，切块与否噪声完全一致。
3. **噪声是唯一的随机源**。给定 (prefix, semantic tokens, seed)，整个 Stage 3 是**确定性**的。

> 这一点很重要：**同样的语义 token + 同样的 seed → 同样的音频。** 反过来说，语义 token 变了，噪声起点没变，但轨迹变了 → 音频变了。这就是"条件起作用"的物理含义。

---

## 6. 三套"位置"系统（最容易搞混的地方）

初读 `nar.py` 很容易在这里绕晕。代码里同时存在**三种位置**，各有各的用途：

| # | 位置系统 | 是什么 | 代码 | 取值范围 |
|---|---|---|---|---|
| ① | **RoPE 绝对位置** | Transformer 序列里的下标，AR 和 NAR 拼在一条序列上 | `nar.py:122` | AR: `0..ar_len-1`；NAR: `ar_len..ar_len+nar_len-1` |
| ② | **latent_pos_embed 局部位置** | NAR 帧在**本 chunk 内**的序号（正弦嵌入，不可学习） | `nar.py:124-125` | `0..nar_len-1`（0 号是 padding 占位） |
| ③ | **全局帧号** | 这一帧是整首歌的第几帧 | 无显式代码 | 由 chunk 切片 `a` 隐含决定 |

### ① RoPE 绝对位置

`nar.py:122-123`：

```python
positions = torch.arange(self.ar_length, self.ar_length + self.nar_length, device=self.device)[None]
self.cos, self.sin = model.model.rotary_emb(positions)
```

NAR 帧的 RoPE 位置**接在 AR 段之后**，和训练时 `nar_velocity` 里的
`position_ids = torch.arange(S)`（`modeling_yue2.py:688`）完全一致。

### ② latent_pos_embed：chunk 内的局部序号

`nar.py:124-125`：

```python
local = torch.arange(self.nar_length, device=self.device).clamp(max=model.config.max_latent_frames - 1)
self.pos_emb = model.latent_pos_embed(local)[None]
```

`AudioPositionEmbedding`（`modeling_yue2.py:334-349`）是**不可学习的正弦位置嵌入**：

```python
pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)
```

作用：告诉 NAR 分支"你现在是本 chunk 的第几帧"，从而知道自己在**局部时间轴**上的位置（用来和语义 token 对齐）。

### ③ 全局帧号

**代码里没有显式的全局帧号嵌入。** 全局位置只通过"这一 chunk 装的是哪一段语义 token"隐式体现。

> ⚠️ 这个观察在多 chunk 时有后果，见 [§16](#16-观察多-chunk-下的位置编码)。

### 为什么要分两套？

因为 NAR 帧同时需要两种位置感：
- **局部**（②）：和本 chunk 的语义 token 一一对应（第 i 帧 ↔ 第 i 个语义 token）。
- **在序列中的位置**（①）：让 Transformer 知道自己在一条长序列里，注意力才能建立合理的相对关系。

---

## 7. chunk 切分回顾

`nar.py:44`：

```python
ranges = chunk_ranges(len(codec), len(prefix), int(context))
```

`protocol.py:141-145`：

```python
def chunk_ranges(frames, prefix_tokens, context=CONTEXT):
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        raise ValueError("Empty codec or prefix leaves no acoustic context")
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]
```

详细的推导见 [`tutorial/chunk.md`](./chunk.md)。这里只记住结论：

- 一帧要占**两个**序列位置（1 个 AR 语义 token + 1 个 NAR latent）。
- `size = (24576 - prefix_tokens - 3) // 2`。
- **普通长度的歌（< ~8 分钟）只会切出 1 个 chunk**，此时"多 chunk 的一切烦恼"都不存在。

---

## 8. `CachedNAR`：每个 chunk 一次 AR prefill

`nar.py:102-127` 是整个 Stage 3 的核心类。它的 docstring 一句话点题：

```python
class CachedNAR:
    """One original acoustic chunk; AR prefix KV is invariant during the ODE."""
```

> **"AR prefix KV is invariant during the ODE"** —— ODE 跑了 32 步，但 AR 部分一次都不用重算。

### 8.1 初始化做三件事

```python
self.ar_length, self.nar_length = len(chunk.ar_tokens), len(chunk.noise) + 2   # nar.py:114
...
self.visible_length = min(chunk.nar_cond_end, self.ar_length) if chunk.nar_cond_end else self.ar_length  # nar.py:121
positions = torch.arange(self.ar_length, self.ar_length + self.nar_length, device=self.device)[None]      # nar.py:122
self.cos, self.sin = model.model.rotary_emb(positions)                                                  # nar.py:123
local = torch.arange(self.nar_length, device=self.device).clamp(max=model.config.max_latent_frames - 1)  # nar.py:124
self.pos_emb = model.latent_pos_embed(local)[None]                                                       # nar.py:125
self.cache = []
self._prefill()                                                                                          # nar.py:127
```

注意 `nar_length = len(chunk.noise) + 2`：**多出的 2 是左右各一个 padding 槽位**（`LATENT_START` / `LATENT_END` 的位置），和 `modeling_yue2.py:642` 的注释一致：

```
NAR 段: [ LATENT_START ] [ frame a ] ... [ frame b-1 ] [ LATENT_END ]
             1                n 帧                        1
```

### 8.2 `_prefill`：把 AR 段跑一遍，存下每层的 K/V

`nar.py:132-149`：

```python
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

逐行读：

| 行 | 含义 |
|---|---|
| `ids` | 本 chunk 的 AR 段：`prefix + semantic tokens + MUSIC_END` |
| `backbone.embed_tokens(ids)` | 文本/语义 token → hidden |
| `layer.self_attn` | ★ **AR 专家**（AR 专用权重，见 §10） |
| `causal=True` | AR 段内部因果注意力 |
| `self.cache.append(cached)` | ★ **每层存下 K/V**，NAR 阶段要读它 |
| `layer.mlp` | AR 专家的 MLP |

**这一步跑完，歌词、风格、ABC 乐谱、semantic token 已经被"编码"进每层的 K/V 里了。** 这就是条件被"记住"的地方。

### 8.3 `nar_cond_end`：NAR 能看到多少 AR

`nar.py:121`：

```python
self.visible_length = min(chunk.nar_cond_end, self.ar_length) if chunk.nar_cond_end else self.ar_length
```

- `nar_cond_end == 0`（`song_chunks` 不设，默认）→ NAR 能看到**全部** AR 位置。
- `nar_cond_end > 0` → NAR 只能看到位置 `< nar_cond_end` 的 AR 内容。

这对应 `modeling_yue2.py:676-680` 的 "codec dropout / text-only" 训练模式：

```python
if nar_cond_end > 0:
    # Codec dropout: NAR only sees positions < nar_cond_end (text) + NAR
    text_k = torch.zeros(1, 1, S, device=device)
    text_k[0, 0, :nar_cond_end] = 1.0
    mask = (ar_q * ar_k * causal) + (nar_q * text_k) + (nar_q * nar_k)
```

> **这个开关的存在，本身就是"AR KV 是唯一条件通道"的最强证据。**
> 如果条件是"直接喂进网络"，就不需要"限制 NAR 能看多少 AR"这种机制。

---

## 9. ★ `velocity` 的完整数据流：v_θ 的 5 个输入

`nar.py:151-167` 是全文最关键的 15 行：

```python
@torch.inference_mode()
def velocity(self, state, raw_t):
    model = self.model
    if tuple(state.shape) != tuple(self.chunk.noise.shape):
        raise ValueError("ODE state shape changed")
    x_nar = F.pad(state, (0, 0, 1, 1))                    # ① [n,64] → [n+2,64]
    shifted = model._shift_t_value(raw_t, self.device, self.dtype)
    x = model.vae2llm(x_nar[None])                          # ② 64 → hidden
    x = x + model.time_embedder(shifted.expand(self.nar_length))[None]   # ③ + 时间
    x = x + self.pos_emb                                    # ④ + 位置
    for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)  # ⑤ NAR 专家
        k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))   # ★★ 拼上 AR 的 K/V
        h = self._attention(q[0], k, v)                          # ★★ 注意力读条件
        x = x + layer.nar_self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
    return model.llm2vae(model.model.norm(x))[0, 1:-1]           # ⑥ hidden → 64，切掉 padding
```

### 逐行拆解

**① 补 padding**

```python
x_nar = F.pad(state, (0, 0, 1, 1))
```

`F.pad` 的 pad 顺序是 `(最后一维左, 最后一维右, 倒数第二维左, 倒数第二维右)`。所以 `(0,0,1,1)` = 在**帧维度**（第 0 维）左右各补 1 帧，特征维度不补。`[n, 64] → [n+2, 64]`。

这两个 padding 槽位对应 `LATENT_START` / `LATENT_END` 的位置（训练时它们的 `x_t` 被设为 0，见 `modeling_yue2.py:651-652`）。

**② 升维：`vae2llm`**

```python
x = model.vae2llm(x_nar[None])     # Linear(latent_dim=64 → hidden_size=2048)
```

`modeling_yue2.py:472`：`self.vae2llm = nn.Linear(config.latent_dim, config.hidden_size)`。

**③ 加时间嵌入**

```python
x = x + model.time_embedder(shifted.expand(self.nar_length))[None]
```

`TimestepEmbedder`（`modeling_yue2.py:312-331`）：正弦频率嵌入 → MLP。所有 NAR 位置共享同一个 `t`。

**④ 加位置嵌入**

```python
x = x + self.pos_emb              # [1, nar_len, hidden]
```

**⑤ ★★ 核心：NAR 专家 + AR 的 K/V**

```python
q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))
h = self._attention(q[0], k, v)
```

把 **AR 段的 K/V 拼在 NAR 段的 K/V 前面**，然后让 NAR 的 query 对全体做注意力：

```
K = [ ar_k (AR 专家算的，含歌词/风格/ABC/语义 token) | k (NAR 专家算的，当前帧) ]
V = [ ar_v                                                     | v ]
Q = [ q  (NAR 专家算的，当前帧)                                ]

        ┌──────────────┐
 歌词 ──►│              │
 风格 ──►│   AR 段的     │──── K/V ────┐
 ABC  ──►│  K/V (cache)  │             │
语义tok─►│              │             ▼
        └──────────────┘      ┌──────────────────┐
                               │  NAR 的 query      │
当前噪声帧 x_t ──► vae2llm ──►│  读 AR 的 K/V      │──► v_θ
时间 t ──────► time_emb ────►│  + 读同 chunk 帧    │
位置     ──────► pos_emb ────►└──────────────────┘
```

**⑥ 出速度**

```python
return model.llm2vae(model.model.norm(x))[0, 1:-1]
```

`llm2vae: Linear(hidden → 64)`，然后 `[0, 1:-1]` 切掉两个 padding 槽位 → `[n, 64]`。

### v_θ 的 5 个输入汇总

| # | 输入 | 来源 | 作用 | 代码 |
|---|---|---|---|---|
| 1 | `x_t` 当前噪声状态 | `vae2llm` | 当前位置"已经长出了什么" | `nar.py:156,158` |
| 2 | `t` 时间 | `time_embedder` | 流匹配进度（现在有多噪） | `nar.py:157,159` |
| 3 | 局部帧位置 | `latent_pos_embed` | 本 chunk 内是第几帧 | `nar.py:124-125,160` |
| 4 | **AR 上下文** | **attention → AR KV** | **歌词/风格/ABC/语义 token** | `nar.py:163-164` |
| 5 | 同 chunk 其他帧 | NAR→NAR 双向注意力 | 局部时序连贯性（颤音/滑音等） | `nar.py:164` |

> **你的问题"这个计算过程应该受到 lyrics/genre/token 的引导"——答案是第 4 项，它真实存在，机制就是这一行 `torch.cat((ar_k, k[0]))`。**

---

## 10. MoT 双专家：AR expert 与 NAR expert

`modeling_yue2.py:227-243`，`DecoderLayer` 里存了**两套**权重：

```python
class DecoderLayer(nn.Module):
    """Transformer layer with full MoT: dual attention projections + dual MLP."""

    def __init__(self, config: YuE2Config):
        super super().__init__()
        # AR attention path
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        # NAR attention path (separate Q/K/V/O + layernorms)
        self.nar_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.nar_self_attn = Attention(config)
        # AR MLP path
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)
        # NAR MLP path
        self.nar_pre_mlp_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.nar_mlp = MLP(config)
```

| | AR expert | NAR expert |
|---|---|---|
| Attention | `self_attn` | `nar_self_attn` |
| QKV 投影 | `q_proj/k_proj/v_proj` | 另一套 `q_proj/k_proj/v_proj` |
| O 投影 | `o_proj` | 另一套 `o_proj` |
| Pre-LN | `input_layernorm` | `nar_input_layernorm` |
| MLP | `mlp` | `nar_mlp` |
| Post-LN | `post_attention_layernorm` | `nar_pre_mlp_layernorm` |
| 任务 | 预测下一个 token（logits） | 预测速度场（velocity） |

**为什么需要两套？** 因为两个任务的函数形式完全不同：
- AR 分支要输出"词表上的下一 token 分布"。
- NAR 分支要输出"64 维连续空间里的速度"。

共用一套权重会互相干扰。MoT（Mixture-of-Transformers）的思路是：**同一个 backbone 层里放两个专家，按 token 类型路由**。

路由发生在 `modeling_yue2.py:256-295`：

```python
if ar_mask is not None:
    mask_4d = ar_mask.unsqueeze(-1).unsqueeze(-1)
    ln_ar  = self.input_layernorm(x)
    ln_nar = self.nar_input_layernorm(x)
    q_ar, k_ar, v_ar = self.self_attn.project_qkv(ln_ar, cos, sin)
    q_nar, k_nar, v_nar = self.nar_self_attn.project_qkv(ln_nar, cos, sin)
    # Merge Q/K/V per-position: AR positions use AR projections, NAR use NAR
    query = torch.where(mask_4d, q_ar, q_nar)
    key   = torch.where(mask_4d, k_ar, k_nar)
    value = torch.where(mask_4d, v_ar, v_nar)
    ...
    core_out = sdpa(query, key, value, attn_mask=attention_mask)
    o_ar  = self.self_attn.o_proj(core_out)
    o_nar = self.nar_self_attn.o_proj(core_out)
    h = torch.where(mask_3d, o_ar, o_nar)
    x = x + h
    ar_out  = self.mlp(self.post_attention_layernorm(x))
    nar_out = self.nar_mlp(self.nar_pre_mlp_layernorm(x))
    mlp_out = torch.where(mask_3d, ar_out, nar_out)
```

**推理时的 `CachedNAR` 就是把这套路由拆成了两次前向：**
- `_prefill` 走纯 AR 路径（`ar_mask = None` 的 else 分支）。
- `velocity` 走纯 NAR 路径，并手工把 AR 的 K/V 拼上去。

**这正是把"联合前向"改写成"预填充 + 只算 NAR"的内存优化。**

---

## 11. 注意力掩码的 4 条规则

训练时的掩码定义在 `modeling_yue2.py:668-685`：

```python
# 3. Build hybrid attention mask [B, 1, S, S]
# AR→AR: causal, NAR→AR: full, NAR→NAR: bidirectional, AR→NAR: blocked
ar_q = ar_mask.unsqueeze(2).float()
ar_k = ar_mask.unsqueeze(1).float()
nar_q = nar_mask.unsqueeze(2).float()
nar_k = nar_mask.unsqueeze(1).float()
causal = torch.tril(torch.ones(S, S, device=device))

if nar_cond_end > 0:
    text_k = torch.zeros(1, 1, S, device=device)
    text_k[0, 0, :nar_cond_end] = 1.0
    mask = (ar_q * ar_k * causal) + (nar_q * text_k) + (nar_q * nar_k)
else:
    mask = (ar_q * ar_k * causal) + (nar_q * ar_k) + (nar_q * nar_k)
attn_mask = mask.unsqueeze(1)
attn_mask = attn_mask.masked_fill(attn_mask == 0, float("-inf")).masked_fill(attn_mask > 0, 0.0)
```

| 规则 | 含义 | 物理意义 |
|---|---|---|
| **AR→AR: causal** | 语义 token 只看它前面的 token | 保持自回归 LM 的行为不变（和 Stage 2 完全一致） |
| **NAR→AR: full** | ★ 每一帧都能读**所有** AR token | **条件注入通道** |
| **NAR→NAR: 双向** | 帧之间互相可见 | 局部时序连贯性 |
| **AR→NAR: blocked** | 语义 token 看不到声学帧 | 保证 Stage 2 的 AR 行为不被声学污染（可并行训练 AR + NAR） |

> **NAR→AR: full 是全部设计的关键。** 它保证：
> - 每一帧都能看到歌词（"这一秒该唱哪个字"）。
> - 每一帧都能看到风格标签（"该用什么音色/配器"）。
> - 每一帧都能看到 ABC 乐谱（"现在是什么和弦/什么音高"）。
> - 每一帧都能看到对应的 semantic token（"这一帧的音乐内容"）。

而 **AR→NAR: blocked** 保证了两件事：
1. Stage 2 的 AR 行为和 Stage 3 的存在完全无关（`generate_semantic` 不需要加载 VAE）。
2. AR 和 NAR 可以**在同一个 forward 里联合训练**（一次前向同时算 LM loss 和 flow-matching loss），这是 MoT 架构的训练效率来源。

---

## 12. 推理实现与训练参考实现的等价性（已数值验证）

`modeling_yue2.py:608-700` 的 `nar_velocity` 是**训练时的参考实现**（一次联合前向）。
`nar.py` 的 `CachedNAR` 是**推理时的优化实现**（预填充 + 只算 NAR）。

两者应该数学等价。实测验证（随机初始化的小模型，`hidden_size=64`，2 层）：

```
$ python3 /tmp/verify_nar.py
ref shape (5, 64) inf shape (5, 64)
max abs diff : 1.2433156371116638e-05
ref  scale   : 0.2389100044965744
relative err : 5.204117042012513e-05
```

**相对误差 ~5e-5，纯 FP32 累加顺序差异。** 结论：`CachedNAR` 是参考实现的精确重写。

等价性来自两条观察：

1. **AR 侧独立**：AR 位置只 attend AR（causal），而 AR→NAR 被屏蔽。所以 AR 的每层 hidden state 与 NAR 存在与否**无关**。→ 可以拆开预计算。
2. **NAR 侧等价**：NAR query 看到的 K/V 集合 = {AR 段的 K/V（AR 专家算）} ∪ {NAR 段的 K/V（NAR 专家算）}，这正是 `torch.cat((ar_k, k[0]))` 构造的东西。

> 顺带一提：`_prefill` 里那个 `.clone()` 注释（`nar.py:141-145`）也很讲究——如果 `visible_length != ar_length`，切片 `k[0, :visible_length]` 会**持有整块 storage**，导致看不见的 codec token 的显存不释放。clone 切断这个引用。

---

## 13. ODE 求解器细节

`nar.py:169-198`：

```python
@torch.inference_mode()
def solve(self, steps=32, cancelled=None, on_progress=None):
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

### 13.1 方向：从噪声走向数据

```
step 0:  t = 1.0    (纯噪声)
step 31: t = 0.03125
```

积分方向是 `t: 1 → 0`，更新式 `state = state - v_θ * dt`。也就是 `v_θ` 直接指向"数据方向"，我们逆着 t 往前走。

### 13.2 midpoint（Heun 二阶）法

每步算两次 velocity：

```python
first = self.velocity(state, raw)      # 在 t 处估速度
mid   = state - first * (dt / 2)       # 先走半步到 t - dt/2
state  = state - self.velocity(mid, raw_mid) * dt   # 在中点重新估速度，走完整步
```

比 Euler（每步 1 次 velocity）精度高，代价是 2 倍计算。

**总计算量**：`32 步 × 2 次 velocity × 每个 chunk`。整首歌只有 1 个 chunk 时，就是 64 次前向。

### 13.3 `logit` / `sigmoid` 的往返

```python
raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
...
shifted = model._shift_t_value(raw, self.device, self.dtype)
```

`_shift_t_value`（`modeling_yue2.py:603-606`）：

```python
def _shift_t_value(self, t_value, device, dtype):
    t_sig = torch.sigmoid(torch.tensor(t_value, dtype=dtype, device=device))
    shift = self.config.timestep_shift
    return shift * t_sig / (1 + (shift - 1) * t_sig)
```

所以流程是：`t → logit(t) → clamp → sigmoid → shift`。`timestep_shift` 默认是 `1.0`（`modeling_yue2.py:96`），此时 shift 是恒等变换：

```
shift * s / (1 + (shift-1)*s) = s / (1 + 0) = s
```

> **为什么要绕这一圈 `logit → sigmoid`？**
> 因为 `t=1.0` 时 `logit(1) = +inf`。`clamp(-20, 20)` 把无穷变成 20，`sigmoid(20) ≈ 0.99999999794`。这样在 FP32 下既避免了 `inf`，又保持了与参考实现的数值一致。
> 换句话说：**这个"绕圈"是刻意的数值稳定性处理，不是 bug。**

### 13.4 其它

- `steps` 来自 `self.generation_config.ode_steps`（`protocol.py:48`，默认 32）。
- `protocol.py:54` 强制 `ode_method == "midpoint"`、`context == CONTEXT`，其他值直接报错。
- `cancelled()` 在每步和半步处检查，支持中途取消。
- `on_progress(step+1, steps)` 在**提交**每步后调用，不做 device 同步（`nar.py:172-176` 的 docstring 明确说明）。
- 最后检查 `torch.isfinite(result).all()`，出现 NaN/Inf 直接抛 `FloatingPointError`。

---

## 14. ★★ 条件从哪来：歌词/风格/语义 token 如何"影响"速度场

现在把前面所有零件拼起来，回答你的核心问题。

### 14.1 完整的信息流

```
【Stage 1/2 的产物】                             【Stage 3 的消费方式】
┌──────────────────────────────────┐
│ prefix:                          │
│  [EOD]                           │
│  指令 "Generate a chord-..."     │──┐
│  [Tags] pop rock, 120bpm         │──┤  歌词 + 风格 + 乐谱
│  [Lyrics] Verse 1...             │──┤
│  [ABC_START] C Am F G | ...      │──┤
│  [ABC_END]                       │──┤
│  [MUSIC_START]                   │──┤
└──────────────────────────────────┘  │
                                      ├──► AR 段 = prefix + 本 chunk 的语义 token + MUSIC_END
┌──────────────────────────────────┐  │            │
│ semantic tokens                   │──┘            │
│  c₀ c₁ c₂ ... c_{N-1}            │  (同一 chunk) │
└──────────────────────────────────┘               │
                                                   ▼
                                    ┌──────────────────────────────┐
                                    │  _prefill()  (AR 专家, causal)│
                                    │  歌词/风格/ABC/语义 → 每层 K/V │
                                    └──────────────┬───────────────┘
                                                   │ self.cache
                                                   ▼
   噪声 x₁ [n,64] ──ODE 32步──►  ┌──────────────────────────────────┐
                                  │  velocity():                    │
                                  │   x = vae2llm(x_t)               │
                                  │   x += time_emb(t)              │
                                  │   x += pos_emb(局部帧号)         │
                                  │   q,k,v = NAR专家(x)             │
                                  │   k,v = cat(AR的KV, NAR的KV)  ★  │
                                  │   h = attention(q, k, v)         │
                                  │   → llm2vae → v_θ [n,64]        │
                                  └──────────────────────────────────┘
                                                   │
                                                   ▼
                                          声学 latent [n,64]
```

### 14.2 三种条件，三条不同的注入路径

| 条件 | 类型 | 注入路径 | 影响的层次 |
|---|---|---|---|
| **歌词**（`[Lyrics]`） | 文本 token | AR K/V → NAR 注意力 | 节奏、发声时机、段落结构 |
| **风格**（`[Tags]`） | 文本 token | AR K/V → NAR 注意力 | 音色、配器、能量、混响 |
| **ABC 乐谱** | 文本 token | AR K/V → NAR 注意力 | 和弦、音高、旋律轮廓 |
| **semantic token** | 离散 token | AR K/V → NAR 注意力 | 该 40ms 的"音乐内容"（节奏型/织体/演唱方式） |
| **当前噪声 x_t** | 连续 | `vae2llm` 直接变换 | 局部时序一致性 |
| **同 chunk 的其他帧** | 连续 | NAR→NAR 双向注意力 | 颤音/滑音/连奏等细节 |
| **时间 t** | 标量 | `time_embedder` | 去噪阶段（早期定结构，后期修细节） |

### 14.3 为什么"条件"必须走注意力，而不能是"加法"

考虑：如果把 semantic token 的 embedding 直接加到帧的输入上，会遇到几个问题：

1. **维度不匹配**：semantic token 是 184704 维词表里的离散 id，帧是 64 维连续向量。
2. **长度不匹配**：整首歌 N 个 token 对 N 帧，倒是长度一致，但每一帧只该"看到"自己的那一个 token，加法无法表达"这一帧对应第 5 个 token"这种对齐关系。
3. **信息容量**：加法只能"注入"，不能"查询"。注意力天然是 query-key 的匹配操作，正好表达"第 i 帧去问'现在该是什么'"。

而注意力方案完美地解决了这三点：
- 投影到同一个 hidden 空间；
- 每个 NAR 位置都是一次独立的 query，可以"问"任意 AR 位置；
- K/V 的内容由 AR 专家编码，是**任务相关**的表示（"对声学生成有用的语义"）。

### 14.4 语义 token 与帧的对齐由谁保证？

这是设计里最微妙的一点，值得单独说。

**代码层面的事实**：
- 局部位置嵌入（§6②）给 NAR 帧 i 的是**chunk 内序号** `i+1`。
- RoPE 位置（§6①）给 NAR 帧 i 的是 `ar_len + i + 1`。
- 语义 token c_j 的 RoPE 位置是 `prefix_len + j`。

NAR 帧 i 与语义 token c_j 的**相对距离** = `(ar_len + i + 1) - (prefix_len + j)` = `(prefix_len + n + 1 + i + 1) - (prefix_len + j)` = `n + 2 + i - j`。

对 j = i（正确对齐），距离是常数 `n + 2`；对 j = i+1，距离是 `n + 1`。**所以相对位置确实随 (i-j) 变化**——RoPE 可以编码"我比这个语义 token 晚/早多少帧"。

因此模型有条件学出一个"按帧对齐"的注意力模式。

> **诚实说明**：具体的对齐策略是训练出来的，藏在权重里，代码本身不规定。上面给出的是**机制层面**的说明：位置信号存在且随帧偏移变化，使得"第 i 帧 attend 第 i 个语义 token"这种模式是可学的。这不是我能从代码里读出来的定理，而是设计上的必要条件 + 训练结果。

### 14.5 一个直接的推论

**`nar_cond_end` 开关的存在，是"AR KV 是条件通道"的铁证。**

如果条件是通过"加法"注入的，就不需要"限制 NAR 能看多少 AR 前缀"这种机制。而这个机制存在，且在训练时以 "codec dropout / text-only" 的形式使用（`modeling_yue2.py:676-680`），说明：
- 训练时**故意**让模型学会"有时只能靠文字条件生成"，增强鲁棒性；
- 同时也说明 codec token 的条件是**通过 AR K/V 通道**送达的，否则限制可见性毫无意义。

---

## 15. 思想实验：换掉语义 token 会发生什么

假设你保持 prefix（歌词/风格/乐谱）和 seed 不变，只把 semantic token 换掉：

| 变化 | 结果 |
|---|---|
| 噪声初值 `x₁` | **完全相同**（噪声只由 `len(codec)` 和 `seed` 决定） |
| AR K/V | **不同**（semantic token 换了） |
| 每一步的 `v_θ` | **不同** |
| 最终 latent | **不同** |
| 最终音频 | **不同** |

这正是"条件引导"的完整含义：**同样的起点，不同的指引，走向不同的终点。**

反过来，如果你换 seed 但保持 token 不变：噪声初值不同，但 AR K/V 完全一样 → 得到**同一首歌的另一个"表演版本"**（不同的音色细节/噪声纹理，但内容一致）。

> 这也是为什么 `seed` 同时被 Stage 2（采样）和 Stage 3（噪声）使用 —— 但作用点完全不同。

---

## 16. 观察：多 chunk 下的位置编码

这一节记录一个从代码里能直接推出的现象，**对绝大多数使用场景无影响**，但值得知道。

设 prefix 长度 P，chunk 大小 n（除最后一块外都相等）：

```
ar_length(chunk k) = P + n + 1        ← 所有满块都一样
```

于是 `nar.py:122` 给出的 NAR RoPE 位置：

```
chunk 0 的 NAR 帧 i:  P + n + 1 + i
chunk 1 的 NAR 帧 i:  P + n + 1 + i      ← 完全相同！
```

**即：在多 chunk 情况下，不同 chunk 的 NAR 帧拥有完全相同的 RoPE 位置和完全相同的局部位置嵌入。** NAR 分支无法从位置编码上区分"第 0 块的第 10 帧"和"第 1 块的第 10 帧"。

区别只来自 **AR 段的内容不同**（第 0 块装的是语义 token 0..n-1，第 1 块装的是 n..2n-1）。也就是说：

> **在多 chunk 模式下，"现在唱到全曲第几分钟"这个信息完全由语义 token 的内容承载，而不是由位置编码承载。**

这其实和设计意图是自洽的——语义 token 序列本身就是全局时间轴。**语义内容就是时间轴**，位置编码只负责 chunk 内的局部对齐。

**影响范围**：多 chunk 只在 `frames > (24576 - P - 3) // 2` 时出现，按 25 帧/秒算约 **8 分钟以上**。普通长度的歌是单 chunk，不存在这个问题。

---

## 17. 常见误解与排查

| 误解 | 事实 | 证据 |
|---|---|---|
| "semantic token 被解码成帧" | 帧从噪声解出来；token 只是条件 | `nar.py:180` 初值是 `chunk.noise` |
| "NAR 只看文本，不看 codec" | 默认看全部 AR（含 codec） | `nar.py:121`，`nar_cond_end=0` 时 `visible_length = ar_length` |
| "ODE 一次算完" | 32 步 × 2 次 velocity | `nar.py:182-192` |
| "两个 chunk 的噪声独立抽" | 一次性抽完整张再切片 | `nar.py:45-47` |
| "帧位置编码是全局帧号" | 是 **chunk 内**局部序号 | `nar.py:124` `torch.arange(self.nar_length)` |
| "ODE 状态在 t=1 是纯噪声" | 是 `chunk.noise`，但第一步实际用 `sigmoid(20) ≈ 0.99999999794` | `nar.py:186` + clamp |
| "换 seed 会换首歌" | 换 seed 会换**音色/细节**，内容不变（Stage 3 阶段） | 噪声只影响初值 |

### 排查清单

| 症状 | 查什么 |
|---|---|
| latent 里全是 NaN/Inf | `nar.py:196-197` 会抛 `FloatingPointError`；往上查 dtype（应 BF16）和输入有限性 |
| 输出音频时长不对 | `len(semantic.tokens) × 40ms` vs `len(latents)`；两者应相等 |
| 每首歌声音都一样 | 检查 `seed` 是否真的传下去了（`nar.py:41-43` 强制整数） |
| 切块后和切块前结果不同 | 不应发生。`song_chunks` 先抽完整噪声就是为了保证这点；若不同，检查 `context` 参数 |
| 慢 | `steps=32` 是 2 次/step。`context` 不能调小（`protocol.py:54` 强制 `context == CONTEXT`） |

---

## 18. 速查表

### 术语对照

| 术语 | 含义 | 数量/位置 |
|---|---|---|
| prefix | 文字条件 token（指令+风格+歌词+ABC+MUSIC_START） | `protocol.py:115` |
| semantic token | Stage 2 输出的离散语义码 | `protocol.py:10` `CODEC_SIZE=32768` |
| frame | 40ms 音频的 64 维声学向量 | `modeling_vae.py:292` `latent_dim=64` |
| AR 段 | `prefix + codec[a:b] + MUSIC_END` | `nar.py:47` |
| NAR 段 | `LATENT_START + n 帧 + LATENT_END` | `nar.py:114` |
| AR expert | `self_attn` / `mlp` | `modeling_yue2.py:233-243` |
| NAR expert | `nar_self_attn` / `nar_mlp` | `modeling_yue2.py:236-243` |

### 关键常量

| 常量 | 值 | 位置 |
|---|---|---|
| 帧率 | 25 帧/秒（48000/1920） | `modeling_vae.py:292` |
| latent 维度 | 64 | `modeling_vae.py:292` |
| 语义码表大小 | 32768 | `protocol.py:10` |
| `CODEC_OFFSET` | 151853 | `protocol.py:10` |
| ODE 步数 | 32（midpoint，每步 2 次 velocity） | `protocol.py:48` |
| 上下文长度 | 24576 | `protocol.py:12` |
| `timestep_shift` | 1.0（恒等） | `modeling_yue2.py:96` |

### 相关调用链

```
pipeline.synthesize()                     pipeline.py:285
  └─ nar.synthesize()                     nar.py:227
       ├─ nar.song_chunks()               nar.py:34
       │    ├─ protocol.chunk_ranges()    protocol.py:141
       │    └─ torch.randn((len(codec),64))  nar.py:46
       └─ CachedNAR(model, chunk)         nar.py:102
            ├─ ._prefill()                nar.py:132   ← AR 专家，存 K/V
            └─ .solve()  (32 步 ODE)      nar.py:169
                 └─ .velocity()           nar.py:151   ← NAR 专家 + AR KV
```

### 一句话总结

> **Stage 3 用 `len(semantic_tokens)` 个 token 决定了要生成多少个 64 维帧（1:1，40ms 一帧），
> 但帧的"内容"不是从 token 解码出来的，而是从高斯噪声经 32 步 flow matching 积分出来的。
> token（连同歌词、风格、ABC 乐谱）作为"条件"，通过 `_prefill` 缓存的 AR K/V
> 被 NAR 分支的注意力读取，从而在每一步把速度场 `v_θ(x_t, t)` 拉向与条件一致的方向。
> 一句话：**token 决定"唱什么"，噪声决定"怎么唱"，注意力把前者送到后者那里。**

---

## 相关文档

- [`tutorial/chunk.md`](./chunk.md) —— chunk 切分、长度账本、`// 2` 和 `- 3` 的来历
- [`tutorial/decode.md`](./decode.md) —— Stage 4：64 维 latent → 48kHz 波形
- [`docs/generation.md`](../docs/generation.md) —— 端到端用法与产物
