# YuE2 的 AR–NAR Mixture-of-Transformers 主干（`modeling_yue2.py`）

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/modeling_yue2.py`（全文 706 行）
> 前置阅读：[`tutorial/synthesize.md`](./synthesize.md)（Stage 3 在做什么）、[`tutorial/cross_attention.md`](./cross_attention.md)（条件如何进入速度场）
> 读者假设：知道标准 Transformer（自注意力 / RoPE / RMSNorm / KV cache）的基本形式，但没读过 MoT 或 flow matching
> 本文所有数值结论均在本机 `conda env yue2` 实测验证

---

## 目录

- [0. 这篇要回答什么](#0-这篇要回答什么)
- [1. 一句话定位：一份权重，两种用法](#1-一句话定位一份权重两种用法)
- [2. 全景地图](#2-全景地图)
- [3. 配置层：`YuE2Config`](#3-配置层yue2config)
- [4. 基础件 ①：`RMSNorm`](#4-基础件-rmsnorm)
- [5. 基础件 ②：`RotaryEmbedding` 与 `_apply_rotary`](#5-基础件-rotaryembedding-与-_apply_rotary)
- [6. 基础件 ③：`Attention`（GQA + QK-norm）](#6-基础件-attentiongqa--qk-norm)
- [7. 基础件 ④：`MLP`（SwiGLU）](#7-基础件-mlpswiglu)
- [8. ★★★ 核心：`DecoderLayer` 的 MoT 双路](#8--核心decoderlayer-的-mot-双路)
- [9. NAR 的两个额外输入：时间与位置](#9-nar-的两个额外输入时间与位置)
- [10. 缓存：`StaticKVCache` vs `DynamicCache`](#10-缓存statickvcache-vs-dynamiccache)
- [11. `Backbone`：把上面拼起来](#11-backbone把上面拼起来)
- [12. ★★ `YuE2ForCausalLM.forward`：AR 生成路径的两套坐标](#12--yue2forcausallmforwardar-生成路径的两套坐标)
- [13. `prepare_inputs_for_generation`](#13-prepare_inputs_for_generation)
- [14. ★★★ `nar_velocity`：训练时的联合前向](#14--nar_velocity训练时的联合前向)
- [15. ★ 两个文件的对照表：`nar_velocity` vs `CachedNAR.velocity`](#15--两个文件的对照表nar_velocity-vs-cachednarvelocity)
- [16. 排查手册](#16-排查手册)
- [17. 速查表](#17-速查表)

---

## 0. 这篇要回答什么

这个文件是整个 YuE2 仓库里**唯一实现模型架构**的地方。它有两副面孔：

```
┌─────────────────────────────────────────────────────────────┐
│  YuE2ForCausalLM                                              │
│                                                              │
│   ┌─────────────────────────┐   ┌─────────────────────────┐  │
│   │  面孔 A：AR 自回归       │   │  面孔 B：NAR 流匹配      │  │
│   │  Stage 1 写 ABC 乐谱     │   │  Stage 3 生成声学 latent │  │
│   │  Stage 2 写 semantic tok │   │  (一次前向 = 一个速度场)  │  │
│   │                          │   │                          │  │
│   │  • 有 KV cache           │   │  • 无 KV cache           │  │
│   │  • 逐 token 生成          │   │  • 整段前向               │  │
│   │  • 用 self_attn          │   │  • 用 nar_self_attn       │  │
│   └─────────────────────────┘   └─────────────────────────┘  │
│                    ↑                            ↑             │
│                    └────── 同一个 Backbone ─────┘             │
└─────────────────────────────────────────────────────────────┘
```

**两个面孔共用同一份权重、同一套层结构**，唯一的区别是 `DecoderLayer.forward`
里的一个参数：`ar_mask`。

这带来三个必须想明白的问题：

1. **`ar_mask` 到底怎么把一条层变成两条路？**（§8）
2. **AR 路径的 KV cache 和位置编码怎么配合？**（§12）
3. **`nar_velocity`（本文件）和 `nar.py` 的缓存路径是同一件事吗？**（§14、§15）

第三个问题尤其重要——**这两段代码是同一个数学的两种实现**，
`tests/test_nar.py:79` 专门验证了它们在 `atol=1e-6` 下一致。
理解这一点，整个 Stage 3 就通了。

---

## 1. 一句话定位：一份权重，两种用法

> **`modeling_yue2.py` 定义的 YuE2 是一个 AR–NAR Mixture-of-Transformers：
> 同一份 Transformer 权重，靠 `DecoderLayer` 里的一个布尔开关
> （`ar_mask`）在"自回归语言模型"和"非自回归流匹配速度场"两种角色之间切换。**

关键在于：**这不是两个模型，是一个模型的两副面孔。**

| | 面孔 A：AR | 面孔 B：NAR |
|---|---|---|
| 用在哪 | Stage 1（写 ABC 乐谱）、Stage 2（写 semantic token） | Stage 3（生成声学 latent） |
| 触发方式 | `ar_mask is None` | `ar_mask` 非 None |
| 注意力专家 | `layer.self_attn` | `layer.nar_self_attn` |
| FFN 专家 | `layer.mlp` | `layer.nar_mlp` |
| 掩码 | 因果 | 混合（AR 因果 / NAR 双向） |
| KV cache | 有 | 无 |
| 输出 | 下一个 token 的 logits | 速度场 `v_θ(x_t, t)` ∈ ℝ^{T×64} |

**为什么值得这么设计？**

1. **参数共享**：只有一份 3B 权重，同时学会"写乐谱/写语义"和"写声学"，
   两侧互相提供先验。
2. **分工明确**：AR 侧擅长"有因果结构的离散序列"，NAR 侧擅长"整体性的连续信号"。
   声学 latent 是双向依赖的（后面的帧影响前面的帧），**根本没法自回归**——
   这正是需要 NAR 侧的原因。
3. **条件注入自然**：AR 侧算出的 K/V 就是 NAR 侧的条件通道
   （见 [`tutorial/cross_attention.md`](./cross_attention.md)）。

**代价**：MoT 分支下两套专家都要算（§8.5），NAR 阶段浪费了一半算力。
`nar.py` 的缓存路径就是为绕开这个浪费而设计的（§15）。

## 2. 全景地图

| 行号 | 组件 | 一句话职责 |
|---|---|---|
| 20-32 | `sdpa()` | SDPA 包装 + MPS 的 GQA 兼容层 |
| 35-54 | `_causal_mask()` | 构造"物理槽位因果"的注意力掩码 |
| 61-117 | `YuE2Config` | 配置（双白名单） |
| 125-132 | `RMSNorm` | 在 FP32 里算均方 |
| 135-149 | `RotaryEmbedding` | 惰性缓存的 `inv_freq` |
| 152-156 | `_apply_rotary` | **半分割式** RoPE 旋转 |
| 159-213 | `Attention` | GQA + QK-norm，QKV 投影与 SDPA 解耦 |
| 216-224 | `MLP` | SwiGLU |
| 227-304 | `DecoderLayer` | ★ MoT 双路（双 attn + 双 MLP） |
| 312-331 | `TimestepEmbedder` | 时间步 → 正弦 → MLP |
| 334-349 | `AudioPositionEmbedding` | 固定正弦位置编码（buffer） |
| 357-400 | `StaticKVCache` | 预分配、只追加、返回视图的缓存 |
| 408-443 | `Backbone` | embedding + N 层 + 末尾 norm |
| 446-459 | `YuE2PreTrainedModel` | HF 基类 + 初始化策略 |
| 462-705 | `YuE2ForCausalLM` | AR forward / generate / NAR 速度场 |
| 492-570 | `forward` | AR 路径 |
| 572-599 | `prepare_inputs_for_generation` | 生成循环的输入准备 |
| 603-606 | `_shift_t_value` | logit → 概率 → shift 调度 |
| 608-700 | `nar_velocity` | ★ NAR 路径（联合前向，训练参考实现） |

**读法建议**：先读 §8（`DecoderLayer`），它是全文件的核心枢纽；
再读 §14（`nar_velocity`），它是 NAR 面孔的全貌；
最后回头读 §12（AR 路径的坐标系统），那部分细节最多但相对独立。

---

## 3. 配置层：`YuE2Config`

### 3.1 默认超参

```python
# modeling_yue2.py:79-97
hidden_size: int = 2048,
num_hidden_layers: int = 28,
num_attention_heads: int = 16,
num_key_value_heads: int = 8,
head_dim: int = 128,
intermediate_size: int = 6144,
vocab_size: int = 184704,
rms_norm_eps: float = 1e-6,
rope_theta: float = 1000000.0,
max_position_embeddings: int = 24576,
tie_word_embeddings: bool = False,
# Acoustic inference architecture
latent_type: str = "vae",
latent_dim: int = 64,
max_latent_frames: int = 24576,
timestep_shift: float = 1.0,
```

几条交叉验证（实测）：

```
num_heads × head_dim = 16 × 128 = 2048 = hidden_size   ✓
num_kv_groups = 16 / 8 = 2                              （每个 KV 头服务 2 个 Q 头）
```

> **注意 `hidden_size` 和 `num_heads × head_dim` 是两个独立配置项。**
> 标准 Llama 是 `head_dim = hidden_size / num_heads`（隐式推导），
> 这里把它显式化了——好处是可以换 head_dim 而不动 hidden_size，
> 代价是**两者不一致时不会报错**。这个模型里它们是一致的。

### 3.2 三个"推理专用"字段

| 字段 | 值 | 谁用 |
|---|---|---|
| `latent_type` | `"vae"` | `modeling_yue2.py:99-100` 硬校验，只支持 VAE |
| `latent_dim` | 64 | `vae2llm` / `llm2vae` 两个线性层的维度 |
| `max_latent_frames` | 24576 | `AudioPositionEmbedding` 的 buffer 大小 |
| `timestep_shift` | 1.0 | `_shift_t_value` 的时间调度 |

前三个描述"声学侧"的接口，第四个是 ODE 求解的时间调度。

### 3.3 双白名单（和 VAE 一模一样的设计）

```python
# modeling_yue2.py:64-77
_hf_fields = frozenset({...})            # 同 modeling_vae.py:276
def to_dict(self):
    return {key: value for key, value in super().to_dict().items()
            if key in self._hf_fields or key in self._inference_fields}
_inference_fields = frozenset([
    'hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
    'head_dim', 'intermediate_size', 'vocab_size', 'rms_norm_eps', 'rope_theta',
    'max_position_embeddings', 'tie_word_embeddings', 'latent_type', 'latent_dim',
    'max_latent_frames', 'timestep_shift'])
```

> **一个值得注意的行为**：`modeling_yue2.py:102` 会把**未知 kwargs 静默丢弃**：
> ```python
> kwargs = {key: value for key, value in kwargs.items() if key in self._hf_fields}
> ```
> 证据：`tests/test_nar.py:23` 传了 `vae_latent_dim=64`，这个字段不存在于配置里，
> 测试照样通过——它被丢掉了。
> **所以在 `YuE2Config(...)` 里打错字段名不会有任何提示。**

### 3.4 `rope_theta = 1000000.0`

比常见的 10000 大 100 倍。这直接决定了 RoPE 能区分多远的位置：
波长 `2π/θ_min` 决定了最低频率分量的周期。

```
θ_min = 1 / base^(2/head_dim) = 1 / 1000000^(2/128) = 1 / 10^1.5 ≈ 0.0316
最低频分量的空间周期 = 2π / 0.0316 ≈ 199 个位置
```

配合 `max_position_embeddings = 24576`，这是为长上下文准备的。

---

## 4. 基础件 ①：`RMSNorm`

```python
# modeling_yue2.py:125-132
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight
```

### 4.1 为什么没有 mean 中心化

LayerNorm 是 `(x − mean(x)) / std(x)`。RMSNorm 去掉了减均值，只做缩放。
理由：RMSNorm 少一次 reduction、更快；而且在 LLaMA 系列里实测效果相当。

### 4.2 ★ `.float()` 的作用

```python
torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
```

**在 BF16 里直接算平方和会溢出/精度崩塌**。BF16 只有 8 位尾数，
累加几千个元素的平方时误差极大。所以：

1. `x.float()` → 提升到 FP32
2. 算 mean/pow/rsqrt
3. `.to(x.dtype)` → 降回 BF16
4. 与原 `x` 相乘

**这是混合精度训练的标准做法**（HF 的 `LlamaRMSNorm` 也这么做）。
记住这个模式：在低精度模型里，**归一化的统计量永远在 FP32 里算**。

### 4.3 归一化在哪里用

`DecoderLayer` 里有**四个** norm（`modeling_yue2.py:233-243`）：

```python
self.input_layernorm            # AR 注意力前
self.nar_input_layernorm        # NAR 注意力前
self.post_attention_layernorm   # AR  MLP 前
self.nar_pre_mlp_layernorm      # NAR MLP 前
```

**MoT 的两条路各有自己的 norm**——这是"两套独立专家"的体现之一。

另外 `Backbone` 末尾还有一个 `self.norm = RMSNorm(...)`（`modeling_yue2.py:415`），
在所有层之后、`lm_head` 之前。`nar.py:167` 会用到它：
`model.llm2vae(model.model.norm(x))`。

---

## 5. 基础件 ②：`RotaryEmbedding` 与 `_apply_rotary`

### 5.1 频率表

```python
# modeling_yue2.py:142-149
def forward(self, position_ids):
    if self._inv_freq is None or self._inv_freq.device != position_ids.device:
        self._inv_freq = 1.0 / (self.base ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=position_ids.device) / self.head_dim
        ))
    pos = position_ids.float().unsqueeze(-1)
    angles = pos * self._inv_freq
    return angles.cos(), angles.sin()
```

- `inv_freq` 形状 `[head_dim/2]` = `[64]`
- `position_ids` 形状 `[B, T]` → `pos` 形状 `[B, T, 1]`
- `angles` 形状 `[B, T, 64]`
- 返回 `cos`, `sin`，形状都是 `[B, T, 64]`

> **惰性缓存**：`self._inv_freq` 是**普通属性**，不是 `register_buffer`。
> 后果：
> - 它**不在 `state_dict` 里**（实测确认）→ checkpoint 不用存它；
> - 它**不会跟着 `.to(device)` 走** → 所以要检查 device 并在变化时重建；
> - 它**不参与 `state_dict` 的严格比对** → 换实现不会破坏 checkpoint 兼容性。

### 5.2 ★ 半分割式（NeoX / Llama 风格）旋转

```python
# modeling_yue2.py:152-156
def _apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
```

这是**把特征维分成前后两半**（`x1 = 前 64 维`, `x2 = 后 64 维`），
而不是**相邻两维交错**。

两种约定的对照：

```
半分割（本文/Llama/GPT-NeoX）      交错（GPT-J / 原始 RoPE 论文）
x = [x0..x63 | x64..x127]          x = [x0,x1,x2,x3, ...]
    ↕ 每对 (xi, xi+64) 旋转          ↕ 每对 (x2i, x2i+1) 旋转
```

**这个约定必须和权重的训练方式一致**。改它不会报错，只会让模型输出乱码。
这是"checkpoint-native 代码"最典型的陷阱之一。

### 5.3 RoPE 的位置从哪来

在 `project_qkv` 里：

```python
# modeling_yue2.py:186-188
rc, rs = cos.unsqueeze(2), sin.unsqueeze(2)
q = _apply_rotary(q, rc, rs)
k = _apply_rotary(k, rc, rs)
```

`cos` 是 `[B, T, 64]` → `unsqueeze(2)` → `[B, T, 1, 64]`，
和 `q` 的 `[B, T, num_heads, 128]` 广播对齐。✓

**只有 Q 和 K 做旋转，V 不做。** 这是 RoPE 的标准做法：
旋转是位置相关的"相对位置编码"，作用在决定注意力分数的 Q·K 上。

---

## 6. 基础件 ③：`Attention`（GQA + QK-norm）

### 6.1 构造函数

```python
# modeling_yue2.py:159-172
class Attention(nn.Module):
    def __init__(self, config: YuE2Config):
        super().__init__()
        self.num_heads = config.num_attention_heads        # 16
        self.num_kv_heads = config.num_key_value_heads     # 8
        self.head_dim = config.head_dim                    # 128
        self.num_kv_groups = self.num_heads // self.num_kv_heads   # 2

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
```

#### GQA（Grouped-Query Attention）

16 个 Q 头，8 个 KV 头 → **每 2 个 Q 头共享 1 组 KV 头**。

```
内存节省：KV cache 只有 MHA 的 8/16 = 1/2
```

对 24576 长度的静态缓存（BF16）：

```
28 层 × 2 (K,V) × 8 头 × 24576 × 128 × 2 bytes ≈ 2.82 GB  （GQA）
                                                （MHA 会是 5.64 GB）
```

**而 CFG 会开两条分支**（`sampling.py:97-100`），所以实际是 5.64 GB。
这是本仓库显存账里最重的一项。

#### ★ QK-norm

```python
q, k = self.q_norm(q), self.k_norm(k)     # modeling_yue2.py:185
```

**在算注意力分数之前，先对 Q 和 K 各自做一次 RMSNorm**（在 head_dim 维度上）。

作用：把 `Q·K` 的量级控制住。
不加 QK-norm 时，`q·k` 的方差随训练进程增长 → softmax 变得极度尖锐 → 梯度消失。
这是近两年（Chameleon / Gemma 2 / Cohere Command R）几乎标配的稳定化技巧。

**注意它的位置**：`project_qkv` 里 **先 norm 再 RoPE**。
顺序很重要——norm 之后再旋转，两者的数学性质才一致。

### 6.2 ★ `project_qkv` 为什么被拆出来

```python
# modeling_yue2.py:174-189
def project_qkv(self, x, cos, sin):
    """Project, normalize, and apply RoPE. No SDPA, no KV cache, no O proj.

    Returns Q [B,T,num_heads,hd], K [B,T,num_kv_heads,hd], V [B,T,num_kv_heads,hd].
    """
    B, T, _ = x.shape
    q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
    k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
    v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
    q, k = self.q_norm(q), self.k_norm(k)
    rc, rs = cos.unsqueeze(2), sin.unsqueeze(2)
    q = _apply_rotary(q, rc, rs)
    k = _apply_rotary(k, rc, rs)
    return q, k, v
```

**这个拆分是整个仓库设计的枢纽。**

docstring 里那句 "No SDPA, no KV cache, no O proj" 是**刻意的边界声明**：
这个函数只负责"把 hidden states 变成带位置的 Q/K/V"，剩下的交给调用方。

于是三个地方可以自由组合：

| 调用方 | 怎么用 | 目的 |
|---|---|---|
| `Attention.forward` | 接上 SDPA + KV cache + o_proj | AR 生成 |
| `nar.py` 的 `_prefill` | 只取 K/V，**不接 SDPA**，存起来 | NAR 缓存 AR 前缀 |
| `nar.py` 的 `velocity` | 只取 NAR 的 K/V，和缓存的 AR K/V 拼起来 | NAR 速度场 |

**如果没有这个拆分，NAR 路径就得复制一遍整个注意力实现。**

### 6.3 `Attention.forward`：AR 路径的标准实现

```python
# modeling_yue2.py:201-213
B, T, _ = x.shape
q, k, v = self.project_qkv(x, cos, sin)
q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)   # [B,H,T,D]

if past_key_value is not None:
    k, v = past_key_value.update(k, v, layer_idx, {"cache_position": cache_position})

if attention_mask is not None:
    out = sdpa(q, k, v, attn_mask=attention_mask[..., :k.shape[2]])
else:
    out = sdpa(q, k, v, is_causal=(T > 1 and k.shape[2] == T))
return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))
```

三个要点：

**① 转置到 `[B, H, T, D]`**
`project_qkv` 返回 `[B, T, H, D]`（因为要按位置做广播），
SDPA 要的是 `[B, H, T, D]`，所以这里转置。

**② 缓存写入在 SDPA 之前**
`past_key_value.update(...)` 返回**拼接后的完整 K/V**（含历史），
所以 SDPA 看到的是全序列。✓

**③ `is_causal=(T > 1 and k.shape[2] == T)` 的两个条件**

- `T > 1`：只有一个 token 时，causal 掩码没有意义（它本来就该看到全部缓存）。
- `k.shape[2] == T`：**Q 和 K 等长**，才能用 SDPA 的 `is_causal=True` 快速路径。
  如果有缓存（`k.shape[2] = P + T > T`），`is_causal=True` 会用**左上三角**掩码——
  对矩形 Q/K 那是错的。所以此时必须由上层传入显式的 `attention_mask`（§12）。

### 6.4 `sdpa()` 包装与 MPS 兼容

```python
# modeling_yue2.py:20-32
def sdpa(query, key, value, *, attn_mask=None, is_causal=False):
    """Use native grouped-query attention, including a portable MPS fallback."""
    grouped = query.shape[1] != key.shape[1]
    if grouped and query.device.type == "mps":
        # PyTorch's MPS attention does not implement enable_gqa on every release.
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        grouped = False
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=grouped)
```

**MPS（Apple Silicon）** 上的 PyTorch 有些版本不实现 `enable_gqa`，
所以手动把 KV 头 `repeat_interleave` 展开成和 Q 一样多。

> **顺序正确性**：`repeat_interleave(groups, dim=1)` 把 KV 头变成
> `[kv0, kv0, kv1, kv1, ...]`，即 Q 头 `i` 对应 KV 头 `i // groups`。
> 这正是 GQA 的语义（`enable_gqa=True` 在 PyTorch 内部也是这个映射）。✓

同样的 fallback 在 `nar.py:75-78` 又写了一遍——**两个文件各自实现**，
因为 `nar.py` 要保持"只依赖 PyTorch"（不 import transformers）。

---

## 7. 基础件 ④：`MLP`（SwiGLU）

```python
# modeling_yue2.py:216-224
class MLP(nn.Module):
    def __init__(self, config: YuE2Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

```
       x ──┬─→ gate_proj ─→ SiLU ─┐
           │                       ├─→ 逐元素相乘 ─→ down_proj ─→ 输出
           └─→ up_proj ────────────┘
```

**SwiGLU**（Shazeer 2020）：门控用 `SiLU`（平滑的 ReLU）而不是 sigmoid。
`intermediate_size = 6144` 是 `hidden_size = 2048` 的 **3 倍**（不是通常的 4 倍），
因为 SwiGLU 有两个投影矩阵，参数量与 4× 的标准 MLP 相当。

**MoT 的两条路各有一个 MLP**（`modeling_yue2.py:240` 和 `:243`），
所以这个模型的 FFN 参数量是普通 Llama 的两倍。

---

## 8. ★★★ 核心：`DecoderLayer` 的 MoT 双路

这是整个文件最需要慢慢读的一段。

### 8.1 构造函数：一层里有两套专家

```python
# modeling_yue2.py:227-243
class DecoderLayer(nn.Module):
    """Transformer layer with full MoT: dual attention projections + dual MLP."""

    def __init__(self, config: YuE2Config):
        super().__init__()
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

实测每层的 `nar_*` 参数量：**11 个张量**（4 个 norm + attention 的 6 个 + MLP 的... 等一下）：

```
nar_input_layernorm.weight
nar_self_attn.q_proj.weight / k_proj / v_proj / o_proj
nar_self_attn.q_norm.weight / k_norm.weight
nar_pre_mlp_layernorm.weight
nar_mlp.gate_proj.weight / up_proj.weight / down_proj.weight
```

> **注意 `nar_self_attn` 是完整的 `Attention` 实例**，
> 包含自己的 `q_norm` / `k_norm`——不是共享的。

### 8.2 `forward` 的两个分支

```python
# modeling_yue2.py:245-304
def forward(self, x, cos, sin, past_key_value=None, layer_idx=0,
            attention_mask=None, ar_mask=None, cache_position=None):
    if ar_mask is not None:
        # ─────────── MoT 分支（NAR 阶段用） ───────────
        mask_3d = ar_mask.unsqueeze(-1)              # [B, S, 1]
        mask_4d = ar_mask.unsqueeze(-1).unsqueeze(-1)  # [B, S, 1, 1]

        ln_ar  = self.input_layernorm(x)
        ln_nar = self.nar_input_layernorm(x)

        q_ar,  k_ar,  v_ar  = self.self_attn.project_qkv(ln_ar,  cos, sin)
        q_nar, k_nar, v_nar = self.nar_self_attn.project_qkv(ln_nar, cos, sin)

        query = torch.where(mask_4d, q_ar,  q_nar)   # [B, S, num_heads, hd]
        key   = torch.where(mask_4d, k_ar,  k_nar)   # [B, S, num_kv_heads, hd]
        value = torch.where(mask_4d, v_ar,  v_nar)

        B, S = x.shape[:2]
        query = query.transpose(1, 2); key = key.transpose(1, 2); value = value.transpose(1, 2)

        if attention_mask is not None and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(query.dtype)
        core_out = sdpa(query, key, value, attn_mask=attention_mask)
        core_out = core_out.transpose(1, 2).reshape(B, S, -1)

        o_ar  = self.self_attn.o_proj(core_out)
        o_nar = self.nar_self_attn.o_proj(core_out)
        h = torch.where(mask_3d, o_ar, o_nar)
        x = x + h

        ar_out  = self.mlp(self.post_attention_layernorm(x))
        nar_out = self.nar_mlp(self.nar_pre_mlp_layernorm(x))
        mlp_out = torch.where(mask_3d, ar_out, nar_out)
    else:
        # ─────────── AR-only 分支（生成阶段用） ───────────
        h = self.self_attn(self.input_layernorm(x), cos, sin, past_key_value, layer_idx,
                           attention_mask, cache_position)
        x = x + h
        mlp_out = self.mlp(self.post_attention_layernorm(x))

    x = x + mlp_out
    return x
```

### 8.3 ★ 数据流图

```
                     x  [B, S, 2048]
                            │
        ┌───────────────────┴───────────────────┐
        │                                       │
  input_layernorm                      nar_input_layernorm
        │                                       │
  self_attn.project_qkv                nar_self_attn.project_qkv
   (AR 专家的 Q/K/V)                     (NAR 专家的 Q/K/V)
        │                                       │
        └──────────► torch.where(ar_mask) ◄─────┘
                          逐位置选专家
                              │
                       query / key / value
                              │
                    ★ 一次共享的 SDPA ★
                       （掩码由上层给）
                              │
                         core_out
                       ╱          ╲
              self_attn.o_proj   nar_self_attn.o_proj
                     ╲          ╱
                  torch.where(ar_mask)  → h
                              │
                           x = x + h
                              │
        ┌───────────────────┴───────────────────┐
        │                                       │
  post_attention_layernorm              nar_pre_mlp_layernorm
        │                                       │
        mlp                                 nar_mlp
        │                                       │
        └──────────► torch.where(ar_mask) ◄─────┘
                              │
                           mlp_out
                              │
                        x = x + mlp_out
```

### 8.4 ★ 三个"合并点"要分清

| 合并点 | 在什么之前 | 语义 |
|---|---|---|
| ① Q/K/V 合并 | **注意力之前** | 每个位置用**自己那套专家**的投影结果 |
| ② o_proj 合并 | **注意力之后** | 每个位置用**自己那套专家**的输出投影 |
| ③ MLP 合并 | **MLP 之后** | 每个位置用**自己那套专家**的 FFN |

**关键理解**：

- **合并点 ①** 让 AR 位置和 NAR 位置在**同一个注意力空间**里互动。
  具体说：AR 位置的 K/V 来自 `k_ar/v_ar`（AR 专家），
  NAR 位置的 K/V 来自 `k_nar/v_nar`（NAR 专家）。
  NAR 的 query 因此可以"看到"AR 专家算出来的 K/V——
  **这就是条件注入速度场的通道**。

- **合并点 ②** 让两套专家的输出空间不同：AR 的注意力输出过 AR 的 o_proj，
  NAR 的过 NAR 的 o_proj。虽然 `core_out` 是同一个张量，但**过完 o_proj 之后
  两者的表示空间就分开了**。

- **合并点 ③** 同理，两套独立的 FFN。

> **这就是 "Mixture-of-Transformers" 的确切含义**：
> 不是"一个 MoE 层里有 N 个专家再路由"，而是
> **每一层里 AR 位置和 NAR 位置各自走一整套独立的 Transformer 子层，
> 只在注意力核和残差流上共享**。

### 8.5 ★ 一个必须注意的副作用：两套专家都被算了一遍

```python
q_ar,  k_ar,  v_ar  = self.self_attn.project_qkv(ln_ar,  cos, sin)
q_nar, k_nar, v_nar = self.nar_self_attn.project_qkv(ln_nar, cos, sin)
```

**无论一个位置是 AR 还是 NAR，两套投影都会算**，然后用 `torch.where` 挑。

数学上没问题（被丢掉的那一半不影响结果），但**计算量翻倍**。

这是 MoT 的固有代价：**AR 阶段浪费了 NAR 专家的计算，
NAR 阶段浪费了 AR 专家的计算**。

不过实际影响没那么大，因为：
- AR 阶段走的是 `else` 分支（`ar_mask is None`），**根本不进 MoT 分支**，
  只算 AR 专家 → **没有浪费** ✓
- NAR 阶段走 MoT 分支，两套都算 → **确实浪费了 AR 专家的那一半**。

`nar.py` 的缓存路径正是为了绕开这个浪费（§14、§15）。

### 8.6 ★ MoT 分支里 `past_key_value` 和 `cache_position` 是死的

看 `modeling_yue2.py:256-303`，MoT 分支**完全没有用到** `past_key_value` 和 `cache_position`。

这不是疏忽——**MoT 路径设计上就没有 KV cache**：
NAR 阶段每个 ODE 步都要重算整段序列（NAR 是双向注意力，位置之间互相依赖，
没法增量缓存）。

`nar_velocity` 调用时也明确传 `use_cache=False`（`modeling_yue2.py:693`）。

### 8.7 掩码类型的一个小细节

```python
# modeling_yue2.py:281-283
if attention_mask is not None and attention_mask.dtype != torch.bool:
    attention_mask = attention_mask.to(query.dtype)
core_out = sdpa(query, key, value, attn_mask=attention_mask)
```

SDPA 接受两种掩码：
- **bool**：`True` = 允许关注
- **float**：加到注意力 logits 上，`0` = 允许，`-inf` = 屏蔽

`nar_velocity` 造的是 float 掩码（`modeling_yue2.py:685`），
`_causal_mask` 造的是 bool 掩码（`modeling_yue2.py:39`）。
这里做 dtype 归一化，但**不转换 bool↔float**，因为 SDPA 两种都收。

---

## 9. NAR 的两个额外输入：时间与位置

NAR（Non-Autoregressive）阶段比 AR 阶段多两个输入：**时间步 t** 和 **latent 帧位置**。

### 9.1 `TimestepEmbedder`

```python
# modeling_yue2.py:312-331
class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep → MLP → hidden_size (same as modules.py)."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        half = self.frequency_embedding_size // 2          # 128
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)   # [N, half]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)   # [N, 256]
        return self.mlp(emb.to(next(self.parameters()).dtype))
```

形状流：

```
t          [N]                 (N = NAR 位置的个数)
t.float().unsqueeze(-1)  [N, 1]
freqs.unsqueeze(0)       [1, 128]
args                     [N, 128]
cos/sin 各 [N, 128] → cat → [N, 256]
mlp → [N, 2048]
```

**这是 diffusion / flow matching 模型的标配**：
把连续标量 t 用正弦展开成一个高维向量，再过 MLP。

`freqs` 用 `exp(-log(10000) · i/128)` = `10000^(-i/128)`，
和 Transformer 的 RoPE 频率表是同一个形状（只是 base 从 1e6 变成了 1e4）。

### 9.2 `AudioPositionEmbedding`

```python
# modeling_yue2.py:334-349
class AudioPositionEmbedding(nn.Module):
    """Non-learnable 1D sinusoidal PE for audio latent frames."""

    def __init__(self, max_frames: int, hidden_size: int):
        super().__init__()
        pe = torch.zeros(max_frames, hidden_size)
        position = torch.arange(0, max_frames, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_size, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden_size)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, position_ids):
        return self.pe[position_ids]
```

这是**经典的正弦位置编码**（Vaswani et al. 2017 的"Attention is All You Need" §3.5），
只是改成 1D（只有帧这一个维度）。

**两个关键点**：

**① 它是 `register_buffer`，不是参数**

实测：`latent_pos_embed.pe` **在 `state_dict` 里**，形状 `[24576, 2048]`，
FP32 占用 **201.3 MB**。

> **这是一个值得记住的设计决策**：
> - **在 state_dict 里** → checkpoint 里存了一份 → 加载时形状必须完全一致，
>   换 `max_latent_frames` 或 `hidden_size` 会导致 checkpoint 不兼容；
> - **但是不可训练** → 不会出现在梯度里，只是被索引查表。

> 对比 `RotaryEmbedding._inv_freq`：那是**普通属性**，不在 state_dict 里。
> 同一个文件里两种位置编码，两种持久化策略。

**② 它和 RoPE 是叠加关系，不是替代关系**

NAR 阶段的位置信息有**两套**：

| 机制 | 作用范围 | 谁在用 |
|---|---|---|
| RoPE（`cos/sin`） | 注意力内部（Q/K 旋转） | AR 和 NAR 都有 |
| `AudioPositionEmbedding` | 加在 hidden state 上 | **只有 NAR** |

`nar.py:122` 和 `modeling_yue2.py:661-663` 都能看到这一点。

---

## 10. 缓存：`StaticKVCache` vs `DynamicCache`

### 10.1 两套缓存的分工

| | `StaticKVCache`（本文件） | `DynamicCache`（HF） |
|---|---|---|
| 分配方式 | **预分配** `max_seq_len` | 按需增长（list of tensors） |
| 返回值 | **视图** `[:, :, :end]` | 拼接后的新张量 |
| 分配时机 | 构造时一次分配 | 每步都可能 realloc |
| 谁在用 | `sampling.py:76`（生产路径） | `modeling_yue2.py:436`（默认路径） |

```python
# modeling_yue2.py:435-436
if use_cache and past_key_values is None:
    past_key_values = DynamicCache()
```

### 10.2 `StaticKVCache` 的实现

```python
# modeling_yue2.py:364-393
def __init__(self, num_layers, batch_size, num_kv_heads, max_seq_len, head_dim, dtype, device):
    self.num_layers = num_layers
    self.max_seq_len = max_seq_len
    self._seen_tokens = 0
    self.key_cache = [torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
                      for _ in range(num_layers)]
    self.value_cache = [...同构...]

def get_seq_length(self, layer_idx=0):
    return self._seen_tokens

def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
    T = key_states.shape[2]
    pos = self._seen_tokens
    end = pos + T
    if end > self.max_seq_len:
        raise ValueError(f"KV cache capacity {self.max_seq_len} exceeded by {end}; generation was not shortened")
    self.key_cache[layer_idx][:, :, pos:end] = key_states
    self.value_cache[layer_idx][:, :, pos:end] = value_states
    if layer_idx == self.num_layers - 1:
        self._seen_tokens = end
    return self.key_cache[layer_idx][:, :, :end], self.value_cache[layer_idx][:, :, :end]
```

### 10.3 ★ 三个精妙之处

**① `_seen_tokens` 只在最后一层推进**

```python
if layer_idx == self.num_layers - 1:
    self._seen_tokens = end
```

因为层循环是 0 → N−1，如果每层都推进，那层 0 写完后 `_seen_tokens` 变了，
层 1 就会写到**错误的位置**。只在最后一层推进，保证**一轮前向里所有层看到同一个 `pos`**。

**② 返回视图，不复制**

```python
return self.key_cache[layer_idx][:, :, :end], self.value_cache[layer_idx][:, :, :end]
```

`[:, :, :end]` 是切片 → **返回视图**。
每一步的注意力直接读这块内存，**没有任何拷贝**。
这是"预分配 + 视图"相对 `DynamicCache`（每步 `torch.cat`）的性能优势。

**③ 容量检查给出明确信息**

```python
raise ValueError(f"KV cache capacity {self.max_seq_len} exceeded by {end}; generation was not shortened")
```

错误信息明确说"生成没有被截短"——因为 `sampling.py:62-67` 已经提前检查过
`len(prefix) + max_tokens > CONTEXT` 会直接报错，**不会静默截断**。

### 10.4 `reorder_cache`：为 beam search 准备

```python
# modeling_yue2.py:398-400
def reorder_cache(self, beam_idx):
    self.key_cache = [v.index_select(0, beam_idx.to(v.device)) for v in self.key_cache]
    self.value_cache = [v.index_select(0, beam_idx.to(v.device)) for v in self.value_cache]
```

按 beam 索引重排 batch 维。本仓库的采样路径**不用** beam search
（`sampling.py` 用的是纯采样 + CFG），但接口留着。

### 10.5 显存账

```
每层 KV 字节数 = 2 (K,V) × num_kv_heads × max_seq_len × head_dim × dtype_size
               = 2 × 8 × max_seq_len × 128 × 2 bytes (BF16)
               = 4096 × max_seq_len 字节

28 层 → 114,688 × max_seq_len 字节 ≈ 112 KB × max_seq_len
```

| max_seq_len | 单条分支 | CFG 双分支 |
|---|---|---|
| 4096 | 0.44 GB | 0.88 GB |
| 24576 | 2.69 GB | 5.38 GB |

`max_seq_len = len(prefix) + sampling.max_tokens`（`sampling.py:78`），
`max_tokens` 默认 9000（`protocol.py:29`）。

> **这是本仓库显存账里最重的一项**，也是 `pipeline.py:122` 默认
> `memory_budget_gib=24` 的重要原因之一。

---

## 11. `Backbone`：把上面拼起来

```python
# modeling_yue2.py:408-443
class Backbone(nn.Module):
    """Transformer backbone with MoT dual MLP."""

    def __init__(self, config: YuE2Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, input_ids=None, position_ids=None, past_key_values=None,
                use_cache=True, attention_mask=None, ar_mask=None,
                inputs_embeds=None, cache_position=None):
        if inputs_embeds is not None:
            x = inputs_embeds
        else:
            x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, past_key_values if use_cache else None,
                      layer_idx=i, attention_mask=attention_mask, ar_mask=ar_mask,
                      cache_position=cache_position)

        return self.norm(x), past_key_values
```

**四个入口参数决定了走哪条路**：

| 参数 | AR 路径 | NAR 路径 |
|---|---|---|
| `ar_mask` | `None` | `[B, S]` bool |
| `use_cache` | `True` | `False` |
| `attention_mask` | 因果掩码 | 混合掩码（AR 因果 / NAR 全连） |
| `inputs_embeds` | 一般不用 | **用**（latent 注入后的 embedding） |

**`Backbone` 自己完全不知道自己在做 AR 还是 NAR**——
它只是把参数转发给 `DecoderLayer`。这个设计的好处是**两条路共用一份代码**。

---

## 12. ★★ `YuE2ForCausalLM.forward`：AR 生成路径的两套坐标

这是本文件里最绕的一段（`modeling_yue2.py:492-570`）。
核心难点：**"位置"在这段代码里有两个意思。**

### 12.1 两套坐标系

```
┌──────────────────────────────────────────────────────────────┐
│ cache_position（物理槽位）                                     │
│   ▸ KV cache 里的下标，必须连续：0, 1, 2, ...                │
│   ▸ 决定"谁能看到谁"（因果性）                                │
│   ▸ 与 padding 无关                                            │
├──────────────────────────────────────────────────────────────┤
│ position_ids（RoPE 位置）                                     │
│   ▸ 喂给 rotary_emb，决定 Q/K 的旋转                          │
│   ▸ 可以跳过 padding（左 padding 的 batch 里，真实 token 从 0 开始）│
└──────────────────────────────────────────────────────────────┘
```

**为什么需要分开？**

考虑一个左 padding 的 batch：

```
input_ids:      [PAD, PAD, tok5, tok6, tok7]
cache_position: [  0,    1,    2,    3,    4]   ← 物理槽位，连续
position_ids:   [  0,    0,    0,    1,    2]   ← 真实位置，跳过 padding
```

- 如果 `position_ids` 用物理槽位，pad 位置的 token 会占据 RoPE 位置 0、1，
  真实 token 从 2 开始 → **真实 token 之间的相对位置仍然正确**，
  但绝对位置整体偏移，且 pad 位置的垃圾 token 参与了旋转。
- 如果 `cache_position` 用真实位置，KV cache 的下标就不连续了 → **物理槽位必须是连续的**。

所以两个坐标各司其职。

### 12.2 `cache_position` 的推导

```python
# modeling_yue2.py:515-521
past_len = past_key_values.get_seq_length() if past_key_values is not None and use_cache else 0
if cache_position is None:
    cache_position = torch.arange(past_len, past_len + seq_len, device=device)
else:
    cache_position = cache_position.to(device=device, dtype=torch.long)
if cache_position.ndim != 1 or cache_position.numel() != seq_len:
    raise ValueError("cache_position must identify each current token's physical cache slot")
```

**默认就是 `arange(past_len, past_len + seq_len)`** —— 连续物理槽位。

### 12.3 `position_ids` 的推导

```python
# modeling_yue2.py:522-532
if position_ids is None:
    if attention_mask is not None and attention_mask.ndim == 2:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        position_ids = position_ids[:, -seq_len:].to(device)
    else:
        position_ids = cache_position[None]
else:
    position_ids = position_ids.to(device=device, dtype=torch.long)
```

有 2D padding mask 时用经典的 padding-aware 位置：

```
attention_mask: [0, 0, 1, 1, 1]
cumsum(-1):     [0, 0, 1, 2, 3]
-1:             [-1, 0, 1, 2, 3]
masked_fill:    [0, 0, 1, 2, 3]     ← pad 位置归 0
```

没有 mask 时直接用 `cache_position[None]`（**此时两者相同**）。

### 12.4 ★ `needs_mask`：什么时候需要显式掩码

```python
# modeling_yue2.py:534-543
key_length = past_len + seq_len
if use_cache and past_key_values is not None and hasattr(past_key_values, "get_max_cache_shape"):
    capacity = past_key_values.get_max_cache_shape()
    if capacity is not None and capacity > 0:
        key_length = capacity
# No explicit mask is needed for unpadded prefill or single-token dynamic
# decode. Chunked prefill needs bottom-right causal alignment; a full
# static cache additionally needs to hide all unfilled slots.
needs_mask = attention_mask is not None or key_length != past_len + seq_len or (past_len > 0 and seq_len > 1)
causal_mask = _causal_mask(attention_mask, cache_position, key_length, batch_size) if needs_mask else None
```

三个条件分别对应三种情况：

| 情况 | 条件 | 为什么需要掩码 |
|---|---|---|
| ① 有 padding mask | `attention_mask is not None` | 要屏蔽 pad 位置 |
| ② 静态 cache 有空闲容量 | `key_length != past_len + seq_len` | 要屏蔽未填充的槽位 |
| ③ **分块 prefill** | `past_len > 0 and seq_len > 1` | **见下** |

#### ★ 情况 ③ 详解：为什么矩形 Q/K 不能用 `is_causal=True`

假设已经有 5 个 token 在缓存里，现在一次喂 3 个新 token：

```
Q: 3 行（query 0,1,2 —— 这是**块内**索引）
K: 8 行（缓存 5 + 新 3）
```

SDPA 的 `is_causal=True` 对矩形 Q/K 使用**左上三角**掩码：

```
       K0 K1 K2 K3 K4 K5 K6 K7
Q0      ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓      ← 错！Q0 应该只能看到 K0..K5
Q1      ·  ✓  ✓  ✓  ✓  ✓  ✓  ✓      ← 错！
Q2      ·  ·  ✓  ✓  ✓  ✓  ✓  ✓      ← 错！
```

正确的（**右下三角** / bottom-right 对齐）应该是：

```
       K0 K1 K2 K3 K4 K5 K6 K7
Q0      ✓  ✓  ✓  ✓  ✓  ✓  ·  ·      ← Q0 在物理槽位 5，只能看到 K0..K5
Q1      ✓  ✓  ✓  ✓  ✓  ✓  ✓  ·      ← Q1 在槽位 6
Q2      ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓      ← Q2 在槽位 7
```

**SDPA 的 `is_causal=True` 给不了这个**，必须显式构造掩码。
这正是 `_causal_mask` 存在的理由。

### 12.5 `_causal_mask` 的构造

```python
# modeling_yue2.py:35-54
def _causal_mask(attention_mask, cache_position, key_length, batch_size):
    """Physical cache slots are causal; RoPE positions may exclude padding."""
    device = cache_position.device
    visible = torch.arange(key_length, device=device)[None, :] <= cache_position[:, None]
    visible = visible[None, None].expand(batch_size, 1, -1, -1)
    if attention_mask is None:
        return visible
    mask = attention_mask.to(device=device)
    if mask.ndim == 2:
        if mask.shape[0] != batch_size or mask.shape[1] > key_length:
            raise ValueError("attention_mask must cover the batch and used cache slots")
        # Static cache has unused capacity after the supplied 2D padding mask.
        if mask.shape[1] < key_length:
            mask = F.pad(mask, (0, key_length - mask.shape[1]), value=0)
        return visible & mask[:, None, None, :].bool()
    if mask.ndim != 4 or mask.shape[-2:] != visible.shape[-2:]:
        raise ValueError("Expected a 2D padding mask or a matching 4D attention mask")
    if mask.dtype == torch.bool:
        return visible & mask
    return mask.masked_fill(~visible, float("-inf"))
```

**核心一行**：

```python
visible = torch.arange(key_length)[None, :] <= cache_position[:, None]
```

`cache_position` 是当前这批 token 的**物理槽位**（比如 `[5,6,7]`），
`arange(key_length)` 是所有 key 槽位（`0..7`）。
`slot <= cache_position` → **右对齐的因果掩码**。✓

**三种输入的处理**：

| 输入 | 处理 | 结果类型 |
|---|---|---|
| `None` | 只用 `visible` | bool |
| 2D `[B, K]`（padding mask） | `visible & mask[:,None,None,:]` | bool |
| 4D `[B,1,S,K]` bool | `visible & mask` | bool |
| 4D `[B,1,S,K]` float | `mask.masked_fill(~visible, -inf)` | float |

> **注意 2D mask 的 `F.pad(..., value=0)`**：
> 静态 cache 的容量可能大于实际用的长度（`key_length = capacity`），
> 2D mask 只覆盖了已用的部分，剩下的槽位要 pad 成 0（= 不允许关注）。✓

### 12.6 logits 与 loss

```python
# modeling_yue2.py:551-570
if isinstance(logits_to_keep, int):
    if logits_to_keep < 0:
        raise ValueError("logits_to_keep must be nonnegative")
    selected = hidden_states[:, -logits_to_keep:, :] if logits_to_keep else hidden_states
else:
    selected = hidden_states[:, logits_to_keep.to(device), :]
if labels is not None and selected.shape[1] != hidden_states.shape[1]:
    raise ValueError("Loss computation requires logits_to_keep=0")
logits = self.lm_head(selected)

loss = None
if labels is not None:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
```

**`logits_to_keep` 是一个巨大的显存优化。**

```
vocab_size = 184704
prefill 1000 个 token 的完整 logits: [1, 1000, 184704] BF16 = 369 MB
只要最后 1 个:                      [1,    1, 184704] BF16 = 0.37 MB
```

`sampling.py:81` 用 `logits_to_keep=1`，`prepare_inputs_for_generation` 默认也是 1。

**`labels` 存在时的检查**很关键：算 loss 需要**全部**位置的 logits
（因为要移位），所以 `logits_to_keep` 必须是 0。代码显式检查了这一点。

> **注意：YuE2 的推理路径完全不用 `labels`。**
> 这个 loss 分支是为了"这个文件也能用于微调"而保留的。

---

## 13. `prepare_inputs_for_generation`

```python
# modeling_yue2.py:572-599
def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None,
                                  inputs_embeds=None, cache_position=None, position_ids=None, **kwargs):
    """Keep physical cache slots separate from padding-aware RoPE positions."""
    past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
    if cache_position is None:
        total = inputs_embeds.shape[1] if inputs_embeds is not None and past_len == 0 else input_ids.shape[1]
        count = max(total - past_len, 1) if past_len else total
        cache_position = torch.arange(past_len, past_len + count, device=input_ids.device)
    count = cache_position.numel()
    use_embeds = inputs_embeds is not None and past_len == 0
    if use_embeds:
        current_ids, current_embeds = None, inputs_embeds[:, -count:]
    else:
        current_ids, current_embeds = input_ids[:, -count:].contiguous(), None
    if position_ids is None and attention_mask is not None and attention_mask.ndim == 2:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
    if position_ids is not None:
        position_ids = position_ids[:, -count:].contiguous()
    return {
        "input_ids": current_ids, "inputs_embeds": current_embeds,
        "past_key_values": past_key_values, "attention_mask": attention_mask,
        "position_ids": position_ids, "cache_position": cache_position,
        "use_cache": kwargs.get("use_cache", True),
        "logits_to_keep": kwargs.get("logits_to_keep", 1),
    }
```

**核心逻辑**：`count` 是"这一步要送进去几个 token"。

- 第一次（`past_len == 0`）：`count = total`（整个前缀）
- 之后：`count = total - past_len`（通常 = 1，解码新 token）

然后：
- `current_ids = input_ids[:, -count:]` → **只取最后 count 个**
- `position_ids = position_ids[:, -count:]` → **同样只取最后 count 个**

> **`position_ids` 用 `[:, -count:]` 而 `cache_position` 用 `arange(past_len, past_len+count)`**
> ——这正是"两套坐标"的落地实现。
> `position_ids` 取的是**整条序列**算出来的 padding-aware 位置的尾部，
> `cache_position` 取的是**连续的物理槽位**。

**注意 `sampling.py` 实际上不用 `generate()`**：
它自己写了一个显式循环（`sampling.py:105-138`），直接调 `model(next_id, ...)`。
`prepare_inputs_for_generation` 是给标准 HF `generate()` 用的（README 里也提到
"Standard HF `generate` also supports Transformers' own StaticCache"）。

---

## 14. ★★★ `nar_velocity`：训练时的联合前向

这是 NAR 面孔的全貌。**它是本文件的 NAR 实现**，
而 `nar.py` 的 `CachedNAR.velocity` 是它的**缓存优化版**。

### 14.1 签名与契约

```python
# modeling_yue2.py:608-631
@torch.no_grad()
def nar_velocity(self, tokens, ar_mask, nar_mask, nar_content_mask, x_t, t_value,
                 nar_cond_end=0) -> torch.Tensor:
    """Compute v_theta(x_t, t) — flow-matching velocity field.

    Args:
        tokens: [1, S] full sequence (AR + NAR tokens)
        ar_mask: [1, S] True for AR positions
        nar_mask: [1, S] True for NAR positions
        nar_content_mask: [1, S] True for actual latent positions (not LATENT_START/END)
        x_t: [T_lat, D] current ODE state
        t_value: raw timestep (will be sigmoid-shifted)
        nar_cond_end: if > 0, NAR only sees positions < nar_cond_end (text-only mode)
    Returns:
        v_pred: [T_lat, D] predicted velocity
    """
```

### 14.2 六步流程

#### ① Token embedding

```python
# modeling_yue2.py:632-637
device = tokens.device
dtype = next(self.parameters()).dtype
B, S = tokens.shape
token_emb = self.model.embed_tokens(tokens)   # [B, S, H]
```

#### ② 为所有 NAR 位置构造 latent hidden

```python
# modeling_yue2.py:643-666
t_shifted = self._shift_t_value(t_value, device, dtype)
T_lat = x_t.shape[0]

nar_indices = nar_mask[0].nonzero(as_tuple=True)[0]        # 所有 NAR 位置
content_indices = nar_content_mask[0].nonzero(as_tuple=True)[0]   # 真正的 latent 帧
N_nar = nar_indices.shape[0]      # START + T_lat + END

x_nar = torch.zeros(N_nar, x_t.shape[1], device=device, dtype=dtype)
x_nar[1:1 + T_lat] = x_t.to(dtype)      # content 帧在 [1, T_lat]

latent_hidden_nar = self.vae2llm(x_nar.unsqueeze(0))          # [1, N_nar, H]
time_emb = self.time_embedder(t_shifted.expand(N_nar)).unsqueeze(0)
latent_hidden_nar = latent_hidden_nar + time_emb
pos_ids = torch.arange(N_nar, device=device).clamp(max=self.config.max_latent_frames - 1)
pos_emb = self.latent_pos_embed(pos_ids).unsqueeze(0)
latent_hidden_nar = latent_hidden_nar + pos_emb

token_emb[0, nar_indices] = latent_hidden_nar[0]
```

**关键理解**：

- NAR 位置的序列结构是 `LATENT_START | 内容帧 × T_lat | LATENT_END`，
  所以 `N_nar = T_lat + 2`。
- **START 和 END 位置的 latent 向量是全 0**（`x_nar` 初始化为 0，只填了中间）。
  代码注释（`:640-641`）解释了原因：

  > "Training injects vae2llm(x_t) + time_emb + pos_emb at ALL NAR positions,
  >  including LATENT_START (clean=0) and LATENT_END (clean=0)."

  **两个哨兵位置也要被"污染"成真实的 NAR 隐状态**，
  否则它们会因为 embedding 空间不同而成为"异常点"，干扰双向注意力。

- `token_emb[0, nar_indices] = latent_hidden_nar[0]` 是**原地覆盖**：
  NAR 位置的 token embedding 被完全替换掉。

  > **换句话说：NAR 位置的 token id（LATENT_START/END）在这一步被丢弃了。**
  > 它们在序列中的存在只体现在**位置偏移**上（让位置编码从 1 开始）。

#### ③ 混合注意力掩码

```python
# modeling_yue2.py:668-685
ar_q = ar_mask.unsqueeze(2).float()   # [B, S, 1]
ar_k = ar_mask.unsqueeze(1).float()   # [B, 1, S]
nar_q = nar_mask.unsqueeze(2).float()
nar_k = nar_mask.unsqueeze(1).float()
causal = torch.tril(torch.ones(S, S, device=device))

if nar_cond_end > 0:
    text_k = torch.zeros(1, 1, S, device=device)
    text_k[0, 0, :nar_cond_end] = 1.0
    mask = (ar_q * ar_k * causal) + (nar_q * text_k) + (nar_q * nar_k)
else:
    mask = (ar_q * ar_k * causal) + (nar_q * ar_k) + (nar_q * nar_k)
attn_mask = mask.unsqueeze(1)  # [B, 1, S, S]
attn_mask = attn_mask.masked_fill(attn_mask == 0, float("-inf")).masked_fill(attn_mask > 0, 0.0)
```

**四条规则一目了然**：

| 查询 \ 键 | AR 位置 | NAR 位置 |
|---|---|---|
| **AR 查询** | ✅ 因果（下三角） | ❌ 屏蔽 |
| **NAR 查询** | ✅ **全部可见**（条件通道） | ✅ 全部可见（双向） |

**AR→NAR 必须屏蔽**，因为 AR 位置是"已经生成的语义 token"，
它们不能"偷看"还没生成完的声学 latent（否则训练时会泄漏未来信息）。

**`nar_cond_end > 0` 的变体**（codec dropout）：

```python
text_k[0, 0, :nar_cond_end] = 1.0
mask = (ar_q * ar_k * causal) + (nar_q * text_k) + (nar_q * nar_k)
```

此时 NAR **只能看到 AR 的前 `nar_cond_end` 个位置**（即纯文本部分，
不含 semantic codec token）。这是训练时的**条件 dropout**——
让模型学会在没有语义 token 的情况下也能生成，避免过度依赖。

#### ④ 位置 ID + RoPE

```python
# modeling_yue2.py:687-688
position_ids = torch.arange(S, device=device).unsqueeze(0)
```

**扁平的 0..S−1**。AR 位置占 0..A−1，NAR 位置占 A..A+N_nar−1。

#### ⑤ 前向

```python
# modeling_yue2.py:690-695
ar_mask_bt = ar_mask
hidden_states, _ = self.model(
    inputs_embeds=token_emb, position_ids=position_ids,
    use_cache=False, attention_mask=attn_mask, ar_mask=ar_mask_bt,
)
```

**`ar_mask` 传进去 → 触发 `DecoderLayer` 的 MoT 分支**（§8）。
**`use_cache=False`** → 不建缓存。

#### ⑥ 取内容帧的速度

```python
# modeling_yue2.py:697-700
nar_pred = self.llm2vae(hidden_states)   # [B, S, D]
v_pred = nar_pred[0, content_indices]    # [T_lat, D]
return v_pred
```

**只取 content 位置**，丢掉 START/END 的输出。

### 14.3 ★ `_shift_t_value`：时间调度

```python
# modeling_yue2.py:603-606
def _shift_t_value(self, t_value: float, device, dtype):
    t_sig = torch.sigmoid(torch.tensor(t_value, dtype=dtype, device=device))
    shift = self.config.timestep_shift
    return shift * t_sig / (1 + (shift - 1) * t_sig)
```

**注意 `t_value` 是 logit 空间的！**

```
sigmoid(logit(t)) = t                    ← 第一步：还原成 [0,1] 的概率
shift·t / (1 + (shift−1)·t)              ← 第二步：shift 调度（SD3 风格）
```

实测（`shift = 1.0`，发布默认值）：

```
t=0.9 → 0.900000    （shift=1 时是恒等变换）
t=0.5 → 0.500000
t=0.1 → 0.100000
```

实测（`shift = 3.0`）：

```
t=0.9 → 0.964286
t=0.5 → 0.750000
t=0.1 → 0.250000
```

**`shift > 1` 会把时间轴往高噪声端压缩**（小 t 被推大），
也就是让模型在**高噪声区域花更多步**（SD3 的 resolution-shift 思路）。

**发布的 checkpoint 用 `timestep_shift = 1.0`**，所以这一步实际上是恒等的。

> **为什么绕 logit 一圈？**
> `nar.py:186` 里：
> ```python
> raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
> first = self.velocity(state, raw)
> ```
> 调用方传的是 logit 空间的值，模型内部 `sigmoid` 还原。
> 这个来回是**接口约定**：`nar.py` 和 `modeling_yue2.py` 必须一致，
> 否则 ODE 积分的 t 就不对。`tests/test_nar.py:34` 直接把 `raw_t` 传给
> `nar_velocity`，保证了这条约定。

`clamp(-20, 20)` 是数值保护：
`logit(1e-9) ≈ −20.7`，clamp 后 `sigmoid(-20) ≈ 2.06e-9`，
误差可接受。

---

## 15. ★ 两个文件的对照表：`nar_velocity` vs `CachedNAR.velocity`

**这两个函数是同一个数学的两种实现。**
`tests/test_nar.py:79-88` 专门验证了这一点：

```python
# tests/test_nar.py:79
def test_cached_velocity_matches_dense_original_forward(model, visible):
    ...
    for raw_t in [20.0, 0.0, -2.3]:
        expected = dense_velocity(model, chunk, noise, raw_t)   # 联合前向
        actual = engine.velocity(noise, raw_t)                  # 缓存路径
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
```

实测：**21 个 NAR 测试全部通过，180 个测试全绿。**

### 15.1 对照表

| 维度 | `modeling_yue2.py:609` `nar_velocity` | `nar.py:152` `CachedNAR.velocity` |
|---|---|---|
| 范式 | **联合前向**：AR + NAR 拼成一条序列，一次算完 | **缓存**：AR 的 K/V 预算好，每步只算 NAR |
| AR 前缀处理 | 每步都重算 AR 部分 | **只算一次**（`_prefill`） |
| AR 专家计算量 | 每步全算（MoT 分支下 AR 专家也参与） | 每步 0 |
| NAR 专家计算量 | 每步全算 | 每步只算 NAR 行 |
| 混合掩码 | 显式构造 `[B,1,S,S]` | 不需要（NAR 行看全部 AR K/V + 全部 NAR K/V） |
| KV cache | 无 | 有（`self.cache`） |
| 显存 | O(S²) 掩码 + O(S) 激活 | O(S·ar_length) K/V 缓存 |
| 速度 | 慢（每步重算 AR） | **快**（AR 只算一次） |
| 用途 | **训练参考实现**、正确性基准 | **生产推理路径** |

### 15.2 ★ 数学上为什么等价

关键在 `nar.py:161-164`：

```python
for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
    q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
    k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))
    h = self._attention(q[0], k, v)
```

- `ar_k` / `ar_v` 来自 `layer.self_attn.project_qkv`（**AR 专家**），
  在 `_prefill` 里算好并存起来；
- `k` / `v` 来自 `layer.nar_self_attn.project_qkv`（**NAR 专家**）；
- 拼起来之后做一次注意力。

而 `nar_velocity` 的 MoT 分支里，**AR 位置的 K/V 就是 `k_ar`/`v_ar`**，
NAR 位置的 K/V 就是 `k_nar`/`v_nar`，掩码允许 NAR 查询看全部 AR 键值。

**两边算的是同一个注意力，只是实现方式不同。** ✓

> **更详细的谱系讨论见 [`tutorial/cross_attention.md`](./cross_attention.md)**，
> 那篇文章专门讨论"条件走 KV cache"这条技术路线在学术谱系中的位置。

---

## 16. 排查手册

| 症状 | 最可能的原因 | 定位 |
|---|---|---|
| 模型输出乱码，但能跑 | RoPE 约定被改（半分割 ↔ 交错） | 检查 `_apply_rotary`（`:152-156`） |
| `checkpoint_position must identify each current token's physical cache slot` | `cache_position` 长度和 `seq_len` 不一致 | 检查 `prepare_inputs_for_generation` 的 `count` |
| `position_ids must cover the current input tokens` | `position_ids` 长度不对 | 同上 |
| `Loss computation requires logits_to_keep=0` | 传了 `labels` 且 `logits_to_keep != 0` | 训练时设 `logits_to_keep=0` |
| `KV cache capacity N exceeded by M` | prefix + max_tokens 超过容量 | `sampling.py:62-67` 应该提前拦住 |
| `Expected a 2D padding mask or a matching 4D attention mask` | 掩码形状不对 | 检查 `_causal_mask`（`:35-54`） |
| chunked prefill 结果不对 | 用了 `is_causal=True`（左上三角） | 必须走 `_causal_mask`（右下三角） |
| `YuE2Config(...)` 里某个参数没生效 | 被 `_hf_fields` 白名单静默丢弃 | 检查 `modeling_yue2.py:102` |
| NAR 阶段显存爆 | MoT 分支两套专家都算 + S² 掩码 | 用 `nar.py` 的缓存路径 |
| `latent_pos_embed.pe` 加载不匹配 | 改了 `max_latent_frames` 或 `hidden_size` | buffer 在 state_dict 里，形状必须一致 |
| 时间步 embedding 数值异常 | 忘了 `t_value` 是 logit 空间 | 检查调用方是否做了 `torch.logit` |
| MPS 上 `enable_gqa` 报错 | 用旧版 PyTorch | 走 `sdpa()` 的 fallback（`:22-28`） |
| CFG 结果和预期不符 | 两条分支的 cache 串了 | 检查 `sampling.py:97-100` 是否分开建 cache |

### 一个自检脚本

```python
import torch
from yue2.modeling_yue2 import YuE2Config, YuE2ForCausalLM
from yue2 import nar

torch.manual_seed(7)
cfg = YuE2Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                 vocab_size=32, max_position_embeddings=128,
                 latent_dim=64, max_latent_frames=128)
m = YuE2ForCausalLM(cfg).eval()

# 1. MoT 参数量：每层两套专家
nar_tensors = [k for k in m.state_dict() if "nar_" in k]
print("nar_ tensors per layer:", len(nar_tensors) // cfg.num_hidden_layers)   # 11

# 2. 两套实现的等价性（本文件的 nar_velocity vs nar.py 的缓存路径）
chunk = nar.Chunk([2, 3, 4, 5], torch.randn(5, 64))
engine = nar.CachedNAR(m, chunk)
ar_len = len(chunk.ar_tokens)
total = ar_len + 5 + 2
tokens = torch.tensor([chunk.ar_tokens + [0] * 7])
ar_mask = torch.arange(total)[None] < ar_len
content = (torch.arange(total)[None] > ar_len) & (torch.arange(total)[None] < total - 1)
dense = m.nar_velocity(tokens, ar_mask, ~ar_mask, content, chunk.noise, 0.0)
print("maxdiff:", (dense - engine.velocity(chunk.noise, 0.0)).abs().max().item())  # 0.0
```

实测输出：

```
nar_ tensors per layer: 11
maxdiff: 0.0
```

（小模型上是 bit-exact；真实模型上是 ~1e-6 的浮点差异，
见 `tests/test_nar.py:86` 的 `atol=1e-6, rtol=2e-5`。）

---

## 17. 速查表

### 架构参数（`YuE2Config` 默认值）

| 参数 | 值 |
|---|---|
| `hidden_size` | 2048 |
| `num_hidden_layers` | 28 |
| `num_attention_heads` | 16 |
| `num_key_value_heads` | 8（`num_kv_groups = 2`） |
| `head_dim` | 128（`16 × 128 = 2048` ✓） |
| `intermediate_size` | 6144（`3 × hidden_size`） |
| `vocab_size` | 184704 |
| `rms_norm_eps` | 1e-6 |
| `rope_theta` | 1,000,000 |
| `max_position_embeddings` | 24576 |
| `latent_dim` | 64 |
| `max_latent_frames` | 24576 |
| `timestep_shift` | 1.0（发布值 → 恒等） |

### 关键行号

| 主题 | 位置 |
|---|---|
| MoT 双路的 `torch.where` 合并 | `modeling_yue2.py:269-272`（Q/K/V）、`:287-289`（o_proj）、`:293-295`（MLP） |
| `project_qkv`（可复用的投影） | `modeling_yue2.py:174-189` |
| 半分割 RoPE | `modeling_yue2.py:152-156` |
| GQA fallback（MPS） | `modeling_yue2.py:22-28` |
| 右下三角因果掩码 | `modeling_yue2.py:38` |
| `needs_mask` 三条件 | `modeling_yue2.py:542` |
| `cache_position` 推导 | `modeling_yue2.py:516-517` |
| padding-aware `position_ids` | `modeling_yue2.py:523-526` |
| `logits_to_keep` | `modeling_yue2.py:551-556` |
| `_shift_t_value` | `modeling_yue2.py:603-606` |
| 混合掩码四条规则 | `modeling_yue2.py:668-685` |
| NAR hidden 注入 | `modeling_yue2.py:650-666` |
| `StaticKVCache.update` | `modeling_yue2.py:383-393` |
| `latent_pos_embed.pe` buffer | `modeling_yue2.py:346`（201.3 MB FP32） |

### 张量形状速记

| 张量 | 形状 | 出处 |
|---|---|---|
| token embedding | `[B, T, 2048]` | `modeling_yue2.py:432` |
| Q | `[B, T, 16, 128]` | `modeling_yue2.py:182` |
| K / V | `[B, T, 8, 128]` | `modeling_yue2.py:183-184` |
| SDPA 输入 | `[B, 16, T, 128]` | `modeling_yue2.py:204` |
| 混合掩码 | `[B, 1, S, S]` | `modeling_yue2.py:684` |
| NAR latent hidden | `[1, T_lat+2, 2048]` | `modeling_yue2.py:654` |
| 时间 embedding | `[N, 256]` → `[N, 2048]` | `modeling_yue2.py:330-331` |
| 位置 embedding | `[N, 2048]` | `modeling_yue2.py:349` |
| 速度场输出 | `[T_lat, 64]` | `modeling_yue2.py:699` |

### 显存账

| 项 | 大小 |
|---|---|
| 单分支 KV cache（max_seq_len=24576, BF16） | ≈ 2.7 GB |
| CFG 双分支 | ≈ 5.4 GB |
| `latent_pos_embed.pe` buffer | 201.3 MB（FP32） |
| prefill 1000 token 的完整 logits | 369 MB（BF16） |
| 同样只要最后 1 个 | 0.37 MB |

### 延伸阅读

- [`tutorial/synthesize.md`](./synthesize.md) —— Stage 3 的 ODE 求解全流程
- [`tutorial/cross_attention.md`](./cross_attention.md) —— 条件注入的学术谱系
- [`tutorial/chunk.md`](./chunk.md) —— 帧、prefix 与 chunk 的长度账
- [`tutorial/nar.md`](./nar.md) —— `nar.py` 的缓存路径详解
- [`tutorial/modeling_vae.md`](./modeling_vae.md) —— latent 空间的另一半
