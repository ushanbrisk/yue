# YuE2 的条件注入：AR KV cache + 联合注意力（及其历史源流）

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/nar.py`（`CachedNAR` 全类）、`src/yue2/modeling_yue2.py:609-700`（`nar_velocity` 训练参考实现）
> 前置阅读：[`tutorial/synthesize.md`](./synthesize.md)（§9 `velocity` 的 5 个输入、§10 MoT 双专家、§11 掩码的 4 条规则）
> 读者假设：知道 flow matching / ODE / CFG，但不清楚"条件以 KV cache 形式进网络"这条技术路线的来历

---

## 目录

- [0. 这篇要回答什么](#0-这篇要回答什么)
- [1. 一句话结论](#1-一句话结论)
- [2. 代码级拆解：prefill → cache → cat](#2-代码级拆解prefill--cache--cat)
- [3. 最关键的一层细节：两段 K/V 来自两套权重](#3-最关键的一层细节两段-kv-来自两套权重)
- [4. 掩码的 4 条规则（为什么 AR→NAR 必须 block）](#4-掩码的-4-条规则为什么-arnar-必须-block)
- [5. 语义化：cross-attention 退化成了 self-attention 的一部分](#5-语义化cross-attention-退化成了-self-attention-的一部分)
- [6. ★★ 三个坐标轴：精确回答"更像 cross-attention 还是更像 prefix-tuning"](#6--三个坐标轴精确回答更像-cross-attention-还是更像-prefix-tuning)
- [7. ★★ 音乐线的先例：YuE2 是不是首次？](#7--音乐线的先例yue2-是不是首次)
- [8. ★ 这不是扩散模型的 CFG](#8--这不是扩散模型的-cfg)
- [9. 时间线：完整谱系（六条线）](#9-时间线完整谱系六条线)
- [10. 一句话回答 + 三种写法的对照](#10-一句话回答--三种写法的对照)
- [11. 阅读顺序：想看明确架构图](#11-阅读顺序想看明确架构图)
- [12. 速查表](#12-速查表)
- [13. 参考文献](#13-参考文献)

---

## 0. 这篇要回答什么

`synthesize.md` §9 已经把结论给出来了：**条件不是"喂进去解码"的，而是通过 AR 的 KV cache + 注意力进入速度场**。

但有两个问题当时没答：

**问题 A**
> `nar.py:163` 那个 `torch.cat((ar_k, k[0]))` 到底在算什么？
> 为什么每层都要拼一次？拼进去的 `ar_k` 是什么？

**问题 B**
> 这种"条件走 KV cache"的写法，在学术上从哪来的？
> 跟我在 flow matching 课程里学的"instruction 作为模型输入"（AdaLN / cross-attention）是什么关系？
> 是不是扩散模型里 CFG 那种 guided generation？

问题 A 在本文 §2–§5 用代码回答；问题 B 在 §6–§11 回答。

> **修订记录（2026-12-03）**：§6 补入"三个坐标轴"框架，修正了"更接近 cross-attention"的粗略说法；
> §7 补入音乐线先例核查，修正了"YuE2 是音乐线首次使用该机制"的印象。

---

## 1. 一句话结论

> **`torch.cat((ar_k, k))` 是把 AR 专家当作 encoder、NAR 专家当作 decoder 的 K/V 拼接。**
> 这属于 **encoder-decoder / prefix-LM** 家族（2017–2021），**不是**扩散模型的 CFG 技巧。
> 真正把"KV cache 当条件通道"命名出来的是 **Prefix-tuning (2021)** 与 **Prefix-LM / UL2 (2021–2022)**；
> 2024–2025 年被 Show-o / Transfusion / MoT 这批"AR + 扩散统一模型"推广到多模态和音乐领域，YuE2 站在这条线的末端。
>
> 更精确的定位见 **§6（三个坐标轴）**；**"YuE2 在音乐线是不是首次"见 §7（结论：不是）**。

---

## 2. 代码级拆解：prefill → cache → cat

### 2.1 三段式

```python
# src/yue2/nar.py:102-103
class CachedNAR:
    """One original acoustic chunk; AR prefix KV is invariant during the ODE."""
```

**① `_prefill()`（`nar.py:133-149`）——每个 chunk 只跑一次**

```python
def _prefill(self):
    backbone = self.model.model
    ids = torch.tensor([self.chunk.ar_tokens], dtype=torch.long, device=self.device)
    positions = torch.arange(self.ar_length, device=self.device)[None]
    cos, sin = backbone.rotary_emb(positions)
    x = backbone.embed_tokens(ids)
    for layer in backbone.layers:
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        cached = (k[0, :self.visible_length], v[0, :self.visible_length])   # ← 存下来
        if self.visible_length != self.ar_length:
            cached = tuple(t.clone() for t in cached)
        self.cache.append(cached)
        h = self._attention(q[0], k[0], v[0], causal=True)
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
```

把整条 AR 前缀（instruction / tags / lyrics / ABC score / semantic tokens）跑一遍，
**每层存下 K/V**，然后这个 chunk 的整个 ODE 生命周期里再也不动。

> 注释里的 `Clone only for restricted visibility` 值得注意：如果 `nar_cond_end` 限制了 NAR 能看到
> 多少个 AR token，必须 clone 切片，否则 slice 会保留整块 storage（每个 layer 都白占显存）。

**② `velocity()`（`nar.py:152-167`）——每个 ODE 步都跑**

```python
def velocity(self, state, raw_t):
    ...
    x = model.vae2llm(x_nar[None])
    x = x + model.time_embedder(shifted.expand(self.nar_length))[None]
    x = x + self.pos_emb
    for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):     # ← 逐层取 cache
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
        k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))          # ← 就是这行
        h = self._attention(q[0], k, v)
        x = x + layer.nar_self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
    return model.llm2vae(model.model.norm(x))[0, 1:-1]
```

**③ 一次 ODE 迭代的完整计算量**

```
32 步 × Heun 2 次 velocity = 64 次前向
每次前向 = 28 层 × (1 次 NAR 自注意力 + 1 次 concat)
```

concat 的是**缓存**，不是重算 AR 前缀。AR 的 prefill 成本被摊薄到整个 chunk 一次。

### 2.2 `torch.cat` 拼出来的到底是什么

拼接后进入注意力的序列长度是：

```
[ AR 段: ar_length 个 token ][ NAR 段: nar_length 帧 ]
   ↑ 来自 AR 专家的 k/v        ↑ 来自 NAR 专家的 k/v
```

**一次 softmax，一次注意力**。NAR 的 query 对 AR 段的 key/value 和 NAR 段的 key/value 一视同仁地算相关性。

---

## 3. 最关键的一层细节：两段 K/V 来自两套权重

这一点很容易看漏，但它恰恰是 YuE2 与 Show-o / Transfusion 的**本质差别**：

| | 拼接序列中 AR/条件段的 K/V 由谁算 | 目标段的 K/V 由谁算 | 注意力参数 |
|---|---|---|---|
| **Show-o / Transfusion / SD3-MMDiT** | 同一个 attention 模块 | 同一个 attention 模块 | **一套** |
| **YuE2（MoT 风格）** | `layer.self_attn`（**AR 专家**） | `layer.nar_self_attn`（**NAR 专家**） | **两套** |

即：

```python
# prefill 里：
q, k, v = layer.self_attn.project_qkv(...)      # AR 专家
# velocity 里：
q, k, v = layer.nar_self_attn.project_qkv(...)   # NAR 专家
```

**注意力分数仍然是联合算的**（concat 之后统一 softmax），但 K/V 的投影矩阵按模态解耦了。

这正是 **Mixture-of-Transformers (MoT)** 的设计哲学：*decouple non-embedding parameters by modality，
while retaining global self-attention over the full input sequence*。
YuE2 论文的引用 [14] 正是 MoT（Liang et al., Meta FAIR, TMLR 2025）。

再补一点位置编码上的证据（`nar.py:122`）：

```python
positions = torch.arange(self.ar_length, self.ar_length + self.nar_length, device=self.device)[None]
```

NAR 帧的 RoPE 位置**接在 AR 段之后**——这在数学上等价于"把 NAR 帧当成拼接序列里排在 AR 段之后的 token"，
和 Show-o 把 image token 排在 text token 之后是同一种序列语义。

---

## 4. 掩码的 4 条规则（为什么 AR→NAR 必须 block）

训练时的参考实现在 `modeling_yue2.py:669` 有明确注释：

```
# AR→AR: causal, NAR→AR: full, NAR→NAR: bidirectional, AR→NAR: blocked
```

| 方向 | 掩码 | 含义 |
|---|---|---|
| AR → AR | causal | 常规自回归 |
| **NAR → AR** | **full** | **条件全部可见**（这才是"条件"生效的地方） |
| NAR → NAR | 双向 | flow matching 需要全局信息（不是因果 AR） |
| **AR → NAR** | **blocked** | **AR 分支绝对不能偷看声学目标** |

最后一条是训练/推理一致性的关键：如果 AR 能看到 NAR 目标，AR 的分布会依赖未来的声学帧，
推理时（AR 先行、NAR 后行）这个依赖无从满足，模型会崩。

对应到代码，`_prefill` 里 `self.visible_length = min(chunk.nar_cond_end, self.ar_length)`（`nar.py:121`）
控制 NAR 到底能看到 AR 前缀的哪一段——这是 chunk 切分带来的**前缀截断**（见 `tutorial/chunk.md`）。

---

## 5. 语义化：cross-attention 退化成了 self-attention 的一部分

这是理解这个设计最省力的方式。对比一下：

| | 传统 encoder-decoder | YuE2 |
|---|---|---|
| K/V 来源 | 另一个网络（encoder）的输出 | **同一个 backbone** 的 AR 分支 |
| 权重 | W_q/W_k/W_v 两套（cross-attn） | 两套（MoT 的 AR/NAR 专家），但注意力分数联合算 |
| 模块数 | 两个网络、两次前向 | 一个网络、一次前向、一次 concat |
| 条件位置 | 独立序列 | 拼接序列的前缀 |

> 所以 YuE2 ≈ **共享权重（按模态解耦）的 prefix-LM / joint attention**，
> 而不是传统的 encoder-decoder。

**前缀 token 是"条件"的载体**：prefix 段内部的 K/V 是条件，suffix 段（NAR 帧）的 K/V 是被去噪的目标。
"条件"和"目标"共用一条序列、一次注意力，只是靠 mask 和专家权重区分角色。

---

## 6. ★★ 三个坐标轴：精确回答"更像 cross-attention 还是更像 prefix-tuning"

> "YuE2 这套做法更像 cross-attention 还是更像 prefix-tuning？"——这个问题问得对，
> 但答案不是二选一。因为这两个标签落在**不同的轴**上，必须拆开看。

### 6.1 轴 1：条件从哪来？

| 取值 | 含义 | 代表 |
|---|---|---|
| 学习的软向量 | 不经过任何语义计算的自由参数 | Prefix-tuning、Prompt tuning |
| 另一个网络的最终输出 | 独立网络编码后的一个定长序列 | T5 / BART |
| **另一个分支实时生成的真 token** | 由兄弟分支算出来的真实 token 序列 | **YuE2**、Show-o、Chameleon |

### 6.2 轴 2：条件怎么接进来？

| 取值 | 特征 | 代表 |
|---|---|---|
| **单瓶颈 cross-attention** | 条件只用 encoder **最后一层**的 hidden state，整个条件被压成一个定长向量 | T5 / BART |
| **逐层 KV 注入** | 第 l 层用第 l 层自己的 K/V 投影算条件，条件保留 N 层的层次表示 | **Prefix-tuning、YuE2** |
| 序列拼接 + 联合注意力 | 条件作为 token 直接排在目标前面，共享一套注意力权重 | Show-o、SD3-MMDiT、FLUX |

**代码证据就在这一行：**

```python
# src/yue2/nar.py:161
for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
```

`zip` 的是 **28 层 ↔ 28 份 cache**。如果是 T5 式单瓶颈，这里 `ar_k` 只有一份、全层复用。
**T5 的 encoder-decoder 和 YuE2 在"条件保留了多少层次信息"这件事上是本质不同的。**

### 6.3 轴 3：权重归属

| | 条件的 K/V 由谁投影 | 目标流的 Q 由谁投影 |
|---|---|---|
| T5 cross-attention | 独立的 cross-attn 模块（独立 W_k/W_v） | 同一模块 |
| Prefix-tuning | **冻结 LM 自己的** W_k/W_v（所以只能训 prefix，LM 权重不动） | 冻结 LM 自己的 W_q |
| **YuE2** | `layer.self_attn`（**AR 专家**，`nar.py:140`） | `layer.nar_self_attn`（**NAR 专家**，`nar.py:162`） |

### 6.4 落位表

| 模型 | 轴 1 | 轴 2 | 轴 3 |
|---|---|---|---|
| T5 / BART | 另一网络最终输出 | 单瓶颈 | 独立 cross-attn 模块 |
| Prefix-tuning | 学习的软向量 | 逐层 KV | 冻结 LM 自己的投影 |
| Show-o / SD3-MMDiT | 真 token | 序列拼接 | 一套共享权重 |
| **YuE2** | **AR 专家生成的真 token** | **逐层 KV** | **MoT 双专家（解耦）** |

### 6.5 结论

> **YuE2 ≈ "prefix-tuning 的接口 × cross-attention 的拓扑"，外加 MoT 的权重解耦。**

- **拓扑上**（条件是另一条独立的流，目标流的 q 去查它的 K/V）= **cross-attention**
- **深度上**（不是单瓶颈，而是每层各配各的 K/V）= **prefix-tuning**
- **权重上**（两套专家）= **MoT**

一句话：
**prefix-tuning 的 prefix 是外生的（学出来的自由参数），YuE2 的 prefix 是内生的（AR 分支实时算出来的真 token）。**
这才是它跟原文 prefix-tuning 的本质差别——不是"怎么接"，而是"条件从哪来"。

### 6.6 为什么不用 T5 式单瓶颈？（推断，论文未写）

条件里含有 **ABC score（精确到半音的音高）** 和 **歌词（精确字词）**。单瓶颈要求这些信息穿过 encoder 全部深度后仍可被还原；
逐层注入则让 NAR 的**第 1 层注意力直接读到音高 token 原始 embedding 的 K/V**，不必等它被压缩成抽象语义。

> 这一条是**我的推断**，YuE2 论文没有明说，属于设计取舍的合理动因。

---

## 7. ★★ 音乐线的先例：YuE2 是不是首次？

> **结论：不是。** 音乐线里"条件走前缀/序列注入"有明确先例；
> 而且 **YuE2 论文自己并没有把这个机制当成 novel**——它的卖点是别的东西。

### 7.1 音乐线上的机制分布（按时间）

| 工作 | 时间 | 机制 | prefix-KV？ |
|---|---|---|---|
| Jukebox (Prafre et al., [arXiv:2005.00341](https://arxiv.org/abs/2005.00341)) | 2020.05 | up-sampler 的 conditioner 输出**加到**当前层 embedding 上：*"add the output as extra positional information to the embeddings of the current level"* | ✗ 加性 |
| **MusicLM** ([arXiv:2301.11325](https://arxiv.org/abs/2301.11325)) | 2023.01 | decoder-only，`p(A_t \| A_<t, S, M_A)`，semantic token + MuLan token 作为 token 序列条件，**无 cross-attention** ⇒ 只能是前缀序列 | ✓ 前缀（论文未明写 "prepend"） |
| SongCreator ([arXiv:2409.06029](https://arxiv.org/abs/2409.06029)) | 2024.09 | lyrics encoder → **cross-attention** | ✗ cross-attn |
| Seed-Music ([arXiv:2409.09214](https://arxiv.org/abs/2409.09214)) | 2024.09 | 歌词→音素→**AR planner 的前缀**；AR token → renderer 的接口论文未明示 | 部分 ✓ |
| ACE-Step ([arXiv:2506.00045](https://arxiv.org/abs/2506.00045)) | 2025.06 | DiT + text/lyric/timbre **cross-attention** | ✗ cross-attn |
| **HeartMuLa** ([arXiv:2601.10547](https://arxiv.org/abs/2601.10547)) | 2026.01 | §3.2 明确：*"form our overall condition sequence ... which is **prepended** before h0"* | ✓ 前缀（**明确**） |
| "Pushing the Frontier..." ([arXiv:2607.20253](https://arxiv.org/abs/2607.20253)) | 2026.07 | codec token **加性**（`a^(0)_i = EmbedAudio(z_t,i)+e^codec_i`）；lyrics/caption/audio state 组成 **key-value context** | 部分 ✓ |
| **YuE2** ([arXiv:2609.33757](https://arxiv.org/abs/2609.33757)) | 2026.09 | AR 专家**逐层 KV**（MoT） | ✓ 逐层 KV |

### 7.2 YuE2 的真正新意在哪

1. **NAR 分支直接读同一 backbone 内 AR 分支的逐层 KV**，而不是把 semantic token 重新 embed 后喂给另一个网络
   （MusicLM / HeartMuLa 都是"独立网络 + 前缀 token"）。
2. **AR→NAR blocked / NAR→AR full 的混合掩码 + 端到端联合训练**——AR 专家的中间表示会被声学损失反传塑造。
3. **异质条件统一在一条 AR 前缀**：tags + lyrics + ABC score + semantic tokens。

### 7.3 YuE2 论文自己的 novelty 主张

YuE2 的 related work 写的是：

> *"YuE2 makes this composition an **explicit intermediate** while achieving frontier full-song quality"*

即：**novelty 在"显式的、可读的、可编辑的乐谱中间层"，而不在条件注入机制**。
论文还明确把 SongCreator / Seed-Music / Music Transformer / SymPAC / MIDI-DDSP / BACH 列为
"已涉及 notation / performance 条件化"的先行工作。

所以：**这套机制在音乐线不是首次，YuE2 也不是以它为卖点。**

---

## 8. ★ 这不是扩散模型的 CFG

一个常见的误解：既然这是扩散/流匹配模型，那"条件通过 KV 前缀注入"应该是 CFG 那种 guided generation 的技巧。

**不是。两者是正交的：**

| | 干什么 | 在哪儿 |
|---|---|---|
| **条件注入方式**（KV concat / cross-attn / AdaLN） | 条件信息**怎么进网络** | 网络结构层 |
| **CFG（classifier-free guidance）** | 推理时**引导强度**多大 | 采样循环层 |

CFG 干的事是：同时跑"有条件"和"无条件"两条分支，然后
`v = v_uncond + w * (v_cond - v_uncond)`。它**不改变**条件进入网络的方式。

YuE2 里当然也有 CFG（velocity 层面的 guidance），但那跟 `nar.py:163` 的 `torch.cat` 是两码事。

**扩散模型世界里的"条件注入"有三条不同的路：**

| 路线 | 代表工作 | 做法 | 与 YuE2 的关系 |
|---|---|---|---|
| **cross-attention** | DALL-E 2 (2022.04)、LDM/SD (2022.03)、Imagen (2022.05)、MusicGen (2023.06) | 条件作为**独立**的一组 K/V，插进每层 self-attn | 思想相通，实现不同 |
| **joint attention（= 你说的"torch.cat"）** | **SD3 / MMDiT (2024.03)**、**FLUX (2024.08)** | text token 与 image token **拼成一条序列**做联合注意力 | **扩散世界里最像 YuE2 的写法** |
| **专家解耦** | **MoT (2024.11)** | 按模态拆 FFN / Attn | **YuE2 论文的引用 [14]** |

---

## 9. 时间线：完整谱系（六条线）

### 线 A · 条件走 K/V 的祖宗（2017–2020）

| 时间 | 论文 | 贡献 |
|---|---|---|
| 2017.06 | **Transformer** (Vaswani et al., *Attention Is All You Need*) | cross-attention：条件作为 K/V |
| 2019.10 / 2020 | **T5** (Raffel et al., JMLR)、**BART** (Lewis et al., ACL 2020) | encoder 输出当 decoder 的 **prefix**——"prefix"这个词就是从这儿来的 |

### 线 B · 把 KV cache 正式变成"条件通道"（2021–2022）★ 起点

| 时间 | 论文 | 为什么关键 |
|---|---|---|
| **2021.01** | **Prefix-tuning** (Li & Liang, ACL 2021, [arXiv:2101.00190](https://arxiv.org/abs/2101.00190)) | **第一次明确把"往每一层注入 K/V"命名为一种条件化机制**。这就是 `nar.py:163` 那个 cat 的概念原型 |
| 2021.03 | **GLM** (Yang et al., [arXiv:2103.10360](https://arxiv.org/abs/2103.10360)) | blank infilling，前缀 / 后缀分离 |
| 2021.04 | **Prompt tuning** (Lester et al., [arXiv:2104.08686](https://arxiv.org/abs/2104.08686)) | 软提示词当条件 |
| 2021.10 / 2022.04 / 2022.05 | **Prefix-LM** (Rae et al., Gopher [arXiv:2112.11446](https://arxiv.org/abs/2112.11446))、**UL2** ([arXiv:2204.05832](https://arxiv.org/abs/2204.05832) / [arXiv:2205.05131](https://arxiv.org/abs/2205.05131)) | **前缀双向 + 后缀因果**——YuE2 掩码表的直系祖先 |
| 2022.04 | **Flamingo** (Alayrac et al., [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)) | Perceiver Resampler 产出的 latent 当 prefix 插进冻结 LM 每一层 |

### 线 C · 多模态 prefix token（2022–2024）

Gato ([arXiv:2203.14455](https://arxiv.org/abs/2203.14455))
→ Chameleon ([arXiv:2405.09818](https://arxiv.org/abs/2405.09818))
→ Emu3 ([arXiv:2409.18869](https://arxiv.org/abs/2409.18869))

### 线 D · AR + 扩散共用一个 transformer（★ YuE2 的真正直系亲属）

| 时间 | 论文 | 关联点 |
|---|---|---|
| **2024.08** | **Show-o** (Xie et al., ICLR 2025, [arXiv:2408.12528](https://arxiv.org/abs/2408.12528)) | **Omni-Attention**：text causal + image bidirectional，文本/图像 token 拼在**同一序列**里。掩码规则几乎就是 YuE2 的雏形——差别是 Show-o 允许 text→image，YuE2 把 AR→NAR 整个 block 掉 |
| **2024.08** | **Transfusion** (Meta, [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)) | NTP + 连续扩散，同一 backbone 一次前向 |
| **2024.10** | **Show-o2** ([arXiv:2506.15564](https://arxiv.org/abs/2506.15564)) | 换成 flow matching |
| **2024.11** | **Mixture-of-Transformers / MoT** (Liang et al., Meta FAIR, TMLR 2025, [arXiv:2411.04996](https://arxiv.org/abs/2411.04996)) | **YuE2 论文的引用 [14]**：按模态解耦非 embedding 参数，同时保留全局 self-attention |

### 线 E · 扩散模型侧的条件注入（课程里学的部分）

| 路线 | 代表 | 做法 |
|---|---|---|
| cross-attention | DALL-E 2 (2022.04)、LDM/SD (2022.03)、Imagen (2022.05)、**MusicGen** (2023.06, [arXiv:2306.06584](https://arxiv.org/abs/2306.06584)) | 条件作为**另一组** K/V，与 self-attn 分开 |
| **joint attention（= "torch.cat"）** | **SD3 / MMDiT** (2024.03, [arXiv:2403.03206](https://arxiv.org/abs/2403.03206))、**FLUX** (2024.08, [github](https://github.com/black-forest-labs/flux)) | text token 与 image token **拼成一条序列**做联合注意力 |
| 专家解耦 | MoT ([arXiv:2411.04996](https://arxiv.org/abs/2411.04996)) | 按模态拆 FFN / Attn |

### 线 F · 音乐领域（YuE2 的直接前辈）

| 时间 | 论文 | 条件怎么进 |
|---|---|---|
| 2020.05 | **Jukebox** ([arXiv:2005.00341](https://arxiv.org/abs/2005.00341)) | up-sampler 的 conditioner 输出**加到**当前层 embedding（加性，**不是** prefix） |
| **2023.01** | **MusicLM** ([arXiv:2301.11325](https://arxiv.org/abs/2301.11325)) | MuLan token **当 prefix 拼进 decoder**；**semantic token 当 prefix 拼进 acoustic model** ← 这是 YuE2 "semantic token 进 NAR" 的直系前身 |
| 2024.09 | **Seed-Music** ([arXiv:2409.09214](https://arxiv.org/abs/2409.09214)) | AR 规划 + diffusion 渲染 |
| 2024.09 | **SongCreator** ([arXiv:2409.06029](https://arxiv.org/abs/2409.06029)) | lyrics encoder + **cross-attention** DSLM + LDM 渲染（注意：它**不用** prefix-KV） |
| 2025.03 | **DiffRhythm** ([arXiv:2503.01183](https://arxiv.org/abs/2503.01183)) | 全流程 latent diffusion |
| 2025.03 | **YuE v1** ([arXiv:2503.08638](https://arxiv.org/abs/2503.08638)) | LLaMA2 骨干，track-decoupled AR |
| 2025.06 | **ACE-Step** ([arXiv:2506.00045](https://arxiv.org/abs/2506.00045)) | DiT + 三路 encoder（text / lyric / timbre）**cross-attention** |
| 2026.01 | **HeartMuLa** ([arXiv:2601.10547](https://arxiv.org/abs/2601.10547)) | lyrics / tags / style **prepend 成一条 condition sequence**（§3.2 明确） |
| 2026.02 | **ACE-Step 1.5** ([arXiv:2602.00744](https://arxiv.org/abs/2602.00744)) | LM 当 planner + DiT |
| 2026.07 | **Pushing the Frontier...** ([arXiv:2607.20253](https://arxiv.org/abs/2607.20253)) | AR 规划 + flow-matching 渲染；codec 加性、lyrics 走 KV context |
| **2026.09** | **YuE2** ([arXiv:2609.33757](https://arxiv.org/abs/2609.33757)) | **AR-NAR MoT + 共享权重的混合掩码** ← 你在读的这篇 |

> **注意**：prefix 条件注入在音乐线**不是 YuE2 首次**（MusicLM 2023、HeartMuLa 2026 都有）。
> 逐项机制核查见 §7。
>
> 机制分布也不是一边倒：**MusicLM / HeartMuLa 走 prefix，SongCreator / ACE-Step 走 cross-attention，Jukebox 走加性。**
> YuE2 选 prefix，代价是 AR 前缀必须先算完（NAR 拿不到 AR 的中间态），
> 收益是 AR/NAR 可以端到端联合训练。

---

## 10. 一句话回答 + 三种写法的对照

**答："KV cache 作为条件通道"这件事有两个源头，YuE2 同时继承了两个——**

- **轴 2（逐层 KV 注入，而非单瓶颈）**：**Prefix-tuning (2021, 清华刘知远组)** —— 这是"条件走 KV cache"的命名起点
- **轴 1（条件来自另一条独立信息流）**：**encoder-decoder cross-attention (2017–, T5/BART)** —— 这是"条件是独立流、被 query 查找"的拓扑起点

**YuE2 把两者的接口改造了一下：把 prefix-tuning 那个"学出来的虚拟向量"，换成了
"AR 分支实时算出来的真 token 的逐层 K/V"（外加 MoT 的权重解耦）。**

而**在音乐线上，这套机制不是首次**（MusicLM 2023 / HeartMuLa 2026 都用前缀条件）；
YuE2 的真正新意在"同一 backbone 内的逐层 KV 直连 + 显式乐谱中间层"，详见 §7。

它跟扩散模型的关系是：**思想相通但实现不同**——扩散模型主流是"cross-attention 插到每层"，
YuE2 是"把条件序列的前缀 K/V 拼进 self-attention"，本质是 prefix-LM 的做法，只是被搬到了 flow-matching 分支上。

| 维度 | Prefix-tuning (2021) | YuE2 |
|---|---|---|
| prefix 内容 | 可学习的软向量 | 真实 token（歌词 / ABC / semantic） |
| prefix 谁算 | 冻结 LM 自己算 | **同一个** backbone 的 AR 专家算 |
| 目标 | 语言建模 | 声学 latent 去噪（flow matching） |
| 推理时 prefix | 固定 | 固定（每 chunk 一次 prefill） |

---

## 11. 阅读顺序：想看明确架构图

按"图最清楚、最接近 YuE2"排序：

1. **YuE2 §2.3 + Fig.3**（[arxiv.org/html/2609.33757v1](https://arxiv.org/html/2609.33757v1)）
   → 先看你正在读的这篇，重点是那张 4 格掩码表
2. **Show-o / 2408.12528 Fig.2 + Fig.5（Omni-Attention）**
   → 一个 transformer 内 AR+扩散的混合掩码，**跟 YuE2 最像**
3. **UL2 / 2204.05832 Fig.1–2**
   → prefix-LM 的掩码长什么样
4. **Prefix-tuning / 2101.00190 Fig.1**
   → "往每层注入 K/V"的原始定义
5. **Transfusion / 2408.11039 Fig.2**
   → 连续 latent 版混合（对比 Show-o 的离散 token）
6. **SD3 / 2403.03206 Fig.2（MMDiT）** + FLUX 仓库
   → 扩散侧的"拼接注意力"
7. **MoT / 2411.04996**
   → 双专家路由，YuE2 的引用 [14]
8. **MusicLM / 2301.11325 §3.2**
   → 音乐里 semantic token 当 prefix 的写法

**本仓库内配套阅读：**
- `tutorial/synthesize.md` §10（MoT 双专家）、§11（掩码 4 规则）、§12（推理实现 vs 训练参考实现的等价性）
- `src/yue2/modeling_yue2.py:609-700` 的 `nar_velocity`（一次联合前向）
  对照 `src/yue2/nar.py:152-167` 的 `velocity`（cat 缓存）
  —— 这两段是理解"训练时怎么拼"和"推理时怎么拼"的最直接对照

---

## 12. 速查表

| 想知道 | 看哪里 |
|---|---|
| AR 前缀怎么算、cache 怎么存 | `src/yue2/nar.py:133-149`（`_prefill`） |
| concat 在哪一行 | `src/yue2/nar.py:163` |
| NAR 能看到 AR 的哪一段 | `src/yue2/nar.py:121`（`visible_length`） |
| NAR 帧的 RoPE 位置 | `src/yue2/nar.py:122` |
| 训练时的联合前向 + 掩码 | `src/yue2/modeling_yue2.py:609-700`（掩码注释在 `:669`） |
| AR / NAR 专家的权重分工 | `nar.py:140`（`self_attn`）vs `nar.py:162`（`nar_self_attn`） |
| 四个输入契约 + prefix 形状 | `tutorial/synthesize.md` §2 |
| chunk 切分与 `nar_cond_end` | `tutorial/chunk.md` |

---

## 13. 参考文献

**YuE 系列**
- [YuE2: Unifying Symbolic and Audio Music Generation at Frontier Quality (arXiv:2609.33757)](https://arxiv.org/abs/2609.33757)
- [YuE: Scaling Open Foundation Models for Long-Form Music Generation (arXiv:2503.08638)](https://arxiv.org/abs/2503.08638)

**Prefix / KV 条件化的源流**
- [Prefix-tuning: Optimizing Continuous Prompts for Generation (arXiv:2101.00190)](https://arxiv.org/abs/2101.00190)
- [What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization? / Prefix-LM (arXiv:2204.05832)](https://arxiv.org/abs/2204.05832)
- [UL2: Unifying Language Learning Paradigms (arXiv:2205.05131)](https://arxiv.org/abs/2205.05131)
- [Scaling Language Models: Methods, Analysis & Insights from Training Gopher (arXiv:2112.11446)](https://arxiv.org/abs/2112.11446)
- [Flamingo: a Visual Language Model for Few-Shot Learning (arXiv:2204.14198)](https://arxiv.org/abs/2204.14198)
- [GLM: General Language Model Pretraining with Autoregressive Blank Infilling (arXiv:2103.10360)](https://arxiv.org/abs/2103.10360)
- [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally (arXiv:2110.07602)](https://arxiv.org/abs/2110.07602)
- [The Power of Scale for Parameter-Efficient Prompt Tuning (arXiv:2104.08686)](https://arxiv.org/abs/2104.08686)

**AR + 扩散统一模型**
- [Show-o: One Single Transformer to Unify Multimodal Understanding and Generation (arXiv:2408.12528)](https://arxiv.org/abs/2408.12528)
- [Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model (arXiv:2408.11039)](https://arxiv.org/abs/2408.11039)
- [Show-o2: Native Missing Modality (arXiv:2506.15564)](https://arxiv.org/abs/2506.15564)
- [Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models (arXiv:2411.04996)](https://arxiv.org/abs/2411.04996)

**扩散侧的条件注入**
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis / SD3 (arXiv:2403.03206)](https://arxiv.org/abs/2403.03206)
- [FLUX (black-forest-labs)](https://github.com/black-forest-labs/flux)
- [MusicGen: Simple and Controllable Music Generation (arXiv:2306.06584)](https://arxiv.org/abs/2306.06584)

**音乐生成**
- [Jukebox: A Generative Model for Music (arXiv:2005.00341)](https://arxiv.org/abs/2005.00341)
- [MusicLM: Generating Music From Text (arXiv:2301.11325)](https://arxiv.org/abs/2301.11325)
- [SongCreator: Lyrics-based Universal Song Generation (arXiv:2409.06029)](https://arxiv.org/abs/2409.06029)
- [Seed-Music: A Unified Framework for High Quality and Controlled Music Generation (arXiv:2409.09214)](https://arxiv.org/abs/2409.09214)
- [DiffRhythm: A Latent Diffusion Model for Full-Length Song Generation (arXiv:2503.01183)](https://arxiv.org/abs/2503.01183)
- [ACE-Step: A Step Towards Music Generation Foundation Model (arXiv:2506.00045)](https://arxiv.org/abs/2506.00045)
- [ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation (arXiv:2602.00744)](https://arxiv.org/abs/2602.00744)
- [HeartMuLa: A Family of Open Sourced Music Foundation Models (arXiv:2601.10547)](https://arxiv.org/abs/2601.10547)
- [Pushing the Frontier of Full-Song Generation: Hierarchical Autoregressive Planning Meets Flow-Matching Rendering (arXiv:2607.20253)](https://arxiv.org/abs/2607.20253)

**多模态 prefix**
- [Gato: A Generalist Agent (arXiv:2203.14455)](https://arxiv.org/abs/2203.14455)
- [Chameleon: Mixed-Modal Early-Fusion Foundation Models (arXiv:2405.09818)](https://arxiv.org/abs/2405.09818)
- [Emu3: Next-Generation Multimodal Foundation Models (arXiv:2409.18869)](https://arxiv.org/abs/2409.18869)
