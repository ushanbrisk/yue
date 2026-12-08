# YuE2 训练实现方案（plan.md）

> **状态**：仅规划，尚未实现任何训练代码。本目录 `training/` 目前只有这份文档。
> **适用仓库**：`/home/luke/distributed_machine_learning/YuE`，分支 `base/0.1.5`（`yue2-infer` v0.1.5）。
> **撰写日期**：2026-12-08。
> **结论一句话**：本仓库**确实只有推理端代码**，但仓库里已经埋好了三块"训练零件"；真正的阻塞不是代码，而是 **YuE2 的语义 tokenizer（32,768 码本）没有开源**，这决定了数据必须怎么造。

---

## 0. 结论速览（TL;DR）

| 问题 | 结论 |
|---|---|
| 仓库里有训练代码吗？ | **没有**。没有 dataloader / optimizer / scheduler / trainer / DDP / FSDP / accelerate / deepspeed / LoRA / 评测脚本，一个都没有。 |
| 那完全从零写吗？ | 不是。有 **3 个可直接复用的训练接口**（见 §1.2），其中 `nar_velocity()` 已经被仓库自己的测试 `tests/test_nar.py` 数值验证过，是官方承认的"训练参考实现"。 |
| 最大阻塞？ | **语义 tokenizer（MERT2 + CVQ-VAE + 32,768 码本量化器）未开源**（`src/yue2/modeling_vae.py:496` 明确写了 "This audio VAE is not the unreleased semantic audio tokenizer"）。没有它，AR 阶段没有 ground-truth 标签，NAR 阶段没有语义条件。 |
| 训练目标是什么？ | 论文级配方：**联合损失 `L = 0.25 · L_AR + L_FM`**，一个 28 层 AR–NAR Mixture-of-Transformers 骨干，一次前向同时算自回归 LM loss 和 flow-matching loss。 |
| 推荐路线？ | **L1 路线 = LoRA 微调 + 自产（mint）语料**。理由见 §3.3。 |
| 本机跑得动吗？ | 6 卡（3×RTX3080 20GB + 3×RTX3090 24GB）/ 56 核 / 188GB 内存 → **LoRA 完全够**，**全参 FSDP2 也够但吃紧**。真正的短板是 **磁盘只剩 26GB**（见 §8）。 |
| 代码改哪里？ | **尽量不改 `src/yue2/`**（那是发布出去的推理包，有 sha256 校验和导出边界）。训练代码全部放 `training/`，以 `import yue2` 的方式复用推理侧组件。 |

---

## 1. 现状核查：仓库里到底有什么

### 1.1 明确**没有**的东西（穷举）

| 类别 | 缺失项 |
|---|---|
| 数据 | `Dataset` / `DataLoader` / 采样器 / packing 逻辑 / 音频加载 / 特征提取 |
| 目标 | AR 的分段 label mask（仓库里只有裸 CE）、flow-matching loss、权重组合、任务混合 |
| 优化 | optimizer / LR scheduler / warmup / grad clipping / grad accumulation |
| 并行 | `DistributedDataParallel` / FSDP / `torchrun` 启动器 / `accelerate` 配置 / DeepSpeed 配置 |
| 显存 | `gradient_checkpointing_enable()` 虽然声明了 `supports_gradient_checkpointing = True`（`modeling_yue2.py:449`），但**全仓库没有任何一处调用过** |
| 适配 | LoRA / PEFT / 量化训练（`peft`、`deepspeed`、`wandb` **都没装**；`accelerate==1.13.0` 装了但**从未被 import**） |
| 存档 | 训练态 checkpoint 的 save/resume、optimizer state、manifest 生成 |
| 评测 | teacher-forced loss / PPL / top-1 / velocity cosine / 音频级指标 |

### 1.2 有、且**可以直接当训练用**的三块零件

#### ① `YuE2ForCausalLM.nar_velocity()` —— 官方认证的训练参考实现

`src/yue2/modeling_yue2.py:608-700`

这是 NAR（flow matching）分支的**训练态前向**：不建 KV cache、走 MoT 路由、构造混合注意力掩码、注入 `vae2llm(x_t) + time_emb + pos_emb`。

- `tests/test_nar.py:79` 用 `atol=1e-6` 断言它与推理路径 `CachedNAR.velocity`（`src/yue2/nar.py:152`）数值等价 → **这是训练必须对齐的黄金基准**。
- 需要改的只有两点：① 去掉 `@torch.no_grad()`；② 它硬编码了 batch=1（到处是 `[0, S]` 索引）。
- 仓库自己的 `tutorial/modeling_yue2.md` §14 标题就是「`nar_velocity`：**训练时的联合前向**」，并说明"AR 和 NAR 可以在同一个 forward 里联合训练"。

#### ② `YuE2ForCausalLM.forward(labels=...)` —— AR 的 LM loss 分支

`src/yue2/modeling_yue2.py:561-565`，`tutorial/modeling_yue2.md` 注释原话：*"这个 loss 分支是为了'这个文件也能用于微调'而保留的"*。

但它是**裸 CE**：`F.cross_entropy(shift_logits, shift_labels)`，**没有 `ignore_index`、没有分段权重**。训练必须自己加 label mask（§4 表格第 3 行）。

#### ③ 模型本体

`YuE2Config` / `Backbone` / `DecoderLayer` / `Attention` / `MLP` / `RMSNorm` / `TimestepEmbedder` / `AudioPositionEmbedding` 全部是标准 `nn.Module`，无 bias、无自定义 CUDA 扩展，`DecoderLayer.forward` 里的 `torch.where` 合并是**可微的**。加载路径直接用 HF `from_pretrained`（`pipeline.py:210-223`），BF16。

### 1.3 参考实现：YuE **v1** 的 `finetune/`（在 git 历史里）

`git show upstream/YuE-v1:finetune/...`，提交 `4aa5bc4` / `d71f3c0`（PR #126）。是一套完整的 LoRA 微调栈：

```
finetune/core/preprocess_data_conditional_xcodec.py   # 数据预处理（Megatron mmap）
finetune/core/datasets/{indexed_dataset,gpt_dataset,blended_*.py}  # Megatron MMapIndexedDataset
finetune/core/tokenizer/mmtokenizer.py
finetune/scripts/train_lora.py                        # HF Trainer + PEFT LoRA + 手动 NCCL
finetune/config/ds_config_zero2.json                   # DeepSpeed ZeRO-2
finetune/scripts/run_finetune.sh                       # torchrun 启动器
```

**但它不能直接复用**：v1 是「两阶段 7B + 1B」架构、XCodec 离散码本、SentencePiece MM tokenizer。YuE2 是 AR–NAR MoT + 连续 VAE latent + Qwen tiktoken。**架构和数据格式完全不同**，只能借鉴工程骨架（数据预处理脚本分层、DeepSpeed 配置形态、resume 约定）。

### 1.4 生态里已有的 YuE2 训练实现（重要参考）

| 项目 | 内容 | 对我们的价值 |
|---|---|---|
| `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` (HF) | 社区训练的**语义 tokenizer head**（8 层 transformer，d=512，输入 MERT-v2-FullSong layer-20 特征，输出 32,768 码本）；配套 **NAR rank-32 LoRA**（含 `vae2llm`/`llm2vae` 全量替换）；带 `scripts/`（`joint.py` / `nar_lora.py` / `ar_lora.py` / `ar_prep.py` / `teacher_train.py` …）；还有数据集 `Mothersuperior/yue2-minted-corpus`（4,732 首自产歌曲，含 `{name, src, style, lyrics, codec}`） | **直接可用**：解决了"真实音频 → 语义 token"的缺口。top-1 只有 ~18.9%，但配套的 NAR LoRA 就是在这个噪声水平下训出来的 |
| `AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio` | 面向消费级 GPU 的 YuE2 LoRA 训练器：NF4 预量化权重缓存、AR/NAR 分支独立 LoRA、原生 key 命名导出（`model.layers.N.nar_self_attn.…lora_A/lora_B`）、ComfyUI 布局 | 权重导出格式与显存工程的参考 |
| `Bemly/audio.cpp` | YuE2 的 C++ 推理移植 | 无（非训练），但它的 `yue2.nar_lora` / `semantic_prefix` 文档侧面确认了 LoRA 的加载语义 |
| 论文 arXiv:2609.33757 | YuE2 技术报告 | **训练配方的唯一权威来源**（§2 全部来自它） |

---

## 2. 训练目标定义（论文 + 代码对齐）

### 2.1 模型分解

对文本/歌词 `y`、符号谱面 `s`、语义 token `c`、声学 latent `z`：

```
p_θ(s, c, z | y) = p_θ,AR(s, c | y) · p_θ,NAR(z | y, s, c)
```

| 符号 | 含义 | 帧率 / 形状 | 仓库对应 |
|---|---|---|---|
| `y` | style + lyrics | 文本 | `protocol.SongRequest.text()` |
| `s` | ABC 谱面 | 文本 | `protocol.ABC_START/ABC_END` |
| `c` | 语义 token（32,768 码本） | **25 Hz**，1 token = 1 frame | `protocol.CODEC_OFFSET=151853`, `CODEC_SIZE=32768` |
| `z` | 声学 VAE latent | **25 Hz**，64 维连续 | `modeling_vae.py`，下采样 1920（48kHz→25Hz） |

AR 序列的固定排布：

```
[EOD] text_tokens [ABC_START] abc_tokens [ABC_END] [MUSIC_START] semantic_tokens [MUSIC_END]
```

### 2.2 AR 目标

```
L_AR = -(1/|A|) Σ_{i∈A} log p_θ(w_i | w_<i)
```

`A` = **payload token + 闭合标记**（论文措辞）。落到本仓库的具体含义：

| 位置 | 是否计入 loss | 理由 |
|---|---|---|
| `EOD` | ❌ | prompt 给定 |
| text_tokens | ❌（默认，可配） | prompt 给定；可作为辅助 LM 任务打开 |
| `ABC_START` | ❌ | prompt 给定（`token_prefixes` 总是带） |
| abc_tokens | ✅ | 推理时由模型生成 |
| `ABC_END` | ✅ | 推理时由模型生成（`sampling.py` 里 ABC 阶段以 `ABC_END` 为终止符） |
| `MUSIC_START` | ❌ | prompt 给定 |
| semantic_tokens | ✅ | 推理时由模型生成 |
| `MUSIC_END` | ✅ | 推理时由模型生成（`sampling.py` 语义阶段终止符） |

> ⚠️ 推理端的**词表屏蔽**（`sampling.py` 的 `distribution()`）在训练端必须镜像：ABC 阶段只允许普通文本 token，语义阶段只允许 `CODEC_OFFSET..CODEC_OFFSET+CODEC_SIZE`。否则模型会学出"在语义阶段吐文本 token"的坏行为。

### 2.3 NAR 目标（flow matching）

```
z_0 = VAE.encode(audio)                    # 干净 latent [T, 64]
ε   ~ N(0, I)                              # [T, 64]
z_t = (1 - t) · z_0 + t · ε                # t ∈ (0, 1)
v*  = ε - z_0                              # 回归目标
L_FM = (1/(64·|Z|)) Σ || v_θ(z_t, t, y, s, c)_i - (ε_i - z_0,i) ||²
```

**与仓库代码的对齐点（极易踩坑）**：

- 方向：`t=1` 是噪声，`t=0` 是数据。`nar.py:180-192` 的 ODE 正是 `state = state - v * dt`（从 t=1 走到 t=0）。
- **`t` 传给模型前要过 `logit`**：推理端 `nar.py:186` 算 `raw = logit(t)`，而 `modeling_yue2.py:603-606` 的 `_shift_t_value` 内部做 `sigmoid(raw)` 再做 shift。**训练必须同样传 `logit(t)`，不是 `t`。**
- `timestep_shift`：`YuE2Config` 默认 `1.0`（= 不 shift）。shift 是在 sigmoid 之后施加的：`t' = s·t / (1 + (s-1)t)`。训练/推理必须用同一个 `s`（以发布 `config.json` 为准）。
- `t` 的采样分布论文未给出。**建议**：先按均匀 `U(0,1)` 起步（与 SD3/Flux 的 logit-normal 相比更保守），再按 loss 曲线调；每个样本一个标量 `t`（不是每帧一个）。
- `ε` 的生成方式：推理端是"整曲一次性 CPU FP32 抽样再切片"（`nar.py:45-46`）。训练端**不需要**复刻这个 RNG 契约，只要每帧独立同分布即可（这是训练自由度的合法来源）。

### 2.4 联合损失与任务混合

```
L = 0.25 · L_AR + L_FM
```

论文还定义了**四种任务设置**的混合采样：

| 任务 | score | semantic | acoustic latent |
|---|---|---|---|
| T1 | ✅ | ✅ | ✅ |
| T2 | ❌ | ✅ | ✅ |
| T3 | ✅ | ❌ | ✅ |
| T4 | ❌ | ❌ | ✅ |

以及**文本/歌词分别或同时丢弃**的 dropout。目的：让同一个 checkpoint 同时支持"创作 / 编辑 / 翻唱 / 有无规划对照"。

**本仓库如何落地这个混合**（关键设计）：

- **丢 score**：序列变成 `[EOD][text][ABC_START][ABC_END][MUSIC_START][semantic…][MUSIC_END]`（与 `cot="off"` 的 `token_prefixes` 完全一致）。
- **丢 semantic**：序列里没有 semantic token，NAR 只能看文本。
- **codec dropout**（`nar_velocity` 的 `nar_cond_end > 0` 分支）：semantic token **仍然留在序列里**（AR 仍然学它），但 NAR 的注意力被限制在 `[:nar_cond_end]`（纯文本前缀）。这是"防过拟合"的正则化，和"丢 semantic"是两件事，两者都要实现。
  - `nar_cond_end` 的正确取值 = **semantic token 段的起始位置**（即 `len(prefix_text_and_abc) + 1`），也就是"文本前缀长度"。
  - 推理端 `CachedNAR.__init__:121` 用 `visible_length = min(nar_cond_end, ar_length)` 截断缓存，与 `nar_velocity` 的掩码分支等价。

### 2.5 一次前向同时出两个 loss

论文的 MoT 结构天然支持：`DecoderLayer.forward` 的 `ar_mask` 分支让 AR 位置走 AR 专家、NAR 位置走 NAR 专家，二者共享注意力计算但**注意力掩码不同**：

| query \ key | AR 位置 | NAR 位置 |
|---|---|---|
| **AR query** | ✅ 因果 | ❌ 屏蔽（防未来信息泄漏） |
| **NAR query** | ✅ 全可见（条件通道） | ✅ 双向 |

因此**一次前向**可以同时拿到：
- AR：`lm_head(hidden[:, AR 段])` → CE
- NAR：`llm2vae(hidden[:, NAR 内容帧])` → MSE

**但 `YuE2ForCausalLM.forward()` 目前不支持 `ar_mask`**（`modeling_yue2.py:544-549` 调用 `self.model(...)` 时没传 `ar_mask`，也没法传自定义混合掩码）。→ 需要在 `training/` 里写一个训练专用的联合前向（§5.2）。

---

## 3. 关键阻塞：语义 tokenizer 未开源

### 3.1 事实

技术报告描述的语义 tokenizer 是一个 **4 阶段 curriculum**：

1. **多视角目标合成**：冻结的 MuQ + Qwen2-Audio-Instruct 编码同一录音 → 融合网络 → 共享的 **4 级残差 VQ**，产出 4 路 25 Hz 目标流。
2. **Stage 1 基础预训练**：masked-audio encoder 预测上述 4 路流。前端 = 24kHz 单声道 → 128-bin log-mel → 25 Hz ConvNeXt；骨干 = **24 层、1024 维 Conformer**。
3. **Stage 2 因果化**：自注意力从双向改成因果。
4. **Stage 3 有监督微调**：整曲（最长 360 秒），加 lyric CTC / mel 重建 / chroma 重建。
5. **Stage 4 语义量化**：在 Conformer 第 13 层后插入量化器，1024 维 → 投影 32 维 → 余弦相似度在 **32,768 码本**中选 `k_t`。每 40 ms 输出一个 15-bit 决策 → **25 Hz / 375 bit/s**。用 CVQ-VAE 的在线聚类码本更新稀有条目，验证集利用率 > 99%。

**部署时只需保留：log-mel/ConvNeXt 前端 + 因果 Conformer 第 0–13 层 + 量化器。**

**这一整套没有在 `m-a-p/YuE2-3B` 里发布**（仓库文件只有 `model.safetensors` / `modeling_yue2.py` / `qwen.tiktoken` / `config.json` / `weights_manifest.json` 等）。仓库代码也明说了：`src/yue2/modeling_vae.py:496` — *"This audio VAE is not the unreleased semantic audio tokenizer"*。

### 3.2 后果

| 训练目标 | 是否受阻塞 |
|---|---|
| AR loss | **被阻塞**。需要 `c`（语义 token）作为标签。自造语义 tokenizer = 复现 Stage 1–4，代价巨大（论文级工作量）。 |
| FM loss | **部分被阻塞**。latent 可以用已发布的 VAE encoder 直接得到 ✓，但 NAR 的条件里包含 `c`；没有 `c` 就只能做纯文本条件 → 与推理时"NAR 看得到语义 token"分布不一致。 |

### 3.3 三条数据路线

| 路线 | 做法 | 语义 token 来源 | 对齐质量 | 成本 | 适用 |
|---|---|---|---|---|---|
| **A. 自产（mint）** | 用已发布模型跑 `plan → generate_semantic → synthesize → decode`，落盘 `{style, lyrics, abc, semantic_tokens, latent, audio}` | **模型自己产的，天然 100% 对齐** | ⭐⭐⭐⭐⭐ | 每首 2–5 分钟 GPU 时间（6 卡并行，500 首 ≈ 半天） | **主力路线**。AR + NAR 都能训 |
| **B. 社区 head** | 用 `Mothersuperior/...-realaudio-tokenizer-v9` 把**真实音频** token 化（MERT-v2-FullSong layer-20 → 32,768 码） | 社区 head，top-1 ~18.9% | ⭐⭐⭐（噪声，但配套的 NAR LoRA 就是在这个噪声水平下训的） | 低（一次前向） | **真实音频适配**（音色/歌手 LoRA）。可与 A 混用 |
| **C. 自训 tokenizer** | 复现 Stage 1–4（Conformer + CVQ-VAE + 在线聚类码本） | 自己训 | ⭐⭐⭐⭐⭐（上限最高） | **极高**（论文级） | 除非要做"从零预训练"，否则**不建议** |

### 3.4 推荐组合

```
主路线 A（自产语料，训 AR + NAR）
   └── 语料：自产 500–2000 首（多风格/多语言/多结构）
   └── 混合：90% 自产 + 10% 公开真实音频（用路线 B token 化，作为正则项，防"只会唱自己"）
增强路线 B（真实音频适配）
   └── 用社区 head token 化真实音频 → 训练 NAR LoRA（配合社区 v9 NAR LoRA 作为初始化）
暂不做 C
```

> **为什么 A 是主力**：AR 阶段（学语义 token 的"语法"）对 token 精度极其敏感，噪声 token 会污染整个 LM 目标；自产语料的 token 是**模型自己的输出**，teacher forcing 下是完美的标签，能稳定降低 CE。而 NAR 阶段是连续回归目标，对输入 token 的噪声有一定容忍度（社区 v4/v5/v6 的实验正是这么做的）。
>
> 另外社区经验（Mothersuperior README）值得抄：**AR LoRA 训练步数不要超过 1500**，再往下会死记硬背训练曲目的 token 序列；并且要混入 ≥50% 的"锚定语料"防止小数据集导致 token 语法崩塌。

---

## 4. 训练 ↔ 推理对齐清单

> 这是本项目**最容易出错、也最难 debug**的部分。每一条都给出"推理端在哪"和"训练端必须怎么做"。

| # | 项目 | 推理端实现 | 训练端必须 | 陷阱 |
|---|---|---|---|---|
| 1 | **混合注意力掩码** | `modeling_yue2.py:668-685` / `nar.py:161-166` | AR→AR 因果；AR→NAR **屏蔽**；NAR→AR 全可见；NAR→NAR 双向 | 漏掉 AR→NAR 屏蔽 = 声学标签泄漏到文本预测 = 训练 loss 好看得离谱但推理崩 |
| 2 | **RoPE 位置** | `nar.py:122`：`arange(ar_length, ar_length+nar_length)` | 整条序列 `arange(S)`，AR 段占 `[0, A)`，NAR 段占 `[A, S)` | 用"每段各自从 0 开始"会与推理不符 |
| 3 | **latent 位置编码** | `nar.py:124-125`：`arange(nar_length)`（**chunk 局部**） | 同样用 chunk 局部序号 | 用全局帧号 → 推理时 chunk 起点对不上 |
| 4 | **AR label mask** | — | 只在 abc / abc_end / semantic / music_end 上算 CE（§2.2 表） | 用裸 CE 会让模型去学"复述 prompt" |
| 5 | **`t` 的 logit 空间** | `nar.py:186` → `modeling_yue2.py:604` sigmoid | 传 `logit(t)`，让模型内部做 sigmoid + shift | 直接传 `t` → shift 错位（当 shift=1 时看似没事，shift≠1 就全错） |
| 6 | **`timestep_shift`** | `config.timestep_shift` | 用同一个值 | 训练用 1.0、推理用别的 → 速度场尺度错位 |
| 7 | **1 token = 1 frame** | `tutorial/synthesize.md` §3 三重证明 | 语义 token 数 == latent 帧数 | 差一个 → latent_pos_embed 与内容错位 |
| 8 | **NAR 的 AR 前缀内容** | `nar.py:47`：`prefix + semantic[a:b] + [MUSIC_END]` | 训练样本的 AR 段必须以 `MUSIC_END` 结尾 | 少了 `MUSIC_END` → NAR 条件与推理不同 |
| 9 | **chunk 切分** | `protocol.chunk_ranges`：`(context - prefix_len - 3)//2` | 训练样本应按**同样的切分规则**构造（长曲切成多个独立 NAR 样本，每块只带自己那段 semantic token） | 整曲当一个样本训 > 8 分钟的曲 → 推理时会被切，位置编码不一致 |
| 10 | **NAR 段的 token id 被丢弃** | `modeling_yue2.py:666` 原地覆盖 | 同样在 NAR 位置覆写 embedding（START/END 的 latent 向量为 0，但也要被 `vae2llm + time + pos` 覆盖） | 只覆盖 content 帧、不覆盖 START/END → 两个哨兵变成"异类"，干扰双向注意力 |
| 11 | **prompt 构造** | `protocol.token_prefixes` | 训练必须调用同一个函数，不能自己拼字符串 | 手拼会漏 `EOD` / `ABC_START` / `MUSIC_START` / 结尾换行 |
| 12 | **词表屏蔽** | `sampling.py` 的 `distribution()` | 训练时用 mask 掉非法区间的 logits | 不屏蔽 → 模型学会在语义阶段输出文本 token |
| 13 | **数值 dtype** | 模型 BF16，VAE FP32 | 同；latent 在 VAE 侧 FP32、进入模型前转 BF16 | VAE decoder 权重必须 FP32（`modeling_vae.py` 有硬校验） |
| 14 | **TF32** | `pipeline.py` 设 `allow_tf32=False` + `set_float32_matmul_precision("highest")` | 训练**要开** TF32 / BF16 matmul，否则慢 3–5 倍 | 别复用 `YuE2Pipeline.__init__` |
| 15 | **`model.eval()` 限制** | `nar.py:241` 拒绝 `model.training` | 训练时模型必须是 `train()`；但 VAE 保持 `eval()`（冻结） | VAE 必须冻结（它有自己的 EMA 训练流程，不在这里训） |

---

## 5. 代码设计

### 5.1 目录结构（建议）

```
training/
├── plan.md                       ← 本文档
├── README.md                     ← 上手说明（跑通冒烟 → 跑通 LoRA）
├── requirements.txt              ← 额外依赖：peft? accelerate(已有) wandb? torchaudio? demucs?
├── configs/
│   ├── stage_ar_lora.yaml
│   ├── stage_nar_lora.yaml
│   ├── stage_joint_full.yaml
│   └── deepspeed/{zero2,zero3}.json
├── src/yue2_train/
│   ├── __init__.py
│   ├── args.py                   # dataclass 参数 + HfArgumentParser
│   ├── data/
│   │   ├── schema.py             # 一条样本的字段定义（见 §5.5）
│   │   ├── mint_corpus.py        # 路线 A：自产语料
│   │   ├── tokenize_semantic.py  # 路线 B：社区 head 推理
│   │   ├── build_latents.py      # 音频 → VAE latent（冻结 VAE，离线）
│   │   ├── dataset.py            # torch Dataset + packing
│   │   └── collate.py            # 变长 padding + 掩码张量
│   ├── model/
│   │   ├── joint_forward.py      # ★ 核心：批量化的 AR+NAR 联合前向
│   │   ├── masks.py              # 混合掩码构造（含 padding）
│   │   ├── split_layer.py        # （可选）MoT 拆分实现，见 §5.2.2
│   │   ├── lora.py               # LoRA 注入（AR 分支 / NAR 分支独立）
│   │   └── checkpoint.py         # safetensors 存取 + weights_manifest.json
│   ├── losses.py                 # AR CE(带 mask) + FM MSE + 组合
│   ├── trainer.py                # 训练循环（accelerate 或原生 DDP）
│   ├── evaluate.py               # teacher-forced loss / PPL / top-1 / velocity cosine
│   └── cli.py                    # python -m yue2_train.cli {prepare,train,eval}
├── scripts/
│   ├── 00_download_models.sh     # 拉 m-a-p/YuE2-3B + YuE2-Vae
│   ├── 01_mint_corpus.py
│   ├── 02_build_latents.py
│   ├── 03_train_ar_lora.sh
│   ├── 04_train_nar_lora.sh
│   └── 05_eval.sh
└── tests/
    ├── test_masks.py             # 掩码规则单测（4 条规则）
    ├── test_joint_forward.py     # ★ 与 nar_velocity 数值等价（B=1，atol=1e-5）
    ├── test_losses.py            # loss 手算校验
    └── test_chunking.py          # 与 protocol.chunk_ranges 一致
```

> **原则**：`src/yue2/` 一个字都不改。那是发布出去的推理包，`storage.copy_model_files` 会把 `src/yue2/*.py` 的 sha256 写进 manifest，改动会破坏推理侧的产物校验。训练侧需要的改动，全部用 `training/src/yue2_train/` 里的新代码或 `nn.Module` 包装实现。

### 5.2 核心：批量化的联合前向

#### 5.2.1 最小正确版本（Phase 1 先做这个）

```python
def joint_forward(model, batch, *, drop_score, drop_semantic, codec_dropout, generator):
    """
    batch: 见 §5.5，每个样本含
      ar_tokens   : LongTensor [A]      # EOD text [ABC_START] abc [ABC_END] [MUSIC_START] semantic [MUSIC_END]
      latent_0    : FloatTensor [T, 64] # VAE encoder 出的干净 latent（FP32）
      nar_cond_end: int                 # 文本前缀长度（codec dropout 用）
    返回: loss_ar, loss_fm, 各项标量
    """
    B, S = padded_ids.shape                     # S = max(A + T + 2)
    # 1) token embedding
    token_emb = model.model.embed_tokens(padded_ids)          # [B, S, H]

    # 2) NAR 位置的 hidden 覆写（START=0 / content=x_t / END=0）
    x_nar = torch.zeros(B, N_max, model.config.latent_dim, dtype=..., device=...)
    x_nar[valid_slice] = x_t                                   # 只填 content 帧
    h_nar = model.vae2llm(x_nar)                               # [B, N_max, H]
    h_nar = h_nar + model.time_embedder(t_shift)[:, None, :]  # t 是 [B] 的标量（logit 空间）
    h_nar = h_nar + model.latent_pos_embed(local_pos)[None]    # 局部序号 0..N_max-1
    token_emb.scatter_(1, nar_slot_index[..., None].expand(-1, -1, H), h_nar)

    # 3) 混合掩码（bool 或 additive float，见下）
    attn_mask = build_hybrid_mask(ar_mask, nar_mask, valid_mask, nar_cond_end)

    # 4) 位置
    position_ids = torch.arange(S, device=...).expand(B, S)    # 扁平 0..S-1

    # 5) 骨干（触发 MoT 路由）
    hidden, _ = model.model(inputs_embeds=token_emb, position_ids=position_ids,
                            use_cache=False, attention_mask=attn_mask, ar_mask=ar_mask)

    # 6) AR loss：只在 AR 段内做 next-token shift
    logits = model.lm_head(hidden[:, :A_max])                  # [B, A_max, V]
    loss_ar = masked_ce(logits, ar_labels, ar_loss_mask)

    # 7) FM loss
    v_pred = model.llm2vae(hidden)[b, content_index]           # [B, T_max, 64]
    loss_fm = masked_mse(v_pred, eps - latent_0, frame_valid_mask)
```

#### 5.2.2 优化版本（Phase 3，可选但强烈建议）

仓库现有 `DecoderLayer` 在 MoT 分支里**对每个位置都算两套专家**（`torch.where` 需要两个分支都算），等于 **2× 浪费算力**。而实际上：

- AR 行只需要 AR 专家，NAR 行只需要 NAR 专家；
- AR query 只看 AR key（被屏蔽），NAR query 看 AR key ∪ NAR key。

所以可以把一次 SDPA **拆成两次**：
- AR 行：`sdpa(q_ar, k_ar, v_ar, is_causal=True)` → `o_proj_ar`
- NAR 行：`sdpa(q_nar, cat([k_ar, k_nar]), cat([v_ar, v_nar]))` → `o_proj_nar`

这正是 `CachedNAR.velocity`（`nar.py:161-166`）在推理端已经用过的写法。

**收益**：
1. 算力 ≈ **减半**（不再对 NAR 位置算 AR 专家）；
2. 两次 SDPA 分别是"因果"和"无掩码"，可以走 **flash backend**（PyTorch SDPA 的 flash 不支持任意 `attn_mask`），而混合掩码会把 attention 打到 memory-efficient 后端；
3. 不需要构造 `[B, 1, S, S]` 掩码张量（S=6000 时 float32 是 144MB，bool 是 36MB）。

**代价**：需要写一份 `DecoderLayer` 的训练版实现（`model/split_layer.py`），并用 `tests/test_joint_forward.py` 证明它与 `nar_velocity` 数值等价。

#### 5.2.3 padding 与 NaN 陷阱

- batch 内样本长度不同 → 右侧 padding。**被 pad 的 query 行如果一个 key 都看不到，softmax 会出 NaN**。
  - 方案 A：给 padding 行一个"可见自己"的位置（`diagonal`），然后把它们的输出乘 0；
  - 方案 B：用 `torch.nan_to_num`；不推荐，会掩盖真实 NaN。
- **优先方案**：用 §5.2.2 的拆分实现——AR 行是矩形的 causal（无 padding 问题，因为 AR 段在左），NAR 行 concat 后需要处理 padding 列（把 padded 列的 mask 掉）。
- 混合掩码用 **bool**（`True` = 可见）比 additive float（`-inf`）更省内存，且避免全遮蔽行的 NaN 传播差异。但要确认 `DecoderLayer` 里 `attention_mask.dtype != torch.bool` 的判断（`modeling_yue2.py:281-282`）——bool 会被跳过 `.to(query.dtype)`，SDPA 原生支持 bool mask，OK。

### 5.3 损失

```python
# AR：带 ignore_index 的分段 CE
loss_ar = F.cross_entropy(
    shift_logits.view(-1, V), shift_labels.view(-1),
    ignore_index=-100, reduction='mean')   # reduction='mean' 只对非忽略项求平均

# FM：帧级 masked MSE
loss_fm = ((v_pred - (eps - z0))**2).mean(-1)      # [B, T]
loss_fm = (loss_fm * frame_valid).sum() / frame_valid.sum().clamp(min=1)

# 组合
loss = args.w_ar * loss_ar + args.w_fm * loss_fm    # 论文：0.25 / 1.0
```

**`w_ar = 0.25`** 来自论文。要注意：AR 的 CE 量级 ≈ 2–4 nats，FM 的 MSE 量级 ≈ 1（latent 已归一化）。0.25 是论文在**全量训练**下的取值；做 LoRA 微调时通常需要重新标定（建议先跑 100 step 看两个 loss 的曲线，必要时把 `w_ar` 调到 0.1–1.0）。

### 5.4 任务混合的实现

在 `collate` 阶段做（因为它会改变序列长度）：

| 开关 | 做法 |
|---|---|
| `p_drop_score` | 以概率 p 把 `abc_tokens` 段删掉（保留 `ABC_START`+`ABC_END`），对齐 `cot="off"` 的 `token_prefixes` |
| `p_drop_semantic` | 以概率 p 删掉 `semantic_tokens` 段 |
| `p_codec_dropout` | 以概率 p 设 `nar_cond_end = 文本前缀长度`，让 NAR 看不到 semantic token（**但 token 仍在序列中**） |
| `p_drop_text` / `p_drop_lyrics` | 把 `[Tags]` / `[Lyrics]` 内容置空（保留标签行，结构不变） |

> 三者是**独立**的：`drop_semantic` 是"任务里没有这个模态"，`codec_dropout` 是"这个模态还在但不给你看"。

### 5.5 数据管线

#### 样本 schema（建议 `training/data/schema.py` 定义）

```python
@dataclass
class SongSample:
    song_id: str
    style: str            # 进入 [Tags]
    lyrics: str          # 进入 [Lyrics]
    abc: str             # ABC 文本（可为空）
    semantic: np.ndarray  # int32 [T]      # 0..32767（不含 CODEC_OFFSET）
    latent: np.ndarray   # float32 [T, 64] # VAE encoder 后验均值
    audio_path: str | None
    source: str          # "minted" | "real" | "public"
```

#### 三步离线预处理

```
Step 1  mint（路线 A）：跑 YuE2Pipeline，落盘 {style, lyrics, abc, semantic.npy, latent.npy, audio.flac}
Step 2  build_latents：对真实音频跑冻结的 YuE2VAE.encode()，落盘 latent.npy [T,64]（FP32）
Step 3  tokenize_semantic（路线 B，可选）：跑社区 head，落盘 semantic.npy
```

**关键约束**：
- `latent` 与 `semantic` 的帧数必须相等（1 token = 1 frame）。不一致的样本直接丢弃并计数上报。
- VAE encoder 是 `@torch.inference_mode()`（`modeling_vae.py:490`）→ **本来就只能离线用**，正好符合"VAE 冻结、预编码"的设计。
- VAE latent 用**后验均值**（`sample=False`，默认），不要采样——保证可复现。

#### Dataset / packing

- 论文说"整曲打包，不跨样本切分"（context = 24,576）。
- 但本项目里 AR 段和 NAR 段是**同一个序列**（S = A + T + 2）。一首歌 3 分钟 → T = 4500 帧，AR 段 ~1500 token，S ≈ 6000。
- **建议 v1 不做 packing**，直接"一样本一 step"，batch 内按长度排序减少 padding。这样最简单、最容易和推理对齐。
- 后续若要提吞吐，再引入 packing（注意：packing 会让 attention 跨样本，**必须保证 AR→NAR 屏蔽规则不被破坏**，跨样本只能 AR→AR 因果，NAR 不能跨样本看别人的 latent —— 复杂度陡增，建议 v1 不做）。

#### 采样器

- 变长 + batch：按 `S` 长度排序分桶（bucket sampler），减少 padding 浪费。
- `drop_last=True`（避免 batch 内样本数不同导致的不确定性）。
- `num_workers` 要注意：minted 语料的 latent 是 `.npy`，用 `np.load(mmap_mode='r')` 零拷贝。

### 5.6 分布式与 LoRA

#### 硬件现状

| 项 | 值 |
|---|---|
| GPU | 3× RTX 3080 (20GB) + 3× RTX 3090 (24GB)，共 6 卡 |
| CPU / RAM | 56 核 / 188 GB |
| 磁盘 | `/` 仅剩 **26 GB**（98% 已用）⚠️ |
| 互联 | 消费卡，无 NVLink（推测走 PCIe）；NCCL 走 P2P |
| 软件 | torch 2.10.0+cu128, transformers 4.57.6, accelerate 1.13.0（**未使用**）；`peft`/`deepspeed`/`wandb` **未安装** |

#### 显存估算（3.58B 参数，实测口径来自 config 推导）

| 方案 | 每卡显存（6 卡分片） | 备注 |
|---|---|---|
| **LoRA（AR 或 NAR 分支）** | 权重 BF16 7.2GB（**不分片**，每卡都放一份）+ 激活 | 最省。20GB 卡放得下。可 DDP（无需 FSDP） |
| **全参 + FSDP2 全分片** | 权重 BF16 1.2 + 梯度 BF16 1.2 + Adam(fp32 m,v) 9.6 ≈ **12 GB** + 激活 | 24GB 卡可行；**20GB 卡偏紧**（需要 `limit_all_gathers` / activation checkpointing） |
| **全参 + FSDP2 + 优化器 CPU offload** | 权重/梯度 ~2.4GB + 激活 | 最稳但慢 2–3 倍 |
| **全参 + ZeRO-3 + offload** | 同上 | 需要装 deepspeed |

> **注意 MoT 双专家让激活显存 ×2**（每层两个专家的中间激活）。§5.2.2 的拆分实现能省掉一半。

#### 三个训练档位

| 档位 | 目标 | 可训参数 | 分布式 | 预计规模 |
|---|---|---|---|---|
| **L0 冒烟** | 打通数据→前向→loss→反向→存盘 | 无（只测前向/反向） | 单卡 | 分钟级 |
| **L1 LoRA** | 风格/歌手/音色适配 | AR 分支 or NAR 分支的 LoRA（r=16/32/64） | DDP（6 卡） | 1–3 天 |
| **L2 全参** | 领域继续预训练 | 全部 3.58B | FSDP2（6 卡） | 数周 |

#### LoRA 注入设计

**关键点：AR 分支和 NAR 分支是两个独立的专家，必须分开注入、分开导出。**

- AR 分支 target modules：`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`
- NAR 分支 target modules：`nar_self_attn.{q,k,v,o}_proj`, `nar_mlp.{gate,up,down}_proj`
- **额外的 NAR 专属模块**：`vae2llm` / `llm2vae`（社区的 NAR LoRA 就是**全量替换**这两个 Linear）+ `time_embedder`（可选）

导出 key 命名建议与生态一致（便于 ComfyUI / audio.cpp 加载）：
```
model.layers.{i}.nar_self_attn.q_proj.lora_A [r, in]
model.layers.{i}.nar_self_attn.q_proj.lora_B [out, r]
```

#### FSDP2 注意事项

- 模型的 `_no_split_modules = ["DecoderLayer"]`（`modeling_yue2.py:450`）已经声明好了。
- **MoT 双专家层**：每层有 6 个大 Linear（AR attn 4 + AR mlp 3 + NAR attn 4 + NAR mlp 3 = 实际 10 个）+ 4 个 RMSNorm + 2 个 Linear。FSDP2 的 `fully_shard` 按模块粒度包裹，Layer 内的小模块不分片 → 单层参数量 ~100M × 2 bytes = 200MB，all-gather 时是 200MB 的临时 buffer，可接受。
- `latent_pos_embed.pe` 是 **buffer**（50MB FP32），不进 optimizer，但会被 all-gather → 建议 `persistent=False`？不行——checkpoint 里需要有它才能 `from_pretrained` 加载。保持 persistent，但要意识到它在每层……不，它只在模型顶层，OK。
- 梯度检查点：`model.gradient_checkpointing_enable()`（HF 的 `PreTrainedModel` 已支持 `supports_gradient_checkpointing=True`）—— 但 **HF 的实现是给 `DecoderLayer.forward` 加 `use_reentrant` 的 checkpoint 包装**，而 `DecoderLayer.forward` 有 8 个参数（含 `ar_mask`），HF 的 `_gradient_checkpointing_func` 会把 kwargs 一起传进去，**应该能工作，但必须实测**（`use_reentrant=False` 更安全，支持 kwargs）。
  - ⚠️ 风险：HF 的 `gradient_checkpointing_enable` 依赖 `self.gradient_checkpointing` 属性，且在 `PreTrainedModel.forward` 里调用 `_gradient_checkpointing_func`。本仓库 `YuE2ForCausalLM.forward` **没有**这段逻辑（HF 的基类 `forward` 被覆盖了）。所以 `gradient_checkpointing_enable()` **可能完全无效**。→ **需要在 `training/` 里自己实现 checkpoint 包装**（在 `split_layer.py` 或包装 `DecoderLayer`）。

### 5.7 Checkpoint

- 格式：**safetensors**，key 命名沿用推理侧（`model.*` / `lm_head.*` / `llm2vae.*` / `vae2llm.*` / `time_embedder.*` / `latent_pos_embed.pe`），这样 `YuE2ForCausalLM.from_pretrained()` 能直接加载 → **训完可以立刻用 `YuE2Pipeline` 跑推理验证**。
- 生成 `weights_manifest.json`（sha256 per shard）以保持 `storage.model_identity()` 的校验链完整（`storage.py:105`）。
- 训练态另存：optimizer state / scheduler state / RNG state / step / config / 数据集版本 → 放 `training/ckpt/<name>/state.pt`。
- LoRA 导出：单独存 `lora.safetensors` + 元数据（rank / alpha / target modules / scale）。

### 5.8 评测

| 指标 | 定义 | 用途 |
|---|---|---|
| `L_AR`（teacher-forced） | 在 held-out 上算分段 CE | 主指标，**必须和验证集保持不变的任务混合** |
| 语义 token top-1 / top-5 | teacher forcing 下 `argmax` 命中率 | 直观的 AR 质量 |
| 语义 token PPL | 按序列算困惑度 | 与社区 AR LoRA 可比 |
| `L_FM` | held-out flow loss | NAR 质量 |
| velocity cosine | `cos(v_pred, v*)` | NAR 与推理一致性的代理 |
| 音频级 | LTAS 距离 / mel L1 / stereo correlation | 端到端（需要解码，费时） |
| 采样级 | 用固定 seed 生成 N 首，盲听/打分 | 最终判据 |

> 评测的**关键纪律**：验证集的**任务混合比例固定**，且**不参与 dropout**。否则 loss 曲线不可比。

---

## 6. 训练配置（草案）

### 6.1 推荐起点（LoRA, L1）

```yaml
# configs/stage_nar_lora.yaml（先训 NAR，因为它最不需要"好"的语义 token）
model:
  path: m-a-p/YuE2-3B
  dtype: bfloat16
  gradient_checkpointing: true      # 自己实现，见 §5.6
  attn_impl: sdpa
data:
  manifest: data/minted/train.jsonl
  val_manifest: data/minted/val.jsonl
  max_song_seconds: 240
  packing: none
  drop_score_p: 0.25
  drop_semantic_p: 0.0        # NAR 阶段语义 token 是**条件**，不要丢
  codec_dropout_p: 0.10
  drop_text_p: 0.05
  drop_lyrics_p: 0.05
loss:
  w_ar: 0.25
  w_fm: 1.0
  ar_segments: [abc, abc_end, semantic, music_end]
optim:
  name: adamw
  lr: 1e-4
  betas: [0.9, 0.99]
  weight_decay: 0.01
  warmup_ratio: 0.03
  lr_schedule: cosine
  grad_clip: 1.0
lora:
  branch: nar                    # nar | ar | both
  r: 32
  alpha: 32
  dropout: 0.05
  targets: [nar_self_attn.{q,k,v,o}_proj, nar_mlp.{gate,up,down}_proj]
  full_replace: [vae2llm, llm2vae]
runtime:
  micro_batch: 1
  grad_accum: 8
  max_steps: 1500               # ⚠️ 社区经验：AR LoRA 不要超过 ~1500 步
  seed: 1234
  save_every: 200
  log_every: 10
```

### 6.2 时间分布采样

论文没给。工程建议：

```
t ~ Beta(a, b) 或 U(0,1) 起步
推荐：先 U(0,1) 跑通；若 v_θ 在 t→0 附近明显欠拟合，再换 logit-normal
```

### 6.3 里程碑

| 里程碑 | 交付物 | 验收标准 |
|---|---|---|
| **M0 环境与数据准备** | 拉模型、跑通现有推理（`examples/generate.py`）、建 `training/` 骨架 | 能生成一首完整歌曲；模型 sha256 校验通过 |
| **M1 前向对齐** | `training/src/yue2_train/model/{masks,joint_forward}.py` | `tests/test_joint_forward.py`：B=1 时新实现与 `YuE2ForCausalLM.nar_velocity` 数值等价（atol 1e-5）；掩码 4 条规则单测通过 |
| **M2 损失与单步训练** | `losses.py` + 单卡训练循环 | 反向传播后 loss 下降；显存占用符合预期；能存/读 checkpoint |
| **M3 数据管线** | `mint_corpus.py` + `build_latents.py` + `dataset.py` | 产出 ≥100 首自产语料；帧数一致性 100% 通过 |
| **M4 LoRA 训练（单机/多卡）** | `lora.py` + `trainer.py` | 6 卡 DDP 跑通；held-out `L_FM`/`L_AR` 下降 |
| **M5 评测与推理闭环** | `evaluate.py` + checkpoint 导出 | 用训好的 LoRA 走 `YuE2Pipeline` 生成音频，与基线对比 |
| **M6 优化（可选）** | `split_layer.py`（拆分 MoT + flash） | 与 M1 实现数值等价；吞吐提升 ≥ 1.5× |
| **M7 全参 FSDP2（可选）** | FSDP2 trainer | 6 卡跑通；显存不 OOM |

---

## 7. 关键风险与对策

| # | 风险 | 影响 | 对策 |
|---|---|---|---|
| 1 | **语义 tokenizer 未开源** | AR 训练缺标签 | 走路线 A（自产）；或路线 B（社区 head，容忍噪声） |
| 2 | **社区 head top-1 仅 ~18.9%** | 真实音频上的 AR 监督噪声大 | 主用路线 A；路线 B 只用于 NAR 连续目标；并配套社区 NAR LoRA 初始化 |
| 3 | **磁盘只剩 26 GB** | 语料/音频/latent/checkpoint 全部放不下 | ① 只存 latent（float32 [T,64]，3 分钟曲 ≈ 4500×64×4 = 1.15MB）+ semantic（int32，18KB），**不存音频**；② latent 存 float16 减半；③ 自产语料的音频是模型生成的，可随时重跑；④ 清理 `/` 上的其他大文件。**强烈建议先做磁盘清理** |
| 4 | **HF 的 `gradient_checkpointing_enable()` 可能无效** | OOM | 在 `training/` 里自己包装 `DecoderLayer`，`use_reentrant=False` |
| 5 | **`DecoderLayer` 的 MoT 分支算力浪费 2×** | 训练慢 | §5.2.2 拆分实现 |
| 6 | **全行被 mask → softmax NaN** | 训练崩 | 拆分实现 + 对 padding 行做零化处理 + 加 `torch.isfinite` 断言 |
| 7 | **长曲 chunk 切分不一致** | 推理质量掉 | 训练样本按 `protocol.chunk_ranges` 同规则切 |
| 8 | **AR LoRA 过拟合**（社区踩过：>1500 步开始背曲） | 生成结果僵硬 | 早停 + 混入 ≥50% 锚定语料 + 固定 seed 抽样试听 |
| 9 | **许可** | 商业使用违法 | YuE2 权重是 **CC BY-NC 4.0**，衍生权重同样非商用。训练数据（尤其是真实音频）需自行确认授权 |
| 10 | **消费卡互联慢** | 多卡扩展效率低 | 6 卡 DDP 梯度同步走 PCIe；LoRA 梯度量小，影响有限；避免超大 batch 的通信瓶颈 |
| 11 | **`model.safetensors` 需要联网下载**（约 7.3GB） | 无法开始 | `huggingface-cli download m-a-p/YuE2-3B --local-dir ...`；注意磁盘 |

---

## 8. 附录

### A. 关键常量速查

| 常量 | 值 | 出处 |
|---|---|---|
| 采样率 / 声道 | 48000 / 2 | `YuE2VAEConfig` |
| VAE 下采样 / 帧率 | 1920 / 25 Hz | `YuE2VAEConfig` |
| latent 维度 | 64 | `YuE2Config.latent_dim` |
| 语义码本 / 偏移 | 32768 / 151853 | `protocol.CODEC_OFFSET`, `CODEC_SIZE` |
| 上下文长度 | 24576 | `protocol.CONTEXT` |
| 参数量 | ~3.58B | config 推导，与论文一致 |
| 特殊 token | `EOD`=151643, `ABC_START/END`=151847/151848, `MUSIC_START/END`=151851/151852, `LATENT_START/END/PAD`=184621/184622/184623 | `protocol.py:7-12` |
| ODE 步数 / 方法 | 32 / midpoint（Heun 二阶） | `GenerationConfig` |
| 联合损失权重 | `0.25 * L_AR + 1.0 * L_FM` | 论文 §训练目标 |

### B. 关键代码位置索引

| 想改什么 | 去哪 |
|---|---|
| 模型定义 / MoT 路由 | `src/yue2/modeling_yue2.py:227-304`（`DecoderLayer`） |
| 训练参考前向（NAR） | `src/yue2/modeling_yue2.py:608-700`（`nar_velocity`） |
| AR loss（裸 CE） | `src/yue2/modeling_yue2.py:561-565` |
| 混合掩码规则 | `src/yue2/modeling_yue2.py:668-685` / `src/yue2/nar.py:161-166` |
| prompt 构造 | `src/yue2/protocol.py:115-126`（`token_prefixes`）/ `:129-138`（`negative_prefix`） |
| 词表屏蔽 | `src/yue2/sampling.py`（`distribution`） |
| chunk 切分 | `src/yue2/protocol.py:141-145`（`chunk_ranges`） |
| ODE 求解 + 噪声契约 | `src/yue2/nar.py:34-48`（`song_chunks`）/ `:169-197`（`solve`） |
| VAE encode/decode | `src/yue2/modeling_vae.py:490-538` |
| checkpoint / manifest | `src/yue2/storage.py:33-45`（白名单）/ `:105+`（`model_identity`） |
| 数值等价测试（基准） | `tests/test_nar.py:79` |
| loss 分支测试 | `tests/test_model.py`（含 `labels` 用例） |

### C. 参考资料

- YuE2 技术报告：https://arxiv.org/abs/2609.33757 （训练目标、损失权重、任务混合、tokenizer curriculum、参数量、context 长度）
- 官方仓库（推理侧）：https://github.com/multimodal-art-projection/YuE
- YuE v1 的 LoRA 微调栈（git 历史 `upstream/YuE-v1:finetune/`）：https://github.com/multimodal-art-projection/YuE/tree/YuE-v1
- 社区语义 tokenizer + NAR LoRA + minted 语料：https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4
- 社区 LoRA 训练器（NF4 缓存、原生 key 导出）：https://huggingface.co/AcademiaSD/YuE2-3B-NF4-for-LoRA-Training
- 仓库内中文深度教程（本方案的事实依据）：`tutorial/modeling_yue2.md`（§14 联合前向）、`tutorial/synthesize.md`（§11 掩码、§13 ODE）、`tutorial/chunk.md`（长度账本）、`tutorial/nar.md`（推理实现）
