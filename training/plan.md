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
| 最大阻塞？ | **语义 tokenizer（MERT2 + CVQ-VAE + 32,768 码本量化器）未开源**（`src/yue2/modeling_vae.py:496` 明确写了 "This audio VAE is not the unreleased semantic audio tokenizer"）。**但只卡"真实音频 → 训练标签"这一个方向，推理端完全不受影响**（推理时 semantic token 是模型自回归"生成"的，不是"编码"的 —— 见 §3.1.1）。 |
| 训练目标是什么？ | 论文级配方：**联合损失 `L = 0.25 · L_AR + L_FM`**，一个 28 层 AR–NAR Mixture-of-Transformers 骨干，一次前向同时算自回归 LM loss 和 flow-matching loss。 |
| 推荐路线？ | **L1 路线 = LoRA 微调 + 自产（mint）语料**。理由见 §3.3。 |
| 本机跑得动吗？ | 6 卡（3×RTX3080 20GB + 3×RTX3090 24GB）/ 56 核 / 188GB 内存 → **LoRA 完全够**，**全参 FSDP2 也够但吃紧**。真正的短板是 **磁盘只剩 26GB**（见 §7 风险 3）。 |
| 代码改哪里？ | **尽量不改 `src/yue2/`**（那是发布出去的推理包，有 sha256 校验和导出边界）。训练代码全部放 `training/`，以 `import yue2` 的方式复用推理侧组件。 |
| 社区有现成教程吗？ | **有，而且比预期完整得多**。源头是 **Mothersuperior（作者 Kytra）手写的训练器** → 沉淀进 **`ostris/ai-toolkit` PR #1042** → 分化出 Ruach Studio / ComfyUI-FL-YuE2 等。完整脉络见 **§9 生态脉络**。 |
| 该抄谁？ | **框架抄 ai-toolkit，资产抄 Mothersuperior，配方参考 ComfyUI-FL-YuE2 的 `ai_toolkit_joint_v1`**。完整取舍见 **§9.4 我们的组合结论**。 |

> ⚠️ 本文档 §2–§8 的初稿写于深入调研社区实现之前。**§2.5 / §5.3 / §5.5 / §5.6 / §5.8 / §6.1 已按社区实测结论修订**（新增 KL 正则项、abc_dropout=0.5、AR 用整曲 / NAR 用 60s 窗口的分歧、音频域 loss 与 LTAS 指标、NAR 分支独立 lr 等）。修订点集中列在 **§10 修订记录**。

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

> ⚠️ 本表只是**速览**。完整的"谁参考了谁、谁是主干"见 **§9 生态脉络**；可下载的资产清单见 **§3.5**。

| 项目 | 内容 | 对我们的价值 |
|---|---|---|
| `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` (HF) | 社区训练的**语义 tokenizer head**（8 层 transformer，d=512，输入 MERT-v2-FullSong layer-20 特征，输出 32,768 码本）；配套 **NAR rank-32 LoRA**（含 `vae2llm`/`llm2vae` 全量替换）；带 `scripts/`（`joint.py` / `nar_lora.py` / `ar_lora.py` / `ar_prep.py` / `teacher_train.py` …）；还有数据集 `Mothersuperior/yue2-minted-corpus`（4,732 首自产歌曲，含 `{name, src, style, lyrics, codec}`） | **直接可用**：解决了"真实音频 → 语义 token"的缺口。top-1 只有 ~18.9%，但配套的 NAR LoRA 就是在这个噪声水平下训出来的 |
| **`ostris/ai-toolkit` PR #1042** | 把 YuE2 训练搬进通用训练框架：YAML 配置、`arch: "yue2"`、AR/NAR 双 target、`abc_dropout: 0.5`、`ar_kl_weight: 0.2`，可读 loss key `loss/ar_ce` / `loss/ar_kl` | ⭐ **我们写训练器的最佳模板**（§9.3 层 ③） |
| **`ComfyUI-FL-YuE2`** | 唯一公开的 AR+NAR **联合**配方 `ai_toolkit_joint_v1`，附 benchmark（9.03 GB / 236.0 s vs 旧版 11.60 GB / 444.1 s，**1.88× 快**） | ⭐ **配方对照组**（§9.3 层 ④） |
| **`Ruach Studio`** | 把研究配方规模化：109,250 首 / 6,650 小时；3×3090 峰值 21.1 GB / 3.7 s/step；Modal 托管 | ⭐ **显存与吞吐预算参照**（§9.3 层 ⑤） |
| `AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio` | 面向消费级 GPU 的 YuE2 LoRA 训练器：NF4 预量化权重缓存、AR/NAR 分支独立 LoRA、原生 key 命名导出（`model.layers.N.nar_self_attn.…lora_A/lora_B`）、ComfyUI 布局 | 权重导出格式与显存工程的参考 |
| `Starnodes2024` | **独立**从推理实现反推训练（NAR-only，3000 步 / lr 1e-4 / rank 32 / cosine EMA 0.999） | 交叉印证主干结论，不引用任何社区配方 |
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

- **丢 score（`abc_dropout`）**：序列变成 `[EOD][text][ABC_START][ABC_END][MUSIC_START][semantic…][MUSIC_END]`（与 `cot="off"` 的 `token_prefixes` 完全一致）。
  - **社区一致取值 = 0.5**（ai-toolkit `abc_dropout: 0.5`、FL-YuE2 "Score dropout 50%"、Ruach "ABC dropout 0.5"）。这让同一个 adapter 同时支持"有规划"和"无规划"两种推理模式。
  - ⚠️ 注意：**丢 score ≠ 丢 semantic**。前者只去掉 ABC 段，semantic token 仍在，NAR 依然有语义条件。
- **丢 semantic**：序列里没有 semantic token，NAR 只能看文本。
- **codec dropout**（`nar_velocity` 的 `nar_cond_end > 0` 分支）：semantic token **仍然留在序列里**（AR 仍然学它），但 NAR 的注意力被限制在 `[:nar_cond_end]`（纯文本前缀）。这是"防过拟合"的正则化，和"丢 semantic"是两件事，两者都要实现。
  - `nar_cond_end` 的正确取值 = **semantic token 段的起始位置**（即 `len(prefix_text_and_abc) + 1`），也就是"文本前缀长度"。
  - 推理端 `CachedNAR.__init__:121` 用 `visible_length = min(nar_cond_end, ar_length)` 截断缓存，与 `nar_velocity` 的掩码分支等价。

### 2.4.1 社区实践补充：AR 分支的 KL 正则项

**三个相互独立的实现（ai-toolkit / FL-YuE2 / Ruach Studio）都默认加了一项论文里没有的损失**：

```
L_AR_total = CE(LoRA) + w_kl · KL( p_base(·|ctx) ‖ p_LoRA(·|ctx) )      w_kl = 0.2
```

- ai-toolkit 的配置键：`ar_kl_weight: 0.2`；Ruach 同样用 `ar_kl_weight 0.2`；FL-YuE2 写的是 `KL(base‖LoRA)` 权重 0.2。
- 配套做法：**AR 分支的学习率再乘 0.5**（Ruach 的 `ar_lr_multiplier: 0.5`；FL-YuE2 的 "AR lr multiplier 0.5"）。
- 作用：把 LoRA 往基座模型拉回去，防止小数据集把"token 语法"带偏（这与 §3.3 的 regularizer pack 是两道防线：一道防**数据分布**坍塌，一道防**参数漂移**）。
- 社区实测：Ruach Studio 的 trainer 与 ai-toolkit 的 loss 曲线**吻合到 0.015 以内**，说明这两者实现等价 → 可以互相印证。
- **对本方案的含义**：`L = 0.25·L_AR + L_FM` 只是论文给的全量训练起点。做 LoRA 微调时**几乎一定要加这一项**，否则极易过拟合。

### 2.4.2 社区实践补充：AR 与 NAR 的训练窗口不同

社区在这一点上**存在分歧**，需要我们自己判断：

| 实现 | AR 训练窗口 | NAR 训练窗口 | 理由 |
|---|---|---|---|
| ai-toolkit 默认 | 整曲 | `train_window_frames: 1500`（= 60 s） | NAR 是局部的声学渲染，不需要整曲上下文 |
| FL-YuE2 联合配方 | 整曲（full-song CE） | 1500 帧（可配 64–3000） | 同上；另外 acoustic window ≤ 512 帧（≈20.5 s） |
| Ruach Studio | 整曲 | 1500 帧 / chunk 512 | 同上 |
| akbargherbal（AI-Toolkit 完整 runbook） | `train_window_frames: 0`（= 整曲，AR 和 NAR 都整曲） | 整曲 | README 明说：**默认 60 秒裁剪让 AR 专家拿不到多段结构梯度** |

**结论**：
- **AR 用整曲**（跨段落的结构学习需要完整上下文）。
- **NAR 用 60 s 随机窗口**（省显存 + 与推理的 chunk 尺度匹配）。
- 这也**顺带解决**了我初稿担心的"长曲 chunk 切分不一致"问题：NAR 只在 ≤1500 帧的窗口上训练，永远不会见到推理时的 ~11.8k 帧 chunk 边界。
- 但要注意：NAR 窗口内的 `latent_pos_embed` 是**窗口局部序号**（与推理的 chunk 局部序号同构），这天然对齐。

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

### 3.1.1 官方模型里**没有**"音频→编号"这一步

这是最容易误解的地方，先把真实的数据流摊开：

```
                    ┌──── AR 分支（离散、自回归）────┐
  [Tags]/[Lyrics] → │  ABC token → semantic token    │ → "唱什么、怎么唱、什么结构"
                    └───────────────┬────────────────┘
                                    │  AR expert 算出的 K/V（nar.py:143）
                                    ▼
  噪声 ε [T,64] ────────────────→ NAR 分支（连续、flow matching）──→ latent z₀
                                                                    │
                                                             VAE decoder
                                                                    ▼
                                                                  波形
```

**两条独立的产出路径。** 音频**从来没有**被编号成 token；semantic token 是 AR 分支**从文本规划出来的**。

代码证据（`nar.py:151-167`，`CachedNAR.velocity`）：

```python
def velocity(self, state, raw_t):
    x = model.vae2llm(x_nar[None])            # state = flow 的中间态（噪声 → latent）
    x = x + model.time_embedder(shifted...)   # t
    x = x + self.pos_emb                      # 帧位置
    for layer, (ar_k, ar_v) in zip(model.model.layers, self.cache):
        q, k, v = layer.nar_self_attn.project_qkv(...)
        k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))    # ← 条件从这来
```

- **状态**是 `state`（噪声），走 `vae2llm → NAR expert → llm2vae` —— 标准的 flow matching
- **条件**是 `self.cache`，在 `_prefill`（`nar.py:132-149`）里对 `chunk.ar_tokens`（= 前缀 + semantic token + MUSIC_END）跑 **AR expert** 得到的 K/V

> ⚠️ **精确表述**：semantic token 的 embedding **不直接进 NAR**；进 NAR 的是 **AR expert 处理过后的 K/V**。NAR 读的是"AR 对这段语义序列的理解"，不是原始 token 向量。

#### semantic token 到底是什么？

**不是音频的编码，是一份"乐谱式的中间计划"**（类比 piano roll / MIDI 草稿）。

论文里那个 tokenizer 训练时用了 `lyric CTC + mel 重建 + chroma 重建` 三种监督 —— 说明它捕获的是**音素/歌词对齐 + 粗略频谱 + 音高**，即"语义"层：介于"文本"和"声学"之间。

这也解释了**为什么 AR 分支能生成它** —— 它是从文本"规划"出来的。整个 MoT 的分工：

| | 问题性质 | 对应架构 |
|---|---|---|
| 唱什么、怎么唱、曲式结构 | **离散组合**、长程依赖 | 自回归 LM（AR） |
| 声音长什么样 | **连续渲染** | flow matching（NAR） |
| semantic token | ← 两者之间的**接口** | |

### 3.1.2 "音频→编号"只存在于**训练数据准备阶段**

它是**离线标注工具**，唯一作用是给真实音频**打标签**：

| 分支 | 输入 | 训练目标 | 需要的"音频→X"映射 |
|---|---|---|---|
| **AR** | 文本 | semantic token（CE） | 需要 **semantic tokenizer**（未开源）← **唯一痛点** |
| **NAR** | 文本 + semantic token | VAE latent（flow MSE） | latent 用 **VAE encoder** ✓ **已开源** |

**"编码"其实有两个，别混**：

| encoder | 音频 → | 状态 |
|---|---|---|
| **VAE encoder**（`modeling_vae.py:490`） | 波形 → **连续 latent** `[T,64]` @25Hz | ✅ 已发布，**NAR 训练就靠它** |
| **semantic tokenizer**（MERT2+CVQ-VAE） | 波形 → **离散编号** `[T]` | ❌ 未发布，**只有 AR 训练需要** |

> **codec dropout 任务例外**：`nar_cond_end > 0` 时 NAR 只看文本前缀（`nar.py:121`）→ 纯文本条件，**完全可训、不需要任何 semantic token**。但那样 NAR 学不会"利用语义 token"，而推理时 NAR 总是能看到它们 → 分布不匹配。
> 所以真正需要 tokenizer 的只有 **AR 分支**，以及 **"NAR 看得到 semantic token"这个主任务**。

### 3.1.3 那"缺"的到底是什么

**semantic code 的编号本身是任意的。** 把官方 32768 个码整体做一次 permutation、同时 permutation 掉 `embed_tokens` 与 `lm_head` 的对应行，模型行为**完全不变**。

这说明：**含义不在"编号"里，而在「(音频, 编号)」这个配对里。** 所以：

```
embed_tokens 行：  编号 → 向量        ← 官方给了 ✅
「音频 → 编号」：  一个 encoder 函数   ← 官方没给 ❌
```

> ⚠️ **不要用"字典"来理解这件事** —— 官方**没有** id→文本 的对照表，也不需要。semantic token 就是 32768 个裸编号放在 `151853..184620`，含义完全靠 embedding 内化（`modeling_yue2.py:413`，`Embedding(184704, 2048)`）。**真正缺的是一个可学习的翻译器，不是一张查找表。**

### 3.1.4 推理端完全不需要它

推理流程：

```
[Tags]/[Lyrics] 文本
   │  ① Qwen3 tiktoken BPE（已开源，checkpoint 里有）
   ▼
文本 token 序列
   │  ② AR 模型自回归生成 ABC（文本 token，受 EOD 以下的词表约束）
   ▼
ABC_START ... ABC_END
   │  ③ AR 模型继续自回归生成 semantic token id ∈ [151853, 184620]
   │     ← sampling.py:31-35：phase=="semantic" 时只放开这一段词表
   ▼
semantic token 序列 ──AR expert K/V──→ NAR flow matching → latent → VAE decoder → 波形
```

**semantic token 在推理时是"被生成"的，不是"被编码"的。** 官方那套 MERT2+CVQ-VAE 只是当初**造训练标签**用的尺子，模型内化之后推理端再也不碰它。

三个"tokenizer"必须分清：

| | 输入 → 输出 | 推理时用？ | 开源？ | embedding 在 checkpoint 里？ |
|---|---|---|---|---|
| 文本 BPE（Qwen3 tiktoken） | 文本 → id `0..151642` | ✅ 用 | ✅ | ✅ |
| **VAE encoder** | 波形 → 连续 latent `[T,64]` | ✅ 用 | ✅ | — |
| **语义 tokenizer（MERT2+CVQ-VAE）** | 波形 → 离散 id `[T]` | ❌ **不用** | ❌ **没有** | — |
| AR 模型 `embed_tokens` / `lm_head` | id ↔ 向量 | ✅ 用 | ✅ | ✅ `Embedding(184704, 2048)` |

### 3.1.5 更正：社区 head 是**对齐官方口径**的（不是自己的码本）

初稿曾误以为"社区 head 训的是自己的码本，语义错位"。**这是错的**，核对 Mothersuperior README 后更正：

| 事实 | 证据 |
|---|---|
| head 输出的就是**官方的 32,768 个 YuE2 semantic code id** | README 原话："→ 32,768 YuE2 semantic codes" |
| 监督信号 = minted 语料里**官方模型产出的 codec 序列** | v5 head "retrained on the full 14,547-track minted corpus" |
| 准确率是**对着官方 semantic token 序列**算的帧级分类 | "Held-out token accuracy on minted tracks: top-1 18.9%, top-5 45.0%, top-1-or-neighbour 34.1%" |

**所以 id 空间完全一致；16–19% 是"认错具体哪一格"，不是"编号对不上"。** 差别很大：

- ❌ 错误理解：编码器用了另一套编号 → NAR LoRA 要去补偿错位
- ✅ 正确理解：**同一个坐标系下的带噪预测** → 相当于"噪声标签"，不是"乱码标签"

#### 社区怎么绕开"编号语义不可见"（最值得抄的一点）

`teacher_train.py` 的 **teacher 不是另一个 tokenizer，而是 NAR decoder 分支**：

```
MERT 特征 ─→ head 预测编号 ──straight-through 选择──→ 官方 decoder（可微，权重已发布）
                                                            ↓
                                              真实 latent 上的 flow loss
                                                            ↓
                                                     梯度直达 head
```

head 与 rank-32 decoder LoRA **联合训练 3000 步**，用 decoder 在真实 latent 上的 flow loss 当 teacher 信号；v8/v9 实验里明确了梯度路径："Gradients reach the decoder LoRA directly and the head through the straight-through token choice."

> **这是整个生态里最聪明的一个设计：**
> **不需要"知道"每个编号念什么，只需要有一个可微的判据，能训练出产生这些编号的过程。** decoder 权重官方已发布，flow loss 可微 → 这条路对我们同样成立。

### 3.2 后果

阻塞的精确表述是：**"我们缺一个把真实音频翻成官方编号的 encoder"**，而且只卡**一个方向**：

```
真实音频 ──[官方 encoder：MERT2+CVQ-VAE]──→ 官方口径 semantic token ──→ AR 的 CE 标签
                        ↑ 这把尺子没开源
```

但**模型自己就是官方口径的尺子** —— `lm_head` 就是官方的，它输出的 id 天生合规。这就是路线 A（mint）能零成本绕开阻塞的原因。

| 训练目标 | 是否受阻塞 | 推理端受影响吗 |
|---|---|---|
| AR loss | **被阻塞**。需要 `c`（语义 token）作为**标签**。自造 encoder = 复现 Stage 1–4，代价巨大（论文级工作量）。 | **不受影响** |
| FM loss | **部分被阻塞**。latent 用已发布的 VAE encoder 直接得到 ✓；但"NAR 看得到 semantic token"这个主任务需要 `c` 作为**条件**（`nar.py:121`，`nar_cond_end=0` 时 NAR 看到整个 AR 前缀含 semantic 段）。纯文本条件的 codec-dropout 任务则不需要。 | **不受影响** |

> **为什么社区主要发布 NAR LoRA 而不是 AR LoRA**：AR 把 semantic token 当**标签**（吃噪声，重）；NAR 把它当**条件**（吃噪声，轻），而且论文的 **codec dropout** 本来就是为这个设计的。**AR 在噪声标签上不稳，NAR 在噪声条件上还行。**
>
> 这也解释了为什么社区把 head 和对应的 NAR LoRA **配套发布**：两者在**同一官方口径**下训练，配套使用最稳（§3.3 路线 B）。
>
> **对我们的直接推论**：社区 head 可以直接喂给官方 embedding（口径一致），所以**路线 B 的 AR 训练是可行的** —— 它是"带噪标签下的 CE"，不是"乱码标签"。想训自己的 head，就复用 `teacher_train.py` 的思路：**官方 decoder 就是现成的 teacher**。

### 3.2.1 路线 A / B 的真正分工（互补，不是二选一）

| | 标签从哪来 | 学到的东西 | 拿不到的东西 |
|---|---|---|---|
| **路线 A（mint）** | 官方模型**自己生成**的 semantic token | ✅ AR 标签**完全正确**（官方口径）→ "在你的风格里写出一份好乐谱"<br>✅ NAR 学会按这个风格渲染 | ❌ **不携带真实录音的音色** —— 那是模型想象出来的 |
| **路线 B（社区 head + 真实音频）** | 社区 head 从真实音频预测的官方格式编号（带噪） | ✅ NAR 的 latent = **真实录音**的 VAE latent → **真正学到新音色/歌手**（这才是 B 的核心价值）<br>⚠️ AR 标签带噪（top-1 18.9%） | ⚠️ AR 监督噪声大 |

> **一句话**：A 负责"**乐谱规划 + 风格**"，B 负责"**真实音色**"。两条都要用。

### 3.3 三条数据路线

| 路线 | 做法 | 语义 token 来源 | 对齐质量 | 成本 | 适用 |
|---|---|---|---|---|---|
| **A. 自产（mint）** | 用已发布模型跑 `plan → generate_semantic → synthesize → decode`，落盘 `{style, lyrics, abc, semantic_tokens, latent, audio}` | **模型自己产的，天然 100% 对齐** | ⭐⭐⭐⭐⭐ | 每首 2–5 分钟 GPU 时间（6 卡并行，500 首 ≈ 半天） | **主力路线**。AR + NAR 都能训 |
| **B. 社区 head** | 用 `Mothersuperior/...-realaudio-tokenizer-v9` 把**真实音频** token 化（MERT-v2-FullSong layer-20 → 32,768 码） | 社区 head，**输出的就是官方口径的 semantic code id**（见 §3.1.5 更正）。**v5 head 在自产语料上 top-1 18.9% / top-5 45.0% / top-1-or-neighbour 34.1%**；v4 head 在 YuE2 自己的歌上是 16.1% | ⭐⭐⭐⭐（**id 空间对齐，只是带噪标签** —— 不是乱码。可以直接喂官方 embedding） | 低（一次前向） | **真实音频适配**（音色/歌手 LoRA）。**B 的核心价值是"真实音色"**（NAR 的 latent 来自真实录音） |
| **C. 自训 tokenizer** | 复现 Stage 1–4（Conformer + CVQ-VAE + 在线聚类码本） | 自己训 | ⭐⭐⭐⭐⭐（上限最高） | **极高**（论文级） | 除非要做"从零预训练"，否则**不建议** |

### 3.4 推荐组合

```
主路线 A（自产语料，训 AR + NAR）
   └── 语料：自产 500–2000 首（多风格/多语言/多结构）
   └── AR 标签 = 官方模型自己生成的 semantic token（零成本、100% 对齐）

增强路线 B（真实音频适配 → 学新音色）
   └── 社区 head token 化真实音频 → 训 NAR LoRA（配合社区 v9 NAR LoRA 初始化）
   └── ⚠️ 这是 B 的核心价值：NAR 的 latent 来自**真实录音**，模型才真能学到那个音色
   └──    （A 训不出这个 —— 它的音频是模型想象的）

两个混合比例，别搞混：
   ① 新语料  vs  minted regularizer pack  =  50/50   ← 社区硬规则，防 token 语法崩塌
   ② 路线 A  vs  路线 B                 =  【本项目自定】建议 70/30
                                                  （AR 阶段偏 A 保证标签干净；
                                                   NAR 阶段偏 B 保证音色真实）

暂不做 C（自训 tokenizer）
```

> **为什么 A 是主力**：AR 阶段（学语义 token 的"语法"）对 token 精度极其敏感，噪声 token 会污染整个 LM 目标；自产语料的 token 是**模型自己的输出**，teacher forcing 下是完美的标签，能稳定降低 CE。而 NAR 阶段是连续回归目标，对输入 token 的噪声有一定容忍度（社区 v4/v5/v6 的实验正是这么做的）。
>
> **但 B 不能省**：路线 A 学的是"如何在你的风格里写乐谱"，路线 B 才是"**这个歌手的声音**"。**只有 B 能把真实音色带进模型。**
>
> 另外社区经验（Mothersuperior README）值得抄：**AR LoRA 训练步数不要超过 1500**，再往下会死记硬背训练曲目的 token 序列；并且要混入 ≥50% 的"锚定语料"（= regularizer pack）防止小数据集导致 token 语法崩塌。

### 3.5 社区现成资产清单（能省多少事）

> 这张表是本次调研最有价值的产出：**大量原本要自己造的零件，社区已经开源了**，直接下载即可，不必重造。

| 资产 | 来源 | 内容 | 对本项目的价值 |
|---|---|---|---|
| **minted 语料** | `Mothersuperior/...-minted-corpus` | 4,732 首自产歌，355 个 genre，35% 纯器乐。每首一个目录：`audio.flac` / `semantic.npy`(int32, 0..32767) / `latent.npy`(float32 `[T,64]`) / `score.abc` / `abc_tokens.npy` / `prefix.npy` / `plan.json` / `request.json` / `item.json` | ⭐⭐⭐⭐⭐ **直接就是路线 A 的成品**。省掉"跑一遍 mint"的 GPU 时间（每首 2–5 分钟） |
| **正则包 regularizer pack** | 同上，`minted_regularizer_pack.pt`（~60 MB） | 字段 `{name, src, style, lyrics, codec}` | ⭐⭐⭐⭐⭐ **防崩塌的关键**，见 §5.5。**与新语料 50/50 混合** |
| **held-out 约定** | 同上 | `src == "minted_val"` 的样本是 **5% PID 哈希留出**，其 loss 必须保持平坦（不能上升） | ⭐⭐⭐⭐ 直接可用作验证集，**省掉自建 val split 的坑** |
| **语义 tokenizer head** | `Mothersuperior/...-realaudio-tokenizer-v4/v5/v8/v9` | MERT-v2-FullSong(layer-20) → **32,768 个官方口径的 YuE2 semantic code**（id 空间与官方对齐，见 §3.1.1）；v5：top-1 **18.9%** / top-5 **45.0%** / top-1-or-neighbour **34.1%**（对官方 token 序列），AdamW lr 5e-4，30k 步 cosine；v4：YuE2 原曲上 top-1 **16.1%** | ⭐⭐⭐⭐ 路线 B 的工具。v8/v9 与对应 NAR LoRA 配套 |
| **NAR LoRA（社区）** | 同上，v4/v5/v8/v9 | NAR 分支 LoRA + `vae2llm`/`llm2vae` 全量替换 | ⭐⭐⭐⭐ **作为自训 NAR LoRA 的初始化**，比随机初始化收敛快得多 |
| **MERT-v2-FullSong** | HF | 社区 head 的上游特征提取器 | ⭐⭐⭐ 若自训 tokenizer（路线 C）则必需 |
| **int8 convrot8 单文件权重** | `Comfy-Org/YuE2` | 量化后的整模型单文件 | ⭐⭐⭐⭐ **低显存起手**：LoRA 时 base 权重只有几 GB，20 GB 卡直接放得下 |
| **NF4 缓存权重** | `AcademiaSD/YuE2-3B-NF4-for-LoRA-Training` | NF4 量化 + 原生 key 命名 | ⭐⭐⭐ 备选；7.3 GB |
| **完整 LoRA runbook** | `akbargherbal/maqamrock-yue2-lora-finetuning` | 逐行 YAML + 命令 + loss key 说明 | ⭐⭐⭐⭐ **照着抄的配置模板**（含 `train_window_frames: 0` 这个关键改动） |
| **多模态训练脚本** | `Starnodes2024/...` | 从**推理实现反推**的训练代码（NAR-only），3000 步 / lr 1e-4 / rank 32 / cosine EMA 0.999 / clip 10 s / 24 GB | ⭐⭐⭐ 反推训练的独立第三方验证，可对照 |
| **深度生长权重** | `goldhub/YuE2-RS-FTW-4.6B` | 28 层 → 38 层（4.6B），新层=邻层副本 + 输出投影置零 | ⭐⭐ 与全参训练无关，但**是 38 层推理栈的现成参照**，做长上下文扩展时有用 |

**一句话结论**：**语料、tokenizer、NAR LoRA 初始化、正则包、量化权重、配置模板，六个最贵的零件社区全都给了。** 我们真正要写的只有：**联合训练的训练器 + 语义 tokenizer（可选）+ 评测闭环**。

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
# ---- AR：带 ignore_index 的分段 CE ----
loss_ar = F.cross_entropy(
    shift_logits.view(-1, V), shift_labels.view(-1),
    ignore_index=-100, reduction='mean')   # reduction='mean' 只对非忽略项求平均

# ---- AR：KL 正则项（社区实践，ai-toolkit `ar_kl_weight: 0.2`）----
# 冻结的 base 模型与 LoRA 模型在同一上下文下输出的 KL
loss_kl = F.kl_div(
    F.log_softmax(base_logits, -1),
    F.log_softmax(lora_logits, -1),
    log_target=True, reduction='batchmean')          # ≈ KL(p_base ‖ p_lora)
loss_ar_total = loss_ar + args.w_kl * loss_kl        # w_kl = 0.2

# ---- FM：帧级 masked MSE ----
loss_fm = ((v_pred - (eps - z0))**2).mean(-1)      # [B, T]
loss_fm = (loss_fm * frame_valid).sum() / frame_valid.sum().clamp(min=1)

# ---- 组合 ----
loss = args.w_ar * loss_ar_total + args.w_fm * loss_fm    # 论文：0.25 / 1.0
```

**`w_ar = 0.25`** 来自论文。要注意：AR 的 CE 量级 ≈ 2–4 nats，FM 的 MSE 量级 ≈ 1（latent 已归一化）。0.25 是论文在**全量训练**下的取值；做 LoRA 微调时通常需要重新标定（建议先跑 100 step 看两个 loss 的曲线，必要时把 `w_ar` 调到 0.1–1.0）。

> ⚠️ **KL 项的代价**：需要**同时跑 base 模型和 LoRA 模型**（或对同一份权重跑两次，一次挂 LoRA 一次不挂）。显存直接 ×2。社区实现（ai-toolkit）的做法是**预先算好 base logits 并缓存**（对固定数据集），或在 base 分支上开 `no_grad` 只前向不反传——但 `no_grad` 下仍要保留前向显存。
>
> 折中方案：**只在 AR 分支加 KL，且只在 AR LoRA 训练时启用**；NAR-only 训练不需要 KL（社区的 NAR LoRA 配方里没有这一项）。

#### 5.3.1 可选：音频域 loss（audio-domain loss）

Mothersuperior 的 **v6–v9 配方**在 latent-space loss 之外加了一层**音频域监督**：

```
训练时：
  1. 在 flow time t ≤ AUX_TMAX(=0.4) 处取当前预测的 clean latent 估计 ẑ₀
  2. 用**冻结且可微**的 VAE decoder 把 ẑ₀ 解码成波形
  3. 与原始波形比较：log-mel L1 + multi-res STFT（512/1024/2048）+ stereo width
  4. 加权 AUX_W ∈ {0.3, 1.0, 2.0, 4.0}
```

社区的关键实验结论（本项目必须知道，否则会走弯路）：

| 观察 | 数据 |
|---|---|
| **latent loss 几乎不动** | 整个 `AUX_W` 扫描中 latent loss 只从 **1.159 → 0.981**（波动 0.003 量级） |
| **但音频几乎没改善** | 主观音频没有变好 |
| **LTAS 能预测听感** | **LTAS 距离（long-term average spectrum）能区分"听起来更好"的 checkpoint** |
| **mel L1 不能** | mel L1 与听感**不同步**——mel L1 更好的版本听起来不一定更好 |

**结论（对本项目的直接指导）**：

1. **latent loss 是很弱的代理指标**。§5.8 的评测表里 `L_FM` 只能当"没有崩"的哨兵，**不能当"变好了"的证据**。
2. **想真正提升音质，得走音频域 loss**（代价：训练时要跑 VAE decoder，比纯 latent 回归重得多）。
3. **评测的北极星指标应该是 LTAS + 盲听**，mel L1 只当次要参考。

> 本项目建议：**v1 不做音频域 loss**（先把训练器跑通），但**评测里必须实现 LTAS**，否则无法判断 checkpoint 好坏。音频域 loss 作为 v2 的可选增强。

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

#### 真实音频路线的四步预处理（社区流水线，值得直接抄）

Mothersuperior 的 `scripts/` 把真实音频适配拆成了**四个严格有序**的脚本，顺序不能乱：

```
prep_real.py   → 用 MERT-v2-FullSong 提特征 + VAE encoder 提 latent + 造 text prefix
                  落盘：semantic 特征、latent.npy、prefix.npy
cursor_prep.py → Demucs 分轨（vocals / instrumental）+ MMS 强制对齐
                  落盘：lyric cursor（每个语义帧对应到歌词的哪个字）
ar_prep.py     → 把 score.abc / abc_tokens.npy / semantic token / prefix 打包成训练样本
                  ⚠️ 这一步同时把 50% 的 minted regularizer pack 合进来
ar_lora_cursor.py → 训练（AR 分支，带 cursor 辅助目标）
```

**第 4 步的 cursor 是什么**：community head 的语义 token 只有 ~18.9% top-1，**纯 token 级的 AR 监督非常噪**。加了 lyric cursor 之后，模型额外学一个"当前这一帧该唱哪个字"的辅助目标——这个目标的监督来自**强制对齐的真实歌词**，比噪声语义 token 干净得多，等于给 AR 分支补了一条高质量的旁路监督。

> **我们的取舍**：v1 先不做 cursor（需要 Demucs + MMS 两个额外依赖，且要重写 head 的 token 化流程）。但**如果 AR LoRA 的 loss 降不下去或者生成出来的词对不上歌词**，这就是第一个该加的东西。

#### 正则包（regularizer pack）：防止"只会唱自己"

社区实测结论：**用小数据集（几十首）训 AR LoRA，token 语法会崩塌**。解法不是加正则项，而是**混数据**：

```
训练 batch 的组成：
  50%  新语料（本次要适配的目标：歌手/风格/音色）
  50%  minted regularizer pack（社区的 ~4,700 首自产歌，只用来"锚定"语法）
```

- pack 本身是一个 ~60 MB 的 `.pt`，字段 `{name, src, style, lyrics, codec}`。
- `src == "minted_val"` 的样本是 **5% PID 哈希留出**，作为验证集——**它的 loss 必须保持平坦**，如果开始上升说明模型开始过拟合新语料了。
- **50/50 是社区给的推荐值**，不是随意的。

#### 音频质量红线

**只用无损音频（FLAC / 320kbps 以上）。** 社区 4.6B 深度生长那次训练，把一个持续的**高频"面纱"（veil）** 追溯到了 MP3 来源的数据——**压缩伪影会被模型学进去**，而且后期极难去除。这条对本项目尤其重要，因为路线 A 的自产音频本身就是模型生成的（干净），路线 B 的真实音频则必须过滤。

#### Dataset / packing

- 论文说"整曲打包，不跨样本切分"（context = 24,576）。
- 但本项目里 AR 段和 NAR 段是**同一个序列**（S = A + T + 2）。一首歌 3 分钟 → T = 4500 帧，AR 段 ~1500 token，S ≈ 6000。
- **AR 用整曲，NAR 用 60 s 窗口**（详见 §2.4.2 的分歧表）——两者可以在同一个 sample 上用不同的裁剪实现，不必拆成两个 dataset。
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

#### 三组学习率（社区配方，别用同一个 lr）

这是 FL-YuE2 联合配方（`ai_toolkit_joint_v1`）和 Ruach 都采用的划分，**必须分开设**：

| 参数组 | lr | 说明 |
|---|---|---|
| **AR LoRA** | `1e-4 × ar_lr_multiplier(0.5)` = **5e-5** | AR 分支 lr 要**比通用 lr 低一半**（`ar_lr_multiplier: 0.5`）。社区解释：AR 分支加 KL 正则后不需要太大 lr |
| **NAR LoRA** | **5e-5** | 比 AR 更保守——NAR 是回归任务，步子大容易让音色"过冲" |
| **音频投影层**（`vae2llm` / `llm2vae`） | **2e-5** | 这两个是**全量替换**不是 LoRA delta，lr 要比 LoRA 更低，否则会破坏 base 模型的 latent 空间对齐 |

外加：通用 `lr: 1e-4`、`weight_decay: 1e-4`（Ruach/FL-YuE2 都用 1e-4，不是常见的 0.01）、`grad_clip: 1.0`。

#### rank 怎么选（社区经验）

| rank | 适用 | 上限 |
|---|---|---|
| 16 | 20–50 首的小数据集 | — |
| **32** | 风格集（**默认推荐**） | — |
| 64 | 多歌手、需要更强音色 | **128 是上限** |

补充警告（goldhub 讨论）：**3B 的 LoRA 迁移到 4.6B 权重上会失效**（"3B LoRAs don't transfer"），因为深度生长改变了层结构——**换 base 权重必须重训 LoRA**。

#### EMA

社区两种做法：Ruach 默认**关闭**，可选 `0.999`；Starnodes2024 用 `cosine EMA 0.999`。**建议 v1 开 0.999**——EMA 权重在 LoRA 微调场景几乎总是比裸权重更稳，尤其是要靠"试听选 checkpoint"的时候。

#### base 权重：优先用量化版

LoRA 微调时 base 权重是**冻结的**，所以可以量化：

| 来源 | 量化 | 体积 | 备注 |
|---|---|---|---|
| `m-a-p/YuE2-3B` | BF16 | 7.3 GB | 原始权重 |
| **`Comfy-Org/YuE2`** | **int8 convrot8** | ~3.7 GB | **单文件，加载最快**。社区 ai-toolkit 就是用这个当 base |
| `AcademiaSD/YuE2-3B-NF4-for-LoRA-Training` | NF4 | 7.3 GB | 原生 key 命名，便于导出 |

本项目磁盘只剩 26 GB（§7 风险 3），**base 权重用 int8 convrot8 单文件能省下约 3.6 GB**，而且推理验证时也能直接用同一份权重做对照。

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

| 指标 | 定义 | 权重 | 用途 |
|---|---|---|---|
| **LTAS 距离** | long-term average spectrum 距离，生成音频 vs 目标音频 | **🥇 主指标** | 社区实测**唯一与听感同步**的客观指标 |
| `L_AR`（teacher-forced） | 在 held-out 上算分段 CE | 🥈 | AR 是否在学；**必须和验证集保持不变的任务混合** |
| 语义 token top-1 / top-5 | teacher forcing 下 `argmax` 命中率 | 🥈 | 直观的 AR 质量（社区 head 本身 top-1 只有 ~19%，所以绝对值意义有限，看**相对提升**） |
| 语义 token PPL | 按序列算困惑度 | 🥉 | 与社区 AR LoRA 可比 |
| `L_FM` | held-out flow loss | 🥉 | **只能当"没崩"的哨兵**（§5.3.1：latent loss 与听感不同步） |
| velocity cosine | `cos(v_pred, v*)` | 🥉 | NAR 与推理一致性的代理 |
| mel L1 | log-mel L1 | 🥉 | **次要参考**，社区实测与听感不同步 |
| stereo correlation | 左右声道相关性 | 🥉 | 单调性/立体声塌陷检查 |
| 采样级 | 用固定 seed 生成 N 首，盲听/打分 | **🥇 最终判据** | 选 checkpoint 的唯一依据 |

> 评测的**关键纪律**：验证集的**任务混合比例固定**，且**不参与 dropout**。否则 loss 曲线不可比。
>
> **第二条纪律**：**不要用 loss 选 checkpoint**。社区的 `ladder.sh` 脚本的做法是——**每个 checkpoint 用同一个固定 prompt 渲染一遍，然后靠耳朵选**。Mothersuperior 的 v6–v9 对比里，最终被听评选中的是 **latent loss 几乎不变**的那一版。

#### 推理时的 strength 也有讲究

训练产物最终要通过推理端的 "sound / music strength" 滑杆使用，**这个值不是随便设的**：

| 参数 | 推荐范围 | 原因 |
|---|---|---|
| sound strength | **≤ 0.75** | 超过会"把开头唱爆"，并且把歌词"压平" |
| music strength | **0.4 – 0.6** | >0.45 会破坏曲式结构（"music half breaks plans above ~0.45"） |
| Direct 模式 | score strength = 0 | Direct 模式下乐谱不该介入 |

做 A/B 试听时，**strength 也要固定**，否则你听到的差异可能来自滑杆而不是模型。

---

## 6. 训练配置（草案）

### 6.1 推荐起点（LoRA, L1）

> 下表是**社区三个来源交叉验证后**的取值（ai-toolkit PR #1042 / FL-YuE2 `ai_toolkit_joint_v1` / Ruach Studio）。凡是社区有实测值的，一律以社区为准；社区没有的，标 `【本项目自定】`。

```yaml
# configs/stage_nar_lora.yaml（先训 NAR，因为它最不需要"好"的语义 token）
model:
  path: Comfy-Org/YuE2              # int8 convrot8 单文件，省 3.6GB 磁盘
  dtype: bfloat16
  gradient_checkpointing: true      # 自己实现，见 §5.6
  attn_impl: sdpa
data:
  manifest: data/minted/train.jsonl
  val_manifest: data/minted/val.jsonl     # src == "minted_val"（5% PID 哈希留出）
  regularizer_pack: data/minted_regularizer_pack.pt
  regularizer_ratio: 0.5            # 50/50 混合，防 token 语法崩塌
  max_song_seconds: 240
  packing: none
  ar_window: whole_song             # AR 用整曲（§2.4.2）
  nar_window_frames: 1500           # NAR 用 60s 窗口（1500 帧 = 25Hz × 60s）
  drop_score_p: 0.5                 # abc_dropout = 0.5（三方一致）
  drop_semantic_p: 0.0              # NAR 阶段语义 token 是**条件**，不要丢
  codec_dropout_p: 0.10
  drop_text_p: 0.05
  drop_lyrics_p: 0.05
  require_lossless_audio: true      # 只收 FLAC / 320kbps+（§5.5 红线）
loss:
  w_ar: 0.25
  w_fm: 1.0
  ar_segments: [abc, abc_end, semantic, music_end]
  ar_kl_weight: 0.2                 # KL(p_base‖p_LoRA) 正则，AR 训练时启用
optim:
  name: adamw8bit
  lr: 1e-4
  betas: [0.9, 0.99]
  weight_decay: 1e-4                # 社区值，不是 0.01
  warmup_ratio: 0.03
  lr_schedule: cosine
  grad_clip: 1.0
  ema: 0.999
  # 分组 lr（§5.6）
  group_lrs:
    ar_lora: 5e-5                   # 1e-4 × ar_lr_multiplier(0.5)
    nar_lora: 5e-5
    audio_proj: 2e-5                # vae2llm / llm2vae
lora:
  branch: nar                    # nar | ar | both
  r: 32
  alpha: 32
  dropout: 0.05
  targets: [nar_self_attn.{q,k,v,o}_proj, nar_mlp.{gate,up,down}_proj]
  full_replace: [vae2llm, llm2vae]
flow:
  noise_scheduler: flowmatch
  timestep_type: sigmoid            # 模型内部做 sigmoid + timestep_shift
runtime:
  micro_batch: 1
  grad_accum: 8
  max_steps: 1500               # ⚠️ 社区经验：AR LoRA 不要超过 ~1500 步
  seed: 1234
  save_every: 200
  log_every: 10
  sample_every: 250             # 每 250 步存一个"试听用"checkpoint
```

#### 配置差异说明（相对初稿）

| 项 | 初稿 | 修订后 | 来源 |
|---|---|---|---|
| `drop_score_p` | 0.25 | **0.5** | ai-toolkit / FL-YuE2 / Ruach 三方一致 |
| KL 正则 | 无 | **`ar_kl_weight: 0.2`** | ai-toolkit + Ruach |
| AR lr | 1e-4 | **5e-5**（×0.5） | `ar_lr_multiplier` |
| NAR lr | 1e-4 | **5e-5** | FL-YuE2 联合配方 |
| 音频投影 lr | 1e-4 | **2e-5** | FL-YuE2 联合配方 |
| `weight_decay` | 0.01 | **1e-4** | 社区通用 |
| NAR 训练窗口 | 隐含整曲 | **1500 帧（60s）** | ai-toolkit / FL-YuE2 / Ruach |
| AR 训练窗口 | 整曲 | **整曲**（明确） | §2.4.2 |
| 正则包混合 | 无 | **50/50** | Mothersuperior |
| 优化器 | adamw | **adamw8bit** | ai-toolkit |
| EMA | 无 | **0.999** | Starnodes2024 |
| base 权重 | `m-a-p/YuE2-3B` | **`Comfy-Org/YuE2`（int8）** | 磁盘只剩 26GB |

### 6.2 时间分布采样

论文没给。工程建议：

```
t ~ Beta(a, b) 或 U(0,1) 起步
推荐：先 U(0,1) 跑通；若 v_θ 在 t→0 附近明显欠拟合，再换 logit-normal
```

### 6.3 里程碑

| 里程碑 | 交付物 | 验收标准 |
|---|---|---|
| **M0 环境与数据准备** | ① 磁盘清理（腾出 ≥100 GB）② 拉 `Comfy-Org/YuE2` int8 权重 ③ 跑通现有推理（`examples/generate.py`）④ 建 `training/` 骨架 ⑤ 下载 §3.5 的社区资产（minted 语料 + 正则包 + tokenizer head） | 能生成一首完整歌曲；模型 sha256 校验通过；**语料/正则包落盘且帧数一致性 100%** |
| **M1 前向对齐** | `training/src/yue2_train/model/{masks,joint_forward}.py` | `tests/test_joint_forward.py`：B=1 时新实现与 `YuE2ForCausalLM.nar_velocity` 数值等价（atol 1e-5）；掩码 4 条规则单测通过 |
| **M2 损失与单步训练** | `losses.py` + 单卡训练循环 | 反向传播后 loss 下降；显存占用符合预期；能存/读 checkpoint |
| **M3 数据管线** | `mint_corpus.py` + `build_latents.py` + `dataset.py` + **50/50 正则包混合器** | 产出 ≥100 首自产语料；帧数一致性 100% 通过；正则包混合比例实测为 50/50 |
| **M4 LoRA 训练（单机/多卡）** | `lora.py` + `trainer.py`（含分组 lr、EMA、KL 正则） | 6 卡 DDP 跑通；held-out `L_FM`/`L_AR` 下降；`minted_val` loss 保持平坦（不上升） |
| **M5 评测与推理闭环** | `evaluate.py`（**LTAS** 为主指标）+ checkpoint 导出 + **试听脚本**（`ladder.sh` 风格） | 用训好的 LoRA 走 `YuE2Pipeline` 生成音频；**能对每个 checkpoint 用固定 prompt + 固定 strength 渲染一遍**，供人工选点 |
| **M6 优化（可选）** | `split_layer.py`（拆分 MoT + flash） | 与 M1 实现数值等价；吞吐提升 ≥ 1.5× |
| **M7 全参 FSDP2（可选）** | FSDP2 trainer | 6 卡跑通；显存不 OOM |
| **M8 音频域 loss（可选）** | `aux_loss.py`（VAE decoder 可微 + multi-res STFT） | AUX_W 扫描；**LTAS 距离随训练下降**（这是唯一能证明"变好"的客观信号） |

---

## 7. 关键风险与对策

| # | 风险 | 影响 | 对策 |
|---|---|---|---|
| 1 | **语义 tokenizer 未开源** | 真实音频 → 官方口径 semantic token 的 encoder 缺失 | 走路线 A（自产，零成本）；或路线 B（社区 head，id 空间对齐，只是带噪）。**推理端不受影响**（§3.1.1） |
| 2 | **社区 head top-1 仅 ~18.9%** | 真实音频上的 AR 监督噪声大（**但 id 空间与官方对齐 → 是"噪声标签"而非"乱码标签"**） | 主用路线 A；路线 B 可直接用于 AR，但**必须配套社区 NAR LoRA 初始化**并用 50/50 正则包稀释噪声 |
| 3 | **磁盘只剩 26 GB** | 语料/音频/latent/checkpoint 全部放不下 | ① 只存 latent（float32 [T,64]，3 分钟曲 ≈ 4500×64×4 = 1.15MB）+ semantic（int32，18KB），**不存音频**；② latent 存 float16 减半；③ 自产语料的音频是模型生成的，可随时重跑；④ 清理 `/` 上的其他大文件。**强烈建议先做磁盘清理** |
| 4 | **HF 的 `gradient_checkpointing_enable()` 可能无效** | OOM | 在 `training/` 里自己包装 `DecoderLayer`，`use_reentrant=False` |
| 5 | **`DecoderLayer` 的 MoT 分支算力浪费 2×** | 训练慢 | §5.2.2 拆分实现 |
| 6 | **全行被 mask → softmax NaN** | 训练崩 | 拆分实现 + 对 padding 行做零化处理 + 加 `torch.isfinite` 断言 |
| 7 | **长曲 chunk 切分不一致** | 推理质量掉 | 训练样本按 `protocol.chunk_ranges` 同规则切 |
| 8 | **AR LoRA 过拟合**（社区踩过：>1500 步开始背曲） | 生成结果僵硬 | 早停 + 混入 ≥50% 锚定语料 + 固定 seed 抽样试听 |
| 9 | **许可** | 商业使用违法 | YuE2 权重是 **CC BY-NC 4.0**，衍生权重同样非商用。训练数据（尤其是真实音频）需自行确认授权 |
| 10 | **消费卡互联慢** | 多卡扩展效率低 | 6 卡 DDP 梯度同步走 PCIe；LoRA 梯度量小，影响有限；避免超大 batch 的通信瓶颈 |
| 11 | **`model.safetensors` 需要联网下载**（约 7.3GB） | 无法开始 | `huggingface-cli download m-a-p/YuE2-3B --local-dir ...`；注意磁盘 |
| 12 | **latent loss 是弱代理指标** ⚠️ | loss 降了但**听起来没变好**，白训 | 社区实测：整个 `AUX_W` 扫描里 latent loss 只从 1.159 → 0.981，而音频几乎没改善。**评测必须以 LTAS + 盲听为准**（§5.8），不要用 `L_FM` 选 checkpoint |
| 13 | **mel L1 与听感不同步** ⚠️ | 用 mel L1 选出的模型听起来更差 | 社区实测只有 **LTAS** 能预测听感。mel L1 只当次要参考 |
| 14 | **MP3 压缩伪影被学进去** ⚠️ | 生成结果带持续"高频面纱"，**后期极难去除** | 社区 4.6B 训练就踩了这个坑（追溯到 MP3 来源数据）。**只收 FLAC / 320kbps+**（§5.5 红线），在 manifest 层面过滤 |
| 15 | **小数据集导致 token 语法崩塌** | 模型只会在训练曲上"背书" | **混入 50% 正则包**（§5.5）；监控 `minted_val`（5% 留出）的 loss 是否**上升** |
| 16 | **AR 分支几百步就 memorization** | 生成结果僵硬、复读 | ai-toolkit 明确警告 AR 能在**几百步内**记住小数据集。**AR 训练步数上限 1500**，且必须靠试听选 checkpoint |
| 17 | **推理 strength 用过头** | 开头"唱爆"、歌词被压平、曲式崩坏 | sound ≤ 0.75，music 0.4–0.6（§5.8）。A/B 试听时 strength 也要固定 |
| 18 | **LoRA 跨 base 权重不通用** | 换 base 后 LoRA 失效 | 3B 的 LoRA 迁移到 4.6B 权重上会失效（层结构变了）。**换 base 必须重训** |
| 19 | **KL 正则让显存 ×2** | OOM | 只在 AR 分支训练时启用 KL；base 分支用 `no_grad` 或缓存 base logits；NAR-only 训练直接关掉 |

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

#### 官方 / 一手
- YuE2 技术报告：https://arxiv.org/abs/2609.33757 （训练目标、损失权重 0.25、任务混合、tokenizer curriculum、参数量、context 长度、346,000 小时语料）
- 官方仓库（推理侧）：https://github.com/multimodal-art-projection/YuE
- YuE v1 的 LoRA 微调栈（git 历史 `upstream/YuE-v1:finetune/`）：https://github.com/multimodal-art-projection/YuE/tree/YuE-v1
- 官方权重 `m-a-p/YuE2-3B`（代码 Apache-2.0 / 权重 CC BY-NC-4.0）

#### 社区训练实现（详见 §9 生态脉络）
- **Mothersuperior**（作者 Kytra / sin_ceriously）——**训练方法的真正源头**：
  - tokenizer head + NAR LoRA + minted 语料：https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4
  - 训练脚本（`joint.py` / `joint_v6.py` / `ar_lora*.py` / `prep_real.py` / `cursor_prep.py` / `ar_prep.py` / `teacher_train.py` / `train_v2.py` / `ladder.sh` / `build_reg_pack.py`）：同上仓库的 `scripts/` 目录
  - `joint_v6_README.md` 记录了原始研究脚本的恢复过程（2026-09-19）与 `AUX_W` 扫描
- **ostris/ai-toolkit PR #1042**（jaretburkett 提出，2026-09-14 合并，12 commits，merge commit `d673cc5`）——**最工程化的通用落点**：
  - https://github.com/ostris/ai-toolkit/pull/1042
  - 官方模型文档：https://ostris.com/docs/ai-toolkit/models/yue2
- **ComfyUI-FL-YuE2**（Machinedelusion）——**配方最接近联合训练**：
  - https://github.com/Machinedelusion/ComfyUI-FL-YuE2
  - 训练文档 `docs/TRAINING.md`（`ai_toolkit_joint_v1` 配方 + benchmark）
  - 上游 pin 在官方 commit `92a73cc7652fcc1f937855e4b765e0a0edd7ff2e`
- **Ruach Studio**（leeQzz）——**规模最大最成熟**（109,250 首 / 6,650 小时首波微调；3×3090 实测 21.1 GB / 3.7 s/step）：
  - https://github.com/leeQzz/Ruach-Studio
  - 配方文档：https://rentry.co/5ktfmc49（Modal L40S ≈ $1.30 / 100 epoch × 15 首 @ rank 64 ≈ 110 min）
- **ComfyUI-YuE2-Trainer**（Akash）：https://github.com/akashsuresh/ComfyUI-YuE2-Trainer
- **Starnodes2024** —— 从推理实现反推训练（3000 步 / lr 1e-4 / rank 32 / cosine EMA 0.999）：https://huggingface.co/Starnodes2024
- **akbargherbal** —— 完整 ai-toolkit runbook（`train_window_frames: 0` 的关键改动 + loss key 说明）：https://huggingface.co/akbargherbal/maqamrock-yue2-lora-finetuning
- **AcademiaSD LoRAlab** —— NF4 缓存权重 / 原生 key 导出：https://huggingface.co/AcademiaSD/YuE2-3B-NF4-for-LoRA-Training
- **goldhub / YuE2-RS-FTW-4.6B** —— 深度生长（28→38 层）：https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B
- **Comfy-Org/YuE2** —— int8 convrot8 单文件权重（低显存起手）
- **MERT-v2-FullSong** —— 社区 head 的上游特征提取器

#### 生态周边（了解即可）
- transformers PR #50115 "[Yue2] Main model addition"（Eric Bezzam）
- ComfyUI 原生 YuE2 支持（Machinedelusion）；MLX 4-bit 转换（Milliwatt Labs）；audio.cpp / GGUF 运行时
- DiffSynth-Studio：**"Training is not yet supported for YuE2"**（说明训练侧确实只有上面这一小撮人在做）

#### 仓库内中文深度教程（本方案的事实依据）
- `tutorial/modeling_yue2.md`（§14 联合前向）、`tutorial/synthesize.md`（§11 掩码、§13 ODE）、`tutorial/chunk.md`（长度账本）、`tutorial/nar.md`（推理实现）、`tutorial/modeling_vae.md`

---

## 9. 生态脉络：谁参考了谁，谁最主干

> 本节回答用户的问题：**"源头资料很多，谁参考了谁，哪个才是最主要的？"**
>
> 结论先给：**这个生态只有一条主干 —— `Mothersuperior`（作者 Kytra）。** 其余全部是从它分叉出去的分支。看懂这一个关系图，整个生态就清楚了。

### 9.1 全景图

```
                    ┌──────────────────────────────────────────┐
                    │  官方层（唯一权威，但只有推理代码）        │
                    │  • arXiv 2609.33757  技术报告              │
                    │  • multimodal-art-projection/YuE (Apache2.0)│
                    │  • m-a-p/YuE2-3B  权重 (CC BY-NC 4.0)     │
                    └───────────────────┬──────────────────────┘
                                        │
                       ┌────────────────┴────────────────┐
                       ▼                                 ▼
        ┌──────────────────────────┐      ┌────────────────────────────────┐
        │ 【研究源头】              │      │ 【深度生长支线】                │
        │ Mothersuperior            │      │ goldhub / Ruach                │
        │ (Kytra / sin_ceriously)   │      │ YuE2-RS-FTW-4.6B               │
        │                          │      │ 28 层 → 38 层                  │
        │ 唯一手写完整训练器        │      │ 2026-11-11 ~ 11-30, 20 天      │
        │ 2026-09-16 起             │      │ 3× RTX 3090 24GB               │
        │                          │      │ AdamW master 存主机 RAM         │
        │ joint.py                 │      │ ≤1391 GPU-hours                 │
        │ joint_v6.py              │      │ CC BY-NC-SA 4.0                 │
        │ ar_lora / ar_lora_cursor │      └──────────────┬─────────────────┘
        │ ar_prep / cursor_prep    │                     │
        │ prep_real                │                     │ 权重继承自主干
        │ teacher_train / train_v2 │                     │
        │ build_reg_pack / ladder  │                     │
        └───────────┬──────────────┘                     │
                    │                                    │
      产出资产 ↓    │  （v1→v3→v5 latent loss            │
      v4→v5→v8→v9 音频域 loss）                          │
      tokenizer head / NAR LoRA / minted 语料 (4,732 首)   │
      regularizer pack (~60MB)                            │
                    │                                    │
                    ▼                                    │
        ┌────────────────────────────────────────┐       │
        │ 【框架层】ostris/ai-toolkit PR #1042    │       │
        │ (jaretburkett 提出, 2026-09-14 合并,   │       │
        │  12 commits, merge commit d673cc5;     │       │
        │  致谢 Kytra 提供 tokenizer)             │       │
        │                                        │       │
        │ arch: "yue2" | YuE2AR + YuE2NAR 双 target│       │
        │ abc_dropout 0.5 | ar_kl_weight 0.2      │       │
        │ base = Comfy-Org/YuE2 int8 convrot8     │       │
        │ loss key: loss/ar_ce, loss/ar_kl        │       │
        └───────────┬──────────┬──────────┬───────┘       │
                    │          │          │               │
        ┌───────────┴──┐  ┌────┴─────┐  ┌┴──────────────┐ │
        ▼              ▼  ▼          ▼  ▼               ▼ │
   ┌─────────┐  ┌────────────┐ ┌──────────┐ ┌────────────────┐
   │ Ruach   │  │ ComfyUI-   │ │Starnodes │ │ akbargherbal  │
   │ Studio  │  │ FL-YuE2    │ │  2024    │ │ (runbook)     │
   │ (leeQzz)│  │(Machinedel │ │          │ │               │
   │         │  │ usion)     │ │ 从推理   │ │ 完整 ai-toolkit│
   │"YuE2    │  │            │ │ 实现反推 │ │ 配置 + 命令    │
   │ training│  │ 联合配方   │ │ 训练     │ │               │
   │ code was│  │ai_toolkit_ │ │ NAR-only │ │ train_window_  │
   │ ported  │  │ joint_v1   │ │ 3000步   │ │ frames: 0     │
   │ into    │  │            │ │ EMA .999 │ │ 5000 steps    │
   │ Ruach's │  │ benchmark: │ │          │ │               │
   │ trainer"│  │ 9.03GB/    │ └──────────┘ └────────────────┘
   │         │  │ 236.0s     │
   │ +Modal  │  │ (vs 11.60GB│
   │ 109,250 │  │  /444.1s)  │
   │ 首/6650 │  │ 1.88× 快   │
   │ 小时    │  └────────────┘
   │ +3×3090 │
   │ 21.1GB  │
   │ 3.7s/st │
   └─────────┘
                    │
                    ▼
        ┌───────────────────────────────────┐
        │ AcademiaSD LoRAlab                │
        │ NF4 7.3GB + 原生 key 导出         │
        │ ComfyUI-YuE2-Trainer (Akash)      │
        │ ComfyUI 原生支持 (Machinedelusion)│
        │ MLX 4-bit / audio.cpp GGUF        │
        │ transformers PR #50115 (Bezzam)   │
        └───────────────────────────────────┘
```

### 9.2 谁参考了谁（逐条证据）

| 关系 | 方向 | 证据 |
|---|---|---|
| **ai-toolkit ← Mothersuperior** | ai-toolkit **抄** Mothersuperior | PR #1042 描述里明确致谢 Kytra 提供 tokenizer；ai-toolkit 的 `ar_kl_weight: 0.5→0.2` 语义、`abc_dropout: 0.5`、AR/NAR 双 target 结构都对应 Mothersuperior 的 `joint*.py` 设计 |
| **FL-YuE2 ← 官方 + ai-toolkit** | FL-YuE2 **基于**官方 commit `92a73cc` 改写，并把配方命名为 `ai_toolkit_joint_v1`（**明说是 ai-toolkit 配方**） | `docs/TRAINING.md` 的 recipe 名字；README 的 credits 段 |
| **Ruach ← ai-toolkit** | Ruach **移植** ai-toolkit 的 YuE2 代码到自己 trainer | Ruach README 原话："YuE2 training code was ported into Ruach's trainer" |
| **ComfyUI-YuE2-Trainer ← ai-toolkit** | 继承 ai-toolkit | 同源 YAML 生态 |
| **Akash 的 runbook ← ai-toolkit** | 在 ai-toolkit 上改 | `config/v3_arabmaqamrock_lora.yml` 是 ai-toolkit YAML |
| **Starnodes2024 ← 官方推理实现** | **独立**从推理代码反推训练 | README 自述"reconstructs training from the released inference impl"，与主干无引用关系 → **是唯一的独立第三方验证**，价值在于交叉印证 |
| **AcademiaSD ← 官方权重** | 只是量化 | NF4 缓存 |
| **goldhub 4.6B ← 官方权重 + 深度生长** | 从 3B 权重"生长"出 38 层 | 新层 = 邻层副本 + 输出投影置零；**不依赖 Mothersuperior 的训练器**，是推理侧扩展 |
| **ruentry 配方 ← Ruach** | 是 Ruach 的文档 | rentry.co/5ktfmc49 |

### 9.3 分层裁决：哪个"最主要"

**按用途分层，同一层只有一个赢家**：

| 层 | 赢家 | 为什么是它 | 我们怎么用 |
|---|---|---|---|
| **① 目标函数 / 训练范式的权威** | **论文 + 官方权重** | 唯一官方来源：`L = 0.25·L_AR + L_FM`、4 种任务混合、24,576 context、3.58B 参数、346,000 小时语料 | **唯一不能改的地方**。权重 0.25、任务混合方式照抄 |
| **② 训练方法的真正源头** | **Mothersuperior（Kytra）** | 生态里**唯一从零手写完整训练器**的人。所有关键技术都出自这里：语义 tokenizer head、minted 语料、50/50 正则包、AR ≤1500 步、v6–v9 音频域 loss、`ladder.sh` 靠耳朵选、lyric cursor、`AUX_W` 扫描、LTAS 指标 | **抄资产**（语料/tokenizer/NAR LoRA/正则包）+ **抄方法论**（正则包、试听选点、FLAC 红线） |
| **③ 最工程化的通用落点** | **ai-toolkit PR #1042** | 唯一有**可读 loss key**（`loss/ar_ce`、`loss/ar_kl`）和标准化 YAML 的实现；社区其他分支都从它派生 | **抄框架/配置结构**。我们要自己写训练代码时，这是最佳模板 |
| **④ 最接近我们要写的"联合训练"** | **ComfyUI-FL-YuE2** | 唯一一个**显式做 AR+NAR 联合**并给出 benchmark 的公开配方（`ai_toolkit_joint_v1`：9.03 GB / 236.0 s vs legacy 11.60 GB / 444.1 s，**1.88× 快**） | **抄配方**（分组 lr、窗口、dropout 组合） |
| **⑤ 规模最大 / 显存实测最可信** | **Ruach Studio** | 109,250 首 / 6,650 小时实跑；3×3090 峰值 21.1 GB、3.7 s/step —— **这是我们 6 卡环境的最佳参照** | **抄显存/吞吐预算和 rank 选取规则** |
| **⑥ 唯一独立交叉验证** | **Starnodes2024** | 从推理实现反推，**不引用主干**，结论与主干一致（rank 32、lr 1e-4、EMA 0.999、24 GB 可训） | **当作 sanity check** |

### 9.4 我们的组合结论

```
┌────────────────────────────────────────────────────────────┐
│  框架 / 训练器骨架  ←  ai-toolkit PR #1042                   │
│                       （YAML 结构、loss 分项、abc_dropout、KL）│
│                                                            │
│  联合配方参数          ←  ComfyUI-FL-YuE2 `ai_toolkit_joint_v1│
│                       （分组 lr、1500 帧 NAR 窗口、分支拆分）  │
│                                                            │
│  语料 / tokenizer /   ←  Mothersuperior                     │
│  NAR LoRA 初始化      （minted 语料、正则包、head v5/v9）      │
│                                                            │
│  显存 / 吞吐预算      ←  Ruach Studio（3×3090, 21.1GB）       │
│                                                            │
│  目标函数 / 权重      ←  论文（0.25 / 1.0，任务混合照抄）     │
└────────────────────────────────────────────────────────────┘
```

**一句话**：
> **框架抄 ai-toolkit，资产抄 Mothersuperior，配方参考 FL-YuE2，显存账本抄 Ruach，目标函数只认论文。**

### 9.5 生态的一句话画像

| 项目 | 一句话 |
|---|---|
| Mothersuperior | **唯一的研究源头**，产出语料 / tokenizer / NAR LoRA / 方法论，但脚本是个人手写、路径硬编码、恢复过程有断档（2026-09-19 才找回 `joint_v6.py`） |
| ai-toolkit | **最大公约数**，把研究配方搬进通用框架；可读 loss key 是最大价值 |
| FL-YuE2 | **配方对照表**，把"联合训练 vs 旧版"量化成 9.03GB / 236s vs 11.60GB / 444s |
| Ruach | **规模与工程化冠军**，把研究配方跑到了 6,650 小时 |
| Starnodes2024 | **独立复核组**，不看主干的交叉验证 |
| AcademiaSD | **量化与导出便利性** |
| goldhub 4.6B | **推理侧扩展**，不是训练侧成果 |

---

## 10. 修订记录

### 10.1 v2（2026-12-08）—— 社区实现调研后的修订

初稿写于深入调研社区实现之前。调研了 Mothersuperior / ai-toolkit PR #1042 / ComfyUI-FL-YuE2 / Ruach Studio / Starnodes2024 / akbargherbal / goldhub 4.6B 之后，**发现初稿有 6 处与社区实测结论不符**，已全部修订：

| # | 修订点 | 初稿 | 修订后 | 依据 |
|---|---|---|---|---|
| 1 | **AR 分支缺 KL 正则** | 只有裸 CE | `CE + 0.2·KL(p_base‖p_LoRA)` | ai-toolkit `ar_kl_weight: 0.2` + Ruach；两者 loss 曲线吻合到 0.015 以内（§5.3、§2.4.1） |
| 2 | **score dropout 取值** | `0.25` | **`0.5`** | ai-toolkit / FL-YuE2 / Ruach **三方一致**（§2.4、§6.1） |
| 3 | **AR/NAR 训练窗口** | 隐含"都用整曲" | **AR 整曲 / NAR 1500 帧（60s）** | ai-toolkit `train_window_frames: 1500`、FL-YuE2、Ruach；但 akbargherbal 指出 60s 裁剪会让 AR 拿不到多段结构梯度（§2.4.2、§6.1） |
| 4 | **学习率未分组** | 全部 1e-4 | **AR 5e-5 / NAR 5e-5 / 音频投影 2e-5**；`wd 1e-4` | FL-YuE2 联合配方 + Ruach `ar_lr_multiplier: 0.5`（§5.6、§6.1） |
| 5 | **评测以 loss 为主** | `L_AR` / `L_FM` 为主指标 | **LTAS 为主 + 试听选点**；`L_FM` 降级为哨兵 | Mothersuperior v6–v9 实测：latent loss 只从 1.159→0.981 而音频没改善，**LTAS 能预测听感而 mel L1 不能**（§5.3.1、§5.8） |
| 6 | **缺正则包与数据质量红线** | 无 | **50/50 正则包混合**；**只收无损音频** | Mothersuperior：小数据集 token 语法崩塌；goldhub 4.6B：高频面纱追溯到 MP3 源数据（§5.5、§7 风险 14/15） |

同时新增：

- **§3.5 社区现成资产清单** —— 语料 / tokenizer / NAR LoRA / 正则包 / 量化权重 / runbook 六个最贵的零件社区已全部开源
- **§9 生态脉络** —— 谁参考了谁的分层裁决图（本节）
- §2.4.1 / §2.4.2 —— KL 正则项与窗口分歧的独立小节
- §5.3.1 —— 可选的音频域 loss（log-mel L1 + multi-res STFT + stereo width）
- §7 风险 12–19 —— 弱代理指标、mel L1 不同步、MP3 伪影、memorization、strength 过头、LoRA 跨权重失效、KL 显存翻倍

### 10.2 v2.1（2026-12-09）—— §3 语义 tokenizer 章节的实质性更正

在讨论"语义 tokenizer 未开源到底阻塞了什么"时，发现 v2 对社区 head 的描述**有实质性错误**，已更正：

| # | 更正点 | v2 原文（错） | v2.1（对） | 证据 |
|---|---|---|---|---|
| 1 | **社区 head 的 id 空间** | "训的是**自己的码本**，语义**已经错位**" | **就是官方的 32,768 个 YuE2 semantic code id，完全对齐** | README 原话 "→ 32,768 YuE2 semantic codes"；监督信号 = minted 语料里官方模型产出的 codec 序列；准确率对官方 token 序列计算 |
| 2 | **16–19% 的含义** | 编码器"认错人"，NAR LoRA 要补偿错位 | **同一坐标系下的"带噪预测"** → 是**噪声标签**，不是乱码标签 | 推论自 1 |
| 3 | **"缺码本语义"的措辞** | 暗示需要一个 id→文本 的"字典" | **官方根本没有字典也不需要**；semantic code 编号本身是任意的（permutation 不改变模型行为），缺的是**「音频→编号」这个 encoder 函数** | 编号任意性 + `embed_tokens[184704,2048]` 已发布 |
| 4 | **推理端是否受影响** | 未明确 | **完全不受影响** —— 推理时 semantic token 是自回归"生成"的（`sampling.py:31-35`），不是"编码"的 | `sampling.py` 只放开 `CODEC_OFFSET:CODEC_OFFSET+CODEC_SIZE` 词表窗口 |
| 5 | **路线 B 能否训 AR** | "只用于 NAR 连续目标" | **可以** —— 是噪声标签下的 CE | 由 1 推出 |

新增 **§3.1.1** 整节（三个 tokenizer 的区分、编号任意性、head 口径更正、`teacher_train.py` 的 straight-through teacher 机制）。

> **顺带记录一个生态里最值得抄的设计**：`teacher_train.py` 的 teacher 不是另一个 tokenizer，而是 **NAR decoder 分支**——head 与 rank-32 decoder LoRA 联合训练，用 decoder 在真实 latent 上的 flow loss 直接教 head，梯度经 straight-through token choice 回传。
> **它绕开了"编号含义不可见"这个根本困难：不需要知道每个编号念什么，只需要一个可微的判据来训练"产生编号的过程"。** decoder 权重官方已发布，flow loss 可微 → 这条路对我们同样成立。

### 10.3 v2.2（2026-12-09）—— §3 整体重构：厘清"官方模型里没有音频→编号"

在讨论"音频怎么编号到 token"时，发现 v2.1 用"音频→编号"来描述缺口**本身就有误导**——它暗示了官方模型里存在一个编码步骤。**并不存在。** §3 已按真实数据流重构：

| # | 更正点 | v2.1 | v2.2 |
|---|---|---|---|
| 1 | **数据流** | "真实音频 → 编号"被当成一条模型内路径 | **两条独立路径**：文本 →(AR)→ semantic token；噪声 →(NAR flow)→ latent → 波形。**音频从未被编号** |
| 2 | **semantic token 的本质** | 隐含"音频的离散编码" | **一份从文本"规划"出来的乐谱式中间计划**（论文的 `lyric CTC + mel + chroma` 三重监督证明它捕获的是语义层） |
| 3 | **NAR 的条件从哪来** | "semantic token 作为条件"（含糊） | **AR expert 处理后的 K/V**（`nar.py:143` `_prefill` 缓存）。semantic token 的 embedding **不直接进 NAR** |
| 4 | **"编码"的数量** | 容易和 VAE encoder 混淆 | 明确**两个 encoder**：VAE encoder（波形→连续 latent，✅ 已发布，NAR 训练靠它）/ semantic tokenizer（波形→离散编号，❌ 未发布，**只有 AR 训练需要**） |
| 5 | **codec dropout** | 未区分 | `nar_cond_end>0` 的纯文本条件任务**不需要** semantic token；只有 AR 分支 + "NAR 看得到语义"主任务需要 |
| 6 | **路线 A / B 分工** | "主路线 A + 增强 B" | **A = 乐谱规划 + 风格**（标签完美但**无真实音色**）；**B = 真实音色**（NAR 的 latent 来自真实录音）。**互补，两条都要用** |
| 7 | **混合比例** | 混为一谈（90/10） | 拆成两个：① 新语料 vs regularizer pack = **50/50**（社区硬规则）② 路线 A vs B = **70/30**（本项目自定，AR 偏 A / NAR 偏 B） |

新增 §3.1.1（官方模型里没有音频→编号 + 代码证据）、§3.1.2（音频→编号只存在于训练数据准备）、§3.2.1（路线 A/B 分工）。

### 10.4 v1（初稿）

基于官方仓库代码 + arXiv 2609.33757 + 仓库内 `tutorial/` 中文教程逆向推导。建立了：15 条训练↔推理对齐清单、MoT 拆分前向方案、三条语义 tokenizer 路线、显存预算表、7 个里程碑。

### 10.5 后续待办

- [ ] 落实 §3.5 的资产下载清单（先下 minted 语料 + 正则包 + int8 权重）
- [ ] 实现 §5.2.2 的 MoT 拆分前向，并用 `tests/test_nar.py:79` 做数值等价验收
- [ ] 实现 LTAS 评测（§5.8），否则 checkpoint 无从选择
- [ ] 磁盘清理（只剩 26 GB，是当前最硬的约束）
- [ ] 决定是否做音频域 loss（§5.3.1）作为 v2 增强
