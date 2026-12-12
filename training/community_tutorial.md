# 社区版 YuE2「真实音频 tokenizer」入门教程

> **这份文档讲什么**
> HuggingFace 上那个 `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` 仓库，
> 到底补上了 YuE2 的哪块短板、它的权重是怎么来的、那些数字该怎么读、
> 以及你如果想用，该按什么顺序动手。
>
> **对应仓库** <https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4>
> **本地快照** `/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/`
> **本文写法** 先讲「为什么需要它」，再讲「它长什么样」，然后才是「怎么用」。
> 全文的结论都能在上面的快照里核对到原文。
>
> **相关文档** 操作步骤见 [`generate_label.md`](generate_label.md)，研究结论见 [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md)。

---

## 0. 一句话总结

YuE2 官方**只给了「解码器」，没给「编码器」**。
这个社区仓库补上了一个「音频 → 语义 token」的编码器（外加一个配套的 NAR LoRA），
让你能把**自己的真实录音**变成 YuE2 能吃的 token，从而做 cover、做 LoRA、做训练数据。

但代价是：它只有 **约 19% 的 token 精确命中率**——这不是 bug，是这套 token 本身的性质（见 §5）。

---

## 1. 问题定义：YuE2 到底缺了什么

### 1.1 先把 YuE2 的三个分支理清

YuE2 是一个 **歌词 + 风格 → 歌曲** 的模型，内部是三段接力：

```
        style 文本 + lyrics 文本
                 │
                 ▼
        ┌──────────────────┐
        │  AR 分支（自回归） │  ← 逐 token 预测，像 GPT 写歌词
        └──────────────────┘
                 │  语义 token（32,768 选一）
                 ▼
        ┌──────────────────┐
        │  NAR 分支（非自回归）│  ← flow matching，一次性把 token 序列变成 latent
        └──────────────────┘
                 │  latent（每 40ms 一帧，64 维）
                 ▼
        ┌──────────────────┐
        │  VAE 解码器        │  ← latent → 波形
        └──────────────────┘
```

三种模式（`cot`）的区别只在 AR 这一段：
`off` = 直接出 token；`melody` / `full` = 先出一段 ABC 乐谱，再出 token。

### 1.2 官方发布了什么、没发布什么

| 组件 | 官方发布情况 |
|---|---|
| AR 分支（3B） | ✅ `m-a-p/YuE2-3B` |
| NAR 分支 | ✅ 在同一个 checkpoint 里 |
| VAE | ✅ `m-a-p/YuE2-Vae` |
| **语义 tokenizer（音频 → token）** | ❌ **从未发布** |

官方原本的 tokenizer 是「MERT-v2 + CVQ-VAE + 32,768 条码本」。
本仓库的 `src/yue2/modeling_vae.py:495` 里写得很直白：
*"This audio VAE is not the unreleased semantic audio tokenizer."*

### 1.3 没有编码器，你干不了什么事

| 你想做的事 | 没有编码器时 |
|---|---|
| 把自己的歌做成 cover（转谱 → 重新生成） | ❌ 没有 token 就没法喂给 NAR |
| 用真实录音训练 / 微调模型 | ❌ 真实音频没有 token 标签 |
| 把真实音频混进训练集 | ❌ 同上 |
| 评测「我这张专辑的风格模型学得怎么样」 | ❌ 没有可比的 token |

反过来，**只做「文本 → 歌曲」是完全不需要它的**。
官方 YuE2 直接就能用。

### 1.4 这个仓库补的是两块，不是一块

很多教程会漏掉第二块，导致「装上了但没效果」：

1. **tokenizer head**：MERT-v2 特征 → 32,768 个语义 token（替代缺失的编码器）
2. **NAR LoRA**：让官方解码器能渲染**真实制作**的音频

第 2 块为什么必需？因为官方 NAR 是在 YuE2 **自己生成的音频**上训的。
那些音频是「干净的、压缩过的、模板化的」。真实录音的响度、母带、编曲都不一样，
官方解码器渲染出来会有明显的「隔了一层」的感觉。
所以要给它补一个 LoRA，让它学会渲染真实素材。

> **一句话**：head 负责「读懂」，NAR LoRA 负责「画得像」。

---

## 2. 仓库里到底有什么

### 2.1 文件清单

```
tokenizer_head_joint_v4.pt / .safetensors / .bf16.safetensors   ← 语义编码器
nar_lora_joint_v4.pt / .safetensors / .bf16 / _comfyui           ← 解码器适配
tokenizer_head_v5_30k.safetensors (+ .bf16)                     ← 更好的 head
tokenizer_head_joint_v5 / v8 / v9  (+ .bf16)                     ← 联合训练出来的 head
nar_lora_joint_v5 / v8 / v9 (+ .bf16, + _comfyui)                ← 配套 NAR LoRA
scripts/                                                         ← 训练 + 推理脚本
assets/sem_nbr_idx.npy, sem_nbr_cos.npy                          ← 近邻表
```

⚠️ **head 和 LoRA 必须配对使用**。v9 的 checkpoint metadata 里直接写了 `pair_with: nar_lora_joint_v9`。

### 2.2 head 长什么样

最可靠的信息来自权重文件自己的 metadata（本地 v9 实测）：

```
input:        MERT-v2-FullSong layer 20 features @25 Hz,
              per-track instance-normalised (instnorm=true)
architecture: 8-layer TransformerEncoder d=512 heads=8 ffn=2048
              norm_first gelu, 512-frame windows,
              Linear(1024->512) in, LayerNorm, Linear(512->32768) head
output:       YuE2 semantic codes (32768-way)
pair_with:    nar_lora_joint_v9
```

换成图就是：

```
音频 24kHz 单声道
    │  MERT-v2-FullSong, hidden_states[20]      (1024 维)
    │  线性插值到 25 Hz                          ← 正好 = token 帧率
    ▼
per-track instance norm                          ← 逐轨逐维标准化
    │
    ▼
Linear(1024 → 512)  +  学习到的位置嵌入 pos[1,512,512]
    │
    ▼
8 × TransformerEncoder(d=512, heads=8, ffn=2048, norm_first, gelu)
    │
    ▼
LayerNorm → Linear(512 → 32768) → argmax
    │
    ▼
语义 token 序列（每 40ms 一个）
```

参数量上：**103 个张量，合计 4,281 万参数**。分布是：

| 部分 | 参数量 | 占比 |
|---|---:|---:|
| 8 层 TransformerEncoder | 25,219,072 | 59% |
| 输出层 `Linear(512→32768)` | 16,809,984 | 39% |
| 输入层 `Linear(1024→512)` | 524,800 | 1.2% |
| 位置嵌入 `pos[1,512,512]` | 262,144 | 0.6% |

**值得注意**：近四成的参数花在了「在 32,768 个码里挑一个」这个分类头上。
这也是 §3.3 那条「近邻软标签」设计有价值的根本原因——
如果换一个更小的码本，输出层会小很多，但社区没有这么做，
说明 32,768 这个码本容量是被认为需要的。

**窗口机制**：head 的上下文是 512 帧（= 20.48 秒）。长歌要滑窗推理，
相邻窗口重叠 50%，并且**掐掉每块头尾各 1/4 帧**（128 帧）只取中间——
因为边界位置的上下文是断的，预测不可靠。这是 `scripts/ar_prep.py:19-27` 的逻辑，
我们仓库的 `training/scripts/make_semantic.py:126` 逐字复刻了它。

### 2.3 NAR LoRA 长什么样

```
rank = 32
作用层：28 层的
        nar_self_attn.{q,k,v,o}_proj
        nar_mlp.{gate,up,down}_proj
额外：   vae2llm.{weight,bias}   ← 全量替换，不是 LoRA 增量
        llm2vae.{weight,bias}   ← 同上
合并公式： W += lora_B @ lora_A      (scale = 1.0, 没有 alpha)
```

⚠️ **`vae2llm` / `llm2vae` 是全量权重替换，不是 LoRA 增量**——
这是最容易踩的坑。`scripts/ckpt_io.py:18` 里对这两层的处理和 LoRA 层是分开的。

---

## 3. 六个关键设计决策（本文的核心）

这一节是理解整个仓库的钥匙。看懂这六条，剩下的脚本都是它们的展开。

### 3.1 为什么用 MERT-v2 的第 20 层

社区选的骨干网络是 **`m-a-p/MERT-v2-FullSong`**——也就是官方那套未发布的
语义 tokenizer 所依赖的同一个骨干。选它的理由：

- 25 Hz 的输出帧率 **正好等于** 语义 token 的帧率（1 token = 40 ms），
  两者一一对应，不需要任何重采样对齐
- 它是开源的、权重公开的
- **骨干一致，token id 空间才一致**——head 输出的码才能直接喂进
  YuE2 的 embedding 表（`CODEC_OFFSET` 之后的 32,768 行）

> ⚠️ **一个容易搞混的点**：MERT-v2 **不是 YuE2 生成管线的一部分**。
> 我们仓库的 `README.md:169` 写得很清楚：
> *"MERT2 feature extraction is optional for generation.
> YuE2's pipeline does not require a separate MERT2 model download."*
>
> 纯「文本 → 歌曲」的生成**完全不需要** MERT-v2。
> 只有在**反向**（音频 → token）时才需要它——
> 官方 tokenizer 没发布，社区就用同一个骨干自己训了一个。

那为什么是第 20 层而不是最后一层（24）？
第 20 层是**语义信息最丰富、但还没退化成「音高/音色回归」**的位置。
太深的层更偏向低层声学特征，太浅的层语义不足。
社区 v1→v2 的时候把这件事试出来了，`scripts/train_v2.py` 的 docstring 里列了
「v2 recipe 修了什么」，其中就包括 per-track instance norm。

> **推论**：如果你要改进这个 head，**换特征层是最直接的一刀**，
> 而且不需要重新生成任何 token 标签——因为标签是现成的（minted 语料自带）。
> 这是整个系统里**唯一一处「换输入表示但不动标签」**的地方，
> 也因此是技术空间最大的一处（见 `RESEARCH_NOTES.md` §1.3「第二层：表征不匹配」）。

### 3.2 为什么做 per-track instance normalization

```python
# scripts/joint.py:48
def instnorm(x): x=x.astype(np.float32); return (x-x.mean(0))/(x.std(0)+1e-5)
```

对**每一首歌、每一个特征维度**做标准化。

**为什么必须做**：不同录音的响度、母带、混音电平差异极大。
不做标准化的话，MERT 特征的全局均值/方差会被「这首曲子多响」主导，
模型学到的就是「响度分类器」而不是「音乐内容识别器」。

这是 v2 recipe 明确修的四个问题之一（`scripts/train_v2.py:2`）：
> (1) per-track instance normalization of features (domain shift)

**副作用（要知道）**：标准化之后，模型对「整体音量」不敏感。
所以你用这个 head 做 cover 时，**响度要自己另外处理**，head 不管这事。

### 3.3 为什么用 soft-CE（近邻软标签）而不是普通交叉熵

这是整个仓库最聪明的一招。

先看数据长什么样：

```
assets/sem_nbr_idx.npy   (32768, 16) int32    ← 每个码的 16 个最近邻
assets/sem_nbr_cos.npy   (32768, 16) float32   ← 对应的余弦相似度，范围 [0.097, 0.618]
```

也就是说：**32,768 个码在语义空间里不是孤立的，每个码都有 16 个"长得像"的邻居。**

社区的损失函数（`scripts/joint.py:68`）：

```python
ALPHA = 0.25
TAU   = 0.05

def soft_ce(lg, y):
    m = y != -100
    lg = lg[m].float(); y = y[m]
    logp = F.log_softmax(lg, -1)
    return ((1-ALPHA) * (-logp.gather(1, y[:,None])[:,0])        # 0.75：真码的精确命中
          + ALPHA * (-(logp.gather(1, NB[y]) * NW[y]).sum(1))    # 0.25：近邻上的质量
          ).mean()
```

其中 `NW = softmax(cos / TAU)`，把 16 个近邻的相似度归一化成权重。

**翻译成人话**：模型预测的码不是真码时，如果它猜的是真码的**近邻**，
这个惩罚只按 25% 算。

**为什么这样设计**——因为模型卡里作者自己写的那句话是关键：

> *"near-miss codes render almost identically"*（差一点的码渲染出来几乎一样）

如果用普通交叉熵，模型会花大量力气去区分那些**听上去毫无区别**的码，
这是在浪费容量。soft-CE 把梯度集中在「真正影响听感」的方向上。

> **这也是为什么 top-1 只有 19% 但听感没问题**：
> 模型不需要做对每一个码，只需要做对「听感上等价的那一类」。

### 3.4 为什么用 straight-through：NAR 分支当老师

真实音频**没有 token 标签**（官方 tokenizer 没发布，谁也算不出来）。
那怎么训 head？

答案：**用 NAR 当老师。**

流程（`scripts/joint.py:76-88`）：

```python
# 1) head 出 logits
emb, idx = st_embed(lg)          # straight-through：前向是硬 argmax，反向是 softmax 梯度

# 2) 把 token 拼成 AR 序列，跑冻结的 AR，缓存 k/v
x = cat(prefix_emb, codec_emb, MUSIC_END)
for layer in bb.layers: x, k, v = ar_layer(layer, x, cos_, sin_)   # 缓存给 NAR 做 cross-attn

# 3) NAR 预测 flow 的速度场
xt = t * noise + (1 - t) * x1
target = noise - x1
h = vae2llm(xt) + time_emb(t) + pos_emb
for layer, (ak, av) in zip(bb.layers, cache): h = nar_layer(layer, h, ak, av, ...)
loss = MSE(llm2vae(norm(h)), target)
```

**straight-through 的含义**（`scripts/joint.py:89`）：

```python
def st_embed(logits):
    p = torch.softmax(logits.float(), -1)
    idx = p.argmax(-1)
    hard = F.one_hot(idx, VOCAB).float()
    return ((hard + (p - p.detach())).to(Ecodec.dtype)) @ Ecodec, idx
#                      ^^^^^^^^^^^^^^^^^^^^^^
#                      前向：hard（真正的 argmax 结果）
#                      反向：p - detach(p) = p，梯度直接流回 softmax
```

前向传播用的是**真正的硬 token**（不可导），反向传播用**软分布**的梯度。

于是形成了一个闭环：

```
真实录音 ──▶ VAE encoder ──▶ 真 latent（这是唯一的「真值」）
                              ▲
                              │ flow matching 损失
                              │
   MERT 特征 ──▶ head ──▶ token ──▶（NAR 解码）──▶ 预测的 latent
                    ▲                        │
                    └──── 梯度直连 ───────────┘
```

**含义**：模型不需要知道「正确的 token 是什么」，
只需要知道「我猜的这串 token 渲染出来像不像那段真音频」。

这是本仓库最核心的贡献，比任何具体权重都重要。

> `scripts/teacher_train.py` 是这个想法的「纯化版」：
> 只训 head，把 NAR 冻结当老师，完全不碰 LoRA。

### 3.5 为什么 v5 还要「联合训练」head 和 NAR LoRA

有了 NAR 当老师还不够：**老师本身也是在 minted 音频上训的**，
它对真实录音的理解是有偏差的。老师不靠谱，学生学不到东西。

所以 v5 开始 **head 和 NAR LoRA 一起训**：

- head 学「怎么把真实音频读成 token」
- NAR LoRA 学「怎么把 token 渲染成真实录音的风格」

两头对着拧，互相适应。

数据配比（`scripts/joint.py:114`）：**25% 的 flow 窗口用 minted 数据**当正则项，
防止模型被少量真实素材带跑偏、忘掉通用能力。

### 3.6 为什么 v6 开始要加「音频域损失」—— 全仓库最重要的一条经验

v1→v5 一直在优化 **VAE latent 空间**的 flow 损失。结果是：

```
latent loss:  1.159  →  0.981        （降了 15%）
latent loss:  1.056  →  0.981        （v5 联合训练，又降了 7%）
听感：         几乎没有变化
```

作者的结论（模型卡原话）：

> *"That proxy was not tracking what we heard."*（这个代理指标没有跟着我们听到的东西走。）

**为什么**？latent 是 VAE 的**有损压缩空间**。
两个 latent 差距小，解码出来的音频未必像；
两个 latent 差距大，解码出来可能听着一样。
loss 在一个「不忠实」的表示空间里优化，优化得再好也不等于听感好。

**v6 的解法**：把 NAR 预测的 clean latent **反解回波形**，再跟原录音比。

```python
# scripts/joint_v6.py:121-129
def aux_loss(item, xt, v_hat, t):
    # flow matching 反解：x1 = xt - t * v_hat
    x1 = (xt - t*v_hat)[...]
    # 通过冻结的、可微的 VAE decoder 还原成波形
    wav = vae_aux.decoder(x1.T[None].float())[0]
    return spec_loss(wav, ref)      # ref = 原始录音的同一段
```

对比的是三样东西（`scripts/joint_v6.py:113-120`）：

| 分量 | 做法 | 权重 |
|---|---|---|
| log-mel L1 | 128 维 mel 谱的 L1 | 1.0 |
| 多分辨率 STFT | 窗长 512/1024/2048，各算 spectral convergence + log-magnitude | 0.5 |
| 立体声宽度 | `log(side能量) - log(mid能量)` 的差 | 0.5 |

几个实现细节值得注意：

- **VAE decoder 冻结但可微**：`vae_aux.decoder.requires_grad_(False)`，
  但梯度照样能穿过它回到 latent 和 token。
- **只在 `t <= AUX_TMAX`（默认 0.4）时施加**：
  t 太大的时候 `x1 = xt - t*v_hat` 的估计噪声太大，解出来是糊的。
- **只取中间 150 帧**（`AUX_FR=150` = 6 秒），左右各留 25 帧（1 秒）margin 再切掉：
  解码器的边界有伪影，留边切边是标准做法。
- **梯度同时到达 NAR LoRA 和 head**（head 靠 straight-through）。

**这条经验可以直接搬到我们的项目上**——见 §10.3。

---

## 4. 版本history：v1 → v9 到底改了什么

版本号容易让人晕。理清之后你会发现**主线只有两条**：

```
主线 A（head 变强）：  v0 → v1 → v2 → v5_30k
主线 B（联合训练 + 音频域损失）：  joint_v1 → v3 → v4 → v5 → v6 → v7 → v8 → v9
```

| 版本 | 改了什么 | 数据 | 关键数字 |
|---|---|---|---|
| v0 | 第一版 head | minted | — |
| v1 | 第一个「联合训练」版本（head + NAR LoRA 一起） | 真实音频 | — |
| v2 | 修 4 个问题：instance norm / 增强音频 / 近邻软标签 / dropout 0.2 | minted + aug | — |
| v3 | 联合训练迭代 | 真实音频 | — |
| **v4** | head 在 **4,765 首自生成歌曲**上训，再适配真实音频 | 4,765 minted + 真实 | top-1 **16.1%**（YuE2 自有歌曲留出集） |
| **v5 head** | 扩到**全部 14,547 首 minted**，重训 30,000 步 | 14,547 minted | top-1 **18.9%** / top-5 45.0% / top-1-or-近邻 **34.1%** |
| **v5 joint** | 换 **3 个歌手 / 3 种风格**（rock, metal, bass）共 **128 首真实** + 4,000 minted 锚点，训 3,000 步 | 同上 | 真音频 decoder loss 1.056→**0.981**；token 重复率 9.3%→**3.0%** |
| v6 | 加音频域损失，`AUX_W=0.3` | 同 v5 | LTAS 明显改善 |
| v7 | `AUX_W=1.0` | 同 v5 | 听感：明显好于 v6 |
| v8 | `AUX_W=2.0` | 同 v5 | 听感：明显好于 v7 |
| **v9** | `AUX_W=4.0` | 同 v5 | 听感：整体最好（作者最终推荐） |

**两个容易搞混的点**：

1. **v6~v9 是并行扫参，不是串行迭代**。
   四个版本**用完全相同的初始权重**（`tokenizer_head_v5_30k` + `nar_lora_joint_v4`）、
   完全相同的数据，只是 `AUX_W` 不同。
   `scripts/joint_v6_README.md` 明确写了：「All variants used the same initial weights,
   rather than chaining v6 into v7 into v8 into v9.」

2. **v4 的 top-1 有两个数**：模型卡文件表写 16.1%，
   v5 章节对比写 "v4-era head: 15.9 / 39.2 / 30.9"。
   不是笔误——**评测集/评测时机不同**。引用时要说清楚是哪个。

---

## 5. 怎么读那些指标（最容易读错的地方）

### 5.1 三个 token 准确率

| 指标 | 含义 | v5 head | v4-era head |
|---|---|---:|---:|
| **top-1** | 预测的码 == 真码 | 18.9% | 15.9% |
| **top-5** | 真码在前 5 个候选里 | 45.0% | 39.2% |
| **top-1 或近邻** | 预测的是真码 **或它的 16 个近邻之一** | 34.1% | 30.9% |

**关键**：真正该看的是第三个。

因为 §3.3 说过——近邻码渲染出来几乎一样。
**top-1 = 18.9% 不代表模型很差**，它代表"在 32768 个码里，
模型每次都精确落在同一个码上的比例是 18.9%，其余时间落在等价类里"。

模型卡自己给的听感参考：**「NAR round-trip 的耳朵测试在 95% 左右」**。
（意思是：把音频 tokenize 再解回来，耳朵听下来 95% 觉得还原了。）

> **我们本机实测**（`RESEARCH_NOTES.md` §0）：
> top-1 **17.62%** / top-1-or-近邻 **30.86%**，和社区报的 18.7% / 34.1% 同量级。
> 这就是「这个 head 复现成功」的判据。

### 5.2 三个音频距离指标，只有一个跟耳朵走

这是 v6~v9 那次实验最值钱的产出，也是**最容易读错的地方**。

| 指标 | 测什么 | 跟听感的关系 |
|---|---|---|
| **latent loss** | NAR 在 VAE latent 空间的 flow 损失 | ❌ **不跟**。v1→v5 降了 15%，听感纹丝不动 |
| **mel L1 (dB)** | log-mel 谱的 L1 距离 | ❌ **不跟**。模型卡：*"Mel L1 did **not** follow the listening results"* |
| **LTAS (dB)** | 长时平均谱距离 = "制作指纹" | ✅ **跟**。模型卡：*"LTAS tracked the listening results"* |

完整的 v5→v9 扫参表（模型卡原表）：

| pair | audio-loss 权重 | latent loss | minted top-1 | LTAS dB<br>rock/metal/bass | mel L1 dB<br>rock/metal/bass | stereo<br>rock/metal/bass |
|---|---:|---:|---:|---|---|---|
| v5 | 0（仅 latent） | 0.981 | 18.9% | 1.56 / 2.07 / 2.27 | 4.36 / 4.59 / 4.44 | 0.77 / 0.69 / 0.90 |
| v6 | 0.3 | 0.981 | 18.8% | 1.40 / 1.94 / 2.09 | 4.18 / 4.55 / 4.36 | 0.78 / 0.76 / 0.92 |
| v7 | 1.0 | 0.984 | 18.7% | **1.44 / 1.28 / 1.92** | 4.50 / 4.54 / 4.39 | **0.63 / 0.63 / 0.84** |
| **v8** | 2.0 | 0.983 | 19.0% | **1.28 / 1.75 / 1.84** | 4.28 / 4.49 / 4.51 | 0.76 / 0.70 / 0.92 |
| **v9** | 4.0 | 0.984 | 18.7% | **1.23 / 1.49 / 1.92** | 4.29 / 4.48 / 4.44 | 0.74 / 0.65 / 0.88 |

（原始录音的立体声 L/R 相关：0.84 / 0.71 / 0.87 —— 越接近说明立体声场越像）

**听感结论（作者 Kytra 的判断）**：
v7 明显好于 v6 → v8 明显好于 v7 → v9 整体最好。

**三个必须记住的点**：

1. **minted top-1 在整条曲线上是平的**（18.7~19.0%）——
   说明加音频域损失**没有把 head 练偏**，head 依然是通用的。
2. **latent loss 只动了 0.003**（0.981→0.984）——
   说明音频项**没有在跟 latent 目标打架**。
3. **token 选错的频率没变**——作者归因为「这是 head 精度问题，不是 decoder/音频损失能解决的」。
   也就是说：**音频域损失治好了"渲染质感"，治不了"音准/选码"**。

### 5.3 ⚠️ 一个必须知道的事实：LTAS 根本没在发布的代码里

我把 `scripts/` 全部 16 个文件都搜过了——**没有任何一处计算 LTAS**。

代码里只有：
- `scripts/joint_v6.py:130-144` 的 `eval_mel()`：log-mel L1，单位 dB
  （就是表里的 "mel L1 dB" 那一列）
- `spec_loss()` 里的立体声宽度项

**LTAS 和 stereo 相关性都是作者离线另外算的**，没有随代码发布。

> **这条对你意味着什么**：
> 想复现作者的选型依据（v9 > v8 > v7 > v6），
> 你**必须自己实现 LTAS**，否则只能盲选。
> 这也正是我们仓库 `RESEARCH_NOTES.md` §9.2 把 LTAS 列为一等公民指标的原因。

### 5.4 token 重复率

```
v5 joint:  真音频 token 重复率  9.3%  →  3.0%
```

「重复率」= 相邻两帧预测出同一个码的比例。

为什么要在意：
- 重复率高 = 模型在**偷懒**，吐出一串相同的 token
- 这是 decoder 训练不稳的典型症状（也是社区刷 NAR LoRA 的直接动因）
- 这个指标**只对真实音频有意义**——minted 数据上它天然就低

---

## 6. 三条上手路线

**先选路线，再看细节。** 三条路线的成本差一个数量级。

### 路线 A：只做推理（最轻，1 小时内能跑通）

**目标**：把你自己的音频变成 token，然后喂给官方 YuE2 生成新歌。

**不需要训练任何东西**，直接用发布的 v9 head。

```python
# 我们的实现已经做好了，见 training/scripts/make_semantic.py
# 官方社区的等价实现是 scripts/ar_prep.py 里的 predict() 函数
```

**产出**：`semantic.npy`（每 40ms 一个码）+ `latent.npy`（VAE 编码）。

**然后**：
- 想做 cover：加一个 SheetSage2 转出的 ABC + `cot=melody/full`
- 想做数据集：这就是训练数据的第一步

> ⚠️ 单独用 head、**不配 NAR LoRA**，生成的音频会带「模型味」——
> 因为官方 NAR 没学过真实素材。**至少要配上 `nar_lora_joint_v9`。**

### 路线 B：适配到你自己的音频（中等，几天）

**目标**：让 head + NAR LoRA 认识**你的录音风格 / 你的歌手**。

官方给的命令：

```bash
# 一次跑：head 和 LoRA 一起训
HOLD_TRACK=<留出的一首歌名> \
python joint.py joint_mine 3000 1 1 \
  tokenizer_head_joint_v4.pt \
  nar_lora_joint_v4.pt
```

参数含义：`NAME STEPS TRAIN_HEAD TRAIN_LORA INIT_HEAD INIT_LORA [RANK]`

**准备数据**（`scripts/prep_real.py`）需要每首歌三个文件：

| 文件 | 内容 |
|---|---|
| `<name>.flac` | 录音本体 |
| `<name>.lyrics.txt` | **完整**歌词，带 `[verse]/[chorus]/[bridge]` 结构标签 |
| `<name>.txt` | 风格描述，**以触发词开头**，如 `xyzq, in the style of xyzq. <描述>` |

产出 `<name>/{mert.npy, lat.npy, prefix.npy}`。

**为什么要留出一整首歌（`HOLD_TRACK`）**：
评测指标是「留出真实音频上的 flow loss」，
必须是**没参与训练**的完整歌曲，才能测出泛化。

**训练脚本内部的重要设定**（`scripts/joint.py:17`）：

```python
VOCAB=32768; WIN=512; D=512; L=8; H=8
LR_HEAD=1e-4; LR_LORA=5e-5; LR_IO=2e-5
ALPHA=0.25; TAU=0.05; MB=16; MINTED_FLOW_P=0.25
```

- AdamW, betas (0.9, 0.95)
- head 的 weight_decay 0.05，LoRA 的 0
- 学习率：`min(1, st/50) * (0.2 + 0.8*0.5*(1+cos(pi*st/STEPS)))`
  （前 50 步 warmup，之后 cosine）
- 梯度裁剪 1.0
- **25% 的 flow 窗口用 minted 数据**当正则

**如果你要走这条路线，用哪个脚本？**

| | `scripts/joint.py` | `scripts/joint_v6.py` |
|---|---|---|
| 音频域损失 | ❌ 没有 | ✅ 有（`AUX_W` 控制） |
| checkpoint 格式 | ✅ `.pt` / `.safetensors` 都行（走 `ckpt_io.py`） | ❌ 只认 `.pt` |
| 路径 | 已改成 `ckpt_io`，`RP` 可用环境变量覆盖 | 硬编码 `/workspace/...` |
| 状态 | 适配过的 | **原样恢复**（byte-for-byte），作者明说没重跑过验证 |

> **建议**：先跑 `joint.py`（干净、能读 `.safetensors`），
> 想上音频域损失时再照着 `joint_v6.py` 的 `spec_loss` / `aux_loss`
> 移植过去，或者直接把 `joint_v6.py` 的 `AUX_*` 那几段手工搬过去。

### 路线 C：训练歌手 LoRA（最重，产出最能玩）

**目标**：训一个 LoRA，让 YuE2 能用「一句风格描述 + 一段歌词」直接写出该歌手风格的歌。

这是整个仓库最终极的用途。流程：

```
prep_real.py          →  准备真实音频（mert / lat / prefix）
cursor_prep.py        →  准备「歌词光标」目标
joint.py (可选)       →  适配 head+NAR 到你的音频
ar_prep.py <head>    →  组装 AR 训练集 dataset.pt
ar_lora_cursor.py     →  训 AR LoRA（rank 64）
ladder.sh             →  每个 checkpoint 渲染同一个 prompt，靠耳朵选
```

#### 第 2 步：歌词光标（lyric cursor）—— 最有意思的一步

**问题**：教模型「唱哪个字」比教「写什么字」难。
歌词是文本，但演唱是有**时间**的——什么时候唱到哪个字？

社区的解法（`scripts/cursor_prep.py`）：

```
真实录音
   │
   ├─▶ Demucs ──▶ 人声 stem
   │                │
   │                └─▶ MMS_FA 强制对齐（forced alignment）
   │                     对齐对象 = 完整歌词
   │
   └─▶ 每个词得到 (start, end, score, char_start, char_end)
```

结果存成 `<name>/cursor_words.npy`，每行一个词。

**训练时怎么用**（`scripts/ar_lora_cursor.py:32-47`）：

1. 把歌词文本编码成 token id，找出歌词段在 prefix 里的下标区间 `[j0, j1)`
2. 每个词映射到它覆盖的那些歌词 token
3. 对每一帧 `t`（`t/25` 秒），找出「当前正在唱的词」——
   代码里叫 **carry-forward**：最后一个已经开始的词
4. 构造一个稀疏目标张量 `[F, j1-j0]`，该帧对应的词的位置为 1
5. 损失：把该帧的 hidden state 和歌词 token 的 hidden state 做点积 → softmax → 交叉熵

```python
# scripts/ar_lora_cursor.py:65-67
q = cursor_head(h[:nF].float())          # 帧表示，cursor_head 初始 = 单位阵
kh = hn[j0:j1].float()                    # 歌词 token 表示
sc = (q @ kh.T) * (q.shape[-1] ** -0.5)
logp = sc.log_softmax(-1)
m = rows < nF
tmask = torch.zeros(nF, j1-j0).index_put_((rows[m], cols[m]), vals[m])
return lm, -(tmask * logp).sum(-1).mean()  # 光标损失
```

`cursor_head` 是一个 `Linear(hidden, hidden, bias=False)`，**初始化为单位阵**，
所以刚开始它是个恒等映射，不会破坏原有行为。

**权重**：`CUR_W = 0.08`（辅助损失的权重，主损失仍是 LM 交叉熵）。

**代码里有个重要的自检**（`scripts/ar_lora_cursor.py:37`）：

```python
if ids_full[:len(ids_head)] != ids_head or list(item["prefix"][1:len(ids_full)+1]) != list(ids_full):
    return None      # prefix 和 lyrics 对不上 → 这首歌的光标目标作废
```

**歌词文本必须和生成 prefix 时用的完全一致**，否则字符偏移对不上，直接放弃。
这是实际使用中最常见的失败点。

#### 第 4 步：AR LoRA 训练

```bash
SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200 \
python ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
```

参数：`NAME STEPS RANK ARTIST_FRAC INIT LR CUR_W`

| 参数 | 值 | 含义 |
|---|---|---|
| STEPS | 1600 | 总步数 |
| RANK | 64 | LoRA rank |
| ARTIFAC_FRAC | 0.5 | **50% 真实歌手 + 50% minted** |
| LR | 1e-4 | 学习率 |
| CUR_W | 0.08 | 光标损失权重 |

**为什么要掺 50% minted 数据？**
防止一个小数据集把 YuE2 的 token 语法**压垮**（collapse）。
`minted_val` 那部分留作 held-out，它的 loss 应该基本不动——
如果 minted_val 的 loss 也跟着掉，说明模型在过拟合。

**checkpoint 策略**：`CK_FROM=600`，每 200 步存一个（600/800/1000/1200/1400/1600）。

> ⚠️ **作者明确警告：不要训更久**。
> 「past ~1,500 steps the model memorises the songs」——
> 超过约 1500 步就开始背歌而不是学风格。
> 他的最终选择是 **step 800**。

#### 第 5 步：靠耳朵选

```bash
LADDER_STYLE_TRACK=<song> LADDER_LYRICS=<lyrics.txt> bash ladder.sh my_lora nar_lora_joint_v4.pt
```

`ladder.sh` 会**用同一个 prompt** 把每个 checkpoint 都渲染一遍，
你横着听一遍就选出来了。这比看 loss 曲线靠谱得多。

（可选 `FINALS=<file>`，每行 `tag style_track lyrics seed`，用 `best.pt` 各渲染一次。）

---

## 7. 逐个拆解 scripts/

| 脚本 | 干什么 | 谁在用 |
|---|---|---|
| `prep_real.py` | 真实录音 → MERT L20 特征 + VAE latent + prefix | 路线 B/C |
| `cursor_prep.py` | Demucs + MMS 强制对齐 → 逐词时间戳 | 路线 C |
| `joint.py` | head + NAR LoRA 联合训练（clean 版，支持 safetensors） | 路线 B |
| `joint_v6.py` | **加了音频域损失**的联合训练（原样恢复版） | 路线 B+ |
| `nar_lora.py` | 只训 NAR LoRA，head 冻结 | 进阶 |
| `teacher_train.py` | 只训 head，NAR 当老师（无标签自蒸馏） | 进阶 |
| `train_v2.py` | 在 minted 语料上从零训 head | 路线 A+ |
| `extract_full.py` | 抽全语料的 MERT 特征（layer 1/8/14/20） | 预处理 |
| `ar_prep.py` | 组装 AR 训练集 `dataset.pt` | 路线 C |
| `ar_lora.py` | AR LoRA（无光标） | 路线 C 简化版 |
| `ar_lora_cursor.py` | AR LoRA（带歌词光标） | 路线 C 完整版 |
| `build_reg_pack.py` | 从全语料构建 minted 正则包 | 辅助 |
| `ar_generate.py` | 推理：把 LoRA 折进 base 权重后跑官方 pipeline | 推理 |
| `ckpt_io.py` | 统一加载 `.pt` / `.safetensors` | 工具 |
| `ladder.sh` | 每个 checkpoint 渲染同一 prompt | 选型 |

### `ar_generate.py` 的一个细节

```python
# scripts/ar_generate.py:13-20
def merge(attn_name, mlp_name, tensors, scale=1.0):
    """Fold LoRA deltas into the base nn.Linear weights
       so the pipeline's CUDA-graph sampler keeps working."""
```

**为什么要「折进去」而不是保留成模块**：
YuE2 的推理管线用 **CUDA graph** 做采样，
它的图捕获要求权重是**静态张量**，不能是动态组合的 LoRA。
所以只能把 `W += B@A` 物理地加回原权重。

这也意味着 **LoRA 强度只能在折进去之前调**（`AR_SCALE` 环境变量），
折完就固定了。

---

## 8. 运行前必须先修的东西

### 8.1 硬编码路径（作者自己都提醒了）

> *"Paths are hard-coded to our pod layout. Recreate that layout or edit the constants at the top of each script."*

| 路径 | 内容 |
|---|---|
| `/workspace/tok/full` | 特征、近邻表、训练输出、`listen_real/` |
| `/workspace/real/artist` | 源音频 `<name>.flac` + `<name>.txt` + `<name>.lyrics.txt` |
| `/workspace/real/artist_lyrics` | 歌词 |
| `/workspace/real/prep` | `prep_real.py` 的输出 |
| `/workspace/real/stems` | Demucs 输出 |
| `/workspace/real/ar/dataset.pt` | AR 训练集 |
| `/workspace/yue2-corpus/tracks` | minted 语料（每首要有 `semantic.npy` / `latent.npy` / `request.json` / `item.json`） |
| `/workspace/hf` | `HF_HOME` |
| `/workspace/yue2venv/bin/python` | 解释器路径（`ladder.sh` 里写死了） |
| `/workspace/ComfyUI/input/train/{tag}/` | **音频域损失用的原始录音** |

⚠️ 最后一条是个隐形坑：`scripts/joint_v6.py:97-101` 的 `audio_path()` 只认
`coheed__<name>` 和 `<tag>__<name>` 两种命名。
**映射不对的话，音频域损失会静默消失**（`aux` 一直是 0），而训练看起来「正常」。

`joint_v6_README.md` 也专门警告了这一点：

> *"Without a working mapping the auxiliary audio loss may silently disappear.
> Check nonzero `aux` values on eligible real updates."*

**建议**：不要去 recreate `/workspace`，直接改每个脚本顶部的常量。
或者做一个软链：`ln -s /your/paths /workspace`。

### 8.2 环境

| 项 | 要求 |
|---|---|
| Python | 3.12 |
| YuE2 代码 | `yue2-infer` @ commit `92a73cc7` |
| torch | 2.10 + cu128 |
| torchaudio | 2.10 |
| 其它 | transformers / soundfile / scipy / safetensors / demucs / ffmpeg |
| GPU | 24 GB 够用（开梯度检查点实测 14–18 GB） |
| HF_HOME | `m-a-p/YuE2-3B`、`m-a-p/YuE2-Vae`、`m-a-p/MERT-v2-FullSong` |

### 8.3 数据依赖

| 需要什么 | 从哪来 | 大小 |
|---|---|---|
| minted 正则包 | `Mothersuperior/yue2-minted-corpus` 的 `regularizer/minted_regularizer_pack.pt` | ~100 MB / 4,732 首 |
| 全量 minted 语料 | 同一个 dataset repo（含音频 + token + latent） | 大 |
| 近邻表 | 本仓库 `assets/sem_nbr_{idx,cos}.npy` | 各 2 MB |

⚠️ **`ar_prep.py` 需要的是全量语料（磁盘上的 `<id>/semantic.npy` + `request.json` + `item.json`），
不是那个 100 MB 的正则包**。包里的记录结构和 `ar_prep.py` 产出的 `dataset.pt` 一样，
所以也可以直接拿包来构造 `dataset.pt`——但 `joint_v6.py` 明确说了：
> *"The small AR regularizer pack alone is insufficient for this trainer:
> full features and latents are needed."*

### 8.4 近邻表要手动复制

`assets/sem_nbr_idx.npy` 和 `assets/sem_nbr_cos.npy` 要放到 `/workspace/tok/full/`
（也就是脚本里的 `W`）。它们的 SHA-256 记录在 `scripts/joint_v6_release.json` 里。

> ✅ **我们仓库里已经有了**：`training/assets/sem_nbr_{idx,cos}.npy`，
> 与社区版**逐字节相同**（本地 md5 已核对）。

---

## 9. 许可证与边界

| 项 | 说明 |
|---|---|
| 模型权重 | **CC BY-NC 4.0**，从 YuE2-3B 派生 → **仅限非商业用途** |
| 脚本 | 原样提供，无额外授权 |
| ComfyUI 版 LoRA | 同一权重的 ComfyUI 布局，`LoraLoader` 挂 MODEL 输出，strength 1.0 |

**ComfyUI 的融合矩阵对应关系**（README 里写清楚了）：

| YuE2 原始 | ComfyUI 融合后 |
|---|---|
| `q_proj` + `k_proj` + `v_proj` | `qkv_proj` |
| `gate_proj` + `up_proj` | `gate_up_proj` |
| `o_proj` | `o_proj`（不融合） |
| `down_proj` | `down_proj`（不融合） |

所以 q/k/v 三个 LoRA 被打包成**一个块对角 LoRA**，
数学上 `up @ down` 精确等于三个增量的堆叠。

---

## 10. 和我们仓库（`training/`）的关系

这一节把社区的东西和我们已经做的东西对上。

### 10.1 我们已经复用了什么

| 社区的东西 | 我们仓库对应物 | 状态 |
|---|---|---|
| v9 head（tokenizer head） | `training/scripts/make_semantic.py` **直接加载它** | ✅ 端到端跑通 |
| MERT-v2 layer 20 @25Hz + instance norm | 同上，`make_semantic.py:92-123` | ✅ |
| 滑窗 + 掐头尾 1/4 的推理 | `make_semantic.py:126-148`，与 `ar_prep.py` 逐字一致 | ✅ |
| 近邻表 | `training/assets/sem_nbr_*.npy` | ✅ 与社区版逐字节相同 |
| `sem_nbr` 软标签思想 | 记在 `RESEARCH_NOTES.md` §9.1 | 📋 未实现 |

> 也就是说：**我们的 Step 3 就是社区 head 的推理路径，重新实现了一遍。**

### 10.2 我们做得不一样的地方

| 维度 | 社区 | 我们 |
|---|---|---|
| **歌词来源** | 人工写 `<name>.lyrics.txt`（要带结构标签） | `make_text_conditions.py` 从网易云 LRC 自动抓，带时间戳 |
| **歌词时间轴** | Demucs + MMS 强制对齐（重） | LRC 自带行级时间戳（轻） |
| **风格描述** | 人工写 `<name>.txt`，以触发词开头 | 歌单分类 + `score.abc` 里的 BPM/调性自动拼 |
| **ABC 乐谱** | SheetSage2（`--melody-only`） | SheetSage2（`make_abc.py`），我们还额外做了 chord（`cot=full`） |
| **cot 模式** | 只用 `cot="off"` | 三种都支持（`off` / `melody` / `full`） |
| **语料规模** | 4,765 / 14,547 minted | 目标 20 万真实音频 |

**歌词时间轴这一条值得强调**：
社区用 Demucs（分离人声）+ MMS（强制对齐）两个模型才能拿到「哪个字在第几秒唱」。
我们用 LRC 的行级时间戳直接就拿到了——**精度低一些（行级 vs 词级），
但零模型依赖、零 GPU 成本**。

### 10.3 社区的经验怎么用到我们身上

**（1）soft-CE 损失** —— 直接可用，代码在 `scripts/joint.py:68`，
近邻表我们已经有了。改 `make_semantic.py` 的训练脚本时抄这段就行。

**（2）NAR 当老师的无标签训练** —— 这是最值得抄的。
我们如果想在真实音频上训自己的 head，不需要官方 token 标签，
可以用 `scripts/teacher_train.py` 的思路。

**（3）音频域损失** —— 见 `RESEARCH_NOTES.md` §9.2 的指标表。
社区证明了 **LTAS 跟听感走、mel L1 不跟**，
这直接决定了我们评测该用什么指标。

**（4）"latent loss 不跟听感"这条教训，对我们的 NAR LoRA 训练同样适用。**
如果我们要训 NAR LoRA，别只盯 flow loss。

### 10.4 我们**没有**的东西（缺口）

| 缺口 | 状态 |
|---|---|
| 训自己的 head | ❌ 我们只做推理 |
| NAR LoRA 训练 | ❌ 我们只用官方权重 |
| 歌词光标（lyric cursor） | ❌ 没做（但我们的 LRC 有时间戳，是天然的半成品） |
| AR LoRA（歌手风格） | ❌ 没做 |
| LTAS 实现 | ❌ 没做（社区也没放代码） |

---

## 11. 建议的动手顺序

按「投入产出比」排的：

| # | 做什么 | 成本 | 产出 |
|---|---|---|---|
| 1 | 用 v9 head 把自己的歌 tokenize 一下 | 半小时 | 感受一下 19% top-1 是什么概念 |
| 2 | 官方 YuE2 + `nar_lora_joint_v9` 生成一首歌 | 一小时 | 听到真实录音渲染出来是什么样 |
| 3 | 读 `scripts/joint.py:68` 的 soft-CE | 半小时 | 理解近邻软标签 |
| 4 | 读 `scripts/joint.py:76-88` 的 flow_loss + straight-through | 一小时 | 理解「NAR 当老师」 |
| 5 | 自己实现 LTAS | 半天 | 补上社区没放的代码，能自己选型 |
| 6 | 照着 `scripts/joint_v6.py` 的 `spec_loss`/`aux_loss` 做一个音频域评估 | 一天 | 能判断「这次改动有没有让音频更好」 |
| 7 | 训自己的 head（soft-CE + minted 语料） | 几天 | 真正的技术空间 |
| 8 | 训 NAR LoRA（真实音频域） | 几天 | 让解码器渲染真实素材 |
| 9 | AR LoRA + 歌词光标 | 一两周 | 「一句话生成歌手风格歌曲」 |

> **第 5、6 步是我们目前最大的缺口**，也是 `RESEARCH_NOTES.md` §8.1
> 「先别急着 mint 20 万」的原因之一：
> 在没有 LTAS、没有音频域评估的情况下，
> 你**无法判断**多出来的数据到底有没有让模型变好。

---

## 附录 A：术语表

| 术语 | 意思 |
|---|---|
| **AR / NAR** | 自回归 / 非自回归。AR 逐 token 写；NAR 一次性把 token 序列映射成 latent |
| **语义 token** | 32,768 选一的离散码，每 40 ms 一个，是 AR 和 NAR 之间的接口 |
| **latent** | VAE 的连续表示，每帧 64 维，每帧 40 ms |
| **flow matching** | NAR 用的训练目标：学一个速度场，把噪声线性插值到 latent |
| **LoRA** | 低秩增量：只训 `W += B@A` 两个小矩阵，base 冻结 |
| **straight-through** | 前向用 argmax（不可导），反向用 softmax 梯度 |
| **instance norm** | 逐轨逐维标准化，消除响度/母带差异 |
| **soft-CE / 近邻软标签** | 把 25% 的 CE 权重分给真码的 16 个语义近邻 |
| **LTAS** | Long-Term Average Spectrum，长时平均谱——衡量「制作指纹」的差异 |
| **lyric cursor** | 逐词的演唱时间戳，用来教模型「什么时候唱哪个字」 |
| **forced alignment** | 强制对齐：把已知文本对齐到音频的时间轴上 |
| **minted** | YuE2 自己生成的音频（社区语料的主体） |
| **cot** | Chain-of-Thought 模式：`off` / `melody` / `full` |

## 附录 B：本地已核对的记录

| 项 | 值 | 核对方式 |
|---|---|---|
| head 张量数 | **103** | `safetensors.safe_open` 实测 |
| head 参数量 | **42,817,024**（输出层占 39%） | 同上，逐张量累加 |
| head metadata | `pair_with: nar_lora_joint_v9`、`instnorm=true` | 同上 |
| 架构 | 8 层 / d=512 / heads=8 / ffn=2048 / norm_first / gelu / 512 帧窗 | metadata + 源码 |
| 近邻表形状 | `(32768, 16)` int32 / float32，cos ∈ [0.097, 0.618] | `numpy.load` 实测 |
| 近邻表一致性 | 我们 `training/assets/` 与社区 `assets/` **逐字节相同**（md5 一致） | md5sum |
| 本机精度 | top-1 **17.62%** / top-1-or-近邻 **30.86%** | `RESEARCH_NOTES.md` §6 |
| LTAS 是否在代码里 | **不在**（`scripts/` 全文检索无匹配） | ripgrep |
| 脚本总量 | 16 个 `.py` + 1 个 `.sh` + 1 个 `.md`，共约 1,235 行 | `wc -l` |

---

## 相关文档

| 文档 | 内容 |
|---|---|
| [`generate_label.md`](generate_label.md) | 打标签的完整操作手册（我们的六步流程） |
| [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) | 研究结论、scaling 曲线、优先级判断 |
| [`plan.md`](plan.md) | 整体计划 |
