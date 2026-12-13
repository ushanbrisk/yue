# YuE2 训练标签生成手册

> 这份文档只讲一件事：**怎么从原始音频（mp3/flac/wav）生成 YuE2 训练所需的标签**。
> 训练架构、loss 设计、分布式策略见 [`plan.md`](./plan.md)；本文件是 plan.md §5.5「数据管线」的展开版。
> 文中所有命令都已在本机跑通，脚本在 [`scripts/`](./scripts/)。
> 想直接复现社区那套（社区 head + NAR LoRA + AR LoRA）的可执行步骤，见 [`training_steps.md`](./training_steps.md)。

---

## 0. 速查表（先看这页）

| 标签 | 用什么模型 | 本地是否已有 | 产出文件 | 运行环境 |
|---|---|---|---|---|
| **ABC 乐谱** | `m-a-p/SheetSage2` | ✅ 已下载 | `score.abc` | `.venv-sheetsage2` |
| **声学 latent** | `m-a-p/YuE2-Vae`（**encoder**，不是 decoder） | ✅ 已下载 | `latent.npy` `[T,64]` float32 | conda `yue2` |
| **semantic token** | `m-a-p/MERT-v2-FullSong` + 社区 head | ⚠️ MERT 已有，head 需下载一次 | `semantic.npy` `[T]` int32 | conda `yue2` |
| **逐首文本条件** | NetEase LRC + `score.abc` 里读出的调速/调性 | ⚠️ 需要联网 | `text.json` | conda `yue2` |
| **文本前缀** | 无需模型，用 `yue2.protocol.token_prefixes` | ✅ 本仓库 | `prefix_off/melody/full` | conda `yue2` |

一句命令串起来（**注意 ABC 那步要换解释器**）：

```bash
S=/home/luke/distributed_machine_learning/YuE
Y=/home/luke/miniconda3/envs/yue2/bin/python
S2=$S/.venv-sheetsage2/bin/python

# 0. 索引原始音频 -> labels/<song_id>/meta.json
$Y $S/training/scripts/prepare_audio.py --src /path/to/music --out $S/training/data/labels

# 1. ABC（必须在 .venv-sheetsage2 里跑；首次需要联网）
$S2 $S/training/scripts/make_abc.py --labels $S/training/data/labels --task melody

# 2. 声学 latent
$Y $S/training/scripts/make_latents.py --labels $S/training/data/labels --device cuda

# 3. semantic token（首次会自动下载社区 head）
$Y $S/training/scripts/make_semantic.py --labels $S/training/data/labels --device cuda

# 4. 逐首 style / lyrics -> labels/<song_id>/text.json（联网抓 LRC）
$Y $S/training/scripts/make_text_conditions.py --labels $S/training/data/labels \
    --index $S/training/data/song_index.jsonl --cache $S/training/data/text_cache

# 5. 校验 + 打包成训练 manifest
$Y $S/training/scripts/build_dataset.py --labels $S/training/data/labels \
    --out $S/training/data/manifest.jsonl --require-abc --require-text
```

> 三个模型脚本（`make_abc` / `make_latents` / `make_semantic`）都支持 `--limit N` 做小批量试跑；
> 单首失败不会中断整批（失败原因写进 `*_error.json`）。

### 0.1 名词速查（全文通用，先扫一眼）

| 词 | 意思 |
|---|---|
| **AR** | Autoregressive，自回归。一个字一个字往外吐（stage 1/2） |
| **NAR** | Non-Autoregressive，非自回归。一次吐一整段（stage 3） |
| **VAE** | Variational AutoEncoder。一个"波形 ↔ 连续向量"的编解码器（stage 4） |
| **cot** | Chain-of-Thought，YuE2 里指**推理时让模型先规划乐谱再写音**的模式。三档：`off`（不规划）/ `melody`（只规划旋律）/ `full`（规划旋律+和弦） |
| **prefix** | 送进模型的那段"开头"。在 YuE2 里长这样：`[EOD] 文本 [ABC_START] ABC [ABC_END] [MUSIC_START] …` |
| **score dropout** | 训练时**随机把乐谱从 prefix 里抹掉**（社区默认 50 %）。目的是让模型既会"照着谱写"，也会"没谱也能写" |
| **帧 / frame** | 40 ms 的音频。25 帧 = 1 秒。semantic token 和 latent 帧是一一对应的 |
| **token id** | 一个整数编号。语义 token 的编号范围 0~32767 |
| **embedding** | 编号 → 向量的查表。模型的输入就是查表结果 |
| **mint** | 社区用语，指"让 YuE2 自己生成一首歌"（造数据） |

---

## 1. 为什么需要「打标签」这一步

你的推理流程是四段：

```
stage 1  lyrics + style      ──AR──▶  ABC token        （乐谱规划）
stage 2  lyrics + style + ABC ──AR──▶  semantic token  （"这 40ms 是什么音"）
stage 3  semantic token      ──NAR─▶  latent          （flow matching / ODE）
stage 4  latent              ──VAE─▶  波形            （解码）
```

（AR / NAR / VAE 三个缩写见 §0.1 名词速查。）

训练时，这四段的**真值**必须有人提供。推理时 stage 1/2 由模型自己生成（自回归），stage 3/4 由模型回归/解码。
但训练时：

- stage 1 需要**真值 ABC**（teacher forcing），否则模型学不会"写谱"；
- stage 2 需要**真值 semantic token**，否则模型学不会"写音"；
- stage 3 需要**真值 latent**（NAR 的回归目标），这个**官方有工具**（`YuE2-Vae` 的 encoder）；
- stage 4 只是解码，训练时不需要。

所以你手上有几万首 mp3 时，需要的正是：

```
mp3 ──[SheetSage2]──────────▶ ABC 乐谱       (stage 1 的标签)
mp3 ──[MERT-v2 + 社区 head]──▶ semantic token (stage 2 的标签)
mp3 ──[YuE2-Vae encoder]────▶ latent         (stage 3 的标签)
```

**这三个工具就是你要找的"抽取 abc / semantic token 的工具"。** 其中两个是官方发布的（SheetSage2、YuE2-Vae），
第三个官方**没有**发布（详见 §3），用社区 head 替代。

---

## 2. 先分清三个 tokenizer（最容易踩的坑）

YuE2 里有三个名字都像「tokenizer」的东西，输入输出完全不同：

| 名字 | 输入 → 输出 | 推理时用吗 | 官方发布了吗 | 在本项目里干什么 |
|---|---|---|---|---|
| **文本 BPE**（Qwen3 tiktoken） | 文本 → id `0..151642` | ✅ 用 | ✅ 用 | 把 style/lyrics/ABC 变成 token |
| **VAE encoder**（`YuE2-Vae`） | 波形 → 连续 latent `[T,64]` @25 Hz | ✅ 用 | ✅ 用 | 提供 NAR 的回归目标；推理时反过来 decode |
| **semantic tokenizer**（MERT2 + CVQ-VAE） | 波形 → 离散 id `[T]`，32,768 码本 | ❌ **不用** | ❌ **没发布** | 提供 stage 2 的离散标签 |

三个澄清：

**① `YuE2-Vae` 不是 semantic tokenizer。**
它输出的是连续的 64 维向量，semantic tokenizer 输出的是离散编号。
`src/yue2/modeling_vae.py:496` 里官方自己写着
*"This audio VAE is not the unreleased semantic audio tokenizer"*。
细节见 §3.1。

**② semantic tokenizer 推理时完全用不到。**
推理时 stage 2 是模型**自己吐出**那串离散编号的，用不着"从音频抽编号"这个工具。
它只在**准备训练数据**时需要：给真实音频打上标签。

**③ 三者的帧率必须一致。**
都是 25 Hz，也就是 **1 个 semantic token = 1 个 latent 帧 = 40 ms**。
这是整个数据管线唯一但致命的硬约束（详见 §7）。

---

## 3. semantic token：官方只发布了一半，社区补上后半截

> 这一节是全文最需要讲清楚的地方，因为它是唯一**官方没给工具**的标签。

### 3.1 把「官方 semantic tokenizer」拆成两半

这个工具要做的事是：**把一段波形变成一串编号**（每 40 ms 一个编号，范围 0~32767）。

官方论文里它是这么做的，分两步：

```
波形
 │
 ├─ 第 1 步：MERT-v2 特征提取器
 │     每 40 ms 吐出一个 1024 维的向量，描述"这段声音长这样"
 │     → ✅ 权重开源了：m-a-p/MERT-v2-FullSong
 │
 └─ 第 2 步：CVQ-VAE + 一个 32,768 条的码本
       把 1024 维向量换成"离它最近的那条码本条目的编号"
       （比如判定为"第 4310 号"）
       → ❌ 权重从来没发布过
```

> ⚠️ 常见误解：`YuE2-Vae` 是第 3 步的东西（波形 ↔ 连续向量），
> **不是**第 2 步（波形 → 离散编号）。`src/yue2/modeling_vae.py:496` 里官方自己写着
> *"This audio VAE is not the unreleased semantic audio tokenizer"*。

### 3.2 「head」是哪个词

英文里 head = 「头」，指**接在大模型后面、只干最后一步的小网络**。

所以「社区 head」= **社区自己训了一个小网络，替掉上面那个没发布的第 2 步**。
前面 MERT 那一步社区直接用官方的，没动。

来自 `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`（唯一公开的 repo，
但它内部**同时带 v4 / v5 / v8 / v9 四个 head** + 全部 NAR LoRA + 全部脚本）：

```
波形 (24 kHz mono)
  └─ MERT-v2-FullSong, hidden_states[20]        → [T, 1024]   (25 Hz)
       └─ per-track / per-dim instance norm      (x-mean)/(std+1e-5)
            └─ Linear(1024 → 512)
                 └─ + 位置编码 (512 帧窗口)
                      └─ TransformerEncoder × 8  (d=512, heads=8, ffn=2048,
                                                   norm_first=True, gelu)
                           └─ LayerNorm
                                └─ Linear(512 → 32768)
                                     └─ argmax → 1 个 semantic code / 40 ms
```

窗口解码：窗口 512 帧，步长 256，首尾各 trim 128 帧（和社区 `ar_prep.py` 完全一致）。

### 3.3 第 2 步没发布，社区怎么训出替代品？

答案：**靠 YuE2 自己生成的歌。**

让 YuE2 生成一首歌时，它的内部流程是：

```
歌词+风格 → AR 分支 → semantic token（官方口径，一字不差）
                        ↓
                     NAR 分支 → latent → VAE → 音频
```

所以**每首自产歌天然带着一对数据**：(音频, 官方 semantic token)。

社区拿这 14,547 首自产歌（`Mothersuperior/yue2-minted-corpus`，已公开）来训 head：

```
给 head 看：MERT(自产歌的音频)      →  教它输出：自产歌的官方 token
```

训完之后，再把 head 用到**真实录音**上。

> 这也解释了一件事：**这个 head 的能力上限就卡在 ~19 %**。
> 即使在它见过的自产歌上（in-distribution），准确率也只有 18.9 %（社区报的），
> 本机实测的官方生成歌上是 **17.6 %**，两者一致。
> 也就是说——**它不是"域外泛化差"，而是"这个离散编号本来就很难从特征里预测准"**。
> 32768 个码子里挑一个，特征上一点点差别就可能是完全不同的编号。

### 3.4 「32,768 官方 id 空间」是什么意思 —— 这才是重点

这是最容易被跳过、但决定一切的一句话。

社区这个 head 预测出来的编号，**和官方那个没发布的 tokenizer 用的是同一张编号表**：

```
编号 4310 → 官方那儿的含义是「小调三度」
         → 社区 head 这儿的含义也必须是「小调三度」
```

**这一点是社区刻意做到的**（README 明确说 "32,768 YuE2 semantic codes"，是对齐官方口径的）。

**为什么这件事决定成败：**

- 如果社区自己重新定义了一套编号（自己的码本），那 17.6 % 这个数字**毫无意义**——
  整套链路跟官方对不上，训完也没法用。
- 正因为编号含义一致，这 17.6 % 才有意义：
  - 这些 token 可以**直接喂进官方模型的 embedding 表**（官方 embedding 表的 32768 行就是按这个编号排的）；
  - 错的那些里，约 40 % 是官方码本里的**近邻**；
  - 社区的原话：*"near-miss codes render almost identically"* ——
    **差一点点的编号，最后解码成音频听感几乎一样**。

**所以"带噪标签"的意思是**：不是"给你一堆乱码"，
而是"给你一堆**官方编号空间里、位置大致正确、但具体到每一个格子经常认错**的标签"。

### 3.5 精度（重要，影响你怎么用这份标签）

在**本机实测**（用官方生成的歌 `/output/song/` 的 `semantic.npy` 当 ground truth）：

| head | top-1（完全一样） | top-1 或"官方码本最近邻" |
|---|---|---|
| v9（本地实测） | **17.6 %** | **30.9 %**（其中 13.3 % 是最近邻但不完全一样） |
| v4（社区报告） | 16.1 % | — |
| v5（社区报告） | 18.9 % | 34.1 %（top-5 45.0 %） |

> **「最近邻」要用社区给的表**，不能简单用「编号 ±1」——官方码本的 32,768 个编号**不按相似度排序**，
> 编号挨着不代表音色挨着。正确的表在社区 repo 的 `weights/assets/` 里，
> 本仓库已复制了一份到 `training/assets/sem_nbr_idx.npy`（32768×16 的最近邻 id）
> 和 `training/assets/sem_nbr_cos.npy`（对应余弦相似度）。

#### 社区自己的 scaling 曲线：精度和数据量的关系

上表那个 18.9 % 不是偶然。社区 README 给了自己训出来的全部 head：

| head | 训练曲目数 | 步数 | top-1 | top-5 | top-1 或近邻 |
|---|---|---|---|---|---|
| v4 | 4,765 | — | 15.9 % | 39.2 % | 30.9 % |
| v5 | 14,547 | 30,000（AdamW lr 5e-4, cosine） | **18.9 %** | 45.0 % | **34.1 %** |
| v6 | 14,547 | joint, AUX_W=0.3 | 18.8 % | — | — |
| v7 | 14,547 | joint, AUX_W=1.0 | 18.7 % | — | — |
| v8 | 14,547 | joint, AUX_W=2.0 | **19.0 %** | — | — |
| v9 | 14,547 | joint, AUX_W=4.0 | 18.7 % | — | — |

**数据 ×3.05 → top-1 只 +3.0 个点。** 按 log-linear 拟合是 **6.19 点/decade**：

```
log10(200000 / 14547) = 1.138 decade
预测 top-1 ≈ 18.9 + 6.19 × 1.138 ≈ 25.9 %      ← 实际大概 22~25 %（scaling 会衰减）
```

**所以「多 mint 20 万首」只值大约 +5 个点 top-1，而且不是当前最大的杠杆。**
真正卡住的是**真实音频域**——社区在这条轴上只有 128 首真实歌（3 个艺术家），
比 minted 域少 100 倍。完整论证见 [§9](#9-拿到标签之后三条下游训练路线)，
待办与实验计划见 [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md)。

> ⚠️ v4→v5 同时改了数据量和优化器/步数，那 3 个点不能全归给数据。
> 要拿到干净的曲线必须自己跑受控实验（`RESEARCH_NOTES.md` §4.1）。

#### 为什么精度有个天花板（改不了的部分）

社区 head 在 **minted 音频**上——也就是「答案本身的渲染」，最理想的设定——也只有 19 %。
原因是 VAE decoder 是有损的：喂给它 code X，渲染出音频 A，官方 tokenizer 跑 A 得到的可能不是 X。
**head 只能从 A 里恢复「最像 X 的那个码」，信息本身就不全。**

README 原话：*"near-miss codes render almost identically"*（差一点的码渲染出来几乎一样）。
→ **这跟数据量无关**，加数据撞的是这层天花板。

### 3.6 两个分支对 token 噪声的耐受度不一样

> ⚠️ **更正（2026-12-11）**：本节早先写成「AR 不能用社区 token」，**说过头了**。
> 事实是：**社区自己就在用社区 head 出的 token 训 AR LoRA**
> （`ar_prep.py` 原文：*"Artist tracks: tokens from the joint_v1 head.
> Minted: true semantic tokens."*），前提是配 **minted 正则包**做 50/50 混合、
> 并且**只训 ≤1500 步**（README：*"past ~1,500 steps the model memorises the songs"*）。
> 下面是更准确的版本。

两个分支的训练目标根本不是一回事。

**NAR（第 3 步）：回归题，输入有点糊没关系**

```
输入：semantic token（当作条件）  +  噪声 + 时间 t
输出：latent（连续向量）
目标：和 VAE.encode(真实音频) 的结果做 MSE
```

这里**标签是 latent，它是精确的**（就是把真实音频过一遍 VAE encoder，没有任何近似）。
semantic token 只是**条件**，条件糊一点，模型照样能回归出正确的 latent。

> 类比：给你一张**略微模糊**的参考图，让你画一张精确的目标图。参考图糊一点没关系。

社区 v4/v5/v6 全都是这么训的。

**AR（第 2 步）：分类题，答案错了就是错了**

```
输入：文本 + ABC
输出：下一个 semantic token
目标：交叉熵（标准答案只有一个）
```

这里 **semantic token 本身就是标准答案**，而 82 % 的帧答案是错的。

后果不是"训练效果差一点"，而是**模型会照着脏标签学统计规律**：

> 你告诉模型"这首歌的第 100 帧该唱 X"，但真实答案是 Y。
> 模型老老实实地把概率质量挪到 Y 上。

**但这不等于"AR 完全不能用社区 token"**——只要加两个约束就能用，这也是社区的实际做法：

| 约束 | 做法 | 为什么 |
|---|---|---|
| **混入干净数据** | 50% minted 真 token + 50% 社区 head token | 防止模型学出一套「不存在的 token 语法」 |
| **限制训练步数** | rank-64 LoRA，**≤1500 步**（社区选 step 800） | 再训就变成背谱（memorises the songs） |

社区的 AR LoRA 配方（`ar_lora_cursor.py`）：
`SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200 python ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08`
→ rank=64 / 步数=1600 / 真实歌手占比=0.5 / 权重衰减=none / lr=1e-4 / **lyric-cursor 权重=0.08**。

> lyric-cursor：先用 Demucs 分离人声，再用 MMS 强制对齐把歌词对齐到具体音符，
> 作为额外监督信号（权重 0.08）。这个信号是社区独有的，比纯 token CE 信息量大得多。

这就是 plan.md 里路线 A / B 分工的由来：

| | 语义 token 哪来 | 学什么 |
|---|---|---|
| **路线 A（自产）** | 模型自己产的，**100 % 干净** | AR 该学的"token 语法" |
| **路线 B（真实音频）** | 社区 head，**带噪** | NAR 该学的"真实音色" |

**两条都要用。** A 教模型"怎么写出一串合法的 token"，B 教模型"这串 token 渲染出来是什么声音"。

### 3.7 一句话总结

```
mp3 ──[SheetSage2]───────────▶ ABC 乐谱        ✅ 官方工具，质量好，格式和 YuE2 完全兼容
mp3 ──[YuE2-Vae encoder]────▶ latent          ✅ 官方工具，精确
mp3 ──[社区 head]───────────▶ semantic token  ⚠️ 带噪 17.6%，主要用来训 NAR
```

**semantic token 想干净？只有一条路：让 YuE2 自己生成歌**（路线 A），
然后用**它自己吐出来的 token** 当标签 —— 那个 100 % 对齐，因为那就是官方口径。
社区的 `minted-corpus` 已经给了 4,732 首现成的自产歌（每首含 `semantic.npy` / `latent.npy` / `score.abc`），
**不用自己跑 mint**。

---

## 4. 需要准备哪些文件

每首歌在 `labels/<song_id>/` 下长这样：

```
labels/demo_song/
├── meta.json        # 源音频路径 / 时长 / 是否无损        ← prepare_audio.py
├── score.abc        # ABC 乐谱文本                        ← make_abc.py
├── abc.json         # 本次转谱用的 task/prompts/警告
├── latent.npy       # float32 [T, 64]                     ← make_latents.py
├── latent.json      # 形状 / dtype / 来源
├── semantic.npy     # int32   [T]，取值 0..32767           ← make_semantic.py
├── semantic.json    # 形状 / id 范围 / 来源
└── text.json        # 逐首 style / lyrics / 歌词时间轴      ← make_text_conditions.py
```

`text.json` 长这样：

```json
{
  "song_id": "101394",
  "style": "bar, jazzy, late night, vocal, 88 bpm, key D",
  "lyrics": "[Verse]\n月 冷冷拖长了 寂寞身影\n...",
  "lyric_lines": [{"start": 44.74, "end": 53.57, "frame_start": 1118,
                   "frame_end": 1339, "text": "月 冷冷拖长了 寂寞身影"}],
  "meta": {"netease_id": "101394", "category": "酒吧", "artist": "胡夏",
           "tempo": 88.0, "key": "D", "has_vocal": true,
           "lyrics_source": "netease_lrc", "style_source": "category+abc"}
}
```

`lyric_lines` 的 `frame_start` / `frame_end` 用的是 **25 Hz**——也就是 semantic token 的帧率，
可以直接索引 `semantic.npy`，用来做社区那套 **lyric-cursor** 监督（见 §3.6）。

然后 `build_dataset.py` 把它们合成训练用的 `manifest.jsonl`（每行一首）。

> **注意**：脚本**不会复制音频**。`meta.json` 里存的是源文件的绝对路径。
> 这是故意的 —— 几万首歌拷贝一份就是几百 GB（`/` 只剩 23 GB，`/ssd` 剩 147 GB）。
> 标签本身很小：latent 约 1.15 MB / 3 分钟，semantic 约 18 KB / 3 分钟。

---

## 5. 环境准备（两套，**不能混**）

SheetSage2 和 YuE2 的依赖互相冲突，必须用两个 Python 环境：

| 环境 | Python | torch | transformers | numpy | 用途 |
|---|---|---|---|---|---|
| conda `yue2` | 3.12 | 2.10.0+cu128 | 4.57.6 | 2.2.6 | `make_latents` / `make_semantic` / `build_dataset` |
| `.venv-sheetsage2` | 3.11 | 2.8.0+cu126 | 4.45.2 | **1.24.3** | `make_abc` |

### 5.1 conda `yue2`（已就绪）

```bash
Y=/home/luke/miniconda3/envs/yue2/bin/python
$Y -c "import torch,transformers,numpy;print(torch.__version__,transformers.__version__,numpy.__version__)"
# torch 2.10.0+cu128 transformers 4.57.6 numpy 2.2.6
```

MERT-v2 的 remote code 需要 `torchaudio`（已装 2.10.0+cu128）：
```bash
/home/luke/miniconda3/envs/yue2/bin/pip install torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128
```

### 5.2 `.venv-sheetsage2`（本机已建好）

SheetSage2 的 `requirements.txt` 钉死 `numpy==1.24.3`，**1.24.3 没有 cp312 wheel**，所以必须 Python 3.11：

```bash
cd /home/luke/distributed_machine_learning/YuE
/home/luke/miniconda3/envs/noteshub/bin/python3.11 -m venv .venv-sheetsage2
.venv-sheetsage2/bin/pip install torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126
.venv-sheetsage2/bin/pip install -r /ssd/.cache/huggingface/hub/models--m-a-p--SheetSage2/snapshots/*/requirements.txt
```

> ⚠️ 用 Python 3.12 建这个 venv 会失败（numpy 1.24.3 源码编译不过）。
> 本机已经建好了，直接用 `.venv-sheetsage2/bin/python` 即可。

### 5.3 模型文件位置

全部在 `/ssd/.cache/huggingface/hub`（脚本用 `HF_HOME` 环境变量定位，默认就是这个路径）：

```
models--m-a-p--YuE2-3B/           # 3B 主模型 + qwen.tiktoken 文本 tokenizer
models--m-a-p--YuE2-Vae/          # 声学 VAE（encoder + decoder）
models--m-a-p--SheetSage2/        # ABC 转谱模型（含 modeling 代码）
models--m-a-p--MERT-v2-FullSong/  # 语义 head 的上游特征提取器（3 个 revision 都在缓存里）
models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/
    snapshots/e2e63d859.../tokenizer_head_joint_v9.safetensors   # 社区 head（已缓存）
```

社区 head 首次运行会自动下载（`hf_hub_download`）。想换版本就设环境变量：

```bash
export YUE2_SEMANTIC_HEAD=tokenizer_head_joint_v8.safetensors   # 或 v5 / v4
```

---

## 6. 六步操作详解

### Step 0 — 索引原始音频：`prepare_audio.py`

```bash
$Y training/scripts/prepare_audio.py --src /path/to/music --out training/data/labels
```

- 递归扫描 `--src` 下所有音频，写 `labels/<song_id>/meta.json`（源路径、采样率、声道、时长、是否无损）。
- **默认拒绝有损源**（mp3/ogg）。原因：社区把生成结果里的高频「veil」追溯到 MP3 源，
  压缩伪影一旦被学进去几乎无法去除。要保留就加 `--allow-lossy`。
- `--min-seconds 30`（默认）：太短的曲子转谱没意义。
- song_id 会做字符清洗，保证符合 `SongRequest` 的 `^[A-Za-z0-9][A-Za-z0-9_.-]{0,179}$`。

输出示例：
```json
{"song_id": "demo_song", "source_path": "/tmp/lab_test/src/demo_song.flac",
 "source_format": "FLAC", "lossless": true, "sample_rate": 48000, "channels": 2,
 "frames": 7465056, "seconds": 155.52, "expected_latent_frames": 3888,
 "target_sample_rate": 48000}
```

### Step 1 — ABC 乐谱：`make_abc.py`（**必须在 `.venv-sheetsage2` 里跑**）

```bash
.venv-sheetsage2/bin/python training/scripts/make_abc.py \
    --labels training/data/labels --task melody
```

`--task` 三选一，和 YuE2 的 `cot` 模式对应：

| `--task` | prompts | melody_only | 对应 `cot` | 用途 |
|---|---|---|---|---|
| `melody`（默认） | `timestamp, downbeat_meter, structure, key, melody_full` | `True` | `cot="melody"` | **训练推荐**：score dropout 时 MELODY 段不带和弦 |
| `vocal` | `timestamp, downbeat_meter, structure, key, melody_vocal` | `True` | `cot="melody"` | 只要人声旋律 |
| `full` | `timestamp, downbeat_meter, structure, key, chord_full, melody_full` | `False` | `cot="full"` | 带和弦符号的完整谱 |

底层等价于官方 CLI：

```bash
python /ssd/.cache/huggingface/hub/models--m-a-p--SheetSage2/snapshots/*/infer.py \
    <audio> --output <dir> --melody-only --prompts timestamp downbeat_meter structure key melody_full
```

产出 `score.abc`（纯文本）+ `abc.json`（记录本次用的 task/prompts/warnings）。
转谱失败（`abc_error`）不会中断整批，会写 `abc_error.json` 并继续。

> **⚠️ 首次运行需要联网**。SheetSage2 的骨干是 MERT-v2，并且**钉死了具体 revision**
> （`base_model_revision = d8ba1c74...`）。本地缓存里只有 MERT-v2 的 `main` 分支，
> 所以第一次跑会去补下那个 revision（权重 blob 的 sha256 相同，通常只下几 MB 的配置文件）。
> 之后就能加 `--local-files-only` 全离线跑。
>
> 如果你的机器完全没网，就先手动把那个 revision 拉下来：
> `huggingface-cli download m-a-p/MERT-v2-FullSong --revision d8ba1c745e733b3908ce6ad16ebeb17ac7600a42`

#### SheetSage2 的输出格式和 YuE2 **完全兼容**（实测）

`score.abc` 的骨架和官方模型自己产出的 ABC **逐行同构**：

```
X:1                              ← 两边完全一致
T:
M:4/4
L:1/16
Q:1/4=88
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:D
% intro                          ← 结构标记也一致
V: Vocal
Z4|
V: Ins
...
```

所以 SheetSage2 的输出**可以直接**当 AR 分支的 `s` 标签，不需要任何格式转换。
唯一差别：`--task melody` 的谱里没有和弦符号，`--task full` 的谱里**有**行内和弦
（`"D"`、`"F#m7"`、`"A/C#"`）—— 和 YuE2 `cot="full"` 谱的写法一模一样：

```
% verse
V: Vocal
"D"d2d2d2d2d2A2f2c2|"F#m7"z12Bc3|"G"d2d2d4d2B2B2A2|"D"z12"A/C#"z4|
V: Ins
Z4|
```

> 结论：**`--task full` 的输出 = YuE2 `cot="full"` 的 ABC 方言；`--task melody` = `cot="melody"` 的方言。**
> 训练时按你要训的 `cot` 模式选 task。

#### 顺带白送的其他标签

SheetSage2 会在 `labels/<song_id>/sheetsage2/` 下写一整套中间产物（155 s 的歌约 408 KB）：

```
score.abc  melody.mid  melody_vocal.mid  melody_instrumental.mid
chords.mid  transcription.mid  playback.json  events.json  tokens.json
structure.lab  key.lab  beat.lab  downbeat.lab  chord.lab
melody_full.lab  melody_vocal.lab  melody_instrumental.lab
```

`structure.lab`（段落标签）、`key.lab`（调性）、`beat.lab`（节拍）都是**免费的辅助监督信号**，
以后想做结构条件生成或者用 key 做数据增强时直接拿来用，不用重新跑。

> **为什么 ABC 值得花这个代价**：AR 分支要学的就是"给定 lyrics+style 写出 ABC"。
> 没有真实谱当标签，这个能力就只能靠自产语料（路线 A）。真实谱的价值在于**结构多样性**和
> **真实的人写的旋律**，比模型自己写的谱更"活"。

### Step 2 — 声学 latent：`make_latents.py`

```bash
$Y training/scripts/make_latents.py --labels training/data/labels --device cuda
```

- 调用 `YuE2VAE.from_pretrained(snapshot("m-a-p/YuE2-Vae"), decoder_only=False)` 的 **encoder**。
- 输入：FP32 **立体声** `[B,2,S]` @ 48 kHz（单声道源会复制成双声道）。
- 输出：`[B,64,T]`，转置后存成 `[T,64]` float32。
- 分块编码（默认 60 s）以控制显存；**块长必须是 0.04 s 的整数倍**，否则帧数会漂移（脚本会直接报错）。
- **帧数公式**：`T = ceil(S / 1920)`（不是 `S // 1920`！encoder 会 pad `ceil(stride/2)`）。
  155.52 s → 3888 帧。脚本算完会核对，不一致直接 fail。

> **一个容易误解的点**：`output/song/latent.npy`（官方 `save_artifacts` 写的）**不等于**
> `VAE.encode(该音频)` 的结果。前者是 NAR 分支的回归目标，后者是重新编码的。
> 两者数值接近但不相等（实测平均绝对误差 ≈ 0.16，latent 值域约 [-5.8, 4.7]）。
> **训练 NAR 时应该用 `VAE.encode(audio)`**（这是官方 NAR 目标的定义：编码真实音频）。

### Step 3 — semantic token：`make_semantic.py`

```bash
$Y training/scripts/make_semantic.py --labels training/data/labels --device cuda
```

- 音频先 `resample` 到 **24 kHz 单声道**，再喂给 MERT 的 processor。
  ⚠️ **这一步顺序不能反**：把 48 kHz 当 24 kHz 喂进去，帧数会变成 7776 而不是 3888，
  top-1 直接掉到 0.1 %（这是实测踩过的坑）。
- MERT-v2-FullSong 取 `hidden_states[20]`，按 25 Hz 线性插值到**精确帧数**。
- per-track instance norm → 社区 head → 512 帧窗口 argmax（步长 256，首尾 trim 128）。
- 存成 int32，取值 `0..32767`（**模型内**的 `CODEC_OFFSET=151853` 是加在 embedding 索引上的偏移，
  磁盘上的 `semantic.npy` 不含这个偏移 —— 和官方 `save_artifacts` 的约定一致）。

实测输出（demo_song）：
```
demo_song: semantic (3888,) (155.5s)
semantic tokens done: 1 written, 0 failed
```
id 范围实测 `8 .. 32742`。

**怎么检查自己这份标签的质量**：社区把官方码本的最近邻表也放出来了
（本仓库 `training/assets/sem_nbr_idx.npy` + `sem_nbr_cos.npy`，32768×16）。
有了它你就能算"预测的编号和官方编号是不是至少差一个近邻"：

```python
import numpy as np
nbr = np.load('training/assets/sem_nbr_idx.npy')      # [32768, 16] 每个编号的最近邻
mine = np.load('labels/demo_song/semantic.npy')
off  = np.load('/home/luke/distributed_machine_learning/YuE/output/song/semantic.npy')  # 官方，当 ground truth

same = mine == off
near = np.array([off[i] in nbr[mine[i]] for i in range(len(mine))])
print('top-1        ', same.mean())
print('top-1 或近邻 ', (same | near).mean())
```

### Step 4 — 逐首文本条件：`make_text_conditions.py`

```bash
$Y training/scripts/make_text_conditions.py --labels training/data/labels \
    --index training/data/song_index.jsonl --cache training/data/text_cache
```

**为什么这一步不能省**：AR 分支学的是「给定 lyrics+style 写出 ABC / semantic token」。
如果整库共用一句 style，模型学到的是「无论条件是什么，输出都一样」——条件通道等于白给。
逐首条件是训练数据里**最便宜也最容易做错**的一环。

**输入**：一个索引文件，把 `song_id` 映射到 NetEase 歌曲 id 和歌单分类：

```jsonl
{"song_id": "101394", "netease_id": "101394", "category": "酒吧", "playlist_name": "深夜酒吧"}
```

`song_id` 如果本身就是纯数字（下载的文件名就是 `<netease_id>.mp3`），`netease_id` 可以省略。
索引从本地 `song_info_database/*.json`（22 万首/分类，含 `song_id`/`artist`/`album`/`category`/`playlist_name`）生成：

```bash
$Y -c "
import json,glob
with open('training/data/song_index.jsonl','w') as out:
    for path in glob.glob('/ssd/music/song_info_database/*.json'):
        for it in json.load(open(path)):
            out.write(json.dumps(it, ensure_ascii=False)+'\n')
"
```

**lyrics 怎么来的**：网易云的歌词接口公开、不需要登录：

```
GET https://music.163.com/api/song/lyric?id=<netease_id>&lv=1&kv=1&tv=-1
```

返回的 LRC 带逐行时间戳，脚本据此产出三样东西：

| 字段 | 内容 |
|---|---|
| `lyrics` | 纯歌词文本，一行一句 |
| `lyric_lines` | 逐行时间戳 + **25 Hz 帧号**（`frame_start` / `frame_end`） |
| `meta.lyrics_source` | `netease_lrc` / `none`（纯音乐）/ `failed` / `offline_uncached` |

> `lyric_lines` 会按**这首录音的实际帧数**截断——LRC 是整首歌的，
> 而你的音频可能只是片段，超出音频长度的行会被丢掉，边界行的 `frame_end` 会被夹住。
> 这样歌词文本和时间轴描述的是同一件事，也不会有帧号指向不存在的位置。

清理规则：

- **署名行剔除**（`作词 : 姚若龙` 这种）——那是元数据，不是歌词；
- **段落标记归一**：`(Verse 1)` → `[Verse]`，`(Chorus)` → `[Chorus]`，和 YuE2 的歌词格式一致；
- **NBSP 归一**：LRC 里用 ` ` 填充，BPE 会当成独立 token，统一换成普通空格；
- **无歌词的曲子** → `[instrumental]`（接口 `pureMusic=true` 的那些）。

**style 怎么来的**（按顺序拼）：

```
[全局前缀 --style_prefix] + [歌单分类映射的英文标签] + [vocal / instrumental]
+ [BPM bpm] + [key X]
```

分类 → 英文标签的映射表在脚本里的 `CATEGORY_STYLE`（31 个分类），
BPM / 调性 / 段落是从 **Step 1 已经产出的 `score.abc`** 里读的（`Q:1/4=88` → 88 bpm，`K:D` → key D），
**不用重跑任何模型**。示例输出：

```
"style": "bar, jazzy, late night, vocal, 88 bpm, key D"
```

> ⚠️ style 里**没有**「female vocal」这种性别标签——本地没有音频 caption 模型，
> 性别/音色只能靠人听或者另接一个 captioner。当前脚本给出的是**确定性可复现**的标签，
> 宁可少给也别给错的。

**缓存**：每个 NetEase 歌曲的响应都存进 `--cache` 目录（只留用得上的字段：
LRC 原文 + 歌名/歌手/专辑，约 1.8 KB/首），20 万首只抓一次，
之后加 `--offline` 可以完全离线重跑。

其它开关：`--workers`（并发数，默认 8）、`--limit N`（小批量试跑）、
`--dry_run`（只打印不落盘）、`--no_abc_signals`（不读 `score.abc` 的调速/调性）。

实测输出：

```
wrote 2 text conditions -> .../labels; 2 with lyrics, 0 without NetEase data
```

### Step 5 — 校验 + 打包：`build_dataset.py`

```bash
$Y training/scripts/build_dataset.py --labels training/data/labels \
    --out training/data/manifest.jsonl --require-abc --require-text --strict
```

校验项（任何一条不过就把这首歌写进 `<out>.rejected.json`）：

1. `len(semantic) == latent_frames` —— **最重要的一条**，差一个帧 latent 位置编码就整体错位；
2. semantic id 落在 `[0, 32768)`；
3. ABC token id 全部 `< 151643`（不能跑进特殊 token 区）；
4. latent 形状是 `[T,64]`；
5. `--require-text` 打开时，该首歌必须有 `text.json`，且歌词不是「取不到」
   （`lyrics_source` 不能是 `failed` / `offline_uncached`）——否则就是「没条件」的样本。

**style / lyrics 从哪来**：`labels/<song_id>/text.json`（Step 4 写的）优先。
`--style` / `--lyrics` 现在只是**兜底**，只对没有 `text.json` 的歌生效——
这样整库共用一句 style 的老坑就不存在了。manifest 里多一列 `text_source`
（`text.json` 或 `fallback`），用它统计有多少歌真的带上了逐首条件：

```bash
$Y -c "
import json,collections
c=collections.Counter(json.loads(l)['text_source'] for l in open('training/data/manifest.jsonl'))
print(c)
"
```

产出的 manifest 每行包含：

| 字段 | 说明 |
|---|---|
| `song_id` / `source_path` / `lossless` / `seconds` | 来自 `meta.json` |
| `style` / `lyrics` | 文本条件，来自该首歌的 `text.json`（逐首不同） |
| `text_source` | `text.json` 还是 `fallback`（没跑 Step 4 的歌） |
| `lyrics_source` | 歌词来源：`netease_lrc` / `none`（纯音乐）/ `failed` / `offline_uncached` |
| `abc` / `abc_ids` | ABC 原文与 token 序列 |
| `prefix_off` | `cot="off"` 的前缀（= score dropout 的形式） |
| `prefix_melody` | `cot="melody"` 的前缀（含 ABC） |
| `prefix_full` | `cot="full"` 的前缀（含 ABC） |
| `semantic` / `latent` | 两个 `.npy` 的路径 |
| `frames` / `audio_seconds` | 帧数 / = frames × 0.04 |
| `codec_offset` | 151853（模型内加这个偏移） |

**为什么存三种 prefix**：三种 `cot` 模式的 instruction 文本不同
（`INSTRUCTIONS["melody"]` ≠ `INSTRUCTIONS["full"]`），
所以 `"off"` 的 prefix **不是** "melody 的 prefix 去掉 ABC" —— 必须分别调
`protocol.token_prefixes` 生成。score dropout 训练（社区默认 `abc_dropout=0.5`）
需要 score-free 和 score-carrying 两种前缀并存。

实测（demo_song，1 首，`style="mandarin pop, female vocal"`，`lyrics="[Verse] hello world"`）：

```
accepted 1 songs -> /tmp/lab_test/manifest.jsonl; rejected 0
```
```
abc_ids       953      # SheetSage2 转出的 1261 字符 ABC
prefix_off     34      # = EOD + 文本 + ABC_START + ABC_END + MUSIC_START
prefix_melody 998      # = EOD + 文本 + ABC_START + ABC + ABC_END + MUSIC_START
prefix_full   997      # 同上，但 instruction 文本不同（少 1 token）
frames       3888
```

> `prefix_*` 的长度取决于 style/lyrics 的**文本长度**，不是固定值。
> 三个 prefix 必须**分别**调 `token_prefixes` 生成（instruction 文本不同，不能互相推导）。

> **训练时不要手拼前缀字符串**，一定调 `yue2.protocol.token_prefixes(request, tokenizer, abc_ids)`，
> 否则会漏 `EOD` / `ABC_START` / `ABC_END` / `MUSIC_START` 和结尾换行。

---

## 7. 硬不变量与常见坑

### 7.1 唯一但致命的约束：1 token = 1 frame = 40 ms

```
semantic.npy 的长度  ==  latent.npy 的行数  ==  ceil(音频采样点 / 1920)
```

差一个 token，NAR 的 latent 位置编码就整体错位，训练 loss 看着正常但生成结果全乱。

自检：
```bash
$Y -c "
import json,numpy as np
r=json.loads(open('training/data/manifest.jsonl').readline())
print(len(np.load(r['semantic'])), np.load(r['latent']).shape[0], r['frames'])
"
# 3888 3888 3888
```

### 7.2 坑位清单

| 坑 | 症状 | 正确做法 |
|---|---|---|
| 把 48 kHz 直接喂 MERT processor | 帧数 ×2，top-1 ≈ 0.1 % | **先 resample 到 24 kHz** |
| `S // 1920` 算帧数 | 少 1 帧 | `ceil(S / 1920)`（encoder 会 pad） |
| 分块编码块长不是 0.04 s 整数倍 | 帧数漂移 | 块长 × 48000 必须是 1920 的倍数 |
| semantic id 忘了减/加 offset | embedding 索引越界 | 磁盘存 `0..32767`，模型内加 `CODEC_OFFSET=151853` |
| `cot="off"` 的 prefix 手写 | 漏特殊 token | 调 `protocol.token_prefixes` |
| 用 `output/song/latent.npy` 当 NAR 目标 | 目标定义错 | 用 `VAE.encode(audio)` |
| MP3 当训练源 | 生成结果有高频「veil」 | 只用无损源 |
| 三种 cot 只存一种 prefix | score dropout 训不了 | 三种都存 |
| SheetSage2 离线跑但 MERT-v2 revision 不在缓存 | `LocalEntryNotFoundError` | 首次跑联网拉 `d8ba1c74...`，之后加 `--local-files-only` |
| 用 Python 3.12 建 `.venv-sheetsage2` | numpy 1.24.3 装不上 | 必须 Python 3.11 |
| 三个脚本用同一个解释器 | 依赖冲突 | ABC 用 `.venv-sheetsage2`，其余用 conda `yue2` |
| **整库共用一句 `--style`** | 条件通道等于白给，模型学成无条件生成 | 跑 Step 4 生成逐首 `text.json`，用 `--require-text` 兜底 |
| LRC 里的「作词 : 某某」进了歌词 | 模型开始唱词作者的名字 | `make_text_conditions.py` 已剔除署名行 |
| LRC 里的 NBSP（` `）没归一 | BPE 把每个空格当独立 token | 脚本已替换成普通空格 |
| 用 `mel L1` 评估 head 质量 | 和听感不相关，结论会错 | 看 **LTAS dB**（见 §9） |

### 7.3 帧率速查

| 量 | 值 | 来源 |
|---|---|---|
| 声学采样率 | 48,000 Hz | `YuE2-Vae` |
| MERT 输入采样率 | 24,000 Hz | `MERT-v2-FullSong` |
| 帧率 | 25 Hz | 所有 token/latent 都是 |
| VAE 下采样比 | 1920 = 48000/25 | `modeling_vae.py` |
| 文本词表边界 | 151,643 | `protocol.EOD` |
| ABC 特殊 token | 151,847 / 151,848 | `ABC_START` / `ABC_END` |
| 音乐特殊 token | 151,851 / 151,852 | `MUSIC_START` / `MUSIC_END` |
| semantic 偏移 | 151,853 | `CODEC_OFFSET`，码本大小 32,768 |
| latent 哨兵 | 184,621 / 184,622 / 184,623 | `LATENT_START/END/PAD` |
| 模型词表 | 184,704 | `VOCAB_SIZE` |

---

## 8. 三条数据路线：怎么选

完整论证在 `plan.md` §3.3，这里给结论和"为什么"。

| 路线 | 一句话说清 | semantic token 来源 | 对齐质量 | 成本 | 什么时候做 |
|---|---|---|---|---|---|
| **A. 自产** | **让 YuE2 自己写歌**，把它写的过程和结果存下来当语料 | **模型自己产的，100 % 对齐** | ⭐⭐⭐⭐⭐ | 每首 2–5 min GPU | 现在就要做，语料不够会卡住 AR |
| **B. 社区 head** | 用本文档的 6 个脚本处理**真实录音** | 社区 head，带噪但**同 id 空间** | ⭐⭐⭐⭐ | 一次前向，很便宜 | 现在就要做，**这是你手里 20 万首的用法** |
| **C. 自训 tokenizer** | 自己从零训一个"音频→编号"的模型 | 自己训 | ⭐⭐⭐⭐⭐（上限） | 论文级，**不建议** | 先别碰，见下面 |

**A 和 B 互补，不是二选一**：

- **A** 负责"**乐谱规划 + 风格**"：token 干净，适合训 AR（学 token 语法）。
- **B** 负责"**真实音色**"：NAR 的 latent 来自真实录音，**只有 B 能把真人的声音带进模型**。

（为什么这么分工，见 §3.6。）

社区的配方（`Mothersuperior` README）：AR LoRA 训练步数 **≤ 1500**；
新语料与 minted regularizer pack **50/50** 混合（防 token 语法崩塌）。

**路线 A 有现成资产，不用自己跑**：
`Mothersuperior/yue2-mothersuperior-minted-corpus`（4,732 首自产歌），
每首一个目录，含 `audio.flac` / `semantic.npy` / `latent.npy` / `score.abc` / `prefix.npy` / `plan.json`。

本仓库自己造路线 A 的命令：

```bash
$Y scripts/infer_yue2.py --style "mandarin pop, female vocal" \
    --lyrics "[Verse]\n..." --output_dir output --id my_song
# 或 --plan_only 只出乐谱
```

### 8.1 优先级：先别急着 mint 20 万

数据量**不是**当前最大的杠杆（§3.5 的 scaling 曲线给了证据）。按性价比排：

| 优先级 | 做什么 | 为什么 |
|---|---|---|
| ⭐⭐ | **先把 B 路线的标签做完**（本文档六步） | 20 万首真实录音已经躺在硬盘上，标签一次做完可以反复用 |
| ⭐⭐ | **真实音频联合训练扩容** | 社区只有 128 首真实歌，你有几万首——**这条社区没做过**，是最大的量级差距 |
| ⭐⭐ | **改 head 的输入表征** | 社区存了 MERT 的 4 层特征却只用第 20 层；多层拼接 / 加 VAE latent，几乎零成本 |
| ⭐ | **序列级解码（Viterbi）** | 现在是逐帧 argmax，直接针对那 9.3 % 的 token 重复率，社区没人做过 |
| ⭐ | **代理 codebook 空间** | 把「32768 路分类」变成「回归 + 最近邻匹配」，病态分类 → 良条件回归 |
| ⚪ | **mint 20 万** | 只值 +5 个点 top-1，且撞的是信息论天花板（§3.5） |

> **判定实验（半天 GPU）**：在现有 14,547 首上跑受控三组（2,000 / 5,000 / 14,547），
> 看 `minted_top1`、`top-1-or-neighbour` 和 **held-out 真实音频 NAR loss** 三条曲线什么时候平。
> **如果 top-1 还在涨但真实音频 loss 已经平了 → 继续加 minted 数据是纯浪费。**
> 详细计划见 [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) §4.1。

---

## 9. 拿到标签之后：三条下游训练路线

这份文档负责「标签对不对」，这一节负责「标签拿到之后能训什么、该看哪个指标」。

### 9.1 三条路线

| 组件 | 能不能训 | 社区的做法 | 关键超参 |
|---|---|---|---|
| **semantic head** | ✅ 这就是它本身 | `train_v2.py` / `joint_v6.py` | 8 层 Transformer，d=512，heads=8，ffn=2048，WIN=512 帧，dropout 0.1，norm_first，gelu；ALPHA=0.25，TAU=0.05 |
| **NAR 分支** | ✅ LoRA | `nar_lora_joint_v9` | rank-32，作用于 `nar_self_attn.{q,k,v,o}_proj` + `nar_mlp.{gate,up,down}_proj`（28 层）+ **`vae2llm`/`llm2vae` 全量替换**（不是 LoRA delta） |
| **AR 分支** | ✅ LoRA | `ar_lora_cursor.py` | rank-64，lr 1e-4，真实歌手:minted = 0.5，lyric-cursor 权重 0.08，**≤1500 步**（选 800） |
| **VAE** | ⚠️ 不建议 | 用 `Mothersuperior/YuE2-Vae-merge-0.666` | YuE2-Vae×0.666 + YuE2-Vae-legacy×0.334 的权重合并 |

**head 的训练目标（容易看漏）**：

```python
# joint.py:59
def soft_ce(lg, y):
    return ((1-ALPHA)*(-logp.gather(1,y[:,None])[:,0])         # 0.75 → 精确命中
          + ALPHA*(-(logp.gather(1,NB[y])*NW[y]).sum(1))).mean(1) # 0.25 → 16 个近邻，按 cos 软化
```

`NB` = `sem_nbr_idx.npy`（32768×16 最近邻 id），`NW` = `softmax(sem_nbr_cos.npy / 0.05)`。

**含义：训练时模型被明确要求把 25 % 的概率质量放到近邻上 → top-1 系统性低估 head 质量。
追 top-1 是追一个和训练目标不一致的数字。** 看 `top-1-or-neighbour` 更诚实。

### 9.2 评测指标：追 LTAS，不是 mel L1

| 指标 | 优先级 | 说明 |
|---|---|---|
| **LTAS dB**（长时平均谱距离 vs 原录音） | ★★★ | **社区实测：只有它跟着听感走**，mel L1 都不跟 |
| **held-out 真实音频 NAR loss** | ★★★ | `joint.py:evaluate()` 里现成有 |
| **token 重复率** | ★★ | 社区实测 9.3 % → 3.0 %（v5 联合训练的效果） |
| **top-1-or-neighbour** | ★★ | 和 soft_ce 训练目标一致，比 top-1 诚实 |
| **冻结探针 R²**（自建） | ★★ | 训个小 NAR：(伪 token) → 真 latent，测 R²。**连续、无噪声、适合当 scaling 曲线的 y 轴** |

**社区 v5→v9 的实测数据（128 首真实歌，minted 数据完全没增加）**：

| pair | 音频域 loss 权重 | NAR latent loss | minted top-1 | **LTAS dB** rock/metal/bass | mel L1 dB |
|---|---|---|---|---|---|
| v5 | 0 | 0.981 | 18.9 % | 1.56 / 2.07 / 2.27 | 4.36 / 4.59 / 4.44 |
| v6 | 0.3 | 0.981 | 18.8 % | 1.40 / 1.94 / 2.09 | 4.18 / 4.55 / 4.36 |
| v7 | 1.0 | 0.984 | 18.7 % | 1.44 / **1.28** / 1.92 | 4.50 / 4.54 / 4.39 |
| v8 | 2.0 | 0.983 | **19.0 %** | **1.28** / 1.75 / **1.84** | 4.28 / 4.49 / 4.51 |
| v9 | 4.0 | 0.984 | 18.7 % | **1.23** / 1.49 | 1.92 | 4.29 / 4.48 / 4.44 |

**latent loss 从 0.981 走到 0.984（几乎没动），但 LTAS dB 从 2.27 走到 1.92（听感明显变好）。**
README 原话：

> *"Token-choice errors (occasional out-of-tune notes) are unchanged by this loss; **that is a head-accuracy problem**."*
> *"Mel L1 **did not follow** the listening results, **LTAS did**."*

**换监督信号比加数据划算**——而这个 sweep 只用了 128 首真实歌。

### 9.3 社区仓库在哪

三个最关键的落点：

| 资源 | 链接 | 内容 |
|---|---|---|
| **主仓库** | `https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` | head v4/v5/v8/v9、NAR LoRA v4/v5/v8/v9、全部训练脚本。**唯一公开**的可运行端到端配方 |
| **数据集** | `https://huggingface.co/datasets/Mothersuperior/yue2-minted-corpus` | 4,732 首（正则包）/ 完整语料 14,547 首 |
| **独立替代配方** | `https://github.com/filliptm/ComfyUI-FL-YuE2/blob/main/docs/TRAINING.md` | "Joint Score" 配方（rank-32，lr 1e-4，KL 权重 0.2，score dropout 0.5），含在真实录音上训 NAR LoRA 的实验分支。**独立开发，可绕开硬编码路径** |

⚠️ 上游仓库已删除 `/finetune` 和 `/finetune_data` → 官方现在完全没有训练代码。
⚠️ 社区的 `joint_v6.py` 是**历史脚本**，README 明确说没适配 `ckpt_io`、路径硬编码在 `/workspace/...`、
发布时**没重跑验证过**——用之前要自己修路径并复现。

更多仓库见 §10，完整调研记录见 [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) §3。

---

## 10. 社区训练仓库（plan.md 里那些有价值的 repo）

| 资产 | 位置 | 用途 |
|---|---|---|
| **minted 语料 + regularizer pack** | `Mothersuperior/yue2-mothersuperior-minted-corpus` | 路线 A 的成品语料（4,732 首）+ 防崩塌正则包 |
| **tokenizer head + NAR LoRA + 全部脚本** | `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` | **唯一公开**的 tokenizer repo（内含 v4/v5/v8/v9 四个 head）。v5/v8/v9 单独开 repo 但返回 401 |
| **通用训练落点** | `ostris/ai-toolkit` PR #1042 | 最工程化的 LoRA 训练框架 |
| **配方最接近联合训练** | `Machinedelusion/ComfyUI-FL-YuE2` | `ai_toolkit_joint_v1` |
| **规模最大最成熟** | `leeQzz/Ruach-Studio` | 109,250 首 / 6,650 h；3×3090 实测 21.1 GB / 3.7 s/step |
| **完整 LoRA runbook** | `akbargherbal/maqamrock-yue2-lora-finetuning` | 逐行 YAML + 命令 + loss key 说明（含 `train_window_frames: 0` 这个关键改动） |
| **从推理反推训练** | `Starnodes2024`（HF） | NAR-only，3000 步 / lr 1e-4 / rank 32 / cosine EMA 0.999 / clip 10 s / 24 GB |
| **int8 convrot8 单文件权重** | `Comfy-Org/YuE2` | 低显存起手（base 权重只有几 GB） |
| **NF4 缓存权重** | `AcademiaSD/YuE2-3B-NF4-for-LoRA-Training` | 备选，7.3 GB |
| **深度生长权重** | `goldhub/YuE2-RS-FTW-4.6B` | 28 → 38 层，与训练无关但可做长上下文扩展的参照 |
| **多模态训练脚本** | `akashsuresh/ComfyUI-YuE2-Trainer` | 另一个训练实现 |

---

## 11. 脚本索引

| 脚本 | 作用 | 环境 | 幂等？ |
|---|---|---|---|
| `scripts/common.py` | 公共常量与工具（采样率、帧数公式、HF snapshot 定位、重采样） | 两个都行 | — |
| `scripts/prepare_audio.py` | 索引原始音频 → `meta.json` | 任意 | 是（同 id 覆盖） |
| `scripts/make_abc.py` | SheetSage2 → `score.abc` | **`.venv-sheetsage2`** | 是（`score.abc` 存在则跳过） |
| `scripts/make_latents.py` | VAE encoder → `latent.npy` | conda `yue2` | 是（`latent.npy` 存在则跳过） |
| `scripts/make_semantic.py` | MERT + 社区 head → `semantic.npy` | conda `yue2` | 是（`semantic.npy` 存在则跳过） |
| `scripts/make_text_conditions.py` | NetEase LRC + `score.abc` → 逐首 `text.json` | conda `yue2` | 是（`--cache` 命中不联网） |
| `scripts/build_dataset.py` | 校验 + 打包 → `manifest.jsonl` | conda `yue2` | 是 |

所有脚本都支持 `--limit N` 做小批量试跑（`make_abc` / `make_latents` / `make_semantic` / `make_text_conditions`），
单首失败不会中断整批（失败原因写 `*_error.json`）。

---

## 12. 快速验证（复制粘贴版）

```bash
S=/home/luke/distributed_machine_learning/YuE
Y=/home/luke/miniconda3/envs/yue2/bin/python
S2=$S/.venv-sheetsage2/bin/python
L=$S/training/data/labels

$Y $S/training/scripts/prepare_audio.py --src /tmp/lab_test/src --out $L
$S2 $S/training/scripts/make_abc.py --labels $L --task melody
$Y $S/training/scripts/make_latents.py --labels $L --device cuda
$Y $S/training/scripts/make_semantic.py --labels $L --device cuda
$Y $S/training/scripts/make_text_conditions.py --labels $L --cache /tmp/text_cache
$Y $S/training/scripts/build_dataset.py --labels $L --out $S/training/data/manifest.jsonl --require-abc
```

预期输出（demo_song，155.52 s）：

```
indexed 1 songs (0 lossy) into .../labels; skipped 0
demo_song: score.abc (1261 chars)
demo_song: latent (3888, 64) (155.5s)
demo_song: semantic (3888,) (155.5s)
wrote 1 text conditions -> .../labels; 1 with lyrics, 0 without NetEase data
accepted 1 songs -> .../manifest.jsonl; rejected 0
```

> 注意 `score.abc` 那行 —— `make_abc.py` 跑在 `.venv-sheetsage2` 里，
> `make_latents.py` / `make_semantic.py` / `make_text_conditions.py` 跑在 conda `yue2` 里，
> **不要用同一个解释器跑全部**。

跑的过程中会看到两条无害的 warning，可以忽略：

```
UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False ...
  self.enc = nn.TransformerEncoder(layer, HEAD_LAYERS)     # 社区 head 的结构，无影响
FutureWarning: `torch.nn.utils.weight_norm` is deprecated ...   # MERT remote code，无影响
```

---

## 13. 相关文件索引

| 主题 | 位置 |
|---|---|
| token 常量 / `token_prefixes` | `src/yue2/protocol.py:7-18` |
| 四阶段推理流程 | `src/yue2/pipeline.py:255-356` |
| VAE encoder 契约 | `src/yue2/modeling_vae.py:488-514` |
| 文本 tokenizer | `src/yue2/tokenization_yue2.py` |
| NAR / flow matching 细节 | `src/yue2/nar.py`、`src/yue2/sampling.py` |
| 训练↔推理对齐 15 条清单 | `plan.md` §4 |
| 路线 A/B/C 与社区资产 | `plan.md` §3.3–3.5 |
| 联合前向 / loss / 数据管线设计 | `plan.md` §5.2–5.5 |
| 研究结论 / scaling 曲线 / 下一步计划 | [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) |
| 社区 tokenizer head 到底做了啥（入门讲解） | [`community_tutorial.md`](./community_tutorial.md) |
| 复现社区做法（可执行步骤 / 路线 A-D / 故障排查） | [`training_steps.md`](./training_steps.md) |
