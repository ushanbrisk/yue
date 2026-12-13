# YuE2 训练研究笔记（2026-12-11）

> 这份文件记录**研究结论和下一步计划**。
> 操作步骤见 `generate_label.md`（那是「怎么做」，这里是「为什么这么做、接下来做什么」）。

---

## 0. 当前状态

| 事项 | 状态 |
|---|---|
| `training/generate_label.md`（打标签操作手册） | ✅ 已完成 |
| `training/scripts/` 6 个脚本（prepare_audio / make_abc / make_latents / make_semantic / make_text_conditions / build_dataset） | ✅ 已跑通（端到端 6 步全过） |
| `training/assets/sem_nbr_idx.npy` / `sem_nbr_cos.npy`（近邻表） | ✅ 已放进仓库 |
| 社区 head v9 本机复现精度 | ✅ 实测 top-1 **17.62%** / top-1-or-近邻 **30.86%**（和社区报的 18.7% / 34.1% 同量级） |
| §3.6「AR 不能用社区 token」 | ✅ 已更正（见 `generate_label.md` §3.6 的更正框） |
| 逐首 style / lyrics（`text.json`） | ✅ 已实现（`make_text_conditions.py`，网易云 LRC + `score.abc`） |
| 社区 tokenizer head 讲解 | ✅ `training/community_tutorial.md`（对着本地快照逐行核对过） |
| 复现社区做法的可执行步骤 | ✅ `training/training_steps.md`（路线 A–D + 磁盘/显存预算 + 15 条故障排查） |
| 本文件 | ✅ 新建 |

---

## 1. 核心结论：数据量不是瓶颈，真实音频域才是

### 1.1 社区自己的 scaling 曲线（README 原话）

| head | 训练曲目数 | 步数 | top-1 | top-5 | top-1 或近邻 |
|---|---|---|---|---|---|
| v4 | 4,765 | — | 15.9% | 39.2% | 30.9% |
| v5 | 14,547 | 30,000 (AdamW lr 5e-4, cosine) | **18.9%** | 45.0% | **34.1%** |
| v6 | 14,547 | joint, AUX_W=0.3 | 18.8% | — | — |
| v7 | 14,547 | joint, AUX_W=1.0 | 18.7% | — | — |
| v8 | 14,547 | joint, AUX_W=2.0 | **19.0%** | — | — |
| v9 | 14,547 | joint, AUX_W=4.0 | 18.7% | — | — |

**数据 ×3.05 → top-1 +3.0 个点。**

### 1.2 外推到 20 万

```
log-linear 拟合：6.19 点 / decade
log10(200000/14547) = 1.138 decade
预测 top-1 ≈ 18.9 + 6.19 × 1.138 ≈ 25.9%
```
**实际大概 22~25%（scaling law 会衰减）。**

⚠️ 注意：v4→v5 同时改了数据量和优化器/步数，所以那 3 个点不能全归给数据。
**要拿到干净曲线必须自己跑受控实验**（见 §4.1）。

### 1.3 为什么这条路会撞墙（三层原因，从「改不了」到「可改」）

**第一层：信息论上限（minted 和真实音频一样，改不了）**
- VAE decoder 是有损的：喂给它 code X，它渲染出音频 A；官方 tokenizer 跑 A 得到的是 X′，不一定等于 X。
  → **head 只能从 A 里恢复「最像 X 的那个码」，信息本身就不全。天花板 < 100%。**
- 官方 tokenizer 本质是个聚类决策（32768 个任意学出来的基底向量），音频只能近似定位。
- **决定性证据**：minted 音频**就是答案本身的渲染**（最理想的设定），head 也只有 19%。
  → 这说明 top-1 天花板远低于 100%，**与数据量无关**。
- README 原话：*"near-miss codes render almost identically"*（差一点的码渲染出来几乎一样）。

**第二层：表征不匹配（可以改，是真正的技术空间）**
- head 只吃 **MERT-v2 layer-20**（1024 维，25 Hz，逐轨 instance-norm）。
- 官方 tokenizer 的输入是什么？**没发布，不知道。** 如果它吃的是 mel / 别的层 / 别的 hop，layer-20 就缺信息。
- `extract_full.py` 其实存了 MERT 的 `[1,8,14,20]` **四层**，但 head 只用第 20 层（index 3）。
  → **75% 的特征存储是白存的**，而且多层拼接是个几乎零成本的 ablation。

**第三层：域间差距 + 监督强度（真实音频独有的，也是最大的可操作空间）**
- **音频分布差**：minted 音频 = VAE decoder 输出 → 干净、归一化、无混响、无底噪、无压缩痕迹、无编码伪影。
  真实音频 = 制作成品：麦克风位置、房间混响、压缩/限幅、母带、mp3/AAC 伪影。
  `instnorm` 只能拉平整体电平，拉不平频谱/时间特性。
- **监督强度差（这才是关键）**：
  - minted：有**精确的逐帧 CE 标签**，直接监督。
  - 真实音频：**根本没有官方 token 标签**，只能靠两个间接信号：
    1. **NAR-as-teacher**（`teacher_train.py`）：token → NAR → latent，跟真 latent 比 MSE
    2. **音频域 loss**（`joint_v6.py`，AUX_W）：token → NAR → latent → VAE decoder → 波形，跟**原录音**比 log-mel L1 + 多分辨率 STFT + 立体声宽
  - 而 NAR LoRA 同时在训 → **鸡生蛋**：早期教师本身很弱，梯度信号噪声大。
- **量级失衡**：head 的训练集 = 14,547 minted + **128 首真实歌**（3 个艺术家：rock / metal / bass music）。
  → **真实域比 minted 域少 100 倍。这就是真正的缺口。**

### 1.4 v5→v9 的关键证据（为什么「换监督信号」比「加数据」划算）

| pair | 音频域 loss 权重 | NAR latent loss | minted top-1 | **LTAS dB** rock/metal/bass | mel L1 dB |
|---|---|---|---|---|---|
| v5 | 0 | 0.981 | 18.9% | 1.56 / 2.07 / 2.27 | 4.36 / 4.59 / 4.44 |
| v6 | 0.3 | 0.981 | 18.8% | 1.40 / 1.94 / 2.09 | 4.18 / 4.55 / 4.36 |
| v7 | 1.0 | 0.984 | 18.7% | 1.44 / **1.28** / 1.92 | 4.50 / 4.54 / 4.39 |
| v8 | 2.0 | 0.983 | **19.0%** | **1.28** / 1.75 / **1.84** | 4.28 / 4.49 / 4.51 |
| v9 | 4.0 | 0.984 | 18.7% | **1.23** / **1.49** | 1.92 | 4.29 / 4.48 / 4.44 |

**latent loss 从 0.981 走到 0.984（几乎没动），但 LTAS dB 从 2.27 走到 1.92（听感明显变好）。**
README 原话：
> *"Token-choice errors (occasional out-of-tune notes) are unchanged by this loss; **that is a head-accuracy problem**."*
> *"Mel L1 **did not follow** the listening results, **LTAS did**."*

**而这个 sweep 只用了 128 首真实歌，且 minted 数据完全没增加。**

### 1.5 结论

> **20 万 minted 数据 ≈ +5 个点 top-1，不解锁新能力。**
> **真实音频联合训练 128 → 几千首，才是有量级差别的那条路（社区没做过）。**

---

## 2. 有了更好的 encoder 之后能做什么

### 2.1 YuE2 两个分支吃什么

```
文本(lyrics+style)
   ├─ AR 分支（自回归）──► ABC ──► semantic token ──┐
   │                                                ▼
   └───────────────────────────────────► NAR 分支（流匹配）──► latent ──► VAE decoder ──► 音频
```

### 2.2 能训什么

| 组件 | 能不能训 | 社区的做法 | 关键超参 |
|---|---|---|---|
| **semantic head** | ✅ 这就是它本身 | `train_v2.py` / `joint_v6.py` | 8 层 Transformer，d=512，heads=8，ffn=2048，WIN=512 帧，dropout 0.1，norm_first，gelu；ALPHA=0.25，TAU=0.05 |
| **NAR 分支** | ✅ LoRA | `nar_lora_joint_v9` | rank-32，作用于 `nar_self_attn.{q,k,v,o}_proj` + `nar_mlp.{gate,up,down}_proj`（28 层）+ **`vae2llm`/`llm2vae` 全量替换**（不是 LoRA delta） |
| **AR 分支** | ✅ LoRA | `ar_lora_cursor.py` | rank-64，lr 1e-4，真实歌手:minted = 0.5，lyric-cursor 权重 0.08，**≤1500 步**（选 800） |
| **VAE** | ⚠️ 不建议 | 用 `Mothersuperior/YuE2-Vae-merge-0.666` | YuE2-Vae×0.666 + YuE2-Vae-legacy×0.334 的权重合并 |

### 2.3 head 的训练目标（很重要，容易看漏）

```python
# joint.py:59
def soft_ce(lg, y):
    return ((1-ALPHA)*(-logp.gather(1,y[:,None])[:,0])         # 0.75 → 精确命中
          + ALPHA*(-(logp.gather(1,NB[y])*NW[y]).sum(1))).mean() # 0.25 → 16 个近邻，按 cos 软化
```

`NB` = `sem_nbr_idx.npy`（32768×16 最近邻 id），`NW` = `softmax(sem_nbr_cos.npy / 0.05)`。

**含义：训练时模型被明确要求把 25% 概率质量放到近邻上 → top-1 系统性低估 head 质量。**
**追 top-1 是追一个和训练目标不一致的数字。**

### 2.4 评测指标要换

| 指标 | 优先级 | 说明 |
|---|---|---|
| **LTAS dB**（长时平均谱距离 vs 原录音） | ★★★ | **社区实测：只有它跟着听感走**，mel L1 都不跟 |
| **held-out 真实音频 NAR loss** | ★★★ | `joint.py:evaluate()` 里现成有 |
| **token 重复率** | ★★ | 社区实测 9.3% → 3.0%（v5 联合训练的效果） |
| **top-1-or-neighbour** | ★★ | 和 soft_ce 训练目标一致，比 top-1 诚实 |
| **冻结探针 R²**（自建） | ★★ | 训个小 NAR：(伪 token) → 真 latent，测 R²。**连续、无噪声、适合当 scaling 曲线的 y 轴** |

---

## 3. 社区在哪（2026-12-11 调研）

### 3.1 结论

> **现在 YuE2 训练知识最集中的地方是 HuggingFace org `Mothersuperior`（显示名 Kytra），
> 尤其是 `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`（181 likes）。**
>
> 这是**唯一**给出可运行的端到端训练配方的地方（缺失的 audio→token encoder + NAR LoRA + 艺术家 LoRA 全流程）。
> **v4/v5/v8/v9 的 head 和 NAR LoRA 都在这一个 repo 里，不是分开多个 repo。**
> 没有一个 repo 是 gated 或 private。

### 3.2 必读链接

| 资源 | 链接 | 内容 |
|---|---|---|
| **主仓库** | `https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` | head v4/v5/v8/v9、NAR LoRA v4/v5/v8/v9、全部训练脚本 |
| **数据集** | `https://huggingface.co/datasets/Mothersuperior/yue2-minted-corpus` | 4,732 首（正则包）/ 完整语料 14,547 首，每首含 `audio.flac` / `semantic.npy` / `latent.npy` / `score.abc` / `request.json`。**12,768 下载** |
| **脚本说明** | repo 内 `scripts/joint_v6_README.md` | v6–v9 训练器的原始说明（含硬编码路径警告） |
| **官方 Discord** | `https://discord.gg/ssAyWMnMzu` | 服务器名 "m-a-p.ai"，**活的**。唯一官方聊天场所 |
| **上游仓库 Issues** | `https://github.com/multimodal-art-projection/YuE/issues` | 13,974 stars。**Discussions 已禁用**，Issues 是事实上的论坛（52 open / 185 total） |
| 关键 issue | #165「YuE2 Semantic Audio Tokenizer」（**至今未答**）、#141（含 Discord「他们打算发布」的截图） | |
| **独立替代配方** | `https://github.com/filliptm/ComfyUI-FL-YuE2/blob/main/docs/TRAINING.md` | "Joint Score" 配方（rank-32，lr 1e-4，KL 权重 0.2，score dropout 0.5），且含一个在真实录音上训 NAR LoRA 的实验分支。**独立开发，可绕开硬编码路径** |
| **ComfyUI 官方工作流** | `Comfy-Org/YuE2` + `Comfy-Org/workflow_templates` 的 `audio_yue2_text2music.json` / `audio_yue2_music_cover.json` | |
| **中文精读** | `https://blog.gitcode.com/` 系列（6 篇） | 《初探 yue2-mothersuperior-realaudio-tokenizer-v4》《揭秘联合训练循环》《ComfyUI 加载教程》《路径避坑指南》等，**全部 200 可访问** |
| **中文清单** | `https://github.com/RevolutionLA-Bot/awesome-YuE`（GitCode 有镜像） | 中英双语生态清单。（上游 README 里的 `RevolutionLA/awesome-YuE` 已 404） |

### 3.3 其他值得知道的

- `Mothersuperior/YuE2-instrumental-cot-full-loras`（101 likes）：器乐 CoT LoRA
- `Mothersuperior/YuE2-hum-to-song`（49 likes）：哼唱→歌曲的 prosody adapter（rank-64 NAR LoRA + 4 个零初始化 `Linear(64→2048)`，插在第 0/7/14/21 层）
- `goldhub/YuE2-RS-FTW-4.6B`（232 likes，28.5k dl）：深度 28→38 层扩到 4.6B
- `AcademiaSD/YuE2-3B-NF4-for-LoRA-Training`：4-bit NF4 backbone，3.4 GB vs 7.3 GB，专为 LoRA 训练做
- 大量风格 LoRA：`becausereasons/yue2-*`（reggae / rock-soul / chanson / qawwali / bulgarian / canzone…）等
- Reddit 有专门的 **`r/YueMusicAI`** 子版
- ⚠️ **官方微信群存在但二维码过期未修**（issue #259 / #269，维护者 2026-10-31 承认「过期问题本身尚未解决」）
- ⚠️ `https://github.com/multimodal-art-projection/SheetSage2` **不存在（404）**。SheetSage2 只是 HF 模型，GitHub 在 `Multimodal-Music-Research-Lab/SheetSage2Kern_model`
- ⚠️ **上游仓库已删除 `/finetune` 和 `/finetune_data` 目录** → 官方现在完全没有训练代码
- ModelScope 魔搭有官方镜像：`M-A-P/YuE2-3B`（5,734 下载）

---

## 4. 下一步可执行计划（按性价比排序）

### 4.1 ⭐ 判定实验：先跑干净的 scaling 曲线（半天 GPU）

**不要一上来就 mint 20 万。** 先在现有 14,547 上跑受控三组：

| 组 | 数据量 | 步数 | 优化器 | 其他全固定 |
|---|---|---|---|---|
| A | 2,000 | 30,000 | AdamW lr 5e-4 / betas(0.9,0.99) / wd 0.01 / cosine | 与 v5 完全一致 |
| B | 5,000 | 30,000 | 同上 | 同上 |
| C | 14,547 | 30,000 | 同上 | 同上 |

**看三条曲线什么时候平**（不是只看 top-1）：
1. `minted_top1`（held-out）
2. `top-1-or-neighbour`
3. **held-out 真实音频 NAR loss**

**判定规则：如果 (1) 还在涨但 (3) 已经平了 → 继续加 minted 数据是纯浪费。**

### 4.2 ⭐⭐ 真实音频联合训练扩容（真正的缺口）

- 社区只有 128 首真实歌（3 艺术家）；你手上有 20 万首级别的真实库
- **这条路不需要 mint、不需要官方 token 标签**：
  `prep_real.py`（算 MERT 特征 + VAE latent + prompt prefix）→ `joint_v6.py` 改路径
- 关键：把 `MINTED_FLOW_P=0.25` 调高做锚点，真实歌做主料
- ⚠️ `joint_v6.py` 是**历史脚本**，README 明确说没适配 `ckpt_io`、路径硬编码在 `/workspace/...`、发布时**没重跑验证过**

### 4.3 ⭐⭐ 改 head 的输入表征（几乎零成本）

- `extract_full.py` 已经在存 MERT `[1,8,14,20]` 四层，head 只用第 20 层
- 做 ablation：**多层拼接** / **加 VAE latent**（NAR 本来就吃这个，表征对齐）/ **更长窗口**
- 顺手把存储砍到 1/4（只留 layer 20）

### 4.4 ⭐ 序列级解码（Viterbi），社区没人做过

- 现在 head 是逐帧 argmax。semantic token 流有强自相似性（音乐会重复乐句）
- 学一个稀疏转移矩阵（32768 × 64 ≈ 200 万参数）+ Viterbi
- **直接针对那 9.3% 的 token 重复率**
- 也可能顺带抬高 top-1-or-neighbour

### 4.5 ⭐⭐ 代理 codebook 空间（更有意思）

- 官方 codebook 向量没发布，但 `sem_nbr_cos.npy` 给了 **32768 个 code 的局部几何**（16 近邻 + cos）
- 用 kNN 图的谱嵌入构造代理空间 → 把「32768 路分类」变成「回归 + 最近邻匹配」
- **病态分类 → 良条件回归**，可能显著改善优化条件

### 4.6 其它

- **校准**：head 在真实音频上的输出分布大概率是失配的（域间差距），做 temperature / top-p 校准可能不用重训就改善下游 NAR 条件质量
- **换 LoRA 配方**：用 `filliptm/ComfyUI-FL-YuE2` 的 "Joint Score" 配方当对照组
- **4-bit NF4 backbone**：`AcademiaSD/YuE2-3B-NF4-for-LoRA-Training`，3.4 GB vs 7.3 GB，LoRA 训练友好

---

## 5. 已知待办 / 待确认

- [x] `generate_label.md` 补 scaling 曲线、LTAS 指标、三条下游训练路线
      → 已并入：scaling 曲线在 §3.5（含 20 万外推与信息论天花板），
      下游路线 / LTAS / soft_ce 训练目标在新增的 §9
- [x] `generate_label.md` §8「三条数据路线」和本文件 §4 的优先级对齐
      → 已对齐，并新增 §8.1「优先级：先别急着 mint 20 万」
- [x] `build_dataset.py` 逐首 style/lyrics
      → 新增 `training/scripts/make_text_conditions.py`：
      歌词走**网易云 LRC**（公开接口、逐行时间戳，免去 ASR），
      style 由歌单分类 + `score.abc` 里的 BPM/调性拼出；
      `build_dataset.py` 改为优先读 `labels/<song_id>/text.json`，
      `--style`/`--lyrics` 降级为兜底，新增 `--require-text` 兜住「没条件」的样本
- [ ] 上游 `/finetune` 已删；`joint_v6.py` 未适配、未验证 → 用之前要自己修路径并复现
- [ ] `make_text_conditions.py` 的 style 里**没有**音色/性别标签（本地无 caption 模型），
      要更细的风格得另接 captioner 或人工补
- [ ] LRC 命中率约 60~65 %（实测抽样 25/40 有歌词）；没有歌词的曲子退化成 `[instrumental]`，
      这类样本是否要单独配比，取决于后续实验

---

## 6. 复现命令速查

```bash
# 环境
conda activate yue2                                    # Python 3.12 / torch 2.10+cu128
source /home/luke/distributed_machine_learning/YuE/.venv-sheetsage2/bin/activate   # SheetSage2

# 精度自检（本机已实测：17.62% / 30.86%）
python - <<'PY'
import numpy as np, json
nbr = np.load('training/assets/sem_nbr_idx.npy')
rec = json.loads(open('/tmp/lab_e2e/manifest.jsonl').readline())
mine = np.load(rec['semantic'])
off  = np.load('/home/luke/distributed_machine_learning/YuE/output/song/semantic.npy')
n = min(len(mine), len(off)); a = mine[:n].astype(int); b = off[:n].astype(int)
near = np.array([b[i] in set(nbr[int(a[i])].tolist()) for i in range(n)])
print('top-1        ', (a == b).mean())
print('top-1 或近邻 ', ((a == b) | near).mean())
PY
```
