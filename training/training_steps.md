# 复现 YuE2 社区版：可执行步骤

> 目标：把 [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4)
> 的做法在这台机器上跑通——**用他们发布的权重**跑推理，或者**用他们的脚本**重训 head / NAR LoRA / AR LoRA。
>
> 读不懂「社区版到底做了啥」的话，先读 [`community_tutorial.md`](./community_tutorial.md)。
> 本文只讲「怎么做」，所有命令都可以直接复制执行。
> 我们自己那套标签管线（mp3 → latent / semantic / text.json）见 [`generate_label.md`](./generate_label.md)。
>
> 最后核对时间：2026-12-16（§5 权重已移入 `/ssd` 缓存，目录行号同步刷新）。脚本行号、参数、文件大小都在本机逐条核过。

---

## 目录

> 行号按 2026-12-16 的版本重新核对过；之后再编辑会漂移，以标题为准（`grep -n "^## " training_steps.md`）。

```
0    一页速览                      :44    四条路线对比 + 核心结论
1    社区版给了什么                :67    1.1 权重 / 1.2 十六个脚本 / 1.3 外部依赖
2    本机现实约束                  :119   2.1 硬件 / 2.2 磁盘（数据 /M101/dataset，工作区 /M101/yue2）/ 2.3 语料裁剪
3    Step 0 环境                   :174   3.1 装 scipy+demucs（钉版本）/ 3.2 MMS_FA 验收 / 3.3 ffmpeg / 3.4 GPU
4    Step 1 目录骨架 + 路径补丁     :289   工作区 /M101/yue2
5    Step 2 备好社区资产            :383   权重，不是数据集；四个权重都已在 /ssd 缓存，本步只做软链，不下载
6    路线 A 推理（不训练）          :422   6.1 输入 / 6.2 prep_real / 6.3 token 算法 / 6.4 回环 / 6.5 验收
7    路线 B head + NAR LoRA        :710   复现社区 v6–v9 的主战场
     7.1 下载 minted 语料           :715   数据下载命令在 :750，软链整理在 :764
     7.2 算 MERT 特征 feats/        :781
     7.3 joint.py                   :823
     7.4 joint_v6.py（三个坑）       :859
8    路线 C 艺术家 AR LoRA         :966   8.1 输入 / 8.2 cursor_prep / 8.3 ar_prep / 8.4 训练 / 8.5 ladder / 8.6 生成
9    路线 D 从零重训 head           :1146
10   接回我们自己的 training/ 流水线 :1206
11   社区 vs 我们（三个可改进点）    :1237
12   故障排查表（15 条）            :1271
13   验收清单                       :1293
附录 A 命令速查                     :1329
附录 B 关键超参                     :1382
附录 C 本地核对记录                  :1403
```

---

## 0. 一页速览

社区版交付的是**权重**和**脚本**两样东西：4 个主权重（另有中间版本和两张近邻表）+ 16 个脚本。
按目标分四条复现路线：

| 路线 | 目标 | 需要社区权重 | 需要训练 | 磁盘 | 大概 GPU 时间 |
|---|---|---|---|---|---|
| **A** | 把自己的录音变成 semantic token（以及回环渲染） | `tokenizer_head_joint_v9` | 否 | < 2 GB | 分钟级 |
| **B** | 把 head / NAR LoRA 适配到自己的音频风格 | `tokenizer_head_joint_v9` + `nar_lora_joint_v9` | 是（joint） | 5.3 GB + 31 MB × N ↑（`audio.flac` 必下） | 3,000 步 ≈ 数小时 |
| **C** | 给一个艺术家做 AR LoRA（文本 → 该艺术家的歌） | `nar_lora_joint_v4/v9` | 是（AR LoRA） | 1 GB ↑ | 1,600 步 ≈ 数小时 |
| **D** | 从零重训 head（社区版最贵的一步） | 无（自己训） | 是 | 20 GB ↑ | 数天 |

「↑」= 相对本地已有的东西额外要占的磁盘。

**核心结论先说**：

1. **路线 A 不需要训练**，10 分钟就能验收：用社区已发布的 head + NAR LoRA，把你的一段录音编码成 token 再渲染回音频（§6）。我们自己的 `training/scripts/make_semantic.py` 是 head 推理路径的等价实现（§10.1），但 §6 仍然走社区脚本，因为还要听回环音频。
2. **路线 B/C 需要 minted 正则化数据**。社区 README 说下 100 MB 的 regularizer pack 就够，但**代码里 `ar_prep.py` 读的是完整的 minted 语料目录**（§8.3）。完整语料 155 GB，`/ssd` 只剩 147 GB 放不下 —— 所以数据集统一下到 `/M101/dataset/yue2-minted-corpus`（**已下完**；下载时 `/M101` 剩 277 GB，现在只剩 119 GB）。按路线裁剪仍然值得做，但省的是**下载时间**而不是空间（§2.3）。
3. **工作区整体放 `/M101/yue2`**：它必然含数据（`feats/` 全量 4 层 ≈ **164.6 GB**、训练产物、`gen/`），所以和数据集放在同一块盘。`/ssd` 只保留**已有**的 HF 模型缓存，只读、不搬（§2.2）。⚠️ 但 `/M101` 现在只剩 119 GB，**全量 `feats/` 放不下**（§2.2 / §9.3）。
4. 社区的 `joint_v6.py` 有三个坑（held-out 名字写死、音频损失静默消失、权重不吃 `.safetensors`），不先读 §7.4 就会白跑几小时。

---

## 1. 社区版到底给了什么（文件清单）

### 1.1 权重（HF repo: `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`）

| 文件 | 大小 | 内容 | 本机已有？ |
|---|---:|---|---|
| `tokenizer_head_joint_v9.safetensors` | 163.3 MB | 音频 → semantic token 的 head（v9，含音频域损失训练） | ✅ 已缓存 |
| `nar_lora_joint_v9.safetensors` | 134.0 MB | NAR 分支 LoRA（v9 配套） | ✅ 已缓存 |
| `tokenizer_head_v5_30k.safetensors` | 163.3 MB | v5 head（v6–v9 的**共同初始化点**） | ✅ 已缓存 |
| `nar_lora_joint_v4.safetensors` | 134.0 MB | v4 NAR LoRA（v6–v9 的**共同初始化点**） | ✅ 已缓存 |
| `tokenizer_head_joint_v8/v5/v4.safetensors` | 各 163 MB | 中间版本 | ❌ 可选 |
| `nar_lora_joint_v8/v5/v4.safetensors` | 各 134 MB | 中间版本 | ❌ 可选 |
| `*.bf16.safetensors` | 一半大小 | fp16 版本，head top-1 与 fp32 一致率 98.6% | ❌ 可选（省盘） |
| `*_comfyui.safetensors` | 102–134 MB | ComfyUI 原生布局 | ❌ 我们用不上 |
| `assets/sem_nbr_idx.npy` | 2.0 MB | semantic token 近邻表（32768×16） | ✅ 已缓存 |
| `assets/sem_nbr_cos.npy` | 2.0 MB | 近邻余弦相似度 | ✅ 已缓存 |

> `assets/` 里那两张表，和我们 `training/assets/` 里的同名文件 **md5 完全一致**（2,097,280 字节），不用重复下载。

> 2026-12-16：`nar_lora_joint_v9` / `tokenizer_head_v5_30k` / `nar_lora_joint_v4` 已从 `/M101/dataset/yue2-com-weights` 移入 `/ssd` 的 hub 缓存
> （`blobs/<LFS sha256>` + `snapshots/e2e63d859f…/` 软链，sha256 与远端 LFS oid 逐一相同），所以这三个也是 ✅ 已缓存。详见 §5。

### 1.2 脚本（16 个，共 1,235 行）

| 脚本 | 行数 | 作用 |
|---|---:|---|
| `joint.py` | 153 | head + NAR LoRA 联合训练（**只**用 latent flow loss） |
| `joint_v6.py` | 210 | 同上 + **音频域损失**（v6–v9 扫描用的就是它） |
| `train_v2.py` | 56 | 只训 head（有 token 标签） |
| `teacher_train.py` | 99 | 只训 head（无标签，NAR 当老师） |
| `nar_lora.py` | 117 | 只训 NAR LoRA |
| `ar_lora.py` | 63 | AR LoRA（无歌词游标） |
| `ar_lora_cursor.py` | 94 | AR LoRA + 歌词游标 |
| `prep_real.py` | 40 | 真实录音 → MERT 特征 / VAE latent / prompt prefix |
| `cursor_prep.py` | 31 | Demucs 人声分离 → MMS 强制对齐 → 歌词游标目标 |
| `ar_prep.py` | 40 | 组装 AR 训练集 `dataset.pt` |
| `extract_full.py` | 36 | minted 语料 → MERT 特征（4 层） |
| `build_reg_pack.py` | 9 | 从 minted 语料打包 regularizer pack |
| `ckpt_io.py` | 20 | `.pt` ↔ `.safetensors` 统一读取 |
| `ar_generate.py` | 38 | 用 AR LoRA + NAR LoRA 生成歌 |
| `ladder.sh` | 11 | 用每个 checkpoint 渲染同一 prompt，按耳朵挑 |
| `joint_v6_README.md` | 97 | v6 脚本的原始环境说明 |

### 1.3 外部依赖

- `m-a-p/YuE2-3B`（6.8 GB，本机 ✅）
- `m-a-p/YuE2-Vae`（507 MB，本机 ✅）
- `m-a-p/MERT-v2-FullSong`（2.4 GB，本机 ✅）
- `Mothersuperior/yue2-minted-corpus`（数据集，155 GB / 4,720 首，**本机没有** → 下到 `/M101/dataset/yue2-minted-corpus`）

---

## 2. 本机现实约束

### 2.1 硬件

| 项 | 值 | 影响 |
|---|---|---|
| GPU | 4× RTX 3080 (20 GB) + 1× RTX 3090 (24 GB) | 社区 README 说 24 GB 够用（实测 14–18 GB）。**训练用 3090**，3080 只够做推理 |
| CPU | 56 核 | Demucs / MERT 特征提取够用 |
| 内存 | 188 GB | `joint.py` 会把**全部** minted 特征读进内存（约 19 GB），装得下 |
| Python | conda env `yue2` @ `/home/luke/miniconda3/envs/yue2` | torch 2.10.0+cu128 / torchaudio 2.10.0+cu128 / transformers 4.57.6 / safetensors 0.7.0 |
| `yue2` 包 | `/home/luke/distributed_machine_learning/YuE/src/yue2`（editable 安装） | 社区脚本 `import yue2.*` 直接可用 |

### 2.2 磁盘

```
/ssd    1.9T   已用 92%   剩 146 GB   ← 已经很满；只放**已有**的 HF 模型缓存（只读），不再写任何新东西
/       916G   已用 98%   剩  18 GB   ← /home 也在这一块，不够放工作区
/M101   458G   已用 73%   剩 119 GB   ← 数据放 /M101/dataset，工作区放 /M101/yue2；**minted 语料已下完，占掉 156 GB**
```

（2026-12-17 用 `df -h /M101 /ssd /` 复核，数值同上。12-14 时 `/M101` 还剩 277 GB，语料下完后只剩 119 GB。）

所以：

- ❌ 不能把工作区放 `/home`
- ❌ **不要往 `/ssd` 写任何新东西** —— 只剩 146 GB，minted 全量 155 GB 直接写不下
- ✅ **所有数据统一放 `/M101/dataset/`**：minted 语料 → `/M101/dataset/yue2-minted-corpus`；我们自己的 `labels/`、`netease_cache/`、自建 minted（§9.2）也放这儿
- ✅ **工作区放 `/M101/yue2`**：工作区必然含数据（`feats/` 全量 4 层 ≈ 164.6 GB、训练产物、`gen/`），所以整个搬到 `/M101`，和数据集同一块盘（软链、`mv` 都是同盘操作）
- ✅ 模型权重继续用 `/ssd` 上**已有**的 HF 缓存（`/ssd/.cache/huggingface`），**只读、不搬**；新下载一律 `HF_HOME=/M101/dataset/.cache/huggingface`
- ✅ minted 语料仍建议按路线裁剪（§2.3），但现在省的是**下载时间**，不是空间
- ❌ **预算已经爆了**：minted 155 GB 已下完，`/M101` 从 277 GB 掉到 **119 GB**；而 `feats/` 全量 4 层要 **≈164.6 GB**
  （实测 8192 B/帧 × 21,577,191 帧，平均 4571 帧/首）→ **放不下**。三条路：① 只算一部分（`extract_full.py 1000` ≈ 35 GB）；
  ② 只留 layer 20（≈41.2 GB，但 `joint.py` / `train_v2.py` 硬取 `[3]` 就废了，只有 `joint_v6.py` 能用）；③ 换盘/扩容

### 2.3 minted 语料裁剪方案

`Mothersuperior/yue2-minted-corpus` 共 4,720 首，按文件类型：

| 内容 | 体积 | 谁需要 |
|---|---:|---|
| `audio.flac` | **149.3 GB** | 只有 `extract_full.py` **直接**读它（算 MERT 特征 → `feats/<pid>.npy`）。但 `feats/` 是**所有训练脚本列 minted 曲目清单的依据**（`joint.py:55` / `joint_v6.py:55` / `nar_lora.py:63` / `teacher_train.py:34` / `train_v2.py:9` 都是 `glob(f"{W}/feats/*.npy")`）→ **路线 B 实际必须下**，理由见 §7.1 |
| `latent.npy` | 5.14 GB | `joint.py` / `joint_v6.py` / `nar_lora.py` |
| `semantic.npy` | 0.08 GB | 全部 |
| `prefix.npy` / `abc_tokens.npy` / `score.abc` | 0.09 GB | 我们自己的流程 |
| `item.json` / `request.json` / `config.json` / … | 0.02 GB | `ar_prep.py` 需要 `item.json` + `request.json` |

**按路线取：**

| 路线 | 必须下 | 体积 |
|---|---|---|
| A（推理） | 什么都不要 | 0 |
| B（joint，head + NAR LoRA） | `semantic.npy` + `latent.npy` + `request.json` + `item.json` **+ `audio.flac`** | 5.3 GB + 31 MB × N |
| C（AR LoRA） | `semantic.npy` + `request.json` + `item.json`（**不要** `audio.flac` / `latent.npy`） | **0.1 GB** |
| D（从零训 head） | 全部 | 155 GB（`/M101` 放得下；也可以完全不下，见 §9.2 的本地自建方案） |

---

## 3. Step 0 — 环境

### 3.1 补依赖（**必须钉版本，不许裸装**）

`yue2` 环境缺两个东西，都是社区脚本直接 `import` 的：

- `scipy`：`prep_real.py:4`、`cursor_prep.py:4`、`extract_full.py:3` 都要 `from scipy.signal import resample_poly`（全仓库就这一个 API）
- `demucs`：`cursor_prep.py:21` 用它分离人声（`python -m demucs --two-stems=vocals -n htdemucs -o …`）

**社区没有给版本号**：`README.md:44-46` 的 Requirements 只写了「Python 3.12 + torch 2.10 + cu128 + torchaudio 2.10 + transformers, soundfile, scipy, safetensors, demucs」，
`joint_v6_README.md:38-41` 也只说「older `yue2-infer` runtime」，两处都**没有 scipy / demucs 的版本**。所以版本必须我们自己按现有环境定。

#### 3.1.1 先看现有环境（装之前留底）

全文所有 python 命令都写成完整路径 `/home/luke/miniconda3/envs/yue2/bin/python`（conda 环境 `yue2`）。

```bash
mkdir -p /M101/yue2          # 工作区根（§4.1），留底文件也放这儿
/home/luke/miniconda3/envs/yue2/bin/python -m pip freeze > /M101/yue2/yue2-pip-freeze-before.txt
/home/luke/miniconda3/envs/yue2/bin/python -m pip list | grep -Ei "^(torch|torchaudio|numpy|scipy|demucs|transformers|safetensors|soundfile|pyyaml|tqdm|huggingface)"
```

本机现状（2026-12-13 实测）：

| 包 | 现有版本 | 备注 |
|---|---|---|
| Python | 3.12.16 | |
| torch / torchaudio | 2.10.0+cu128 / 2.10.0+cu128 | **不能动** |
| numpy | 2.2.6 | **不能动** |
| transformers / safetensors / soundfile | 4.57.6 / 0.7.0 / 0.13.1 | |
| huggingface_hub / PyYAML / tqdm | 0.36.2 / 6.0.3 / 4.70.1 | demucs 4.1.0 也要这三个，已满足 |
| scipy / demucs / einops / julius / lameenc / sphn | — | **全缺** |

#### 3.1.2 定版本（依据）

| 装什么 | 钉的版本 | 为什么是它 |
|---|---|---|
| `scipy` | **1.18.1** | 要求 `numpy>=2.0,<2.8`（现有 2.2.6 ✓）+ `Python>=3.12`（现有 3.12.16 ✓）。用到的只有 `scipy.signal.resample_poly`，1.18 仍在 |
| `demucs` | **4.1.0** | 2026-07 发布。linux 侧只要求 `torch>=2.1`（**无上限**，现有 2.10.0+cu128 ✓）+ `Python>=3.10` ✓；**不再依赖 `openunmix` / `dora-search`**，也不 import torchaudio（改用 `sphn` 读写）→ 碰不到 torchaudio 2.10 |
| `einops` | 0.8.2 | demucs 4.1.0 的依赖，纯 py3 wheel |
| `julius` | 0.2.8 | demucs 要求 `>=0.2.3`；它自己只要求 `torch>=1.13` ✓ |
| `lameenc` | 1.9.0 | demucs 要求 `>=1.2`；有 cp312 manylinux wheel，**不用本地编译** |
| `sphn` | 0.2.1 | demucs 4.1.0 新增的音频读写依赖；有 cp312 manylinux wheel |

> **不要用 `demucs==4.0.1`**（2023 年的旧版）：它硬依赖 `openunmix` + `dora-search`（会顺带拖一堆包），而且音频读写走 `torchaudio.info/load/save` —— torchaudio 2.10 **已经没有 `info` 了**（实测 `hasattr(torchaudio,'info') == False`），装上也跑不起来。
>
> **不要写 `pip install scipy demucs`**：不带版本号时 pip 取最新版并按最新解析传递依赖；只要某个依赖要求更高/更低的 `torch` / `numpy`，pip 就会**直接覆盖已有包**（最典型的事故是 `torch 2.10.0+cu128` 被换成 PyPI 的 CPU 版）。所以下面每一条都带 `==`。

#### 3.1.3 先干跑，确认不动已有包

```bash
/home/luke/miniconda3/envs/yue2/bin/python -m pip install --dry-run scipy==1.18.1 demucs==4.1.0 \
    einops==0.8.2 julius==0.2.8 lameenc==1.9.0 sphn==0.2.1
```

本机实测（2026-12-13）最后一行：

```
Would install demucs-4.1.0 einops-0.8.2 julius-0.2.8 lameenc-1.9.0 scipy-1.18.1 sphn-0.2.1
```

**只有这 6 个**，torch / torchaudio / numpy / transformers 全是 `already satisfied`。
如果 `Would install` 里出现 `torch` / `torchaudio` / `numpy` / `transformers` / `tokenizers`，**停下来别装**，回 §3.1.1 重新挑版本。

#### 3.1.4 真装 + 验收

```bash
/home/luke/miniconda3/envs/yue2/bin/python -m pip install scipy==1.18.1 demucs==4.1.0 \
    einops==0.8.2 julius==0.2.8 lameenc==1.9.0 sphn==0.2.1

/home/luke/miniconda3/envs/yue2/bin/python -m pip freeze > /M101/yue2/yue2-pip-freeze-after.txt
diff /M101/yue2/yue2-pip-freeze-before.txt /M101/yue2/yue2-pip-freeze-after.txt   # 只应多出上面 6 个包

/home/luke/miniconda3/envs/yue2/bin/python -c "import torch, torchaudio, numpy, scipy, demucs; print(torch.__version__, torchaudio.__version__, numpy.__version__, scipy.__version__, demucs.__version__)"
```

期望：`2.10.0+cu128 2.10.0+cu128 2.2.6 1.18.1 4.1.0`。

万一还是把已有包动了（或者想完全手动控制依赖），用 `--no-deps` + 逐个钉：

```bash
/home/luke/miniconda3/envs/yue2/bin/python -m pip install --no-deps scipy==1.18.1 demucs==4.1.0 einops==0.8.2 julius==0.2.8 lameenc==1.9.0 sphn==0.2.1
```

4.1.0 的运行期依赖只有 `einops` / `julius` / `lameenc` / `sphn` / `numpy` / `torch` / `pyyaml` / `tqdm` / `safetensors` / `huggingface-hub`，后 6 个环境里已有；**不需要** `openunmix` / `dora-search`，那是 4.0.1 的依赖。

### 3.2 验收：torchaudio 的 MMS_FA 能 import

```bash
/home/luke/miniconda3/envs/yue2/bin/python -c "
import torch, torchaudio, scipy, soundfile, safetensors, transformers
print('torch      ', torch.__version__)
print('torchaudio ', torchaudio.__version__)
print('transformers', transformers.__version__)
b = torchaudio.pipelines.MMS_FA; print('MMS_FA      ok')
"
```

`MMS_FA` 必须能 import——`cursor_prep.py` 靠它做歌词强制对齐。已在本机确认：`torchaudio 2.10.0+cu128` 里 `MMS_FA` 可用。

### 3.3 `ffmpeg`

`joint_v6.py:109` 在音频不是 48 kHz 时会调 `ffmpeg` 转码。本机已有 `ffmpeg 4.2.7`，不用装。

### 3.4 GPU 选择

训练统一用 3090：

```bash
export CUDA_VISIBLE_DEVICES="<3090 的编号>"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

---

## 4. Step 1 — 搭目录骨架 + 给脚本打路径补丁

社区脚本把路径写死成作者那台 pod 的布局（`/workspace/...`）。本机没有 root，**建不了 `/workspace`**，所以我们：

1. 在 `/M101/yue2` 建一棵等价目录树（工作区含数据，所以整个放 `/M101`）；
2. 把脚本里的 `/workspace` 字面量统一替换成我们的根目录。

### 4.1 目录清单

```bash
mkdir -p /M101/yue2/{hf,tok/full/{feats,listen_real,gen},real/{artist,artist_lyrics,prep,stems,ar},yue2-corpus,yue2venv/bin,ComfyUI/input/train}
```

各目录的用途（对照社区脚本里的常量）：

| 路径 | 谁在读 | 内容 |
|---|---|---|
| `/M101/yue2/hf` | 所有脚本的 `HF_HOME` | → `/ssd/.cache/huggingface`（**只读**，已有的模型缓存，不搬） |
| `/M101/yue2/tok/full` | `joint*.py` 的 `W` | 训练产物 + `feats/`（现在 50 首 1.74 GB；全量 4 层 ≈164.6 GB，放不下）+ `sem_nbr_*.npy` + `listen_real/` + `gen/` |
| `/M101/yue2/real/artist` | `prep_real.py` 的 `SRC`、`ar_prep.py`、`ar_generate.py` | `<name>.flac` / `<name>.txt` / `<name>.lyrics.txt` |
| `/M101/yue2/real/artist_lyrics` | `ar_prep.py` 的 `LYD`、`cursor_prep.py` 的 `LYD` | `<name>.lyrics.txt`（**权威歌词**） |
| `/M101/yue2/real/prep` | `prep_real.py` 的 `OUT`、其它脚本的 `RP` | `<name>/{mert.npy,lat.npy,prefix.npy,cursor_words.npy}` |
| `/M101/yue2/real/stems` | `cursor_prep.py` 的 `ST` | Demucs 输出 `htdemucs/<name>/vocals.wav` |
| `/M101/yue2/real/ar` | `ar_prep.py` 的输出 | `dataset.pt` |
| `/M101/yue2/yue2-corpus/tracks` | 所有 `ROOT` | **只是软链层**，每首一个目录，里面每个文件软链到 `/M101/dataset/yue2-minted-corpus/tracks/<pid>/…`（§7.1）。真数据不在工作区里 |
| `/M101/yue2/yue2venv/bin/python` | `cursor_prep.py:21` 硬编码 | → 我们的 conda python |
| `/M101/yue2/ComfyUI/input/train` | `joint_v6.py` 的 `audio_path()` | 原始录音，`<tag>/<base>.flac` |

### 4.2 建软链

```bash
ln -sfn /ssd/.cache/huggingface /M101/yue2/hf
ln -sfn /home/luke/miniconda3/envs/yue2/bin/python /M101/yue2/yue2venv/bin/python
```

软链 python 的 `sys.prefix` 会正确解析到 conda env（已实测），所以 `demucs` 能被 `-m demucs` 找到。

> `/M101/yue2/hf` 指向 `/ssd` 上**已有**的模型缓存（YuE2-3B / YuE2-Vae / MERT / 社区权重仓），**只读、不搬**。
> 任何**新下载**都要显式覆盖 `HF_HOME=/M101/dataset/.cache/huggingface`（§7.1），否则会往 `/ssd` 写。
> §5 的四个权重已经在 `/ssd` 的社区快照里（2026-12-16 核对），**不需要新下载**，只做软链。

### 4.3 打路径补丁

```bash
ls /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/scripts/joint.py || echo "快照不在 → 先跑下面「补下载」"

# 先建目录，再从 /ssd 上的社区快照拷 17 个脚本
mkdir -p /M101/yue2/scripts \
  && cp /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/scripts/* /M101/yue2/scripts/
cd /M101/yue2/scripts
sed -i "s#/workspace#/M101/yue2#g" *.py *.sh
```

- `mkdir -p /M101/yue2/scripts` 在前，`cp` 在后，顺序没问题；拷的**源**是 `/ssd` 上的社区仓库快照（上面那条 `ls` 里的长路径），不是工作区目录。
- 本机快照**已经在**（2026-12-14 核对：`scripts/` 下 17 个文件 = 16 个脚本 + `joint_v6_release.json`；另有 `README.md`、`assets/`、`tokenizer_head_joint_v9.safetensors`），不用下载。

**补下载（只有快照不在时才用）**：新下载一律落 `/M101/dataset`，不碰 `/ssd`：

```bash
HF_HOME=/M101/dataset/.cache/huggingface /home/luke/miniconda3/envs/yue2/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4', local_dir='/M101/dataset/yue2-com-repo'))"
```

> **不要跑这条**（2026-12-15 核对）。理由：
> 1. `/ssd` 上的社区快照**已经在**：`/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f…/` 下 `scripts/` 有 17 个文件（16 脚本 + `joint_v6_release.json`），另有 `README.md`、`assets/`、`tokenizer_head_joint_v9.safetensors`；commit `e2e63d859f…` 与远端 main 的 sha 一致。
> 2. 上面 §4.3 的 `cp` 源路径、§5 第 400-410 行的软链，指向的**都是这个 `/ssd` 快照**。真跑了这条，就得按下面那条把全文出现的 `/ssd/.cache/huggingface/hub/models--Mothersuperior-…/snapshots/e2e63d859f…` 全部替换成 `/M101/dataset/yue2-com-repo`，反而把已经能用的流程打乱。
> 3. `/M101/dataset/yue2-com-repo` 目前**不存在**，说明这条从未执行过（`bash_history` 里也没有）。
>
> 别和 §7.1 的数据集下载搞混 —— 那是另一个仓：`snapshot_download("Mothersuperior/yue2-minted-corpus", repo_type="dataset", local_dir="/M101/dataset/yue2-minted-corpus")`，已下完（4,720 首 / 155 GB）。本条是**模型仓**（脚本 + 权重），不是数据集。

下完之后，把本节和 §5 里出现的 `/ssd/.cache/huggingface/hub/models--Mothersuperior-…/snapshots/e2e63d859f…` 全部换成 `/M101/dataset/yue2-com-repo` —— 下面所有命令都是按「快照在 `/ssd`」写的。

打完补丁后必须逐条核对这几处（它们不是简单的路径替换）：

| 文件 | 位置 | 改了什么 | 怎么改 |
|---|---|---|---|
| `joint_v6.py` | `:16` | `HOLD="05_crossing_the_frame"` 写死 | 改成你的 held-out 目录名，或用 `HOLD=` 环境变量 |
| `joint_v6.py` | `:97-101` | `audio_path()` 只认 `coheed__<name>` 和 `<tag>__<name>` | 见 §7.4，**必须改** |
| `joint_v6.py` | `:15` | `AUX_W` 默认 0 | 永远显式导出 `AUX_W` |
| `cursor_prep.py` | `:21` | `/workspace/yue2venv/bin/python` | `sed` 已处理，但要确认软链存在 |
| `joint_v6.py` | `:32,35` | 用 `torch.load` 而不是 `ckpt_io.load_ckpt` | 权重要先转成 `.pt`（§7.4） |
| `joint.py` / `train_v2.py` / `teacher_train.py` | `feats/{p}.npy` | **只认 4 层布局**，取 index 3 | 必须用 `extract_full.py` 的输出 |

### 4.4 验收

```bash
grep -rn "/workspace" /M101/yue2/scripts/*.py /M101/yue2/scripts/*.sh || echo "OK: 没有残留的 /workspace"
/M101/yue2/yue2venv/bin/python -c "import yue2, torch; print('yue2 from', yue2.__file__)"
```

> 只查 `*.py` / `*.sh`：`joint_v6_README.md` 和 `joint_v6_release.json` 里的 `/workspace` 是社区的说明文字和元数据，`sed` 不处理它们，
> 也没有任何脚本读这两个文件（实测：只有它们互相引用），留着不影响运行。

---

## 5. Step 2 — 备好社区资产（权重已在 `/ssd` 缓存，无需下载）

四个权重（head v9、v5 head、v4/v9 NAR LoRA）和两张近邻表**现在全部在 `/ssd` 的社区快照里**（2026-12-16 核对），
**本步不需要任何下载**，只把权重软链进 `tok/full/`：

```bash
SNAP=/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5

# 四个权重都在快照里（只读），直接软链，不下载
ln -sfn $SNAP/nar_lora_joint_v9.safetensors       /M101/yue2/tok/full/   # 路线 B/C 的 NAR LoRA
ln -sfn $SNAP/tokenizer_head_v5_30k.safetensors   /M101/yue2/tok/full/   # joint_v6 的初始化 head
ln -sfn $SNAP/nar_lora_joint_v4.safetensors       /M101/yue2/tok/full/   # joint_v6 的初始化 NAR LoRA
ln -sfn $SNAP/tokenizer_head_joint_v9.safetensors /M101/yue2/tok/full/   # 路线 A/B 的 head
```

> **不要再跑原来那段下载**（`hf_hub_download(REPO, f, local_dir="/M101/dataset/yue2-com-weights")`）：
> 2026-12-14 曾按它把 3 个权重（≈431 MB）下到 `/M101/dataset/yue2-com-weights`；2026-12-16 已按 hub 缓存规范移入 `/ssd`
> （`blobs/<LFS sha256>` + `snapshots/e2e63d859f…/<name>` 软链，sha256 与远端 LFS oid 逐一相同），`/M101/dataset/yue2-com-weights` 已删除。
> 现在 `HF_HOME=/ssd/.cache/huggingface` 下 `hf_hub_download(..., local_files_only=True)` 四个权重**全部离线命中**，再跑只会往 `/M101` 重复下一份。
>
> 「新下载不写 `/ssd`」这条规则（§2.2）现在只针对**数据集**：155 GB 的 minted 语料 `/ssd` 剩 146 GB 放不下，仍按 §7.1 用
> `HF_HOME=/M101/dataset/.cache/huggingface` 落 `/M101/dataset/yue2-minted-corpus`。

近邻表也要拷进 `tok/full/`（`joint.py:60` / `joint_v6.py:61` 从那里读）：

```bash
cp /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/assets/sem_nbr_idx.npy \
   /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/assets/sem_nbr_cos.npy \
   /M101/yue2/tok/full/
md5sum /M101/yue2/tok/full/sem_nbr_*.npy \
       /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/assets/sem_nbr_*.npy
```

**总下载量：0**（2026-12-16 起）。四个权重 + `assets/sem_nbr_*.npy` 都在 `/ssd` 的快照里，**只读引用**（软链 / 拷贝），不重复下载。

> `/ssd` 上的社区仓库快照（路径见 §4.3 第一条命令）是**唯一来源**：脚本（§4.3）、四个权重、近邻表都从那儿读，不往里写。

---

## 6. 路线 A — 推理（不训练，10 分钟验收）

**这一节干什么**：不训练，也不下任何数据集。只用社区**已经发布**的权重，把你的一段录音走一个来回 ——
录音 → MERT 特征 → semantic token → latent → 音频。前半条链是 `prep_real.py`（§6.2），后半条链是 `roundtrip.py`（§6.4）。
跑完听一下回环音频、看两个指标，就能判断社区的 head 在你的音频上好不好使。

```
你的录音 ─MERT─▶ 特征 ─社区 head─▶ semantic token ─社区 NAR LoRA─▶ latent ─YuE2-Vae─▶ 音频
└──────────── prep_real.py（§6.2）────────────┘        └──── roundtrip.py（§6.4）────┘
```

| 用到的权重 | 干什么 | 在哪（§5 已备好） |
|---|---|---|
| `tokenizer_head_joint_v9` | 特征 → semantic token（每 40 ms 一帧，32,768 码本） | `/M101/yue2/tok/full/`（软链自 `/ssd` 上的社区快照，§4.3） |
| `nar_lora_joint_v9` | token → latent（合并进 YuE2-3B 的 NAR 分支） | `/M101/yue2/tok/full/`（软链自 `/ssd` 上的社区快照，§5） |
| `m-a-p/MERT-v2-FullSong` | 波形 → 特征（layer 20） | `/M101/yue2/hf` → `/ssd` 缓存 |
| `m-a-p/YuE2-Vae` | latent → 波形 | 同上 |
| `m-a-p/YuE2-3B` | NAR 的基座模型 | 同上 |

**不需要** `/M101/dataset/yue2-minted-corpus` —— 那是路线 B/C 训练才用的，路线 A 一个字节都不下。
路线 A 的输入只有两样：**你自己的原始录音** + 每首歌的 **style / 歌词**。

### 6.1 准备输入

社区 `prep_real.py`（§6.2）只认 `/M101/yue2/real/artist/` 下每首歌三个文件：

```
<name>.flac          原始录音（只认 .flac）
<name>.txt           style 描述（纯文本即可；脚本会按 "===LYRICS===" 切分并去掉 "Global Metadata:"）
<name>.lyrics.txt    完整歌词，带 [verse]/[chorus]/[bridge] 段落标签
```

**只验收路线 A：手摆这三个文件就够了**，直接跳到 §6.2。

下面这 4 步是**我们自己的标签管线**（`training/scripts/`），路线 A 用不上；
它的价值是批量产出同样的 token / latent，以后走路线 B 时直接复用：

```bash
cd /home/luke/distributed_machine_learning/YuE/training/scripts

# 1) 体检 + 建索引：不改音频，只写 <labels>/<song_id>/meta.json（源路径、时长、是否无损）
/home/luke/miniconda3/envs/yue2/bin/python prepare_audio.py --src /path/to/raw --out /M101/dataset/labels

# 2) style + 歌词（NetEase LRC）→ <labels>/<song_id>/text.json
/home/luke/miniconda3/envs/yue2/bin/python make_text_conditions.py --labels /M101/dataset/labels --index /path/to/index.jsonl --cache /M101/dataset/netease_cache

# 3) 社区 head 出 semantic token → <labels>/<song_id>/semantic.npy
/home/luke/miniconda3/envs/yue2/bin/python make_semantic.py --labels /M101/dataset/labels

# 4) VAE latent（路线 B 的 joint 训练才要）→ <labels>/<song_id>/latent.npy
/home/luke/miniconda3/envs/yue2/bin/python make_latents.py --labels /M101/dataset/labels
```

`/path/to/raw` 和 `/path/to/index.jsonl` 是占位符：`--src` 指向你自己的音频目录，
`--index` 是「label 目录名 → NetEase song id」的 JSONL（查不到歌词的歌会写成 `[instrumental]`）。

跑完上面 4 步，`labels/` 里是**我们自己的布局**；社区脚本不认。用下面这个一次性脚本把它摆成
`/M101/yue2/real/artist/` 那三个文件（音频不复制，只软链；非 flac 的用 ffmpeg 转一份）：

```bash
cat > /M101/yue2/scripts/to_community_layout.py <<'PYEOF'
"""把我们 training/ 的 label 目录摆成社区脚本认的布局。"""
import json, os, shutil, subprocess, sys
from pathlib import Path

LABELS = Path(sys.argv[1])
WS = Path("/M101/yue2")

for d in sorted(LABELS.iterdir()):
    if not (d / "meta.json").is_file():
        continue
    sid = d.name
    meta = json.loads((d / "meta.json").read_text())
    cond = json.loads((d / "text.json").read_text()) if (d / "text.json").is_file() else {}

    artist = WS / "real" / "artist"
    lyd = WS / "real" / "artist_lyrics"
    artist.mkdir(parents=True, exist_ok=True)
    lyd.mkdir(parents=True, exist_ok=True)

    # 音频：prep_real.py 只认 *.flac。flac 直接软链；wav/aiff 用 ffmpeg 转一份。
    src = Path(meta["source_path"])
    link = artist / f"{sid}.flac"
    if not link.exists():
        if src.suffix.lower() == ".flac":
            link.symlink_to(src.resolve())
        else:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                            "-ar", "48000", "-ac", "2", str(link)], check=True)

    # style：纯文本。社区脚本按 "===LYRICS===" 切分并去掉 "Global Metadata:"，
    # 我们直接只放 style，不写这两个标记。
    (artist / f"{sid}.txt").write_text(cond.get("style", ""), encoding="utf-8")

    # 歌词：artist 与 artist_lyrics 必须字节一致（见 §12 故障 8/9）
    lyrics = cond.get("lyrics", "[instrumental]")
    (artist / f"{sid}.lyrics.txt").write_text(lyrics, encoding="utf-8")
    shutil.copyfile(artist / f"{sid}.lyrics.txt", lyd / f"{sid}.lyrics.txt")
    print("staged", sid)
PYEOF

/home/luke/miniconda3/envs/yue2/bin/python /M101/yue2/scripts/to_community_layout.py /M101/dataset/labels
```

这个脚本只做三件事：把音频变成 `/M101/yue2/real/artist/<song_id>.flac`（flac 软链，其它格式 ffmpeg 转 48 kHz 立体声）、
把 `text.json` 的 `style` 写成 `<song_id>.txt`、把 `lyrics` 写成 `<song_id>.lyrics.txt`
（`artist/` 和 `artist_lyrics/` 两份必须字节一致，见 §12 故障 8/9）。

> **注意**：社区脚本给歌手准备的数据，文件名里带 `<tag>__<name>`（如 `coheed__05_crossing_the_frame`），
> 这是为了 `joint_v6.py` 的 `audio_path()` 能反查原始音频（§7.4）。我们的 `prepare_audio.py` 生成的
> `song_id` 本身就是 `__` 连接的（见 `prepare_audio.py:33`），正好符合这个约定。

### 6.2 跑 `prep_real.py`

**它做什么**：读 `/M101/yue2/real/artist/` 下每首歌的 `.flac` + `.txt` + `.lyrics.txt`，一次性算出三样东西，
写到 `/M101/yue2/real/prep/<name>/`：

| 产物 | 形状 | 干什么用 |
|---|---|---|
| `mert.npy` | `[T, 1024]` fp16 | MERT-v2-FullSong layer 20 特征（24 kHz mono → 25 Hz） |
| `lat.npy` | `[T, 64]` fp32 | YuE2-Vae 编码的 latent |
| `prefix.npy` | `[P]` int64 | style + 歌词拼出的 prompt 前缀（`token_prefixes`，cot=off） |

```bash
cd /M101/yue2/scripts
/home/luke/miniconda3/envs/yue2/bin/python prep_real.py
```

需要 GPU（§3.4 的 3090）+ scipy（§3.1）。算过的歌会跳过（脚本看到 `prefix.npy` 已存在就 continue），中断了直接重跑。

**验收**：每首歌一行 + 最后一行 `PREP DONE`：

```
<name>: frames 3888 (2.6 min) prefix 412 mert-lat frame diff 0
PREP DONE
```

- `mert-lat frame diff` 必须是 **0**（MERT 帧数 == latent 帧数）。不为 0 说明重采样对不齐，后面 NAR 的位置编码会错位。
- `frames` 应该 ≈ 时长 × 25。

### 6.3 token 是怎么算出来的（**不用单独跑**）

`prep_real.py` **不产 token**，只产 §6.2 那三样。token 是在 §6.4 的 `roundtrip.py` 里现算的 ——
社区在 `ar_prep.py` / `joint.py` / `joint_v6.py` 里各有一份 `predict()`，逻辑完全一样：

```python
starts = list(range(0, max(1, T-WIN+1), WIN//2))   # WIN=512，stride=256
if starts[-1]+WIN < T: starts.append(max(0, T-WIN))
# 每窗 argmax，然后掐掉头尾各 WIN//4=128 帧（除首尾窗外）
```

即：MERT 特征按 512 帧滑窗过 head，每窗取 argmax，重叠区掐掉头尾各 128 帧避免边界效应。

> 我们的 `training/scripts/make_semantic.py:126-148` 是逐行等价的实现（已核对），所以 §6.1 步骤 3 产出的
> `<labels>/<song_id>/semantic.npy` 和 `roundtrip.py` 算出来的是**同一批 token**，只是存放位置不同。
> 路线 A 用不上这个等价性 —— 它只在以后走路线 B 时有意义（我们管线产出的 token 能直接喂社区脚本）。

**验收**（§6.4 的 `roundtrip.py` 会打印）：token 数 == latent 帧数 == `mert.npy` 行数；id 落在 `[0, 32768)`。

### 6.4 token → 音频回环

**它做什么**：拿 §6.2 的三样产物，走完 §6 开头那张图里 `roundtrip.py` 负责的后半条链，产出能听的音频。

| 步骤 | 干什么 |
|---|---|
| 1 | 加载 `YuE2-3B`（bf16），把 `nar_lora_joint_v9` 合并进 NAR 分支（`W += B @ A`；`vae2llm` / `llm2vae` 整体替换） |
| 2 | 加载 head `tokenizer_head_joint_v9`，对 `mert.npy` 滑窗出 token（§6.3 的 `predict()`） |
| 3 | 打印 `repeat` / `unique` 两个指标（§6.5 就看它们） |
| 4 | `synthesize()` 用 NAR 把 token 渲染成 latent → `vae.decode_tiled()` 解码 → 写 48 kHz flac |

输出：`/M101/yue2/tok/full/listen_real/roundtrip_<name>.flac`。

这个脚本**不在社区仓库里**，是把社区的 `joint.py:149-153` / `joint_v6.py:206-210`（NAR 采样 + VAE 解码 + 写 flac）
和 `ar_generate.py` 的 `merge()`（LoRA 合并）拼起来的：

```bash
cat > /M101/yue2/scripts/roundtrip.py <<'PYEOF'
"""token -> NAR -> VAE -> flac：把 prep_real.py 出来的 token 渲染成音频。"""
import glob, os, sys
import numpy as np, torch, soundfile as sf

os.environ.setdefault("HF_HOME", "/ssd/.cache/huggingface")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_io import load_ckpt
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.modeling_vae import YuE2VAE
from yue2.nar import synthesize

WS = "/M101/yue2"
NAR_CK = os.environ.get("NAR_CK", f"{WS}/tok/full/nar_lora_joint_v9.safetensors")
dev = "cuda"

snap = glob.glob("/ssd/.cache/huggingface/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]
vsnap = glob.glob("/ssd/.cache/huggingface/hub/models--m-a-p--YuE2-Vae/snapshots/*")[0]
model = YuE2ForCausalLM.from_pretrained(snap, local_files_only=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval().to(dev)
model.requires_grad_(False)

# --- 合并 NAR LoRA：W += B @ A（scale 1.0，无 alpha）；vae2llm/llm2vae 是整体替换
nar = load_ckpt(NAR_CK, dev)
it = iter(nar["lora"])
with torch.no_grad():
    for layer in model.model.layers:
        for mod, names in ((layer.nar_self_attn, ("q_proj","k_proj","v_proj","o_proj")),
                           (layer.nar_mlp, ("gate_proj","up_proj","down_proj"))):
            for n in names:
                A = next(it).to(dev).float(); B = next(it).to(dev).float()
                lin = getattr(mod, n)
                lin.weight.add_((B @ A).to(lin.weight.dtype))
    model.vae2llm.load_state_dict({k: v.to(torch.bfloat16) for k, v in nar["io"]["vae2llm"].items()})
    model.llm2vae.load_state_dict({k: v.to(torch.bfloat16) for k, v in nar["io"]["llm2vae"].items()})

# --- 滑窗 argmax（与 ar_prep.py / make_semantic.py 同一套逻辑）
VOCAB, WIN, D, L, H = 32768, 512, 512, 8, 8
import torch.nn as nn
class Tok(nn.Module):
    def __init__(s, din):
        super().__init__()
        s.inp = nn.Linear(din, D); s.pos = nn.Parameter(torch.zeros(1, WIN, D))
        layer = nn.TransformerEncoderLayer(D, H, 4*D, dropout=0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, L); s.norm = nn.LayerNorm(D); s.head = nn.Linear(D, VOCAB)
    def forward(s, x): return s.head(s.norm(s.enc(s.inp(x) + s.pos[:, :x.shape[1]])))

head = Tok(1024).to(dev).eval()
head.load_state_dict(load_ckpt(f"{WS}/tok/full/tokenizer_head_joint_v9.safetensors", dev)["model"])

def instnorm(x):
    x = x.astype(np.float32); return (x - x.mean(0)) / (x.std(0) + 1e-5)

@torch.no_grad()
def predict(x):
    T = len(x); out = np.zeros(T, dtype=np.int64)
    starts = list(range(0, max(1, T - WIN + 1), WIN // 2))
    if starts[-1] + WIN < T: starts.append(max(0, T - WIN))
    for s0 in starts:
        xw = x[s0:s0 + WIN]; n = len(xw)
        if n < WIN: xw = np.pad(xw, ((0, WIN - n), (0, 0)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = head(torch.tensor(xw[None], device=dev))[0, :n].float().argmax(-1).cpu().numpy()
        lo = s0 + (0 if s0 == 0 else WIN // 4)
        hi = s0 + n - (0 if s0 + n >= T else WIN // 4)
        out[lo:hi] = pred[lo - s0:hi - s0]
    return out

vae = YuE2VAE.from_pretrained(vsnap, decoder_only=True, device=dev, local_files_only=True)
os.makedirs(f"{WS}/tok/full/listen_real", exist_ok=True)

for d in sorted(glob.glob(f"{WS}/real/prep/*")):
    name = os.path.basename(d)
    mert = instnorm(np.load(f"{d}/mert.npy"))
    lat = np.load(f"{d}/lat.npy")
    prefix = [int(v) for v in np.load(f"{d}/prefix.npy")]
    n = min(len(mert), len(lat))
    toks = predict(mert[:n])
    rep = float((toks[1:] == toks[:-1]).mean())
    uniq = len(set(toks.tolist())) / len(toks)
    print(f"{name}: frames {n} repeat {rep:.4f} unique {uniq:.3f}", flush=True)
    with torch.inference_mode():
        z = synthesize(model, prefix, [int(v) for v in toks], 4242, steps=32).float().cpu()
    with torch.inference_mode():
        audio = vae.decode_tiled(z.T[None].contiguous(), core_frames=750, halo_frames=16,
                                 output_device="cpu")
    sf.write(f"{WS}/tok/full/listen_real/roundtrip_{name}.flac",
             audio[0].float().clamp(-1, 1).T.numpy(), 48000, subtype="PCM_24")
    print(f"RENDER DONE {name}", flush=True)
PYEOF

/home/luke/miniconda3/envs/yue2/bin/python /M101/yue2/scripts/roundtrip.py
```

### 6.5 路线 A 的验收标准

`roundtrip.py` 每首歌会打一行 `<name>: frames N repeat 0.xxxx unique 0.xxx`，对着这行看：

| 检查 | 期望 | 不达标说明 |
|---|---|---|
| `frames` | == latent 帧数 == `mert.npy` 行数 | §6.2 的 `mert-lat frame diff` 不为 0 |
| token id 范围 | `[0, 32768)` | head 权重不对 |
| `repeat`（相邻 token 相同的比例） | < 10%（社区 v5 在真实音频上 3.0%） | 太高 = head 没适配你的音频 → 走路线 B |
| `unique`（唯一 token 占比） | **没有固定阈值**——随歌长下降。实测同一个 v9 head 在 minted 曲目上：2663 帧 → 0.620、8024 帧 → 0.285（基准表见 [test_A.md](./test_A.md) §5.5） | 明显低于**同长度**基准 = head 塌成少数几个 token → 走路线 B |
| 回环音频 | 能播放、48 kHz 立体声、时长 ≈ 原曲 | 听感发闷/糊 = NAR LoRA 或 latent 对不上 |

**听完就完了**：路线 A 不改任何权重，只回答一个问题 —— 社区的 head 在你的音频上出的 token 健不健康。
不健康（`repeat` 高、`unique` 低）才需要路线 B 去训 head + NAR LoRA。

---

## 7. 路线 B — 把 head / NAR LoRA 适配到自己的音频

> 目标：社区的 head 是在 YuE2 自己生成的歌上训的。你的真实录音有混音、母带、乐器编配差异，
> 所以要在自己的音频上再训一轮（head + NAR LoRA 一起），NAR 的 flow loss 当老师。

### 7.1 准备 minted 正则化数据

joint 训练每一步都要：
- **head**：从 minted 语料里取一批窗口，算 soft-CE（防止 head 只认你的风格而忘掉通用性）
- **NAR LoRA**：25% 的窗口用 minted 的**真 token + minted 的真 latent**（防止 LoRA 崩掉）

所以每首 minted 歌要备齐下面这些 —— 前四行从 HF 下载，最后一行是本地算出来的（§7.2）：

```
/M101/yue2/yue2-corpus/tracks/<pid>/audio.flac      原始音频（149.3 GB，路线 B 必需，理由见下）
/M101/yue2/yue2-corpus/tracks/<pid>/semantic.npy    真 semantic token
/M101/yue2/yue2-corpus/tracks/<pid>/latent.npy      真 VAE latent
/M101/yue2/yue2-corpus/tracks/<pid>/request.json    {style, lyrics, seed}
/M101/yue2/tok/full/feats/<pid>.npy                 MERT 特征（4 层，index 3 = layer 20）← 本地算
```

**为什么路线 B 连 `audio.flac` 都必须下**（149.3 GB，占语料的 96%）：

1. `feats/<pid>.npy` 只能由 `extract_full.py` 从 `audio.flac` 算出来（`extract_full.py:19`）；
2. `joint.py:55` / `joint_v6.py:55` 正是用 `glob(f"{W}/feats/*.npy")` **列 minted 曲目清单**的 —— `feats/` 不是附属品，它就是训练脚本眼里的「曲目表」；
3. 脚本一启动（`joint.py:58` / `joint_v6.py:59`）就**无条件**对清单里每首调 `load_m()`，读 `feats/<pid>.npy` + `tracks/<pid>/semantic.npy`，不管 `train_head` 是 0 还是 1；`evaluate()` 里的 `minted_top1` 也靠它。

于是：不下 `audio.flac` → 没有 `feats/` → `pids` 是空列表 → `mbatch()`（`joint.py:64` / `joint_v6.py:65`）里 `random.choice([])` 直接 `IndexError`，路线 B 根本起不来。

**例外**：路线 C 的 `ar_prep.py:36-39` 只读 `item.json` + `request.json` + `semantic.npy`，可以不下 `audio.flac` 和 `latent.npy`。

下载**直接落到 `/M101/dataset/yue2-minted-corpus`**（用 `local_dir`，`HF_HOME` 也指到 `/M101/dataset/`，全程不碰 `/ssd`）。

**全量（推荐）**：`/M101` 当时剩 277 GB，155 GB 一次下完最省事（**本机已下完**；现在 `/M101` 剩 119 GB）：

```bash
export HF_HOME=/M101/dataset/.cache/huggingface   # 注意：不是 /ssd，下载不许占 /ssd
mkdir -p /M101/dataset/yue2-minted-corpus
/home/luke/miniconda3/envs/yue2/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Mothersuperior/yue2-minted-corpus", repo_type="dataset",
    local_dir="/M101/dataset/yue2-minted-corpus")
print("downloaded to", p)
EOF
```

> `local_dir` 模式下文件是**真文件**（不是指向 `blobs/` 的软链），所以 `/M101/dataset/yue2-minted-corpus/tracks/<pid>/…` 就是最终位置。
> 目录里还会多一个 `.cache/huggingface/` 元数据目录（huggingface_hub 0.36 的行为），不用管它。

下完把语料**整理成社区脚本要的目录结构**。我们在 `/M101/yue2/yue2-corpus/tracks/<pid>/` 建一个真目录，
里面每个文件一个软链指向 `/M101/dataset/yue2-minted-corpus/tracks/<pid>/…` —— 这样既不用复制 155 GB（`/M101/yue2` 和 `/M101/dataset/yue2-minted-corpus` 现在同在 `/M101`，软链零成本），`extract_full.py` 又能直接 `sf.read(f"{d}/audio.flac")`：

```bash
mkdir -p /M101/yue2/yue2-corpus/tracks
for d in /M101/dataset/yue2-minted-corpus/tracks/*/; do
  pid=$(basename "$d")
  mkdir -p "/M101/yue2/yue2-corpus/tracks/$pid"
  for f in audio.flac semantic.npy latent.npy request.json item.json config.json; do
    [ -e "$d$f" ] && ln -sfn "$d$f" "/M101/yue2/yue2-corpus/tracks/$pid/$f"
  done
done
ls /M101/yue2/yue2-corpus/tracks | wc -l          # 应该是 4720
```

体积核对：全量 ≈ **155 GB**（`audio.flac` 149.3 GB + `latent.npy` 5.14 GB + `semantic.npy` 80 MB + json 20 MB）。
只下 json/latent/semantic 是 5.3 GB，但那样路线 B 跑不起来（见上面的说明）。

> 想先只跑通流程：给 `snapshot_download` 加 `allow_patterns`（**记得把 `audio.flac` 带上**），例如
> `allow_patterns=["tracks/<pid 前缀>*/audio.flac", "tracks/<pid 前缀>*/semantic.npy", …]`，然后 `ls /M101/yue2/yue2-corpus/tracks | wc -l` 确认数量。
> `joint_v6.py` 的 `MINTED_CAP` 默认 4,000，语料少于 4,000 首时自动按实际数量走；`joint.py` 没有上限，会把**全部** `feats/` 读进内存。

### 7.2 算 minted 的 MERT 特征

`extract_full.py` 读 `audio.flac` 产出 `feats/<pid>.npy`（`[4,T,1024]` fp16，**实测平均 35.6 MB/首** = 8192 B/帧，全量 4,720 首 ≈ **164.6 GB**，落在 `/M101/yue2/tok/full/feats/`，不占 `/ssd`）—— ⚠️ `/M101` 只剩 119 GB，**全量放不下**，见 §2.2。
它是路线 B 的硬前提（见 §7.1），并且要 **scipy**（`extract_full.py:3` 的 `resample_poly` → §3.1 得先装好）+ 3090（§3.4）。

- §7.1 下了**全量** → 直接 `cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python extract_full.py`（实测 1.7 s/首 → 4,720 首 ≈ 2.2 小时；**但磁盘放不下 164.6 GB**，先看 §2.2），下面两条都不用看
- §7.1 只下了 N 首 → 先按下面「补下音频」把 `audio.flac` 补齐
- 压根不想下 → 看下面「零下载」

**补下音频（只下 N 首时才用）**：把前 N 首的 `audio.flac` 补下来，再跑 `extract_full.py`

```bash
# 先列出要下的 pid（从已经摆好的 tracks 目录里挑）
ls /M101/yue2/yue2-corpus/tracks | head -1000 > /M101/yue2/pids_1000.txt

HF_HOME=/M101/dataset/.cache/huggingface /home/luke/miniconda3/envs/yue2/bin/python - <<'EOF'
import os
from huggingface_hub import hf_hub_download
WS = "/M101/yue2"
for pid in open("/M101/yue2/pids_1000.txt").read().split():
    p = hf_hub_download("Mothersuperior/yue2-minted-corpus", f"tracks/{pid}/audio.flac",
                        repo_type="dataset",
                        local_dir="/M101/dataset/yue2-minted-corpus")
    link = f"{WS}/yue2-corpus/tracks/{pid}/audio.flac"
    if not os.path.exists(link):
        os.symlink(p, link)
    print("ok", pid, flush=True)
EOF
# 31 MB/首，1,000 首 ≈ 31 GB，落在 /M101，不占 /ssd

cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python extract_full.py        # 产出 feats/<pid>.npy，4 层 [4,T,1024] fp16
```

**零下载（本地自建语料）**：用我们自己的 `yue2.cli batch` 生成一批歌当 minted 语料（§9.2），
它们的 `semantic.npy` 就是 AR 模型自己吐的 token，再照 `extract_full.py` 的逻辑算特征。
代价是 GPU 时间，收益是 0 字节下载。
**注意**：`semantic.npy` 不能用 `make_semantic.py` 产 —— 那是社区 head 的输出，拿它当标签等于让新 head 去学社区 head（循环论证），见 §9.2 的坑。

> `extract_full.py` 输出的 `.npy` 是 **4 层** `[4,T,1024]`（KEEP=[1,8,14,20]，index 3 = layer 20）。
> `joint.py:57` 和 `train_v2.py:13` 都硬取 index 3，**必须**是这个布局。
> `joint_v6.py:57` 两种都吃。

### 7.3 跑 `joint.py`（无音频域损失）

```bash
cd /M101/yue2/scripts
export HOLD_TRACK="<held-out 的 prep 目录名>"    # 不设的话 = 第一首
/home/luke/miniconda3/envs/yue2/bin/python joint.py my_joint 3000 1 1 \
    /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
    /M101/yue2/tok/full/nar_lora_joint_v9.safetensors \
    32
```

参数：`joint.py <name> <steps> <train_head 0|1> <train_lora 0|1> <init_head> <init_lora|none> [rank]`

- `train_head=1` → head 也训（用 soft-CE + ALPHA=0.25 的近邻软标签）
- `train_lora=1` → NAR LoRA 也训（rank 32，作用在 `nar_self_attn.{q,k,v,o}` + `nar_mlp.{gate,up,down}`，
  外加 `vae2llm` / `llm2vae` 的**整体替换权重**）
- 三个学习率：head 1e-4（wd 0.05）/ LoRA 5e-5 / io 2e-5
- 25% 的 flow 窗口用 minted 数据当正则项

**验收**：

```
EVAL step 0 real_nar 1.1590 minted_top1 0.1890 real_repeat 0.093
...
EVAL step 3000 real_nar 0.9810 minted_top1 0.1870 real_repeat 0.030
RESULT my_joint: best real_nar 0.9810 (start 1.1590)
```

| 指标 | 期望 | 含义 |
|---|---|---|
| `real_nar` | 下降 | held-out 真音频的 flow loss |
| `minted_top1` | **基本不变**（~18–19%） | head 没有过拟合到你的风格 |
| `real_repeat` | 下降（9.3% → 3.0%） | token 重复率降了 = head 变健康 |

> 社区 v1→v5 的真实数据：real_nar 1.159 → 0.981，minted_top1 18.9% 不变，repeat 9.3% → 3.0%。

### 7.4 跑 `joint_v6.py`（带音频域损失，社区 v6–v9 用的就是这个）

**这一步是复现社区最新成果的核心**，但有三个坑必须先堵（外加一个挑 checkpoint 的陷阱，在本节末尾）。

#### 坑 1：`HOLD` 写死了别人的歌名

`joint_v6.py:16`：`HOLD="05_crossing_the_frame"`。如果不改，`holds` 是空列表，
第 60 行 `hold=holds[0]` 直接 `IndexError`。

```bash
export HOLD="<held-out 的 prep 目录名>"           # 逗号分隔可多个
```

#### 坑 2：`AUX_W` 默认是 0

`joint_v6.py:15`：`AUX_W=float(os.environ.get("AUX_W","0"))`。不显式设置的话，
**音频域损失整个不生效，而且不报错**。必须显式导出。

#### 坑 3：`audio_path()` 认不出你的文件 → 音频损失静默消失

`joint_v6.py:97-101`：

```python
def audio_path(name):
    tag,_,base = name.partition("__")
    if tag=="coheed": c=[f"{WS}/real/coheed/{base}.flac"]
    else: c=glob.glob(f"{WS}/ComfyUI/input/train/{tag}/{base}.*")
    c=[p for p in c if p.lower().endswith((".flac",".mp3",".wav"))]
    return c[0] if c else None
```

`name` 是 prep 目录名。我们的 `song_id` 形如 `rock__song01`，所以 `tag="rock"`、`base="song01"`，
它会去找 `/M101/yue2/ComfyUI/input/train/rock/song01.*`。**要么把原始音频放那儿，要么改这个函数。**

最省事：建软链。

```bash
mkdir -p /M101/yue2/ComfyUI/input/train
# 对每个 prep 目录 <tag>__<base>：
#   /M101/yue2/ComfyUI/input/train/<tag>/<base>.flac -> 原始音频
```

或者干脆改 `audio_path()`，让它直接去 `/M101/yue2/real/artist/<name>.*` 找：

```python
def audio_path(name):
    c = glob.glob(f"{WS}/real/artist/{name}.*")
    c = [p for p in c if p.lower().endswith((".flac",".mp3",".wav"))]
    return c[0] if c else None
```

#### 堵完三个坑之后的完整命令

```bash
cd /M101/yue2/scripts
mkdir -p /M101/yue2/tok/full/listen_real

# joint_v6.py 用 torch.load，不吃 safetensors —— 先转成 .pt
/home/luke/miniconda3/envs/yue2/bin/python - <<'EOF'
import sys, torch
sys.path.insert(0, "/M101/yue2/scripts")
from ckpt_io import load_ckpt
WS = "/M101/yue2"
torch.save(load_ckpt(f"{WS}/tok/full/tokenizer_head_v5_30k.safetensors"), f"{WS}/tok/full/head_init.pt")
torch.save(load_ckpt(f"{WS}/tok/full/nar_lora_joint_v4.safetensors"),  f"{WS}/tok/full/nar_init.pt")
print("converted")
EOF

export HOLD="<held-out 的 prep 目录名>"
export MINTED_CAP=4000 AUX_W=4.0 AUX_TMAX=0.4 AUX_FR=150
/home/luke/miniconda3/envs/yue2/bin/python joint_v6.py my_audio_loss_run 3000 1 1 \
    /M101/yue2/tok/full/head_init.pt /M101/yue2/tok/full/nar_init.pt 32
```

> `AUX_W` 的四个档位就是社区的 v6–v9 扫描：
>
> | 运行名 | `AUX_W` |
> |---|---:|
> | joint_v6 | 0.3 |
> | joint_v7 | 1.0 |
> | joint_v8 | 2.0 |
> | joint_v9 | 4.0 |
>
> **重要**：这四轮是**并行扫描，不是链式**。v6/v7/v8/v9 都从
> `tokenizer_head_v5_30k` + `nar_lora_joint_v4` 出发，各跑 3,000 步，数据完全一样，只改 `AUX_W`。
> 想复现就四个都跑，别把 v8 接到 v9 后面。

#### 验收

| 检查 | 期望 | 怎么看 |
|---|---|---|
| `aux` 不为 0 | 真实窗口且 `t<=0.4` 时 > 0 | 日志里 `step N ... aux 0.xxx`。若永远是 `aux 0.000` → `audio_path()` 没映射上 |
| `real_mel` | 有数值 | 日志里 `real_mel 4.xx dB`。社区 v9 ≈ 4.29 / 4.48 / 4.44 dB |
| `minted_top1` | 不变（~18.7–19.0%） | 音频损失不能把 head 训歪 |
| `real_nar` | 几乎不动（0.981 → 0.984） | 音频项和 latent 项**不冲突**是设计目标 |
| 产出 | `/M101/yue2/tok/full/my_audio_loss_run/head_{best,last}.pt`、`lora_{best,last}.pt`、`train.log` | |
| 回环渲染 | `/M101/yue2/tok/full/listen_real/real_pred_my_audio_loss_run_*.flac` | 需要 `mkdir -p listen_real`，否则最后一步崩 |

#### 挑 checkpoint 的坑：`best` 是按 latent loss 选的

`joint_v6.py:188`：`if e<best` —— `e` 是 **held-out latent flow loss**，不是音频域指标。
所以 `head_best.pt` 未必是听觉最好的那个。社区作者自己也说
「`best` is selected by held-out latent flow loss, not the auxiliary spectral metric or a listening score」。
要挑就自己比 `train.log` 里每 100 步的 `real_mel`，或者每个 checkpoint 都渲染一版听。

---

## 8. 路线 C — 艺术家 AR LoRA（文本 → 该艺术家的歌）

> 目标：喂一段 style + 歌词，让 YuE2 用**这个艺术家**的音色唱出来。

### 8.1 输入准备

`/M101/yue2/real/artist/<name>.flac` + `<name>.lyrics.txt` + `<name>.txt`（§6.1 已备好）。

**歌词必须是完整的、带段落标签的**：

```
[verse]
Line one of the verse
Line two of the verse

[chorus]
The hook line
```

截断的歌词会毁掉结构（社区 README 明确警告）。

### 8.2 `cursor_prep.py` — 歌词游标目标

流程：Demucs 分离人声 → MMS_FA 强制对齐 → 每帧「当前该唱哪个词」的目标。

```bash
cd /M101/yue2/scripts
/home/luke/miniconda3/envs/yue2/bin/python cursor_prep.py
```

需要 demucs 已装（§3.1）。它会调
`/M101/yue2/yue2venv/bin/python -m demucs --two-stems=vocals -n htdemucs -o /M101/yue2/real/stems <flac>`，
产出 `/M101/yue2/real/stems/htdemucs/<name>/vocals.wav`。

**验收**（每行一首）：

```
<name>: 214 words | 3s..212s of 240s | mean score 0.87 | monotonic True | max gap 4.2s
CURSOR PREP DONE
```

| 字段 | 期望 | 不达标说明 |
|---|---|---|
| `mean score` | > 0.6 | 对齐质量差，换 Demucs 模型或检查歌词版本 |
| `monotonic` | `True` | 词序乱了，对齐不可信 |
| `max gap` | < 15 s | 有大段没对上（通常是副歌重复被歌词文件漏了） |

> 我们的替代方案：我们已经有 NetEase LRC 的**逐行时间戳**（`make_text_conditions.py` 写的
> `text.json` 里的 `lyric_lines`），不需要跑 Demucs + MMS_FA 也能做「按行」的游标。
> 词级精度不如 MMS_FA，但省掉一个重模型和大量时间。见 §11。

### 8.3 `ar_prep.py` — 组装 AR 训练集

```bash
cd /M101/yue2/scripts
# 用你自己训出来的 head（路线 B 的产物），或者直接用社区的 v9 head
/home/luke/miniconda3/envs/yue2/bin/python ar_prep.py /M101/yue2/tok/full/my_joint/head_best.pt
# 没跑过路线 B 的话：
/home/luke/miniconda3/envs/yue2/bin/python ar_prep.py /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors
```

它做两件事：
1. 把 `/M101/yue2/real/prep/*` 的 MERT 特征过 head → token，作为**艺术家歌**的 token 流
2. 把 `/M101/yue2/yue2-corpus/tracks/*` 的**真** token 作为 **minted** 数据

输出 `/M101/yue2/real/ar/dataset.pt`，每条：`{name, src, style, lyrics, prefix, codec}`，
`src ∈ {artist, minted, minted_val}`。`minted_val` 是 5% 的 pid-hash 留出集，
它的 loss 应该**保持平稳**（不涨不跌）。

> **head 和 NAR LoRA 必须配对**。AR LoRA 学的是「head 那套 dialect 的 token 流」，
> NAR LoRA 学的是「怎么把 head 那套 token 渲染成真实录音」。
> 用了自己训的 head，就用对应的 NAR LoRA（路线 B 的 `lora_best.pt`）；
> 用社区的 v9 head，就配 `nar_lora_joint_v9`。
>
> `ar_prep.py` 接受 `.safetensors`（它用 `ckpt_io.load_ckpt`），
> 但 `joint.py` 存的 `head_best.pt` 是 `torch.save` 的 dict，两者都能读。

> **README 与代码不一致（重要）**：社区 README 第 66–67 行说「`ar_prep.py` merges the regularizer pack
> into `dataset.pt`（`ar_prep.py` expects the pack's records; point it at the downloaded file）」，
> 但 `ar_prep.py:36` 实际读的是 `/workspace/yue2-corpus/tracks/*`。
> **代码为准**：必须把 minted 语料按目录摆好（§7.1 的 `semantic.npy` + `request.json` + `item.json`），
> 100 MB 的 regularizer pack 在这条路上用不上。

**验收**：

```
artist 12 mean frames 3820
minted 4720
AR PREP DONE 4732
```

### 8.4 `ar_lora_cursor.py` — 训 AR LoRA

```bash
cd /M101/yue2/scripts
export SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200
/home/luke/miniconda3/envs/yue2/bin/python ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
```

参数：`ar_lora_cursor.py <name> <steps> <rank> <artist_frac> <init|none> <lr> <cursor_weight>`

| 参数 | 值 | 含义 |
|---|---|---|
| steps | 1600 | **不要训更长**，~1,500 步后开始背谱 |
| rank | 64 | AR LoRA 作用在 `self_attn.{q,k,v,o}` + `mlp.{gate,up,down}`（28 层） |
| artist_frac | 0.5 | 50% 艺术家样本 + 50% minted 正则 |
| init | none | 可以填一个已有的 AR LoRA 继续训 |
| lr | 1e-4 | |
| cursor_weight | 0.08 | 歌词游标损失的权重 |

会产出 `best.pt` / `last.pt` / `step-{600,800,1000,1200,1400,1600}.pt`。

**验收**：

| 检查 | 期望 | 说明 |
|---|---|---|
| `cursor` 日志 | 不是 `nan` | 若是 `nan` → 游标目标全被 `cursor_targets()` 拒了（§12 故障 9） |
| `artist` CE | 下降 | 艺术家歌的 token 交叉熵 |
| `minted_val` CE | **基本平稳** | 涨了 = LoRA 破坏了 YuE2 的通用 token 语法 |
| step 800 | 社区作者的选点 | 用耳朵挑，别只看 loss |

### 8.5 `ladder.sh` — 每个 checkpoint 渲染同一 prompt，按耳朵挑

> **`ladder.sh` 有个 cwd 依赖**：第 5 行是 `PY="/workspace/yue2venv/bin/python -u"; cd /workspace/tok/full`，
> 打完补丁后变成 `cd /M101/yue2/tok/full`，之后用**裸文件名**调 `ar_generate.py`。
> 所以 `ar_generate.py` 和它 `import` 的 `ckpt_io.py` **必须拷进 `/M101/yue2/tok/full/`**，否则报 `No such file or directory`。
> 它用的是 `/M101/yue2/yue2venv/bin/python`（§4.2 建的软链），不是 `/home/luke/miniconda3/envs/yue2/bin/python`；第二个参数不填时默认 `nar_lora_joint_v4.pt`（也是 `tok/full/` 下的裸文件名）。

```bash
cp /M101/yue2/scripts/ar_generate.py /M101/yue2/scripts/ckpt_io.py /M101/yue2/tok/full/

export LADDER_STYLE_TRACK="<歌手目录名>"
export LADDER_LYRICS="<歌词文件绝对路径>"
export LADDER_SEED=12
bash /M101/yue2/scripts/ladder.sh my_lora /M101/yue2/tok/full/nar_lora_joint_v9.safetensors
```

它会遍历 `/M101/yue2/tok/full/my_lora/step-*.pt`，每个都渲染一版同一 prompt，
输出在 `/M101/yue2/tok/full/gen/`（`my_lora_step600_ladder.flac` 这种命名）。

可选：`FINALS=<file>`，文件每行 `tag style_track lyrics_file seed`，用 `best.pt` 再渲染若干条。

### 8.6 `ar_generate.py` — 正式生成

```bash
cd /M101/yue2/scripts
/home/luke/miniconda3/envs/yue2/bin/python ar_generate.py /M101/yue2/tok/full/my_lora/step-800.pt \
                  /M101/yue2/tok/full/nar_lora_joint_v9.safetensors \
                  out_tag "<style_track 名>" "<lyrics.txt 路径>" 12
```

- `<style_track 名>`：指的是 `/M101/yue2/real/artist/<name>`（脚本读它的 `.txt` 当 style）
- LoRA 强度：`AR_SCALE=0.8 /home/luke/miniconda3/envs/yue2/bin/python ar_generate.py ...`
- 用原版模型：两个 LoRA 参数都传 `none`

**Cover 模式**（把任意录音转成翻唱）：

```bash
ABC_FILE=score.abc COT=melody STRIP_TEMPO_KEY=1 /home/luke/miniconda3/envs/yue2/bin/python ar_generate.py ...
```

`STRIP_TEMPO_KEY` 会把 style 里的 BPM 和调性删掉，避免和 ABC 打架。

`ar_generate.py` 把 LoRA **合并进 base 权重**（而不是在线加 delta），
因为 YuE2 自带的 sampler 用 CUDA graph，动态加模块会破坏它。

**验收**：

```
merged AR linears (scale 1.0): 168
merged NAR linears: 168
LoRAs loaded
GEN DONE out_tag 132.4s tokens 3310
```

- 168 = 28 层 × 6 个投影（AR 和 NAR 各 168）
- 输出：`/M101/yue2/tok/full/gen/out_tag.flac` + `out_tag_tokens.npy` + `out_tag.json`

---

## 9. 路线 D — 从零重训 head（最贵）

### 9.1 社区的三种训法

| 脚本 | 训什么 | 需不需要 token 标签 | 需不需要真音频 |
|---|---|---|---|
| `train_v2.py` | head | 要（minted 的真 token） | 要（MERT 特征） |
| `teacher_train.py` | head | 不要（NAR 当老师） | 要 |
| `joint.py` / `joint_v6.py` | head + NAR LoRA | head 要 | 要 |

`train_v2.py` 的 v2 配方（相对 v0 改了 4 点）：per-track 实例归一化、混入增强音频变体、
近邻软标签 CE、dropout 0.2。

```bash
cd /M101/yue2/scripts
/home/luke/miniconda3/envs/yue2/bin/python train_v2.py my_head 30000 1     # <outname> <steps> <use_aug 0|1>
```

社区 v5 head 用的是更激进的配方：AdamW lr 5e-4 / betas (0.9,0.99) / wd 0.01、30,000 步、cosine。
held-out top-1 **18.9%**、top-5 45.0%、top-1-or-neighbour 34.1%。

### 9.2 本地自建 minted 语料（省 155 GB）

我们自己的 `YuE2Pipeline` 生成出来的歌，其 semantic token 就是**官方格式**的
（AR 模型直接吐 32,768 码本里的 id），所以完全可以当 minted 语料用：

```bash
/home/luke/miniconda3/envs/yue2/bin/python -m yue2.cli batch --input requests.jsonl --output /M101/dataset/minted --concurrency 2
```

生成的每首歌自己带：

| 文件 | 内容 |
|---|---|
| `semantic.npy` | 真 semantic token（官方 id 空间） |
| `latent.npy` | VAE latent |
| `audio` | 渲染出的音频（用来算 MERT 特征） |
| `request.json` | style / lyrics / seed |

然后照 `extract_full.py` 的逻辑算 MERT 特征，凑出 `feats/<pid>.npy`。

**注意一个坑**：如果用**社区 head**（而不是官方的、我们拿不到的 tokenizer）给我们的音频出 token，
那训出来的 head 就是「在学社区 head 的输出」——循环论证。
所以本地自建语料时，`semantic.npy` 必须来自 **AR 模型自己吐的 token**（`yue2.cli` 的输出），
而不是 `make_semantic.py` 的结果。

### 9.3 时间与磁盘预算

| 项 | 数字 |
|---|---|
| `extract_full.py` | 4,720 首 × 实测 1.7 s/首（3090）≈ 2.2 小时；输出 4 层 fp16 ≈ **164.6 GB**（`/M101` 剩 119 GB，放不下） |
| `train_v2.py` 30,000 步 | batch 32 × 512 帧 ≈ 12–20 小时 |
| `joint.py` 3,000 步 | ≈ 3–5 小时 |
| `joint_v6.py` 3,000 步（含 VAE 解码）| ≈ 6–10 小时 |

**磁盘**：`feats/` 是大头，而且比旧估算大 4 倍 —— 实测 8192 B/帧 × 21,577,191 帧（平均 4571 帧/首）
→ 4 层全量 ≈ **164.6 GB**，而 `/M101` 只剩 119 GB → **放不下**。只留 layer 20 能砍到 ≈ 41.2 GB
（`joint_v6.py` 兼容单层布局，但 `joint.py` / `train_v2.py` 硬取 `[3]` 就废了）；或者只算一部分
（`extract_full.py 1000` ≈ 35 GB）。

---

## 10. 把社区产物接回我们自己的 `training/` 流水线

### 10.1 已经接好的部分

| 社区的东西 | 我们的对应物 | 状态 |
|---|---|---|
| `tokenizer_head_joint_v9` 的推理 | `training/scripts/make_semantic.py` | ✅ 逐行等价（滑窗 + 掐头尾 128 帧的逻辑相同） |
| `assets/sem_nbr_*.npy` | `training/assets/sem_nbr_*.npy` | ✅ md5 一致 |
| `prep_real.py` 的 MERT 特征 | `training/scripts/make_semantic.py` 的 `mert_features()` | ✅ 同样是 layer 20 @25 Hz + 线性插值到 `ceil(S/24)` |
| `prep_real.py` 的 VAE latent | `training/scripts/make_latents.py` | ✅ 同一套 `YuE2VAE` |
| prompt prefix | `training/scripts/build_dataset.py` | ✅ 用同一套 `yue2.protocol.token_prefixes` |

### 10.2 建议接的两件事

**① 让 `make_semantic.py` 读本地 head 权重，不要每次联网。**

§5 已经把 head v9 软链进 `/M101/yue2/tok/full/`，这里只要再导出一个环境变量：

```bash
export YUE2_SEMANTIC_HEAD=/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors
```

`make_semantic.py:86` 已经支持 `YUE2_SEMANTIC_HEAD` 指向本地文件（不设时回落到从 HF 下载）。

**② 把 NAR LoRA 接进推理。**

我们 `src/yue2/pipeline.py` 目前没有 LoRA 接口。要用社区的 NAR LoRA 渲染，
需要在 `YuE2Pipeline` 加载模型之后合并权重（§6.4 的代码就是模板）。

---

## 11. 社区做法 vs. 我们的做法：三个可以做得更好的地方

### 11.1 LTAS 指标（社区最大的缺口）

社区 v6–v9 的选型完全依赖 **LTAS**（long-term average spectrum distance，dB）——
作者原话：*「Mel L1 did **not** follow the listening results, LTAS did.」*

但 `LTAS` **在社区发布的 16 个脚本里一次都没出现**（ripgrep 全仓库核对过）。
唯一算出来的音频域指标是 `joint_v6.py:130-144` 的 `eval_mel()`（log-mel L1，dB）。

**我们要自己补这个。** 建议实现（写在 `training/scripts/` 下，接到我们的评估里）：

```
LTAS(reference, estimate) = 10 * log10( mean_P |A_P(reference)| / mean_P |A_P(estimate)| )
```

其中 `A_P` 是 1/3 倍频程带的长时平均功率谱。用 `librosa` 或 `scipy.signal.stft` 分帧求平均即可。
社区报告的参考值（v9，rock / metal / bass）：**1.23 / 1.49 / 1.92 dB**。

### 11.2 minted 语料本地自建

155 GB 下载 vs. 自己生成（§9.2）。除了省盘，还让我们能控制语料的 style 分布
（比如按我们的 `CATEGORY_STYLE` 分类来配比），比公开语料更贴合我们的下游任务。

### 11.3 歌词对齐：NetEase LRC vs. Demucs + MMS_FA

社区的游标目标是**词级**的，代价是 Demucs（分离人声）+ MMS_FA（强制对齐）两个模型。
我们已经有 NetEase LRC 的**行级**时间戳——量级更粗，但零额外模型依赖。

折中方案：用行级时间戳做**行级游标**（每行唱到哪个 token），
精度介于两者之间，训练时权重可以再调。这是社区没做的。

---

## 12. 故障排查表

| # | 症状 | 原因 | 处理 |
|---|---|---|---|
| 1 | `IndexError` at `hold=holds[0]` | `joint_v6.py:16` 的 `HOLD` 写死成 `05_crossing_the_frame` | `export HOLD="<prep 目录名>"` |
| 2 | `aux 0.000` 一直不变 | `audio_path()` 找不到原始音频 → 音频域损失静默消失 | 修 `audio_path()` 或建 `/M101/yue2/ComfyUI/input/train/<tag>/<base>.flac` 软链 |
| 3 | 跑完 3,000 步但指标和 `AUX_W=0` 一模一样 | `AUX_W` 默认 **0** | 永远显式 `export AUX_W=4.0` |
| 4 | `UnpicklingError` / 权重加载报错 | `joint_v6.py` 用 `torch.load`，不吃 `.safetensors` | 用 `ckpt_io.load_ckpt` 转成 `.pt`（§7.4） |
| 5 | `IndexError: index 3 is out of bounds` | `joint.py` / `train_v2.py` 只认 4 层特征 | 用 `extract_full.py` 的输出，或换 `joint_v6.py` |
| 6 | `FileNotFoundError: /workspace/real/...` | 路径没打补丁 | `grep -rn "/workspace" /M101/yue2/scripts/*.py /M101/yue2/scripts/*.sh` 查漏（`.md` / `.json` 里的残留不算） |
| 7 | `demucs: command not found` / `No module named demucs` | §3.1 没装 | 按 §3.1.4 钉版本装（`demucs==4.1.0` + `einops` / `julius` / `lameenc` / `sphn`），并确认 `/M101/yue2/yue2venv/bin/python` 软链指向 conda env |
| 8 | 歌词游标 loss 一直是 `nan` | `artist/*.lyrics.txt` 和 `artist_lyrics/*.lyrics.txt` 不一致，或 BPE 把 `\n` 和歌词首字合并了 | 两个文件保持字节一致；确认 `cursor_targets()` 的自检通过 |
| 9 | `cursor` 一直是 `nan` 但歌词没问题 | `ar_lora_cursor.py:37` 的前缀自检失败：`tok.encode(head+lyrics+"\n")` 不等于 `prefix[1:...]` | 检查歌词首尾字符、段落标签的写法 |
| 10 | 训到 1,500 步以后开始「背歌」 | 社区原话：past ~1,500 steps the model memorises the songs | 停在 1,600 步以内，用 step-800 起步 |
| 11 | 最后一步崩在 `sf.write(...)` | `/M101/yue2/tok/full/listen_real/` 不存在 | `mkdir -p /M101/yue2/tok/full/listen_real` |
| 12 | `minted_top1` 一路下跌 | 正则化比例被破坏 | 检查 `feats/` 里的 pid 数量和 `held()` 划分 |
| 13 | `real_repeat` 居高不下 | head 没适配你的音频 | 走路线 B |
| 14 | OOM（3080 上） | 社区 README 说 24 GB 够（实测 14–18 GB） | 换 3090；或 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 15 | `joint.py` 启动时吃 19 GB 内存 | `joint.py:58` 把**全部** minted 特征读进内存 | 用 `joint_v6.py`（有 `MINTED_CAP` 上限）；或减少 minted 首数 |

---

## 13. 验收清单（打勾用）

### 路线 A

- [ ] `prep_real.py` 输出 `mert-lat frame diff 0`
- [ ] token 数 == latent 帧数 == MERT 行数
- [ ] token id 全在 `[0, 32768)`
- [ ] 回环音频能播、48 kHz、时长 ≈ 原曲
- [ ] 相邻 token 重复率 < 10%

### 路线 B

- [ ] `minted_top1` 训练前后基本不变（~18–19%）
- [ ] `real_nar` 下降（1.15 → ~0.98 量级）
- [ ] `real_repeat` 下降（~9% → ~3%）
- [ ] `aux` 列有非零值（说明音频域损失真的在跑）
- [ ] `real_mel` 有数值且量级在 4–5 dB
- [ ] `head_best.pt` / `lora_best.pt` / `train.log` 都在
- [ ] `listen_real/` 下有回环渲染

### 路线 C

- [ ] `cursor_prep.py` 的 `monotonic True`、`mean score > 0.6`
- [ ] `ar_prep.py` 输出的 artist / minted / minted_val 三类都有
- [ ] `ar_lora_cursor.py` 的 `cursor` 不为 `nan`
- [ ] `minted_val` CE 平稳
- [ ] `ladder.sh` 每个 checkpoint 都产出一版音频
- [ ] `ar_generate.py` 打印 `merged AR linears: 168` 和 `merged NAR linears: 168`

### 路线 D

- [ ] `train_v2.py` 的 top-1 接近社区的 18.9%
- [ ] `joint_v6.py` 四个 `AUX_W` 档位各自独立跑完

---

## 附录 A：命令速查

```bash
# ---- Step 0：环境（先 dry-run，版本必须钉死，见 §3.1）----
mkdir -p /M101/yue2
/home/luke/miniconda3/envs/yue2/bin/python -m pip freeze > /M101/yue2/yue2-pip-freeze-before.txt
/home/luke/miniconda3/envs/yue2/bin/python -m pip install --dry-run scipy==1.18.1 demucs==4.1.0 einops==0.8.2 julius==0.2.8 lameenc==1.9.0 sphn==0.2.1
/home/luke/miniconda3/envs/yue2/bin/python -m pip install scipy==1.18.1 demucs==4.1.0 einops==0.8.2 julius==0.2.8 lameenc==1.9.0 sphn==0.2.1

# ---- Step 1：目录 + 补丁 ----
mkdir -p /M101/yue2/{hf,tok/full/{feats,listen_real,gen},real/{artist,artist_lyrics,prep,stems,ar},yue2-corpus,yue2venv/bin,ComfyUI/input/train}
ln -sfn /ssd/.cache/huggingface /M101/yue2/hf
ln -sfn /home/luke/miniconda3/envs/yue2/bin/python /M101/yue2/yue2venv/bin/python
mkdir -p /M101/yue2/scripts \
  && cp /ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/scripts/* /M101/yue2/scripts/ \
  && sed -i "s#/workspace#/M101/yue2#g" /M101/yue2/scripts/*.py /M101/yue2/scripts/*.sh
grep -rn "/workspace" /M101/yue2/scripts/*.py /M101/yue2/scripts/*.sh || echo "OK"

# ---- Step 2：备好权重（无需下载）----
# 见 §5：四个权重 + 近邻表全部从 /ssd 的社区快照只读引用，软链/拷贝进 /M101/yue2/tok/full/
SNAP=/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5
for f in nar_lora_joint_v9.safetensors tokenizer_head_v5_30k.safetensors nar_lora_joint_v4.safetensors tokenizer_head_joint_v9.safetensors; do ln -sfn $SNAP/$f /M101/yue2/tok/full/; done
cp $SNAP/assets/sem_nbr_idx.npy $SNAP/assets/sem_nbr_cos.npy /M101/yue2/tok/full/

# ---- 路线 A ----
cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python prep_real.py
/home/luke/miniconda3/envs/yue2/bin/python /M101/yue2/scripts/roundtrip.py          # token -> NAR -> VAE -> flac

# ---- 路线 B ----
# 先下 minted 语料（155 GB 全量，落在 /M101/dataset，不占 /ssd；详见 §7.1）
HF_HOME=/M101/dataset/.cache/huggingface /home/luke/miniconda3/envs/yue2/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Mothersuperior/yue2-minted-corpus', repo_type='dataset', local_dir='/M101/dataset/yue2-minted-corpus'))"

cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python joint.py my_joint 3000 1 1 \
    /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
    /M101/yue2/tok/full/nar_lora_joint_v9.safetensors 32

export HOLD="<held-out 的 prep 目录名>"
export MINTED_CAP=4000 AUX_W=4.0 AUX_TMAX=0.4 AUX_FR=150
cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python joint_v6.py my_audio_loss_run 3000 1 1 \
    /M101/yue2/tok/full/head_init.pt /M101/yue2/tok/full/nar_init.pt 32

# ---- 路线 C ----
cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python cursor_prep.py
cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python ar_prep.py /M101/yue2/tok/full/my_joint/head_best.pt
cd /M101/yue2/scripts && SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200 \
    /home/luke/miniconda3/envs/yue2/bin/python ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
cp /M101/yue2/scripts/ar_generate.py /M101/yue2/scripts/ckpt_io.py /M101/yue2/tok/full/   # ladder.sh 的 cwd 依赖
export LADDER_STYLE_TRACK="<歌名>" LADDER_LYRICS="<lyrics.txt>" LADDER_SEED=12
bash /M101/yue2/scripts/ladder.sh my_lora /M101/yue2/tok/full/nar_lora_joint_v9.safetensors
cd /M101/yue2/scripts && /home/luke/miniconda3/envs/yue2/bin/python ar_generate.py /M101/yue2/tok/full/my_lora/step-800.pt \
    /M101/yue2/tok/full/nar_lora_joint_v9.safetensors out_tag "<style_track>" "<lyrics.txt>" 12
```

## 附录 B：关键超参速查

| 出处 | 参数 | 值 |
|---|---|---|
| `joint.py:17` | `VOCAB / WIN / D / L / H` | 32768 / 512 / 512 / 8 / 8 |
| `joint.py:17` | `LR_HEAD / LR_LORA / LR_IO` | 1e-4 / 5e-5 / 2e-5 |
| `joint.py:17` | `ALPHA / TAU` | 0.25 / 0.05 |
| `joint.py:17` | `MB / MINTED_FLOW_P` | 16 / 0.25 |
| `joint.py:23` | LoRA 初始化 | `A ~ N(0, 1/sqrt(in))`，`B = 0` |
| `joint.py:112` | LR 调度 | `min(1, st/50) * (0.2 + 0.8*0.5*(1+cos(pi*st/STEPS)))` |
| `joint.py:128` | 梯度裁剪 | 1.0 |
| `joint_v6.py:15` | `AUX_W / AUX_TMAX / AUX_FR / AUX_MARGIN` | 0 / 0.4 / 150 / 25 |
| `joint_v6.py:58` | `MINTED_CAP` | 4000 |
| `joint_v6.py:113-120` | `spec_loss` | log-mel L1 + 0.5×多分辨率 STFT + 0.5×立体声宽度 |
| `joint_v6.py:113-120` | 多分辨率窗长 | 512 / 1024 / 2048 |
| `train_v2.py:6` | `ALPHA / TAU / DROP` | 0.25 / 0.05 / 0.2 |
| `train_v2.py:8` | `BATCH / LR` | 32 / 3e-4 |
| `ar_lora_cursor.py:13` | `MAXLEN / ACC / CHUNK` | 12288 / 2 / 1024 |
| `ar_lora_cursor.py:13` | `SCHED_STEPS / CK_FROM / CK_EVERY` | 3000 / 600 / 200 |
| `nar_lora.py:15` | `WIN / HWIN / LR / LR_IO / ACC / MINTED_P` | 768 / 512 / 1e-4 / 3e-5 / 2 / 0.25 |

## 附录 C：本地核对记录

| 项 | 核对方式 | 结果 |
|---|---|---|
| 社区仓库完整源码 | `snapshot_download` 拉全仓，16 个脚本逐行读完 | 1,235 行 |
| 磁盘余量 | `df -h /M101 /ssd /`（2026-12-14 复核） | /M101 277 G（**空余在这里：数据放 /M101/dataset，工作区放 /M101/yue2**），/ssd 147 G（只读用已有 HF 缓存），/ 18 G |
| GPU | `nvidia-smi --query-gpu=name,memory.total` | 4× 3080 20 G + 1× 3090 24 G |
| minted 语料体积 | `HfApi.repo_info(files_metadata=True)` | 4,720 首，155.0 GB（audio 149.3 / latent 5.14 / semantic 0.08） |
| `MMS_FA` 可用性 | `torchaudio.pipelines.MMS_FA` | 可用（torch 2.10.0+cu128） |
| `demucs` / `scipy` | import 测试 + `pip install --dry-run` | **缺**；按现有 numpy 2.2.6 / torch 2.10.0+cu128 选定 scipy 1.18.1 + demucs 4.1.0（+ einops 0.8.2 / julius 0.2.8 / lameenc 1.9.0 / sphn 0.2.1），dry-run 实测只新增这 6 个包（§3.1） |
| 社区有没有给 scipy / demucs 版本 | 读 `README.md:44-46`、`joint_v6_README.md:38-41` | **没有**，只写了包名 |
| `/M101` 余量 | `df -h /M101` | 458 G，已用 37%，剩 277 G（数据集下这里） |
| 近邻表一致性 | md5sum | 社区 `assets/` 与 `training/assets/` 完全一致 |
| `make_semantic.py` 与 `ar_prep.py` 的 `predict()` | 逐行对读 | 等价 |
| head 参数量 | `safetensors.safe_open` 统计 | 42,817,024（其中输出层 16,809,984 = 39%） |
| `token_prefixes` 前缀格式 | 读 `src/yue2/protocol.py:108-118` | `[EOD] + tok.encode(f"{INSTR}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n") + [ABC_START, ABC_END, MUSIC_START]` |
| 软链 python 的 `sys.prefix` | 实测 | 正确解析到 conda env |
