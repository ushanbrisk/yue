# 复现 YuE2 社区版：可执行步骤

> 目标：把 [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4)
> 的做法在这台机器上跑通——**用他们发布的权重**跑推理，或者**用他们的脚本**重训 head / NAR LoRA / AR LoRA。
>
> 读不懂「社区版到底做了啥」的话，先读 [`community_tutorial.md`](./community_tutorial.md)。
> 本文只讲「怎么做」，所有命令都可以直接复制执行。
> 我们自己那套标签管线（mp3 → latent / semantic / text.json）见 [`generate_label.md`](./generate_label.md)。
>
> 最后核对时间：2026-12-12。所有行号、参数、文件大小都在本机逐条核过。

---

## 0. 一页速览

社区版交付了两样**权重** + 五样**脚本**。对应三条复现路线：

| 路线 | 目标 | 需要社区权重 | 需要训练 | 磁盘 | 大概 GPU 时间 |
|---|---|---|---|---|---|
| **A** | 把自己的录音变成 semantic token（以及回环渲染） | `tokenizer_head_joint_v9` | 否 | < 2 GB | 分钟级 |
| **B** | 把 head / NAR LoRA 适配到自己的音频风格 | `tokenizer_head_v9` + `nar_lora_joint_v9` | 是（joint） | 5.3 GB ↑ | 3,000 步 ≈ 数小时 |
| **C** | 给一个艺术家做 AR LoRA（文本 → 该艺术家的歌） | `nar_lora_joint_v4/v9` | 是（AR LoRA） | 1 GB ↑ | 1,600 步 ≈ 数小时 |
| **D** | 从零重训 head（社区版最贵的一步） | 无（自己训） | 是 | 20 GB ↑ | 数天 |

「↑」= 相对本地已有的东西额外要占的磁盘。

**核心结论先说**：

1. 路线 A **不需要训练**，用我们自己的 `training/scripts/make_semantic.py` 就等价实现了（它就是 head 的推理路径），10 分钟能验收。
2. 路线 B/C 需要 **minted 正则化数据**。社区 README 说要下 100 MB 的 regularizer pack，但**代码里 `ar_prep.py` 读的是完整的 minted 语料目录**（见 §7.3 的说明）。完整语料 155 GB，本机 `/ssd` 只剩 147 GB —— **下不下全量，要按路线裁剪**（§2.3）。
3. 社区的 `joint_v6.py` 有三处「静默失败」陷阱（音频损失无声消失、held-out 名字写死、head 权重格式），不先读 §12 就会白跑几小时。

---

## 1. 社区版到底给了什么（文件清单）

### 1.1 权重（HF repo: `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`）

| 文件 | 大小 | 内容 | 本机已有？ |
|---|---:|---|---|
| `tokenizer_head_joint_v9.safetensors` | 163.3 MB | 音频 → semantic token 的 head（v9，含音频域损失训练） | ✅ 已缓存 |
| `nar_lora_joint_v9.safetensors` | 134.0 MB | NAR 分支 LoRA（v9 配套） | ❌ 需下载 |
| `tokenizer_head_v5_30k.safetensors` | 163.3 MB | v5 head（v6–v9 的**共同初始化点**） | ❌ 需下载 |
| `nar_lora_joint_v4.safetensors` | 134.0 MB | v4 NAR LoRA（v6–v9 的**共同初始化点**） | ❌ 需下载 |
| `tokenizer_head_joint_v8/v5/v4.safetensors` | 各 163 MB | 中间版本 | ❌ 可选 |
| `nar_lora_joint_v8/v5/v4.safetensors` | 各 134 MB | 中间版本 | ❌ 可选 |
| `*.bf16.safetensors` | 一半大小 | fp16 版本，head top-1 与 fp32 一致率 98.6% | ❌ 可选（省盘） |
| `*_comfyui.safetensors` | 102–134 MB | ComfyUI 原生布局 | ❌ 我们用不上 |
| `assets/sem_nbr_idx.npy` | 2.0 MB | semantic token 近邻表（32768×16） | ✅ 已缓存 |
| `assets/sem_nbr_cos.npy` | 2.0 MB | 近邻余弦相似度 | ✅ 已缓存 |

> `assets/` 里那两张表，和我们 `training/assets/` 里的同名文件 **md5 完全一致**（2,097,280 字节），不用重复下载。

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
- `Mothersuperior/yue2-minted-corpus`（数据集，155 GB / 4,720 首，**本机没有**）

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

### 2.2 磁盘（**这是最大的约束**）

```
/ssd   1.9T   已用 92%   剩 147 GB   ← HF 缓存在这里（/ssd/.cache/huggingface）
/      916G   已用 98%   剩  18 GB   ← /home 也在这一块，不够放工作区
```

所以：

- ❌ 不能把工作区放 `/home`
- ❌ **不能下完整的 minted 语料（155 GB > 147 GB）**
- ✅ 工作区放 `/ssd/work/`
- ✅ minted 语料按路线裁剪（§2.3）

### 2.3 minted 语料裁剪方案

`Mothersuperior/yue2-minted-corpus` 共 4,720 首，按文件类型：

| 内容 | 体积 | 谁需要 |
|---|---:|---|
| `audio.flac` | **149.3 GB** | 只有 `extract_full.py` 需要（算 MERT 特征） |
| `latent.npy` | 5.14 GB | `joint.py` / `joint_v6.py` / `nar_lora.py` |
| `semantic.npy` | 0.08 GB | 全部 |
| `prefix.npy` / `abc_tokens.npy` / `score.abc` | 0.09 GB | 我们自己的流程 |
| `item.json` / `request.json` / `config.json` / … | 0.02 GB | `ar_prep.py` 需要 `item.json` + `request.json` |

**按路线取：**

| 路线 | 必须下 | 体积 |
|---|---|---|
| A（推理） | 什么都不要 | 0 |
| B（joint，head 已训好，只做 LoRA） | `semantic.npy` + `latent.npy` + `request.json` + `item.json` | **5.3 GB** |
| B'（joint，要重训 head） | 上面 + 一定数量的 `audio.flac` | 5.3 GB + 31 MB × N |
| C（AR LoRA） | `semantic.npy` + `request.json` + `item.json` | **0.1 GB** |
| D（从零训 head） | 全部 | 155 GB（装不下 → 见 §9 的本地自建方案） |

---

## 3. Step 0 — 环境

### 3.1 补依赖

`yue2` 环境缺两个东西，都是社区脚本直接 `import` 的：

```bash
export PY=/home/luke/miniconda3/envs/yue2/bin/python
$PY -m pip install scipy demucs
```

- `scipy`：`prep_real.py`、`cursor_prep.py`、`extract_full.py` 都要 `from scipy.signal import resample_poly`
- `demucs`：`cursor_prep.py` 用它分离人声（`--two-stems=vocals`）

**装完必须确认 torch 没被降级**（demucs 会拉 `dora-search` / `einops` / `julius` / `lameenc` / `openunmix`）：

```bash
$PY -c "import torch, torchaudio, scipy, demucs; print(torch.__version__, torchaudio.__version__, scipy.__version__)"
```

期望：`2.10.0+cu128 2.10.0+cu128 1.x.x`。若 torch 变成 2.8 之类，改用：

```bash
$PY -m pip install --no-deps demucs
$PY -m pip install dora-search einops julius lameenc openunmix pyyaml tqdm
```

### 3.2 验收

```bash
$PY -c "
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

1. 在 `/ssd/work/` 建一棵等价目录树；
2. 把脚本里的 `/workspace` 字面量统一替换成我们的根目录。

### 4.1 目录清单

```bash
export WS=/ssd/work/yue2-com
mkdir -p $WS/{hf,tok/full/{feats,listen_real,gen},real/{artist,artist_lyrics,prep,stems,ar},yue2-corpus,yue2venv/bin,ComfyUI/input/train}
```

各目录的用途（对照社区脚本里的常量）：

| 路径 | 谁在读 | 内容 |
|---|---|---|
| `$WS/hf` | 所有脚本的 `HF_HOME` | → `/ssd/.cache/huggingface` |
| `$WS/tok/full` | `joint*.py` 的 `W` | 训练产物 + `feats/` + `sem_nbr_*.npy` + `listen_real/` + `gen/` |
| `$WS/real/artist` | `prep_real.py` 的 `SRC`、`ar_prep.py`、`ar_generate.py` | `<name>.flac` / `<name>.txt` / `<name>.lyrics.txt` |
| `$WS/real/artist_lyrics` | `ar_prep.py` 的 `LYD`、`cursor_prep.py` 的 `LYD` | `<name>.lyrics.txt`（**权威歌词**） |
| `$WS/real/prep` | `prep_real.py` 的 `OUT`、其它脚本的 `RP` | `<name>/{mert.npy,lat.npy,prefix.npy,cursor_words.npy}` |
| `$WS/real/stems` | `cursor_prep.py` 的 `ST` | Demucs 输出 `htdemucs/<name>/vocals.wav` |
| `$WS/real/ar` | `ar_prep.py` 的输出 | `dataset.pt` |
| `$WS/yue2-corpus/tracks` | 所有 `ROOT` | minted 语料，每首一个目录 |
| `$WS/yue2venv/bin/python` | `cursor_prep.py:21` 硬编码 | → 我们的 conda python |
| `$WS/ComfyUI/input/train` | `joint_v6.py` 的 `audio_path()` | 原始录音，`<tag>/<base>.flac` |

### 4.2 建软链

```bash
ln -sfn /ssd/.cache/huggingface $WS/hf
ln -sfn /home/luke/miniconda3/envs/yue2/bin/python $WS/yue2venv/bin/python
```

软链 python 的 `sys.prefix` 会正确解析到 conda env（已实测），所以 `demucs` 能被 `-m demucs` 找到。

### 4.3 打路径补丁

```bash
export SNAP=/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5
mkdir -p $WS/scripts && cp $SNAP/scripts/*.py $SNAP/scripts/*.sh $SNAP/scripts/*.md $WS/scripts/
cd $WS/scripts
sed -i "s#/workspace#$WS#g" *.py *.sh
```

打完补丁后必须逐条核对这几处（它们不是简单的路径替换）：

| 文件 | 位置 | 改了什么 | 怎么改 |
|---|---|---|---|
| `joint_v6.py` | `:16` | `HOLD="05_crossing_the_frame"` 写死 | 改成你的 held-out 目录名，或用 `HOLD=` 环境变量 |
| `joint_v6.py` | `:97-101` | `audio_path()` 只认 `coheed__<name>` 和 `<tag>__<name>` | 见 §7.4，**必须改** |
| `joint_v6.py` | `:15` | `AUX_W` 默认 0 | 永远显式导出 `AUX_W` |
| `cursor_prep.py` | `:21` | `/workspace/yue2venv/bin/python` | `sed` 已处理，但要确认软链存在 |
| `joint_v6.py` | `:32,35` | 用 `torch.load` 而不是 `ckpt_io.load_ckpt` | 权重要先转成 `.pt`（§6.2） |
| `joint.py` / `train_v2.py` / `teacher_train.py` | `feats/{p}.npy` | **只认 4 层布局**，取 index 3 | 必须用 `extract_full.py` 的输出 |

### 4.4 验收

```bash
grep -rn "/workspace" $WS/scripts/ || echo "OK: 没有残留的 /workspace"
$WS/yue2venv/bin/python -c "import yue2, torch; print('yue2 from', yue2.__file__)"
```

---

## 5. Step 2 — 下载社区资产

```bash
export HF_HOME=/ssd/.cache/huggingface
$PY - <<'EOF'
import os
from huggingface_hub import hf_hub_download
REPO = "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4"
WS = os.environ["WS"]
WANT = [
    "tokenizer_head_joint_v9.safetensors",   # 路线 A/B 的 head
    "nar_lora_joint_v9.safetensors",         # 路线 B/C 的 NAR LoRA
    "tokenizer_head_v5_30k.safetensors",     # joint_v6 的初始化 head
    "nar_lora_joint_v4.safetensors",         # joint_v6 的初始化 NAR LoRA
    "assets/sem_nbr_idx.npy", "assets/sem_nbr_cos.npy",
]
for f in WANT:
    p = hf_hub_download(REPO, f)
    print("ok", f, "->", p)
    # 权重拷进 tok/full/，后面所有脚本都从那儿取
    if f.endswith(".safetensors"):
        dst = os.path.join(WS, "tok/full", os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(p, dst)
EOF
```

近邻表也要拷进 `tok/full/`（`joint.py:60` / `joint_v6.py:61` 从那里读）：

```bash
cp $SNAP/assets/sem_nbr_idx.npy $SNAP/assets/sem_nbr_cos.npy $WS/tok/full/
md5sum $WS/tok/full/sem_nbr_*.npy $SNAP/assets/sem_nbr_*.npy
```

**总下载量**：路线 B 需要的 4 个文件 ≈ 594 MB；路线 A 只需要 head（已在本地）。

---

## 6. 路线 A — 推理（不训练，10 分钟验收）

> 目标：把自己的录音变成 semantic token，并用社区的 head + NAR LoRA 回环渲染一版音频。
> 这一步**不需要 minted 语料**。

### 6.1 准备输入

社区 `prep_real.py` 期望 `$WS/real/artist/` 里有：

```
<name>.flac          原始录音
<name>.txt           style 描述（纯文本即可；脚本会按 "===LYRICS===" 切分并去掉 "Global Metadata:"）
<name>.lyrics.txt    完整歌词，带 [verse]/[chorus]/[bridge] 段落标签
```

**我们自己的流水线可以直接喂它**（`training/` 目录）：

```bash
cd /home/luke/distributed_machine_learning/YuE/training/scripts

# 1) 切片 + 体检（无损优先）
$PY prepare_audio.py --src /path/to/raw --out /ssd/work/labels

# 2) 每首歌的 style + 歌词（NetEase LRC）
$PY make_text_conditions.py --labels /ssd/work/labels --index /path/to/index.jsonl --cache /ssd/work/netease_cache

# 3) 社区 head 出 semantic token（这就是 head 的推理路径）
$PY make_semantic.py --labels /ssd/work/labels

# 4) VAE latent（joint 训练要）
$PY make_latents.py --labels /ssd/work/labels
```

然后把结果摆成社区格式（一个小脚本即可）：

```bash
cat > $WS/scripts/to_community_layout.py <<'PYEOF'
"""把我们 training/ 的 label 目录摆成社区脚本认的布局。"""
import json, os, shutil, subprocess, sys
from pathlib import Path

LABELS = Path(sys.argv[1])
WS = Path(os.environ["WS"])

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

WS=$WS $PY $WS/scripts/to_community_layout.py /ssd/work/labels
```

> **注意**：社区脚本给歌手准备的数据，文件名里带 `<tag>__<name>`（如 `coheed__05_crossing_the_frame`），
> 这是为了 `joint_v6.py` 的 `audio_path()` 能反查原始音频（§7.4）。我们的 `prepare_audio.py` 生成的
> `song_id` 本身就是 `__` 连接的（见 `prepare_audio.py:30`），正好符合这个约定。

### 6.2 跑 `prep_real.py`

```bash
cd $WS/scripts
$PY prep_real.py
```

它会为每首歌写 `$WS/real/prep/<name>/{mert.npy, lat.npy, prefix.npy}`。

**验收**：

```
<name>: frames 3888 (2.6 min) prefix 412 mert-lat frame diff 0
PREP DONE
```

- `mert-lat frame diff` 必须是 **0**（MERT 帧数 == latent 帧数）。不为 0 说明重采样对不齐，后面 NAR 的位置编码会错位。
- `frames` 应该 ≈ 时长 × 25。

### 6.3 出 token（等价于社区的 `predict()`）

`prep_real.py` **不产 token**，它只产 MERT 特征、VAE latent 和 prompt prefix。
token 是下一步的事，社区在 `ar_prep.py` / `joint.py` / `joint_v6.py` 里各有一份 `predict()`，
逻辑完全一样：

```python
starts = list(range(0, max(1, T-WIN+1), WIN//2))   # WIN=512, stride=256
if starts[-1]+WIN < T: starts.append(max(0, T-WIN))
# 每窗 argmax，然后掐掉头尾各 WIN//4=128 帧（除首尾窗外）
```

我们的 `training/scripts/make_semantic.py:126-148` 是逐行等价的实现（已核对），
所以 §6.1 步骤 3 产出的 `<labels>/<song_id>/semantic.npy` 就是这套 token。

两条路线产出的是**同一批 token**，只是存放位置不同：

| | 我们的流水线 | 社区流水线 |
|---|---|---|
| MERT 特征 | `make_semantic.py` 内部算 | `prep_real.py` → `prep/<name>/mert.npy` |
| VAE latent | `make_latents.py` → `latent.npy` | `prep_real.py` → `prep/<name>/lat.npy` |
| token | `make_semantic.py` → `semantic.npy` | `predict()`（在 `ar_prep.py` / `roundtrip.py` 里） |

跑 `prep_real.py` 是为了让**社区的脚本**能直接吃（路线 B/C 需要 `prep/<name>/` 这个布局）；
如果只走路线 A，用我们自己的三个脚本就够了，`prep_real.py` 可以跳过。

**验收**：token 数量 == latent 帧数 == `mert.npy` 行数；id 范围在 `[0, 32768)`。

```bash
$PY - <<EOF
import numpy as np, glob, os
for d in sorted(glob.glob("$WS/real/prep/*")):
    m = np.load(f"{d}/mert.npy"); l = np.load(f"{d}/lat.npy")
    print(os.path.basename(d), "mert", m.shape, "lat", l.shape, "ok" if len(m)==len(l) else "MISMATCH")
EOF
```

### 6.4 token → 音频回环

社区在 `joint.py:149-153` / `joint_v6.py:206-210` 里做这件事：NAR 采样 + VAE 解码 + 写 flac。
下面是把这两段拼起来的完整脚本（`ar_generate.py` 的 `merge()` 逻辑照抄社区的）：

```bash
cat > $WS/scripts/roundtrip.py <<'PYEOF'
"""token -> NAR -> VAE -> flac：把 prep_real.py 出来的 token 渲染成音频。"""
import glob, os, sys
import numpy as np, torch, soundfile as sf

os.environ.setdefault("HF_HOME", "/ssd/.cache/huggingface")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_io import load_ckpt
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.modeling_vae import YuE2VAE
from yue2.nar import synthesize

WS = os.environ["WS"]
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

WS=$WS $PY $WS/scripts/roundtrip.py
```

### 6.5 路线 A 的验收标准

| 检查 | 期望 |
|---|---|
| token 数量 | == latent 帧数 == `mert.npy` 行数 |
| token id 范围 | `[0, 32768)` |
| 回环音频 | 能播放、48 kHz 立体声、时长 ≈ 原曲 |
| 重复率 | 相邻 token 相同的比例 < 10%（社区 v5 报告真实音频上 3.0%） |
| 唯一 token 占比 | 社区的 v4 head 在真实音频上约 16–19% top-1 命中；重复率太高说明 head 没适配你的音频（→ 走路线 B） |

---

## 7. 路线 B — 把 head / NAR LoRA 适配到自己的音频

> 目标：社区的 head 是在 YuE2 自己生成的歌上训的。你的真实录音有混音、母带、乐器编配差异，
> 所以要在自己的音频上再训一轮（head + NAR LoRA 一起），NAR 的 flow loss 当老师。

### 7.1 准备 minted 正则化数据

joint 训练每一步都要：
- **head**：从 minted 语料里取一批窗口，算 soft-CE（防止 head 只认你的风格而忘掉通用性）
- **NAR LoRA**：25% 的窗口用 minted 的**真 token + minted 的真 latent**（防止 LoRA 崩掉）

所以必须有三样东西（每首 minted 歌）：

```
$WS/yue2-corpus/tracks/<pid>/semantic.npy    真 semantic token
$WS/yue2-corpus/tracks/<pid>/latent.npy     真 VAE latent
$WS/yue2-corpus/tracks/<pid>/request.json   {style, lyrics, seed}
$WS/tok/full/feats/<pid>.npy                MERT 特征（4 层，index 3 = layer 20）
```

下载（**不要 audio.flac**）：

```bash
export HF_HOME=/ssd/.cache/huggingface
$PY - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Mothersuperior/yue2-minted-corpus", repo_type="dataset",
    allow_patterns=["tracks/*/semantic.npy", "tracks/*/latent.npy",
                    "tracks/*/request.json", "tracks/*/item.json",
                    "tracks/*/config.json"])
print("downloaded to", p)
EOF
```

下完把语料**整理成目录结构**。HF 的 `snapshot_download` 把文件铺在
`snapshots/<hash>/tracks/<pid>/…`，我们在 `$WS/yue2-corpus/tracks/<pid>/` 建一个真目录，
里面每个文件一个软链——这样后面还能往里加 `audio.flac`，又不用复制 5.3 GB：

```bash
SRC=$(ls -d /ssd/.cache/huggingface/hub/datasets--Mothersuperior--yue2-minted-corpus/snapshots/*/ | head -1)
mkdir -p $WS/yue2-corpus/tracks
for d in "$SRC"tracks/*/; do
  pid=$(basename "$d")
  mkdir -p "$WS/yue2-corpus/tracks/$pid"
  for f in semantic.npy latent.npy request.json item.json config.json; do
    [ -e "$d$f" ] && ln -sfn "$d$f" "$WS/yue2-corpus/tracks/$pid/$f"
  done
done
ls $WS/yue2-corpus/tracks | wc -l          # 应该是 4720
```

体积核对：≈ **5.3 GB**（`semantic.npy` 80 MB + `latent.npy` 5.14 GB + json 20 MB）。

> 如果只想要一小部分（比如先跑通流程），把 `allow_patterns` 改成
> `tracks/mf-1-0*/...` 之类的前缀，然后 `ls $WS/yue2-corpus/tracks | wc -l` 确认数量。
> `joint_v6.py` 的 `MINTED_CAP` 默认 4,000，语料少于 4,000 首时自动按实际数量走。

### 7.2 算 minted 的 MERT 特征

`extract_full.py` 需要 `audio.flac`。我们**先不下 149 GB**，改用两种办法之一：

**办法 A（推荐，省盘）**：只下前 N 首的音频，跑 `extract_full.py`

```bash
# 先列出要下的 pid（从已经摆好的 tracks 目录里挑）
ls $WS/yue2-corpus/tracks | head -1000 > /ssd/work/pids_1000.txt

$PY - <<'EOF'
import os
from huggingface_hub import hf_hub_download
WS = os.environ["WS"]
for pid in open("/ssd/work/pids_1000.txt").read().split():
    p = hf_hub_download("Mothersuperior/yue2-minted-corpus", f"tracks/{pid}/audio.flac",
                        repo_type="dataset")
    link = f"{WS}/yue2-corpus/tracks/{pid}/audio.flac"
    if not os.path.exists(link):
        os.symlink(p, link)
    print("ok", pid, flush=True)
EOF
# 31 MB/首，1,000 首 ≈ 31 GB

cd $WS/scripts && $PY extract_full.py        # 产出 feats/<pid>.npy，4 层 [4,T,1024] fp16
```

**办法 B（零下载）**：用我们自己的 `YuE2Pipeline` 生成 minted 语料（见 §9.2），
然后用我们自己的 `make_semantic.py` + `make_latents.py` 生成对应的
`semantic.npy` / `latent.npy` / 特征。代价是 GPU 时间，收益是 0 字节下载。

> `extract_full.py` 输出的 `.npy` 是 **4 层** `[4,T,1024]`（KEEP=[1,8,14,20]，index 3 = layer 20）。
> `joint.py:57` 和 `train_v2.py:13` 都硬取 index 3，**必须**是这个布局。
> `joint_v6.py:57` 两种都吃。

### 7.3 跑 `joint.py`（无音频域损失）

```bash
cd $WS/scripts
export HOLD_TRACK="<held-out 的 prep 目录名>"    # 不设的话 = 第一首
$PY joint.py my_joint 3000 1 1 \
    $WS/tok/full/tokenizer_head_joint_v9.safetensors \
    $WS/tok/full/nar_lora_joint_v9.safetensors \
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

**这一步是复现社区最新成果的核心**，但有三个坑必须先堵。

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
它会去找 `$WS/ComfyUI/input/train/rock/song01.*`。**要么把原始音频放那儿，要么改这个函数。**

最省事：建软链。

```bash
mkdir -p $WS/ComfyUI/input/train
# 对每个 prep 目录 <tag>__<base>：
#   $WS/ComfyUI/input/train/<tag>/<base>.flac -> 原始音频
```

或者干脆改 `audio_path()`，让它直接去 `$WS/real/artist/<name>.*` 找：

```python
def audio_path(name):
    c = glob.glob(f"{WS}/real/artist/{name}.*")
    c = [p for p in c if p.lower().endswith((".flac",".mp3",".wav"))]
    return c[0] if c else None
```

#### 正式命令

```bash
cd $WS/scripts
mkdir -p $WS/tok/full/listen_real

# joint_v6.py 用 torch.load，不吃 safetensors —— 先转成 .pt
WS=$WS $PY - <<'EOF'
import os, sys, torch
sys.path.insert(0, os.path.join(os.environ["WS"], "scripts"))
from ckpt_io import load_ckpt
WS = os.environ["WS"]
torch.save(load_ckpt(f"{WS}/tok/full/tokenizer_head_v5_30k.safetensors"), f"{WS}/tok/full/head_init.pt")
torch.save(load_ckpt(f"{WS}/tok/full/nar_lora_joint_v4.safetensors"),  f"{WS}/tok/full/nar_init.pt")
print("converted")
EOF

export HOLD="<held-out 的 prep 目录名>"
export MINTED_CAP=4000 AUX_W=4.0 AUX_TMAX=0.4 AUX_FR=150
$PY joint_v6.py my_audio_loss_run 3000 1 1 \
    $WS/tok/full/head_init.pt $WS/tok/full/nar_init.pt 32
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
| 产出 | `$WS/tok/full/my_audio_loss_run/head_{best,last}.pt`、`lora_{best,last}.pt`、`train.log` | |
| 回环渲染 | `$WS/tok/full/listen_real/real_pred_my_audio_loss_run_*.flac` | 需要 `mkdir -p listen_real`，否则最后一步崩 |

#### 一个必须知道的坑：`best` 是按 latent loss 选的

`joint_v6.py:188`：`if e<best` —— `e` 是 **held-out latent flow loss**，不是音频域指标。
所以 `head_best.pt` 未必是听觉最好的那个。社区作者自己也说
「`best` is selected by held-out latent flow loss, not the auxiliary spectral metric or a listening score」。
要挑就自己比 `train.log` 里每 100 步的 `real_mel`，或者每个 checkpoint 都渲染一版听。

---

## 8. 路线 C — 艺术家 AR LoRA（文本 → 该艺术家的歌）

> 目标：喂一段 style + 歌词，让 YuE2 用**这个艺术家**的音色唱出来。

### 8.1 输入准备

`$WS/real/artist/<name>.flac` + `<name>.lyrics.txt` + `<name>.txt`（§6.1 已备好）。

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
cd $WS/scripts
$PY cursor_prep.py
```

需要 demucs 已装（§3.1）。它会调
`$WS/yue2venv/bin/python -m demucs --two-stems=vocals -n htdemucs -o $WS/real/stems <flac>`，
产出 `$WS/real/stems/htdemucs/<name>/vocals.wav`。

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
cd $WS/scripts
# 用你自己训出来的 head（路线 B 的产物），或者直接用社区的 v9 head
$PY ar_prep.py $WS/tok/full/my_joint/head_best.pt
# 没跑过路线 B 的话：
$PY ar_prep.py $WS/tok/full/tokenizer_head_joint_v9.safetensors
```

它做两件事：
1. 把 `$WS/real/prep/*` 的 MERT 特征过 head → token，作为**艺术家歌**的 token 流
2. 把 `$WS/yue2-corpus/tracks/*` 的**真** token 作为 **minted** 数据

输出 `$WS/real/ar/dataset.pt`，每条：`{name, src, style, lyrics, prefix, codec}`，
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
cd $WS/scripts
export SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200
$PY ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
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

> **`ladder.sh` 有个 cwd 依赖**：它 `cd /workspace/tok/full` 之后用的是裸命令
> `python ar_generate.py ...`，所以 `ar_generate.py`（和它 `import` 的 `ckpt_io.py`）
> **必须放在 `$WS/tok/full/` 里**，否则报 `No such file or directory`。

```bash
cp $WS/scripts/ar_generate.py $WS/scripts/ckpt_io.py $WS/tok/full/

export LADDER_STYLE_TRACK="<歌手目录名>"
export LADDER_LYRICS="<歌词文件绝对路径>"
export LADDER_SEED=12
bash $WS/scripts/ladder.sh my_lora $WS/tok/full/nar_lora_joint_v9.safetensors
```

它会遍历 `$WS/tok/full/my_lora/step-*.pt`，每个都渲染一版同一 prompt，
输出在 `$WS/tok/full/gen/`（`my_lora_step600_ladder.flac` 这种命名）。

可选：`FINALS=<file>`，文件每行 `tag style_track lyrics_file seed`，用 `best.pt` 再渲染若干条。

### 8.6 `ar_generate.py` — 正式生成

```bash
cd $WS/scripts
$PY ar_generate.py $WS/tok/full/my_lora/step-800.pt \
                  $WS/tok/full/nar_lora_joint_v9.safetensors \
                  out_tag "<style_track 名>" "<lyrics.txt 路径>" 12
```

- `<style_track 名>`：指的是 `$WS/real/artist/<name>`（脚本读它的 `.txt` 当 style）
- LoRA 强度：`AR_SCALE=0.8 $PY ar_generate.py ...`
- 用原版模型：两个 LoRA 参数都传 `none`

**Cover 模式**（把任意录音转成翻唱）：

```bash
ABC_FILE=score.abc COT=melody STRIP_TEMPO_KEY=1 $PY ar_generate.py ...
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
- 输出：`$WS/tok/full/gen/out_tag.flac` + `out_tag_tokens.npy` + `out_tag.json`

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
cd $WS/scripts
$PY train_v2.py my_head 30000 1     # <outname> <steps> <use_aug 0|1>
```

社区 v5 head 用的是更激进的配方：AdamW lr 5e-4 / betas (0.9,0.99) / wd 0.01、30,000 步、cosine。
held-out top-1 **18.9%**、top-5 45.0%、top-1-or-neighbour 34.1%。

### 9.2 本地自建 minted 语料（省 155 GB）

我们自己的 `YuE2Pipeline` 生成出来的歌，其 semantic token 就是**官方格式**的
（AR 模型直接吐 32,768 码本里的 id），所以完全可以当 minted 语料用：

```bash
$PY -m yue2.cli batch --input requests.jsonl --output /ssd/work/minted --concurrency 2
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
| `extract_full.py` | 4,720 首 × 约 3 s/首（3090）≈ 4 小时；输出 4 层 fp16 ≈ 39 GB |
| `train_v2.py` 30,000 步 | batch 32 × 512 帧 ≈ 12–20 小时 |
| `joint.py` 3,000 步 | ≈ 3–5 小时 |
| `joint_v6.py` 3,000 步（含 VAE 解码）| ≈ 6–10 小时 |

**磁盘**：`feats/` 是大头（4,720 × 约 8.3 MB ≈ 39 GB）。如果只留 layer 20
（`joint_v6.py` 兼容单层布局），可以砍到 10 GB。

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

**① 把 head 权重固定下来，避免每次联网。**

```bash
cp $SNAP/tokenizer_head_joint_v9.safetensors $HOME/../ssd/work/yue2-com/tok/full/
export YUE2_SEMANTIC_HEAD=/ssd/work/yue2-com/tok/full/tokenizer_head_joint_v9.safetensors
```

`make_semantic.py:86` 已经支持 `YUE2_SEMANTIC_HEAD` 环境变量指向本地文件。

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
| 2 | `aux 0.000` 一直不变 | `audio_path()` 找不到原始音频 → 音频域损失静默消失 | 修 `audio_path()` 或建 `$WS/ComfyUI/input/train/<tag>/<base>.flac` 软链 |
| 3 | 跑完 3,000 步但指标和 `AUX_W=0` 一模一样 | `AUX_W` 默认 **0** | 永远显式 `export AUX_W=4.0` |
| 4 | `UnpicklingError` / 权重加载报错 | `joint_v6.py` 用 `torch.load`，不吃 `.safetensors` | 用 `ckpt_io.load_ckpt` 转成 `.pt`（§7.4） |
| 5 | `IndexError: index 3 is out of bounds` | `joint.py` / `train_v2.py` 只认 4 层特征 | 用 `extract_full.py` 的输出，或换 `joint_v6.py` |
| 6 | `FileNotFoundError: /workspace/real/...` | 路径没打补丁 | `grep -rn "/workspace" $WS/scripts/` 查漏 |
| 7 | `demucs: command not found` / `No module named demucs` | §3.1 没装 | `pip install demucs`，并确认 `$WS/yue2venv/bin/python` 软链指向 conda env |
| 8 | 歌词游标 loss 一直是 `nan` | `artist/*.lyrics.txt` 和 `artist_lyrics/*.lyrics.txt` 不一致，或 BPE 把 `\n` 和歌词首字合并了 | 两个文件保持字节一致；确认 `cursor_targets()` 的自检通过 |
| 9 | `cursor` 一直是 `nan` 但歌词没问题 | `ar_lora_cursor.py:37` 的前缀自检失败：`tok.encode(head+lyrics+"\n")` 不等于 `prefix[1:...]` | 检查歌词首尾字符、段落标签的写法 |
| 10 | 训到 1,500 步以后开始「背歌」 | 社区原话：past ~1,500 steps the model memorises the songs | 停在 1,600 步以内，用 step-800 起步 |
| 11 | 最后一步崩在 `sf.write(...)` | `$WS/tok/full/listen_real/` 不存在 | `mkdir -p $WS/tok/full/listen_real` |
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
# ---- 变量 ----
export WS=/ssd/work/yue2-com
export PY=/home/luke/miniconda3/envs/yue2/bin/python
export SNAP=/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5

# ---- Step 0：环境 ----
$PY -m pip install scipy demucs

# ---- Step 1：目录 + 补丁 ----
mkdir -p $WS/{hf,tok/full/{feats,listen_real,gen},real/{artist,artist_lyrics,prep,stems,ar},yue2-corpus,yue2venv/bin,ComfyUI/input/train}
ln -sfn /ssd/.cache/huggingface $WS/hf
ln -sfn /home/luke/miniconda3/envs/yue2/bin/python $WS/yue2venv/bin/python
mkdir -p $WS/scripts && cp $SNAP/scripts/* $WS/scripts/ && sed -i "s#/workspace#$WS#g" $WS/scripts/*.py $WS/scripts/*.sh
grep -rn "/workspace" $WS/scripts/ || echo "OK"

# ---- Step 2：下载权重 ----
# 见 §5（下载 + 软链到 $WS/tok/full/）

# ---- 路线 A ----
cd $WS/scripts && $PY prep_real.py
WS=$WS $PY $WS/scripts/roundtrip.py          # token -> NAR -> VAE -> flac

# ---- 路线 B ----
cd $WS/scripts && $PY joint.py my_joint 3000 1 1 \
    $WS/tok/full/tokenizer_head_joint_v9.safetensors \
    $WS/tok/full/nar_lora_joint_v9.safetensors 32

export HOLD="<held-out 的 prep 目录名>"
export MINTED_CAP=4000 AUX_W=4.0 AUX_TMAX=0.4 AUX_FR=150
cd $WS/scripts && $PY joint_v6.py my_audio_loss_run 3000 1 1 \
    $WS/tok/full/head_init.pt $WS/tok/full/nar_init.pt 32

# ---- 路线 C ----
cd $WS/scripts && $PY cursor_prep.py
cd $WS/scripts && $PY ar_prep.py $WS/tok/full/my_joint/head_best.pt
cd $WS/scripts && SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200 \
    $PY ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
cp $WS/scripts/ar_generate.py $WS/scripts/ckpt_io.py $WS/tok/full/   # ladder.sh 的 cwd 依赖
export LADDER_STYLE_TRACK="<歌名>" LADDER_LYRICS="<lyrics.txt>" LADDER_SEED=12
bash $WS/scripts/ladder.sh my_lora $WS/tok/full/nar_lora_joint_v9.safetensors
cd $WS/scripts && $PY ar_generate.py $WS/tok/full/my_lora/step-800.pt \
    $WS/tok/full/nar_lora_joint_v9.safetensors out_tag "<style_track>" "<lyrics.txt>" 12
```

## 附录 B：关键超参速查

| 出处 | 参数 | 值 |
|---|---|---|
| `joint.py:17` | `VOCAB / WIN / D / L / H` | 32768 / 512 / 512 / 8 / 8 |
| `joint.py:17` | `LR_HEAD / LR_LORA / LR_IO` | 1e-4 / 5e-5 / 2e-5 |
| `joint.py:17` | `ALPHA / TAU` | 0.25 / 0.05 |
| `joint.py:17` | `MB / MINTED_FLOW_P` | 16 / 0.25 |
| `joint.py:24` | LoRA 初始化 | `A ~ N(0, 1/sqrt(in))`，`B = 0` |
| `joint.py:53` | LR 调度 | `min(1, st/50) * (0.2 + 0.8*0.5*(1+cos(pi*st/STEPS)))` |
| `joint.py:53` | 梯度裁剪 | 1.0 |
| `joint_v6.py:15` | `AUX_W / AUX_TMAX / AUX_FR / AUX_MARGIN` | 0 / 0.4 / 150 / 25 |
| `joint_v6.py:18` | `MINTED_CAP` | 4000 |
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
| 磁盘余量 | `df -h /ssd /` | /ssd 147 G，/ 18 G |
| GPU | `nvidia-smi --query-gpu=name,memory.total` | 4× 3080 20 G + 1× 3090 24 G |
| minted 语料体积 | `HfApi.repo_info(files_metadata=True)` | 4,720 首，155.0 GB（audio 149.3 / latent 5.14 / semantic 0.08） |
| `MMS_FA` 可用性 | `torchaudio.pipelines.MMS_FA` | 可用（torch 2.10.0+cu128） |
| `demucs` / `scipy` | import 测试 | **缺**，需装（§3.1） |
| 近邻表一致性 | md5sum | 社区 `assets/` 与 `training/assets/` 完全一致 |
| `make_semantic.py` 与 `ar_prep.py` 的 `predict()` | 逐行对读 | 等价 |
| head 参数量 | `safetensors.safe_open` 统计 | 42,817,024（其中输出层 16,809,984 = 39%） |
| `token_prefixes` 前缀格式 | 读 `src/yue2/protocol.py:108-118` | `[EOD] + tok.encode(f"{INSTR}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n") + [ABC_START, ABC_END, MUSIC_START]` |
| 软链 python 的 `sys.prefix` | 实测 | 正确解析到 conda env |
