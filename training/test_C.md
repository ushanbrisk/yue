# 路线 C — 艺术家 AR LoRA（文本 → 该艺术家的歌）

> 目标：喂一段 style + 歌词，让 YuE2 用**这个艺术家**的音色/语法唱出来。
> 做法：把艺术家自己的歌编码成 token 流，训一个 AR 分支的 LoRA（带歌词游标损失），
> minted 语料按 50% 混进去当正则，防止把 YuE2 的通用 token 语法训崩。
>
> 位置总表见 [`mothersperior-taset.md`](./mothersperior-taset.md)；完整细节见 `training_steps.md` §8。

---

## 1. 数据流

```
艺术家的歌 ─prep_real.py─▶ MERT/latent/prefix ─head─▶ token 流 ─┐
                                                                ├─ ar_prep.py ─▶ dataset.pt
minted 语料（真 token）────────────────────────────────────────┘        │
                                                                         ▼
歌词 ─Demucs─▶ 人声 ─MMS_FA─▶ cursor_words.npy ──▶ ar_lora_cursor.py ─▶ step-*.pt
                                                                         │
                              ladder.sh / ar_generate.py ◀────────────────┘
                                        │
                                        ▼
                        style+歌词 → AR(+LoRA) → token → NAR(+LoRA) → latent → VAE → 歌
```

---

## 2. 输入

| 路径 | 必需 | 说明 |
|---|---|---|
| `/M101/yue2/real/artist/<name>.flac` | ✅ | 艺术家的原始录音（`.flac`） |
| `/M101/yue2/real/artist/<name>.txt` | ✅ | style。`ar_prep.py` / `ar_generate.py` 都从这里读，按 `===LYRICS===` 切分、去掉 `Global Metadata:`、取前 1500 字符 |
| `/M101/yue2/real/artist/<name>.lyrics.txt` | ✅ | **完整歌词，带 `[verse]`/`[chorus]`/`[bridge]` 段落标签**。截断的歌词会毁掉结构 |
| `/M101/yue2/real/artist_lyrics/<name>.lyrics.txt` | ✅ | **权威歌词**。`cursor_prep.py` 直接 `open` 这个路径，缺了直接 `FileNotFoundError`；内容必须和 `artist/` 那份**字节一致** |
| `/M101/yue2/real/prep/<name>/{mert.npy,lat.npy,prefix.npy}` | ✅ | 先跑 `prep_real.py`（[test_A.md](./test_A.md) §4 ①）。`cursor_prep.py` 要往这个目录写 `cursor_words.npy`，**目录必须已存在** |
| `/M101/yue2/yue2-corpus/tracks/<pid>/` | ✅ | minted 软链层。`ar_prep.py` 只读 `item.json` + `request.json` + `semantic.npy`——**不需要** `audio.flac` / `latent.npy` / `feats/`（见 [test_B.md](./test_B.md) §4 ① 建法） |

---

## 3. 依赖

### 3.1 模型

| 模型 | 位置 | 说明 |
|---|---|---|
| head（给艺术家歌出 token） | `/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors`，或路线 B 的 `tok/full/<run>/head_best.pt` | `ar_prep.py` 用 `ckpt_io` → `.pt` / `.safetensors` 都吃 |
| NAR LoRA | `/M101/yue2/tok/full/nar_lora_joint_v9.safetensors`，或路线 B 的 `lora_best.pt` | **必须和 head 配对**：v9 head 配 v9 LoRA；自己训的 head 配自己训的 LoRA |
| `m-a-p/YuE2-3B` + `YuE2-Vae` | `/ssd` hub 缓存 | `ar_lora_cursor.py` 训 AR 分支；`ar_generate.py` 用 `YuE2Pipeline` 按仓名加载 |
| MMS_FA（torchaudio bundle） | ⬜ **未缓存** | `cursor_prep.py` 用。首次运行会从 `dl.fbaipublicfiles.com` 下 ≈1.2 GB 到 `~/.cache/torch/hub/checkpoints/`（`/` 盘剩 18 GB，够用但要联网） |
| demucs `htdemucs` | ✅ 权重已缓存（`955717e8-8726e21a.th`，84 MB） | `cursor_prep.py` 分离人声 |

### 3.2 脚本

`/M101/yue2/scripts/` 下：`cursor_prep.py`、`ar_prep.py`、`ar_lora_cursor.py`（带歌词游标）
或 `ar_lora.py`（不带游标）、`ladder.sh`、`ar_generate.py`、`ckpt_io.py`。

### 3.3 环境

`demucs 4.1.0` ✅、`scipy 1.18.1` ✅、`/M101/yue2/yue2venv/bin/python` 软链 ✅（`cursor_prep.py:21`
硬编码用它跑 `-m demucs`）、GPU 3090。

---

## 4. 怎么跑

```bash
PY=/home/luke/miniconda3/envs/yue2/bin/python
cd /M101/yue2/scripts
```

### ① 歌词游标目标（Demucs → MMS_FA → 逐词对齐）

```bash
$PY cursor_prep.py
```

### ② 组装 AR 训练集

```bash
# 没跑过路线 B：直接用社区 v9 head
$PY ar_prep.py /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors
# 跑过路线 B：用自己训的 head
$PY ar_prep.py /M101/yue2/tok/full/my_joint/head_best.pt
```

### ③ 训 AR LoRA

```bash
export SCHED_STEPS=3000 CK_FROM=600 CK_EVERY=200
$PY ar_lora_cursor.py my_lora 1600 64 0.5 none 1e-4 0.08
#   <name> <steps> <rank> <artist_frac> <init|none> <lr> <cursor_weight>
```

| 参数 | 建议值 | 含义 |
|---|---|---|
| steps | **1600** | 不要更长，~1,500 步后开始背歌 |
| rank | 64 | 作用在 `self_attn.{q,k,v,o}` + `mlp.{gate,up,down}`（28 层） |
| artist_frac | 0.5 | 50% 艺术家样本 + 50% minted 正则 |
| init | `none` | 可填一个已有 AR LoRA 继续训 |
| lr | 1e-4 | |
| cursor_weight | 0.08 | 歌词游标损失权重 |

### ④ 每个 checkpoint 渲染同一 prompt，按耳朵挑

```bash
cp /M101/yue2/scripts/ar_generate.py /M101/yue2/scripts/ckpt_io.py /M101/yue2/tok/full/   # ladder.sh 的 cwd 依赖

export LADDER_STYLE_TRACK="<real/artist 下的歌名>"
export LADDER_LYRICS="<歌词文件绝对路径>"
export LADDER_SEED=12
bash /M101/yue2/scripts/ladder.sh my_lora /M101/yue2/tok/full/nar_lora_joint_v9.safetensors
```

### ⑤ 正式生成

```bash
$PY ar_generate.py /M101/yue2/tok/full/my_lora/step-800.pt \
                   /M101/yue2/tok/full/nar_lora_joint_v9.safetensors \
                   out_tag "<real/artist 下的歌名>" "<lyrics.txt 路径>" 12
#   <ar_lora|none> <nar_lora|none> <out_tag> <style_track> <lyrics_file> <seed>
```

可选环境变量：

- `AR_SCALE=0.8`：AR LoRA 强度（默认 1.0）；两个 LoRA 参数都传 `none` = 用原版模型
- `ABC_FILE=score.abc COT=melody STRIP_TEMPO_KEY=1`：cover 模式（把任意录音变翻唱；`STRIP_TEMPO_KEY` 删掉 style 里的 BPM/调性）

---

## 5. 期望输出

### 5.1 产物

| 路径 | 内容 |
|---|---|
| `/M101/yue2/real/stems/htdemucs/<name>/vocals.wav` | Demucs 分离出的人声 |
| `/M101/yue2/real/prep/<name>/cursor_words.npy` | float32 `[N词, 5]` = `(start_s, end_s, score, char0, char1)`；`char0/char1` 是**进 AR 前缀的那份歌词字符串**里的字符偏移 |
| `/M101/yue2/real/ar/dataset.pt` | list，每条 `{name, src, style, lyrics, prefix, codec(int32)}`；`src ∈ {artist, minted, minted_val}`（`minted_val` = pid md5 留出的 5%） |
| `/M101/yue2/tok/full/<run>/best.pt`、`last.pt`、`step-{600,800,…,1600}.pt` | `{"lora": [...], "rank", "targets", "cursor_head"}` |
| `/M101/yue2/tok/full/<run>/train.log` | 每 100 步一行 EVAL |
| `/M101/yue2/tok/full/gen/<tag>.flac` | 生成的歌（48 kHz） |
| `/M101/yue2/tok/full/gen/<tag>_tokens.npy` | int32 semantic token |
| `/M101/yue2/tok/full/gen/<tag>.json` | `{style, lyrics, seed, cot, abc_file, ar, ar_scale, nar, audio_seconds}` |
| `/M101/yue2/tok/full/gen/<run>_step<N>_ladder.*` | `ladder.sh` 每个 checkpoint 一版 |

### 5.2 日志长什么样

```
# cursor_prep.py
rock__song01: 214 words | 3s..212s of 240s | mean score 0.87 | monotonic True | max gap 4.2s
CURSOR PREP DONE

# ar_prep.py
artist 12 mean frames 3820
minted 4720
AR PREP DONE 4732

# ar_lora_cursor.py
artist 12 minted 4484 val 6
EVAL step 0 minted_val 3.812 artist 4.205
step 20 loss 3.921 cursor 2.104 len 5120 45s mem 18.2G
RESULT my_lora: best artist CE 3.412

# ar_generate.py
merged AR linears (scale 1.0): 168
merged NAR linears: 168
LoRAs loaded
GEN DONE out_tag 132.4s tokens 3310
```

### 5.3 验收标准

| 检查 | 期望 | 不达标说明 |
|---|---|---|
| `mean score` | > 0.6 | 对齐质量差，换 Demucs 模型或核对歌词版本 |
| `monotonic` | `True` | 词序乱了，对齐不可信 |
| `max gap` | < 15 s | 有大段没对上（通常是副歌重复被歌词文件漏了） |
| `ar_prep.py` 输出 | artist / minted / minted_val 三类都有 | 软链层没建好 |
| `cursor` 日志 | **不是 `nan`** | 是 `nan` → 游标目标被 `cursor_targets()` 自检拒了（见 §6） |
| `artist` CE | 下降 | 艺术家歌的 token 交叉熵 |
| `minted_val` CE | **基本平稳** | 涨了 = LoRA 破坏了 YuE2 的通用 token 语法 |
| step 800 | 社区作者的选点 | 用耳朵挑，别只看 loss |
| `merged AR linears` / `merged NAR linears` | 各 **168**（28 层 × 6 个投影） | LoRA 没加载上 |

---

## 6. 坑

1. **`cursor_prep.py` 要求 `real/prep/<name>/` 已存在**（它往里写 `cursor_words.npy`）→ 必须先跑 `prep_real.py`。
2. **`artist/` 和 `artist_lyrics/` 两份歌词必须字节一致**。`cursor_targets()` 会重新编码
   `head + lyrics + "\n"` 和 `dataset.pt` 里的 `prefix` 对账，对不上就返回 `None` → `cursor` 恒 `nan`。
   改过歌词就要重跑 `ar_prep.py`。
3. **歌词是 `[instrumental]` 会被 skip**（`cursor_prep.py` 直接 `continue`），没有游标目标。
4. **README 和代码不一致**：社区 README 说用 100 MB 的 regularizer pack，但 `ar_prep.py:36` 实际读
   `/M101/yue2/yue2-corpus/tracks/*`。**以代码为准**，pack 在这条路上用不上。
5. **head 和 NAR LoRA 必须配对**：AR LoRA 学的是「head 那套 dialect 的 token 流」，
   NAR LoRA 学的是「怎么把这套 token 渲染成真实录音」。混用会互相打架。
6. **不要训超过 ~1,600 步**：社区原话「past ~1,500 steps the model memorises the songs」。
7. **`ladder.sh` 的 cwd 依赖**：它 `cd /M101/yue2/tok/full` 后用**裸文件名**调 `ar_generate.py`，
   所以 `ar_generate.py` + `ckpt_io.py` 必须拷进 `tok/full/`，否则 `No such file or directory`。
   它第二个参数不填时默认 `nar_lora_joint_v4.pt`（也是 `tok/full/` 下的裸文件名）。
8. **`ar_generate.py` 的 style 只能来自 `real/artist/<style_track>.txt`**，不是任意文本。
9. **MMS_FA 首次运行要联网下 ~1.2 GB**（现在没缓存）；demucs 的 `htdemucs` 权重已缓存。
10. `ar_lora_cursor.py` 的 `minted_val` 只取前 6 条做评估，`artist` 也只取前 6 条——指标噪声不小，别过度解读。
11. **`/M101/yue2/hf/hub` 必须存在**：`ar_prep.py:10` / `ar_lora_cursor.py:14` / `ar_lora.py:11` 硬写
   `glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]`（**不走 `HF_HOME`**）→ 缺了直接 `IndexError`。
   已软链到 `/ssd/.cache/huggingface/hub`；丢了重建：`ln -sfn /ssd/.cache/huggingface/hub /M101/yue2/hf/hub`。

---

## 7. 细节索引

| 想查 | 看 |
|---|---|
| 每一步的完整命令、参数解释 | `training_steps.md` §8.1–§8.6 |
| 歌词游标的自检逻辑、我们的 NetEase LRC 替代方案 | `training_steps.md` §8.2、§11.3 |
| `ar_lora_cursor.py` 的超参（MAXLEN / ACC / CHUNK） | `training_steps.md` 附录 B |
| 故障排查（`cursor` nan、背歌、168 合并） | `training_steps.md` §12 |
