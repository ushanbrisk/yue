# 路线 A — 录音 → semantic token → 回环成音频（不训练）

> 目标：不训练，只用社区**已发布**的权重，把你的一段录音走一个来回，
> 回答一个问题：**社区的 head 在你的音频上出的 token 健不健康**。
> 不健康（重复率高、唯一率低）才需要走 [路线 B](./test_B.md)。
>
> **全程只用社区仓里的原版脚本，不自写脚本。** 社区仓没有独立的「回环推理」脚本，
> 回环这一步用 `joint.py` 跑 **0 步**——它结尾本来就会用 best head + NAR LoRA 渲染 held-out 那首歌。
> （`training_steps.md` §6.4 里那个把两段社区代码拼起来的 `roundtrip.py` 不再使用。）
>
> 位置总表见 [`mothersperior-taset.md`](./mothersperior-taset.md)；`joint.py` 的训练用法见 [test_B.md](./test_B.md)。

---

## 1. 数据流

```
你的录音 ─MERT─▶ 特征 ─head─▶ semantic token ─NAR LoRA─▶ latent ─YuE2-Vae─▶ 音频
└────────── prep_real.py ──────────┘              └──── joint.py（STEPS=0）────┘
                                                  ↑
                        minted 特征（少量）─ extract_full.py   ← 只为 evaluate() 不报错
```

- `prep_real.py`：录音 → MERT 特征 / VAE latent / prompt prefix（**不产 token**）
- `joint.py`（0 步）：特征 → token（512 帧滑窗 argmax）→ NAR → latent → flac，顺带打印健康指标
- `extract_full.py`：算少量 minted 曲目的 MERT 特征（`joint.py` 的 `evaluate()` 要用到 minted 验证集）

---

## 2. 输入（你要准备的东西）

> 本节只讲**你自己的歌**。脚本另外硬性要求的一小撮 minted 语料（和你要测的歌无关，只为 `evaluate()` 不崩）见 §3.3。

全部放 `/M101/yue2/real/artist/`，**每首歌三个同名文件**（脚本用 `glob("*.flac")` 列歌）：

| 文件 | 必需 | 格式 / 说明 |
|---|---|---|
| `<name>.flac` | ✅ | 原始录音。**只认 `.flac` 后缀**；非 48 kHz 脚本会自己重采样，采样率任意 |
| `<name>.txt` | ✅ | style 纯文本。脚本按 `===LYRICS===` 切分、去掉 `Global Metadata:`、压成一行取前 1500 字符 |
| `<name>.lyrics.txt` | 选填 | 完整歌词，带 `[verse]` / `[chorus]` 段落标签。缺省按 `[instrumental]` 处理 |

- **至少 1 首**。`HOLD_TRACK` 指定的那首就是被体检、被渲染的那首（不设 = 排序第一首）。
- 命名建议 `<tag>__<base>`（如 `rock__song01`）：路线 A 不要求，但路线 B 的 `joint_v6.py` 靠 `__` 反查原始音频。
- 建议每首 ≥ 512 帧（≈20.5 s），否则 `evaluate()` 的三个取窗点挤在一起，指标没意义（不会崩）。

---

## 3. 依赖

### 3.1 模型（全部已在位，只读）

| 模型 | 位置 | 谁用 |
|---|---|---|
| `tokenizer_head_joint_v9.safetensors`（163 MB） | `/M101/yue2/tok/full/`（软链自 `/ssd` 社区快照） | 特征 → semantic token |
| `nar_lora_joint_v9.safetensors`（134 MB，rank 32） | 同上 | token → latent（合并进 YuE2-3B 的 NAR 分支） |
| `sem_nbr_idx.npy` / `sem_nbr_cos.npy` | 同上 | `joint.py:60` 读（近邻软标签表） |
| `m-a-p/MERT-v2-FullSong` | `/ssd` hub 缓存 | `prep_real.py`（你的歌）+ `extract_full.py`（minted） |
| `m-a-p/YuE2-Vae` | 同上 | `prep_real.py` 用 encoder，`joint.py` 用 decoder |
| `m-a-p/YuE2-3B`（6.8 GB） | 同上 | `prep_real.py` 只用 `qwen.tiktoken`；`joint.py` 要完整权重 |

`prep_real.py:12` / `joint.py:18` 硬写 `glob("/M101/yue2/hf/hub/models--m-a-p--{n}/snapshots/*")[0]`（**不走 `HF_HOME`**），
所以 `/M101/yue2/hf/hub` 必须存在——已软链到 `/ssd/.cache/huggingface/hub`（`YuE2-3B` / `YuE2-Vae` 都命中）。
MERT / VAE 走 `HF_HOME`（`/etc/profile:40` 已设成 `/ssd/.cache/huggingface`，登录 shell 自带），不联网。

### 3.2 脚本（三个都是社区原版，不用自写任何脚本）

| 脚本 | 位置 | 状态 |
|---|---|---|
| `prep_real.py` | `/M101/yue2/scripts/` | ✅ 社区脚本，只改了路径常量 |
| `extract_full.py` | 同上 | ✅ 同上 |
| `joint.py` | 同上 | ✅ 同上（`STEPS=0` 即纯推理） |

> 社区仓里**没有**独立的「真实音频 → token → 回环」推理脚本：token → 音频的渲染代码只作为训练脚本的尾巴存在
> （`joint.py:135-153`、`joint_v6.py:206-210`、`nar_lora.py:108-117`）。另一个官方路径是 ComfyUI
> （README 里的 `*_comfyui.safetensors` + LoraLoader），但本机没装 ComfyUI。

### 3.3 数据：minted 语料（脚本硬性要求，但只为了让 `evaluate()` 不崩）

**两个目录别搞混：**

| 路径 | 是什么 | 谁读 |
|---|---|---|
| `/M101/dataset/yue2-minted-corpus/tracks/<pid>/` | HF 数据集 `Mothersuperior/yue2-minted-corpus` 的**真身**：4,720 首 / 156 GB，✅ 已下完。每首 `audio.flac`（几十 MB）+ `latent.npy` + `semantic.npy` + `request.json` + `item.json` + `prefix.npy` / `abc_tokens.npy` / `score.abc` / `plan*.json` / `result.json` / `config.json` | **没有任何脚本读它**——它只是下载落点 |
| `/M101/yue2/yue2-corpus/tracks/<pid>/` | 8 个脚本硬编码的 `ROOT`（社区原版是 `/workspace/…`，本地 sed 成 `/M101/yue2/…`）。**不是第二份数据**，是零拷贝软链层：`<pid>/audio.flac → /M101/dataset/yue2-minted-corpus/tracks/<pid>/audio.flac` | `extract_full.py` / `joint.py` / `joint_v6.py` / `nar_lora.py` / `train_v2.py` / `teacher_train.py` / `ar_prep.py` / `build_reg_pack.py` 全都只认这个 |

`/M101/yue2/yue2-corpus/` 这个目录本身 12-14 就建好了，但**里面是空的**——软链层还没建（§4 ②，一次性，0 字节）。

**为什么只测自己的歌也要碰 minted**：`joint.py:58` 启动时就把 `feats/*.npy` 对应的全部 minted `semantic.npy` 读进内存、
分成 `mtrain` / `mval`；`evaluate()`（`joint.py:94-106`）无条件采 24 批 minted 验证集算 `minted_top1`，
`mval` 为空 → `random.choice([])` → `IndexError`。所以路线 A 要的 minted 只是**别让 `evaluate()` 崩**，
顺带给你一个 `minted_top1` 对照值（用来确认 head 权重加载对了）。**50 首就够**：

- 软链层每首至少要有 `audio.flac`（`extract_full.py:19` 读）、`item.json` + `semantic.npy`
  （`extract_full.py:9` 的过滤条件；`joint.py:57` 也读 `semantic.npy`）
- `feats/` 里至少 1 首 **held-out** 的 minted 特征；`extract_full.py 50` → 前 50 首里 3 首 held-out + 47 首 train

额外磁盘 **实测 1.74 GB**（50 首，平均 35.6 MB/首；每帧 4 层 fp16 = 4×1024×2 = 8192 B）。
全语料 4,720 首要 ≈ **164.6 GB**，而 `/M101` 只剩 119 GB —— **放不下**（详见 §8 ②c）。

### 3.4 环境

`/home/luke/miniconda3/envs/yue2/bin/python`（conda env `yue2`）；`scipy 1.18.1`（`prep_real.py` /
`extract_full.py` 用 `resample_poly`）✅ 已装；GPU 3090（`joint.py` 把 YuE2-3B 以 bf16 放进显存，约 14 GB）。

---

## 4. 怎么跑

```bash
PY=/home/luke/miniconda3/envs/yue2/bin/python
cd /M101/yue2/scripts

# ① 录音 → MERT 特征 / VAE latent / prefix
$PY prep_real.py

# ② 一次性：minted 软链层 + 少量特征（只为 evaluate() 不报错）
mkdir -p /M101/yue2/yue2-corpus/tracks
for d in /M101/dataset/yue2-minted-corpus/tracks/*/; do
  pid=$(basename "$d")
  mkdir -p "/M101/yue2/yue2-corpus/tracks/$pid"
  for f in audio.flac semantic.npy latent.npy request.json item.json config.json; do
    [ -e "$d$f" ] && ln -sfn "$d$f" "/M101/yue2/yue2-corpus/tracks/$pid/$f"
  done
done
$PY extract_full.py 50                      # 只算前 50 首，≈2–3 分钟
mkdir -p /M101/yue2/tok/full/listen_real    # joint.py 自己不建

# ③ 回环：joint.py 跑 0 步 = 加载社区 v9 head + v9 NAR LoRA → 体检 → 渲染 held-out
#    HOLD_TRACK = /M101/yue2/real/prep/ 下的目录名 = real/artist/<name>.flac 的 <name>（不带后缀、不带路径）
HOLD_TRACK="rock__song01" $PY joint.py rt_v9 0 0 1 \
    /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
    /M101/yue2/tok/full/nar_lora_joint_v9.safetensors 32
#   <name> <steps> <train_head> <train_lora> <init_head> <init_lora|none> [rank]
```

| 参数 | 值 | 为什么 |
|---|---|---|
| `steps` | **0** | 训练循环 `for st in range(1, STEPS+1)` 一次都不进 → 不训练、不改权重 |
| `train_head` | **0** | 冻结 head（`head.requires_grad_(False)`） |
| `train_lora` | **1** | **不能和 `train_head` 同时为 0**（`AdamW([])` 会 `ValueError`）。STEPS=0 时它不会真的更新，只是让 `lora_best.pt` 被存下来并在渲染时加载——那份就是社区 v9 LoRA 原样 |
| `init_head` / `init_lora` | v9 / v9 | 必须配对 |
| `rank` | **32** | v9 LoRA 是 rank-32，`LoRALinear` 形状要一致才能 `p.copy_()` |
| `HOLD_TRACK`（环境变量，**不是**位置参数） | `rock__song01` | `/M101/yue2/real/prep/` 下的**目录名**，也就是 `real/artist/<name>.flac` 的 `<name>`——不带后缀、不带路径。`joint.py:15` 读它，`joint.py:52` 拿它和 prep 目录名比。**不设也能跑**：`joint.py:54` 会把排序第一首当 held-out（打印 `HOLD_TRACK not set; holding out …`） |

---

## 5. 期望输出

### 5.1 产物

| 路径 | 内容 |
|---|---|
| `/M101/yue2/real/prep/<name>/{mert,lat,prefix}.npy` | `[T,1024]` fp16 / `[T,64]` fp32 / `[P]` int64 |
| `/M101/yue2/tok/full/feats/<pid>.npy` | 50 个 `[4,T,1024]` fp16（`extract_full.py 50`）+ `tok/full/info.json` |
| `/M101/yue2/tok/full/rt_v9/head_best.pt`、`lora_best.pt` | step 0 存下来的，**就是社区 v9 权重原样**（STEPS=0 没训过） |
| `/M101/yue2/tok/full/rt_v9/train.log` | 只有一行 `EVAL step 0 …` |
| `/M101/yue2/tok/full/listen_real/real_pred_rt_v9.flac` | 48 kHz / 立体声 / PCM_24 回环音频（**只有 held-out 那首**） |

### 5.2 日志长什么样（数值随你的音频变）

```
# prep_real.py —— 每首一行 + 结尾
rock__song01: frames 3888 (2.6 min) prefix 412 mert-lat frame diff 0
PREP DONE

# extract_full.py
loaded in 12s | 50 tracks | keep layers [1, 8, 14, 20]
EXTRACT DONE 50 150s

# joint.py（STEPS=0）
loaded NAR LoRA /M101/yue2/tok/full/nar_lora_joint_v9.safetensors
rt_v9: head 0 lora 1 | real 11 tracks, held-out rock__song01 | minted 47/3
EVAL step 0 real_nar 0.9840 minted_top1 0.1870 real_repeat 0.093
RESULT rt_v9: best real_nar 0.9840 (start 0.9840)
held-out tokens: unique 0.18 repeat 0.0930
RENDER DONE
```

### 5.3 验收标准

| 检查 | 期望 | 不达标说明 |
|---|---|---|
| `mert-lat frame diff` | **0** | `prep_real.py:39` 打的 `len(M)-len(Z)`：MERT 帧数 − VAE latent 帧数，两边都该是 25 Hz。不是 0 = 尾部被截掉，或两条 25 Hz 网格对不上 → `joint.py` 会把 MERT 窗和 latent 窗配错 |
| `real_repeat` | **< 10%**（社区 v5 在真实音频上 3.0%） | 太高 = head 没适配你的音频 → 走路线 B |
| `held-out tokens: unique` | 和**同样长度**的 minted 曲目 head 输出相当（基准见 §5.5）。**没有固定百分比**——这个值随歌长下降 | 明显低于同长度基准 = head 塌成少数几个 token → 走路线 B |
| `minted_top1` | ≈ 18.7%（v9 社区值；这里只有 3 首验证曲目，噪声不小） | 明显低于 15% = head 权重没加载对 |
| `real_nar` | 和 `start` 相同 | 两者不同 = 真的在训练（STEPS 没设成 0） |
| 回环音频 | 能播、48 kHz 立体声、时长 ≈ 原曲 | 发闷/糊 = NAR LoRA 或 latent 对不上 |

### 5.4 每个指标从哪看

**A. 指标 = 某个脚本终端里的某一行**（路线 A 只有 3 个脚本）

| 指标 | 执行什么 | 终端里看哪一行 |
|---|---|---|
| `mert-lat frame diff` | 执行 `$PY prep_real.py` | 每首一行 `rock__song01: frames 3888 (2.6 min) prefix 193 mert-lat frame diff 0` —— **行尾那个数**。只 print，**不写任何文件**；落盘的 `mert.npy` / `lat.npy` 已被截成等长（`prep_real.py:35`），事后从文件算恒为 0。要再看一次：先 `rm -r /M101/yue2/real/prep/rock__song01/`（不删第 31 行直接 skip），再执行一次 |
| `real_nar` / `minted_top1` / `real_repeat` | 执行 `HOLD_TRACK="rock__song01" $PY joint.py rt_v9 0 0 1 <v9 head> <v9 lora> 32` | `EVAL step 0 real_nar 0.9276 minted_top1 0.1794 real_repeat 0.050`（**同一行三个数**）。这行**也**写进文件：`cat /M101/yue2/tok/full/rt_v9/train.log` |
| `real_nar` 是否等于 start | 同上（joint.py） | `RESULT rt_v9: best real_nar 0.9276 (start 0.9276)` —— 括号内外两个数相同 = 没训练。只 print |
| `held-out tokens: unique / repeat` | 同上（joint.py） | `held-out tokens: unique 0.60 repeat 0.0625`。只 print，**不写文件** |
| 渲染完成 | 同上（joint.py） | 最后一行 `RENDER DONE` |
| prep / extract 完成 | 执行 `$PY prep_real.py` / `$PY extract_full.py 50` | `PREP DONE` / `EXTRACT DONE 50 150s` |

「只 print」的那几行想留档：命令后面加 `| tee /M101/yue2/tok/full/rt_v9/stdout.log`。

**B. 产物文件在哪**

| 文件 | 命令 |
|---|---|
| prep 三件套 | `ls -la /M101/yue2/real/prep/rock__song01/`（`mert.npy` / `lat.npy` / `prefix.npy`） |
| minted 特征（50 个）+ 层配置 | `ls /M101/yue2/tok/full/feats \| wc -l`；`cat /M101/yue2/tok/full/info.json`（`{"keep": [1, 8, 14, 20]}`） |
| 软链层 | `ls /M101/yue2/yue2-corpus/tracks \| wc -l`（4720） |
| step 0 权重 | `ls -la /M101/yue2/tok/full/rt_v9/`（`head_best.pt` + `lora_best.pt`） |
| 回环音频 | `ls -la /M101/yue2/tok/full/listen_real/real_pred_rt_v9.flac` |
| 音频格式 / 时长 | `ffprobe -v error -show_entries stream=sample_rate,channels,bits_per_raw_sample:format=duration -of default=noprint_wrappers=1 /M101/yue2/tok/full/listen_real/real_pred_rt_v9.flac`（原曲同一命令换路径对照） |

### 5.5 基准：同一个 v9 head 在 minted 曲目上的 token 健康度

`held-out tokens: unique / repeat` **没有绝对标准，必须和同样长度的 in-domain 输出比**。下面是同一个 v9 head
跑在 5 首 minted 曲目（`tok/full/feats/<pid>.npy` 的第 4 层 = MERT layer 20）上的实测，
旁边的「AR 真 token」是同曲目的 `semantic.npy`（YuE2 自己吐的 token）：

| 曲目 | 帧数 | head unique | head repeat | AR 真 unique | AR 真 repeat | head top-1 |
|---|---:|---:|---:|---:|---:|---:|
| mf-1-000000 | 6966 | 0.168 | 0.0317 | 0.325 | 0.0000 | 0.2209 |
| mf-1-000001 | 2663 | 0.620 | 0.0950 | 0.801 | 0.0008 | 0.2103 |
| mf-1-000002 | 1497 | 0.498 | 0.1009 | 0.736 | 0.0007 | 0.2652 |
| mf-1-000003 | 1601 | 0.407 | 0.0512 | 0.626 | 0.0013 | 0.2261 |
| mf-1-000004 | 8024 | 0.285 | 0.0405 | 0.453 | 0.0001 | 0.1756 |

读法：

- **`unique` 随歌长下降**（8024 帧 → 0.285，2663 帧 → 0.620）。所以「unique 约 16–19%」那种固定阈值只在特定长度下成立，不能拿来判健康。
- **head 输出的 `repeat` 本来就有 3–10%**（AR 真 token 只有 0.0–0.1%）——§5.3 里 `real_repeat < 10%` 的阈值就是照这个定的。
- 复现（head 只有 163 MB，不用加载 YuE2-3B，几十秒）：

```bash
/home/luke/miniconda3/envs/yue2/bin/python - <<'PY'
import sys, os, glob, numpy as np
sys.path.insert(0, "/home/luke/distributed_machine_learning/YuE/training/scripts")
os.environ["YUE2_SEMANTIC_HEAD"] = "/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors"
from make_semantic import build_head, predict_tokens, instance_normalise
head = build_head("cuda")
def row(tag, t):
    n = len(t); print("%-18s frames %5d unique %.3f repeat %.4f" % (tag, n, len(set(t.tolist()))/n, float((t[1:] == t[:-1]).mean())))
row("YOUR TRACK", predict_tokens(head, instance_normalise(np.load("/M101/yue2/real/prep/rock__song01/mert.npy")), "cuda"))
for f in sorted(glob.glob("/M101/yue2/tok/full/feats/*.npy"))[:5]:
    pid = os.path.basename(f)[:-4]; x = np.load(f)[3]
    g = np.load("/M101/dataset/yue2-minted-corpus/tracks/" + pid + "/semantic.npy").astype(np.int64)
    n = min(len(x), len(g)); p = predict_tokens(head, instance_normalise(x[:n]), "cuda")
    row(pid + " head", p); row(pid + " truth", g[:n]); print("   top1 %.4f" % float((p == g[:n]).mean()))
PY
```

### 5.6 实测记录（2026-12-16，`rock__song01`，一次跑通）

```bash
PY=/home/luke/miniconda3/envs/yue2/bin/python
(base) luke@luke-W780-G20:/M101/yue2/scripts$ $PY prep_real.py
/home/luke/miniconda3/envs/yue2/lib/python3.12/site-packages/torch/nn/utils/weight_norm.py:144: FutureWarning: `torch.nn.utils.weight_norm` is deprecated in favor of `torch.nn.utils.parametrizations.weight_norm`.
  WeightNorm.apply(module, name, dim)
rock__song01: frames 3888 (2.6 min) prefix 193 mert-lat frame diff 0
PREP DONE
(base) luke@luke-W780-G20:/M101/yue2/scripts$ mkdir -p /M101/yue2/yue2-corpus/tracks
(base) luke@luke-W780-G20:/M101/yue2/scripts$ for d in /M101/dataset/yue2-minted-corpus/tracks/*/; do
>   pid=$(basename "$d")
>   mkdir -p "/M101/yue2/yue2-corpus/tracks/$pid"
>   for f in audio.flac semantic.npy latent.npy request.json item.json config.json; do
>     [ -e "$d$f" ] && ln -sfn "$d$f" "/M101/yue2/yue2-corpus/tracks/$pid/$f"
>   done
> done
(base) luke@luke-W780-G20:/M101/yue2/scripts$ $PY extract_full.py 50
loaded in 10s | 50 tracks | keep layers [1, 8, 14, 20]
25/50 mf-1-000024 frames25=3533 49s
50/50 mf-1-000049 frames25=5033 93s
EXTRACT DONE 50 93s
(base) luke@luke-W780-G20:/M101/yue2/scripts$ mkdir -p /M101/yue2/tok/full/listen_real
(base) luke@luke-W780-G20:/M101/yue2/scripts$ ls
ar_generate.py     ar_prep.py         cursor_prep.py   joint_v6.py            ladder.sh     teacher_train.py
ar_lora_cursor.py  build_reg_pack.py  extract_full.py  joint_v6_README.md     nar_lora.py   train_v2.py
ar_lora.py         ckpt_io.py         joint.py         joint_v6_release.json  prep_real.py
(base) luke@luke-W780-G20:/M101/yue2/scripts$ HOLD_TRACK="rock__song01" $PY joint.py rt_v9 0 0 1 \
>     /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
>     /M101/yue2/tok/full/nar_lora_joint_v9.safetensors 32
`torch_dtype` is deprecated! Use `dtype` instead!
loaded NAR LoRA /M101/yue2/tok/full/nar_lora_joint_v9.safetensors
/M101/yue2/scripts/joint.py:41: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  layer=nn.TransformerEncoderLayer(D,H,4*D,dropout=0.1,batch_first=True,norm_first=True,activation="gelu"); s.enc=nn.TransformerEncoder(layer,L); s.norm=nn.LayerNorm(D); s.head=nn.Linear(D,VOCAB)
rt_v9: head 0 lora 1 | real 0 tracks, held-out rock__song01 | minted 47/3
EVAL step 0 real_nar 0.9276 minted_top1 0.1794 real_repeat 0.050
RESULT rt_v9: best real_nar 0.9276 (start 0.9276)
held-out tokens: unique 0.60 repeat 0.0625
/home/luke/miniconda3/envs/yue2/lib/python3.12/site-packages/torch/nn/utils/weight_norm.py:144: FutureWarning: `torch.nn.utils.weight_norm` is deprecated in favor of `torch.nn.utils.parametrizations.weight_norm`.
  WeightNorm.apply(module, name, dim)
RENDER DONE
```

逐行对照（按 §5.3 验收表）：

| 终端行 | 是什么 | 判定 |
|---|---|---|
| `rock__song01: frames 3888 (2.6 min) prefix 193 mert-lat frame diff 0` | `prep_real.py:39`。3888 帧 = 155.5 s；`prefix 193` = style+歌词编成的 token 数；**行尾 0 = MERT 帧数 − latent 帧数** | ✅ diff 0，≥ 512 帧 |
| `PREP DONE` | prep 结束，`real/prep/rock__song01/{mert,lat,prefix}.npy` 落盘 | ✅ |
| `loaded in 10s \| 50 tracks \| keep layers [1, 8, 14, 20]` | `extract_full.py:14`。MERT 加载完；只跑前 50 首；保留 4 层（index 3 = layer 20） | ✅ |
| `25/50 mf-1-000024 frames25=3533 49s` / `50/50 … 93s` | 每 25 首打一次进度，`frames25` = 那首的 25 Hz 帧数 | — |
| `EXTRACT DONE 50 93s` | 50 个 `feats/<pid>.npy` + `info.json` 写完（实际 93 s，比估的 2–3 分钟快） | ✅ |
| `` `torch_dtype` is deprecated! `` | transformers 的 API 弃用警告 | 无害 |
| `loaded NAR LoRA …nar_lora_joint_v9.safetensors` | `joint.py:36`：社区 v9 NAR LoRA 加载成功 | ✅ |
| `UserWarning: enable_nested_tensor … norm_first was True` | head 里 `nn.TransformerEncoder` 的固定警告（`joint.py:41`） | 无害 |
| `rt_v9: head 0 lora 1 \| real 0 tracks, held-out rock__song01 \| minted 47/3` | `joint.py:59`。head 冻结、LoRA 可训；**real 0 = 只有 1 首歌且全被 held-out 拿走**（正常，`STEPS=0` 不用 `real`）；minted 47 训练 / 3 验证 | ✅ |
| `EVAL step 0 real_nar 0.9276 minted_top1 0.1794 real_repeat 0.050` | `joint.py:110`。`real_nar` 0.9276（社区 v9 报 0.984，同量级）；`minted_top1` 17.94%（社区 18.7%，这里只有 3 首验证曲目）；`real_repeat` **5.0% < 10%** | ✅ 三项都过 |
| `RESULT rt_v9: best real_nar 0.9276 (start 0.9276)` | `joint.py:134`。**best == start → 确实没训练**（`STEPS=0` 生效） | ✅ |
| `held-out tokens: unique 0.60 repeat 0.0625` | `joint.py:149`。整首 3888 帧的 token：唯一率 60%、相邻重复 6.25%。和 §5.5 的 in-domain 基准（2663 帧 0.620 / 0.095）同档 | ✅ head 在真实音频上健康 |
| 第二个 `FutureWarning: weight_norm` | 渲染阶段加载 VAE decoder 时的同一个警告 | 无害 |
| `RENDER DONE` | 回环音频写完：`tok/full/listen_real/real_pred_rt_v9.flac` | ✅ |

**结论：路线 A 全部验收项通过，不需要走路线 B。** 回环音频实测 48 kHz / 立体声 / 24 bit / **155.518667 s**，
和原曲 `real/artist/rock__song01.flac` 的时长完全一致。最后只剩耳朵：发闷/糊 = NAR LoRA 或 latent 对不上。

---

## 6. 坑

1. **`train_head` 和 `train_lora` 不能都传 0**：`joint.py:44-47` 会把空参数表丢给 `AdamW` → `ValueError`。传 `0 1`。
2. **`feats/` 不能是空的**：`joint.py` 的 `evaluate()` 要 `mbatch(mval,16)`，`mval` 空 → `random.choice([])` → `IndexError`。
   `extract_full.py 50` 就够（前 50 首里 3 首是 held-out）。
3. **`listen_real/` 要先 `mkdir -p`**：`joint.py` 不建目录，跑到最后 `sf.write` 才崩。
4. **只渲染 held-out 一首**：想每首都听，换 `HOLD_TRACK` 再跑一次（`NAME` 也换一个——`train.log` 是追加模式，
   `head_best.pt` / `lora_best.pt` 会被覆盖）。
5. **不要用 `nar_lora.py` 代替**：它从零初始化 LoRA（**不加载**社区 v9 LoRA），而且 STEPS=0 时它从没存过 `best.pt`，
   结尾 `torch.load(best.pt)` 直接 `FileNotFoundError`。
6. `prep_real.py` 看到 `real/prep/<name>/prefix.npy` 已存在就 **skip**。改了音频或歌词要先删掉 `real/prep/<name>/` 再重跑。
7. 只认 `.flac`：wav / mp3 先 `ffmpeg -ar 48000 -ac 2 in.wav out.flac`。
8. token 是 `joint.py` 里现算的（`predict()`：512 帧滑窗、stride 256、每窗 argmax、重叠区掐掉头尾各 128 帧），
   `prep_real.py` 不产 token。
9. **`/M101/yue2/hf/hub` 丢了就崩**：`prep_real.py:12` / `joint.py:18` 那行 glob 取 `[0]`，目录不存在 → `IndexError`
   （和 `HF_HOME` 无关）。重建：`ln -sfn /ssd/.cache/huggingface/hub /M101/yue2/hf/hub`。
10. 路线 A 只做体检，不改任何权重（`STEPS=0`）。

---

## 7. 细节索引

| 想查 | 看 |
|---|---|
| `joint.py` 的完整参数、训练用法 | [test_B.md](./test_B.md) §4 ③a |
| minted 软链层、`feats/` 细节 | [test_B.md](./test_B.md) §4 ①② |
| token 的滑窗算法、我们 `make_semantic.py` 的等价实现 | `training_steps.md` §6.3、§10.1 |
| 权重从哪来、为什么不用下载 | `mothersperior-taset.md` §1.1、`training_steps.md` §5 |

---

## 8. 逐步讲解：每一步到底在做什么

> 跑通之后回头看原理。路线 A 只有 3 步：① `prep_real.py`　② 软链层 + `extract_full.py 50`　③ `joint.py 0 0 1`。
> 每步按「输入 → 加载了什么 → 怎么算的 → 产出 → 下一步谁用」讲。

### ① `$PY prep_real.py` —— 把录音变成 head 和 NAR 能吃的三样东西

**一句话**：读 `real/artist/<name>.flac` + `<name>.txt`（style）+ `<name>.lyrics.txt`，
算出 **MERT 特征 / VAE latent / prompt token** 三样，写进 `real/prep/<name>/`。**它不产 semantic token。**

#### 输入 / 输出

| 读 | 写 |
|---|---|
| `real/artist/rock__song01.flac` | `real/prep/rock__song01/mert.npy` —— `[3888, 1024]` fp16（7.9 MB） |
| `real/artist/rock__song01.txt` | `real/prep/rock__song01/lat.npy` —— `[3888, 64]` fp32（1.0 MB） |
| `real/artist/rock__song01.lyrics.txt` | `real/prep/rock__song01/prefix.npy` —— `[193]` int64（1.7 KB） |

三样东西在后面各扮演一个角色：

| 产物 | 角色 | 谁吃它 |
|---|---|---|
| `mert.npy` | head 的**输入**（head 靠它猜 semantic token） | `joint.py` 的 `evaluate()` / `predict()` |
| `lat.npy` | NAR 的**目标**（flow loss 里的真 latent `x1`） | `joint.py` 的 `flow_loss()` |
| `prefix.npy` | NAR 的**上下文**（"这首歌的 style / 歌词是这个"） | `joint.py` 的 `flow_loss()` / `synthesize()` |

#### 启动时加载了什么（3 个模型，全在盘上）

| 代码 | 加载什么 | 干什么用 |
|---|---|---|
| `prep_real.py:12` | `YuE2TextTokenizer(snap("YuE2-3B") + "/qwen.tiktoken")` | 只读分词表，**不加载 6.8 GB 权重**；把 style / 歌词编成 token |
| `prep_real.py:13` | `m-a-p/MERT-v2-FullSong`（2.4 GB） | 音乐理解模型：24 kHz 音频 → 25 Hz、1024 维特征 |
| `prep_real.py:14` | `YuE2VAE.from_pretrained(snap("YuE2-Vae"), decoder_only=False)` | 注意 `decoder_only=False` → 要的是 **encoder**（音频 → latent）。`joint.py` 渲染时反过来用 `decoder_only=True`（latent → 音频），是同一个 VAE 的两半 |

#### 产物 1：`mert.npy` —— MERT 第 20 层特征（head 的输入）

函数 `mert_l20(mono24)`，`prep_real.py:15-20`：

1. **输入是 24 kHz 单声道**：主循环先把立体声混成单声道（`a.mean(1)`），再 `resample_poly` 到 24 kHz（`prep_real.py:34`）
2. **按 30 s 切块**（`CH = 24000*30`），丢掉不足 1 s 的尾块（`len(c) >= 24000`）
3. **整块 30 s 的一起 forward，尾块单独 forward**，`output_hidden_states=True`，
   取 `hidden_states[20]` —— MERT2 共 24 层（`config.json: num_hidden_layers 24`），`hidden_states[20]` 是第 21 个 block 的输出，1024 维
4. **插值到 `T25 = round(len(mono24)/24000*25)` 帧**。MERT2 本身就是 25 Hz
   （`config.json`: `sampling_rate 24000`、`inputs_to_logits_ratio 960` = 40 ms/帧、`frame_rate 25.0`），
   所以这步**不是变速率**，而是把帧数对齐到"整首歌应有的 25 Hz 帧数"——切块 + 丢尾块会让拼接结果差几帧
5. 存成 fp16 `[T, 1024]`

**注意**：`mert.npy` 存的是**未归一化**的原始特征。`joint.py:48` 的 `instnorm()` 在读入时才做 per-track 归一化
（社区 head 就是按这个输入分布训的，head 的 checkpoint metadata 里也写了 `instnorm=true`）。

#### 产物 2：`lat.npy` —— VAE latent（NAR 的目标）

函数 `latents(st48)`，`prep_real.py:21-28`：

1. **输入是 48 kHz 立体声**：非 48 kHz 先 `resample_poly`；单声道文件会复制成双声道（`prep_real.py:32-33`）
2. **按 60 s 切块**（`CH = 48000*60`）；`if len(seg) < 1920: break` —— 丢掉不足 1920 采样
   （= 40 ms = 1 个 latent 帧）的尾块
3. `vae.encode(...)` → `[64, T]` → 转置成 `[T, 64]`
4. VAE 的 latent 帧率正好 25 Hz（每 40 ms 一帧），所以**不需要插值**——这也是 `mert-lat frame diff` 能等于 0 的前提

#### MERT 到底在做什么（以及为什么它和 VAE 的长度一样）

**MERT 是一个冻结的、预训练好的音乐理解模型**（`MERT2Model`，Conformer 架构，24 层，hidden 1024）。
这里只当特征提取器用：`prep_real.py:13` 用 `.eval()`，第 17 行 `torch.inference_mode()`，不训练、不求梯度。
它的输出不是音频也不是 latent，而是**每 40 ms 一个 1024 维向量**，描述这一小段音乐在音高 / 和声 / 音色 / 节奏上是什么。

内部流程（`modeling_mert2.py`）：

1. 输入是 **24 kHz 原始波形**（`Wav2Vec2FeatureExtractor`，`do_normalize: false`，只做 tensor 化）
2. `MERT2MelFrontend`（第 29-69 行）：波形 → power log-mel（`n_fft 2048` / `win_length 2048` / **`hop_length 240`** / 128 mel bins）
   → 用 checkpoint 自带的 `mel_mean` / `mel_std` 归一化。hop 240 采样 @ 24 kHz = 10 ms → **100 Hz**
3. `subsampling_module`（第 275-277 行）：3 个 ConvNeXt block，通道 `128→512→1024`，时间步长 `(1,2,2)` → **总步长 4**
   → 100 Hz / 4 = **25 Hz**，宽度 1024
4. 24 个 Conformer block（自注意力 + 卷积模块 + FFN + RoPE）→ `output_hidden_states=True` 时每层输出都留着：
   `states.append(hidden)` 在每层**之后**（第 301-306 行），所以 `hidden_states[k]` = 第 k+1 个 block 的输出。
   取 `hidden_states[20]` = **第 21 个 block 的输出**
5. 帧数由 `inputs_to_logits_ratio = 960` 决定（第 293-294 行 `input_lengths // 960`）→ **每 960 个输入采样一个输出帧** = 960 / 24000 = **40 ms**

**为什么和 VAE 等长：两个模型的时间网格相同，只是采样率不同。**

| | 采样率 | 每帧采样数 | 帧率 | 输出 |
|---|---:|---:|---:|---|
| MERT-v2-FullSong | 24 kHz | 960 | 25 Hz | `[T, 1024]` |
| YuE2-Vae encoder | 48 kHz | 1920 | 25 Hz | `[T, 64]` |

960 / 24000 = 1920 / 48000 = 40 ms。同一段音频，第 `i` 帧两边覆盖的都是 `[40i ms, 40(i+1) ms)`，
所以 `joint.py` 才能把 `mert[s:s+512]` 和 `lat[s:s+512]` 当成**同一段时间**配对。

**那为什么 MERT 还要 `interpolate`**（`prep_real.py:20`）：

```python
T25 = int(round(len(mono24) / 24000 * 25))
return interpolate(H.T[None], size=T25, ...)[0].T
```

MERT 是按 30 s 切块跑的（还丢掉 < 1 s 的尾块），拼接后的帧数会和"整首歌应有的 25 Hz 帧数"差几帧；
插值只是把**帧数对齐到精确值**，不是变速率（MERT 本身就是 25 Hz）。VAE 按 60 s 切块、只丢 < 40 ms 的尾巴，帧数天然就对，所以不插值。
→ 这就是 `mert-lat frame diff` 这个检查的意义：**0 = 两条 25 Hz 网格真的逐帧对齐**。

**两样东西的角色完全不同（容易混）**

| | `lat.npy` | `mert.npy` |
|---|---|---|
| 是谁的表示 | YuE2 **自己**的 latent | MERT **自己**的表示 |
| YuE2 认识吗 | 认识——NAR 的输入 / 输出空间 | **完全不认识**，只有社区 head 认识 |
| 可逆吗 | 可逆（VAE decoder → 音频） | 不可逆，也不在 YuE2 的空间里 |
| 在路线 A 里的作用 | NAR 要逼近的**真值**（`flow_loss` 的 `x1`） | head 的**输入**（head 把它翻译成 semantic token） |

所以 prep 产出的正好是"回环"的两端：`mert.npy` → head → semantic token → NAR → latent（要逼近的真值就是 `lat.npy`）→ VAE decoder → 音频。

**为什么非要 MERT 不可**：YuE2 官方的 semantic tokenizer（MERT2 + CVQ-VAE + 32768 码本）从未发布
（`src/yue2/modeling_vae.py:496` 明确写了）。社区的做法是拿公开的 MERT-v2-FullSong 当"耳朵"，
再训一个 head 把它的特征映射回官方 token id 空间（`training/scripts/make_semantic.py` 的 docstring 讲的就是这件事）。
所以这条链上"音频 → semantic token"永远绕不开 MERT。

补充一个直觉：MERT 每帧的向量**不是只看那 40 ms**——自注意力让它带上了整块 30 s 的上下文，
所以它更像"这一小段在整首曲子里处于什么位置/什么功能"，而不是单纯的频谱切片。

#### 产物 3：`prefix.npy` —— prompt token（NAR 的上下文）

`prep_real.py:36-38`：

1. **style**：`open(f"{SRC}/{name}.txt")` → 按 `===LYRICS===` 切开只留前半 → 去掉 `Global Metadata:`
   → `strip()` → 压成一行 → 截前 1500 字符
2. **歌词**：`real/artist/<name>.lyrics.txt`；没有这个文件就当 `[instrumental]`
3. `token_prefixes(SongRequest(style=…, lyrics=…, cot="off", seed=1, id="real"), tok)` 得到一串 **文本 token id**：

   ```
   [EOD] + encode("Generate music with codec tokens from the given conditions.\n[Tags]\n<style>\n[Lyrics]\n<lyrics>\n")
         + [ABC_START, ABC_END, MUSIC_START]
   ```

   （`yue2/protocol.py:109`、`115-118`；`cot="off"` = 不要 ABC 旋律条件，所以 ABC 段只有起止标记、没有内容）
   你的 `prefix 193` 就是这么来的。

   **这些不是 semantic token**：semantic token 的 id 空间是 `CODEC_OFFSET = 151853` 起的 32768 个；
   prefix 全是 Qwen 文本 token + 3 个结构标记（`EOD=151643`、`ABC_START/END=151847/151848`、`MUSIC_START=151851`）。

#### 主循环里两个容易踩的细节

- **幂等跳过**：`prep_real.py:31` `if os.path.exists(f"{d}/prefix.npy"): continue`
  —— 已经有 prep 目录就整首跳过。所以**改了音频 / 歌词必须先 `rm -r real/prep/<name>/`**，否则它会悄悄用旧数据。
- **截齐**：`prep_real.py:35` `n = min(len(M), len(Z))`，两个数组都**从 0 开始**截到 `n` 再存
  —— 时间轴仍然对齐，只是较长那条的尾巴被丢；因此**存下来的两个文件永远等长**。

#### 那行日志每个字段

```
rock__song01: frames 3888 (2.6 min) prefix 193 mert-lat frame diff 0
```

| 字段 | 来自 | 意思 |
|---|---|---|
| `frames 3888` | `n = min(len(M), len(Z))` | 两条流共同的长度；3888 / 25 = 155.5 s |
| `(2.6 min)` | `n/25/60` | 换算成分钟 |
| `prefix 193` | `len(pre)` | prefix 的 token 数 |
| `mert-lat frame diff 0` | `len(M) - len(Z)` | **截齐之前**两条流的帧数差。0 = 完全一致、没有尾巴被丢 |

#### 这三样在下一步被谁用

`joint.py:50-53` 把 `real/prep/*` 每个目录读成一条记录：

```python
item = dict(name=os.path.basename(d),
            mert=instnorm(np.load(f"{d}/mert.npy")),
            lat=np.load(f"{d}/lat.npy"),
            prefix=[int(v) for v in np.load(f"{d}/prefix.npy")])
```

| 文件 | 用在哪 | 干什么 |
|---|---|---|
| `mert.npy` | `evaluate()`（`joint.py:97-98`）、`predict()`（`joint.py:140-148`） | 喂 head → argmax 出 semantic token |
| `lat.npy` | `evaluate()` 的 `flow_loss(hold["prefix"], Ecodec[idx], z, t, noise, False, False)`（`joint.py:100`） | 真 latent 当 `x1`，算 `real_nar` |
| `prefix.npy` | 同一行 `flow_loss` 的第一个参数；渲染时 `synthesize(model, hold["prefix"], toks, 4242, steps=32)`（`joint.py:150`） | NAR 的上下文条件 |

（`joint.py:57` 还会从软链层读 minted 的 `semantic.npy` / `feats/<pid>.npy`，那是"正则/验证"那一路，和你的歌无关。）

#### 四个常见疑问

1. **为什么这一步不产 token？** token 是 head 的输出，head 归 `joint.py` 管（`predict()`：512 帧滑窗、stride 256、每窗 argmax、重叠区掐掉头尾各 128 帧）。prep 只负责"把音频变成 head / NAR 的输入"。
2. **为什么 `frame diff` 必须是 0？** 两条流都从 0 截齐，所以 diff ≠ 0 通常只是尾巴被丢（无害）。但如果两条 25 Hz 网格本身对不上，"等长"就不等于"同一时刻"，`flow_loss` 会把 MERT 窗和 latent 窗配错——那 `real_nar` 和回环音频就都不可信了。
3. **为什么 MERT 取第 20 层、25 Hz、1024 维？** 因为社区 head 就是在这个配置上训的（`extract_full.py` 的 `KEEP=[1,8,14,20]`，`joint.py` 取 index 3 = layer 20）。换层 / 换帧率 = head 输入分布变了，输出 token 会坏。
4. **head 会产出 ABC 吗？** **不会。** head 是逐帧分类器（MERT 帧 → 32768 类 token id），只会产 **semantic token**（id 空间 `CODEC_OFFSET = 151853` 起）。
   ABC 是 **AR 语言模型（YuE2-3B）的思维链输出**，是**文本记谱**（旋律 / 和弦），不是 head 的产物：

   | | 谁产 | 是什么 | 路线 A 里 |
   |---|---|---|---|
   | ABC | AR LM（`YuE2-3B`）自回归采样，或 `SongRequest.abc` 外部给定 | 普通文本 token（`protocol.py:124-125` 强制 `abc_ids < EOD`），夹在 `ABC_START=151847` / `ABC_END=151848` 之间 | **空**——`prep_real.py:57` 写死 `cot="off"` |
   | semantic token | 社区 head（MERT → 32768 类） | 离散 codec token | 路线 A 的主角 |

   `cot` 三档（`protocol.py:14-18`）：`off` / `melody`（只旋律 ABC）/ `full`（带和弦 ABC）。
   `token_prefixes`（`protocol.py:115-126`）里 `cot="off"` 直接返回 `base + [ABC_START, ABC_END, MUSIC_START]`——
   **ABC 段只有起止两个标记、中间没有任何内容**。这就是为什么你这条链上完全看不到 ABC。

   **AR 推理链 vs 路线 A 链（因果方向相反）**

   | | AR 推理（作曲） | 路线 A（听写 / 回环） |
   |---|---|---|
   | 起点 | 文本 prompt（style + lyrics） | 一段真实音频 |
   | ABC | LM 自己**采样**出来的创作计划（`protocol.py:46` `Sampling(.7,.9,30,1.005,100,32,4096)`），**此时还没有任何音频** | 不存在 |
   | semantic token 由谁产 | `YuE2-3B` 自回归，**causal attention** 同时看 prefix + ABC + 已生成的 token（`joint.py:71` `nar_attention(..., causal=True)`） | 社区 head：`Linear(1024→512)` + 8 层 `TransformerEncoder` + `Linear(512→32768)`，**每帧 argmax** |
   | 产 token 时看得到 prompt 吗 | **看得到**，token 取决于 prompt 和 ABC | **完全看不到**——head 的输入只有 MERT 帧（`make_semantic.py:73` `self.enc(self.inp(x) + self.pos)`，没有任何文本 / prefix 入口） |
   | 注意力方向 | 严格单向（只看过去） | **窗口内双向**（512 帧 ≈ 20.5 s 全互看，`nn.TransformerEncoder` 没传 `mask`） |
   | 能否按文字控制 | 能（换 style / lyrics / ABC 就换歌） | 不能——head 压根不看文字，只能复刻已有音频 |

   所以"音频里已经包含 ABC 的信息"这个说法要小心：
   - **信息量上**：音频 ⊇ ABC——ABC 只是旋律（`melody`）或旋律+和弦（`full`）的符号化摘要，几百个文本 token；
     而音频还有音色、混音、鼓组、人声质感。semantic token 是 25 Hz × 全曲（你这条 3888 帧），ABC 远不是它的完整描述。
   - **因果上**：AR 里 ABC 是**因**（先有 ABC 计划，再据此产 token，最后才有音频）；
     路线 A 里音频是**因**（先有音频，MERT 把旋律/和声编码进特征，head 把它"听写"回 token）。方向正好相反。
   - head 学的是"把听到的东西写成 AR 会用的 token id"（标签就是 minted 语料里 AR 自己吐的 `semantic.npy`），
     属于**蒸馏近似**：top-1 只有 ~18%（你的 `minted_top1 0.1794`），所以 head 产出的 token ≠ AR 会产的 token，只是"语义够近、NAR 能还原"。

   **注意 prefix 在路线 A 里仍然有用，但只作用在下游 NAR（token → latent），不参与产 token**：
   `joint.py:100` `flow_loss(hold["prefix"], Ecodec[idx], z, …)`、`joint.py:150` `synthesize(model, hold["prefix"], toks, 4242, steps=32)`。
   即：head 无视 prefix；但把 token 变成 latent 时，NAR 用 `ar_layer` 把 `prefix + codec embedding + MUSIC_END` 跑一遍建 KV cache，
   `nar_layer` 再交叉注意它（`joint.py:70-88`）。用的是 `cot="off"` 的空 ABC prefix。

---

### ② 软链层 + `$PY extract_full.py 50` —— 给 `evaluate()` 备 minted 验证集

**一句话**：这一步和**你要测的歌毫无关系**。它存在只有一个原因：`joint.py` 的 `evaluate()` 启动时无条件采 24 批 minted 验证集算
`minted_top1`，`mval` 为空就 `random.choice([])` → `IndexError`。所以要 ① 建零拷贝软链层（脚本硬编码的 `ROOT`），
② 算 50 首 minted 的 MERT 特征。

#### ②a 软链层：为什么必须建

| | 路径 | 谁读 |
|---|---|---|
| 真身 | `/M101/dataset/yue2-minted-corpus/tracks/<pid>/` | **没有任何脚本读它**（只是下载落点） |
| 软链层 | `/M101/yue2/yue2-corpus/tracks/<pid>/` | `extract_full.py:6` / `joint.py:16` 等 8 个脚本硬编码的 `ROOT` |

建法（一次性、0 字节）：

```bash
for d in /M101/dataset/yue2-minted-corpus/tracks/*/; do
  pid=$(basename "$d")
  mkdir -p "/M101/yue2/yue2-corpus/tracks/$pid"
  for f in audio.flac semantic.npy latent.npy request.json item.json config.json; do
    [ -e "$d$f" ] && ln -sfn "$d$f" "/M101/yue2/yue2-corpus/tracks/$pid/$f"
  done
done
```

- `[ -e "$d$f" ] &&` —— 源文件不存在就跳过，不会造悬空软链
- `ln -sfn` —— 已存在就覆盖，重跑安全
- 6 个文件谁要：`audio.flac`（`extract_full.py:19` 读）；`semantic.npy` + `item.json`（`extract_full.py:9` 的过滤条件，
  `joint.py:57` 读 `semantic.npy`）；`latent.npy` / `request.json` 路线 A 用不到，但路线 B 的 minted 正则要（`joint.py:115-116`）；
  `config.json` 顺手

实测：`ls /M101/yue2/yue2-corpus/tracks | wc -l` → **4720**；
`ls -la /M101/yue2/yue2-corpus/tracks/mf-1-000000/` → 6 个 `lrwxrwxrwx` 指向 `/M101/dataset/...`。

#### ②b `extract_full.py 50`：算什么、怎么算

| 代码 | 干什么 |
|---|---|
| `:11-12` | 加载 `AutoFeatureExtractor` + `AutoModel`（**和 `prep_real.py` 同一个** MERT-v2-FullSong），`.cuda().eval()` |
| `:9` | 曲目表 = `sorted(glob(f"{ROOT}/*"))` 里**同时有** `semantic.npy` 和 `item.json` 的目录，`[:LIMIT]` 取前 50 |
| `:13` | `sr_t = getattr(proc, "sampling_rate", 24000)`；`CH = sr_t * 30` |
| `:18` | **幂等**：`if os.path.exists(out): continue` —— 重跑只补缺的；要重算某首就删它的 `.npy` |
| `:19-20` | `sf.read(f"{d}/audio.flac")` → 立体声混单声道 `a.mean(1)` → `resample_poly` 到 24 kHz |
| `:21` | 30 s 切块，丢掉 < 1 s 的尾块 |
| `:25` | **所有整块 30 s 的 chunk 一次 forward**（`[full] if full else []`），尾块逐个 forward |
| `:28-29` | `output_hidden_states=True` → `torch.stack([o.hidden_states[k] for k in KEEP])` → `[K,B,T,C]` |
| `:30` | `hs.reshape(K, B*T, C)` —— 依赖 chunk 按时间顺序排列（脚本注释写明了） |
| `:32-33` | 插值到 `T25 = round(len(a)/sr_t*25)` 帧（和 `prep_real.py` 同一个理由：只对齐帧数，不变速率） |
| `:34` | `np.save(out, H25.half())` → `[4, T, 1024]` fp16 |
| `:36` | 结尾写 `{"keep": KEEP}` 到 `/M101/yue2/tok/full/info.json` |

**为什么存 4 层**：`KEEP = [1, 8, 14, 20]`。`joint.py:57` / `train_v2.py` **硬取 `[3]`** = layer 20（head 的输入分布）；
另外 3 层是给别的配方留的。代价 = 4 倍磁盘。

**注意**：这个脚本**不设 `HF_HOME`**（其它脚本 `setdefault` 成 `/M101/yue2/hf`）。登录 shell 从 `/etc/profile:40` 继承
`HF_HOME=/ssd/.cache/huggingface` 才命中缓存；`nohup` / cron 里跑要自己导出同一个值。

实测日志：

```
loaded in 10s | 50 tracks | keep layers [1, 8, 14, 20]
25/50 mf-1-000024 frames25=3533 49s
50/50 mf-1-000049 frames25=5033 93s
EXTRACT DONE 50 93s
```

#### ②c 磁盘真相（旧文档里的估算差了 4 倍）

每帧成本：4 层 × 1024 维 × 2 B（fp16）= **8192 B ≈ 8.2 KB/帧**。

| | 帧数 | 4 层 | 只留 layer 20 |
|---|---:|---:|---:|
| 实测 50 首（`du -sh /M101/yue2/tok/full/feats` → 1.8 G） | 1124–9000，中位 4594 | **1.74 GB**（平均 35.6 MB/首） | 0.44 GB |
| 全语料 4,720 首（`semantic.npy` 长度求和 = 21,577,191 帧，平均 4571 帧 ≈ 3.0 min） | 21.58 M | **≈ 164.6 GB** | ≈ 41.2 GB |

`df -h /M101` → **只剩 119 GB** → **全语料 4 层 feats 放不下**。
旧文档里的"4,720 首 ≈ 39 GB / 只留 layer 20 ≈ 10 GB"是按每首 ~1000 帧估的，实际平均 4571 帧，**差约 4 倍**；
已在 `mothersperior-taset.md` / `test_B.md` / `test_D.md` / `training_steps.md` 里全部改正。
路线 A 只用 50 首（1.74 GB）不受影响；路线 B / D 要全量的话得先解决磁盘
（只留 layer 20 → 41 GB 放得下，但 `joint.py:57` / `train_v2.py` 硬取 `[3]` 就不能用了）。

速度实测：50 首 93 s（≈1.7 s/首，含 10 s 加载）→ 全语料 ≈ 2.2 小时；瓶颈其实是磁盘写入，不是 GPU。

#### ②d 这 50 首在 `joint.py` 里怎么被用

| 代码 | 干什么 |
|---|---|
| `joint.py:55` | `pids = [basename(f)[:-4] for f in sorted(glob(f"{W}/feats/*.npy"))]` —— **`feats/` 目录本身就是曲目表**（不是软链层） |
| `joint.py:55` | `held(p) = md5(p) % 20 == 0` → 5% 当验证集（`mval`），其余 `mtrain` |
| `joint.py:56-57` | `load_m(p)`：`feats/{p}.npy[3]`（layer 20）→ `instnorm` → fp16；标签 = `{ROOT}/{p}/semantic.npy`（**AR 真 token**） |
| `joint.py:58` | `mtrain` / `mval` / `mtrain_pids` —— 实测 `minted 47/3` |
| `joint.py:102-105` | `evaluate()` 用 `mval` 采 24 批 × 16 窗算 `minted_top1` |
| `joint.py:114-117` | 训练循环里 `mtrain` 给 NAR 做正则（25% 概率用真 token + minted latent）—— **STEPS=0 不进循环** |

所以这 50 首的作用只有两个：① 别让 `evaluate()` 崩；② 给你一个 `minted_top1` 对照值（确认 head 权重加载对了）。

#### 常见疑问

1. **为什么不用我自己的歌当验证集？** `mval` 的标签必须是 **AR 真 token**（`semantic.npy`），你的歌没有。head 的 top-1 只有对着真 token 才有意义。
2. **为什么 50 首够？** `evaluate()` 只做 24×16 = 384 个窗的统计，3 首验证曲目已能给出 18% 量级（噪声不小，见 §5.3）。
3. **`extract_full.py` 为什么不读 `latent.npy`？** 它只算 MERT 特征；latent 是 `joint.py` 训练/正则那条路（`joint.py:115-117`）直接读的。
4. **重跑会不会重算？** 不会（`:18` 的 `continue`）。想强制重算就删 `feats/<pid>.npy`。
5. **为什么不直接 `ln -s` 整个目录？** 那样 `prefix.npy` / `abc_tokens.npy` / `score.abc` / `plan*.json` 也全暴露出来；
   逐文件软链是为了只暴露脚本真正要的那 6 个。

---

### ③ `HOLD_TRACK=… $PY joint.py rt_v9 0 0 1 <v9 head> <v9 lora> 32` —— 体检 + 回环

**一句话**：加载社区 v9 head + v9 NAR LoRA，**一步都不训**（`STEPS=0`），用 head 给你的歌出 token、算三个健康指标，
再用 NAR（flow matching）把 token 变回 latent、VAE decoder 变回音频。

#### 启动时加载了什么

| 代码 | 加载什么 | 干什么用 |
|---|---|---|
| `:19` | `YuE2ForCausalLM.from_pretrained(snap, torch_dtype=bfloat16)`（6.8 GB → 约 14 GB 显存），`.eval()` + `requires_grad_(False)` | 整个 YuE2-3B。**路线 A 只用它的 NAR 分支 + codec embedding 表**，AR 自回归那条路完全不走 |
| `:20` | `YuE2TextTokenizer(qwen.tiktoken)` | 只在训练循环的 minted 正则里用（`:116`）——STEPS=0 不进循环 |
| `:20` | `Ecodec = bb.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET+32768]` | **codec token 的 embedding 表**。head 出的 id（0–32767）靠它查成向量：`Ecodec[idx] == embed_tokens(idx + 151853)` |
| `:21-28` | 给每层 `nar_self_attn` 的 q/k/v/o + `nar_mlp` 的 gate/up/down 套 `LoRALinear(r=32)` | NAR 分支的 LoRA 壳；`load_lora`（`:30-34`）把社区 v9 的 A/B `copy_` 进去 |
| `:29` | `model.vae2llm.float()` / `model.llm2vae.float()` | latent ↔ LLM 空间的两个投影头；LoRA ckpt 里也带它们的权重（`ckpt_io.py:18`） |
| `:38-43` | `Tok(1024)` + `load_ckpt(INIT_HEAD)["model"]` | 社区 v9 head。`.safetensors` 经 `ckpt_io.load_ckpt` 读，`cfg.instnorm` 从 metadata 解析（`ckpt_io.py:20`） |
| `:50-53` | `real/prep/*` 每首一条 `dict(name, mert, lat, prefix)`，`mert` 过 `instnorm`（`:48`） | 你的歌 |
| `:56-58` | 50 首 minted 的 `(feats[3], semantic.npy)` → `mtrain` / `mval` | 验证 / 正则 |
| `:60` | `sem_nbr_idx.npy` / `sem_nbr_cos.npy` | 近邻软标签表，只在 `soft_ce`（`:68-69`）用——STEPS=0 不进训练循环 |

启动那行（`:59`）：

```
rt_v9: head 0 lora 1 | real 0 tracks, held-out rock__song01 | minted 47/3
```

`real 0 tracks` = 你只有 1 首且被 `HOLD_TRACK` 拿走当 held-out（正常；`real` 只在训练循环 `:119` 用，STEPS=0 不进）。

#### head 怎么出 token

结构（`:38-42`，和 `training/scripts/make_semantic.py:60-73` 的 `TokenizerHead` 完全一样）：

```
MERT 帧 [B,512,1024] → Linear(1024→512) + pos(1,512,512)
                     → 8 × TransformerEncoderLayer(d=512, 8 heads, ffn=2048, dropout=0.1, norm_first, gelu)
                     → LayerNorm → Linear(512→32768) → argmax → 每帧一个 token id
```

- **没传 `mask` → 窗口内双向注意力**（和 AR 的 causal 相反）
- 输入只有 MERT 帧（instnorm 后），**不看 prefix / ABC / 任何文字**（见 §8 ① FAQ 4）
- `predict()`（`:140-148`）：512 帧滑窗、stride 256；最后一窗不足 512 就 zero-pad；每窗 `argmax(-1)`；
  重叠区掐掉头尾各 `WIN//4 = 128` 帧、只留中间 → 拼回整首
- 整首 token → `held-out tokens: unique 0.60 repeat 0.0625`（`:149`）

#### 三个指标怎么算（`evaluate()`，`:93-106`）

| 指标 | 怎么算 | 你的值 |
|---|---|---|
| `real_nar` | held-out 歌取 3 个**固定**窗（`n//4`、`n//2`、`3n//4`，各 512 帧）→ head argmax 出 token → `Ecodec[idx]` → `flow_loss(prefix, emb, z, t, noise)` 在 `t = 0.2 / 0.5 / 0.8` 各一次 → 9 个值取平均。噪声用 CPU generator `seed=123` → **可复现** | 0.9276 |
| `minted_top1` | `mbatch(mval,16)` 采 24 批（384 个 512 帧窗），`argmax == AR 真 token` 的比例 | 0.1794 |
| `real_repeat` | 上面 3 个窗里 `idx[1:] == idx[:-1]` 的比例取平均（**相邻帧重复率**） | 0.050 |

**`flow_loss`（`:76-88`）在算什么** —— 这就是 `real_nar` 的含义：

1. `x = [prefix embedding ‖ codec embedding ‖ MUSIC_END embedding]`
2. `ar_layer` 逐层跑一遍（`nar_attention(..., causal=True)`），把每层 K/V 存进 `cache`（`grad_ar=False` → `no_grad`）
3. 拿真 latent `x1` 和噪声：`xt = t*noise + (1-t)*x1`，`target = noise - x1`（flow matching 的速度场）
4. `xt` 过 `vae2llm` + `time_embedder(shift(t))` + `latent_pos_embed` → `nar_layer` 逐层，K/V = `[AR cache ‖ 自己的]`
5. `F.mse_loss(llm2vae(norm(h)[1:-1]), target)`

→ **它衡量"head 出的 token 能不能让 NAR 还原出真 latent"**：token 越接近真 token，这个 MSE 越低。
所以三个指标各管一件事：`real_nar` = 回环质量，`minted_top1` = head 权重有没有加载对，`real_repeat` = token 塌没塌。

`EVAL step 0 …`（`:110`）这行同时追加进 `/M101/yue2/tok/full/rt_v9/train.log`，然后 `save_all("best")` 存
`head_best.pt` / `lora_best.pt` —— **STEPS=0，所以这两个文件就是社区 v9 权重原样**。

`for st in range(1, STEPS+1)`（`:111`）在 `STEPS=0` 时**一次都不进** → 不训练、不改任何权重。
`RESULT rt_v9: best real_nar 0.9276 (start 0.9276)`（`:134`）括号内外两个数相同就是证据。

#### 回环：token → latent → 音频（`:135-153`）

1. `:136-137` 重新加载 best：`head_best.pt` + `lora_best.pt`（= 社区 v9）
2. `:138` `vae2llm` / `llm2vae` 转 bf16
3. `:149` `toks = predict(hold["mert"])` —— 整首 token
4. `:150` `synthesize(model, hold["prefix"], toks, 4242, steps=32)` → `yue2/nar.py`：
   - `song_chunks`（`nar.py:34-48`）：整首噪声用 `seed=4242` 在 **CPU fp32 一次性**抽好 `[frames, 64]`；
     按 `chunk_ranges`（`protocol.py:141-145`：`size = min((context - len(prefix) - 3)//2, CONTEXT)`，CONTEXT=24576）切块；
     每块的 AR 序列 = `prefix + [id + CODEC_OFFSET for id in codec[a:b]] + [MUSIC_END]`
   - 每块 `CachedNAR`（`nar.py:102-167`）：`_prefill()` 把 AR 序列 causal 跑一遍、缓存每层 K/V（`:132-149`）；
     `velocity()`（`:151-167`）把当前 `state` 过 `vae2llm` + `time_embedder` + `latent_pos_embed`，
     `nar_self_attn` 的 K/V = `[AR cache ‖ 自己的]`，返回 `llm2vae(norm(x))[0, 1:-1]`
   - `solve(steps=32)`（`:169-198`）：**midpoint** 求解器，`t` 从 1 → 0，`dt = 1/32`，每步两次 `velocity`（32 步 = 64 次前向）
   - 返回 CPU fp32 `[frames, 64]`
5. `:151` `YuE2VAE.from_pretrained(vsnap, decoder_only=True)` —— **只要 decoder**（`prep_real.py` 用的是 encoder 那一半）
6. `:152` `decode_tiled(z.T[None], core_frames=750, halo_frames=16, output_device="cpu")`：
   每块 750 帧（30 s）+ 左右各 16 帧 halo，**没有 crossfade**，`halo_frames` 必须 ≥ `required_halo`（`modeling_vae.py:532-536`）；
   输出长度 = `natural_output_length(T)` = **1920·T − 64** 采样
7. `:153` `sf.write(..., 48000, subtype="PCM_24")` → `/M101/yue2/tok/full/listen_real/real_pred_rt_v9.flac`，打印 `RENDER DONE`

**时长为什么和原曲一模一样**：`T = 3888` 帧 → `1920×3888 − 64 = 7,464,896` 采样 → `/ 48000` = **155.518667 s**，
和 ffprobe 实测的 155.518667 s 完全一致（原曲也是 155.518667 s）。回环的**帧数**由 head 的 token 数决定，
所以只要 token 不塌，时长就等于原曲。

#### 常见疑问

1. **为什么 `train_lora` 必须传 1？** `:44-47` 两个 `if` 都不进 → `AdamW([])` → `ValueError`。STEPS=0 时它不会真的更新，
   只是让 `lora_best.pt` 被存下来、并在渲染时加载。
2. **`head_best.pt` 是训过的吗？** 不是。`save_all("best")` 在 step 0 就调用（`:110`），之后没有任何更新。
3. **为什么只渲染 held-out 一首？** 结尾硬编码 `hold`。想每首都听就换 `HOLD_TRACK` 再跑一次（`NAME` 也换——
   `train.log` 是追加模式，`head_best.pt` / `lora_best.pt` 会被覆盖）。
4. **`seed=4242` 是什么？** NAR 的初始噪声种子（`nar.py:45-46`）。同一 seed + 同一串 token → 同一段 latent；
   换 seed = 换一次采样，细节会变、内容不变。
5. **为什么不走 `nar_lora.py`？** 它从零初始化 LoRA（**不加载**社区 v9），而且 STEPS=0 时从没存过 `best.pt`，
   结尾 `torch.load(best.pt)` 直接 `FileNotFoundError`。
6. **`evaluate()` 里 `head.eval()` → 结尾又 `head.train()`（`:95` / `:106`）有没有问题？** head 已 `requires_grad_(False)`，
   也不进训练循环，无害。
