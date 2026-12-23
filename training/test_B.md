# 路线 B — 在自己的音频上重训 head + NAR LoRA

> 目标：社区的 head 是在 YuE2 自己生成的歌上训的；你的真实录音有混音、母带、编配差异。
> 在自己的音频上再训一轮（head + NAR LoRA 一起），NAR 的 flow loss 当老师，
> 同时用 minted 语料做正则（防止 head 只认你的风格、LoRA 崩掉）。
> 这是复现社区 v6–v9 的主战场。
>
> 位置总表见 [`mothersperior-taset.md`](./mothersperior-taset.md)；完整细节见 `training_steps.md` §7。

---

## 1. 三种训法（选一个）

| 脚本 | 训什么 | 损失 | 备注 |
|---|---|---|---|
| `joint.py` | head + NAR LoRA | 只有 latent flow loss + minted soft-CE | 简单、快；社区 v1–v5 用的 |
| `joint_v6.py` | head + NAR LoRA | 上面 + **音频域损失**（log-mel L1 / 多分辨率 STFT / 立体声宽度） | **社区 v6–v9 用的就是这个**，但有三个坑 |
| `nar_lora.py` | 只 NAR LoRA（head 冻结） | flow loss | head 不想动时用 |

---

## 2. 输入

### 2.1 你自己的歌（和路线 A 同一套）

| 路径 | 必需 | 说明 |
|---|---|---|
| `/M101/yue2/real/artist/<name>.{flac,txt,lyrics.txt}` | ✅ | 同 [test_A.md](./test_A.md) §2 |
| `/M101/yue2/real/prep/<name>/{mert.npy,lat.npy,prefix.npy}` | ✅ | 先跑 `prep_real.py`（路线 A 第 ① 步） |
| `/M101/yue2/ComfyUI/input/train/<tag>/<base>.{flac,mp3,wav}` | `joint_v6.py` 必需 | 原始音频，**只有 `joint_v6.py` 的音频域损失要**（见 §6 坑 4） |

约束：

- **每首至少 512 帧（≈20.5 s）**。`joint.py` 对更短的歌会在 `random.randint(0, n-512)` 报错；
  `joint_v6.py` 会自动跳过（`len(lat) >= WIN`）。
- **至少 2 首**：一首 held-out（`HOLD_TRACK` / `HOLD` 指定 prep 目录名），其余训练。
- 歌名建议 `<tag>__<base>`，`joint_v6.py` 的 `audio_path()` 靠 `__` 拆分去找原始音频。

### 2.2 minted 语料（正则项）

| 路径 | 状态 | 说明 |
|---|---|---|
| `/M101/dataset/yue2-minted-corpus/`（4,720 首 / 156 GB） | ✅ 已下完 | 真数据 |
| `/M101/yue2/yue2-corpus/tracks/<pid>/` | ⬜ **空，必须先建** | 软链层，所有脚本的 `ROOT` 指向它 |
| `/M101/yue2/tok/full/feats/<pid>.npy` | ⬜ **空，必须先算** | MERT 特征，训练脚本拿它当「曲目表」 |

**为什么 `audio.flac`（149 GB，占语料 96%）也必须下**：`feats/` 只能由 `extract_full.py` 从它算出来；
而 `joint.py:55` / `joint_v6.py:55` / `nar_lora.py:63` 都是 `glob("feats/*.npy")` 列曲目，
`feats/` 空 → `pids` 空 → `random.choice([])` 直接 `IndexError`，路线 B 起不来。

---

## 3. 依赖

### 3.1 模型

| 模型 | 位置 | 说明 |
|---|---|---|
| 初始化 head / NAR LoRA | `/M101/yue2/tok/full/` | `joint.py` 用 `ckpt_io` → `.safetensors` / `.pt` 都吃；**`joint_v6.py` / `nar_lora.py` 用 `torch.load` → 只能是 `.pt`** |
| `sem_nbr_idx.npy` + `sem_nbr_cos.npy` | `/M101/yue2/tok/full/` ✅ | 近邻软标签表，`joint*.py` 从这里读 |
| `m-a-p/YuE2-3B` / `YuE2-Vae` | `/ssd` hub 缓存 | 基座 + VAE（`joint_v6` 还要 VAE decoder 做音频域损失） |
| `m-a-p/MERT-v2-FullSong` | `/ssd` hub 缓存 | 只有 `extract_full.py` 用 |

常用初始化组合：

- `joint.py`（接着社区 v9 往下训）：`tokenizer_head_joint_v9.safetensors` + `nar_lora_joint_v9.safetensors`
- `joint_v6.py`（复现社区 v6–v9）：`tokenizer_head_v5_30k` + `nar_lora_joint_v4` → 先转成 `head_init.pt` / `nar_init.pt`

### 3.2 脚本

`/M101/yue2/scripts/` 下：`extract_full.py`、`joint.py`、`joint_v6.py`、`nar_lora.py`、`ckpt_io.py`（都 ✅ 已打路径补丁）。

### 3.3 数据

minted 语料每首要能读到：`audio.flac`（`extract_full.py`）、`semantic.npy`、`latent.npy`、`request.json`、`item.json`。

### 3.4 环境

`scipy 1.18.1` ✅（`extract_full.py` 用）、`ffmpeg` ✅（`joint_v6.py` 兜底转码）、GPU 3090、
内存 188 GB（`joint.py` 把**全部** minted 特征读进内存 ≈ 19 GB；`joint_v6.py` 有 `MINTED_CAP=4000` 上限）。

---

## 4. 怎么跑

```bash
PY=/home/luke/miniconda3/envs/yue2/bin/python
# 不要 export HF_HOME：/etc/profile:40 已设成 /ssd/.cache/huggingface，extract_full.py 直接继承即可
```

### ① 建软链层（一次性，零拷贝）

```bash
mkdir -p /M101/yue2/yue2-corpus/tracks
for d in /M101/dataset/yue2-minted-corpus/tracks/*/; do
  pid=$(basename "$d")
  mkdir -p "/M101/yue2/yue2-corpus/tracks/$pid"
  for f in audio.flac semantic.npy latent.npy request.json item.json config.json; do
    [ -e "$d$f" ] && ln -sfn "$d$f" "/M101/yue2/yue2-corpus/tracks/$pid/$f"
  done
done
ls /M101/yue2/yue2-corpus/tracks | wc -l      # 应该是 4720
```

### ② 算 MERT 特征（实测 1.7 s/首 → 4,720 首 ≈ 2.2 小时；产出 ≈ 164.6 GB —— `/M101` 剩 119 GB **放不下**，见坑 10）

```bash
cd /M101/yue2/scripts
$PY extract_full.py            # 可加一个数字参数只跑前 N 首：$PY extract_full.py 100
```

### ③a `joint.py`（无音频域损失）

```bash
mkdir -p /M101/yue2/tok/full/listen_real
export HOLD_TRACK="<held-out 的 prep 目录名>"      # 不设 = 自动把第一首当 held-out
$PY joint.py my_joint 3000 1 1 \
    /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
    /M101/yue2/tok/full/nar_lora_joint_v9.safetensors 32
#   <name> <steps> <train_head 0|1> <train_lora 0|1> <init_head> <init_lora|none> [rank]
```

### ③b `joint_v6.py`（带音频域损失，社区 v6–v9）

```bash
# 先把 .safetensors 转成 .pt（joint_v6 用 torch.load）
$PY - <<'EOF'
import sys, torch; sys.path.insert(0, "/M101/yue2/scripts")
from ckpt_io import load_ckpt
W = "/M101/yue2/tok/full"
torch.save(load_ckpt(f"{W}/tokenizer_head_v5_30k.safetensors"), f"{W}/head_init.pt")
torch.save(load_ckpt(f"{W}/nar_lora_joint_v4.safetensors"),  f"{W}/nar_init.pt")
print("converted")
EOF

export HOLD="<held-out 的 prep 目录名>"     # 坑 1：脚本里写死成 05_crossing_the_frame
export MINTED_CAP=4000 AUX_W=4.0 AUX_TMAX=0.4 AUX_FR=150   # 坑 2：AUX_W 默认 0
$PY joint_v6.py my_audio_loss_run 3000 1 1 \
    /M101/yue2/tok/full/head_init.pt /M101/yue2/tok/full/nar_init.pt 32
```

社区的 v6–v9 就是 `AUX_W` 四档**并行扫描**（不是链式，四轮都从 v5 head + v4 LoRA 出发、各 3,000 步、数据一样）：

| 运行名 | `AUX_W` |
|---|---:|
| joint_v6 | 0.3 |
| joint_v7 | 1.0 |
| joint_v8 | 2.0 |
| joint_v9 | 4.0 |

### ③c `nar_lora.py`（只训 NAR LoRA，可选）

```bash
export HOLD_TRACK="<held-out 的 prep 目录名>"
$PY nar_lora.py my_nar 3000 32 /M101/yue2/tok/full/head_init.pt    # <name> <steps> <rank> <head_ckpt(.pt)>
```

---

## 5. 期望输出

### 5.1 产物

| 路径 | 内容 |
|---|---|
| `/M101/yue2/tok/full/feats/<pid>.npy` | `[4, T, 1024]` fp16（`KEEP=[1,8,14,20]`，index 3 = layer 20），**实测平均 35.6 MB/首**（8192 B/帧；全量 4,720 首 ≈ 164.6 GB） |
| `/M101/yue2/tok/full/info.json` | `{"keep": [1, 8, 14, 20]}` |
| `/M101/yue2/tok/full/<run>/head_{best,last}.pt` | `{"model": state_dict, "cfg": {...}}` |
| `/M101/yue2/tok/full/<run>/lora_{best,last}.pt` | `{"lora": [A0,B0,…], "io": {vae2llm, llm2vae}, "rank"}`（只有 `train_lora=1` 才有） |
| `/M101/yue2/tok/full/<run>/train.log` | 每 100 步一行 EVAL |
| `/M101/yue2/tok/full/listen_real/real_pred_<run>.flac` | `joint.py` / `nar_lora.py` 结尾用 best 渲染 held-out |
| `/M101/yue2/tok/full/listen_real/real_pred_<run>_<held>.flac` | `joint_v6.py` 的版本（带 held-out 名字） |
| `/M101/yue2/real/prep/<name>/tokens_<hash>.npy` | 只有 `nar_lora.py` 产出（head 出好的 token 缓存） |

### 5.2 日志长什么样

```
my_joint: head 1 lora 1 | real 11 tracks, held-out rock__song01 | minted 4484/236
EVAL step 0 real_nar 1.1590 minted_top1 0.1890 real_repeat 0.093
step 25 nar 1.0231 ce 4.812 63s mem 17.3G
EVAL step 3000 real_nar 0.9810 minted_top1 0.1870 real_repeat 0.030
RESULT my_joint: best real_nar 0.9810 (start 1.1590)
held-out tokens: unique 0.18 repeat 0.0300
RENDER DONE
```

`joint_v6.py` 的 EVAL 多一列 `real_mel X.XXdB`，step 行多一列 `aux 0.xxx`。

### 5.3 验收标准

| 指标 | 期望 | 含义 |
|---|---|---|
| `real_nar` | **下降**（社区 1.159 → 0.981） | held-out 真音频的 flow loss |
| `minted_top1` | **基本不变**（≈18–19%） | head 没有过拟合到你的风格；一路下跌 = 正则被破坏 |
| `real_repeat` | **下降**（社区 9.3% → 3.0%） | token 重复率降了 = head 变健康 |
| `aux`（仅 v6） | **不为 0** | 永远是 `0.000` → `audio_path()` 没映射上，音频域损失静默消失 |
| `real_mel`（仅 v6） | 有数值，量级 4–5 dB（社区 v9 ≈ 4.29 / 4.48 / 4.44） | 音频域指标 |
| 产物 | `head_best.pt` / `lora_best.pt` / `train.log` + `listen_real/` 有渲染 | |

---

## 6. 坑

1. **`HOLD` 写死**：`joint_v6.py:16` 是 `HOLD="05_crossing_the_frame"`。不 `export HOLD=…` 匹配到 prep 目录，
   `holds` 为空 → `hold=holds[0]` 直接 `IndexError`。（`joint.py` / `nar_lora.py` 用 `HOLD_TRACK`，不设也能跑。）
2. **`AUX_W` 默认 0**：`joint_v6.py:15`。不显式导出，音频域损失**整个不生效且不报错**，跑完和 `AUX_W=0` 一模一样。
3. **`joint_v6.py` 不吃 `.safetensors`**（`torch.load`）→ 必须先转 `.pt`（§4 ③b）。`joint.py` 用 `ckpt_io`，两种都行。
4. **`audio_path()` 认不出你的文件**（`joint_v6.py:97-101`）：只找
   `/M101/yue2/real/coheed/<base>.flac` 或 `/M101/yue2/ComfyUI/input/train/<tag>/<base>.*`。
   映射不上 → 音频损失静默消失（`aux` 恒 0）。最省事是建软链，或直接改这个函数去 `real/artist/<name>.*` 找。
5. **`extract_full.py` 不设 `HF_HOME`**（其它脚本 `setdefault` 成 `/M101/yue2/hf`）。登录 shell 从 `/etc/profile:40`
   继承 `HF_HOME=/ssd/.cache/huggingface`，直接跑就命中缓存；非登录 shell（`nohup` / cron）要自己导出同一个值。
   **新下载**要导到 `/M101/dataset/.cache/huggingface`，别写 `/ssd`。
6. **`best` 是按 held-out latent flow loss 选的**，不是音频域指标、更不是听感。
   `head_best.pt` 未必是耳朵最好的那个 → 比 `train.log` 里的 `real_mel`，或每个 checkpoint 都渲染一版听。
7. **`listen_real/` 必须先 `mkdir -p`**，否则脚本跑到最后一步 `sf.write` 才崩。
8. **`joint.py` / `train_v2.py` 硬取特征 index 3**（4 层布局）。`joint_v6.py` 两种布局都吃（会 mmap）。
9. **v6–v9 是并行扫描不是链式**：别把 v8 接到 v9 后面。
10. **磁盘**：`/M101` 剩 119 GB（2026-12-17 `df -h`），而 `feats/` 4 层全量要 ≈ **164.6 GB** → **放不下**。
    只有三条路：① 只算一部分（`extract_full.py 1000` ≈ 35 GB）；② 只留 layer 20（≈41.2 GB，但 `joint.py` / `train_v2.py`
    硬取 `[3]` 就废了，只有 `joint_v6.py` 能用）；③ 换盘/扩容。`/ssd` 只读，别写。
11. 时间参考：`extract_full.py` 实测 1.7 s/首 → 全量 ≈2.2 h；`joint.py` 3,000 步 ≈3–5 h；`joint_v6.py` 3,000 步 ≈6–10 h。
12. **`/M101/yue2/hf/hub` 必须存在**：`joint.py:18` / `joint_v6.py:19` / `nar_lora.py:16` 硬写
   `glob("/M101/yue2/hf/hub/models--m-a-p--*/snapshots/*")[0]`（**不走 `HF_HOME`**）→ 缺了直接 `IndexError`。
   已软链到 `/ssd/.cache/huggingface/hub`；丢了重建：`ln -sfn /ssd/.cache/huggingface/hub /M101/yue2/hf/hub`。

---

## 7. 细节索引

| 想查 | 看 |
|---|---|
| 语料下载命令、软链层、`feats` 细节 | `training_steps.md` §7.1 / §7.2 |
| `joint.py` / `joint_v6.py` 参数与验收 | `training_steps.md` §7.3 / §7.4 |
| 关键超参（LR、ALPHA/TAU、`spec_loss` 构成） | `training_steps.md` 附录 B |
| 故障排查 15 条 | `training_steps.md` §12 |
