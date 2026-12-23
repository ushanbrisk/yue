# 路线 D — 从零重训 head（最贵的一条）

> 目标：不用社区的 head，从零（或从某个 checkpoint 出发）训一个「MERT 特征 → semantic token」的 head。
> 这是社区版里最贵的一步，正常情况下**不需要**——路线 A/B 已经覆盖了「用社区 head」和「在社区 head 上微调」。
> 只有想彻底换一套 token dialect 时才走这条。
>
> 位置总表见 [`mothersperior-taset.md`](./mothersperior-taset.md)；完整细节见 `training_steps.md` §9。

---

## 1. 三种训法（选一个）

| 脚本 | 训什么 | 要 token 标签 | 要真音频 | 说明 |
|---|---|---|---|---|
| `train_v2.py` | head | ✅（minted 的真 token） | ❌ | 纯监督，最简单；社区 v2/v5 配方 |
| `teacher_train.py` | head | ❌（NAR 当老师） | ✅ | 无标签微调；`loss = minted soft-CE + λ·NAR flow loss` |
| `joint.py` / `joint_v6.py` | head + NAR LoRA | ✅ | ✅ | 见 [test_B.md](./test_B.md) |

---

## 2. 输入

### 2.1 `train_v2.py`（纯 minted）

| 路径 | 必需 | 说明 |
|---|---|---|
| `/M101/yue2/tok/full/feats/<pid>.npy` | ✅ | **4 层** `[4, T, 1024]` fp16（脚本硬取 index 3 = layer 20）。⬜ 现在是空的，要先跑 `extract_full.py`（见 [test_B.md](./test_B.md) §4 ①②） |
| `/M101/yue2/yue2-corpus/tracks/<pid>/semantic.npy` | ✅ | 真 token 标签。软链层 ⬜ 现在是空的 |
| `/M101/yue2/tok/full/sem_nbr_idx.npy` + `sem_nbr_cos.npy` | ✅ | 近邻软标签表 ✅ 已在位 |
| `/M101/yue2/tok/full/feats_aug/<pid>_k*.npy` | 选填 | `USE_AUG=1` 时混入的增强特征（脚本本身**不生成**，没有就别开） |

留出集不用手动分：`md5(pid) % 20 == 0` 的 pid 自动当 val（5%）。

### 2.2 `teacher_train.py`（NAR 当老师）

上面全部，**再加**：

| 路径 | 必需 | 说明 |
|---|---|---|
| `/M101/yue2/real/prep/<name>/{mert.npy,lat.npy,prefix.npy}` | ✅ | 先跑 `prep_real.py`（[test_A.md](./test_A.md) §4 ①）；至少 2 首（一首 held-out） |
| 初始化 head | ✅ | 用 `torch.load` 读 → **只能是 `.pt`**（不吃 `.safetensors`）。可以从 `train_v2.py` 的 `best.pt` 出发 |

### 2.3 不想下 155 GB 语料的话

可以本地自建：用我们自己的 `yue2.cli batch` 生成一批歌当 minted 语料（`training_steps.md` §9.2），
产出的 `semantic.npy` 就是 AR 模型自己吐的 token，再照 `extract_full.py` 的逻辑算 `feats/`。
代价是 GPU 时间，收益是 0 字节下载（**注意坑 5**）。

---

## 3. 依赖

### 3.1 模型

| 模型 | 位置 | 谁用 |
|---|---|---|
| `m-a-p/YuE2-3B` | `/ssd` hub 缓存 | 只有 `teacher_train.py` 用（AR prefill + NAR velocity）；`train_v2.py` **不加载任何 HF 模型** |
| `m-a-p/MERT-v2-FullSong` | `/ssd` hub 缓存 | 只有 `extract_full.py`（算 `feats/`）用 |
| 近邻表 `sem_nbr_*.npy` | `/M101/yue2/tok/full/` ✅ | 两个脚本都读 |

### 3.2 脚本

`/M101/yue2/scripts/` 下：`extract_full.py`、`train_v2.py`、`teacher_train.py`、`ckpt_io.py`（转 `.pt` 用）。

### 3.3 环境

`/home/luke/miniconda3/envs/yue2/bin/python`；GPU 3090；内存 188 GB
（`train_v2.py` 把**全部** train+val 特征读进内存，4,720 首 ≈ 19 GB）；`scipy` 只有 `extract_full.py` 要。

---

## 4. 怎么跑

```bash
PY=/home/luke/miniconda3/envs/yue2/bin/python
cd /M101/yue2/scripts
# 不要 export HF_HOME：/etc/profile:40 已设成 /ssd/.cache/huggingface，extract_full.py 直接继承即可
```

### ① 前置：软链层 + `feats/`（见 test_B.md §4 ①②）

### ②a 从零训 head（有 token 标签）

```bash
$PY train_v2.py my_head 30000 1        # <outname> <steps> <use_aug 0|1>
```

配方：per-track 实例归一化、近邻软标签 CE（`ALPHA=0.25` / `TAU=0.05`）、dropout 0.2、
AdamW lr 3e-4 / betas (0.9, 0.95) / wd 0.05、batch 32 × 512 帧、cosine + 200 步 warmup。

### ②b 无标签微调（NAR 当老师）

```bash
export HOLD_TRACK="<held-out 的 prep 目录名>"
$PY teacher_train.py my_teacher 3000 1.0 /M101/yue2/tok/full/my_head/best.pt
#   <name> <steps> <lambda_nar> <init_ckpt(.pt)>
```

### ②c 复现社区 v6–v9 的四档扫描

见 [test_B.md](./test_B.md) §4 ③b（`joint_v6.py`，`AUX_W` = 0.3 / 1.0 / 2.0 / 4.0，四轮**并行**、不链式）。

---

## 5. 期望输出

### 5.1 产物

| 路径 | 内容 |
|---|---|
| `/M101/yue2/tok/full/<name>/best.pt` | `train_v2.py`：`{"model": state_dict, "cfg": {NAME, VOCAB, WIN, D, L, H, instnorm}}`（只在 top-1 提升时存）；`teacher_train.py`：`{"model", "cfg"}` |
| `/M101/yue2/tok/full/<name>/last.pt` | 只有 `teacher_train.py` 产出（`train_v2.py` 不存 last） |
| `/M101/yue2/tok/full/<name>/train.log` | `train_v2.py` 每 500 步一行、`teacher_train.py` 每 100 步一行 |
| `/M101/yue2/tok/full/<name>/result.json` | `train_v2.py`：`{name, best_top1, top5, top1_or_nbr, steps, aug, train_tracks, val_tracks}` |

### 5.2 日志长什么样

```
# train_v2.py
my_head: train 4484 val 236 aug 1
loaded 412s variants/track 1.00
EVAL my_head step 500 loss 5.132 top1 0.0612 top5 0.1930 top1-or-nbr 0.1204 1820s
EVAL my_head step 30000 loss 3.204 top1 0.1890 top5 0.4500 top1-or-nbr 0.3410 41200s
RESULT my_head: top1 0.1890 top5 0.4500 top1-or-nbr 0.3410

# teacher_train.py
real train tracks 11 | held-out rock__song01
EVAL step 0 real_nar 1.1590 minted_top1 0.1890
RESULT my_teacher: best real_nar 0.9810 (start 1.1590)
```

### 5.3 验收标准

| 指标 | 期望 | 说明 |
|---|---|---|
| `train_v2.py` top-1 | 接近社区的 **18.9%** | 社区 v5 head：top-1 18.9% / top-5 45.0% / top-1-or-neighbour 34.1% |
| `train_v2.py` top-5 / top1-or-nbr | ≈ 45% / 34% | 同上 |
| `teacher_train.py` `real_nar` | 下降 | held-out 真音频的 NAR flow loss |
| `teacher_train.py` `minted_top1` | 基本不变 | head 没有丢掉通用性 |
| `joint_v6.py` 四档 `AUX_W` | 各自独立跑完 | 别把 v8 接到 v9 后面 |

---

## 6. 坑

1. **`feats/` 必须是 4 层布局**：`train_v2.py` / `teacher_train.py` / `joint.py` 都硬取 `[3]`，
   单层会 `IndexError: index 3 is out of bounds`。只有 `joint_v6.py` 两种都吃。
2. **磁盘**：`feats/` 4 层全量（4,720 首）≈ **164.6 GB**（实测 8192 B/帧、平均 4571 帧/首），而 `/M101` 只剩 119 GB → **放不下**。
   只留 layer 20 能砍到 ≈ 41.2 GB（放得下），但那样 `train_v2.py` / `joint.py` 硬取 `[3]` 就不能用了（只有 `joint_v6.py` 兼容单层）。
   另一条路：只算一部分 —— `extract_full.py 1000` ≈ 35 GB。
3. **`train_v2.py` 把全部特征读进内存**（≈19 GB），`joint.py` 同理；`joint_v6.py` 有 `MINTED_CAP=4000` 上限。
4. **`teacher_train.py` 的 init 只吃 `.pt`**（`torch.load`）；要喂 `.safetensors` 先用 `ckpt_io.load_ckpt` 转一下。
5. **自建语料不能用 `make_semantic.py` 产 `semantic.npy`**：那是社区 head 的输出，拿它当标签等于让新 head 去学社区 head（循环论证）。
   标签必须来自 **AR 模型自己吐的 token**（`yue2.cli` 的输出）。
6. **`train_v2.py` 不存 `last.pt`**，只在 top-1 提升时覆盖 `best.pt`。
7. **`extract_full.py` 不设 `HF_HOME`**（其它脚本 `setdefault` 成 `/M101/yue2/hf`）。登录 shell 从 `/etc/profile:40`
   继承 `HF_HOME=/ssd/.cache/huggingface`，直接跑就命中缓存；非登录 shell（`nohup` / cron）要自己导出同一个值。
   **新下载**要导到 `/M101/dataset/.cache/huggingface`，别写 `/ssd`。
8. **`train_v2.py` 的 `USE_AUG=1` 需要 `feats_aug/`**，脚本自己不生成增强特征；没有就传 `0`。
9. **`/M101/yue2/hf/hub` 必须存在**：`teacher_train.py:15` 硬写
   `glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]`（**不走 `HF_HOME`**）→ 缺了直接 `IndexError`。
   已软链到 `/ssd/.cache/huggingface/hub`；丢了重建：`ln -sfn /ssd/.cache/huggingface/hub /M101/yue2/hf/hub`。

### 时间与磁盘预算

| 项 | 数字 |
|---|---|
| `extract_full.py`（4,720 首，3090） | 实测 1.7 s/首 → ≈ 2.2 小时，输出 ≈ **164.6 GB**（`/M101` 剩 119 GB，放不下，见坑 2） |
| `train_v2.py` 30,000 步 | ≈ 12–20 小时 |
| `joint.py` 3,000 步 | ≈ 3–5 小时 |
| `joint_v6.py` 3,000 步（含 VAE 解码） | ≈ 6–10 小时 |

---

## 7. 细节索引

| 想查 | 看 |
|---|---|
| 社区三种训法的对比、v2/v5 配方 | `training_steps.md` §9.1 |
| 本地自建 minted 语料（省 155 GB） | `training_steps.md` §9.2 |
| 时间/磁盘预算 | `training_steps.md` §9.3 |
| head 结构、超参（`VOCAB/WIN/D/L/H`、LR、ALPHA/TAU） | `training_steps.md` 附录 B |
