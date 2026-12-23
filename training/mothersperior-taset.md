# Mothersuperior 社区版：模型 / 脚本 / 数据都在哪

> 本文只回答「东西放在哪、谁读它、现在有没有」。完整步骤、参数、验收标准见
> [`training_steps.md`](./training_steps.md)；社区版到底做了什么见 [`community_tutorial.md`](./community_tutorial.md)。
> 最后核对：2026-12-16，下面的路径和「现状」都在本机 `ls` 过一遍。

---

## 0. 四条路线

| 路线 | 目标 | 训练 | 入口脚本（都在 `/M101/yue2/scripts/`） | 额外要的东西 |
|---|---|---|---|---|
| **A** | 录音 → semantic token → 回环成音频（验收社区 head 好不好使） | 否 | `prep_real.py` → `extract_full.py`（少量）→ `joint.py 0 0 1` | 4 个权重 + minted 软链层 + 少量 `feats/`（`joint.py` 的 `evaluate()` 要 minted 验证集） |
| **B** | 在自己的音频上重训 head + NAR LoRA | 是 | `extract_full.py` → `joint.py` / `joint_v6.py` | minted 语料 + `feats/` |
| **C** | 给某个艺术家训 AR LoRA（文本 → 他的歌） | 是 | `cursor_prep.py` → `ar_prep.py` → `ar_lora_cursor.py` → `ladder.sh` / `ar_generate.py` | minted 语料（只要 json + `semantic.npy`） |
| **D** | 从零重训 head | 是 | `train_v2.py` / `teacher_train.py` | minted 语料 + `feats/` |

---

## 1. 从 HF 下的三样东西 → 本机位置

| HF 仓库 | 内容 | 本机位置 | 状态 |
|---|---|---|---|
| `Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`（**模型仓**） | 4 个权重 + 16 个脚本 + 2 张近邻表 + README | `/ssd/.cache/huggingface/hub/models--Mothersuperior--yue2-mothersuperior-realaudio-tokenizer-v4/snapshots/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/` | ✅ 只读，不搬不重下 |
| `Mothersuperior/yue2-minted-corpus`（**数据集**，4,720 首 / 156 GB） | `tracks/<pid>/…` + `regularizer/minted_regularizer_pack.pt` | `/M101/dataset/yue2-minted-corpus/` | ✅ 已下完 |
| `m-a-p/YuE2-3B`（基座 LM，6.8 GB） | `model.safetensors` + `qwen.tiktoken` | `/ssd/.cache/huggingface/hub/models--m-a-p--YuE2-3B/snapshots/8f24312f…/` | ✅ |
| `m-a-p/YuE2-Vae`（506 MB） | VAE | `/ssd/.cache/huggingface/hub/models--m-a-p--YuE2-Vae/snapshots/152733a1…/` | ✅ |
| `m-a-p/MERT-v2-FullSong`（2.4 GB） | 特征器（layer 20，24 kHz → 25 Hz） | `/ssd/.cache/huggingface/hub/models--m-a-p--MERT-v2-FullSong/snapshots/`（有 3 个 revision，脚本按仓名加载，HF 自己解析） | ✅ |

### 1.1 社区模型仓里有什么（`snapshots/e2e63d859f…/`）

| 文件 | 大小 | 谁用 |
|---|---:|---|
| `tokenizer_head_joint_v9.safetensors` | 163.3 MB | head，MERT 特征 → semantic token。路线 A/B/C 默认用它 |
| `nar_lora_joint_v9.safetensors` | 134.0 MB | NAR LoRA，配 v9 head（token → latent） |
| `tokenizer_head_v5_30k.safetensors` | 163.3 MB | `joint_v6.py` 的**初始化点**（社区 v6–v9 都从它出发） |
| `nar_lora_joint_v4.safetensors` | 134.0 MB | `joint_v6.py` 的**初始化点** |
| `assets/sem_nbr_idx.npy` / `sem_nbr_cos.npy` | 各 2.0 MB | token 近邻表，`joint*.py` 读（和我们 `training/assets/` 里的 md5 一致） |
| `scripts/` | 17 个文件 | 16 个脚本 + `joint_v6_release.json`；另有 `joint_v6_README.md` |
| 没下的 | — | v4/v5/v8 中间版本、`*.bf16`、`*_comfyui`（用不上） |

### 1.2 数据集每首目录里有什么（`tracks/<pid>/`）

| 文件 | 大小 | 内容 | 谁读 |
|---|---:|---|---|
| `audio.flac` | ≈49 MB/首（共 149 GB） | 48 kHz 立体声 | 只有 `extract_full.py` 直接读（算 `feats/`） |
| `semantic.npy` | 28 KB | 真 semantic token（标签） | 全部训练脚本 |
| `latent.npy` | 1.8 MB | VAE latent `[T,64]` | `joint*.py` / `nar_lora.py` |
| `request.json` | 638 B | `{style, lyrics, seed, cot}` | `ar_prep.py` |
| `item.json` | 1.7 KB | 队列项（genre / bpm / caption） | `ar_prep.py`、`extract_full.py`（挑曲目） |
| `prefix.npy` / `abc_tokens.npy` / `score.abc` / `plan*.json` / `config.json` / `result.json` | 小 | AR 的 prompt / 乐谱 / 生成记录 | 我们自己的流程 |

另有 `regularizer/minted_regularizer_pack.pt`（101 MB）：社区 README 推荐的 100 MB 正则包，
但 **`ar_prep.py` 代码里读的是 `tracks/*` 目录，不是这个包**（以代码为准）。

---

## 2. 工作区 `/M101/yue2` —— 每个目录谁读、现在有没有东西

| 路径 | 谁读（脚本里的常量） | 放什么 | 现状 |
|---|---|---|---|
| `scripts/` | 你手动 `cd` | 16 个社区脚本，**已把 `/workspace` 改成 `/M101/yue2`** | ✅ |
| `hf/huggingface` → `/ssd/.cache/huggingface`、`hf/hub` → `/ssd/.cache/huggingface/hub` | 所有脚本的 `HF_HOME`；8 个脚本硬写的 `glob("…/hf/hub/models--m-a-p--*/snapshots/*")[0]` | 只读模型缓存 | ✅ 软链（`hub` 是 12-16 补的，缺了直接 `IndexError`，见 §4 坑 3） |
| `yue2venv/bin/python` → conda `yue2` | `cursor_prep.py:21` 硬编码、`ladder.sh` | | ✅ 软链 |
| `tok/full/` | `joint*.py` 的 `W`、各 `ar_*.py` 的 `OUT` | 4 个权重（软链到 `/ssd`）+ `sem_nbr_*.npy` + 训练产物 | ✅ 权重就位 |
| `tok/full/feats/` | `joint.py:55` / `joint_v6.py:55` / `train_v2.py` 等 `glob("feats/*.npy")` | `extract_full.py` 产出的 `<pid>.npy`（4 层 `[4,T,1024]` fp16） | ✅ **50 首**（路线 A 跑的，1.74 GB）。全量 4,720 首要 ≈ **164.6 GB / ≈2.2 h**，`/M101` 剩 119 GB 放不下（§4 坑 7） |
| `yue2-corpus/tracks/` | 所有脚本的 `ROOT` | **只是软链层**，每首一个目录，文件软链到 `/M101/dataset/yue2-minted-corpus/tracks/<pid>/` | ✅ **4720 个目录已建**（每首 6 个文件软链，0 字节） |
| `real/artist/` | `prep_real.py` 的 `SRC`、`cursor_prep.py`、`ar_generate.py` | 你自己的歌：`<name>.flac` + `<name>.txt`（style）+ `<name>.lyrics.txt` | ⬜ 空 |
| `real/artist_lyrics/` | `ar_prep.py` / `cursor_prep.py` 的 `LYD` | `<name>.lyrics.txt`（和 `artist/` 那份**字节一致**） | ⬜ 空 |
| `real/prep/` | 其它脚本的 `RP` | `prep_real.py` 产出 `<name>/{mert,lat,prefix}.npy`；`cursor_prep.py` 产出 `cursor_words.npy` | ⬜ 空 |
| `real/stems/` | `cursor_prep.py` 的 `ST` | Demucs 输出 `htdemucs/<name>/vocals.wav` | ⬜ 空 |
| `real/ar/` | `ar_prep.py` 的输出 | `dataset.pt` | ⬜ 空 |
| `ComfyUI/input/train/<tag>/<base>.*` | `joint_v6.py` 的 `audio_path()` | 原始录音（音频域损失反查用） | ⬜ 空 |
| `tok/full/gen/`、`tok/full/listen_real/` | `ar_generate.py`、`joint*.py` 结尾渲染 | 生成的 flac | ⬜ 空 |

---

## 3. 每条路线读 / 写哪些位置

| 路线 | 读 | 写 |
|---|---|---|
| **A** | `real/artist/`（你的歌）、`yue2-corpus/tracks/`（软链层）、`tok/full/feats/`（少量）、`tok/full/tokenizer_head_joint_v9` + `nar_lora_joint_v9`、`/ssd` 上的 YuE2-3B / Vae / MERT | `real/prep/<name>/`（`prep_real.py`）、`tok/full/feats/<pid>.npy`（`extract_full.py`）、`tok/full/rt_v9/{head,lora}_best.pt` + `train.log`、`tok/full/listen_real/real_pred_rt_v9.flac`（`joint.py`，STEPS=0） |
| **B** | `yue2-corpus/tracks/`（软链层）、`tok/full/feats/`、`real/prep/`、`tok/full/` 里的初始化权重 | `tok/full/<run>/{head,lora}_{best,last}.pt` + `train.log`、`listen_real/` |
| **C** | `real/artist/` + `real/artist_lyrics/`、`real/prep/`、`yue2-corpus/tracks/`（json + `semantic.npy`） | `real/stems/`、`real/ar/dataset.pt`、`tok/full/<run>/step-*.pt`、`tok/full/gen/` |
| **D** | `yue2-corpus/tracks/`、`tok/full/feats/` | `tok/full/<run>/` |

---

## 4. 和「位置」有关的坑

1. **`yue2-corpus/tracks/` 现在是空的** → 路线 B/C/D 全部起不来（`ROOT` glob 出空列表）。
2. **`feats/` 现在是空的** → 训练脚本拿 `feats/*.npy` 当曲目表，没有它 `pids` 为空会直接 `IndexError`。
   只能由 `extract_full.py` 从 `audio.flac` 算出来。
3. **`/M101/yue2/hf/hub` 必须存在**：8 个脚本（`prep_real` / `joint` / `joint_v6` / `nar_lora` / `ar_prep` /
   `ar_lora` / `ar_lora_cursor` / `teacher_train`）硬写 `glob("/M101/yue2/hf/hub/models--m-a-p--*/snapshots/*")[0]`，
   **这行不走 `HF_HOME`** → 目录不存在就 `IndexError`，一启动就崩。本地最初只建了 `hf/huggingface`，
   2026-12-16 补了 `ln -sfn /ssd/.cache/huggingface/hub /M101/yue2/hf/hub`（`YuE2-3B` / `YuE2-Vae` 快照都命中）。
   另外 `extract_full.py` 自己不设 `HF_HOME`：登录 shell 由 `/etc/profile:40` 提供
   `HF_HOME=/ssd/.cache/huggingface`，直接跑就命中缓存；非登录 shell（`nohup` / cron）要自己导出同一个值；
   **新下载**要导到 `/M101/dataset/.cache/huggingface`，别写 `/ssd`。
4. **社区仓里没有独立的「真实音频 → token → 回环」脚本**：token → 音频的渲染代码只作为训练脚本的尾巴存在
   （`joint.py:135-153` / `joint_v6.py:206-210` / `nar_lora.py:108-117`）。路线 A 用 `joint.py` 跑 **0 步**
   （`STEPS=0`、`TRAIN_HEAD=0`、`TRAIN_LORA=1`）当纯推理用，见 [test_A.md](./test_A.md)。
   `training_steps.md` §6.4 里那个把两段社区代码拼起来的 `roundtrip.py` **不再使用**（社区仓里也没有）；
   `to_community_layout.py`（§6.1）同理，两个本机 `scripts/` 里都没有。
5. **`ladder.sh` 会先 `cd /M101/yue2/tok/full`** 再用裸文件名调 `ar_generate.py`
   → 得先把 `ar_generate.py` + `ckpt_io.py` 拷进 `tok/full/`。
6. **`joint_v6.py` 三处写死的路径/默认值**：`HOLD="05_crossing_the_frame"`（改成你的 prep 目录名）、
   `AUX_W` 默认 0（不导出则音频域损失静默不生效）、`audio_path()` 只认
   `ComfyUI/input/train/<tag>/<base>.*` 或 `real/coheed/`。
7. **磁盘**（2026-12-17 `df -h`）：`/ssd` 剩 146 GB（只读，别写）；`/M101` 剩 119 GB
   （语料已占 156 GB）；`/` 剩 18 GB。**`feats/` 4 层全量要 ≈164.6 GB → 放不下**
   （实测 8192 B/帧 × 21,577,191 帧；只留 layer 20 ≈41.2 GB，但 `joint.py` / `train_v2.py` 硬取 `[3]` 就废了；
   路线 A 只算了 50 首 = 1.74 GB）。
8. `joint.py` 启动时把**全部** minted 特征读进内存（约 19 GB）；`joint_v6.py` 有 `MINTED_CAP=4000` 上限。

---

## 5. 环境（已就绪）

- Python：`/home/luke/miniconda3/envs/yue2/bin/python`（conda env `yue2`，torch / torchaudio 2.10.0+cu128）
- `scipy 1.18.1` + `demucs 4.1.0`（+ einops / julius / lameenc / sphn）**已装好**
- `ffmpeg 4.2.7` 已有；`torchaudio.pipelines.MMS_FA` 可用
- GPU：`nvidia-smi` 当前只列出 1 张 RTX 3090（24 GB），训练统一用它
- `yue2` 包：`/home/luke/distributed_machine_learning/YuE/src/yue2`（editable）

## 6. 想看细节去哪查

| 想查 | 看 |
|---|---|
| 每一步的完整命令、参数、验收指标 | `training_steps.md`（§3 环境 / §4 目录补丁 / §5 权重 / §6 路线 A / §7 路线 B / §8 路线 C / §9 路线 D） |
| 故障排查 15 条、命令速查、超参表 | `training_steps.md` §12、附录 A / B |
| 社区版做了什么、为什么这么设计 | `community_tutorial.md` |
| 我们自己的标签管线（mp3 → latent / semantic / text.json） | `generate_label.md`、`training/scripts/` |
