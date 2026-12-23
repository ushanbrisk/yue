# TRAINING_STEPS.md —— 手把手复现 abcflow 实验

这份文档假设你**完全不懂原理**，只想照着敲命令，把 `FINDINGS.md` 里的结论重新跑出来。

每一节都是同一个格式：

- **命令** —— 直接复制粘贴即可
- **耗时** —— 大概要等多久
- **期望输出** —— 用来对照的数字（不一致先别慌，看「差异说明」）
- **这一步在干嘛** —— 用大白话解释
- **出错怎么办** —— 常见报错

> **所有命令都在仓库根目录敲**，也就是
> `/home/luke/distributed_machine_learning/YuE`
>
> ```bash
> cd /home/luke/distributed_machine_learning/YuE
> ```
>
> 每次开新终端都要先敲这一句。脚本靠「自己所在的目录」去找 `abcflow` 这个包，
> 所以**不需要**设 `PYTHONPATH`，但**必须**从根目录用 `python training2/xxx.py` 这种写法启动。

---

## 0. 三句话背景

1. 我们**只微调 head**（一个把 512 帧 MERT 音频特征压成 512 个离散码、每帧一个的小网络），
   **NAR 冻结用官方原版权重，不加 LoRA**。
2. 社区训练时给 NAR 的文字条件（prefix）里**没有 ABC 谱**（`cot=off`）；
   我们要试的是把**歌词 + 风格 + ABC 谱**全喂进去（`cot=full`），看 NAR 会不会渲得更好。
3. 数据集是社区自己「铸造」的 4720 首：每首都有 AR 采出来的 semantic token、
   NAR 渲出来的 latent、VAE 解出来的音频，所以**有真值可以监督**。

结论已经写在 `FINDINGS.md`：**当 token 够用时，NAR 根本不看 prefix 里的 ABC**
（semantic token 已经是 ABC 的充分统计量）。这份文档只负责让你自己复现一遍。

---

## 1. 开跑前检查（1 分钟）

一条一条敲，每条的「期望」都对得上再往下走。

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
```

期望：`NVIDIA GeForce RTX 3090, 24576 MiB, 15 MiB` 左右。
如果 `memory.used` 是好几 G，说明**有别的任务在占卡**，等它结束再跑（24G 卡跑满臂要 19.8G）。

```bash
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available())"
```

期望：`3.12.4 2.10.0+cu128 True`。`True` 说明 torch 能看到 GPU。

```bash
python -c "import yue2; print(yue2.__file__)"
```

期望：`/home/luke/distributed_machine_learning/YuE/src/yue2/__init__.py`
（`yue2` 是 editable 安装的包，训练数学直接用它的源码，不复制）。

```bash
ls /M101/dataset/yue2-minted-corpus/tracks | wc -l
ls /M101/yue2/tok/full/feats | wc -l
ls -laL /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors
```

期望：两个 `4720`，以及一个 171278808 字节（≈171 MB）的权重文件（这是 head 的起点）。
注意它是**符号链接**，指向 `/ssd/.cache/huggingface/hub/models--Mothersuperior--.../snapshots/.../`，
所以要用 `ls -laL`（带 `-L` 才是真实大小）而不是 `ls -la`。

```bash
df -h / /M101
```

期望：`/` 只剩十几 G，`/M101` 还有 100 G 以上。
**注意别把产物写到 `/`**：一个 checkpoint 171 MB，每个 run 会存 2 个（best + last）≈ 327 MB。
不写 `--out` 时默认就是 `/M101/yue2/abcflow/runs/<name>`（安全），所以**照抄本文档的命令就行，
别自己改成 `/home/...` 或 `/tmp/...`**。

---

## 2. 目录里每个文件是干嘛的

```
training2/
├── FINDINGS.md              结论 + 数据表（先读这个）
├── TRAINING_STEPS.md        本文件：怎么复现
├── selftest_abcflow.py      上路前的自检（10 项）
├── probe_conditioning.py    探针 A：NAR 到底读不读 ABC   → FINDINGS §1
├── probe_single_window.py   探针 B：flow loss 能不能教 token 准确度 → FINDINGS §2.1
├── train_abcflow.py         训练入口（--cot off|full 两臂）
└── abcflow/
    ├── common.py            路径和常量
    ├── data.py              读语料、读 prefix、instnorm 统计缓存
    ├── narflow.py           模型加载、prefix KV 预填、NAR 前向、两个 loss
    └── metrics.py           token 准确度 + 音频指标
```

产物（**不要**放仓库里）：

```
/M101/yue2/abcflow/
├── cache/instnorm_stats.npz   39 MB，每首曲目的整轨 mean/std 缓存
└── runs/<name>/               每个 run 一个目录：args.json train.log result.json
                               head_best.pt head_last.pt [trace.json]
```

---

## 3. 步骤 1：自检（bf16，约 2 分钟）—— 必须全绿

**这一步在干嘛**：上路前检查车。里面 10 项检查分别验证
「我们新写的 NAR 前向和官方实现一致」「prefix 的 K/V 和社区循环逐位相等」
「梯度能传到 head、且传不到冻结的 backbone」「两臂同 seed 采到的样本完全一样」等。
只要有一项 FAIL，**先别跑训练**，把 FAIL 那行贴出来。

```bash
python training2/selftest_abcflow.py 2>&1 | tee /tmp/selftest_bf16.log
echo "EXIT=$?"
```

`tee` 会同时把输出存到 `/tmp/selftest_bf16.log`，方便后面回看。

期望最后一行：

```
10/10 checks passed in 104s
EXIT=0
```

期望的 10 行 PASS（数字可能有末位差异，判据是「PASS」这个字）：

```
PASS [g] 20 steps, both arms identical (pid, window, CE-batch crc)
PASS [i] off 0.850s/step 14.2G full 1.250s/step 19.8G (8 longest prefixes in the corpus; peak 19.8G < 22G)
PASS [h] 4720 tracks, longest prefix 4612 (mf-1-001024) -> 5639 <= 24576
PASS [d] 50/50 prefix.npy == token_prefixes(cot=full); off prefix 249 tokens vs full 896, instruction differs: True
PASS [e] fresh whole-track pass on mf-1-000123 matches instnorm_stats.npz (np.array_equal)
PASS [f] fp32 (TF32 off) rel err vs einsum softmax reference 4.59e-07 (P=37, 19 tail rows, GQA 16/8)
PASS [a] t=0.5, 64 frames, P=142: new vs CachedNAR 2.08e-02, new vs dense 2.11e-02, dense vs CachedNAR 2.15e-02 (limit 4.3e-02, torch.bfloat16)
PASS [b] P=4207: 28 layers bitwise equal to the community ar_layer loop (max |diff| 0.0e+00)
PASS [c] P=4207 T=512 cot=full: cached 0.636262 vs naive 0.636153 (rel 1.7e-04 < 5e-02); head grad rel diff 3.5e-02 < 1e-01; argmax identical: True
PASS [j] flow loss 0.6455 -> 0.5981 (0.926x in 30 steps at lr 0.0001, min 0.5981) vs oracle 0.6396; head grad norm 2.69e-02; top1 0.229 -> 0.117; backbone grads: False
```

### 逐条解释（不想看可以跳过）

| 项 | 验证什么 | 关键数字 |
|---|---|---|
| g | 两臂同 seed，采到的 `(曲目, 窗口, CE batch)` 序列**完全一致** → 两臂严格配对 | 20 步全等 |
| i | 每臂每步耗时 + 峰值显存（用全语料最长的 8 个 prefix，最坏情况） | off 0.85 s/步 14.2G，full 1.25 s/步 19.8G |
| h | 上下文不爆：最长 prefix 4612 + 窗口 512 + 余量 ≤ 24576 | 5639 ≤ 24576 |
| d | 语料里的 `prefix.npy` 和我们用 `token_prefixes(cot="full")` 造出来的**完全一致**（50 首抽查）；`off` 前缀是另造的 | 50/50 |
| e | instnorm 统计缓存和现算的整轨统计 `np.array_equal` | 一致 |
| f | 我们手写的带 mask 的 GQA attention vs fp32 einsum 参考 | 4.59e-07 |
| a | 新 NAR 前向 vs 官方 `CachedNAR.velocity` vs 稠密参考 | bf16 下 2e-2（bf16 本身的噪声底，见步骤 2） |
| b | `prefix_kv` vs 社区 `ar_layer` 循环的 K/V | **逐位相等**（max diff 0.0） |
| c | 「prefix 不带梯度 + tail 带梯度」的省算力路径 vs 整条序列一把算 | loss 差 1.7e-04，head 梯度差 3.5e-02 |
| j | 单窗口只开 flow loss：loss 下降、梯度到了 head、**backbone 一个梯度都没有** | 0.6455 → 0.5981，backbone grads: False |

### 差异说明（重要，别当成 bug）

- **[c] 和 [j] 里的 loss 数字每次跑会小幅浮动**（bf16 的累加顺序和 SDPA kernel 选择会变），
  只要 `PASS` 就不用管。
- **[a] 的 2e-2 不是误差，是 bf16 的噪声底**：两个官方实现互相之间也差 2.15e-02。
  想看真实误差做步骤 2。
- **[j] 的 `top1 0.229 -> 0.117` 是预期行为，不是 bug**：flow loss 会为了降 MSE 而把 token 弄坏，
  这正是 `FINDINGS.md §2.1` 的结论。判据只要求「loss 下降 + 梯度到 head + backbone 冻结」。

### 出错怎么办

- `ModuleNotFoundError: No module named 'abcflow'` → 你不在仓库根目录，或者用了 `cd training2` 之后敲 `python selftest_abcflow.py`。
  回到根目录用 `python training2/selftest_abcflow.py`。
- 提示 `instnorm_stats.npz` 不存在 → 不用管，selftest 发现缓存不存在会**自动建一遍，约 8 分钟**
  （全语料 4720 首整轨扫一遍，实测 499 s），之后所有步骤都复用它。缓存已经在
  `/M101/yue2/abcflow/cache/instnorm_stats.npz`（39 MB），正常情况下这一步是秒过的。
- `RuntimeError: CUDA out of memory` → 有人在占卡（`nvidia-smi` 看一眼），等它结束。
- 只有 [a] FAIL → 多半是显存紧张导致 SDPA 换了 kernel，把完整那一行贴出来看。

---

## 4. 步骤 2：自检（fp32，约 16 秒）—— 看真实误差

**这一步在干嘛**：bf16 只有 8 位有效数字，两个本来完全等价的实现也会差 2e-2。
把模型换成 fp32（同时关掉 TF32），误差就会掉到 1e-6 量级 —— 这才能证明「我们的实现和官方数学上完全一致」。

```bash
python training2/selftest_abcflow.py --skip-smoke --fp32 2>&1 | tee /tmp/selftest_fp32.log
echo "EXIT=$?"
```

`--skip-smoke` = 跳过步骤 1 里那两次 20 步的子进程（g/i 两项），因为它们本来就是在 bf16 下测的。

期望最后一行：

```
7/7 checks passed in 16s
EXIT=0
```

完整的 7 行（fp32 下 [c] 会自动改用较短的 `off` 前缀 P=101，因为 fp32 跑整条 4207 token 的参考太慢；
[j] 被跳过，[g]/[i] 被 `--skip-smoke` 跳过）：

```
PASS [h] 4720 tracks, longest prefix 4612 (mf-1-001024) -> 5639 <= 24576
PASS [d] 50/50 prefix.npy == token_prefixes(cot=full); off prefix 249 tokens vs full 896, instruction differs: True
PASS [e] fresh whole-track pass on mf-1-000123 matches instnorm_stats.npz (np.array_equal)
PASS [f] fp32 (TF32 off) rel err vs einsum softmax reference 4.59e-07 (P=37, 19 tail rows, GQA 16/8)
PASS [a] t=0.5, 64 frames, P=142: new vs CachedNAR 1.41e-06, new vs dense 1.52e-06, dense vs CachedNAR 1.60e-06 (limit 1.0e-04, torch.float32)
PASS [b] P=4207: 28 layers bitwise equal to the community ar_layer loop (max |diff| 0.0e+00)
PASS [c] P=101 T=512 cot=off: cached 0.637663 vs naive 0.637663 (rel 9.3e-08 < 1e-04); head grad rel diff 1.3e-06 < 1e-03; argmax identical: True
```

**这一步真正要看的是 [a] 和 [c]**：bf16 下是 2e-2 / 1.7e-4，fp32 下变成 **1.4e-06 / 9.3e-08**。
差 4 个数量级 → 我们的实现和官方数学上是同一个东西，bf16 的 2e-2 纯粹是精度噪声。

### 出错怎么办

- [a] 的误差是 `6.8e-04` 这种量级 → TF32 没关干净。当前版本已经在 `main()` 里
  `torch.backends.cuda.matmul.allow_tf32 = not args.fp32` 处理好了；如果还出现，说明你改过 `selftest_abcflow.py`。
- 显存不够 → fp32 模型比 bf16 大一倍（约 12 GB 权重），先确认卡是空的。

---

## 5. 步骤 3：探针 A —— NAR 到底读不读 prefix 里的 ABC（约 1 分钟）

**这一步在干嘛**：复现 `FINDINGS.md §1` 那张表。
做法：固定 4 首 val 曲目 × 3 个窗口 × 3 个 t，用 **5 种 prefix**（有 ABC / ABC 打乱 / ABC 换成等长换行 / 删掉 ABC / 完全没 ABC）
分别配 **4 种 token**（真 token / head 预测 token / 随机 token / 全零 embedding），
量 NAR 的 flow-matching 速度 MSE。**数字越小越好。**

```bash
python training2/probe_conditioning.py 2>&1 | tee /tmp/probe_conditioning.log
```

耗时：实测 **1 分 10 秒**（比预想的快，因为 12 个窗口 × 5 臂 × 4 种 token 的 NAR 前向在 bf16 下很快）。

跑完先看第一行（告诉你样本量和 head 的 token 准确度）：

```
12 windows from 4 val tracks, head top1 0.198
```

然后是完整的 20 行表格，期望（`oracle` / `head` / `zero` 十五行应当**逐位对上**）：

```
arm    tokens  t=0.2   t=0.5   t=0.8
off    oracle  0.9743  0.7306  0.6720
off    head    0.9818  0.7470  0.6907
off    random  1.1360  1.2491  1.4840
off    zero    0.9901  0.7838  1.0877
full   oracle  0.9731  0.7299  0.6723
full   head    0.9802  0.7453  0.6904
full   random  1.0887  1.1337  1.3850
full   zero    0.9889  0.7782  0.9676
shift  oracle  0.9741  0.7304  0.6733
shift  head    0.9808  0.7460  0.6913
shift  random  1.0830  1.1082  1.3536
shift  zero    0.9893  0.7791  0.9883
pad    oracle  0.9783  0.7363  0.6784
pad    head    0.9858  0.7515  0.6969
pad    random  1.1254  1.2348  1.4947
pad    zero    0.9963  0.7869  1.0352
noabc  oracle  0.9771  0.7339  0.6730
noabc  head    0.9846  0.7495  0.6912
noabc  random  1.1479  1.2694  1.4851
noabc  zero    0.9954  0.7902  1.0839
```

五个 arm 是什么：

| arm | prefix 长什么样 |
|---|---|
| `off` | 社区条件：ABC 段是空的 `[ABC_START, ABC_END]` |
| `full` | 语料 `prefix.npy` 原文：歌词 + 风格 + **完整 ABC** |
| `shift` | `full` 的 ABC 段**循环半移**（内容打乱、长度不变） |
| `pad` | `full` 的 ABC 段换成**等长的换行 token**（长度在、内容没了） |
| `noabc` | `full` 的 ABC 段**整段删掉**（instruction 文本保留） |

四种 token 是什么：

| tokens | 含义 |
|---|---|
| `oracle` | 语料里的真 `semantic.npy` |
| `head` | v9 head 对同一窗口的 argmax 预测（top1 只有 0.198） |
| `random` | 均匀随机 code |
| `zero` | 全零 codec embedding（等于**完全不给 token 信息**） |

### 怎么读这张表（这就是结论本身）

1. **token 好的时候，ABC 完全没用。** `full` 和 `off` 在 oracle / head 两种 token 下差异 < 0.6%。
2. **token 烂的时候，ABC 才显出价值**，而且主要当「无序上下文」用（看 `zero` 那几行，t=0.8）：
   `full 0.9676` < `shift 0.9883`（把谱打乱还保留约 80% 收益）< `pad 1.0352`（等长填充）< `noabc 1.0839` ≈ `off 1.0877`。
3. **反方向不成立：token 绝不是冗余的。** `random` 比真 token 差约 119%，全零 embedding 差约 62%。
4. `oracle` 那几行的绝对值（0.67–0.98）**不是重建误差**：flow MSE 预测的是 `noise − x1`，本身有不可约方差。
   **只有条件之间的差有意义**（0.672 vs 0.691 vs 1.484）。

### 差异说明

- **`random` 那五行的数字每次跑会变**（脚本里随机 token 没有固定种子）。
  `FINDINGS.md` 记的那次是 `full 1.0919/1.1248/1.3790`，这次是 `1.0887/1.1337/1.3850`。
  结论看的是「random 比 oracle 差一倍多」这个量级，不是小数位。
- `oracle` / `head` / `zero` 三种是确定的（噪声种子固定），两次跑**逐位一致**。

---

## 6. 步骤 4：探针 B —— flow loss 能不能教 token 准确度（约 2.5 分钟）

**这一步在干嘛**：复现 `FINDINGS.md §2.1`。
拿**一个** 512 帧窗口、t=0.5、固定噪声，先量 4 种 token 的 flow MSE，
然后**只开 flow loss** 在这一个窗口上硬优化 head 三次（三个学习率，每次都从原始权重重新开始）。

```bash
python training2/probe_single_window.py 2>&1 | tee /tmp/probe_single_window.log
```

耗时：实测 **2 分 30 秒**。

期望第一行（四个基线，**这行最重要**）：

```
window mf-1-001257 t=0.5: head 0.6456 (top1 0.229) oracle 0.6395 random 0.9646 zero-emb 0.6676
```

读法（都以 oracle 0.6395 为基准）：head 的 token 0.6456 **只差 1%**，
而随机 token 0.9646 **差 51%**、全零 embedding 0.6676 **差 4%**。

然后是三条学习率曲线（每 10 步打一行），最后各有一行汇总，期望：

```
lr 0.0001: 0.6456 -> 0.5823 (0.902x in 100 steps, min 0.5810), top1 -> 0.061, 465/512 argmax tokens changed
lr 0.0003: 0.6456 -> 0.5881 (0.911x in 60 steps, min 0.5866), top1 -> 0.072, 459/512 argmax tokens changed
lr 0.001:  0.6456 -> 0.6796 (1.053x in 40 steps, min 0.6456), top1 -> 0.000, 512/512 argmax tokens changed
```

读法（这就是结论）：

- **flow loss 可以被压到比 oracle 还低**（0.5823 < 0.6395），代价是 **top1 从 0.229 崩到 0.061**，
  而且 **512 个 argmax token 里有 465 个变了** —— 它不是「学到了更好的 token」，是**把 token 弄坏了换低 MSE**。
- **lr 1e-3 直接变差**（0.6456 → 0.6796，比起点还高，top1 掉到 0.000，512/512 全变）：
  straight-through 估计在高学习率下会冲过头。
- 推论：**token 准确度只能靠 soft-CE 那一支**。所以 `train_abcflow.py` 选 `head_best.pt` 时
  用的是 `lam_flow * flow_head + lam_ce * ce`（`Run.score`），**只按 flow_head 选会挑到最崩塌的 head**。

### 差异说明

- `random` 那个数**没固定种子**，会变（我两次跑是 0.9424 / 0.9646）。
- 三个基线和三条曲线的末位会因 bf16 浮动：`FINDINGS.md` 记的是第一次跑的
  `head 0.6454 / 0.5822 / 0.6792`，这次是 `0.6456 / 0.5823 / 0.6796`。
  稳定的格局是「0.90x / 0.91x / 1.05x」+「top1 崩到 0.06」+「几百个 argmax 全变」。

---

## 7. 步骤 5：两臂 300 步 pilot（每臂约 4 分钟）

**这一步在干嘛**：真正跑训练。**两臂唯一的差别是 `--cot`**：

- `--cot off` = 社区的做法，prefix 里**没有** ABC
- `--cot full` = 我们的做法，prefix = 歌词 + 风格 + **ABC 谱**

同 init、同 seed、同数据顺序、同 eval 窗口，所以两臂是**逐样本配对**的，差值才有意义。

**先跑 off 臂：**

```bash
python training2/train_abcflow.py \
  --name pilot_off --cot off \
  --steps 300 --seed 0 \
  --out /M101/yue2/abcflow/runs/pilot_off \
  2>&1 | tee /tmp/pilot_off.log
echo "EXIT=$?"
```

**再跑 full 臂**（加 `--diag-abc-shift`，它会额外量一个「把 ABC 段循环半移」后的 oracle，
用来判断 NAR 到底有没有在读谱）：

```bash
python training2/train_abcflow.py \
  --name pilot_full --cot full \
  --steps 300 --seed 0 --diag-abc-shift \
  --out /M101/yue2/abcflow/runs/pilot_full \
  2>&1 | tee /tmp/pilot_full.log
echo "EXIT=$?"
```

**两臂必须顺序跑，不要并行**（一张 24G 卡放不下两个）。

### 期望输出

第一行（确认配置）：

```
pilot_off: cot=off steps=300 train 4504 val 216 win 512 mb 16 out /M101/yue2/abcflow/runs/pilot_off
```

然后每 25 步一行训练日志、每 100 步一行 EVAL。最后一行：

```
RESULT pilot_off: best flow_head 0.8066 (start 0.8065) 222s peak 14.3G
RESULT pilot_full: best flow_head 0.8053 (start 0.8054) 253s peak 19.6G
```

EVAL 行（off 臂，step 0 和 step 300）：

```
EVAL step 0   flow head 0.8065 oracle 0.7923 gap +0.0143 ratio 1.0180 | t=0.2 h0.9818/o0.9743 | t=0.5 h0.7470/o0.7305 | t=0.8 h0.6907/o0.6720 | top1 0.1839 top5 0.4388 nbr 0.3341 ce 4.806 repeat 0.070 obj 5.6130 0s
EVAL step 300 flow head 0.8066 oracle 0.7923 gap +0.0144 ratio 1.0181 | t=0.2 h0.9822/o0.9743 | t=0.5 h0.7479/o0.7305 | t=0.8 h0.6898/o0.6720 | top1 0.1844 top5 0.4387 nbr 0.3348 ce 4.803 repeat 0.071 obj 5.6099 220s
```

EVAL 行（full 臂）：

```
EVAL step 0   flow head 0.8054 oracle 0.7918 gap +0.0135 ratio 1.0171 | t=0.2 h0.9802/o0.9732 | t=0.5 h0.7453/o0.7299 | t=0.8 h0.6906/o0.6725 | abc_shift 0.7926 | top1 0.1839 top5 0.4388 nbr 0.3341 ce 4.806 repeat 0.070 obj 5.6119 0s
EVAL step 300 flow head 0.8053 oracle 0.7918 gap +0.0135 ratio 1.0170 | t=0.2 h0.9805/o0.9732 | t=0.5 h0.7459/o0.7299 | t=0.8 h0.6895/o0.6725 | abc_shift 0.7926 | top1 0.1842 top5 0.4380 nbr 0.3347 ce 4.803 repeat 0.071 obj 5.6085 251s
```

### 怎么读这些数字

| 字段 | 含义 | 越小越好？ |
|---|---|---|
| `flow head` | 用 **head 预测的 token** 渲出来的 flow MSE | 越小越好 |
| `oracle` | 同一窗口用**真 token** 的 flow MSE（上限参照） | 不是重建误差，只有**条件之间的差**有意义 |
| `gap` / `ratio` | `head − oracle` / `head ÷ oracle` | 两臂可比的核心数字 |
| `t=0.2/0.5/0.8` | flow-matching 的插值位置；大 t 更偏「粗结构」 | — |
| `abc_shift` | 把 ABC 段**循环半移**（内容打乱、长度不变）后的 oracle | 若 ≈ oracle，说明 NAR 根本没在读谱 |
| `top1` / `top5` | head 预测 token 的准确度（top5 是真 token 在前 5 里） | 越大越好 |
| `nbr` | 真 token 或它的 16 个近邻之一在 top1 | 越大越好 |
| `ce` | 验证集 soft-CE（第二支 loss） | 越小越好 |
| `repeat` | 预测 token 序列里的重复率 | 越小越好 |
| `obj` | `lam_flow * flow_head + lam_ce * ce`，**`head_best.pt` 按它选** | 越小越好 |

**pilot 的结论：两臂不可区分。**

- off：flow_head 0.8065 → 0.8066，obj 5.6130 → 5.6099
- full：flow_head 0.8054 → 0.8053，obj 5.6119 → 5.6085
- 300 步只把目标挪了 0.003；token 指标两臂**完全相同**（CE 支和 prefix 无关）
- `abc_shift 0.7926` ≈ `oracle 0.7918`（差 0.0008）→ **NAR 没在读 ABC 的内容**

### 想让「两臂配对」这件事被机器验证

加 `--trace`，它会把每一步采到的 `(pid, 窗口起点, CE-batch crc)` 写到 `trace.json`。
selftest 的 [g] 项就是靠它验证两臂序列完全一致的。自己验：

```bash
python -c "
import json
a=json.load(open('/M101/yue2/abcflow/runs/selftest_off/trace.json'))
b=json.load(open('/M101/yue2/abcflow/runs/selftest_full/trace.json'))
print(len(a), a==b)"
```

期望：`20 True`。

### 出错怎么办

- `TypeError: 'list' object is not callable` → 早期版本 `self.train`（曲目列表）遮住了 `train()` 方法，已修；
  出现说明你用的是旧文件。
- `ZeroDivisionError: float division by zero`（在 EVAL 行）→ 早期版本 eval 累加写错导致全是 0，已修。
- OOM → 降 `--mb 16` 到 `--mb 8`（CE 支的瞬时显存减半），或等占卡的进程结束。
- `head_best.pt` 每次都被 step 0 覆盖（`obj` 从没下降过）→ 正常，说明 300 步没学到东西。

---

## 8. 步骤 6（可选）：3000 步长跑

**先读这一段再决定要不要跑。** 按 pilot 的结果，3000 步配对长跑**预期是零结果**：
两臂从 v9 head 这个起点出发，指标不会分开。跑它的唯一价值是把「零结果」坐实。

```bash
python training2/train_abcflow.py \
  --name abcfull_s0 --cot full \
  --steps 3000 --lr 1e-4 --wd 0.05 --warmup 50 --clip 1.0 --seed 0 \
  --win 512 --mb 16 --lam-flow 1.0 --lam-ce 1.0 --alpha 0.25 --tau 0.05 \
  --init /M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors \
  --out /M101/yue2/abcflow/runs/abcfull_s0 \
  --stats /M101/yue2/abcflow/cache/instnorm_stats.npz \
  --eval-every 100 --eval-tracks 4 --diag-abc-shift \
  2>&1 | tee /tmp/abcfull_s0.log
```

`off` 臂把 `--cot full` 改成 `--cot off`、去掉 `--diag-abc-shift`、`--name`/`--out` 换成 `abcoff_s0` 即可。

耗时：full ≈ 3000 × 0.79 s ≈ 40 min + eval；off ≈ 3000 × 0.70 s ≈ 35 min + eval；**两臂合计约 1.5 h**。
建议挂后台：

```bash
nohup python training2/train_abcflow.py --name abcfull_s0 --cot full --steps 3000 --seed 0 \
  --diag-abc-shift --out /M101/yue2/abcflow/runs/abcfull_s0 > /tmp/abcfull_s0.log 2>&1 &
```

看进度：`tail -f /tmp/abcfull_s0.log`（Ctrl-C 退出 tail，**不会**杀掉训练）。

### 想让 full 臂的价值显形，该改什么

pilot 说明「token 够用时 ABC 没用」。要让 ABC 显形，得让 token 变差：

1. 换弱 init：`--init /M101/yue2/tok/full/tokenizer_head_v5_30k.safetensors`
   （这个文件在，同样是符号链接、同样 171 MB）
2. 或从头训 head
3. 或干脆不训，只测「token 退化时的鲁棒性」—— 探针 A 已经测到了（full 比 off 低 6%–11%）

---

## 9. 步骤 7（可选、**从未跑过**）：渲染音频

`--render-pid` 会把 head 的 token 和真 token 各走一遍「NAR + VAE」，渲成 flac 并对 `audio.flac` 算指标。
`--steps 1` 是因为 `render()` 要读 `<out>/head_best.pt`，所以得先让训练跑哪怕一步把 checkpoint 存出来。

```bash
python training2/train_abcflow.py --name render_test --cot full --steps 1 --seed 0 \
  --render-pid mf-1-000009 --out /M101/yue2/abcflow/runs/render_test
```

`mf-1-000009` 是 val 集的第一首（`md5(pid) % 20 == 0` 才算 val，共 216 首：
`mf-1-000009 mf-1-000010 mf-1-000033 mf-1-000074 …`），它目录里 `audio.flac` / `config.json` /
`request.json` 都齐，够 `render()` 用。

> **警告：这条路只写完了，一次都没执行过。** 签名我逐个对着源码核过（`synthesize` / `decode_tiled` /
> `audio_metrics`），并在代码里加了 `torch.cuda.empty_cache()`（VAE 要叠在 ~19.6G 的训练峰值上），
> 但**第一次跑很可能报错**。它会输出：
>
> ```
> RENDER <pid> head:   snr_db ... wave_corr ... ltas_db ... mel_l1_db ... unique ... repeat ...
> RENDER <pid> oracle: snr_db ... wave_corr ... ltas_db ... mel_l1_db ... unique ... repeat ...
> ```
>
> 产物是 `<out>/head_<pid>.flac` 和 `<out>/oracle_<pid>.flac`（48 kHz / PCM_24）。
>
> 意义：`FINDINGS.md §4` 明确说目前所有结论都只在 **flow MSE** 上成立，**不是音频指标**。
> 想把「ABC 顺序不重要」升级成音频意义上的结论，必须跑这一步。

---

## 10. 怎么看结果文件

每个 run 目录 `/M101/yue2/abcflow/runs/<name>/` 里有：

| 文件 | 内容 | 怎么看 |
|---|---|---|
| `args.json` | 这次跑用的全部参数 | 复现时对照 |
| `train.log` | 所有 EVAL 行（stdout 的子集） | `grep EVAL train.log` |
| `result.json` | 起点的全部指标、`best_score`、`best_flow_head`、峰值显存、总耗时、步数 | `python -c "import json;print(json.load(open('.../result.json')))"` |
| `head_best.pt` / `head_last.pt` | 验证目标最好 / 最后一步的 head 权重（各 171 MB） | 交给 `render()` 或后续实验 |
| `trace.json` | 只有加了 `--trace` 才有：每步的 `(pid, 窗口, CE-batch crc)` | 两臂配对验证 |

快速对比两臂：

```bash
grep EVAL /M101/yue2/abcflow/runs/pilot_off/train.log
grep EVAL /M101/yue2/abcflow/runs/pilot_full/train.log
```

---

## 11. 排错速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'abcflow'` | 不在仓库根目录 | `cd /home/luke/distributed_machine_learning/YuE`，用 `python training2/xxx.py` |
| `ModuleNotFoundError: No module named 'yue2'` | editable 包没装 | `pip install -e .`（在仓库根目录） |
| `CUDA out of memory` | 有人占卡 / `--mb` 太大 | `nvidia-smi` 看占用；`--mb 8` |
| 统计缓存报错（pid 列表 / 帧数对不上） | 语料变了但缓存没重建 | 加 `--build-stats`（约 8 分钟，会重算并覆盖 `instnorm_stats.npz`） |
| selftest [a] FAIL 但数字在 2e-2 量级 | bf16 噪声底，正常 | 用 `--fp32` 复核 |
| selftest [c] 里 `argmax identical: False` | 两次前向的 argmax 翻了，bf16 抖动 | 先 `--fp32` 看是否消失；消失就不是 bug |
| `/` 磁盘写满 | `--out` 指到了根分区 | `--out /M101/yue2/abcflow/runs/<name>` |
| 训练日志 `nar` 值乱跳（0.46–1.09） | 正常：每步随机 t、随机窗口、随机噪声 | 看 EVAL 的滑动平均，别看单步 |
| 30 分钟还没跑完 300 步 | 卡被别的进程抢了 | `nvidia-smi` 看利用率 |

---

## 12. 成本与耗时一览（实测，RTX 3090 24G）

| 步骤 | 命令 | 耗时 | 峰值显存 |
|---|---|---|---|
| 统计缓存（一次性） | 自动 / `--build-stats` | 499 s | 低 |
| 自检 bf16（10 项） | `selftest_abcflow.py` | 104 s | 19.8G |
| 自检 fp32（7 项） | `selftest_abcflow.py --skip-smoke --fp32` | 16 s | ~14G |
| 探针 A | `probe_conditioning.py` | 1 min（实测 70 s） | ~15G |
| 探针 B | `probe_single_window.py` | 2.5 min（实测 150 s） | ~15G |
| pilot off（300 步） | `train_abcflow.py --cot off --steps 300` | 222 s | 14.3G |
| pilot full（300 步） | `train_abcflow.py --cot full --steps 300` | 253 s | 19.6G |
| 最坏情况（8 个最长 prefix，4612 token） | `--smoke` | off 0.85 s/步 14.2G，full 1.25 s/步 19.8G | 19.8G |
| 3000 步两臂合计 | — | 约 1.5 h | 19.6G |

余量：24G 卡上 full 臂峰值 19.8G，**只剩约 4G**，所以 `--render-pid` 里才必须先 `empty_cache()`。

带「约」字的显存是估计值（那两个探针和 fp32 自检没单独测峰值），其余都是实测。

---

## 13. 一句话总结每个步骤

1. `selftest_abcflow.py` —— 车能开（实现和官方一致、梯度只到 head、两臂配对）。
2. `selftest_abcflow.py --skip-smoke --fp32` —— 误差其实只有 1e-6，bf16 的 2e-2 是噪声底。
3. `probe_conditioning.py` —— **token 够用时 NAR 不读 ABC**；token 烂时 ABC 才有用，且主要当无序上下文。
4. `probe_single_window.py` —— **flow loss 教不了 token 准确度**，它能被压到比 oracle 还低，代价是 token 崩掉。
5. `train_abcflow.py --cot off|full` —— 两臂从 v9 起点**不可区分**（300 步，obj 只挪 0.003）。

结论的完整版、全部数据表和保留意见见 **`FINDINGS.md`**。
