# abcflow 实验结论

冻结官方 NAR（不加 LoRA）、只微调社区 head、prefix 用 `cot=full`（lyrics + genres + ABC）。
数据：社区 minted 语料 4720 首（4504 train / 216 val），每首的 `semantic.npy` 是 YuE2 AR 自己采样的
token（mint 流水线 `abc → semantic → nar → vae`），`latent.npy` 是 NAR 用这串 token 渲染出的 latent。

## 1. semantic token 已经是 ABC 的充分统计量（2026-12-23）

**给定一串够用的 token，NAR 根本不再读 prefix 里的 ABC。** 用真 token 或 v9 head 的预测 token
（top1 仅 0.20）时，off / full / ABC 半移 / 等长填充 / 删 ABC 五种 prefix 的 flow MSE 差异都在
0.6%（真 token）/ 0.2%（head token）以内 —— ABC 在这个条件下是冗余的。

只有 token 退化时 ABC 才显出价值，而且主要当**无序上下文**用（t=0.8，zero-emb）：
`full 0.9676` < `shift 0.9883`（ABC 打乱仍保留约 80% 收益）< `pad 1.0352`（等长填充）
< `noabc 1.0839` ≈ `off 1.0877`。

反方向**不成立**：token 绝不是冗余的。random token 比真 token 差 119%，全零 embedding 差 62%。

### 数据

`probe_conditioning.py`：4 首 val × 3 个 eval 窗口 = 12 个窗口，head top1 0.198，
flow-matching velocity MSE（越低越好），固定噪声。

| arm | tokens | t=0.2 | t=0.5 | t=0.8 |
|---|---|---|---|---|
| off | oracle | 0.9743 | 0.7306 | 0.6720 |
| off | head | 0.9818 | 0.7470 | 0.6907 |
| off | random | 1.1397 | 1.2401 | 1.4687 |
| off | zero | 0.9901 | 0.7838 | 1.0877 |
| full | oracle | 0.9731 | 0.7299 | 0.6723 |
| full | head | 0.9802 | 0.7453 | 0.6904 |
| full | random | 1.0919 | 1.1248 | 1.3790 |
| full | zero | 0.9889 | 0.7782 | **0.9676** |
| shift | oracle | 0.9741 | 0.7304 | 0.6733 |
| shift | head | 0.9808 | 0.7460 | 0.6913 |
| shift | random | 1.0853 | 1.1002 | 1.3420 |
| shift | zero | 0.9893 | 0.7791 | 0.9883 |
| pad | oracle | 0.9783 | 0.7363 | 0.6784 |
| pad | head | 0.9858 | 0.7515 | 0.6969 |
| pad | random | 1.1269 | 1.2304 | 1.4814 |
| pad | zero | 0.9963 | 0.7869 | 1.0352 |
| noabc | oracle | 0.9771 | 0.7339 | 0.6730 |
| noabc | head | 0.9846 | 0.7495 | 0.6912 |
| noabc | random | 1.1507 | 1.2601 | 1.4714 |
| noabc | zero | 0.9954 | 0.7902 | 1.0839 |

arm：`off` 社区条件（ABC 段为空）；`full` 语料 prefix；`shift` ABC 段循环半移；
`pad` ABC 段换成等长换行 token；`noabc` 删掉 ABC 段（保留 instruction 文本）。
tokens：`oracle` 真 `semantic.npy`；`head` v9 head argmax；`random` 均匀随机 code；
`zero` 全零 codec embedding（等于不给 token 信息）。

## 2. 推论

1. **flow loss 教不了 token 准确度。** head token 与真 token 在 flow MSE 上只差 2–3%，而
   random / zero 差 119% / 62%。单窗口 flow-only 优化能把 loss 压到**低于 oracle**
   （`mf-1-001257` t=0.5：head 0.6454、oracle 0.6395，100 步 lr 1e-4 后 0.5822），
   代价是 top1 0.23 → 0.06；lr 1e-3 直接变差（0.6455 → 0.6792，512/512 个 argmax 全变）。
   → token 准确度只能由 soft-CE 支承担；`head_best.pt` 因此按**验证目标**
   `lam_flow * flow_head + lam_ce * ce` 选（`train_abcflow.py` 的 `Run.score`），
   只按 `flow_head` 选会挑到最崩塌的 head。
2. **两臂在 v9 起点不可区分**（300 步 pilot，同 seed 配对）：

   | arm | flow_head | oracle | gap | abc_shift | top1 | top5 | nbr | ce | obj | 成本 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | off  step 0 | 0.8065 | 0.7923 | +0.0143 | — | 0.1839 | 0.4388 | 0.3341 | 4.806 | 5.6130 | 0.70 s/步 14.3G |
   | off  step 300 | 0.8066 | 0.7923 | +0.0144 | — | 0.1844 | 0.4387 | 0.3348 | 4.803 | 5.6099 | |
   | full step 0 | 0.8054 | 0.7918 | +0.0135 | 0.7926 | 0.1839 | 0.4388 | 0.3341 | 4.806 | 5.6119 | 0.79 s/步 19.6G |
   | full step 300 | 0.8053 | 0.7918 | +0.0135 | 0.7926 | 0.1842 | 0.4380 | 0.3347 | 4.803 | 5.6085 | |

   300 步只把目标挪了 0.003；token 指标两臂完全相同（CE 支与 prefix 无关）。
   → **3000 步配对长跑预期是零结果**。要让 full prefix 的价值显形，需要让 token 变差：
   换弱 init（如 `tokenizer_head_v5_30k.safetensors`）或从头训，或直接测「token 退化时的
   鲁棒性」（已测到：full 比 off 低 6%–11%）。
3. **成本。** 最坏情况（8 个最长前缀，4612 token）：off 0.85 s/步 14.2G，full 1.25 s/步 19.8G
   （24G 卡，余量约 4G）。3000 步两臂合计约 1.5 h。

## 3. 验证套件

`selftest_abcflow.py`：bf16 **10/10**、fp32（`--fp32`，同时关 TF32）**7/7**。
要点：cached 路径（prefix K/V `no_grad` + tail 带梯度）与 `CachedNAR.velocity` 及稠密
`nar_velocity` 在 fp32 下相对差 1.4e-06；`prefix_kv` 与社区 `ar_layer` 循环逐位相等；
cached vs naive 的 loss 相对差 9.3e-08、head 梯度 1.3e-06（bf16 下 1.7e-4 / 3.5e-2）；
两臂 20 步的 `(pid, window, CE-batch crc)` 序列完全一致。

## 4. 保留意见

- 全部是 **512 帧窗口上的 flow-matching velocity MSE**（t ∈ {0.2, 0.5, 0.8}，固定噪声），
  **不是音频指标**。渲染音频的 SNR / LTAS / log-mel 尚未比较（`--render-pid` 已实现但未跑），
  「ABC 顺序不重要」目前只在 flow MSE 意义上成立。
- oracle 的 0.672 不是重建误差：velocity MSE 预测的是 `noise − x1`，本身有不可约方差；
  只有条件之间的**差**有意义（0.672 vs 0.691 vs 1.469）。
- 样本只有 12 个窗口、4 首 val，prefix 偏长；结论在更短 prefix / 更弱 head 上是否成立未测。
