# YuE2 声学 VAE（`modeling_vae.py`）：latent 空间的定义者

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/modeling_vae.py`（全文 590 行）
> 前置阅读：[`tutorial/decode.md`](./decode.md)（Stage 4 在流水线中的位置与长度算术）、[`tutorial/chunk.md`](./chunk.md)（"帧"是什么）
> 读者假设：知道卷积网络的基本概念（kernel / stride / padding / channel），但没读过 Oobleck / Snake 激活
> 本文所有数值结论均在本机 `conda env yue2` 实测验证

---

## 目录

- [0. 这篇要回答什么](#0-这篇要回答什么)
- [1. 一句话定位：这个文件定义了 latent 空间本身](#1-一句话定位这个文件定义了-latent-空间本身)
- [2. 全景：590 行代码的地图](#2-全景590-行代码的地图)
- [3. 配置层：`YuE2VAEConfig` 的白名单哲学](#3-配置层yue2vaeconfig-的白名单哲学)
- [4. ★ 编码器：Oobleck 的形状推导](#4--编码器oobleck-的形状推导)
- [5. ★ 解码器：Oobleck 的形状推导与"少 64 个采样点"](#5--解码器oobleck-的形状推导与少-64-个采样点)
- [6. SnakeBeta：为什么必须是周期激活](#6-snakebeta为什么必须是周期激活)
- [7. weight_norm：为什么这个老古董还在](#7-weight_norm为什么这个老古董还在)
- [8. ★ 两个"审计过的几何函数"：`_dependency_interval` / `_output_length`](#8--两个审计过的几何函数_dependency_interval--_output_length)
- [9. ★ `decode_tiled`：精确边界的分块解码](#9--decode_tiled精确边界的分块解码)
- [10. `encode` / `decode`：契约与不变量](#10-encode--decode契约与不变量)
- [11. `from_pretrained`：为什么这个 VAE 要自己写一遍](#11-from_pretrained为什么这个-vae-要自己写一遍)
- [12. 内存与确定性纪律](#12-内存与确定性纪律)
- [13. 排查手册](#13-排查手册)
- [14. 速查表](#14-速查表)

---

## 0. 这篇要回答什么

在 Stage 3（`nar.py`）里，模型预测出来的东西叫"声学 latent"，形状 `[T, 64]`。
在 Stage 4（`pipeline.decode`）里，这些 latent 被喂进 VAE，变成 48 kHz 立体声波形。

中间这一步看起来只是一个"解码器"，但真正读这个文件会发现三件出乎意料的事：

1. **它定义了整个系统的坐标系。** `latent_dim=64`、`downsampling_ratio=1920`、`sample_rate=48000`
   这三个数字同时约束了 `nar.py` 的 chunk 切分、`protocol.py` 的 `chunk_ranges`、
   甚至 `modeling_yue2.py` 里 `vae2llm` 这个线性层的输入维度。改一个，另外两个都要跟着改。

2. **它的一半代码在讲"怎么把一首歌切开解码"**（`decode_tiled` + `_dependency_interval` + `_output_length`），
   而不是网络结构本身。这三个函数加起来约 120 行，是整个文件里最容易写出"能跑但结果不对"的部分。

3. **它对数值精度有近乎偏执的要求**：VAE 必须是 FP32、必须是 safetensors、
   必须做严格的 key 集合比对、必须自己实现 `from_pretrained` 而不是用 HF 默认实现。

本文按"先看地图，再看结构，最后看分块解码"的顺序，把这个文件逐段讲透。

---

## 1. 一句话定位：这个文件定义了 latent 空间本身

```
                     ┌──────────────────────────────┐
   波形 [B,2,S] ───► │ OobleckEncoder               │ ──► [B,128,T']  后验参数
   S = 48kHz 立体声  │ (modeling_vae.py:156-205)    │      (mean‖scale)
                     └──────────────────────────────┘
                                     │ chunk(2, dim=1)
                                     ▼
                     [B,64,T']  ← 这就是 latent 空间
                                     │
                                     │  （Stage 3 在这个空间里做 flow matching）
                                     ▼
                     ┌──────────────────────────────┐
                     │ OobleckDecoder               │ ──► 波形 [B,2,1920T'-64]
                     │ (modeling_vae.py:208-265)    │
                     └──────────────────────────────┘
```

**"latent 空间"由三件事共同定义**：

| 维度 | 值 | 定义位置 | 谁依赖它 |
|---|---|---|---|
| 每帧通道数 | 64 | `modeling_vae.py:292` (`latent_dim=64`) | `nar.py` 的噪声张量 `(len(codec), 64)`；`modeling_yue2.py:472` 的 `vae2llm` |
| 压缩比 | 1920 | `modeling_vae.py:292` (`downsampling_ratio=1920`) | `protocol.py:142` 的 chunk 大小；`modeling_vae.py:570` 的 `out_start = start * ratio` |
| 采样率 | 48000 | `modeling_vae.py:292` | `pipeline.py:396` 的时长计算；`SongResult.save` 写 FLAC |

> **一个常见误解**：压缩比 1920 意味着"每帧 = 1920 个采样点"。
> 实际上解码输出长度是 `T × 1920 − 64`（§5 会推导），少掉的 64 个采样点是
> 卷积边界效应，不是 bug。

---

## 2. 全景：590 行代码的地图

| 行号 | 组件 | 一句话职责 |
|---|---|---|
| 20-23 | `checkpoint` | 训练时用的梯度检查点包装（推理不用） |
| 26-31 | `WNConv1d` / `WNConvTranspose1d` | 带 weight-norm 的一维卷积 |
| 34-67 | `snake_beta` / `SnakeBeta` | 周期激活函数及其可训练参数 |
| 70-79 | `get_activation` | 激活工厂：`elu` / `snake` / `none` |
| 82-110 | `ResidualUnit` | 空洞卷积残差块（dilation 1/3/9） |
| 113-131 | `EncoderBlock` | 下采样块：RU×3 → 激活 → 步长卷积 |
| 134-153 | `DecoderBlock` | 上采样块：激活 → 转置卷积 → RU×3 |
| 156-205 | `OobleckEncoder` | 编码器主体 |
| 208-265 | `OobleckDecoder` | 解码器主体 |
| 268-329 | `YuE2VAEConfig` | 配置（带白名单） |
| 332-352 | `_dependency_interval` | ★ 静态分析：输出区间依赖哪些输入区间 |
| 355-371 | `_output_length` | ★ 静态分析：层堆叠后的输出长度 |
| 374-592 | `YuE2VAE` | 模型主体 + 分块解码 |
| 394-466 | `YuE2VAE.from_pretrained` | ★ 完全手写的加载器（不走 HF 默认实现） |
| 538-579 | `YuE2VAE.decode_tiled` | ★ 分块解码（本文重点） |

**读法建议**：如果你是第一次读，按 `配置 → 编码器 → 解码器 → decode_tiled` 的顺序读，
跳过 `from_pretrained`（它和模型结构无关，是工程纪律）。

---

## 3. 配置层：`YuE2VAEConfig` 的白名单哲学

```python
# modeling_vae.py:276-289
_hf_fields = frozenset({
    "model_type", "architectures", "auto_map", "transformers_version",
    "dtype", "torch_dtype", "return_dict", "output_hidden_states",
    "output_attentions", "use_cache", "tie_word_embeddings", "torchscript",
    "is_decoder", "is_encoder_decoder", "add_cross_attention",
    "bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id",
    "attn_implementation",
})

def to_dict(self):
    return {key: value for key, value in super().to_dict().items()
            if key in self._hf_fields or key in self._inference_fields}

_inference_fields = frozenset([
    'encoder_config', 'decoder_config', 'sample_rate', 'latent_dim',
    'downsampling_ratio', 'audio_channels', 'release_variant',
    'decode_core_frames', 'decode_halo_frames'])
```

### 3.1 为什么要有白名单

HF 的 `PretrainedConfig.to_dict()` 默认会把 `__init__` 收到的**所有** kwargs 都序列化出去。
如果没有白名单，`config.json` 会变成"我这次调用时碰巧传了什么"的快照——极不可复现。

这里的做法是：

- **`_hf_fields`**：HF 生态约定的字段（`architectures`、`auto_map` 等），保证 `trust_remote_code` 能加载；
- **`_inference_fields`**：本项目自己定义的推理字段。

`to_dict()` 只输出这两组的并集。**结果是：`config.json` 是一份协议，不是日志。**

### 3.2 双层过滤

注意白名单是**两层**的：

```python
# modeling_vae.py:296  —— 顶层 kwargs 过滤
kwargs = {key: value for key, value in kwargs.items() if key in self._hf_fields}

# modeling_vae.py:310-316  —— 子配置字段过滤
encoder_fields = {"in_channels", "channels", "latent_dim", "c_mults", "strides",
                  "use_snake", "antialias_activation"}
decoder_fields = {"out_channels", "channels", "latent_dim", "c_mults", "strides",
                  "use_snake", "snake_type", "antialias_activation",
                  "use_nearest_upsample", "use_filter", "final_tanh"}
self.encoder_config = {k: v for k, v in self.encoder_config.items() if k in encoder_fields}
```

所以 `encoder_config` 里传一个 `foo=1` 会被静默丢弃，**不会报错**。
这是"宽容读取"的设计，但也意味着**打错字段名不会有任何提示**——排查时要注意这一点。

### 3.3 ★ 三个"看起来像笔误"的数字

```python
# modeling_vae.py:303-309
self.encoder_config = encoder_config or dict(
    in_channels=2, channels=64, c_mults=[1, 2, 4, 8, 16, 32],
    strides=[2, 2, 4, 4, 5, 6], latent_dim=128, use_snake=True)
self.decoder_config = decoder_config or dict(
    out_channels=2, channels=64, c_mults=[1, 2, 4, 8, 16, 32],
    strides=[2, 2, 4, 4, 5, 6], latent_dim=64, use_snake=True,
    snake_type="vanilla", use_filter=False, final_tanh=False)
```

初看会疑惑：编码器 `latent_dim=128`，解码器 `latent_dim=64`，顶层 `latent_dim=64`，
三个数字不一致。解释如下：

```
编码器最后一层输出 128 通道：
    ┌─────────────┬─────────────┐
    │  mean (64)  │  scale (64) │     ← modeling_vae.py:508  pre.chunk(2, dim=1)
    └─────────────┴─────────────┘
         ↓               ↓
       编码器的 latent_dim 是 2× 最终 latent 维度（后验是高斯的，要同时存均值和标准差）
```

即：**编码器的 `latent_dim` = 后验参数的总通道数 = 2 × 真正的 latent 维度**。
而解码器的 `latent_dim` = 真正的 latent 维度 = 顶层 `latent_dim` = 64。

`modeling_vae.py:328-329` 强制校验了后者：

```python
if self.decoder_config["latent_dim"] != self.latent_dim:
    raise ValueError("Decoder input channels do not match latent_dim")
```

> ⚠️ **但没有校验编码器**。代码不检查
> `prod(encoder.strides) == downsampling_ratio`，也不检查
> `encoder.latent_dim == 2 * latent_dim`。如果有人手改 `encoder_config`，
> 会在 `encode` 的 `chunk(2, dim=1)` 处炸掉（形状不匹配），而不是在配置阶段。
> 这是本文件里的一处**校验不对称**，记住它能省下半小时的调试。

### 3.4 其他两个默认值

```python
# modeling_vae.py:293
release_variant="standard",   # "standard" 用于试听，"legacy" 用于论文指标基线
# modeling_vae.py:322-323
self.decode_core_frames = int(decode_core_frames)   # 1024
self.decode_halo_frames = int(decode_halo_frames)   # 16
```

`decode_core_frames` / `decode_halo_frames` 是分块解码的参数（§9）。
`pipeline.py:148` 会在内存预算 ≤ 12 GiB 时把 core 改成 512。

---

## 4. ★ 编码器：Oobleck 的形状推导

### 4.1 `c_mults` 的改写

```python
# modeling_vae.py:171-172
c_mults = [1] + list(c_mults)     # [1,2,4,8,16,32] → [1,1,2,4,8,16,32]
self.depth = len(c_mults)          # 7
```

**注意这一步改写了 `c_mults` 本身**（不是副本）。所以 `modeling_vae.py:315-316` 做字段过滤时，
`self.encoder_config["c_mults"]` 仍然是原始的 `[1,2,4,8,16,32]`（config 是独立对象），
但 `OobleckEncoder` 内部看到的是 `[1,1,2,4,8,16,32]`。

新增的那个前导 `1` 对应"第一层卷积"（`modeling_vae.py:174-180`），
它把输入通道 `in_channels=2` 抬到 `1 × channels = 64`。

### 4.2 逐层形状表

设 `channels = 64`，输入音频 `[B, 2, S]`：

| # | 层 | 输入通道 | 输出通道 | 时间长度 | stride |
|---|---|---|---|---|---|
| 0 | `WNConv1d(k=7, pad=3)` | 2 | 64 | S | 1 |
| 1 | EncoderBlock | 64 | 64 | ⌊S/2⌋ | 2 |
| 2 | EncoderBlock | 64 | 128 | ⌊S/4⌋ | 2 |
| 3 | EncoderBlock | 128 | 256 | ⌊S/16⌋ | 4 |
| 4 | EncoderBlock | 256 | 512 | ⌊S/64⌋ | 4 |
| 5 | EncoderBlock | 512 | 1024 | ⌊S/320⌋ | 5 |
| 6 | EncoderBlock | 1024 | 2048 | ⌊S/1920⌋ | 6 |
| 7 | 激活 + `WNConv1d(k=3, pad=1)` | 2048 | **128** | ⌊S/1920⌋ | 1 |

总压缩比：`2×2×4×4×5×6 = 1920` ✓ 与 `downsampling_ratio` 一致。

`T' = ⌊S/1920⌋` 就是 latent 帧数（`Conv1d` 的长度公式是**向下取整**）。
实测：`S=1920 → T'=1`，`S=3840 → T'=2`，`S=19200 → T'=10` ✓

所以**一帧 = 48000/1920 = 25 Hz = 40 ms**。

### 4.3 EncoderBlock 的顺序很关键

```python
# modeling_vae.py:116-128
self.layers = nn.Sequential(
    ResidualUnit(in_channels, in_channels, 1, act_type),
    ResidualUnit(in_channels, in_channels, 3, act_type),
    ResidualUnit(in_channels, in_channels, 9, act_type),
    get_activation(act_type, channels=in_channels),
    WNConv1d(in_channels=in_channels, out_channels=out_channels,
             kernel_size=2*stride, stride=stride, padding=math.ceil(stride/2)),
)
```

**下采样放在最后**，而且用的是 `kernel_size = 2*stride` 的卷积（不是 stride-1 卷积 + 池化）。
这是 "HiFi-GAN / Oobleck" 系解码器的经典做法：用一个大步长卷积同时完成降采样和通道混合。

> **顺带一提 `padding=math.ceil(stride/2)`**：`stride=2 → padding=1`，
> `stride=4 → padding=2`，`stride=5 → padding=3`，`stride=6 → padding=3`。
> 配合 `kernel=2*stride`，输出长度是 `ceil(L/stride)` 向上取整的行为，
> 与 `_output_length` 里 `Conv1d` 的公式一致。

### 4.4 ★ ResidualUnit 的 padding 是"same"而不是 PyTorch 默认的"valid"

```python
# modeling_vae.py:86
padding = (dilation * (7 - 1)) // 2     # = 3 * dilation
```

PyTorch 的 `Conv1d` 默认 `padding=0`（valid）。这里手动给了 `3*dilation`，
使得**输出长度 == 输入长度**（因为 `L_out = L + 2*3d - d*(7-1) - 1 + 1 = L`）。

这个 `same` 性质非常重要，它让 `_dependency_interval`（§8）能干净地反推依赖区间：
一个空洞卷积块作用在 latent 帧轴上，**不改变帧数**。

### 4.5 残差块里的隐藏约束

```python
# modeling_vae.py:104-110
def forward(self, x):
    residual = x
    if self.training:
        x = checkpoint(self.layers, x)
    else:
        x = self.layers(x)
    return x + residual
```

签名是 `ResidualUnit(in_channels, out_channels, ...)`，但残差加法要求 `x` 的形状能对上。
**实际上所有调用点的 `in_channels == out_channels`**：

- `EncoderBlock`：`ResidualUnit(in_channels, in_channels, ...)`
- `DecoderBlock`：`ResidualUnit(out_channels, out_channels, ...)`

所以那个 `in_channels` 参数是"接口噪音"。如果你哪天想改成一个 `in≠out` 的残差块，
会得到一个 shape mismatch 的广播错误——**这是好事**，比静默出错强。

### 4.6 训练时的梯度检查点

```python
# modeling_vae.py:20-23
def checkpoint(function, *args, **kwargs):
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
    kwargs.setdefault("use_reentrant", False)
    return torch_checkpoint(function, *args, **kwargs)
```

`use_reentrant=False` 是新版（非重入）实现：它对带 `None` 参数的模块更友好，
且不会要求输入有 `requires_grad`。

> **推理时这段是死代码**：`YuE2VAE.__init__` 里 `self.eval()`（`modeling_vae.py:392`），
> 而 `ResidualUnit.forward` 用 `self.training` 分支。推理永远走 `self.layers(x)` 直连。
> 保留它是为了这个文件能独立用于微调。

---

## 5. ★ 解码器：Oobleck 的形状推导与"少 64 个采样点"

### 5.1 逐层形状表

输入 latent `[B, 64, T]`：

| # | 层 | 输入通道 | 输出通道 | 时间长度 | upsample |
|---|---|---|---|---|---|
| 0 | `WNConv1d(k=7, pad=3)` | 64 | 2048 | T | ×1 |
| 1 | DecoderBlock (stride 6) | 2048 | 1024 | 6T | ×6 |
| 2 | DecoderBlock (stride 5) | 1024 | 512 | 30T − 1 | ×5 − 1 |
| 3 | DecoderBlock (stride 4) | 512 | 256 | 120T − 4 | ×4 |
| 4 | DecoderBlock (stride 4) | 256 | 128 | 480T − 16 | ×4 |
| 5 | DecoderBlock (stride 2) | 128 | 64 | 960T − 32 | ×2 |
| 6 | DecoderBlock (stride 2) | 64 | 64 | 1920T − 64 | ×2 |
| 7 | 激活 + `WNConv1d(k=7, pad=3, bias=False)` | 64 | **2** | 1920T − 64 | ×1 |
| 8 | `nn.Identity()`（`final_tanh=False`） | 2 | 2 | 1920T − 64 | — |

总上采样：6×5×4×4×2×2 = 1920 ✓（时间长度少了 64，原因见 §5.2）

### 5.2 ★ 为什么是 `1920T − 64`

朴素直觉是"上采样 1920 倍 → 输出 `1920T` 个采样点"。但实测：

```
T=1     → 1856      (1920×1 − 64 ✓)
T=2     → 3776      (1920×2 − 64 ✓)
T=3     → 5696      ✓
T=4     → 7616      ✓
T=1024  → 1966016   (1920×1024 − 64 ✓)
```

**规律：`输出长度 = 1920T − 64`。** 而且缺的 64 **与 T 无关**（是个常数）。

#### 逐层递推（实测）

用 `_output_length`（`modeling_vae.py:355-371`）对真实 decoder 逐层追踪，`T = 100`：

```
layers[0]  Conv1d(k=7,pad=3)    L  100    ->    100
layers[1]  DecoderBlock (s=6)   L  100    ->    600      (×6)
layers[2]  DecoderBlock (s=5)   L  600    ->   2999      (×5 − 1)  ← 缺口在这里
layers[3]  DecoderBlock (s=4)   L  2999   ->  11996      (×4)
layers[4]  DecoderBlock (s=4)   L 11996   ->  47984      (×4)
layers[5]  DecoderBlock (s=2)   L 47984   ->  95968      (×2)
layers[6]  DecoderBlock (s=2)   L 95968   -> 191936      (×2)
layers[7]  SnakeBeta            L 191936  -> 191936
layers[8]  Conv1d(k=7,pad=3)    L 191936  -> 191936
layers[9]  Identity             L 191936  -> 191936
final L = 191936 = 1920×100 − 64 ✓
```

#### 缺口的确切来源

看 DecoderBlock 的转置卷积：

```python
# modeling_vae.py:137-143
upsample_layer = WNConvTranspose1d(
    in_channels=in_channels, out_channels=out_channels,
    kernel_size=2*stride, stride=stride, padding=math.ceil(stride/2),
)
```

`ConvTranspose1d` 的输出长度公式：

```
L_out = (L_in − 1)·s − 2p + d(k−1) + op + 1
```

这里 `d=1`（无空洞）、`op=0`（默认）、`k = 2s`、`p = ceil(s/2)`，代入化简：

```
L_out = (L−1)s − 2·ceil(s/2) + (2s−1) + 1
      = L·s + s − 2·ceil(s/2)
```

逐个 stride 代入：

| s | p = ⌈s/2⌉ | L_out | 备注 |
|---|---|---|---|
| 2 | 1 | `2L + 2 − 2` = **2L** | 严格 ×2 |
| 4 | 2 | `4L + 4 − 4` = **4L** | 严格 ×4 |
| 5 | 3 | `5L + 5 − 6` = **5L − 1** | ★ **每个 5 倍层少 1** |
| 6 | 3 | `6L + 6 − 6` = **6L** | 严格 ×6 |

**`s=5` 是唯一的"奇数"倍层**：`ceil(5/2) = 3`（而不是 2.5），多出来的那半个采样点
就变成了**每层少 1 个采样点**的恒定缺口。

把这个缺口代回整条链：

```
T
  → ×6            = 6T
  → ×5 − 1        = 30T − 1
  → ×4            = 120T − 4
  → ×4            = 480T − 16
  → ×2            = 960T − 32
  → ×2            = 1920T − 64
```

**缺口的 1 被下游的 4×4×2×2 = 64 放大了 64 倍。**

> **这就是"少 64"的完整来历**：一个来自 `stride=5` 与 `ceil(stride/2)` padding 的
> 半点不匹配，在网络里被后续 4 层放大成常数 64。
> 它是**架构决定的常量**，不是配置项，也不是 bug。
> `decode.md` §3 从流水线角度展开过这个 64 对音频时长的影响。

> **对下游的影响**：`pipeline.py:352` 最后做 `audio[0].float().clamp(-1, 1)`，
> 音频总长度 = `1920T − 64` 个采样点。
> `pipeline.py:396` 算时长 `len(audio)/48000`，所以会略小于 `T/25` 秒。

### 5.3 DecoderBlock 的顺序和 EncoderBlock 相反

```python
# modeling_vae.py:144-150
self.layers = nn.Sequential(
    get_activation(act_type, channels=in_channels),
    upsample_layer,                                    # ← 先上采样
    ResidualUnit(out_channels, out_channels, 1, act_type),
    ResidualUnit(out_channels, out_channels, 3, act_type),
    ResidualUnit(out_channels, out_channels, 9, act_type),
)
```

编码器是 `RU×3 → 激活 → 下采样`，解码器是 `激活 → 上采样 → RU×3`。
**注意最后一个残差块用的是 `out_channels`**，因为上采样已经改变了通道数。

### 5.4 `final_tanh=False` 的后果

```python
# modeling_vae.py:259
nn.Tanh() if final_tanh else nn.Identity(),
```

`decoder_config` 里明确 `final_tanh=False`（`modeling_vae.py:309`）。
所以**解码器的原始输出无界**，可以超出 [-1, 1]。

这解释了：
- `modeling_vae.py:522` 的 docstring 写 `"Full waveform, FP32 [B,2,1920*T-64], without clipping"`
- `pipeline.py:352` 的 `clamp(-1, 1)` 是在**解码之后**由 pipeline 做的
- `modeling_vae.py:252-257` 的 `WNConv1d(..., bias=False)` —— 最后一层无偏置，配合无 tanh

> **教学要点**：在音频模型里，`final_tanh` 和 `clamp` 不是一回事。
> `tanh` 是**可微的、单调的**软压缩，会改变信号分布；`clamp` 是**硬截断**，
> 会把超出范围的值压平产生失真。本仓库选择 `tanh=False` + pipeline 端 `clamp`，
> 意味着模型输出的是一个"未归一化的浮点信号"，由调用方决定怎么归一化。

---

## 6. SnakeBeta：为什么必须是周期激活

### 6.1 公式

```python
# modeling_vae.py:34-37
def snake_beta(x, alpha, beta):
    return x + (1.0 / (beta + 0.000000001)) * torch.pow(torch.sin(x * alpha), 2)
```

写成数学式：

```
snake_β(x) = x + (1/β)·sin²(α·x)
```

对照原版 Snake（Ziyin et al. 2021, "A Periodic Activation Function for Accurate Neural Implicit Function Representation"）：

```
snake(x) = x + (1/α)·sin²(α·x)
```

**SnakeBeta 的区别**：分母用独立的 `β`，而不是 `α`。这样 `α` 和 `β` 可以解耦地调节
"周期频率"和"幅度增益"，互不干扰。

### 6.2 为什么音频模型需要周期激活

普通激活（ReLU / ELU / GELU）都是**单调**的。ReLU 还有一个更致命的问题：
**它对正半轴是恒等映射**，导致深层网络里梯度分布严重偏斜。

Snake 的设计意图：让网络能表示**周期性的、先验平滑的信号**。

- 音频波形本质上准周期（一基频 + 谐波）；
- `sin²(αx)` 是**周期为 π/α** 的偶函数，天然平滑；
- `x +` 保证整体单调递增 → 不会像纯 sin 那样破坏输入的直流分量；
- 在 `sin(αx) = 0` 处（x = kπ/α），`snake_β(x) = x` → **激活函数在周期零点处是恒等映射**。

### 6.3 对数空间参数化

```python
# modeling_vae.py:51-56
if self.alpha_logscale:
    self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
    self.beta  = nn.Parameter(torch.zeros(in_features) * alpha)
else:
    self.alpha = nn.Parameter(torch.ones(in_features) * alpha)
    self.beta  = nn.Parameter(torch.ones(in_features) * alpha)
```

存的是 `log(α)` 和 `log(β)`，前向时 `exp`：

```python
# modeling_vae.py:61-67
def forward(self, x):
    alpha = self.alpha.unsqueeze(0).unsqueeze(-1)   # [1, C, 1] 广播
    beta  = self.beta.unsqueeze(0).unsqueeze(-1)
    if self.alpha_logscale:
        alpha = torch.exp(alpha)
        beta  = torch.exp(beta)
    return snake_beta(x, alpha, beta)
```

**为什么重要**：保证 `α > 0`、`β > 0` 恒成立。
- `α > 0` → 周期 `π/α` 有意义（不��负周期）；
- `β > 0` → `1/β` 的增益不会爆炸或反号。

> **初始化细节**：`torch.zeros(in_features) * alpha` → 全 0。
> 经 `exp` 后 `α = β = 1`，所以**初始状态是 `snake(x) = x + sin²(x)`**。
> 实测：
> ```
> snake(0.0) = 0.0        （sin(0)=0，恒等）
> snake(0.5) = 0.7298    （0.5 + sin²(0.5) = 0.5 + 0.2298）
> snake(1.0) = 1.7081    （1.0 + sin²(1.0) = 1.0 + 0.7081）
> ```
> 注意 `beta` 和 `alpha` 都可训练（`alpha_trainable=True`，`modeling_vae.py:57-58`），
> 但它们**是逐通道的**（`in_features` 维），也就是每个通道可以有自己的周期频率。

### 6.4 `no_div_by_zero` 的实际作用

```python
# modeling_vae.py:59
self.no_div_by_zero = 0.000000001
```

这个常量定义了，但 `forward` 里**没有用它**——`snake_beta` 函数里写死了 `0.000000001`。
因为 `alpha_logscale=True` 时 `β = exp(log β) > 0` 严格成立，分母不可能为零。
这是从上游 stable-audio-tools 抄来时保留的死代码，无害。

### 6.5 激活工厂

```python
# modeling_vae.py:70-79
def get_activation(activation, channels=None):
    if activation == "elu":  return nn.ELU()
    if activation == "snake": return SnakeBeta(channels)
    if activation == "none": return nn.Identity()
    raise ValueError(f"Unknown activation {activation}")
```

发布的模型用 `use_snake=True` → `act_type = "snake"`（`modeling_vae.py:181`）。
`"none"` 分支存在的意义是：释放权重导出时，某些消融版本会关掉激活。

> ⚠️ **注意 `SnakeBeta(channels)` 的 `channels` 参数**：
> 编码器里所有激活都传 `channels=out_channels` 或 `in_channels`，
> 意味着**每个通道一个 α/β 参数**。
> `SnakeBeta` 里的 `self.in_features` 从没被用于校验输入形状——
> 如果通道数传错，`unsqueeze` 后的广播会直接报错（`[1,C,1]` vs `[B,C',T]`）。
> 这是好事：失败得很早。

---

## 7. weight_norm：为什么这个老古董还在

```python
# modeling_vae.py:16
from torch.nn.utils import weight_norm

# modeling_vae.py:26-31
def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))

def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))
```

### 7.1 weight_norm 做了什么

把权重 `W` 重参数化为：

```
W = g · (v / ‖v‖)
```

其中 `g` 是逐输出的标量（形状 `[out_channels]`），`v` 是原始权重。
前向时用的是 `W`，反向时梯度分别流向 `g` 和 `v`。

好处：**约束了权重的范数**，在卷积网络里训练更稳。

### 7.2 ★ 为什么用旧 API 而不是新的

PyTorch 现在推荐 `torch.nn.utils.parametrize` 风格的：

```python
torch.nn.utils.weight_norm  →  弃用警告，但仍可用
torch.nn.utils.parametrizations.weight_norm  → 新 API
```

**两者的 state_dict key 不同**：

| API | state_dict key |
|---|---|
| `torch.nn.utils.weight_norm`（旧） | `weight_g`, `weight_v` |
| `torch.nn.utils.parametrizations.weight_norm`（新） | `parametrizations.weight.original0`, `original1` |

本文件用旧 API（`modeling_vae.py:16`）是因为**发布的 checkpoint 就是用旧 API 存的**。
换成新 API 会导致 `load_state_dict` 直接报 missing/unexpected keys。

> **这就是 `modeling_vae.py:455-458` 那个严格比对的价值所在**：
> ```python
> expected = set(model.state_dict())
> if set(state) != expected:
>     raise ValueError(f"VAE tensor mismatch: missing={...}, unexpected={...}")
> ```
> 它把"权重没对上"这种最隐蔽的 bug（静默随机初始化）在加载时就变成硬错误。
> 用新 API 的话，这个错误会立刻暴露——这是本文件坚持旧 API 的直接代价。

启动时你会看到这条警告：

```
FutureWarning: `torch.nn.utils.weight_norm` is deprecated in favor of
`torch.nn.utils.parametrizations.weight_norm`.
```

**这是预期的，不是错误。**

---

## 8. ★ 两个"审计过的几何函数"：`_dependency_interval` / `_output_length`

这两个函数是本文件里最容易被低估的部分。它们的共同特征是：

> **它们不调用模型，只根据模块的类型和超参数做静态推导。**
> 遇到没有审计过的模块类型，直接 `raise TypeError`。

```python
# modeling_vae.py:352
raise TypeError(f"No audited support rule for {type(module).__name__}")
# modeling_vae.py:371
raise TypeError(f"No audited length rule for {type(module).__name__}")
```

这个 `raise` 是**刻意的**：如果有人往解码器里塞了一个新的模块类型，
分块解码会立刻报错，而不是给出一个"看起来能跑但边界算错了"的结果。

### 8.1 `_output_length`：输出有多长

```python
# modeling_vae.py:355-371
def _output_length(module, length):
    if isinstance(module, (nn.Sequential, OobleckDecoder, DecoderBlock)):
        layers = module if isinstance(module, nn.Sequential) else module.layers
        for child in layers:
            length = _output_length(child, length)
        return length
    if isinstance(module, nn.ConvTranspose1d):
        return ((length - 1) * module.stride[0] - 2 * module.padding[0]
                + module.dilation[0] * (module.kernel_size[0] - 1)
                + module.output_padding[0] + 1)
    if isinstance(module, nn.Conv1d):
        return ((length + 2 * module.padding[0]
                 - module.dilation[0] * (module.kernel_size[0] - 1) - 1)
                // module.stride[0] + 1)
    if isinstance(module, (ResidualUnit, SnakeBeta, nn.ELU, nn.Identity, nn.Tanh)):
        return length
    raise TypeError(...)
```

**它是一份 PyTorch 卷积长度公式的独立重写。**
不是 `import` PyTorch 的内部函数，而是自己写一遍——这样公式就在你的代码里，
可读、可审计、可测试。

对照点：
- `Conv1d` 的 `// stride` 是**向下取整**（PyTorch 的 Conv1d 就是 floor）；
- `ConvTranspose1d` 的公式与 PyTorch 完全一致（含 `output_padding`）；
- 激活层不改变长度。

### 8.2 `_dependency_interval`：输出依赖哪些输入

这是**分块解码的核心数学**。它回答的问题：

> "要正确算出输出区间 `[low, high]`，输入需要哪些位置？"

```python
# modeling_vae.py:332-352
def _dependency_interval(module, low, high):
    """Inclusive input support of an output interval; no waveform blending."""
    if isinstance(module, (nn.Sequential, OobleckDecoder, DecoderBlock)):
        layers = module if isinstance(module, nn.Sequential) else module.layers
        for child in reversed(list(layers)):     # ← 倒序！
            low, high = _dependency_interval(child, low, high)
        return low, high
    if isinstance(module, ResidualUnit):
        a, b = _dependency_interval(module.layers, low, high)
        return min(a, low), max(b, high)         # ← 残差：区间取并
    if isinstance(module, nn.ConvTranspose1d):
        s, p, d, k = (module.stride[0], module.padding[0],
                      module.dilation[0], module.kernel_size[0])
        return -(-(low + p - d * (k - 1)) // s), (high + p) // s
    if isinstance(module, nn.Conv1d):
        s, p, d, k = (module.stride[0], module.padding[0],
                      module.dilation[0], module.kernel_size[0])
        return low * s - p, high * s - p + d * (k - 1)
    if isinstance(module, (SnakeBeta, nn.ELU, nn.Identity, nn.Tanh)):
        return low, high
    raise TypeError(...)
```

#### 为什么是倒序遍历

`nn.Sequential` 是"从输入到输出"顺序执行的。要反推依赖，必须**从输出往输入走**。
所以 `reversed(list(layers))` 是必需的。

#### 两条卷积规则是怎么推出来的

**`Conv1d`（下采样）**：输出位置 `j` 依赖输入位置 `j·s − p + d·m`（`m ∈ [0, k−1]`）。
所以输出区间 `[low, high]` 对应的输入区间是：

```
[low·s − p,  high·s − p + d·(k−1)]
```

**`ConvTranspose1d`（上采样）**：反过来。输出位置 `j` 由输入位置 `i` 贡献，
`j = i·s − p + d·m` → `i = (j + p − d·m)/s`。要找到所有能贡献的 `i`：

```
最小 i（j=low, m=k−1）：  ceil((low + p − d·(k−1)) / s)
最大 i（j=high, m=0）：   floor((high + p) / s)
```

代码里的 `-(-(low + p - d * (k - 1)) // s)` 就是 Python 的**向上取整除法**
（`ceil(a/b) = -(-a // b)`），`(high + p) // s` 是向下取整。

#### 残差为什么要取并

`ResidualUnit` 的输出 = `f(x) + x`。所以输出区间 `[low, high]` 依赖
**两条路径的并集**：经过 `f` 的依赖区间，和直接来自残差路的 `[low, high]`。
所以 `min(a, low), max(b, high)`。

### 8.3 实测：这个 VAE 的真实依赖区间

```python
low, high = _dependency_interval(m.decoder, 0, core_frames * 1920 - 1)
```

实测（`core_frames = 1024`）：

```
输入依赖区间 = [-12, 1035]
```

翻译过来：

- **左边需要 12 个 latent 帧的上下文**（`low = −12`）
- **右边需要 11 个 latent 帧的上下文**（`high = 1035 = 1024 + 11`）

对称性来自 `ResidualUnit` 的 `padding = 3*dilation`（§4.4）——空洞卷积是对称的。

再看 `required_halo`：

```python
# modeling_vae.py:532-536
def required_halo(self, core_frames=None):
    core_frames = self.config.decode_core_frames if core_frames is None else core_frames
    ratio = self.config.downsampling_ratio
    low, high = _dependency_interval(self.decoder, 0, core_frames * ratio - 1)
    return max(0, -low, high - core_frames + 1)
```

> **注意 `high - core_frames + 1` 里的 `core_frames` 是 latent 帧数，不是采样点数。**
> `_dependency_interval` 的结果也活在 **latent 帧轴**上（因为 decoder 的输入轴是 latent 帧）。
> 这就是为什么结果是 12 而不是 12×1920。

实测：

```
core_frames=1     → required_halo = 12
core_frames=16    → required_halo = 12
core_frames=512   → required_halo = 12
core_frames=1024  → required_halo = 12
core_frames=4096  → required_halo = 12
```

**halo 需求与 core 大小无关**——因为感受野是架构固定的。

而配置默认 `decode_halo_frames = 16`（`modeling_vae.py:323`），`pipeline.py:348` 也硬编码 `halo_frames=16`。
**16 > 12，留了 4 帧的余量。** 这不是浪费，是给未来改架构留的缓冲。

---

## 9. ★ `decode_tiled`：精确边界的分块解码

### 9.1 为什么必须分块

一首 3 分钟的歌 = 4500 帧 latent。解码器第一层就要把它抬到 2048 通道：

```
[1, 2048, 4500] × 4 bytes = 36.9 MB   （单层激活）
```

但这只是第一层。真正爆的是中间层：第 3 层之后通道数 × 时间长度都很大，
加上卷积的临时张量，整首歌一次性解码会吃掉好几 GiB。

分块解码的思路：把 latent 切成若干块，每块独立解码，只保留"核心"部分。

### 9.2 关键约束：halo 必须够

分块的核心难点：**块边界上的样本，其感受野跨越到了相邻块**。

如果直接切，边界会出现咔哒声（因为卷积看到的上下文不完整）。

解法：每块解码时多带一点上下文的"光环"（halo），算完之后**把 halo 裁掉**，只保留核心。

```
latent:   [......][====core====][......]
                      ↓
解码时:   [halo][====core====][halo]     ← 左右各带 halo_frames 帧
                      ↓
裁剪:     [====core====]                   ← 只留核心部分
```

### 9.3 逐行解读

```python
# modeling_vae.py:538-579
@torch.inference_mode()
def decode_tiled(self, latent, core_frames=None, halo_frames=None,
                 output_device="cpu",
                 on_progress: Callable[[int, int], None] | None = None):
    latent = self._latent(latent)
    core_frames = self.config.decode_core_frames if core_frames is None else core_frames
    halo_frames = self.config.decode_halo_frames if halo_frames is None else halo_frames
    if not isinstance(core_frames, int) or core_frames < 1:
        raise ValueError("core_frames must be a positive integer")
    required = self.required_halo(core_frames)          # ← 算出架构要求的最小 halo
    if not isinstance(halo_frames, int) or halo_frames < required:
        raise ValueError(f"halo_frames must be at least {required} for this decoder")
    frames = latent.shape[-1]
    ratio = self.config.downsampling_ratio
    total = self.natural_output_length(frames)          # ← 1920·frames − 64
    audio = torch.empty((latent.shape[0], self.config.audio_channels, total),
                        dtype=torch.float32, device=output_device)
    tiles = (frames + core_frames - 1) // core_frames
    for tile_index, start in enumerate(range(0, frames, core_frames)):
        end = min(frames, start + core_frames)
        left  = max(0, start - halo_frames)
        right = min(frames, end + halo_frames)
        tile = self.decode(latent[..., left:right])                       # ← 解码（含 halo）
        out_start, out_end = start * ratio, min(end * ratio, total)
        crop_start = (start - left) * ratio
        crop = tile[..., crop_start:crop_start + out_end - out_start]     # ← 裁掉 halo
        if crop.shape[-1] != out_end - out_start:
            raise RuntimeError("VAE tile did not cover its requested output core")
        audio[..., out_start:out_end].copy_(crop.to(output_device))       # ← 写进大 buffer
        del tile, crop
        if on_progress is not None:
            on_progress(tile_index + 1, tiles)
    return audio
```

#### 值得停下来看的四个细节

**① `total` 用 `natural_output_length`，不是 `frames * ratio`**

`total = 1920·frames − 64`。而 `out_end = min(end * ratio, total)`。
所以**最后一块**的 `out_end` 会被截到 `total`，比 `end*ratio` 少 64。
这保证了分块结果的总长度和整体解码**完全一致**（包括那个"少 64"）。

**② `crop_start = (start - left) * ratio`**

`(start − left)` 是"这一块左边带了几个 halo 帧"（首块是 0）。
乘以压缩比 = "tile 输出里要跳过多少个采样点才是核心的起点"。

**③ `crop` 的长度检查**

```python
if crop.shape[-1] != out_end - out_start:
    raise RuntimeError("VAE tile did not cover its requested output core")
```

这是一个**防御性断言**：确保 tile 解出来的样本足够覆盖核心。
如果 halo 不够、或者模型结构改了导致输出变短，这里会立刻炸，而不是静默产生短一截的音频。

**④ `del tile, crop`**

立刻释放这两块显存。下一轮 `self.decode` 时峰值才不会被上一轮残留拖高。

### 9.4 ★ 边界情形验算

**情形 A：中间一块（左有 halo、右有 halo）**

```
start=1024, end=2048, left=1008, right=2064
tile 帧数 = 2064 − 1008 = 1056
tile 输出长度 = 1056×1920 − 64 = 2027392 − 64 = 2027328
crop_start = (1024−1008)×1920 = 30720
核心长度 = (2048−1024)×1920 = 1966080
可用长度 = 2027328 − 30720 = 1996608  ≥ 1966080  ✓ （余 230528 个样本）
```

**情形 B：最后一块（右无 halo）**

```
start=4096, end=4500, left=4032, right=4500
tile 帧数 = 468
tile 输出长度 = 468×1920 − 64 = 898560 − 64 = 898496
crop_start = (4096−4032)×1920 = 122880
核心长度 = total − start×1920 = (4500×1920−64) − 7864320 = 8640000 − 64 − 7864320 = 775616
可用长度 = 898496 − 122880 = 775616   ✓  （**恰好相等**）
```

**这就是 `total = 1920·frames − 64` 这个常量的作用**：
最后一块的可用长度**正好**等于核心长度，一滴不剩。
如果 `total` 写成 `frames*ratio`，最后一块会多出 64 个样本无处安放。

### 9.5 ★ 实测：分块解码 == 整体解码

用随机初始化的权重（结构完全相同），对比 `decode` 和 `decode_tiled`：

```
full  = decode(z)                    → [1, 2, 191936]
tiled = decode_tiled(z, core=32)     → [1, 2, 191936]
max abs diff = 2.84e-07
torch.equal  = False
```

再看一个不整除的情况：

```
core_frames=37 (不整除 frames=100)
形状一致：[1, 2, 191936]
max abs diff = 3.59e-07
```

**结论：分块解码与整体解码在数值上等价到 FP32 舍入级别。**

这正好对应类文档字符串里的措辞（`modeling_vae.py:376-379`）：

> "The mathematical waveform is the full decoder's waveform;
>  convolution kernel choices may cause small FP32 rounding differences."

**为什么不是 bit-exact？** 因为 PyTorch 的卷积核会根据输入张量的长度选择不同的
分块/向量化策略，不同的累加顺序会产生 ~1e-7 的差异。
这不是数学误差，是浮点加法不满足结合律。

### 9.6 "no crossfade, no boundary smoothing"

docstring 明确写：

> "There is no crossfade or boundary smoothing, and no zero padding of final audio."

**为什么不需要 crossfade？** 因为 halo 已经保证了每个输出样本的**全部**感受野都在块内，
所以块的**核心部分**和整体解码**逐样本**等价（§9.5 实测）。
不需要任何混合——混合反而会引入误差。

**为什么不用零填充？** 零填充会在最后一块的末尾引入一段假的静音。
这里用 `right = min(frames, end + halo_frames)` 让最后一块**自然结束**，
然后 `total` 少 64 个采样点这个事实被如实保留。

---

## 10. `encode` / `decode`：契约与不变量

### 10.1 `encode`

```python
# modeling_vae.py:490-518
@torch.inference_mode()
def encode(self, audio, sample=False, generator=None, return_info=False):
    if self.decoder_only:
        raise RuntimeError("Encoder not loaded; reload with decoder_only=False")
    audio = torch.as_tensor(audio)
    if (audio.ndim != 3 or audio.shape[1] != self.config.audio_channels
            or audio.shape[-1] < self.config.downsampling_ratio):
        raise ValueError("Expected audio [B,2,S] with at least one latent frame")
    if not torch.isfinite(audio).all():
        raise ValueError("Audio contains non-finite values")
    device = next(self.encoder.parameters()).device
    pre = self.encoder(audio.to(device=device, dtype=torch.float32))
    mean, scale = pre.chunk(2, dim=1)
    stdev = torch.nn.functional.softplus(scale) + 1e-4
    if sample:
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=device, generator=generator)
        latent = noise * stdev + mean
    else:
        latent = mean
    if return_info:
        return latent, dict(mean=mean, scale=scale, stdev=stdev)
    return latent
```

**几个设计点**：

| 行为 | 说明 |
|---|---|
| `softplus(scale) + 1e-4` | 保证 `stdev > 0`，避免重参数化时方差退化 |
| 默认取 `mean` | **确定性**。VAE 编码默认不该有随机性，否则同一首歌两次编码结果不同 |
| `sample=True` 需要显式传 `generator` | 重参数化采样的可复现性交给调用者 |
| `audio_channels` 检查 | 立体声输入，`audio.shape[1] == 2` |

> **`stdev = softplus(scale) + 1e-4` 这个形式值得注意**。
> 标准的 VAE 用 `exp(0.5·logvar)` 或 `exp(logvar/2)`；这里用 `softplus`，
> 数值上更稳（`softplus` 对大负数不会下溢到 0），但也意味着
> **编码器的输出通道语义是"softplus 前的 scale"**，不是 log-variance。
> 这在实现上是个选择，在读 checkpoint 语义时要注意。

**注意 docstring 里的一句自我澄清**（`modeling_vae.py:496`）：

> "This audio VAE is not the unreleased semantic audio tokenizer semantic tokenizer."

（原文有重复词，是上游文档的笔误，保留原样。）
意思是：**这个 VAE 是声学（波形级）VAE，不是语义 tokenizer**。
语义 token 走的是另一条路（Stage 2 的 AR 生成）。

### 10.2 `decode`

```python
# modeling_vae.py:520-525
@torch.inference_mode()
def decode(self, latent):
    """Full waveform, FP32 [B,2,1920*T-64], without clipping."""
    latent = self._latent(latent)
    with torch.autocast(device_type=self.decoder_device.type, enabled=False):
        return self.decoder(latent.to(device=self.decoder_device, dtype=torch.float32))
```

#### ★ `autocast(enabled=False)` 的用意

这一行是**防御外层 autocast 污染**。

如果调用方在一个 `with torch.autocast("cuda", dtype=torch.bfloat16):` 上下文里
调用 `decode()`，PyTorch 会自动把卷积降成 BF16 计算。
这里显式关闭 autocast，保证 **VAE 永远以 FP32 计算**。

**为什么必须这样**：VAE 是整条流水线的最后一步，它的输出直接是波形。
BF16 只有 8 位尾数，动态范围也小得多——用于图像可以接受，用于波形会明显劣化。
而且 `pipeline.py:142-144` 已经全局关闭了 TF32 和降精度 matmul，
这里再加一道，是**纵深防御**。

#### `_latent` 的四道检查

```python
# modeling_vae.py:479-488
def _latent(self, latent):
    latent = torch.as_tensor(latent)
    if (latent.ndim != 3 or latent.shape[1] != self.config.latent_dim
            or latent.shape[0] < 1 or latent.shape[-1] < 1):
        raise ValueError(f"Expected nonempty [B,{self.config.latent_dim},T] latents")
    if not torch.isfinite(latent).all():
        raise ValueError("VAE latents contain non-finite values")
    if next(self.decoder.parameters()).dtype != torch.float32:
        raise ValueError("VAE decoder weights must remain FP32")
    return latent
```

第三条检查是**运行时**的 dtype 断言。
配合 `from_pretrained` 里的 FP32 强制（§11），形成闭环：
**加载时保证是 FP32，解码前再确认一次是 FP32。**

> 为什么需要第二次确认？因为用户完全可能自己 `model.to(torch.bfloat16)`。
> 这时候 VAE 会静默产出劣质波形，甚至 `inf`。这个检查把它变成一个明确的错误。

### 10.3 `forward` 与 `decode_audio`

```python
# modeling_vae.py:581-585
def decode_audio(self, latent, chunked=True, **kwargs):
    return self.decode_tiled(latent, **kwargs) if chunked else self.decode(latent)

def forward(self, audio, sample=False, generator=None):
    return self.decode(self.encode(audio, sample=sample, generator=generator))
```

`forward` = encode + decode = **重建**。这是 VAE 的标准用法：
用 VAE 编码真实音频再解码，应该得到接近原音频的重建。

`decode_audio` 是给用户的便捷入口，`chunked=True` 默认分块（因为不分块容易 OOM）。

---

## 11. `from_pretrained`：为什么这个 VAE 要自己写一遍

`PreTrainedModel` 自带 `from_pretrained`，这里**完全重写了**（`modeling_vae.py:394-466`）。
不是因为 HF 的实现不能用，而是因为这个 VAE 有四条特殊要求，HF 默认实现都不满足。

### 11.1 需求 ①：只加载解码器

```python
# modeling_vae.py:439-446
model = cls(config, decoder_only=decoder_only)
index = path / "model.safetensors.index.json"
if index.exists():
    mapping = json.loads(index.read_text())["weight_map"]
    files = sorted({name for key, name in mapping.items()
                    if not decoder_only or key.startswith("decoder.")})
else:
    files = ["model.safetensors"]
```

实测参数量：

```
encoder: 66.24M
decoder: 66.37M   （占 50.1%）
```

`decoder_only=True` 时：
- 不构造编码器（省一半参数的主存）
- 不把编码器张量读进 RAM（省一半的加载时间和峰值内存）

**为什么需要？** 因为流水线的最后一步只需要解码器：
`pipeline.py:331-332` 明确用 `decoder_only=True` 加载。

### 11.2 需求 ②：强制 FP32

```python
# modeling_vae.py:406-408
requested_dtype = dtype if dtype is not None else torch_dtype
if requested_dtype not in (None, "auto", "float32", torch.float32):
    raise ValueError("The validated VAE requires FP32; quantize the LM separately")
```

以及加载后的二次检查：

```python
# modeling_vae.py:459-461
if any(value.dtype != torch.float32 for value in state.values()):
    raise ValueError("VAE export contains tensors that are not FP32")
model.load_state_dict(state, strict=True)
```

> **注意错误信息的措辞**："quantize the LM separately"。
> 这是在说：LM（`YuE2-3B`）可以用 FP8 量化省显存，但 **VAE 不行**。
> 见 `pipeline.py:219-221`——FP8 只在 AR 阶段启用，NAR 阶段会 `restore_ar` 恢复。

### 11.3 需求 ③：严格的 key 集合比对

```python
# modeling_vae.py:447-458
state = {}
for name in files:
    with safe_open(path / name, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not decoder_only or key.startswith("decoder."):
                if key in state:
                    raise ValueError(f"Duplicate VAE tensor: {key}")
                state[key] = handle.get_tensor(key)
expected = set(model.state_dict())
if set(state) != expected:
    raise ValueError(f"VAE tensor mismatch: missing={sorted(expected-set(state))}, "
                     f"unexpected={sorted(set(state)-expected)}")
```

三重防护：

| 检查 | 防的是什么 |
|---|---|
| `key in state` → 报错 | 多个 safetensors 文件里有重复 key（覆盖导致权重错乱） |
| `set(state) != expected` → 报错 | 缺 key（会静默随机初始化）或多 key（架构变了） |
| `strict=True` | 形状不匹配 |

**这是 §7 那个"用旧 weight_norm API"的直接理由**：
如果权重 key 对不上，必须**立刻**炸出来，而不是让模型带着随机初始化的层去解码音频
（那样会得到"有声音但是垃圾"的结果，极难排查）。

### 11.4 需求 ④：safetensors + 单设备

```python
# modeling_vae.py:409-418
device_map = kwargs.pop("device_map", None)
if device_map is not None:
    if device_map == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif isinstance(device_map, str):
        device = device_map
    elif isinstance(device_map, dict) and set(device_map) == {""}:
        device = device_map[""]
    else:
        raise ValueError("Use decoder_only=True and a single device for the VAE")
```

**只允许单设备**。因为 `decode_tiled` 会在设备之间搬数据
（`latent` → decoder device，`crop` → `output_device`），
多设备分片会让"哪个张量在哪个设备"变得难以推理。

```python
# modeling_vae.py:468-473
def save_pretrained(self, save_directory, *args, **kwargs):
    if self.decoder_only:
        raise ValueError("Reload decoder_only=False to save a complete VAE repository")
    if kwargs.get("safe_serialization", True) is False:
        raise ValueError("YuE2 VAE release exports require safetensors")
    return super().save_pretrained(save_directory, *args, **kwargs)
```

`save_pretrained` 也被重写：**拒绝保存不完整的 VAE**（decoder_only 的模型）
**拒绝保存 pickle 格式**。

### 11.5 其他细节

```python
# modeling_vae.py:419-425
for name in ("trust_remote_code", "low_cpu_mem_usage", "_from_auto",
             "_from_pipeline", "_commit_hash", "adapter_kwargs",
             "_fast_init", "weights_only", "use_safetensors"):
    kwargs.pop(name, None)
output_loading_info = kwargs.pop("output_loading_info", False)
if kwargs or model_args:
    raise TypeError(f"Unsupported VAE loading options: {sorted(kwargs)}")
```

**它把 HF 的标准 kwargs 全部吞掉，然后检查剩余的 kwargs 必须为空。**
这意味着"我用 `YuE2VAE.from_pretrained(path, some_option=True)`"会明确报错，
而不是被静默忽略。

`trust_remote_code` 被 pop 掉是因为 VAE 不需要远程代码——
它只是个普通的 `nn.Module`，**不需要 `trust_remote_code=True`**。
（对比 `modeling_yue2.py`——那个模型确实需要，因为它的架构是通过 `auto_map` 指向本文件的。）

---

## 12. 内存与确定性纪律

把整个文件里散落的"纪律"汇总一下：

| 纪律 | 位置 | 说明 |
|---|---|---|
| FP32 only | `:406-408`, `:459-460`, `:486-487` | 三道关卡：加载参数、导出检查、解码前检查 |
| 关闭 autocast | `:524` | 防止外层上下文把 VAE 降精度 |
| 输出到 CPU | `:562` | `decode_tiled` 默认 `output_device="cpu"`，整首歌不会堆在显存 |
| 预分配 buffer | `:562-563` | `torch.empty` 一次性分配，避免反复 realloc |
| 及时释放 | `:576` | `del tile, crop` |
| 禁用 TF32 | `pipeline.py:142-144` | 全局关闭 matmul/cudnn 的 TF32 |
| 固定确定性 | `pipeline.py:139-140` | `cudnn.benchmark=False`, `cudnn.deterministic=True` |
| 无 CUDA 扩展 | `modeling_vae.py:1-6` | "Portable FP32"——纯 PyTorch，任何平台可跑 |

`decode_tiled` 的 docstring 里还有一句关于进度回调的说明（`:547-549`）：

> "``on_progress(completed, total)`` runs after each existing crop copy;
>  no extra synchronization is added."

意思是：回调在**拷贝已经排队**之后立刻触发，**不强制同步 GPU**。
所以回调里读到的"已完成"是"已提交"，不是"已完成"。
想确认真实完成要自己调 `torch.cuda.synchronize()`。

---

## 13. 排查手册

| 症状 | 最可能的原因 | 定位方法 |
|---|---|---|
| `VAE tensor mismatch: missing=[...], unexpected=[...]` | checkpoint 与代码版本不匹配；或用了新的 `parametrizations.weight_norm` | 检查 `modeling_vae.py:455-458` 的报错内容，逐个 key 对比 |
| `The validated VAE requires FP32` | 传了 `torch_dtype=torch.bfloat16` | 去掉该参数。量化请用 LM 侧（`pipeline.py:219-221`） |
| `VAE export contains tensors that are not FP32` | 导出的 checkpoint 被量化过 | 重新导出 |
| `VAE decoder weights must remain FP32` | 用户手动 `model.to(bfloat16)` | 保持 FP32；VAE 不参与量化 |
| `halo_frames must be at least 12 for this decoder` | 传的 halo 太小 | 用 ≥ 12；本仓库用 16 |
| `VAE tile did not cover its requested output core` | 改了解码器结构但没同步 `_output_length` | 检查 `_output_length` 是否覆盖了新模块类型 |
| `No audited length rule for XXX` | 解码器里加了新模块 | 在 `_output_length` 和 `_dependency_interval` 里补规则 |
| `Encoder not loaded; reload with decoder_only=False` | 用了 `decoder_only=True` 的模型去 `encode` | 用完整 VAE 重新加载 |
| 解码结果有咔哒声 | halo 不足 / 用零填充替代了 halo | `required_halo()` 必须 ≤ 传入的 `halo_frames` |
| 解码结果是"有声音但完全不对" | 权重没对上（静默随机初始化） | 见 §11.3，检查 key 集合比对 |
| `RuntimeError: No such operator 'aten::_weight_norm'` | 混用了新/旧 weight_norm API | 统一用 `torch.nn.utils.weight_norm`（见 §7） |
| 输出波形超出 [-1,1] | `final_tanh=False`，解码器原始输出无界 | 正常。`pipeline.py:352` 会 clamp |
| 音频总时长略短于 `T/25` 秒 | 输出长度是 `1920T − 64` | 正常，见 §5.2 |

### 一个自检脚本

```python
import torch
from yue2.modeling_vae import YuE2VAEConfig, YuE2VAE

cfg = YuE2VAEConfig()
m = YuE2VAE(cfg, decoder_only=True).eval()

# 1. 长度公式
for T in (1, 2, 7, 100):
    assert m.natural_output_length(T) == 1920 * T - 64

# 2. halo 需求
print("required halo:", m.required_halo(1024))   # 12

# 3. 分块 == 整体
z = torch.randn(1, 64, 100)
full  = m.decode(z)
tiled = m.decode_tiled(z, core_frames=32)
print((full - tiled).abs().max().item())          # ~3e-07
```

---

## 14. 速查表

### 形状契约

| 量 | 值 | 位置 |
|---|---|---|
| 采样率 | 48000 Hz | `modeling_vae.py:292` |
| 压缩比 / 上采样倍率 | 1920 | `modeling_vae.py:292` |
| latent 通道数 | 64 | `modeling_vae.py:292` |
| 音频声道 | 2 | `modeling_vae.py:293` |
| latent 帧率 | 25 Hz（40 ms/帧） | 48000 / 1920 |
| 编码器输出通道 | 128 = 2×64（mean‖scale） | `modeling_vae.py:305` |
| decoder 输入通道 | 64 | `modeling_vae.py:308` |
| decode 输出长度 | `1920T − 64` | `modeling_vae.py:362-364` |
| encoder strides | `[2,2,4,4,5,6]` | `modeling_vae.py:305` |
| decoder strides | `[2,2,4,4,5,6]` | `modeling_vae.py:308` |
| c_mults（改写后） | `[1,1,2,4,8,16,32]` | `modeling_vae.py:171`/`:229` |
| 每层通道数 | `c_mult × 64` | `modeling_vae.py:176` 等 |
| 残差块 dilation | 1, 3, 9 | `modeling_vae.py:117-119`/`:147-149` |
| residual padding | `3 × dilation`（same） | `modeling_vae.py:86` |
| 编码器/解码器参数量 | 66.24M / 66.37M | 实测 |
| 真实 halo 需求 | 12 帧 | 实测 `required_halo` |
| 配置默认 halo | 16 帧 | `modeling_vae.py:323` |

### 关键函数

| 函数 | 行号 | 一句话 |
|---|---|---|
| `snake_beta(x, α, β)` | 34-37 | `x + sin²(αx)/β` |
| `SnakeBeta` | 40-67 | 逐通道 α/β，对数空间参数化 |
| `get_activation` | 70-79 | elu / snake / none |
| `ResidualUnit` | 82-110 | same-padding 空洞残差块 |
| `EncoderBlock` | 113-131 | RU×3 → 激活 → 步长卷积 |
| `DecoderBlock` | 134-153 | 激活 → 转置卷积 → RU×3 |
| `_dependency_interval` | 332-352 | 输出区间 → 输入依赖区间 |
| `_output_length` | 355-371 | 逐层长度递推 |
| `YuE2VAE.from_pretrained` | 394-466 | 手写加载器（FP32 强制 + 严格比对） |
| `encode` | 490-518 | 波形 → 后验均值（或采样） |
| `decode` | 520-525 | latent → 波形（FP32，无 clip） |
| `natural_output_length` | 527-530 | `1920T − 64` |
| `required_halo` | 532-536 | 架构要求的最小 halo = 12 |
| `decode_tiled` | 538-579 | 精确边界分块解码 |

### 调用链

```
pipeline.decode()                                  pipeline.py:320
  └─ YuE2VAE.decode_tiled(latent, core, halo=16)    modeling_vae.py:538
       ├─ .required_halo(core_frames)               modeling_vae.py:532
       │    └─ _dependency_interval(decoder, ...)   modeling_vae.py:332
       ├─ .natural_output_length(frames)            modeling_vae.py:527
       │    └─ _output_length(decoder, frames)      modeling_vae.py:355
       └─ .decode(latent[..., left:right])           modeling_vae.py:520
            └─ OobleckDecoder.forward()             modeling_vae.py:264
```

### 延伸阅读

- [`tutorial/decode.md`](./decode.md) —— Stage 4 在流水线中的位置、长度算术、显存账
- [`tutorial/chunk.md`](./chunk.md) —— "帧"的定义、chunk 切分与压缩比的关系
- [`tutorial/synthesize.md`](./synthesize.md) —— Stage 3 产出的 latent 长什么样
