# YuE2 Stage 4：`decode()` —— 64 维声学 latent 如何变成 48kHz 波形

> 适用仓库：`/home/luke/distributed_machine_learning/YuE`
> 聚焦代码：`src/yue2/pipeline.py:320`（`decode`）+ `src/yue2/modeling_vae.py`（VAE）
> 前置阅读：[`tutorial/synthesize.md`](./synthesize.md)（Stage 3 产出的 latent 长什么样）
> 本文所有数值结论均已在本机实测验证，验证脚本附在文末

---

## 目录

- [0. 问题是什么](#0-问题是什么)
- [1. 一句话定位与输入输出契约](#1-一句话定位与输入输出契约)
- [2. 解码器结构：OobleckDecoder](#2-解码器结构oobleckdecoder)
- [3. ★ 长度算术：为什么是 `T×1920 − 64`](#3--长度算术为什么是-t1920--64)
- [4. 为什么必须分块解码（显存账）](#4-为什么必须分块解码显存账)
- [5. ★ 感受野与 halo：为什么需要 16 帧上下文](#5--感受野与-halo为什么需要-16-帧上下文)
- [6. `decode_tiled` 的精确语义](#6-decode_tiled-的精确语义)
- [7. 分块解码 == 整体解码（已数值验证）](#7-分块解码--整体解码已数值验证)
- [8. `pipeline.decode()` 逐行解读](#8-pipelinedecode-逐行解读)
- [9. 内存管理策略](#9-内存管理策略)
- [10. 排查手册](#10-排查手册)
- [11. 速查表](#11-速查表)

---

## 0. 问题是什么

`pipeline.py:387-392`：

```python
latents = self.synthesize(semantic, cancelled=cancelled)
...
audio = self.decode(latents)
```

Stage 3 交出来的是 `latents`，形状 `[T, 64]`（`T` 帧 × 64 维浮点）。Stage 4 要把它变成**能播放的波形**。

这个转换里有几个不显然的地方：

1. **一帧 64 维 → 多少个采样点？** 不是简单的 1920，多了 64 的偏移（§3）。
2. **为什么要分块？** 一首 3 分钟的歌在解码器最高分辨率层上，单个激活张量就要 2 GiB（§4）。
3. **分块会不会在接缝处产生咔哒声？** 不会——但需要正确的 halo 上下文（§5、§6）。
4. **输出的立体声/单声道、采样率、归一化**是怎么定的（§8）。

---

## 1. 一句话定位与输入输出契约

```
Stage 3 输出                              Stage 4 输出
latents [T, 64]  ────►  YuE2VAE.decode  ────►  audio [T*1920 - 64, 2]
 (25 帧/秒 × 40ms)        (OobleckDecoder)      (48kHz 立体声，float32)
```

**契约表**：

| 属性 | 值 | 来源 |
|---|---|---|
| 输入形状 | `[T, 64]`（也接受 `[1, 64, T]`） | `pipeline.py:334-338` |
| 输入 dtype | 强制 FP32 | `pipeline.py:334` |
| latent 通道数 | 64 | `modeling_vae.py:292` `latent_dim=64` |
| 帧率 | 25 帧/秒 | 48000 / 1920 |
| 输出采样率 | 48000 Hz | `pipeline.py:398` |
| 输出声道 | 2（立体声） | `modeling_vae.py:293` `audio_channels=2` |
| 输出长度 | `T × 1920 − 64` 个采样点 | 实测验证（§3） |
| 输出数值范围 | clamp 到 `[-1, 1]` | `pipeline.py:352` |
| 返回类型 | `np.ndarray`，形状 `[samples, 2]` | `pipeline.py:352` |

---

## 2. 解码器结构：OobleckDecoder

`modeling_vae.py:208-265`。配置在 `modeling_vae.py:306-309`：

```python
self.decoder_config = decoder_config or dict(
    out_channels=2, channels=64, c_mults=[1, 2, 4, 8, 16, 32],
    strides=[2, 2, 4, 4, 5, 6], latent_dim=64, use_snake=True,
    snake_type="vanilla", use_filter=False, final_tanh=False)
```

### 2.1 逐层实测

用随机初始化的解码器跑一遍 `T = 100` 帧，实测每层的形状与采样率：

| # | 层 | 形状 | 采样率 |
|---|---|---|---|
| 0 | `Conv1d(k=7,p=3)` 64→2048 | `[1, 2048, 100]` | 25 Hz |
| 1 | `DecoderBlock` ConvT **stride=6** 2048→1024 | `[1, 1024, 600]` | 150 Hz |
| 2 | `DecoderBlock` ConvT **stride=5** 1024→512 | `[1, 512, 2999]` | 750 Hz |
| 3 | `DecoderBlock` ConvT **stride=4** 512→256 | `[1, 256, 11996]` | 3 kHz |
| 4 | `DecoderBlock` ConvT **stride=4** 256→128 | `[1, 128, 47984]` | 12 kHz |
| 5 | `DecoderBlock` ConvT **stride=2** 128→64 | `[1, 64, 95968]` | 24 kHz |
| 6 | `DecoderBlock` ConvT **stride=2** 64→64 | `[1, 64, 191936]` | 48 kHz |
| 7 | `SnakeBeta` | `[1, 64, 191936]` | 48 kHz |
| 8 | `Conv1d(k=7,p=3)` 64→2 | `[1, 2, 191936]` | 48 kHz |
| 9 | `Identity`（`final_tanh=False`） | `[1, 2, 191936]` | 48 kHz |

**总上采样倍率** = 6 × 5 × 4 × 4 × 2 × 2 = **1920** ✓（25 Hz × 1920 = 48000 Hz）

> 注意 `c_mults` 在 `__init__` 里被改写成 `[1] + c_mults`（`modeling_vae.py:231`），
> 所以 `depth = 7`，`for i in range(self.depth - 1, 0, -1)` 覆盖 i = 6..1，
> **6 个 strides 全部用上**。（编码器侧 `for i in range(self.depth - 1)` 覆盖 i = 0..5，同样用满。）

### 2.2 DecoderBlock 的内部结构

`modeling_vae.py:134-153`：

```python
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, act_type):
        super().__init__()
        upsample_layer = WNConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2 * stride,
            stride=stride,
            padding=math.ceil(stride / 2),
        )
        self.layers = nn.Sequential(
            get_activation(act_type, channels=in_channels),
            upsample_layer,
            ResidualUnit(out_channels, out_channels, 1, act_type),
            ResidualUnit(out_channels, out_channels, 3, act_type),
            ResidualUnit(out_channels, out_channels, 9, act_type),
        )
```

每个 block = **Snake 激活 → 转置卷积上采样 → 3 个膨胀残差单元（dilation 1/3/9）**。

`SnakeBeta`（`modeling_vae.py:40-67`）是关键的周期性激活：

```python
def snake_beta(x, alpha, beta):
    ...
```

它让网络能表示**周期性**信号（音高、波形周期），这是高保真音乐 VAE 的标准做法。

### 2.3 `final_tanh=False` 的后果

`modeling_vae.py:309` 明确 `final_tanh=False`。所以解码器的原始输出**无界**。

这解释了 `pipeline.py:352` 为什么必须做 clamp：

```python
return audio[0].float().clamp(-1, 1).T.contiguous().numpy()
```

同时 `modeling_vae.py:522` 的 docstring 也说明 `decode()` 返回的是 "**without clipping**" 的原始波形。

---

## 3. ★ 长度算术：为什么是 `T×1920 − 64`

这是本阶段最容易搞错的一个数。

### 3.1 实测结论

```
frames=    1 out=     1856  frames*1920-64=     1856  match=True
frames=    2 out=     3776  frames*1920-64=     3776  match=True
frames=    3 out=     5696  frames*1920-64=     5696  match=True
frames=    7 out=    13376  frames*1920-64=    13376  match=True
frames=   64 out=   122816  frames*1920-64=   122816  match=True
frames=  513 out=   984896  frames*1920-64=   984896  match=True
frames= 4500 out=  8639936  frames*1920-64=  8639936  match=True
```

> **精确公式：`out_len(T) = T × 1920 − 64`**

### 3.2 推导

**Conv1d**（`k=7, p=3, s=1`）输出长度：

```
L_out = (L + 2p − d(k−1) − 1) // s + 1 = (L + 6 − 6 − 1) + 1 = L
```

→ **长度不变**（首层 `Conv1d` 和末层 `Conv1d` 都是这样）。

**ResidualUnit**（`modeling_vae.py:82-102`）：内部是 `Conv1d(k=7, dilation=d, padding=3d)` + `Conv1d(k=1)`：

```
padding = (dilation * (7 - 1)) // 2 = 3d
L_out = (L + 2·3d − d·(7−1) − 1) // 1 + 1 = (L + 6d − 6d − 1) + 1 = L
```

→ **长度不变**（`k=1` 的那个 conv 同样不变）。

**ConvTranspose1d**（`k=2s, p=ceil(s/2), d=1, output_padding=0`）：

```
L_out = (L−1)·s − 2p + (k−1) + 1
      = (L−1)·s − 2·ceil(s/2) + 2s
      = L·s + s − 2·ceil(s/2)
```

代入各个 stride：

| stride s | `L·s + s − 2·ceil(s/2)` | 简化 |
|---|---|---|
| 6 | `6L + 6 − 6` | `6L` |
| 5 | `5L + 5 − 6` | **`5L − 1`** ← 唯一的损失点 |
| 4 | `4L + 4 − 4` | `4L` |
| 4 | `4L + 4 − 4` | `4L` |
| 2 | `2L + 2 − 2` | `2L` |
| 2 | `2L + 2 − 2` | `2L` |

**逐步代入**：

```
L₀ = T
L₁ = 6·L₀          = 6T
L₂ = 5·L₁ − 1      = 30T − 1        ← 这里丢了 1 个采样点
L₃ = 4·L₂          = 120T − 4
L₄ = 4·L₃          = 480T − 16
L₅ = 2·L₄          = 960T − 32
L₆ = 2·L₅          = 1920T − 64
```

> **妙处**：stride=5 那一层只丢了 **1** 个采样点，
> 但后面连续的 ×4、×4、×2、×2（= 64）把它**放大成了 64**。
> 最终 `1920T − 64`。

### 3.3 帧对齐约定

`decode_tiled` 用 `out_start = start * ratio`（`modeling_vae.py:570`），也就是：

```
latent 帧 f  ↔  全局采样点 [f × 1920, (f+1) × 1920)
```

**短缺发生在末尾**：最后一帧只占 `[T×1920 − 64, T×1920)`。

代码里对应 `modeling_vae.py:570`：

```python
out_start, out_end = start * ratio, min(end * ratio, total)
```

`min(..., total)` 里的 `total = natural_output_length(frames) = frames×1920 − 64`，
所以最后一块会自然地少 64 个采样点，**不补零**。

### 3.4 时长换算

```
音频秒数 = (T × 1920 − 64) / 48000
```

对 3 分钟的歌（T = 4500）：

```
(4500 × 1920 − 64) / 48000 = 8639936 / 48000 = 179.999 秒
```

比"整数 × 40ms"少了 1.33 ms —— 这就是那 64 个采样点的来源。

> `pipeline.py:396` 的进度显示用 `len(audio) / 48000`，
> `SongResult.save()` 写的采样率也是 48000（`pipeline.py:398`），与本节一致。

---

## 4. 为什么必须分块解码（显存账）

### 4.1 激活显存估算

解码器的通道数随分辨率递减而采样率随之上采样。3 分钟的歌（T=4500）各层的单个激活张量大小（FP32）：

| 层 | 分辨率 | 通道 | 单张量大小 |
|---|---|---|---|
| latent | 25 Hz | 2048 | 0.03 GiB |
| 150 Hz | 150 Hz | 1024 | 0.10 GiB |
| 750 Hz | 750 Hz | 512 | 0.26 GiB |
| 3 kHz | 3 kHz | 256 | 0.52 GiB |
| 12 kHz | 12 kHz | 128 | 1.03 GiB |
| 24 kHz | 24 kHz | 64 | 1.03 GiB |
| **48 kHz** | 48 kHz | 64 | **2.06 GiB** |

而 48 kHz 那一层上，**3 个膨胀残差单元 + 激活 + 末层卷积同时存活**，
峰值轻松上到 **十几 GiB**。

→ 整首歌一次性解码在 24GB 卡上直接 OOM。**必须切块。**

### 4.2 块大小的选择

`pipeline.py:148`：

```python
self.vae_core_frames = vae_core_frames if vae_core_frames is not None else (512 if memory_budget_gib <= 12 else 1024)
```

| 显存预算 | core_frames | 对应时长 | 48kHz 激活（×64ch） |
|---|---|---|---|
| ≤ 12 GiB | 512 | 20.5 s | ≈ 0.23 GiB |
| > 12 GiB | 1024 | 41 s | ≈ 0.47 GiB |

因为每块都要额外算 halo 上下文，实际解码量是 `(core + 2×halo)` 帧。

---

## 5. ★ 感受野与 halo：为什么需要 16 帧上下文

### 5.1 问题

卷积解码器的每个输出采样点，都依赖于**一小段**输入 latent。
如果切块时只给解码器"这一块"的 latent，块边缘的输出就会因为**缺少上下文**而错误。

→ 必须给每一块额外带上左右各若干帧的"halo"（光晕/上下文），解码完再裁掉。

### 5.2 感受野有多大：实测

扰动**单个** latent 帧，看哪些输出采样点发生变化：

```
扰动 latent frame 100: 输出采样点变化范围 [169213, 216633]
  跨度 = 47421 samples = 24.698 latent frames
  换算: 169213/1920 = 88.1 帧 ,  216633/1920 = 112.8 帧
```

> **感受野 = 被扰动帧 ± 12 个 latent 帧。**

### 5.3 感受野有多大：解析计算

`modeling_vae.py:332-352` 的 `_dependency_interval` 精确地反向传播这个区间：

```python
def _dependency_interval(module, low, high):
    """Inclusive input support of an output interval; no waveform blending."""
    if isinstance(module, (nn.Sequential, OobleckDecoder, DecoderBlock)):
        layers = module if isinstance(module, nn.Sequential) else module.layers
        for child in reversed(list(layers)):
            low, high = _dependency_interval(child, low, high)
        return low, high
    if isinstance(module, ResidualUnit):
        a, b = _dependency_interval(module.layers, low, high)
        return min(a, low), max(b, high)
    if isinstance(module, nn.ConvTranspose1d):
        s, p, d, k = (module.stride[0], module.padding[0], module.dilation[0], module.kernel_size[0])
        return -(-(low + p - d * (k - 1)) // s), (high + p) // s
    if isinstance(module, nn.Conv1d):
        s, p, d, k = (module.stride[0], module.padding[0], module.dilation[0], module.kernel_size[0])
        return low * s - p, high * s - p + d * (k - 1)
    if isinstance(module, (SnakeBeta, nn.ELU, nn.Identity, nn.Tanh)):
        return low, high
    raise TypeError(f"No audited support rule for {type(module).__name__}")
```

`modeling_vae.py:532-536`：

```python
def required_halo(self, core_frames=None):
    core_frames = self.config.decode_core_frames if core_frames is None else core_frames
    ratio = self.config.downsampling_ratio
    low, high = _dependency_interval(self.decoder, 0, core_frames * ratio - 1)
    return max(0, -low, high - core_frames + 1)
```

实测：

```
core_frames=   64 -> latent support [-12,  75]  left_halo=12 right_halo=12
core_frames=  128 -> latent support [-12, 139]  left_halo=12 right_halo=12
core_frames=  512 -> latent support [-12, 523]  left_halo=12 right_halo=12
core_frames= 1024 -> latent support [-12,1035]  left_halo=12 right_halo=12
```

> **无论 core_frames 取多少，halo 需求恒为 12 帧**（= 480 ms）。
> 解析结果与 §5.2 的实测完全一致。

### 5.4 流水线用的是 16

`pipeline.py:348`：

```python
audio = model.decode_tiled(z, core_frames=self.vae_core_frames, halo_frames=16, ...)
```

`16 ≥ 12` ✓ —— 留了 4 帧余量。

`modeling_vae.py:556-558` 会强制校验：

```python
required = self.required_halo(core_frames)
if not isinstance(halo_frames, int) or halo_frames < required:
    raise ValueError(f"halo_frames must be at least {required} for this decoder")
```

**halo 给不够会直接报错，而不是静默产生边界伪影。** 这是个很好的设计。

### 5.5 halo 在边界处怎么办

`modeling_vae.py:567-568`：

```python
left = max(0, start - halo_frames)
right = min(frames, end + halo_frames)
```

歌曲开头/结尾处没有那么多帧可取，**自然地取到边界为止**。

> 这会不会导致首尾的输出和有更多上下文时不一致？
> 会——但这是**正确**的行为：解码器的输出只依赖有限感受野内的输入，
> 首尾本来就只有那么多上下文可用，"缺失的上下文"和"本来就没有的上下文"是两回事。
> 首尾帧的"正确"解码结果，用现有的全部上下文算出来就是这个样子。

---

## 6. `decode_tiled` 的精确语义

`modeling_vae.py:538-579`：

```python
@torch.inference_mode()
def decode_tiled(self, latent, core_frames=None, halo_frames=None,
                 output_device="cpu",
                 on_progress: Callable[[int, int], None] | None = None):
    """Decode bounded tiles, retaining exact cores with natural end length.

    Each crop has enough left/right context for every dependency. There is
    no crossfade or boundary smoothing, and no zero padding of final audio.
    CPU output prevents an entire song from accumulating on the GPU.
    """
    latent = self._latent(latent)
    core_frames = self.config.decode_core_frames if core_frames is None else core_frames
    halo_frames = self.config.decode_halo_frames if halo_frames is None else halo_frames
    ...
    frames = latent.shape[-1]
    ratio = self.config.downsampling_ratio
    total = self.natural_output_length(frames)
    audio = torch.empty((latent.shape[0], self.config.audio_channels, total),
                        dtype=torch.float32, device=output_device)
    tiles = (frames + core_frames - 1) // core_frames
    for tile_index, start in enumerate(range(0, frames, core_frames)):
        end = min(frames, start + core_frames)
        left = max(0, start - halo_frames)
        right = min(frames, end + halo_frames)
        tile = self.decode(latent[..., left:right])
        out_start, out_end = start * ratio, min(end * ratio, total)
        crop_start = (start - left) * ratio
        crop = tile[..., crop_start:crop_start + out_end - out_start]
        if crop.shape[-1] != out_end - out_start:
            raise RuntimeError("VAE tile did not cover its requested output core")
        audio[..., out_start:out_end].copy_(crop.to(output_device))
        del tile, crop
        if on_progress is not None:
            on_progress(tile_index + 1, tiles)
    return audio
```

### 6.1 五个关键性质

| # | 性质 | 代码依据 |
|---|---|---|
| 1 | **不做 crossfade，不做边界平滑** | docstring 明确写了；代码里只有 `copy_`，没有任何插值 |
| 2 | **末尾不补零** | `total = natural_output_length(frames)`，最后一块用 `min(end*ratio, total)` |
| 3 | **每块带足上下文** | `left/right` 各扩 `halo_frames`，且 halo ≥ `required_halo` |
| 4 | **输出直接落在 CPU** | `output_device="cpu"`，`audio = torch.empty(..., device=output_device)` |
| 5 | **写完立即释放中间张量** | `del tile, crop` |

### 6.2 为什么"不需要" crossfade

常见误解：分块解码会在接缝处产生咔哒声，所以要 crossfade。

**这里不需要**，因为：

> 卷积解码器是**感受野有界**的。第 f 帧的输出采样点只依赖 latent 的 `[f−12, f+12]`。
> 只要每块解码时带的上下文覆盖了整块的感受野，块**内部**每个采样点的计算结果
> 就和"整首歌一起解码"**逐比特相同**（FP32 误差除外）。
> 接缝处的采样点同样满足这个条件——它的感受野完整地落在本块（加上 halo）内。

所以 `copy_` 是**精确覆盖**，不是拼接近似。

### 6.3 `crop_start` 的对齐

```python
crop_start = (start - left) * ratio
```

- tile 解码的是 latent 帧 `[left, right)`。
- tile 的采样点 0 对应全局采样点 `left × 1920`。
- 本块核心从 latent 帧 `start` 开始 → 全局采样点 `start × 1920`。
- 偏移量 = `(start − left) × 1920` ✓

### 6.4 `on_progress` 的语义

`modeling_vae.py:577-578`：

```python
if on_progress is not None:
    on_progress(tile_index + 1, tiles)
```

在**每块 copy 完成之后**调用，且**不额外同步设备**。
docstring 说明："``on_progress(completed, total)`` runs after each existing crop copy; no extra synchronization is added."

---

## 7. 分块解码 == 整体解码（已数值验证）

用随机初始化的解码器，对同一个 latent 分别做整体解码和分块解码：

```
core=  128 shapes full=(1, 2, 1151936) tiled=(1, 2, 1151936) max_abs_diff=3.316e-07
core=  256 shapes full=(1, 2, 1151936) tiled=(1, 2, 1151936) max_abs_diff=3.518e-07
core=  512 shapes full=(1, 2, 1151936) tiled=(1, 2, 1151936) max_abs_diff=2.909e-07
```

> **形状完全相同，数值差异 ~3e-7（FP32 舍入级）。**

这与 `modeling_vae.py:375-379` 的类文档一致：

```python
class YuE2VAE(PreTrainedModel):
    """Strict EMA model; only the decoder needs to reside on an accelerator.

    ``decode_tiled`` preserves finite receptive-field context and writes cropped
    cores to CPU. The mathematical waveform is the full decoder's waveform;
    convolution kernel choices may cause small FP32 rounding differences.
    """
```

**"The mathematical waveform is the full decoder's waveform"** —— 数学上等价，只有 FP32 舍入差异。

> **实践含义**：想对比两个 decoder（standard vs legacy）时，
> **应该缓存同一个 latent 再分别解码**，而不是重新生成两首歌。
> `docs/generation.md:66` 明确建议了这一点。

---

## 8. `pipeline.decode()` 逐行解读

`pipeline.py:320-356`：

```python
def decode(self, latents, *, full=False, vae=None):
    from .modeling_vae import YuE2VAE
    with self._status("Loading audio decoder"):
        if self._model is not None:
            self._model.to("cpu")                      # ① 腾出显存
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if vae is not None:
            model = YuE2VAE.from_pretrained(vae, decoder_only=True, device=self.device)
        else:
            if self._vae is None:
                self._vae = YuE2VAE.from_pretrained(self.vae_dir, decoder_only=True, device="cpu",
                                                    local_files_only=True)
            model = self._vae.to(self.device)
    z = torch.as_tensor(latents, dtype=torch.float32)   # ② 归一化形状
    if z.ndim == 2 and z.shape[1] == 64:
        z = z.T.unsqueeze(0)
    if z.ndim != 3 or z.shape[0] != 1 or z.shape[1] != 64:
        raise ValueError("Expected latents [T,64] or [1,64,T]")
    try:
        tiles = 1 if full else (z.shape[-1] + self.vae_core_frames - 1) // self.vae_core_frames
        with self._status("Decoding audio", total=tiles, unit="chunks") as status:
            report = (lambda completed, total: status.update(completed, total=total)) if self.progress else None
            with torch.inference_mode():
                if full:
                    audio = model.decode(z.to(self.device)).cpu()
                    status.update(1)
                else:
                    audio = model.decode_tiled(z, core_frames=self.vae_core_frames, halo_frames=16,
                                               output_device="cpu", on_progress=report)
            if not torch.isfinite(audio).all():        # ③ 有限性检查
                raise ValueError("VAE produced non-finite audio")
            return audio[0].float().clamp(-1, 1).T.contiguous().numpy()   # ④ 转置 + 裁剪
    finally:
        model.to("cpu")                                 # ⑤ 释放显存
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
```

### ① 形状归一化

```python
z = torch.as_tensor(latents, dtype=torch.float32)
if z.ndim == 2 and z.shape[1] == 64:
    z = z.T.unsqueeze(0)          # [T,64] → [1,64,T]
```

Stage 3 返回的是 `[T, 64]`（`nar.py:261` `torch.cat(output, dim=0)`，行优先）。
而 VAE 期望 `[B, C, T]`（`modeling_vae.py:481`）。所以这里做转置。

**注意**：只有在 `shape[1] == 64` 时才转置。
如果 `T == 64`（刚好 2.56 秒的歌），`[64, 64]` 会被当成 `[1,64,64]`——
恰好两种解释一致（因为 T=64 且 C=64），所以不会歧义。

### ② dtype 强制 FP32

`modeling_vae.py:486-487` 还有一道保险：

```python
if next(self.decoder.parameters()).dtype != torch.float32:
    raise ValueError("VAE decoder weights must remain FP32")
```

> **VAE 解码器必须跑 FP32。** 不要试图用 BF16 加速它——那会直接改变波形。
> （对比：AR/NAR 模型是 BF16 的，`pipeline.py:216`。）

### ③ 有限性检查

```python
if not torch.isfinite(audio).all():
    raise ValueError("VAE produced non-finite audio")
```

在 clamp **之前**检查——clamp 会把 NaN 变成 NaN 但把 Inf 变成 ±1，掩盖问题。

### ④ 转置与裁剪

```python
audio[0].float().clamp(-1, 1).T.contiguous().numpy()
```

- `audio` 形状 `[1, 2, samples]` → `audio[0]` 是 `[2, samples]`
- `.T` → `[samples, 2]` ← **行优先，和 soundfile / numpy 习惯一致**
- `.contiguous()` —— 转置后内存不连续，`soundfile.write` 需要连续数组
- `.clamp(-1, 1)` —— 因为 `final_tanh=False`，输出无界

### ⑤ `full=True` 分支

```python
if full:
    audio = model.decode(z.to(self.device)).cpu()
```

一次性解码整首歌，**不分块**。
好处：绝对精确（没有任何 FP32 累加顺序差异），且不裁剪。
坏处：显存会爆（§4）。

> 短音频（几秒）用 `full=True` 是安全的，也适合做严格的数值对比实验。

---

## 9. 内存管理策略

`pipeline.py` 里有一整套刻意的显存编排：

| 时机 | 动作 | 位置 |
|---|---|---|
| 解码前 | AR/NAR 模型 `.to("cpu")` | `pipeline.py:323-324` |
| 解码前 | `torch.cuda.empty_cache()` | `pipeline.py:325-326` |
| 解码中 | VAE 解码器在 GPU，**输出写到 CPU** | `modeling_vae.py:562` |
| 解码中 | 每块结束 `del tile, crop` | `modeling_vae.py:576` |
| 解码后 | `model.to("cpu")` + `empty_cache()` | `pipeline.py:353-356` |

> **关键设计：`output_device="cpu"`。**
> 整首歌的波形（3 分钟 ≈ 66 MiB，FP32 立体声）永远不会堆在 GPU 上。
> 只有当前这一块的中间激活在 GPU 上。

另外 `modeling_vae.py:520-525` 的 `decode` 里：

```python
with torch.autocast(device_type=self.decoder_device.type, enabled=False):
    return self.decoder(latent.to(device=self.decoder_device, dtype=torch.float32))
```

**显式关掉 autocast** —— 即使外层有 autocast 上下文，解码器也强制走 FP32。

---

## 10. 排查手册

| 症状 | 原因 | 处理 |
|---|---|---|
| `ValueError: halo_frames must be at least 12 for this decoder` | 手动调小了 halo | 用 `≥ 12`；流水线固定用 16 |
| `ValueError: Expected latents [T,64] or [1,64,T]` | latent 形状不对 | 检查 `latents.shape`，应为 `(T, 64)` |
| `ValueError: VAE produced non-finite audio` | 解码出 NaN/Inf | 检查上游 latent 是否有限（`nar.py:196` 已检查）；检查 VAE 权重 dtype 是否被改成 BF16 |
| `VAE decoder weights must remain FP32` | 权重被量化/转换过 | 重新加载原始 VAE 权重 |
| 音频长度 = T×1920（而不是 T×1920−64） | 用了 `full=True`？不，full 也是 −64 | 检查是否自己手动拼接过 |
| 音频尾部有 1.33ms 缺口 | **正常**（§3.4） | — |
| 开头/结尾有轻微伪影 | 首尾上下文天然受限 | 正常现象，不是 bug |
| 显存 OOM | `core_frames` 太大 | 降低 `memory_budget_gib` 或显式传 `vae_core_frames=512` |
| 分块与整体解码结果略有差异 | FP32 舍入（~3e-7） | 正常；要严格一致请用 `full=True` |
| `ValueError: Expected nonempty [B,64,T] latents` | 传了空 latent | 检查 `len(semantic.tokens) > 0` |

### 快速自检脚本

```python
import torch, sys
sys.path.insert(0, "src")
from yue2.modeling_vae import YuE2VAE, YuE2VAEConfig

m = YuE2VAE(YuE2VAEConfig(), decoder_only=True).eval()
print("output length:", m.natural_output_length(4500), "== 4500*1920-64 ?",
      m.natural_output_length(4500) == 4500*1920 - 64)
print("required halo:", m.required_halo(512), m.required_halo(1024))

z = torch.randn(1, 64, 600)
full = m.decode(z)
tiled = m.decode_tiled(z, core_frames=128, halo_frames=16, output_device="cpu")
print("tiled == full ?", (full - tiled).abs().max().item())
```

---

## 11. 速查表

### 关键常量

| 常量 | 值 | 位置 |
|---|---|---|
| 采样率 | 48000 Hz | `modeling_vae.py:292` |
| 压缩比 / 上采样倍率 | 1920 | `modeling_vae.py:292` |
| latent 通道数 | 64 | `modeling_vae.py:292` |
| 音频声道 | 2 | `modeling_vae.py:293` |
| 帧率 | 25 帧/秒 | 48000 / 1920 |
| decoder strides | `[2,2,4,4,5,6]` | `modeling_vae.py:308` |
| decoder c_mults | `[1,2,4,8,16,32]` | `modeling_vae.py:308` |
| `final_tanh` | `False` | `modeling_vae.py:309` |
| 感受野 | ±12 latent 帧 | 实测 + `required_halo` |
| 流水线 halo | 16 帧 | `pipeline.py:348` |
| core_frames | 512 或 1024 | `pipeline.py:148` |
| 输出长度 | `T×1920 − 64` | 实测验证 |

### 关键公式

```
输出长度:      out_len(T) = T × 1920 − 64
帧对齐:        latent 帧 f  ↔  全局采样点 [f×1920, (f+1)×1920)
所需 halo:     max(0, −low, high − core_frames + 1)，实测恒为 12
块数:          tiles = ceil(T / core_frames)
```

### 相关调用链

```
pipeline.decode()                              pipeline.py:320
  └─ YuE2VAE.decode_tiled()                     modeling_vae.py:538
       ├─ .required_halo(core_frames)           modeling_vae.py:532
       │    └─ _dependency_interval()           modeling_vae.py:332
       ├─ .natural_output_length(frames)        modeling_vae.py:527
       │    └─ _output_length()                 modeling_vae.py:355
       └─ .decode(latent[..., left:right])      modeling_vae.py:520
            └─ OobleckDecoder.forward()         modeling_vae.py:264
```

### 一句话总结

> **Stage 4 是一个纯粹的、确定性的、没有任何条件输入的卷积解码：**
> `[T, 64]` 的声学 latent → 分块解码（每块带 ±16 帧 halo 上下文）→ 拼接 →
> `[T×1920 − 64, 2]` 的 48kHz 立体声波形。
> **它不做任何"创作"，只做"还原"**——所以同一份 latent 永远解出同一份音频，
> 而分块与整体解码在数学上等价（差异仅 FP32 舍入，~3e-7）。

---

## 相关文档

- [`tutorial/synthesize.md`](./synthesize.md) —— Stage 3：语义 token → 64 维 latent
- [`tutorial/chunk.md`](./chunk.md) —— Stage 3 的 chunk 切分与长度账本
- [`docs/generation.md`](../docs/generation.md) —— 端到端用法与产物
- [`docs/benchmark-results.csv`](../docs/benchmark-results.csv) —— 各 decoder 的基准数据

---

## 附：本文的验证脚本

放在 `/tmp/verify_vae.py` 与 `/tmp/vae_arch.py`（可用仓库里的 `src` 路径运行）：

```python
# /tmp/verify_vae.py —— 长度公式、感受野、依赖区间
import torch, sys
sys.path.insert(0, 'src')
from yue2.modeling_vae import YuE2VAE, YuE2VAEConfig, _dependency_interval
torch.manual_seed(0)
m = YuE2VAE(YuE2VAEConfig(), decoder_only=True).eval()

for f in [1, 2, 3, 7, 64, 100, 513, 4500]:
    L = m.natural_output_length(f)
    assert L == f*1920 - 64, (f, L)
print("length formula  T*1920-64  : OK")

T = 200
z = torch.randn(1, 64, T); base = m.decode(z)[0, 0]
z2 = z.clone(); z2[0, :, 100] += 5.0
idx = (base - m.decode(z2)[0, 0]).abs().gt(1e-7).nonzero().flatten()
print(f"receptive field : frames {idx.min().item()/1920:.1f} .. {idx.max().item()/1920:.1f}  (±12)")

for core in [64, 128, 512, 1024]:
    lo, hi = _dependency_interval(m.decoder, 0, core*1920 - 1)
    print(f"required halo core={core:5d} : {max(0, -lo)}/{max(0, hi-core+1)}")
```

```python
# /tmp/verify_vae.py（第二段）—— 分块 == 整体
z = torch.randn(1, 64, 600)
full = m.decode(z)
for core in [128, 256, 512]:
    tiled = m.decode_tiled(z, core_frames=core, halo_frames=16, output_device='cpu')
    print(f"core={core:5d} max_abs_diff={(full - tiled).abs().max().item():.3e}")
```