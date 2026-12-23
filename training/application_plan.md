# 应用清单 — 社区微调（head + NAR LoRA + AR LoRA）能做什么

> 整理日期 2026-12-21。依据：`Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4` 的 README、
> `/M101/yue2/scripts/ar_generate.py`、`test_A.md` / `test_B.md`，以及 [`recover/原样复现.md`](./recover/原样复现.md) 的实测。
>
> 标记：✅ 改参数就行 ｜ 🔧 要小改 ｜ 🧪 要自己写代码

**关键前提**：很多玩法**零训练**就能玩 —— `ar_generate.py` 两个 LoRA 位置都能传 `none`
（README: "stock model control: pass `none` for either LoRA"）。

```bash
# ar_generate.py 的用法
python ar_generate.py <ar_lora.pt|none> <nar_lora.pt|none> <out_tag> <style_from_track_name> <lyrics_file> <seed>
```

## A. 零训练，现在就能玩

| 玩法 | 怎么做 | 机制 |
|---|---|---|
| ✅ **AI 翻唱** | SheetSage2 把任意录音转 ABC（`--melody-only`）→ `ABC_FILE=score.abc COT=melody STRIP_TEMPO_KEY=1 ar_generate.py none <nar_lora> …` | ABC 钉死旋律，AR 重新产 token |
| ✅ **哼唱转整首歌** | 哼一段 → SheetSage2 → 同上 | 哼唱只有旋律，编曲 / 音色由 AR+NAR 补全 |
| ✅ **同曲换词 / 同词换曲** | 固定 `ABC_FILE` 换 lyrics，或固定 lyrics 换 ABC | ABC 管旋律，lyrics 管词，两者独立 |
| ✅ **seed 扫描** | 同一 style / lyrics / ABC，只改最后一个参数 → 同一首歌的 N 个"演奏版本" | 实测：token 钉内容，seed 决定细节（换 seed → 逐维相关 0.27） |
| ✅ **cot 三档对照** | `COT=off / melody / full` | `off` 让 AR 自己规划（惊喜），`melody`/`full` 给谱（可控） |
| ✅ **CFG 扫描** | `cfg_scale`（语料里是 `None` → 1.0 = 无 CFG） | 质量 vs 多样性 |
| ✅ **解码器换皮** | `vae="Mothersuperior/YuE2-Vae-merge-0.666"` | 0.666 默认 + 0.334 legacy 的权重合并，"更有音乐性" |
| ✅ **ckpt 梯子** | `ladder.sh` 渲染每个 ckpt，**用耳朵挑** | 社区选 step 800 |

## B. 需要歌手 LoRA（`ar_lora_cursor.py`）

| 玩法 | 怎么做 |
|---|---|
| ✅ **歌手音色克隆** | trigger phrase + 新歌词 → 该歌手唱新歌 |
| ✅ **翻唱成你的音色** | 同 A 类翻唱，但 `ar_lora` 换成 `my_lora/step-800.pt` |
| ✅ **音色强度旋钮** | `AR_SCALE=0.77`；NAR 的 scale 脚本里没有，改 `ar_generate.py:26` 一行即可：<br>`merge("nar_self_attn","nar_mlp",nar["lora"], float(os.environ.get("NAR_SCALE","1.0")))` |
| 🔧 **两个歌手混血** | 两个 LoRA 各 merge 一次（`W += scale·B@A` 是线性叠加），scale 各 0.5 |
| 🔧 **曲风接力** | 一段 token 分块，每块用不同 NAR LoRA 渲染 → 一首歌里换几次音色 |

## C. head（audio → token）解锁的玩法

| 玩法 | 怎么做 | 可行性依据 |
|---|---|---|
| 🧪 **跨曲音色迁移** | 歌 A 的 token（内容）+ 歌手 B 的 LoRA（音色）= B 唱 A | 不需要 SheetSage2，比翻唱更直接 |
| 🧪 **token 交叉（音乐遗传学）** | 两首歌的 token 序列段落级交叉 → NAR 渲染 | 实验 3：单点替换影响**局域**（±50 帧 13.7%，两秒外 2%）→ 段落级交叉应该能听 |
| 🧪 **近邻游走变体** | 用 `sem_nbr_idx.npy`（每个 token 的 16 个近邻）在近邻图上随机游走 → 同一首歌的 N 个变体 | 已验证它就是 `Ecodec = embed_tokens.weight[151853:151853+32768]` 的 16-NN |
| 🧪 **从某处改写 / 续写** | head tokenize → 保留前半，改写后半 | ⚠️ AR 是 **causal**，只能用左上下文续写，**做不了真正的双向 inpainting**（中间挖空会和右侧不连贯） |
| 🧪 **局部重绘** | 改一段 token，NAR 整段重渲染 | 未改部分基本不变（实验 3 的局域性直接支撑） |
| 🧪 **音频相似度 / 风格聚类** | token 直方图（32768 维）当指纹 | ⚠️ head 只有 18% 准，指纹噪声大，只适合粗粒度聚类 |

## D. 数据 / 流水线侧

| 玩法 | 做什么 |
|---|---|
| ✅ **自动标注流水线** | 任意音乐库 → `cursor_prep.py`（Demucs 分人声 + MMS 强制对齐）→ `(style, lyrics, tokens)` 三元组 → 直接喂 AR LoRA。**这是 head 的本行** |
| ✅ **数据集体检** | token 的 `repeat` / `unique` 当健康指标（`test_A.md` 干的就是这个） |
| 🔧 **可复现语料** | 存 `seed + prefix + tokens + config` → 同机 **bit-exact** 复现 latent（实测 1.4% 误差、重跑 bit-identical） |
| 🔧 **token 量化实验** | 把 token 序列降采样再上采样，看 NAR 能补回多少 —— 纯信息量实验 |

## 最推荐先玩的三个

1. **哼唱转歌** —— 零训练，`SheetSage2 --melody-only` + `ABC_FILE` / `COT=melody`，效果最惊艳
2. **seed 扫描** —— 零训练，同一首歌 20 个版本，免费
3. **翻唱** —— 零训练用官方音色；等有了歌手 LoRA 再换成你的音色

## 两个前提

- **A 类全部零训练**，`ar_generate.py none none …` 或 `none <社区 nar_lora>` 就能跑 —— 现在只有 1 首歌也能玩。
- **B 类需要一个歌手的歌夹**（社区 v5 用 3 个艺术家 128 首）。路线 B（`joint.py` 重训 head+NAR）是**可选的**中间步，
  README 明说 "Otherwise use the v3 files as-is" —— 先补歌，再考虑它。
