# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   负责"把数据从硬盘搬到内存里喂给模型"。三件事：
#     1) build_index()：把数据集扫一遍，检查每首歌的数据是否合规，
#        生成一张"目录表"（哪首歌、多少帧、前缀多长）。
#     2) Prefixes / Stats：两类"预先算好、缓存起来"的东西
#        —— 文本前缀的 token 序列、每首歌特征的均值和标准差。
#     3) feat_window / latent_window / sem_window / ce_batch：
#        按"窗口"（512 帧一段）取数据的小函数，训练时每一步都在调它们。
#
# 【一个重要技巧：mmap】
#   全部用 mmap_mode="r" 打开 .npy 文件。mmap（内存映射）可以理解成
#   "只把文件地址记下来，用到哪一段才真正从硬盘读哪一段"，
#   而不是把整个文件读进内存。所有特征加起来约 40 GB，
#   这样做每一步实际只碰约 1 MB 数据，省内存也省时间。
#
# 【三种数据是什么关系】（同一个窗口 s..s+512 里）
#   feat_window  → [512, 1024]  MERT 特征   —— 模型的"输入"
#   sem_window   → [512]        语义 token  —— 模型的"标准答案"（head 要学会预测它）
#   latent_window→ [512, 64]    音频 latent —— flow loss 的"目标"
# ══════════════════════════════════════════════════════════════════════════════
"""Corpus index, prefix access and lazily-read windows.

Everything is read through mmap so a training step touches ~1 MB of features per
window instead of holding ~40 GB of layer-20 features in RAM (which is what the
community `joint.py::load_m` does). Per-track instance-norm statistics are the
one thing that needs a whole-track pass, so they are built once and cached.
"""
# ↑ 英文 docstring 的意思：全部走 mmap，所以一步训练只碰约 1 MB 特征，
#   而不是像社区版 joint.py 的 load_m 那样把 40 GB 特征全塞进内存。
#   唯一需要"整首歌扫一遍"的是逐曲归一化统计量，所以算一次就缓存起来。

from __future__ import annotations

# json：读写 .json 文件（每首歌的 request.json 里存着歌词、风格、随机种子）
import json
# time：计时用（打印"扫一遍花了多少秒"）
import time
# dataclass：帮你快速定义"只装数据的小类"，不用自己写 __init__
from dataclasses import dataclass
# lru_cache：给函数加"记忆"——同样的参数第二次调用时直接返回上次的结果，不再重算。
#   下面用它缓存 mmap 打开的文件句柄，避免反复打开同一个文件。
from functools import lru_cache

# numpy：数值计算库，.npy 文件就是 numpy 的数组文件格式
import numpy as np

# 从 yue2 官方代码里借 4 个符号 + 2 个工具：
#   ABC_START / ABC_END：标记"乐谱 ABC 块"开始和结束的特殊 token 编号
#   MUSIC_START：标记"音乐开始"的特殊 token
#   SongRequest：一个"请求"数据结构（装 style 风格、lyrics 歌词、cot、seed、id）
#   token_prefixes：函数，把 SongRequest 变成一串 token 编号（就是"文本前缀"）
from yue2.protocol import ABC_END, ABC_START, MUSIC_START, SongRequest, token_prefixes

# 从同目录的 common.py 拿常量（. 表示"当前包"）
from .common import CONTEXT, CORPUS, FEATS, MERT_DIM, WIN, held

# 每首歌的目录里必须齐备的 6 个文件。少任何一个，这首歌就不合格（下面会报错）。
REQUIRED = ("prefix.npy", "abc_tokens.npy", "score.abc", "latent.npy", "semantic.npy", "request.json")


# @dataclass(frozen=True)：装饰器。作用是自动生成 __init__ 等方法；
#   frozen=True 表示"创建后不许改"（防止训练中途不小心改掉目录表）。
@dataclass(frozen=True)
class Track:
    # 一个小"卡片"，记录一首歌的三项基本信息：
    pid: str         # 曲目编号（就是目录名，如 "1234"）
    frames: int      # 这首歌有多少帧（时长）
    prefix_len: int  # 它的文本前缀有多少个 token（决定占用多少上下文长度）


def build_index(root: str = CORPUS, feats: str = FEATS, win: int = WIN, verbose: bool = True) -> dict[str, Track]:
    """Scan the corpus and validate the invariants the trainer relies on."""
    # 函数作用：扫描整个数据集目录，逐首检查数据是否合规，返回 {pid: Track} 字典。
    # 参数都有默认值，所以平时直接 build_index() 就能调。
    #   root   数据集目录（默认用 common.py 里的 CORPUS）
    #   feats  特征目录
    #   win    窗口长度（默认 512）
    #   verbose 是否打印进度信息
    # 返回值类型注解 dict[str, Track]：key 是 pid 字符串，value 是上面那个 Track 卡片。
    t0 = time.time()
    # 列出数据集目录下所有子目录名（= 所有歌的 pid），排序，跳过以 "." 开头的（隐藏文件）。
    #   __import__("os") 是"临时导入 os"的偷懒写法，效果等同文件顶部 import os，
    #   这里这么写只是为了少一行。listdir 返回目录下所有名字的列表。
    #   (p for p in ... if ...) 是"生成器表达式"，和列表推导式一样，
    #   只不过它不立刻把结果算出来存进列表，而是一个一个往外吐（省内存）。
    #   sorted(...) 把这些名字按字典序排好 —— 排序很重要：
    #   后面所有"取第 N 首歌"（如 sorted(index)[1234]）都依赖这个固定顺序，
    #   顺序固定，实验才能复现。
    pids = sorted(p for p in __import__("os").listdir(root) if not p.startswith("."))
    # 准备一个空字典，最后返回它。类型注解只是给人看的提示。
    index: dict[str, Track] = {}
    # 逐首歌检查
    for pid in pids:
        # 这首歌的目录路径
        d = f"{root}/{pid}"
        # 逐个检查 6 个必需文件在不在
        for name in REQUIRED:
            if not __import__("os").path.exists(f"{d}/{name}"):
                # 缺文件 → 立刻抛异常。宁可开跑前就报错，
                # 也不要训练到一半才因为数据缺失而崩溃。
                raise FileNotFoundError(f"{pid}: missing {name}")
        # 用 mmap 打开三个 .npy（只记地址，不真读内容）
        sem = np.load(f"{d}/semantic.npy", mmap_mode="r")
        lat = np.load(f"{d}/latent.npy", mmap_mode="r")
        pre = np.load(f"{d}/prefix.npy", mmap_mode="r")
        feat = np.load(f"{feats}/{pid}.npy", mmap_mode="r")
        # 形状检查 1：semantic 必须是一维数组（[帧数]），
        #   latent 必须是二维且第二维是 64（[帧数, 64]）。
        #   ndim 是"几维"的意思。
        if sem.ndim != 1 or lat.ndim != 2 or lat.shape[1] != 64:
            raise ValueError(f"{pid}: bad semantic/latent shapes {sem.shape} {lat.shape}")
        # n：这首歌的总帧数
        n = sem.shape[0]
        # 形状检查 2：latent 的帧数必须和 semantic 的帧数一样（两者要逐帧对齐）
        if lat.shape[0] != n:
            raise ValueError(f"{pid}: latent frames {lat.shape[0]} != semantic {n}")
        # 形状检查 3：特征文件有两种可能的形状，都要接受：
        #   三维 [4, 帧数, 1024] —— 存了 MERT 的 4 个层，我们只用第 4 个（索引 3，即 layer 20）
        #   二维 [帧数, 1024]     —— 已经只存了要用的那一层
        if feat.ndim == 3:
            if feat.shape[0] != 4 or feat.shape[1] != n or feat.shape[2] != MERT_DIM:
                raise ValueError(f"{pid}: bad feature shape {feat.shape}")
        elif feat.ndim != 2 or feat.shape != (n, MERT_DIM):
            # elif = "else if"：不是三维，那就必须是二维且形状完全等于 (帧数, 1024)
            raise ValueError(f"{pid}: bad feature shape {feat.shape}")
        # 长度检查：帧数必须不少于一个窗口（512），否则连一个训练样本都切不出来
        if n < win:
            raise ValueError(f"{pid}: only {n} frames (< window {win})")
        # 前缀格式检查：前缀最后两个 token 必须是 [ABC_END, MUSIC_START]，
        #   也就是"乐谱块结束、音乐开始"。pre[-2] 是倒数第 2 个，pre[-1] 是倒数第 1 个。
        if pre.shape[0] < 4 or int(pre[-2]) != ABC_END or int(pre[-1]) != MUSIC_START:
            raise ValueError(f"{pid}: prefix does not end with [ABC_END, MUSIC_START]")
        # 再往前一个 token（pre[-3]）必须是正常的文本 token：编号在 [0, 151643) 之间。
        #   151643 是 Qwen 文本词表的大小。如果它跑到这个范围外，
        #   说明乐谱块里混进了不该有的东西。
        if int(pre[-3]) < 0 or int(pre[-3]) >= 151643:
            raise ValueError(f"{pid}: last ABC token escaped the text vocabulary")
        # 前缀的第一个 token 必须是 151643（EOD，end-of-document 标记）
        if int(pre[0]) != 151643:
            raise ValueError(f"{pid}: prefix does not start with EOD")
        # 上下文长度检查（很重要！）：
        #   一次前向要用的 token 总数 = 前缀长度 + 窗口 512 + 1（MUSIC_END）
        #                        + (512 + 2)（NAR 阶段的行：latent 起始 + 512 帧 + latent 结束）
        #   这个总数不能超过模型上限 CONTEXT（24576），否则会越界。
        #   注意：这一行只做"最长前缀"的粗略检查（用 win 而不是实际用到的窗口），
        #   selftest 的 check h 做的也是同一件事。
        if pre.shape[0] + win + 1 + (win + 2) > CONTEXT:
            raise ValueError(f"{pid}: prefix {pre.shape[0]} + window overflows the {CONTEXT} context")
        # 全部检查通过 → 把这首歌登记进目录表。
        #   int(n) 和 int(pre.shape[0]) 是把 numpy 的整数转成 Python 原生整数（更干净）。
        index[pid] = Track(pid, int(n), int(pre.shape[0]))
    # verbose=True 时打印一行汇总
    if verbose:
        # 数一下有多少首是验证集（held() 返回 True 的）
        n_val = sum(held(p) for p in pids)
        # sum(生成器)：把 True 当 1、False 当 0 加起来，就等于"有多少首是 True"。
        #   flush=True：立刻刷到屏幕上，否则在后台跑时日志会被憋在缓冲区里看不到。
        print(f"index: {len(index)} tracks ({len(index) - n_val} train / {n_val} val) in {time.time() - t0:.1f}s", flush=True)
    return index


class Prefixes:
    """Per-(pid, cot) AR prefix ids.

    `full` is the corpus `prefix.npy` verbatim — bit-exact with what generated the
    latent. `off` is rebuilt from request.json exactly like joint.py:368-370.
    """

    # 这个类负责"按需取某首歌的文本前缀 token 序列"，并带缓存。
    #
    # 【先解释 cot 是什么】
    #   cot = chain-of-thought（思维链）。在这篇代码里它只有两个取值：
    #     "full"：前缀里包含完整条件 —— 歌词 + 风格 + 乐谱(ABC) + 指令
    #     "off" ：前缀里把乐谱(ABC)那一块删掉 —— 这是对照组（control）
    #   整个实验的核心问题就是：加了乐谱到底有没有用？
    #   所以要跑两组完全相同的训练，只在这一个地方不同：
    #     full 组（带乐谱） vs off 组（不带乐谱），
    #   代码里管每一组叫一个 "arm"（一条实验臂 / 一种配置）。
    #
    # 【docstring 的意思】
    #   full 直接用数据集里现成的 prefix.npy —— 和当初生成 latent 时用的前缀一模一样。
    #   off 是用 request.json 里的歌词风格重新拼出来的，规则照抄社区版 joint.py:368-370。

    def __init__(self, tok):
        # 构造函数。tok 是分词器（tokenizer）：把文字变成 token 编号的工具。
        self.tok = tok
        # 缓存字典：key 是 (pid, cot) 二元组，value 是 token 编号列表。
        #   下划线开头表示"内部使用，外面别直接动"。
        self._cache: dict[tuple[str, str], list[int]] = {}

    def get(self, pid: str, cot: str) -> list[int]:
        # 函数作用：返回 pid 这首歌在 cot 配置下的前缀 token 编号列表。
        key = (pid, cot)
        # 缓存里还没有这个 key 的话，才去真正计算（if not in ... 的意思）
        if key not in self._cache:
            if cot == "full":
                # full：直接读数据集里现成的 prefix.npy，np.load 读出来是 numpy 数组，
                #   外面套一层列表推导式，把每个元素转成 Python 的 int。
                ids = [int(v) for v in np.load(f"{CORPUS}/{pid}/prefix.npy")]
            elif cot == "off":
                # off：读 request.json（里面有 style 风格、lyrics 歌词、seed 种子），
                #   重新拼一个"不带乐谱"的 SongRequest，再交给 token_prefixes() 转成 token。
                r = json.load(open(f"{CORPUS}/{pid}/request.json"))
                # 注意这里 cot="off" 是写死的（不管外面传进来的是啥），
                #   这正是 off 组和 full 组唯一的差别所在。
                ids = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="off",
                                                 seed=r["seed"], id=pid), self.tok)
            else:
                # 传了别的值 → 说明调用方写错了，直接报错（!r 会把值连同引号一起打印，便于调试）
                raise ValueError(f"cot must be off or full, got {cot!r}")
            # 缓存上限：超过 512 条就整个清空。
            #   为什么要有上限：每条前缀可能有几千个 token，
            #   训练时随机抽歌，缓存会越攒越多，攒太多占内存。
            #   这里选了最简单粗暴的办法"满了就全清"（而不是淘汰最久没用的），
            #   因为清空后重建的开销不大。
            if len(self._cache) > 512:
                self._cache.clear()
            # 存进缓存
            self._cache[key] = ids
        # 返回缓存里的结果（注意：不管刚才是算出来的还是缓存里现成的，都走这一句返回）
        return self._cache[key]


def shift_abc(prefix: list[int], frac: float = 0.5) -> list[int]:
    """Circularly shift the ABC block of a `cot=full` prefix (diagnostic only)."""
    # 函数作用：把前缀里的"乐谱块"内容循环移位一半。
    #   这是诊断用的：乐谱内容被打乱了，但长度没变。
    #   用途：看模型对乐谱的"内容"到底敏感不敏感（探针脚本 probe_conditioning.py 会用）。
    #   循环移位（circular shift）意思是：把列表从中间切开，前后两半对调。
    #     比如 [1,2,3,4] 移位一半 → [3,4,1,2]
    #
    # prefix.index(ABC_START)：找到 ABC_START 这个 token 在列表里第一次出现的位置 i
    # prefix.index(ABC_END)  ：找到 ABC_END 第一次出现的位置 j
    i, j = prefix.index(ABC_START), prefix.index(ABC_END)
    # 取出夹在 i 和 j 之间的那一段（真正的乐谱内容），不含两端的标记：
    #   [i+1:j] 是切片，意思是"从第 i+1 个取到第 j-1 个"（包左不包右）
    abc = prefix[i + 1:j]
    # k：要从哪里切开。默认 frac=0.5 就是"切一半"。
    #   int(len(abc) * 0.5) 算出下标；% max(1, len(abc)) 是为了防止下标越界
    #   （列表长度至少按 1 算，len(abc) 为 0 时也不会除零报错）。
    k = int(len(abc) * frac) % max(1, len(abc))
    # 重新拼接：前半段（到 ABC_START 为止，含 ABC_START）
    #         + 乐谱的后半段 abc[k:]
    #         + 乐谱的前半段 abc[:k]
    #         + 从 ABC_END 开始的剩余部分 prefix[j:]（含 ABC_END）
    # 顺序被打乱了，但总长度一个 token 都没变 —— 这正是诊断需要的"控制变量"。
    return prefix[:i + 1] + abc[k:] + abc[:k] + prefix[j:]


# ── instance-norm statistics ────────────────────────────────────────────────
# 上面这行是"分节标题"注释，告诉你下面这一段讲的是"逐曲归一化统计量"。
#
# 【什么是 instance norm（逐曲归一化）】
#   MERT 特征在不同歌曲之间差异很大（有的歌响、有的歌轻），
#   直接喂给模型，模型会被"整体音量"这种无关因素干扰。
#   做法：对每一首歌，把它所有帧、每个维度算一个均值和标准差，
#   然后 (x - 均值) / 标准差，把这首歌变成"均值为 0、标准差为 1"。
#   因为是"每首歌各自算各自的"，所以叫 instance（实例/个体）norm。
#   逐曲统计需要把整首歌扫一遍，比较慢，所以只算一次、存成文件、以后直接读。

def build_stats(pids: list[str], path: str, feats: str = FEATS, verbose: bool = True) -> None:
    """Whole-track per-dimension mean/std of MERT layer 20, matching joint.py:201-205."""
    # 函数作用：对 pids 里每一首歌，算 MERT 第 20 层特征每个维度的均值和标准差，
    #   全部存成一个 .npz 文件（path）。算法照抄社区版 joint.py:201-205。
    t0 = time.time()
    # 预先分配好三张大表（比在循环里一个个 append 快）：
    #   mean：每首歌一行、每行 1024 个数（每个维度的均值）
    #   std ：形状同上（每个维度的标准差）
    #   n    ：每首歌一个数（帧数）
    mean = np.zeros((len(pids), MERT_DIM), np.float32)
    std = np.zeros_like(mean)
    n = np.zeros(len(pids), np.int32)
    # enumerate：同时给出"第几个"（i）和"值"（pid）
    for i, pid in enumerate(pids):
        # 读这首歌的特征，取第 4 个层（索引 3 = layer 20），转成 float32。
        #   np.load(..., mmap_mode="r")[3] 先 mmap 打开，再切出第 3 层；
        #   np.asarray(..., dtype=np.float32) 真正把数据读进内存并转成 32 位浮点。
        x = np.asarray(np.load(f"{feats}/{pid}.npy", mmap_mode="r")[3], dtype=np.float32)
        # 一次性算三个数：
        #   x.mean(0)：沿第 0 维（帧）求平均 → 得到 [1024]，每个维度一个均值
        #   x.std(0) ：沿第 0 维求标准差  → 得到 [1024]
        #   len(x)    ：帧数
        #   注意这是"元组赋值"：左边三个变量一次接收右边三个值
        mean[i], std[i], n[i] = x.mean(0), x.std(0), len(x)
        # 每处理完 500 首打印一次进度（(i+1) 是因为 i 从 0 开始）
        if verbose and (i + 1) % 500 == 0:
            print(f"stats {i + 1}/{len(pids)} {time.time() - t0:.0f}s", flush=True)
    # 先写到临时文件，再改名覆盖正式文件。
    #   为什么：万一写到一半机器挂了，正式文件还是完整的旧版本，不会留下半截坏文件。
    #   （np.savez 会自动在文件名末尾补 .npz，所以临时文件名要自己带上 .npz）
    tmp = path + ".tmp.npz"
    # savez：把若干个数组打包存成一个 .npz 文件（npz = numpy zip），可以给每个数组起名字
    np.savez(tmp, pids=np.array(pids), mean=mean, std=std, n=n)
    # os.replace：原子地改名（把临时文件变成正式文件）
    __import__("os").replace(tmp, path)
    if verbose:
        print(f"stats written {path} ({time.time() - t0:.0f}s)", flush=True)


class Stats:
    # 一个小"查询器"：把上面那个 .npz 里的三张表包起来，提供"按 pid 查均值/标准差"的接口。
    def __init__(self, pids, mean, std, n):
        self.pids = list(pids)
        self.mean, self.std, self.n = mean, std, n
        # 建立 pid → 行号 的映射表，之后查某首歌就能 O(1) 找到它在表里的第几行
        self._row = {p: i for i, p in enumerate(self.pids)}

    def of(self, pid: str):
        # 返回 pid 这首歌的 (均值, 标准差)，各是 [1024] 的数组
        i = self._row[pid]
        return self.mean[i], self.std[i]


def load_stats(index: dict[str, Track], path: str, feats: str = FEATS, check: int = 5) -> Stats:
    # 函数作用：读缓存的统计量文件，并"验货"，确认它和现在的数据集对得上。
    #   为什么必须验：统计量是提前算好的，如果之后数据集换了/补了歌，
    #   缓存就对不上了，用错了会让训练结果莫名其妙地差，而且很难查。
    #   三重检查：① 歌的名单一致 ② 每首歌帧数一致 ③ 随机抽 5 首现场重算对比
    # 读 .npz 文件（np.load 读 npz 得到一个可以按键取数组的对象）
    z = np.load(path)
    # 用文件里的内容构造 Stats 对象
    st = Stats([str(p) for p in z["pids"]], z["mean"], z["std"], z["n"])
    # 当前数据集里所有 pid（排序后）
    pids = sorted(index)
    # 检查 ①：名单必须一模一样（顺序也要一样）
    if st.pids != pids:
        raise ValueError("stats cache does not match the current corpus index; rebuild with --build-stats")
    # 检查 ②：逐首核对帧数
    for p in pids:
        if int(st.n[st._row[p]]) != index[p].frames:
            raise ValueError(f"stats cache frame count mismatch for {p}; rebuild with --build-stats")
    # 检查 ③：固定随机种子抽 5 首，现场重算 mean/std，和缓存里比"完全相等"
    rng = np.random.default_rng(0)
    for p in rng.choice(pids, size=min(check, len(pids)), replace=False):
        # replace=False 表示"不放回抽样"，抽到的不会重复
        x = np.asarray(np.load(f"{feats}/{p}.npy", mmap_mode="r")[3], dtype=np.float32)
        i = st._row[p]
        # np.array_equal：两个数组形状相同且每个元素都相等（比"约等于"更严格）
        if not (np.array_equal(x.mean(0), st.mean[i]) and np.array_equal(x.std(0), st.std[i])):
            raise ValueError(f"stats cache disagrees with a fresh pass on {p}; rebuild with --build-stats")
    return st


# ── window readers ──────────────────────────────────────────────────────────
# 这一段是"取窗口"的小函数们 —— 训练循环每一步都要调。

# @lru_cache(maxsize=64)：装饰器，给下面的函数加缓存，最多记 64 个结果。
#   意思是"同样的 (pid, feats) 第二次来，直接返回上次打开的那个 mmap 对象"，
#   不用再打开一遍文件（省下系统调用和时间）。
#   名字里的 lru = least recently used（最近最少使用）：超过 64 个时淘汰最久没用的。
@lru_cache(maxsize=64)
def _feats(pid: str, feats: str = FEATS):
    # 打开某首歌的特征文件（mmap 方式，不真读）
    return np.load(f"{feats}/{pid}.npy", mmap_mode="r")


@lru_cache(maxsize=64)
def _latent(pid: str, root: str = CORPUS):
    # 打开某首歌的 latent 文件（[帧数, 64]）
    return np.load(f"{root}/{pid}/latent.npy", mmap_mode="r")


@lru_cache(maxsize=64)
def _semantic(pid: str, root: str = CORPUS):
    # 打开某首歌的语义 token 文件（[帧数]）
    return np.load(f"{root}/{pid}/semantic.npy", mmap_mode="r")


def _layer20(pid: str, feats: str = FEATS) -> np.ndarray:
    # 取出"第 20 层"特征。兼容两种存法：
    a = _feats(pid, feats)
    # 如果是三维 [4, 帧数, 1024] → 取 a[3]（第 4 个层，索引从 0 数）；
    # 如果是二维 [帧数, 1024]   → 本身就是那一层，直接返回。
    # 这个写法叫"条件表达式"：A if 条件 else B
    return a[3] if a.ndim == 3 else a


def feat_window(pid: str, s: int, win: int, stats: Stats) -> np.ndarray:
    """[win, 1024] fp32, instance-normalised with the fp16 round-trip joint.py applies."""
    # 函数作用：取 pid 这首歌从第 s 帧开始、win 帧长的特征，做逐曲归一化。
    #   返回 [win, 1024] 的 float32 数组。s = start（起始帧）。
    # 从缓存里查这首歌的均值和标准差
    mean, std = stats.of(pid)
    # 切片 [s:s+win] 取出这一段，转成 float32。
    #   注意切片在 mmap 上只真正读这一小段数据。
    x = np.asarray(_layer20(pid)[s:s + win], dtype=np.float32)
    # 归一化：(x - 均值) / (标准差 + 1e-5)
    #   + 1e-5 是为了防止标准差恰好为 0 时除零。
    # 后面两个 .astype 的"往返"（fp32 → fp16 → fp32）是故意做的：
    #   社区版训练 head 时特征是存成 fp16（16 位浮点）的，
    #   这里先转 fp16 再转回 fp32，等于把 fp16 的精度损失也"复制"了一遍，
    #   这样喂给 head 的数值和社区版完全一致，不会因为精度差异导致结果对不上。
    return ((x - mean) / (std + 1e-5)).astype(np.float16).astype(np.float32)


def feat_track(pid: str, stats: Stats) -> np.ndarray:
    # 同上，但不切窗口 —— 整首歌的特征都取出来并归一化。
    #   用途：渲染整首歌时（train_abcflow.py 的 render）要用。
    mean, std = stats.of(pid)
    x = np.asarray(_layer20(pid), dtype=np.float32)
    return ((x - mean) / (std + 1e-5)).astype(np.float16).astype(np.float32)


def latent_window(pid: str, s: int, win: int) -> np.ndarray:
    # 取 latent 窗口：返回 [win, 64] float32
    return np.asarray(_latent(pid)[s:s + win], dtype=np.float32)


def sem_window(pid: str, s: int, win: int) -> np.ndarray:
    # 取语义 token 窗口：返回 [win] int64（整数数组，因为是 token 编号）
    return np.asarray(_semantic(pid)[s:s + win], dtype=np.int64)


def ce_batch(tracks: list[Track], rng, mb: int, win: int, stats: Stats):
    """Community `mbatch`: random track, random window, no padding (all tracks >= win)."""
    # 函数作用：给"CE 损失"那一项准备一个 batch（一次 mb 条样本）。
    #   CE = cross entropy（交叉熵）：就是"分类对不对"的常规损失，
    #   这里的任务是"看着特征预测正确的语义 token"。
    #   注意它和 flow loss 用的是不同的数据：flow loss 每步只用 1 条，CE 用 mb 条（默认 16）。
    # docstring 意思：照社区版 mbatch 的做法 —— 随机抽歌、随机抽窗口、不用补齐，
    #   因为 build_index 已经保证每首歌都至少有一个窗口长。
    xs, ys = [], []
    # 循环 mb 次，每次抽一条样本
    for _ in range(mb):
        # _ 是"我不关心这个变量"的惯用写法
        # 从训练曲目列表里随机抽一首歌
        tr = rng.choice(tracks)
        # 在这首歌里随机抽一个起始帧 s。
        #   randrange(0, N) 会在 [0, N) 里取；这里 N = 帧数 - 窗口 + 1，
        #   这样 s + win 最多刚好等于帧数，窗口不会超出歌的结尾。
        s = rng.randrange(0, tr.frames - win + 1)
        # 特征（输入）和语义 token（答案）取自同一个窗口 —— 必须是同一段，否则就答非所问
        xs.append(feat_window(tr.pid, s, win, stats))
        ys.append(sem_window(tr.pid, s, win))
    # np.stack：把 mb 个形状相同的数组叠成一个大数组。
    #   返回两个大数组：特征 [mb, win, 1024] 和 答案 [mb, win]。
    #   这个函数返回的是"元组"（两个值），调用方一般写成 xb, yb = ce_batch(...)
    return np.stack(xs), np.stack(ys)


def eval_windows(track: Track, win: int = WIN) -> list[int]:
    """Fixed window starts (joint_v6.py:224 clamps so the window stays inside the track)."""
    # 函数作用：给一首歌挑出 3 个"固定的"评估窗口起点（25%、50%、75% 处）。
    #   为什么固定：评估要可比较 —— 每次评估都看同样的 3 段，
    #   这样指标的变化才能归因于模型变好了，而不是"这次抽到的片段恰好简单"。
    n = track.frames
    # 对 f ∈ (0.25, 0.5, 0.75)：
    #   int(n * f)     歌曲 25%/50%/75% 处的帧号
    #   min(..., n-win) 把起点往回夹一夹，保证窗口末尾不超出歌曲结尾（clamp = 钳制）
    # 整体是一个列表推导式：生成 3 个起点
    return [min(int(n * f), n - win) for f in (0.25, 0.5, 0.75)]
