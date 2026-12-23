#!/usr/bin/env python
"""Fine-tune the community head so a frozen stock NAR renders the VAE latent
under the *full* prefix (lyrics + genres + ABC + head tokens).

`--cot off` rebuilds the community conditioning (ABC dropped, joint.py:368-370)
as the control arm; same init, seed, data order and eval windows keep the two
arms paired per sample.

    python training2/train_abcflow.py --name abcfull_s0 --cot full --steps 3000

Measured premise (FINDINGS.md): with tokens as good as the v9 head's, the frozen
NAR does not read the ABC at all — semantic tokens are already a sufficient
statistic for it — so the two arms are indistinguishable from this init.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from yue2.protocol import CODEC_OFFSET

from abcflow.common import CORPUS, VOCAB, WIN, WORK, held, snapshot
from abcflow.data import (Prefixes, build_index, build_stats, ce_batch, eval_windows, feat_track,
                          feat_window, latent_window, load_stats, sem_window, shift_abc)
from abcflow.metrics import audio_metrics, repeat_rate, token_acc, unique_ratio
from abcflow.narflow import (Neighbors, flow_loss, load_head, load_model, nar_velocity, predict,
                             prefix_kv, save_head, soft_ce, st_embed, tail_ar)

TS = (0.2, 0.5, 0.8)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--cot", choices=("off", "full"), default="full")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--win", type=int, default=WIN)
    p.add_argument("--mb", type=int, default=16)
    p.add_argument("--lam-flow", type=float, default=1.0)
    p.add_argument("--lam-ce", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--init", default="/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors")
    p.add_argument("--out", default=None)
    p.add_argument("--stats", default=f"{WORK}/cache/instnorm_stats.npz")
    p.add_argument("--build-stats", action="store_true")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tracks", type=int, default=4)
    p.add_argument("--eval-ce-batches", type=int, default=24)
    p.add_argument("--smoke", action="store_true", help="20 steps, 8+2 longest-prefix tracks, one eval")
    p.add_argument("--render-pid", default=None, help="render this track (head + oracle) after training")
    p.add_argument("--trace", action="store_true", help="record per-step sample keys to trace.json (arm pairing)")
    p.add_argument("--diag-abc-shift", action="store_true",
                   help="also evaluate the oracle with the ABC block circularly shifted by half")
    return p.parse_args()


class Run:
    def __init__(self, args):
        self.args = args
        self.dev = "cuda"
        self.win = args.win
        if args.smoke:
            args.steps, args.eval_tracks, args.eval_ce_batches = 20, 2, 2
            args.eval_every = args.steps
        self.out = args.out or (f"{WORK}/runs/smoke_{args.cot}" if args.smoke else f"{WORK}/runs/{args.name}")
        os.makedirs(self.out, exist_ok=True)
        torch.backends.cuda.matmul.allow_tf32 = True

        self.index = build_index()
        pids = sorted(self.index)
        train = [self.index[p] for p in pids if not held(p)]
        val = [self.index[p] for p in pids if held(p)]
        if args.smoke:  # longest prefixes: worst-case step time and memory
            by_len = lambda tr: -tr.prefix_len
            train, val = sorted(train, key=by_len)[:8], sorted(val, key=by_len)[:2]
        self.train_tracks, self.val_tracks = train, val  # not self.train: that would shadow train()

        if args.build_stats or not os.path.exists(args.stats):
            build_stats(pids, args.stats)
        self.stats = load_stats(self.index, args.stats)

        self.model, self.tok = load_model(self.dev)
        self.ecodec = self.model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
        self.head = load_head(args.init, self.dev)
        self.head.requires_grad_(True)
        self.nb = Neighbors(self.dev, args.tau)
        self.prefixes = Prefixes(self.tok)
        self.opt = torch.optim.AdamW(
            [{"params": list(self.head.parameters()), "lr": args.lr, "weight_decay": args.wd}],
            betas=(0.9, 0.95))
        self.base_lr = args.lr
        self.rng = random.Random(args.seed)
        self.beta = np.random.default_rng(args.seed)
        self.gen = torch.Generator(device="cpu").manual_seed(args.seed)
        self.trace = [] if args.trace else None
        self.log = open(f"{self.out}/train.log", "a")
        json.dump(vars(args), open(f"{self.out}/args.json", "w"), indent=1)
        print(f"{args.name}: cot={args.cot} steps={args.steps} train {len(train)} val {len(val)} "
              f"win {self.win} mb {args.mb} out {self.out}", flush=True)

    def say(self, msg: str) -> None:
        print(msg, flush=True)
        self.log.write(msg + "\n")
        self.log.flush()

    # ── eval ────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self) -> dict:
        """Fixed windows / t / noise: flow MSE of the head's tokens vs the true tokens."""
        a = self.args
        self.head.eval()
        acc = {t: [0.0, 0.0, 0.0] for t in TS}  # oracle, head, oracle with shifted ABC
        reps, n = [], 0
        for tr in self.val_tracks[:a.eval_tracks]:
            ids = self.prefixes.get(tr.pid, a.cot)
            pkv = prefix_kv(self.model, torch.tensor(ids, device=self.dev))
            pkv_s = prefix_kv(self.model, torch.tensor(shift_abc(ids), device=self.dev)) if a.diag_abc_shift else None
            for i, s in enumerate(eval_windows(tr, self.win)):
                x = torch.tensor(feat_window(tr.pid, s, self.win, self.stats)[None], device=self.dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    idx = self.head(x)[0].float().argmax(-1)
                reps.append(repeat_rate(idx.cpu().numpy()))
                noise = torch.randn(self.win, 64, generator=torch.Generator(device="cpu").manual_seed(123 + i)).to(self.dev)
                x1 = torch.tensor(latent_window(tr.pid, s, self.win), device=self.dev)
                y = torch.tensor(sem_window(tr.pid, s, self.win), device=self.dev)
                caches = [tail_ar(self.model, self.ecodec[y], pkv), tail_ar(self.model, self.ecodec[idx], pkv)]
                if pkv_s is not None:
                    caches.append(tail_ar(self.model, self.ecodec[y], pkv_s))
                for t in TS:
                    xt, tgt = t * noise + (1 - t) * x1, noise - x1
                    for j, cache in enumerate(caches):  # by index: `slot += ...` would rebind a float
                        acc[t][j] += F.mse_loss(nar_velocity(self.model, cache, xt, t).float(), tgt).item()
                n += 1
        for t in TS:
            acc[t] = [v / n for v in acc[t]]

        rng = random.Random(1234)
        t1 = t5 = tn = tot = 0
        ces = []
        for _ in range(a.eval_ce_batches):
            xb, yb = ce_batch(self.val_tracks, rng, a.mb, self.win, self.stats)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = self.head(torch.tensor(xb, device=self.dev))
            yb = torch.tensor(yb, device=self.dev)
            b1, b5, bn, k = token_acc(lg, yb, self.nb.idx)
            t1, t5, tn, tot = t1 + b1, t5 + b5, tn + bn, tot + k
            ces.append(soft_ce(lg, yb, self.nb, a.alpha).item())
        self.head.train()
        mean = lambda i: float(np.mean([acc[t][i] for t in TS]))
        return {
            "flow_head": mean(1), "flow_oracle": mean(0),
            "flow_shift": mean(2) if a.diag_abc_shift else float("nan"),
            "per_t": {str(t): {"oracle": acc[t][0], "head": acc[t][1], "shift": acc[t][2]} for t in TS},
            "top1": t1 / tot, "top5": t5 / tot, "top1_or_nbr": tn / tot,
            "ce": float(np.mean(ces)),
            "repeat": float(np.mean(reps)),
        }

    def score(self, e: dict) -> float:
        """Validation value of the training objective — what `head_best.pt` is selected on.

        `flow_head` alone is not enough: under the full prefix the frozen NAR renders
        almost as well from wrong tokens as from right ones, and flow-only steps
        lower the MSE while destroying top1, so selecting on flow_head alone would
        happily pick the most collapsed head.
        """
        return self.args.lam_flow * e["flow_head"] + self.args.lam_ce * e["ce"]

    def eval_line(self, step: int, e: dict, secs: float) -> str:
        gap = e["flow_head"] - e["flow_oracle"]
        parts = [f"EVAL step {step} flow head {e['flow_head']:.4f} oracle {e['flow_oracle']:.4f} "
                 f"gap {gap:+.4f} ratio {e['flow_head'] / e['flow_oracle']:.4f}"]
        parts += [f"t={t} h{ e['per_t'][str(t)]['head']:.4f}/o{e['per_t'][str(t)]['oracle']:.4f}" for t in TS]
        if self.args.diag_abc_shift:
            parts.append(f"abc_shift {e['flow_shift']:.4f}")
        parts.append(f"top1 {e['top1']:.4f} top5 {e['top5']:.4f} nbr {e['top1_or_nbr']:.4f} "
                     f"ce {e['ce']:.3f} repeat {e['repeat']:.3f} obj {self.score(e):.4f} {secs:.0f}s")
        return " | ".join(parts)

    # ── training ────────────────────────────────────────────────────────────
    def train(self) -> dict:
        a = self.args
        self.head.train()
        e0 = self.evaluate()
        self.say(self.eval_line(0, e0, 0.0))
        best, best_flow = self.score(e0), e0["flow_head"]
        save_head(self.head, f"{self.out}/head_best.pt", self.cfg("best"))
        t0 = time.time()
        for st in range(1, a.steps + 1):
            mult = min(1.0, st / a.warmup) * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * st / a.steps)))
            for g in self.opt.param_groups:
                g["lr"] = self.base_lr * mult

            tr = self.rng.choice(self.train_tracks)
            s = self.rng.randrange(0, tr.frames - self.win + 1)
            t = float(np.clip(self.beta.beta(2, 2), 0.05, 0.95))
            noise = torch.randn(self.win, 64, generator=self.gen).to(self.dev)
            x1 = torch.tensor(latent_window(tr.pid, s, self.win), device=self.dev)
            ids = torch.tensor(self.prefixes.get(tr.pid, a.cot), device=self.dev)
            x = torch.tensor(feat_window(tr.pid, s, self.win, self.stats)[None], device=self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = self.head(x)[0]
            emb, _ = st_embed(lg, self.ecodec)
            ln = flow_loss(self.model, ids, emb, x1, t, noise)

            xb, yb = ce_batch(self.train_tracks, self.rng, a.mb, self.win, self.stats)
            if self.trace is not None:
                self.trace.append([tr.pid, s, zlib.crc32(xb.tobytes()), zlib.crc32(yb.tobytes())])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc = soft_ce(self.head(torch.tensor(xb, device=self.dev)), torch.tensor(yb, device=self.dev),
                             self.nb, a.alpha)

            self.opt.zero_grad(set_to_none=True)
            (a.lam_flow * ln).backward()
            (a.lam_ce * lc).backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), a.clip)
            self.opt.step()

            if st <= 3 or st % 25 == 0:
                dt = (time.time() - t0) / st
                print(f"step {st} nar {ln.item():.4f} ce {lc.item():.3f} {dt:.3f}s/step "
                      f"{time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)
            if st % a.eval_every == 0 or st == a.steps:
                e = self.evaluate()
                self.say(self.eval_line(st, e, time.time() - t0))
                if self.score(e) < best:
                    best, best_flow = self.score(e), e["flow_head"]
                    save_head(self.head, f"{self.out}/head_best.pt", self.cfg("best"))
        save_head(self.head, f"{self.out}/head_last.pt", self.cfg("last"))
        if self.trace is not None:
            json.dump(self.trace, open(f"{self.out}/trace.json", "w"))
        return {"start": e0, "best_score": best, "best_flow_head": best_flow,
                "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                "seconds": time.time() - t0, "steps": a.steps}

    def cfg(self, tag: str) -> dict:
        a = self.args
        return {"name": a.name, "tag": tag, "cot": a.cot, "steps": a.steps, "seed": a.seed,
                "instnorm": True, "vocab": VOCAB, "win": self.win}

    # ── render ──────────────────────────────────────────────────────────────
    def render(self, pid: str) -> dict:
        """Head tokens vs the true tokens through the stock NAR + VAE, both scored against audio.flac."""
        import soundfile as sf
        from yue2.modeling_vae import YuE2VAE
        from yue2.nar import synthesize

        self.head.load_state_dict(torch.load(f"{self.out}/head_best.pt", map_location=self.dev)["model"])
        self.head.eval()
        toks = predict(self.head, feat_track(pid, self.stats), self.dev)
        req = json.load(open(f"{CORPUS}/{pid}/request.json"))
        gen = json.load(open(f"{CORPUS}/{pid}/config.json"))
        ids = self.prefixes.get(pid, self.args.cot)
        true = [int(v) for v in np.load(f"{CORPUS}/{pid}/semantic.npy")]
        ref, _ = sf.read(f"{CORPUS}/{pid}/audio.flac", dtype="float32")
        ref = torch.from_numpy(ref.T.copy())
        torch.cuda.empty_cache()  # the decoder goes on top of a ~20 GB training peak
        vae = YuE2VAE.from_pretrained(snapshot("YuE2-Vae"), decoder_only=True, device=self.dev,
                                      local_files_only=True)
        out = {}
        for tag, codec in (("head", toks), ("oracle", true)):
            with torch.inference_mode():
                z = synthesize(self.model, ids, [int(v) for v in codec], int(req["seed"]),
                               steps=gen["generation"]["ode_steps"]).float().cpu()
                audio = vae.decode_tiled(z.T[None].contiguous(), core_frames=gen["vae_core_frames"],
                                         halo_frames=gen["vae_halo_frames"], output_device="cpu")
            wav = audio[0].float().clamp(-1, 1)
            sf.write(f"{self.out}/{tag}_{pid}.flac", wav.T.numpy(), 48000, subtype="PCM_24")
            out[tag] = audio_metrics(wav, ref)
            out[tag].update(unique=unique_ratio(codec), repeat=repeat_rate(codec))
        del vae
        torch.cuda.empty_cache()
        return out


def main():
    args = parse()
    run = Run(args)
    res = run.train()
    print(f"RESULT {args.name}: best flow_head {res['best_flow_head']:.4f} "
          f"(start {res['start']['flow_head']:.4f}) {res['seconds']:.0f}s "
          f"peak {res['peak_gib']:.1f}G", flush=True)
    if args.render_pid:
        r = run.render(args.render_pid)
        for tag, m in r.items():
            run.say(f"RENDER {args.render_pid} {tag}: " + " ".join(f"{k} {v:.4f}" for k, v in m.items()))
        res["render"] = r
    json.dump(res, open(f"{run.out}/result.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
