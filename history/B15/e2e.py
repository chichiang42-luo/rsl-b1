"""Step 6: End-to-End structure-driven visual learning (Pilot + P3 FullGap + P4 Invariance).

Includes BatchNorm1d(128, affine=False, momentum=0.01), 100-step linear warmup + cosine decay to 10%,
grad norm clip 1.0, and resumable 500-step checkpoints.
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch
from torch import nn

from B15.common import (
    ARCH,
    B14_DIR,
    B15_DATA,
    B15_DIR,
    B15_RES,
    B15_W,
    OOD,
    SEEDS,
    SPARSE,
    build_head,
    l,
    load_cp,
    load_d01_encoder,
    old,
    radii,
    read_json,
    save_json,
    sha,
    shifts_for,
)
from models.factory import build_encoder
from scripts.final_vit_holdout import locations


class E2EModel(nn.Module):
    def __init__(self, enc: nn.Module, head: nn.Module, with_marg: bool = False, seed: int = 42):
        super().__init__()
        self.enc = enc
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.head = head
        if with_marg:
            torch.manual_seed(seed + 303)
            self.marg = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 128))
        else:
            self.marg = None

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        zb = self.bn(z)
        return z, zb

    def coord(self, x: torch.Tensor) -> torch.Tensor:
        _, zb = self.encode(x)
        u = self.head.h(zb)
        return self.head.scale(u) if getattr(self.head, "ratio", True) else u


def build_e2e(arch: str, seed: int, method: str) -> E2EModel:
    if method.startswith("D01ft"):
        enc = load_d01_encoder(OOD, arch, seed)
        enc.train()
        enc.requires_grad_(True)
    else:
        cfg_path = locations(arch, OOD, "D01", seed)[0] / "config.json"
        torch.manual_seed(seed)
        enc = build_encoder(read_json(cfg_path))
        enc.train()
        enc.requires_grad_(True)
    head_kind = "Scale" if "Scale5" in method else "Dense64"
    head = build_head(head_kind, seed)
    with_marg = method == "CorrMarg"
    return E2EModel(enc, head, with_marg=with_marg, seed=seed)


def e2e_key(tag: str, arch: str, seed: int, method: str) -> str:
    return f"e2e_{tag}_{arch}_{seed}_{method}"


def lr_factor(step: int, total_steps: int, warmup: int = 100) -> float:
    if step <= warmup:
        return max(1, step) / float(warmup)
    if total_steps <= warmup:
        return 1.0
    prog = min(1.0, (step - warmup) / float(total_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def load_e2e_data(tag: str, method: str):
    if tag in ("P3", "pilot"):
        x_tr = np.load(B14_DIR / "pilot_train.npy")
        x_va = np.load(B14_DIR / "pilot_val.npy")
        y_tr = np.load(old.R / f"{OOD}_train.npz")["curve"]
        y_va = np.load(old.R / f"{OOD}_val.npz")["curve"]
        tr_r = radii(OOD, "train")
        assert not ((tr_r >= 12.0) & (tr_r <= 18.0)).any(), "Gap leakage in P3 train!"
        m_tr = m_va = None
    elif tag == "P4":
        x_tr = np.load(B15_DATA / "mixtrain10k.npy")
        x_va = np.load(B15_DATA / "mixval1k.npy")
        ctype = "raw_curve" if method == "Raw" else "corr_curve"
        y_tr = np.load(B15_DATA / f"mixtrain10k_{ctype}.npy")
        y_va = np.load(B15_DATA / f"mixval1k_{ctype}.npy")
        if method == "CorrMarg":
            m_tr = np.load(B15_DATA / "mixtrain10k_marg.npy")
            m_va = np.load(B15_DATA / "mixval1k_marg.npy")
        else:
            m_tr = m_va = None
    else:
        raise ValueError(f"Unknown tag: {tag}")
    return x_tr, x_va, y_tr, y_va, m_tr, m_va


def run_job(args: tuple[str, str, int, str, int, int]) -> dict:
    tag, arch, seed, method, total_steps, num_threads = args
    torch.set_num_threads(num_threads)
    kname = e2e_key(tag, arch, seed, method)
    final_path = B15_W / f"{kname}.{total_steps}.pt"
    if final_path.exists():
        cp = load_cp(final_path)
        assert cp["step"] == total_steps
        return dict(job=kname, step=total_steps, seconds=float(cp["seconds"]), prep=float(cp["prep"]), skipped=True,
                    val_var_a=float(cp["history"][-1]["val_var_a"]), val_struct=float(cp["history"][-1]["val_struct"]))

    t0 = time.perf_counter()
    x_tr_u8, x_va_u8, y_tr_raw, y_va_raw, m_tr_raw, m_va_raw = load_e2e_data(tag, method)
    sh = list(SPARSE) if "Scale5" in method else list(range(64))
    sc = torch.tensor(sh, dtype=torch.float32)

    mu, sd = l.calibration(dict(corr=y_tr_raw[:, SPARSE, None]), "corr")
    y_tr = torch.tensor((y_tr_raw[:, sh, None] - mu) / sd, dtype=torch.float32)
    y_va = torch.tensor((y_va_raw[:256, sh, None] - mu) / sd, dtype=torch.float32)
    x_va = torch.from_numpy(x_va_u8[:256, None]).float() / 255.0

    m_mu = m_sd = None
    if m_tr_raw is not None:
        m_mu = m_tr_raw.mean(axis=0, keepdims=True)
        m_sd = np.clip(m_tr_raw.std(axis=0, keepdims=True), 1e-6, None)
        m_tr = torch.tensor((m_tr_raw - m_mu) / m_sd, dtype=torch.float32)
        m_va = torch.tensor((m_va_raw[:256] - m_mu) / m_sd, dtype=torch.float32)
    else:
        m_tr = m_va = None

    model = build_e2e(arch, seed, method)
    head_params = list(model.head.parameters()) + (list(model.marg.parameters()) if model.marg is not None else [])
    enc_lr = 1e-4 if method.startswith("D01ft") else 3e-4
    opt = torch.optim.Adam(
        [
            {"params": head_params, "lr": 5e-3},
            {"params": model.enc.parameters(), "lr": enc_lr},
        ]
    )
    gen = torch.Generator().manual_seed(seed + 15000)

    start_step = 0
    elapsed_prev = 0.0
    hist = []
    resume_path = B15_W / f"{kname}.resume.pt"
    if resume_path.exists():
        rcp = load_cp(resume_path)
        model.load_state_dict(rcp["state"])
        opt.load_state_dict(rcp["opt"])
        gen.set_state(rcp["rng"])
        start_step = int(rcp["step"])
        elapsed_prev = float(rcp["seconds"])
        hist = list(rcp["history"])
        print(f"Resumed {kname} from step {start_step}", flush=True)

    mid_step = total_steps // 2
    save_steps = sorted(set([500, mid_step, total_steps])) if total_steps >= 500 else [total_steps]
    eval_interval = 250 if total_steps >= 500 else 100

    prep = time.perf_counter() - t0
    begin = time.perf_counter()
    n_tr = len(x_tr_u8)

    for step in range(start_step + 1, total_steps + 1):
        # Update LR via exact step schedule (resumable cleanly without LambdaLR state issues)
        fac = lr_factor(step, total_steps, warmup=100)
        opt.param_groups[0]["lr"] = 5e-3 * fac
        opt.param_groups[1]["lr"] = enc_lr * fac

        ix = torch.randint(n_tr, (32,), generator=gen)
        xb = torch.from_numpy(x_tr_u8[ix.numpy()][:, None]).float() / 255.0
        yb = y_tr[ix]

        model.train()
        z, zb = model.encode(xb)
        u = model.head.h(zb)
        pred = model.head.pred(u, sc)
        struct_loss = (pred - yb).square().mean()
        if model.marg is not None:
            marg_loss = (model.marg(zb) - m_tr[ix]).square().mean()
            loss = struct_loss + marg_loss
        else:
            marg_loss = torch.tensor(0.0)
            loss = struct_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()

        need_eval = (step % eval_interval == 0) or (step == total_steps) or (step in save_steps)
        need_save = (step % 500 == 0) or (step in save_steps)

        if need_eval:
            model.eval()
            with torch.no_grad():
                zs, zbs = [], []
                for j in range(0, len(x_va), 64):
                    zj, zbj = model.encode(x_va[j : j + 64])
                    zs.append(zj)
                    zbs.append(zbj)
                zv = torch.cat(zs, dim=0)
                zbv = torch.cat(zbs, dim=0)
                uv = model.head.h(zbv)
                av = model.head.scale(uv)
                pv = model.head.pred(uv, sc)
                v_struct = float((pv - y_va).square().mean())
                v_marg = float((model.marg(zbv) - m_va).square().mean()) if model.marg is not None else 0.0
                v_total = v_struct + v_marg
                v_var_a = float(av.var())
                v_z_var = float(zv.var(dim=0).sum())
                eig = torch.linalg.eigvalsh(torch.cov(zv.double().T)).clamp(min=1e-30)
                pr = eig / eig.sum()
                v_z_rank = float(torch.exp(-(pr * torch.log(pr)).sum()))
            assert np.isfinite(v_total + v_var_a), (kname, step, v_total, v_var_a)
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            rec = dict(
                step=step,
                train_struct=float(struct_loss.detach()),
                train_marg=float(marg_loss.detach()),
                train_total=float(loss.detach()),
                grad_norm=grad_norm,
                val_struct=v_struct,
                val_marg=v_marg,
                val_total=v_total,
                val_var_a=v_var_a,
                val_z_var=v_z_var,
                val_z_rank=v_z_rank,
                seconds=elapsed,
            )
            hist.append(rec)
            print(
                f"{kname} step={step}/{total_steps} tr={rec['train_struct']:.4f} val={v_struct:.4f} "
                f"var_a={v_var_a:.3f} rank={v_z_rank:.2f} t={elapsed:.1f}s",
                flush=True,
            )

        if need_save:
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            cp = dict(
                job=[tag, arch, seed, method],
                step=step,
                total_steps=total_steps,
                history=hist,
                state=model.state_dict(),
                opt=opt.state_dict(),
                rng=gen.get_state(),
                seconds=elapsed,
                prep=prep,
                mean=mu.tolist(),
                sd=sd.tolist(),
                marg_mean=m_mu.tolist() if m_mu is not None else None,
                marg_sd=m_sd.tolist() if m_sd is not None else None,
                shifts=sh,
                queries=step * 32 * len(sh),
                protocol=sha(B15_DIR / "protocol.md"),
            )
            tmp = resume_path.with_suffix(".tmp")
            torch.save(cp, tmp)
            tmp.replace(resume_path)
            if step in save_steps:
                out_f = B15_W / f"{kname}.{step}.pt"
                tmp2 = out_f.with_suffix(".tmp")
                torch.save(cp, tmp2)
                tmp2.replace(out_f)

    if resume_path.exists() and final_path.exists():
        resume_path.unlink()

    last = hist[-1]
    return dict(
        job=kname,
        step=total_steps,
        seconds=float(last["seconds"]),
        prep=float(prep),
        skipped=False,
        val_var_a=float(last["val_var_a"]),
        val_struct=float(last["val_struct"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "p3", "p4"], required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    if args.mode == "pilot":
        jobs = [
            ("pilot", "cnn", 42, "Rand-Dense64", 300, 2),
            ("pilot", "vit", 42, "Rand-Dense64", 300, 2),
        ]
        t_wall0 = time.perf_counter()
        with ProcessPoolExecutor(2) as pool:
            res = list(pool.map(run_job, jobs))
        wall = time.perf_counter() - t_wall0
        summary = dict(wall_seconds=wall, runs=res)
        for r in res:
            s300 = r["seconds"]
            r["est_1500_min"] = s300 * 5.0 / 60.0
            r["est_3000_min"] = s300 * 10.0 / 60.0
        vit_r = [r for r in res if "vit" in r["job"]][0]
        chosen = 3000 if vit_r["est_3000_min"] <= 25.0 else 1500
        summary["chosen_steps"] = chosen
        summary["all_noncollapsed"] = all(r["val_var_a"] > 1e-6 for r in res)
        summary["within_upper_limit"] = vit_r["est_1500_min"] <= 60.0
        save_json(B15_RES / "pilot_timing.json", summary)
        print("\n=== E2E PILOT SUMMARY ===", flush=True)
        for r in res:
            print(r, flush=True)
        print(f"Chosen steps by protocol rule: {chosen} | noncollapsed={summary['all_noncollapsed']} | within_60m={summary['within_upper_limit']}", flush=True)
        return

    if args.mode == "p3":
        methods = ["Rand-Dense64", "Rand-Scale5", "D01ft-Dense64"]
        jobs = [("P3", a, s, m, args.steps, args.threads) for a, m, s in product(ARCH, methods, SEEDS)]
    else:
        methods = ["Raw", "Corr", "CorrMarg"]
        jobs = [("P4", a, s, m, args.steps, args.threads) for a, m, s in product(ARCH, methods, SEEDS)]

    t_wall0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(run_job, jobs))
    wall = time.perf_counter() - t_wall0
    save_json(B15_RES / f"{args.mode}_resources.json", dict(mode=args.mode, steps=args.steps, wall_seconds=wall, runs=res))
    print(f"Completed {args.mode} ({len(res)} runs) in {wall:.1f}s wall.", flush=True)


if __name__ == "__main__":
    main()
