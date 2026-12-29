"""Steps 4, 5, 6: Self-corrective knowledge internalization (Pilot + Benchmark A Gap + Benchmark B Visual).

Supports resumable 250-step checkpoints, paired RNG across all arms, and strict hash/radius assertions.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch
from torch import nn

from B16.common import (
    ARCH,
    B14_DIR,
    B15_W,
    B16_DATA,
    B16_DIR,
    B16_RES,
    B16_W,
    OOD,
    SEEDS,
    analytical_disk_law,
    build_e2e,
    build_head,
    e2e_key,
    fit_scale_k,
    load_cp,
    make_unstd_law,
    marginals_batch,
    old,
    radii,
    save_json,
    sha,
    solve_gn_log,
)
from B15.evaluate import forward_e2e

SC64 = torch.arange(64, dtype=torch.float32)
GATE_TAU = 0.005

GAP_METHODS = ["ContStruct", "SC-HeadOnly", "SC-Learned", "SC-Analytic", "SelfDistill-EMA", "SC-WrongLaw"]
VIS_METHODS = ["Vis-ContStruct", "Vis-SC-Learned", "Vis-SC-Marg"]


def int_key(bench: str, arch: str, seed: int, method: str) -> str:
    return f"int_{bench}_{arch}_{seed}_{method}"


def lr_factor(step: int, total_steps: int, warmup: int = 50) -> float:
    if step <= warmup:
        return max(1, step) / float(warmup)
    if total_steps <= warmup:
        return 1.0
    prog = min(1.0, (step - warmup) / float(total_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def load_bench_data(bench: str):
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any(), "Base data gap leakage!"

    val_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    val_curves = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)

    if bench in ("gap", "pilot"):
        pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
        pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
        pool_r = np.load(B16_DATA / "sc_gap_left_meta.npy")[:, 0]
        assert (pool_r >= 12.0).all() and (pool_r < 15.0).all(), "sc_gap_left leaked into gap_right!"
        base_marg = pool_marg = None
    elif bench == "vis":
        pool_imgs = np.load(B16_DATA / "sc_vis_bp.npy")
        pool_curves = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)
        pool_r = np.load(B16_DATA / "sc_vis_bp_meta.npy")[:, 0]
        assert not ((pool_r >= 12.0) & (pool_r <= 18.0)).any(), "sc_vis_bp leaked into [12, 18]!"
        base_marg = marginals_batch(base_imgs)
        pool_marg = np.load(B16_DATA / "sc_vis_bp_marg.npy").astype(np.float32)
    else:
        raise ValueError(bench)
    return base_imgs, base_curves, base_r, pool_imgs, pool_curves, val_imgs, val_curves, base_marg, pool_marg


def run_internalize(args: tuple[str, str, int, str, int, int]) -> dict:
    bench, arch, seed, method, total_steps, num_threads = args
    torch.set_num_threads(num_threads)
    kname = int_key(bench, arch, seed, method)
    final_path = B16_W / f"{kname}.{total_steps}.pt"
    if final_path.exists():
        cp = load_cp(final_path)
        assert cp["step"] == total_steps
        return dict(
            job=kname,
            step=total_steps,
            seconds=float(cp["seconds"]),
            prep=float(cp["prep"]),
            skipped=True,
            val_resid=float(cp["history"][-1]["val_resid"]),
            val_var_a=float(cp["history"][-1]["val_var_a"]),
            gate_accept_mean=float(cp["history"][-1].get("gate_accept", 1.0)),
        )

    t0 = time.perf_counter()
    base_imgs, base_curves, base_r, pool_imgs, pool_curves, val_imgs, val_curves, base_marg, pool_marg = load_bench_data(bench)

    # Load frozen B1.5 P3 Rand-Dense64 starting checkpoint (strictly read-only!)
    src_cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
    mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])

    with_marg = method == "Vis-SC-Marg"
    model = build_e2e(arch, seed, "CorrMarg" if with_marg else "Rand-Dense64")
    # Load matching weights (strict=False only for newly added marg head in Vis-SC-Marg)
    missing, unexpected = model.load_state_dict(src_cp["state"], strict=not with_marg)
    assert not unexpected, unexpected
    if with_marg:
        assert all(k.startswith("marg.") for k in missing), missing

    # Freeze learned law F_phi throughout fixed-law internalization!
    for p in model.head.F.parameters():
        p.requires_grad_(False)
    law_learned = make_unstd_law(model.head, mv, sv, kind="ratio")

    # Optional alternative laws for fair controls
    k_base = 1.0
    if method == "SC-Analytic":
        # Estimate initial scale ratio k_base on training support ONLY (unlabeled-free calibration?
        # Wait: even better, estimate k_base purely from 256 base images by matching a0 vs analytical F0(Y) -> ZERO radius labels used!)
        model.eval()
        with torch.no_grad():
            x_cal = torch.from_numpy(base_imgs[:256, None]).float() / 255.0
            a0_cal = model.coord(x_cal)
            y_cal = torch.from_numpy(base_curves[:256])
            a_f0_cal, _, _ = solve_gn_log(analytical_disk_law, torch.full_like(a0_cal, 14.0), y_cal, SC64, steps=10)
            k_base = float((a0_cal / a_f0_cal.clamp(min=1.0)).median())
        model.train()

    law_wrong = None
    if method == "SC-WrongLaw":
        h_bad = build_head("Dense64", seed + 999)
        h_bad.eval()
        for p in h_bad.parameters():
            p.requires_grad_(False)
        law_wrong = make_unstd_law(h_bad, mv, sv, kind="ratio")

    teacher = None
    if method == "SelfDistill-EMA":
        teacher = copy.deepcopy(model)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # Marginal standardization if Vis-SC-Marg
    m_mu = m_sd = None
    if with_marg:
        all_m = np.concatenate([base_marg, pool_marg], axis=0)
        m_mu = all_m.mean(axis=0, keepdims=True)
        m_sd = np.clip(all_m.std(axis=0, keepdims=True), 1e-6, None)
        base_m_t = torch.tensor((base_marg - m_mu) / m_sd, dtype=torch.float32)
        pool_m_t = torch.tensor((pool_marg - m_mu) / m_sd, dtype=torch.float32)
    else:
        base_m_t = pool_m_t = None

    # Special fast path for SC-HeadOnly: freeze enc & bn, precompute zb once
    head_only = method == "SC-HeadOnly"
    if head_only:
        model.enc.eval()
        model.bn.eval()
        for p in model.enc.parameters():
            p.requires_grad_(False)
        # Precompute frozen zb for base, pool, val
        with torch.no_grad():
            def enc_zb(imgs):
                outs = []
                for i in range(0, len(imgs), 128):
                    xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
                    _, zb = model.encode(xb)
                    outs.append(zb)
                return torch.cat(outs, dim=0)
            zb_base_all = enc_zb(base_imgs)
            zb_pool_all = enc_zb(pool_imgs)
            zb_val_all = enc_zb(val_imgs)
        opt = torch.optim.Adam([{"params": list(model.head.h.parameters()), "lr": 3e-3}])
    else:
        head_params = list(model.head.h.parameters()) + (list(model.marg.parameters()) if model.marg is not None else [])
        opt = torch.optim.Adam(
            [
                {"params": head_params, "lr": 3e-3},
                {"params": list(model.enc.parameters()), "lr": 2e-4},
            ]
        )

    gen = torch.Generator().manual_seed(seed + 16000)
    x_va_t = torch.from_numpy(val_imgs[:, None]).float() / 255.0
    y_va_t = torch.from_numpy(val_curves)

    start_step = 0
    elapsed_prev = 0.0
    hist = []
    resume_path = B16_W / f"{kname}.resume.pt"
    if resume_path.exists():
        rcp = load_cp(resume_path)
        model.load_state_dict(rcp["state"])
        opt.load_state_dict(rcp["opt"])
        gen.set_state(rcp["rng"])
        if teacher is not None and rcp.get("teacher") is not None:
            teacher.load_state_dict(rcp["teacher"])
        start_step = int(rcp["step"])
        elapsed_prev = float(rcp["seconds"])
        hist = list(rcp["history"])
        print(f"Resumed {kname} at step {start_step}", flush=True)

    eval_interval = 200 if total_steps >= 600 else 100
    save_interval = 250
    prep = time.perf_counter() - t0
    begin = time.perf_counter()
    n_base, n_pool = len(base_imgs), len(pool_imgs)
    gate_acc_buf = []
    wrong_would_reject_buf = []

    for step in range(start_step + 1, total_steps + 1):
        fac = lr_factor(step, total_steps, warmup=50)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        if not head_only:
            opt.param_groups[1]["lr"] = 2e-4 * fac

        ib = torch.randint(n_base, (16,), generator=gen).numpy()
        ip = torch.randint(n_pool, (16,), generator=gen).numpy()
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], axis=0))

        if head_only:
            zb = torch.cat([zb_base_all[ib], zb_pool_all[ip]], dim=0)
            u = model.head.h(zb)
            a0 = model.head.scale(u)
        else:
            xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], axis=0)[:, None]).float() / 255.0
            model.train()
            _, zb = model.encode(xb)
            u = model.head.h(zb)
            a0 = model.head.scale(u)

        # Compute objective according to method
        marg_loss_val = 0.0
        gate_acc = 1.0
        if method in ("ContStruct", "Vis-ContStruct"):
            pred = law_learned(a0, SC64)
            loss = ((pred - yb) / sv).square().mean()
        elif method == "SelfDistill-EMA":
            # Standard structure loss on base half (0:16); pure EMA distillation on unlabeled pool half (16:32)
            pred_b = law_learned(a0[:16], SC64)
            loss_b = ((pred_b - yb[:16]) / sv).square().mean()
            with torch.no_grad():
                teacher.eval()
                a_tea = teacher.coord(xb[16:])
            loss_p = (a0[16:].log() - a_tea.log()).square().mean()
            loss = 0.5 * loss_b + 0.5 * loss_p
        elif method in ("SC-Learned", "SC-HeadOnly", "Vis-SC-Learned", "Vis-SC-Marg"):
            with torch.no_grad():
                res0 = (law_learned(a0, SC64) - yb).square().mean(dim=1)
                a_star, res_star, _ = solve_gn_log(law_learned, a0, yb, SC64, steps=5)
                w = ((res_star < res0 + 1e-6) & (res_star < GATE_TAU)).float()
                gate_acc = float(w.mean())
            if w.sum() > 0:
                loss = (w * (a0.log() - a_star.log()).squeeze(-1).square()).sum() / w.sum()
            else:
                loss = a0.sum() * 0.0
            if with_marg:
                mb = torch.cat([base_m_t[ib], pool_m_t[ip]], dim=0)
                ml = (model.marg(zb) - mb).square().mean()
                marg_loss_val = float(ml.detach())
                loss = loss + ml
        elif method == "SC-Analytic":
            with torch.no_grad():
                a0_phys = a0 / max(k_base, 0.1)
                res0 = (analytical_disk_law(a0_phys, SC64) - yb).square().mean(dim=1)
                a_phys_star, res_star, _ = solve_gn_log(analytical_disk_law, a0_phys, yb, SC64, steps=5)
                a_star = a_phys_star * k_base
                w = ((res_star < res0 + 1e-6) & (res_star < GATE_TAU)).float()
                gate_acc = float(w.mean())
            if w.sum() > 0:
                loss = (w * (a0.log() - a_star.log()).squeeze(-1).square()).sum() / w.sum()
            else:
                loss = a0.sum() * 0.0
        elif method == "SC-WrongLaw":
            # Base half keeps correct structure anchor; unlabeled pool half uses UNGATED wrong law to measure corruption,
            # while logging what residual gating WOULD have rejected!
            pred_b = law_learned(a0[:16], SC64)
            loss_b = ((pred_b - yb[:16]) / sv).square().mean()
            with torch.no_grad():
                a_bad, res_bad, _ = solve_gn_log(law_wrong, a0[16:], yb[16:], SC64, steps=5)
                would_rej = float((res_bad >= GATE_TAU).float().mean())
                wrong_would_reject_buf.append(would_rej)
                gate_acc = 1.0 - would_rej
            loss_p = (a0[16:].log() - a_bad.log()).square().mean()
            loss = 0.5 * loss_b + 0.5 * loss_p
        else:
            raise ValueError(method)

        gate_acc_buf.append(gate_acc)
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if teacher is not None:
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(0.995).add_(ps, alpha=0.005)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)

        if step % eval_interval == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                if head_only:
                    av = model.head.scale(model.head.h(zb_val_all))
                else:
                    avs = []
                    for j in range(0, len(x_va_t), 64):
                        avs.append(model.coord(x_va_t[j : j + 64]))
                    av = torch.cat(avs, dim=0)
                val_res = float((law_learned(av, SC64) - y_va_t).square().mean())
                val_var = float(av.var())
            assert np.isfinite(val_res + val_var), (kname, step, val_res, val_var)
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            rec = dict(
                step=step,
                train_loss=float(loss.detach()),
                marg_loss=marg_loss_val,
                val_resid=val_res,
                val_var_a=val_var,
                gate_accept=float(np.mean(gate_acc_buf[-eval_interval:])),
                wrong_would_reject=float(np.mean(wrong_would_reject_buf[-eval_interval:])) if wrong_would_reject_buf else 0.0,
                seconds=elapsed,
            )
            hist.append(rec)
            print(
                f"{kname} step={step}/{total_steps} loss={rec['train_loss']:.5f} val_res={val_res:.6f} "
                f"var_a={val_var:.2f} gate={rec['gate_accept']:.3f} t={elapsed:.1f}s",
                flush=True,
            )

        if step % save_interval == 0 or step == total_steps:
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            cp = dict(
                job=[bench, arch, seed, method],
                step=step,
                total_steps=total_steps,
                history=hist,
                state=model.state_dict(),
                opt=opt.state_dict(),
                rng=gen.get_state(),
                teacher=teacher.state_dict() if teacher is not None else None,
                seconds=elapsed,
                prep=prep,
                mean=[mv],
                sd=[sv],
                k_base=k_base,
                shifts=list(range(64)),
                protocol=sha(B16_DIR / "protocol.md"),
            )
            tmp = resume_path.with_suffix(".tmp")
            torch.save(cp, tmp)
            tmp.replace(resume_path)
            if step == total_steps or step == total_steps // 2:
                out_f = B16_W / f"{kname}.{step}.pt"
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
        val_resid=float(last["val_resid"]),
        val_var_a=float(last["val_var_a"]),
        gate_accept_mean=float(last["gate_accept"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "gap", "vis"], required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    if args.mode == "pilot":
        jobs = [
            ("pilot", "cnn", 42, "SC-Learned", 300, 2),
            ("pilot", "vit", 42, "SC-Learned", 300, 2),
        ]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(2) as pool:
            res = list(pool.map(run_internalize, jobs))
        wall = time.perf_counter() - t0
        for r in res:
            r["est_1000_min"] = r["seconds"] * (1000.0 / 300.0) / 60.0
            r["est_1200_min"] = r["seconds"] * (1200.0 / 300.0) / 60.0
        vit_r = [r for r in res if "vit" in r["job"]][0]
        chosen = 1200 if vit_r["est_1200_min"] <= 6.0 else 1000
        out = dict(wall_seconds=wall, chosen_steps=chosen, all_noncollapsed=all(r["val_var_a"] > 1e-6 for r in res), runs=res)
        save_json(B16_RES / "pilot_timing.json", out)
        print("\n=== B1.6 INTERNALIZATION PILOT SUMMARY ===")
        for r in res:
            print(r)
        print(f"Chosen steps by protocol rule: {chosen}")
        return

    if args.mode == "gap":
        # Run SC-HeadOnly quickly first, then all 5 E2E methods
        jobs = [("gap", a, s, m, args.steps, args.threads) for m, a, s in product(GAP_METHODS, ARCH, SEEDS)]
    else:
        jobs = [("vis", a, s, m, args.steps, args.threads) for m, a, s in product(VIS_METHODS, ARCH, SEEDS)]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(run_internalize, jobs))
    wall = time.perf_counter() - t0
    save_json(B16_RES / f"int_{args.mode}_resources.json", dict(mode=args.mode, steps=args.steps, wall_seconds=wall, runs=res))
    print(f"Completed int_{args.mode} ({len(res)} runs) in {wall:.1f}s wall.", flush=True)


if __name__ == "__main__":
    main()
