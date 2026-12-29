"""Step 7: Co-evolution of visual representation and mathematical law (H6 & Direction E).

Starts from a weak 200-step random-init model (imperfect encoder AND imperfect law F) and compares:
  - FixedLaw-1R (freeze weak F^(0), 1200 steps gated GN-log internalization)
  - Alt-CoEvo (3 rounds x [300 steps E+H internalization + 100 steps F refinement])
  - Joint-CoEvo (1200 steps simultaneous F + gated E+H update)
  - BadInit-Ungated & BadInit-Gated (echo-chamber negative control starting from random corrupted F)
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    B16_DIR,
    B16_RES,
    B16_W,
    OOD,
    SEEDS,
    SPARSE,
    build_e2e,
    build_head,
    l,
    load_cp,
    make_unstd_law,
    old,
    radii,
    save_json,
    sha,
    solve_gn_log,
)

SC64 = torch.arange(64, dtype=torch.float32)
GATE_TAU = 0.005
ARMS = ["FixedLaw-1R", "Alt-CoEvo", "Joint-CoEvo", "BadInit-Ungated", "BadInit-Gated"]


def init_key(arch: str, seed: int) -> str:
    return f"coevo_init_{arch}_{seed}"


def arm_key(arch: str, seed: int, arm: str) -> str:
    return f"coevo_{arch}_{seed}_{arm}"


def lr_cos(step: int, total: int, warmup: int = 50) -> float:
    if step <= warmup:
        return max(1, step) / float(warmup)
    prog = min(1.0, (step - warmup) / float(max(1, total - warmup)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def load_coevo_data():
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any()
    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    val_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    val_curves = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)
    mu, sd = l.calibration(dict(corr=base_curves[:, SPARSE, None]), "corr")
    return base_imgs, base_curves, pool_imgs, pool_curves, val_imgs, val_curves, float(mu[0]), float(sd[0])


def train_weak_init(args: tuple[str, int, int]) -> dict:
    """Train 200-step weak initial E2E model on base [5,12) U (18,24] only (non-collapsed, imperfect F)."""
    arch, seed, threads = args
    torch.set_num_threads(threads)
    kname = init_key(arch, seed)
    dest = B16_W / f"{kname}.200.pt"
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=kname, seconds=float(cp["seconds"]), skipped=True, val_resid=float(cp["val_resid"]))

    t0 = time.perf_counter()
    base_imgs, base_curves, _, _, val_imgs, val_curves, mv, sv = load_coevo_data()
    model = build_e2e(arch, seed, "Rand-Dense64")
    opt = torch.optim.Adam(
        [
            {"params": list(model.head.parameters()), "lr": 5e-3},
            {"params": list(model.enc.parameters()), "lr": 3e-4},
        ]
    )
    gen = torch.Generator().manual_seed(seed + 16600)
    law = make_unstd_law(model.head, mv, sv, kind="ratio")
    n_b = len(base_imgs)

    for step in range(1, 201):
        fac = lr_cos(step, 200, warmup=50)
        opt.param_groups[0]["lr"] = 5e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac
        ix = torch.randint(n_b, (32,), generator=gen).numpy()
        xb = torch.from_numpy(base_imgs[ix, None]).float() / 255.0
        yb = torch.from_numpy(base_curves[ix])
        model.train()
        a0 = model.coord(xb)
        loss = ((law(a0, SC64) - yb) / sv).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        xva = torch.from_numpy(val_imgs[:, None]).float() / 255.0
        av = model.coord(xva)
        v_res = float((law(av, SC64) - torch.from_numpy(val_curves)).square().mean())
        v_var = float(av.var())
    sec = time.perf_counter() - t0
    cp = dict(
        job=["coevo_init", arch, seed],
        step=200,
        state=model.state_dict(),
        mean=[mv],
        sd=[sv],
        val_resid=v_res,
        val_var_a=v_var,
        seconds=sec,
        protocol=sha(B16_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    print(f"Weak init {kname}: val_res={v_res:.6f} var_a={v_var:.2f} t={sec:.1f}s", flush=True)
    return dict(job=kname, seconds=sec, skipped=False, val_resid=v_res, val_var_a=v_var)


def run_coevo_arm(args: tuple[str, int, str, int]) -> dict:
    arch, seed, arm, threads = args
    torch.set_num_threads(threads)
    kname = arm_key(arch, seed, arm)
    final_path = B16_W / f"{kname}.r3.pt"
    if final_path.exists():
        cp = load_cp(final_path)
        return dict(job=kname, seconds=float(cp["seconds"]), skipped=True, val_resid=float(cp["history"][-1]["val_resid"]))

    t0 = time.perf_counter()
    base_imgs, base_curves, pool_imgs, pool_curves, val_imgs, val_curves, mv, sv = load_coevo_data()
    init_cp = load_cp(B16_W / f"{init_key(arch, seed)}.200.pt")
    model = build_e2e(arch, seed, "Rand-Dense64")
    model.load_state_dict(init_cp["state"])

    if arm.startswith("BadInit"):
        # Replace F with untrained corrupted random weights
        h_bad = build_head("Dense64", seed + 999)
        model.head.F.load_state_dict(h_bad.F.state_dict())

    law = make_unstd_law(model.head, mv, sv, kind="ratio")
    opt_eh = torch.optim.Adam(
        [
            {"params": list(model.head.h.parameters()), "lr": 3e-3},
            {"params": list(model.enc.parameters()), "lr": 2e-4},
        ]
    )
    opt_f = torch.optim.Adam(list(model.head.F.parameters()), lr=5e-3)
    gen = torch.Generator().manual_seed(seed + 16700)

    x_va_t = torch.from_numpy(val_imgs[:, None]).float() / 255.0
    y_va_t = torch.from_numpy(val_curves)
    n_b, n_p = len(base_imgs), len(pool_imgs)

    # 3 rounds x 400 steps = 1200 steps total
    hist = []
    start_round = 0
    elapsed_prev = 0.0
    for r_chk in (3, 2, 1):
        rp = B16_W / f"{kname}.r{r_chk}.pt"
        if rp.exists():
            rcp = load_cp(rp)
            model.load_state_dict(rcp["state"])
            opt_eh.load_state_dict(rcp["opt_eh"])
            opt_f.load_state_dict(rcp["opt_f"])
            gen.set_state(rcp["rng"])
            hist = list(rcp["history"])
            elapsed_prev = float(rcp["seconds"])
            start_round = r_chk
            break

    begin = time.perf_counter()
    use_gate = arm != "BadInit-Ungated"

    for rnd in range(start_round + 1, 4):
        gate_acc_list = []
        if arm in ("Alt-CoEvo", "BadInit-Ungated", "BadInit-Gated"):
            # Phase A (300 steps): freeze F, internalize E+H using GN-log-5
            for p in model.head.F.parameters():
                p.requires_grad_(False)
            for p in model.enc.parameters():
                p.requires_grad_(True)
            for p in model.head.h.parameters():
                p.requires_grad_(True)

            for s_in in range(1, 301):
                global_step = (rnd - 1) * 400 + s_in
                fac = lr_cos(global_step, 1200, warmup=40)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 2e-4 * fac

                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], axis=0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], axis=0))

                model.train()
                a0 = model.coord(xb)
                with torch.no_grad():
                    res0 = (law(a0, SC64) - yb).square().mean(dim=1)
                    a_star, res_star, _ = solve_gn_log(law, a0, yb, SC64, steps=5)
                    if use_gate:
                        w = ((res_star < res0 + 1e-6) & (res_star < GATE_TAU)).float()
                    else:
                        w = torch.ones_like(res_star)
                    gate_acc_list.append(float(w.mean()))
                if w.sum() > 0:
                    loss = (w * (a0.log() - a_star.log()).squeeze(-1).square()).sum() / w.sum()
                    opt_eh.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_eh.step()

            # Phase B (100 steps): freeze E+H, refine F on base+pool (gated if BadInit-Gated)
            for p in model.enc.parameters():
                p.requires_grad_(False)
            for p in model.head.h.parameters():
                p.requires_grad_(False)
            for p in model.head.F.parameters():
                p.requires_grad_(True)
            model.eval()
            for s_in in range(1, 101):
                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], axis=0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], axis=0))
                with torch.no_grad():
                    a_cur = model.coord(xb)
                # For BadInit-Gated, only refine F if current round had accepted samples (otherwise echo chamber prevention!)
                if arm == "BadInit-Gated" and float(np.mean(gate_acc_list)) < 0.05:
                    continue
                pred = law(a_cur, SC64)
                loss_f = ((pred - yb) / sv).square().mean()
                opt_f.zero_grad(set_to_none=True)
                loss_f.backward()
                torch.nn.utils.clip_grad_norm_(model.head.F.parameters(), 1.0)
                opt_f.step()

        elif arm == "FixedLaw-1R":
            for p in model.head.F.parameters():
                p.requires_grad_(False)
            for s_in in range(1, 401):
                global_step = (rnd - 1) * 400 + s_in
                fac = lr_cos(global_step, 1200, warmup=40)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 2e-4 * fac
                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], axis=0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], axis=0))
                model.train()
                a0 = model.coord(xb)
                with torch.no_grad():
                    res0 = (law(a0, SC64) - yb).square().mean(dim=1)
                    a_star, res_star, _ = solve_gn_log(law, a0, yb, SC64, steps=5)
                    w = ((res_star < res0 + 1e-6) & (res_star < GATE_TAU)).float()
                    gate_acc_list.append(float(w.mean()))
                if w.sum() > 0:
                    loss = (w * (a0.log() - a_star.log()).squeeze(-1).square()).sum() / w.sum()
                    opt_eh.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_eh.step()

        elif arm == "Joint-CoEvo":
            for p in model.parameters():
                p.requires_grad_(True)
            for s_in in range(1, 401):
                global_step = (rnd - 1) * 400 + s_in
                fac = lr_cos(global_step, 1200, warmup=40)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 2e-4 * fac
                opt_f.param_groups[0]["lr"] = 5e-3 * fac
                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], axis=0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], axis=0))
                model.train()
                a0 = model.coord(xb)
                pred = law(a0, SC64)
                loss_struct = ((pred - yb) / sv).square().mean()
                with torch.no_grad():
                    res0 = (pred.detach() - yb).square().mean(dim=1)
                    a_star, res_star, _ = solve_gn_log(law, a0, yb, SC64, steps=5)
                    w = ((res_star < res0 + 1e-6) & (res_star < GATE_TAU)).float()
                    gate_acc_list.append(float(w.mean()))
                loss_int = ((w * (a0.log() - a_star.log()).squeeze(-1).square()).sum() / w.sum()) if w.sum() > 0 else 0.0
                loss = loss_struct + 0.5 * loss_int
                opt_eh.zero_grad(set_to_none=True)
                opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_eh.step()
                opt_f.step()

        # Round-end validation & save
        model.eval()
        with torch.no_grad():
            av = model.coord(x_va_t)
            v_res = float((law(av, SC64) - y_va_t).square().mean())
            v_var = float(av.var())
        elapsed = elapsed_prev + (time.perf_counter() - begin)
        rec = dict(round=rnd, step=rnd * 400, val_resid=v_res, val_var_a=v_var,
                   gate_accept=float(np.mean(gate_acc_list)) if gate_acc_list else 0.0, seconds=elapsed)
        hist.append(rec)
        out_f = B16_W / f"{kname}.r{rnd}.pt"
        tmp = out_f.with_suffix(".tmp")
        torch.save(
            dict(
                job=["coevo", arch, seed, arm],
                round=rnd,
                step=rnd * 400,
                history=hist,
                state=model.state_dict(),
                opt_eh=opt_eh.state_dict(),
                opt_f=opt_f.state_dict(),
                rng=gen.get_state(),
                seconds=elapsed,
                mean=[mv],
                sd=[sv],
                protocol=sha(B16_DIR / "protocol.md"),
            ),
            tmp,
        )
        tmp.replace(out_f)
        print(f"{kname} r{rnd}: val_res={v_res:.6f} var_a={v_var:.2f} gate={rec['gate_accept']:.3f} t={elapsed:.1f}s", flush=True)

    return dict(job=kname, seconds=hist[-1]["seconds"], skipped=False, val_resid=hist[-1]["val_resid"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    init_jobs = [(a, s, args.threads) for a, s in product(ARCH, SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        init_res = list(pool.map(train_weak_init, init_jobs))

    arm_jobs = [(a, s, arm, args.threads) for arm, a, s in product(ARMS, ARCH, SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        arm_res = list(pool.map(run_coevo_arm, arm_jobs))

    wall = time.perf_counter() - t0
    save_json(B16_RES / "coevo_resources.json", dict(wall_seconds=wall, init_runs=init_res, arm_runs=arm_res))
    print(f"Completed Co-Evolution ({len(init_res)} init + {len(arm_res)} arms) in {wall:.1f}s wall.", flush=True)


if __name__ == "__main__":
    main()
