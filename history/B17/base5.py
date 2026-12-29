"""Phase 4b: Train 3,000-step Base models for seeds 45 & 46 (matching B1.5 P3 Rand-Dense64 seeds 42..44 exactly)."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from B15.e2e import lr_factor
from B16.common import (
    ARCH,
    B14_DIR,
    B15_W,
    OOD,
    SPARSE,
    e2e_key,
    l,
    load_cp,
    old,
    radii,
    save_json,
    sha,
)
from B17.common import B17_DIR, B17_RES, B17_W, build_standard_model


def base_ckpt_path(arch: str, seed: int):
    if seed in (42, 43, 44):
        return B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt"
    return B17_W / f"base_{arch}_{seed}.3000.pt"


def train_base_seed(args: tuple[str, int, int, int]) -> dict:
    arch, seed, total_steps, threads = args
    torch.set_num_threads(threads)
    dest = base_ckpt_path(arch, seed)
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=f"base_{arch}_{seed}", seconds=float(cp["seconds"]), skipped=True, val_var_a=float(cp["history"][-1]["val_var_a"]))

    t0 = time.perf_counter()
    x_tr_u8 = np.load(B14_DIR / "pilot_train.npy")
    x_va_u8 = np.load(B14_DIR / "pilot_val.npy")[:256]
    y_tr_raw = np.load(old.R / f"{OOD}_train.npz")["curve"]
    y_va_raw = np.load(old.R / f"{OOD}_val.npz")["curve"][:256]
    tr_r = radii(OOD, "train")
    assert not ((tr_r >= 12.0) & (tr_r <= 18.0)).any(), "Gap leakage in Base train!"

    sh = list(range(64))
    sc = torch.tensor(sh, dtype=torch.float32)
    mu, sd = l.calibration(dict(corr=y_tr_raw[:, SPARSE, None]), "corr")
    y_tr = torch.tensor((y_tr_raw[:, sh, None] - mu) / sd, dtype=torch.float32)
    y_va = torch.tensor((y_va_raw[:, sh, None] - mu) / sd, dtype=torch.float32)
    x_va = torch.from_numpy(x_va_u8[:, None]).float() / 255.0

    model = build_standard_model(arch, seed)
    opt = torch.optim.Adam([
        {"params": list(model.head.parameters()), "lr": 5e-3},
        {"params": list(model.enc.parameters()), "lr": 3e-4},
    ])
    gen = torch.Generator().manual_seed(seed + 15000)

    resume_path = B17_W / f"base_{arch}_{seed}.resume.pt"
    start_step, elapsed_prev, hist = 0, 0.0, []
    if resume_path.exists():
        rcp = load_cp(resume_path)
        model.load_state_dict(rcp["state"])
        opt.load_state_dict(rcp["opt"])
        gen.set_state(rcp["rng"])
        start_step = int(rcp["step"])
        elapsed_prev = float(rcp["seconds"])
        hist = list(rcp["history"])

    begin = time.perf_counter()
    n_tr = len(x_tr_u8)
    for step in range(start_step + 1, total_steps + 1):
        fac = lr_factor(step, total_steps, warmup=100)
        opt.param_groups[0]["lr"] = 5e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac

        ix = torch.randint(n_tr, (32,), generator=gen)
        xb = torch.from_numpy(x_tr_u8[ix.numpy()][:, None]).float() / 255.0
        yb = y_tr[ix]

        model.train()
        _, zb = model.encode(xb)
        u = model.head.h(zb)
        pred = model.head.pred(u, sc)
        loss = (pred - yb).square().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                zs, zbs = [], []
                for j in range(0, len(x_va), 64):
                    zj, zbj = model.encode(x_va[j : j + 64])
                    zs.append(zj); zbs.append(zbj)
                zbv = torch.cat(zbs, 0)
                uv = model.head.h(zbv)
                av = model.head.scale(uv)
                pv = model.head.pred(uv, sc)
                vs = float((pv - y_va).square().mean())
                va = float(av.var())
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            hist.append(dict(step=step, train_struct=float(loss.detach()), val_struct=vs, val_var_a=va, seconds=elapsed))
            print(f"base_{arch}_{seed} step={step}/{total_steps} val={vs:.5f} var_a={va:.2f} t={elapsed:.1f}s", flush=True)
            cp = dict(
                job=["base5", arch, seed],
                step=step,
                state=model.state_dict(),
                opt=opt.state_dict(),
                rng=gen.get_state(),
                history=hist,
                seconds=elapsed,
                mean=mu.tolist(),
                sd=sd.tolist(),
                protocol=sha(B17_DIR / "protocol.md"),
            )
            tmp = resume_path.with_suffix(".tmp")
            torch.save(cp, tmp)
            tmp.replace(resume_path)
            if step == total_steps:
                tmp2 = dest.with_suffix(".tmp")
                torch.save(cp, tmp2)
                tmp2.replace(dest)

    if resume_path.exists() and dest.exists():
        resume_path.unlink()
    return dict(job=f"base_{arch}_{seed}", seconds=float(hist[-1]["seconds"]), skipped=False, val_var_a=float(hist[-1]["val_var_a"]))


def main() -> None:
    t0 = time.perf_counter()
    jobs = [(a, s, 3000, 3) for a in ARCH for s in (45, 46)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(train_base_seed, jobs))
    save_json(B17_RES / "base5_resources.json", dict(wall_s=round(time.perf_counter() - t0, 2), runs=res))
    print(f"5-seed base foundation complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
