"""Step 8: Beyond Circles — 2D Ellipse Disentangled Structure Learning & Self-Corrective Internalization (Direction D).

A single shared 1D template F_phi(s/a) predicts BOTH horizontal C^(x)(s) and vertical C^(y)(s)
autocorrelations from a 2D positive coordinate (a_x, a_y) = H(E(I)).
Trained on near-circular ellipses (|log(rx/ry)| <= 0.35), tested on unseen elongated ellipses (0.45..0.90).
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import (
    ARCH,
    B16_DATA,
    B16_DIR,
    B16_RES,
    B16_W,
    OOD,
    SEEDS,
    SPARSE,
    l,
    load_cp,
    probe,
    read_json,
    recall,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
)
from models.factory import build_encoder
from scripts.final_vit_holdout import locations

SC64 = torch.arange(64, dtype=torch.float32)
GATE_TAU = 0.005


class EllipseE2E(nn.Module):
    def __init__(self, enc: nn.Module, seed: int):
        super().__init__()
        self.enc = enc
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        torch.manual_seed(seed + 8800)
        self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 2))
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.bn(z)

    def scale(self, u: torch.Tensor) -> torch.Tensor:
        return 8.0 * softplus(1.0 + u) + 1e-5

    def coord(self, x: torch.Tensor) -> torch.Tensor:
        _, zb = self.encode(x)
        return self.scale(self.h(zb))

    def law_1d(self, a_col: torch.Tensor, sc: torch.Tensor, mean: float, sd: float) -> torch.Tensor:
        return self.F((sc[None, :] / a_col.clamp(min=1e-4)).unsqueeze(-1)).squeeze(-1) * sd + mean


def build_ell_model(arch: str, seed: int) -> EllipseE2E:
    cfg = read_json(locations(arch, OOD, "D01", seed)[0] / "config.json")
    torch.manual_seed(seed + 8800)
    enc = build_encoder(cfg)
    return EllipseE2E(enc, seed)


def lr_cos(step: int, total: int, warmup: int = 50) -> float:
    if step <= warmup:
        return max(1, step) / float(warmup)
    prog = min(1.0, (step - warmup) / float(max(1, total - warmup)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def load_ell_data():
    tr_x = np.load(B16_DATA / "ell_train.npy")
    tr_cx = np.load(B16_DATA / "ell_train_cx.npy").astype(np.float32)
    tr_cy = np.load(B16_DATA / "ell_train_cy.npy").astype(np.float32)
    va_x = np.load(B16_DATA / "ell_val.npy")[:256]
    va_cx = np.load(B16_DATA / "ell_val_cx.npy")[:256].astype(np.float32)
    va_cy = np.load(B16_DATA / "ell_val_cy.npy")[:256].astype(np.float32)
    sc_x = np.load(B16_DATA / "ell_sc_elong.npy")
    sc_cx = np.load(B16_DATA / "ell_sc_elong_cx.npy").astype(np.float32)
    sc_cy = np.load(B16_DATA / "ell_sc_elong_cy.npy").astype(np.float32)
    pooled = np.concatenate([tr_cx[:, SPARSE], tr_cy[:, SPARSE]], axis=0)
    mv, sv = float(pooled.mean()), float(max(pooled.std(), 1e-6))
    return tr_x, tr_cx, tr_cy, va_x, va_cx, va_cy, sc_x, sc_cx, sc_cy, mv, sv


def train_ell_base(args: tuple[str, int, int, int]) -> dict:
    arch, seed, steps, threads = args
    torch.set_num_threads(threads)
    kname = f"ell_base_{arch}_{seed}"
    dest = B16_W / f"{kname}.{steps}.pt"
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=kname, seconds=float(cp["seconds"]), skipped=True)

    t0 = time.perf_counter()
    tr_x, tr_cx, tr_cy, va_x, va_cx, va_cy, _, _, _, mv, sv = load_ell_data()
    model = build_ell_model(arch, seed)
    opt = torch.optim.Adam(
        [
            {"params": list(model.h.parameters()) + list(model.F.parameters()), "lr": 5e-3},
            {"params": list(model.enc.parameters()), "lr": 3e-4},
        ]
    )
    gen = torch.Generator().manual_seed(seed + 16800)
    n_tr = len(tr_x)
    hist = []
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=80)
        opt.param_groups[0]["lr"] = 5e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac
        ix = torch.randint(n_tr, (32,), generator=gen).numpy()
        xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
        cx_b = torch.from_numpy(tr_cx[ix])
        cy_b = torch.from_numpy(tr_cy[ix])
        model.train()
        a = model.coord(xb)  # (32, 2)
        px = model.law_1d(a[:, 0:1], SC64, mv, sv)
        py = model.law_1d(a[:, 1:2], SC64, mv, sv)
        loss = 0.5 * (((px - cx_b) / sv).square().mean() + ((py - cy_b) / sv).square().mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                xva = torch.from_numpy(va_x[:, None]).float() / 255.0
                av = model.coord(xva)
                vres = 0.5 * (
                    (model.law_1d(av[:, 0:1], SC64, mv, sv) - torch.from_numpy(va_cx)).square().mean()
                    + (model.law_1d(av[:, 1:2], SC64, mv, sv) - torch.from_numpy(va_cy)).square().mean()
                )
            hist.append(dict(step=step, val_resid=float(vres), var_ax=float(av[:, 0].var()), var_ay=float(av[:, 1].var())))
            print(f"{kname} step={step}/{steps} val_res={float(vres):.6f}", flush=True)

    sec = time.perf_counter() - t0
    cp = dict(
        job=["ell_base", arch, seed],
        step=steps,
        state=model.state_dict(),
        history=hist,
        mean=[mv],
        sd=[sv],
        seconds=sec,
        protocol=sha(B16_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    return dict(job=kname, seconds=sec, skipped=False)


def train_ell_int(args: tuple[str, int, str, int, int, int]) -> dict:
    arch, seed, method, base_steps, steps, threads = args
    torch.set_num_threads(threads)
    kname = f"ell_{method}_{arch}_{seed}"
    dest = B16_W / f"{kname}.{steps}.pt"
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=kname, seconds=float(cp["seconds"]), skipped=True)

    t0 = time.perf_counter()
    tr_x, tr_cx, tr_cy, va_x, va_cx, va_cy, sc_x, sc_cx, sc_cy, mv, sv = load_ell_data()
    base_cp = load_cp(B16_W / f"ell_base_{arch}_{seed}.{base_steps}.pt")
    model = build_ell_model(arch, seed)
    model.load_state_dict(base_cp["state"])
    for p in model.F.parameters():
        p.requires_grad_(False)
    law_fn = lambda a_col, sc: model.law_1d(a_col, sc, mv, sv)

    opt = torch.optim.Adam(
        [
            {"params": list(model.h.parameters()), "lr": 3e-3},
            {"params": list(model.enc.parameters()), "lr": 2e-4},
        ]
    )
    gen = torch.Generator().manual_seed(seed + 16900)
    n_tr, n_sc = len(tr_x), len(sc_x)
    hist = []

    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        opt.param_groups[1]["lr"] = 2e-4 * fac
        ib = torch.randint(n_tr, (16,), generator=gen).numpy()
        ip = torch.randint(n_sc, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([tr_x[ib], sc_x[ip]], axis=0)[:, None]).float() / 255.0
        cxb = torch.from_numpy(np.concatenate([tr_cx[ib], sc_cx[ip]], axis=0))
        cyb = torch.from_numpy(np.concatenate([tr_cy[ib], sc_cy[ip]], axis=0))

        model.train()
        a0 = model.coord(xb)
        if method == "ContStruct":
            px = law_fn(a0[:, 0:1], SC64)
            py = law_fn(a0[:, 1:2], SC64)
            loss = 0.5 * (((px - cxb) / sv).square().mean() + ((py - cyb) / sv).square().mean())
            g_acc = 1.0
        elif method == "SC-Learned":
            with torch.no_grad():
                r0x = (law_fn(a0[:, 0:1], SC64) - cxb).square().mean(dim=1)
                r0y = (law_fn(a0[:, 1:2], SC64) - cyb).square().mean(dim=1)
                ax_s, rx_s, _ = solve_gn_log(law_fn, a0[:, 0:1], cxb, SC64, steps=5)
                ay_s, ry_s, _ = solve_gn_log(law_fn, a0[:, 1:2], cyb, SC64, steps=5)
                wx = ((rx_s < r0x + 1e-6) & (rx_s < GATE_TAU)).float()
                wy = ((ry_s < r0y + 1e-6) & (ry_s < GATE_TAU)).float()
                g_acc = float(0.5 * (wx.mean() + wy.mean()))
            lx = ((wx * (a0[:, 0:1].log() - ax_s.log()).squeeze(-1).square()).sum() / wx.sum()) if wx.sum() > 0 else 0.0
            ly = ((wy * (a0[:, 1:2].log() - ay_s.log()).squeeze(-1).square()).sum() / wy.sum()) if wy.sum() > 0 else 0.0
            loss = 0.5 * (lx + ly)
        else:
            raise ValueError(method)

        opt.zero_grad(set_to_none=True)
        if isinstance(loss, torch.Tensor) and loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 200 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                xva = torch.from_numpy(va_x[:, None]).float() / 255.0
                av = model.coord(xva)
                vres = 0.5 * (
                    (law_fn(av[:, 0:1], SC64) - torch.from_numpy(va_cx)).square().mean()
                    + (law_fn(av[:, 1:2], SC64) - torch.from_numpy(va_cy)).square().mean()
                )
            hist.append(dict(step=step, val_resid=float(vres), gate_accept=g_acc))
            print(f"{kname} step={step}/{steps} val_res={float(vres):.6f} gate={g_acc:.3f}", flush=True)

    sec = time.perf_counter() - t0
    cp = dict(
        job=["ell_int", arch, seed, method],
        step=steps,
        state=model.state_dict(),
        history=hist,
        mean=[mv],
        sd=[sv],
        seconds=sec,
        protocol=sha(B16_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    return dict(job=kname, seconds=sec, skipped=False)


@torch.no_grad()
def forward_ell(model: EllipseE2E, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, cs = [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        z, zb = model.encode(xb)
        a = model.scale(model.h(zb))
        zs.append(z.cpu().numpy())
        cs.append(a.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def eval_2d(a_tr: np.ndarray, rxy_tr: np.ndarray, a_te: np.ndarray, rxy_te: np.ndarray, quad: np.ndarray, cand: np.ndarray) -> dict:
    """Evaluate 2D vector relation transfer, aspect-ratio recovery, and probe-free 2D retrieval MRR."""
    dec_x = probe(a_tr[:, 0:1], rxy_tr[:, 0], True)
    dec_y = probe(a_tr[:, 1:2], rxy_tr[:, 1], True)
    qa, qb, qc, qd = quad.T
    out = a_te[qc] + (a_te[qb] - a_te[qa])
    px = dec_x(out[:, 0:1])
    py = dec_y(out[:, 1:2])
    ex = px - rxy_te[qd, 0]
    ey = py - rxy_te[qd, 1]
    e2d = np.sqrt(ex ** 2 + ey ** 2)

    # Single-image aspect-ratio recovery: log(r_x / r_y)
    sx = dec_x(a_te[:, 0:1]).clip(0.5)
    sy = dec_y(a_te[:, 1:2]).clip(0.5)
    ar_pred = np.log(sx / sy)
    ar_true = np.log(rxy_te[:, 0] / rxy_te[:, 1])

    # Probe-free 2D retrieval MRR over 32 candidates
    q_delta = a_te[qb] - a_te[qa]  # (Q, 2)
    c_delta = a_te[cand[:, :, 1]] - a_te[cand[:, :, 0]]  # (Q, 32, 2)
    dists = np.linalg.norm(c_delta - q_delta[:, None, :], axis=-1)  # (Q, 32)
    ranks = 1 + (dists < dists[:, 0:1]).sum(axis=1)
    rec = recall(ranks)
    return dict(
        rmse_2d=float(np.sqrt(np.mean(e2d ** 2))),
        rmse_rx=rms(ex),
        rmse_ry=rms(ey),
        single_rx=rms(sx - rxy_te[:, 0]),
        single_ry=rms(sy - rxy_te[:, 1]),
        ar_log_rmse=rms(ar_pred - ar_true),
        mrr=rec["mrr"],
        r1=rec["recall1"],
    )


def evaluate_ellipses(base_steps: int, int_steps: int) -> None:
    torch.set_num_threads(4)
    tr_x = np.load(B16_DATA / "ell_train.npy")
    tr_meta = np.load(B16_DATA / "ell_train_meta.npy")
    tr_cx = np.load(B16_DATA / "ell_train_cx.npy")
    tr_cy = np.load(B16_DATA / "ell_train_cy.npy")

    tests = {}
    for tname in ("ell_test_id", "ell_test_ood"):
        with np.load(B16_DATA / f"{tname}_pairs.npz") as z:
            tests[tname] = (
                np.load(B16_DATA / f"{tname}.npy"),
                np.load(B16_DATA / f"{tname}_meta.npy"),
                np.load(B16_DATA / f"{tname}_cx.npy"),
                np.load(B16_DATA / f"{tname}_cy.npy"),
                z["quad"],
                z["cand"],
            )

    rows = []
    enc_rows = []

    # 1. Scalar area baseline sqrt(area/pi) duplicated into 2D -> proves area shortcut fails on aspect ratio!
    area_tr = np.sqrt(tr_x.astype(np.float64).sum((1, 2)) / (255.0 * np.pi))
    a_area_tr = np.stack([area_tr, area_tr], axis=1)
    for tname, (tx, tmeta, _, _, q, cand) in tests.items():
        area_te = np.sqrt(tx.astype(np.float64).sum((1, 2)) / (255.0 * np.pi))
        a_area_te = np.stack([area_te, area_te], axis=1)
        sc_m = eval_2d(a_area_tr, tr_meta[:, :2], a_area_te, tmeta[:, :2], q, cand)
        rows.append(dict(arch="pixels", seed=0, method="ScalarArea_Sqrt", mode="fixed_prior", test=tname, **sc_m))

    # 2. Evaluate Ell-Base, Ell-Base+2D-GN5, Ell-ContStruct, Ell-SC-Learned + Frozen-Encoder Linear Probe
    for arch, seed in product(ARCH, SEEDS):
        for mname, fpath in [
            ("Ell-Base", B16_W / f"ell_base_{arch}_{seed}.{base_steps}.pt"),
            ("Ell-ContStruct", B16_W / f"ell_ContStruct_{arch}_{seed}.{int_steps}.pt"),
            ("Ell-SC-Learned", B16_W / f"ell_SC-Learned_{arch}_{seed}.{int_steps}.pt"),
        ]:
            cp = load_cp(fpath)
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            model = build_ell_model(arch, seed)
            model.load_state_dict(cp["state"])
            model.eval()
            law_fn = lambda a_col, sc: model.law_1d(a_col, sc, mv, sv)

            z_tr, a_tr = forward_ell(model, tr_x)
            # Frozen-encoder re-initialized linear Ridge probe (ONLY on near-circular ell_train!)
            ridge_x = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 0])
            ridge_y = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 1])
            ridge_ar = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 3])

            for tname, (tx, tmeta, tcx, tcy, q, cand) in tests.items():
                z_te, a_te = forward_ell(model, tx)
                # Pure forward (correction removed!)
                m_fwd = eval_2d(a_tr, tr_meta[:, :2], a_te, tmeta[:, :2], q, cand)
                rows.append(dict(arch=arch, seed=seed, method=mname, mode="pure_forward", test=tname, **m_fwd))

                # Frozen-encoder independent linear readout
                px_r = ridge_x.predict(z_te)
                py_r = ridge_y.predict(z_te)
                par_r = ridge_ar.predict(z_te)
                enc_rows.append(
                    dict(
                        arch=arch,
                        seed=seed,
                        method=mname,
                        test=tname,
                        enc_ridge_rx_rmse=rms(px_r - tmeta[:, 0]),
                        enc_ridge_ry_rmse=rms(py_r - tmeta[:, 1]),
                        enc_ridge_2d_rmse=float(np.sqrt(np.mean((px_r - tmeta[:, 0]) ** 2 + (py_r - tmeta[:, 1]) ** 2))),
                        enc_ridge_ar_rmse=rms(par_r - tmeta[:, 3]),
                    )
                )

                # Hybrid 2D GN-log-5 self-correction for Ell-Base
                if mname == "Ell-Base":
                    a0_t = torch.tensor(a_te, dtype=torch.float32)
                    ax_s, _, _ = solve_gn_log(law_fn, a0_t[:, 0:1], torch.tensor(tcx), SC64, steps=5)
                    ay_s, _, _ = solve_gn_log(law_fn, a0_t[:, 1:2], torch.tensor(tcy), SC64, steps=5)
                    a_sc_te = np.concatenate([ax_s.numpy(), ay_s.numpy()], axis=1)
                    # Calibrate train with 2D GN-log-5
                    a0_tr_t = torch.tensor(a_tr, dtype=torch.float32)
                    ax_tr_s, _, _ = solve_gn_log(law_fn, a0_tr_t[:, 0:1], torch.tensor(tr_cx), SC64, steps=5)
                    ay_tr_s, _, _ = solve_gn_log(law_fn, a0_tr_t[:, 1:2], torch.tensor(tr_cy), SC64, steps=5)
                    a_sc_tr = np.concatenate([ax_tr_s.numpy(), ay_tr_s.numpy()], axis=1)
                    m_gn = eval_2d(a_sc_tr, tr_meta[:, :2], a_sc_te, tmeta[:, :2], q, cand)
                    rows.append(dict(arch=arch, seed=seed, method="Ell-Base+2D-GN5", mode="hybrid_SC", test=tname, **m_gn))

    df = save_csv(B16_RES / "ellipse_metrics.csv", rows)
    df_e = save_csv(B16_RES / "ellipse_encoder_probes.csv", enc_rows)
    print("\n=== 2D ELLIPSE SUMMARY (3-seed mean) ===")
    print(df.groupby(["test", "arch", "method", "mode"])[["rmse_2d", "ar_log_rmse", "mrr"]].mean().round(4).to_string())
    print("\n=== 2D ELLIPSE FROZEN ENCODER LINEAR PROBES ===")
    print(df_e.groupby(["test", "arch", "method"])[["enc_ridge_2d_rmse", "enc_ridge_ar_rmse"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-steps", type=int, default=1200)
    ap.add_argument("--int-steps", type=int, default=600)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_jobs = [(a, s, args.base_steps, args.threads) for a, s in product(ARCH, SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        r_base = list(pool.map(train_ell_base, base_jobs))

    int_jobs = [(a, s, m, args.base_steps, args.int_steps, args.threads) for m, a, s in product(["ContStruct", "SC-Learned"], ARCH, SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        r_int = list(pool.map(train_ell_int, int_jobs))

    wall = time.perf_counter() - t0
    save_json(B16_RES / "ellipse_resources.json", dict(wall_seconds=wall, base_runs=r_base, int_runs=r_int))
    evaluate_ellipses(args.base_steps, args.int_steps)


if __name__ == "__main__":
    main()
