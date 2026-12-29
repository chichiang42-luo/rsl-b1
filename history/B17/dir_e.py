"""Phase 8: Direction E — Multi-Dimensional Geometric Structures (Level 2 Axis-Aligned Ellipses, Level 3/4 Rotated+Translated Ellipses, Level 5 Rectangles).

Produces:
  - B17/results/multidimensional.csv
  - B17/results/dir_e_resources.json
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import (
    ARCH,
    B16_DATA,
    OOD,
    SPARSE,
    analytical_disk_law,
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
from B16.ellipses import eval_2d
from B17.common import (
    B17_DATA,
    B17_DIR,
    B17_RES,
    B17_W,
    SC64,
    SEEDS3,
    SEEDS5,
    affine_quotient_view,
    image_moments_2nd_ellipse,
    lr_cos,
)
from models.factory import build_encoder
from scripts.final_vit_holdout import locations

# 4 unit ray vectors: 0°, 45°, 90°, 135°
RAY_U = torch.tensor([
    [1.0, 0.0],
    [math.sqrt(0.5), math.sqrt(0.5)],
    [0.0, 1.0],
    [-math.sqrt(0.5), math.sqrt(0.5)],
], dtype=torch.float32)  # (4, 2)


# ---------------------------------------------------------------------------
# Level 2: Axis-Aligned 2D Ellipse Models (2D coordinates a_x, a_y + shared 49-param F_phi)
# ---------------------------------------------------------------------------

class Ell2Model(nn.Module):
    def __init__(self, arch: str, seed: int, free_head: bool = False):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 18200)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.free_head = free_head
        self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 2))
        self.lin_rel = nn.Linear(128, 2)
        if free_head:
            self.F_free = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 128))
            self.F = None
        else:
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
            self.F_free = None

    def encode(self, x: torch.Tensor):
        z = self.enc(x)
        return z, self.bn(z)

    def scale(self, u: torch.Tensor) -> torch.Tensor:
        return 8.0 * softplus(1.0 + u) + 1e-5

    def coord(self, x: torch.Tensor) -> torch.Tensor:
        _, zb = self.encode(x)
        return self.scale(self.h(zb))

    def law_1d(self, a_col: torch.Tensor, sc: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        return self.F((sc[None, :] / a_col.clamp(min=1e-4)).unsqueeze(-1)).squeeze(-1) * sv + mv


@torch.no_grad()
def forward_ell2(model: Ell2Model, imgs: np.ndarray):
    model.eval()
    zs, cs = [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        z, zb = model.encode(xb)
        zs.append(z.numpy()); cs.append(model.scale(model.h(zb)).numpy())
    return np.concatenate(zs, 0), np.concatenate(cs, 0)


# ---------------------------------------------------------------------------
# Level 3/4: Rotated Ellipse 3-DOF SPD Quadratic Form Model (Q = L L^T + shared 49-param F_phi)
# ---------------------------------------------------------------------------

class Ell3SPDModel(nn.Module):
    """Predicts 3 Cholesky parameters p = (u11, l21, u22) defining 2x2 SPD matrix Q = L L^T:
       L = [[exp(u11), 0], [l21, exp(u22)]], scaled around ~1/12 px^{-1}.
    """

    def __init__(self, arch: str, seed: int, free_head: bool = False, use_quotient: bool = False):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 18300)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.free_head = free_head
        self.use_quotient = use_quotient
        self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 3))
        self.lin_rel = nn.Linear(128, 3)
        if free_head:
            self.F_free = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 128))
            self.F = None
        else:
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
            self.F_free = None

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            x, _ = affine_quotient_view(x, detrend_linear=True)
        z = self.enc(x)
        return z, self.bn(z)

    def raw_params(self, zb: torch.Tensor) -> torch.Tensor:
        # Center log-diagonal around log(1/12) ≈ -2.485 for clean conditioning
        raw = self.h(zb)
        u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
        l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
        u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
        return torch.stack([u11, l21, u22], dim=1)

    @staticmethod
    def params_to_ray_inv_scales(p: torch.Tensor) -> torch.Tensor:
        """Compute ||L^T u_k||_2 for k=0..3 -> shape (B, 4)."""
        l11 = p[:, 0].exp()
        l21 = p[:, 1]
        l22 = p[:, 2].exp()
        # L^T u = [l11*ux + l21*uy, l22*uy]
        ux = RAY_U[None, :, 0]  # (1, 4)
        uy = RAY_U[None, :, 1]  # (1, 4)
        v1 = l11[:, None] * ux + l21[:, None] * uy
        v2 = l22[:, None] * uy
        return torch.sqrt((v1 * v1 + v2 * v2).clamp(min=1e-10))  # (B, 4)

    @staticmethod
    def params_to_Q_np(p_np: np.ndarray) -> np.ndarray:
        l11 = np.exp(p_np[:, 0])
        l21 = p_np[:, 1]
        l22 = np.exp(p_np[:, 2])
        Q = np.zeros((len(p_np), 2, 2), dtype=np.float64)
        Q[:, 0, 0] = l11 * l11
        Q[:, 0, 1] = l11 * l21
        Q[:, 1, 0] = l11 * l21
        Q[:, 1, 1] = l21 * l21 + l22 * l22
        return Q

    def predict_4ray(self, p: torch.Tensor, lags: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        """Predict (B, 4, 32) unstandardized 4-ray curves via shared 49-param F_phi(s * ||L^T u_k||)."""
        inv_a = self.params_to_ray_inv_scales(p)  # (B, 4)
        t = lags[None, :, :] * inv_a[:, :, None]  # (B, 4, 32)
        return self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv


@torch.no_grad()
def solve_gn_spd_3d(pred_fn, p0: torch.Tensor, Y4: torch.Tensor, lags: torch.Tensor, steps: int = 5, damping: float = 1e-3):
    """Vectorized 3-DOF damped Gauss-Newton on Cholesky parameters p = (u11, l21, u22)."""
    p = p0.detach().clone()
    eps = 2e-3
    B = len(p)
    r = (pred_fn(p, lags) - Y4).reshape(B, -1)  # (B, 128)
    cur_mse = r.square().mean(dim=1)
    lam = torch.full((B,), damping)
    eye3 = torch.eye(3)[None]

    for _ in range(steps):
        Js = []
        for j in range(3):
            dp = torch.zeros_like(p); dp[:, j] = eps
            pj = (pred_fn(p + dp, lags) - pred_fn(p - dp, lags)) / (2.0 * eps)
            Js.append(pj.reshape(B, -1))
        J = torch.stack(Js, dim=2)  # (B, 128, 3)
        JTJ = torch.bmm(J.transpose(1, 2), J) / 128.0 + lam[:, None, None] * eye3
        JTr = torch.bmm(J.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) / 128.0
        try:
            delta = -torch.linalg.solve(JTJ, JTr.unsqueeze(-1)).squeeze(-1)
        except Exception:
            delta = -JTr / (lam[:, None] + 1e-2)
        delta = delta.clamp(-0.35, 0.35)
        p_try = p + delta
        p_try[:, 0].clamp_(-4.5, -0.5); p_try[:, 1].clamp_(-0.5, 0.5); p_try[:, 2].clamp_(-4.5, -0.5)
        r_try = (pred_fn(p_try, lags) - Y4).reshape(B, -1)
        mse_try = r_try.square().mean(dim=1)
        acc = mse_try < cur_mse
        p = torch.where(acc[:, None], p_try, p)
        r = torch.where(acc[:, None], r_try, r)
        cur_mse = torch.where(acc, mse_try, cur_mse)
        lam = torch.where(acc, (lam * 0.5).clamp(min=1e-6), (lam * 5.0).clamp(max=10.0))
    return p.detach(), cur_mse.detach()


def eval_spd_Q(Q_tr: np.ndarray, meta_tr: np.ndarray, Q_te: np.ndarray, meta_te: np.ndarray) -> dict:
    """Calibrate single global scale factor k_Q on train ONLY, then evaluate axes, aspect ratio, angle (deg)."""
    def decompose(Q_arr):
        N = len(Q_arr)
        rmaj = np.zeros(N); rmin = np.zeros(N); th = np.zeros(N)
        for i in range(N):
            eigv, eigvec = np.linalg.eigh(Q_arr[i])
            eigv = np.clip(eigv, 1e-8, None)
            # Smallest eigenvalue of Q corresponds to LARGEST semi-axis r_maj!
            rmaj[i] = 1.0 / math.sqrt(eigv[0])
            rmin[i] = 1.0 / math.sqrt(eigv[1])
            vm = eigvec[:, 0]
            th[i] = math.atan2(vm[1], vm[0]) % math.pi
        return rmaj, rmin, th

    tr_maj, tr_min, _ = decompose(Q_tr)
    te_maj, te_min, te_th = decompose(Q_te)
    # Single scalar gauge factor fitted strictly on train
    k_scale = float(np.median(np.concatenate([meta_tr[:, 0] / np.clip(tr_maj, 1e-4, None), meta_tr[:, 1] / np.clip(tr_min, 1e-4, None)])))
    p_maj = te_maj * k_scale
    p_min = te_min * k_scale
    e_2d = np.sqrt((p_maj - meta_te[:, 0]) ** 2 + (p_min - meta_te[:, 1]) ** 2)
    ar_pred = np.log(np.clip(p_maj, 0.2, None) / np.clip(p_min, 0.2, None))
    ar_true = meta_te[:, 3]
    # Periodic angle error in degrees on non-circular ellipses (ar >= 0.25)
    mask_el = ar_true >= 0.25
    dth = np.abs(te_th - meta_te[:, 2]) % math.pi
    dth = np.minimum(dth, math.pi - dth) * (180.0 / math.pi)
    ang_mae = float(dth[mask_el].mean()) if mask_el.any() else float(dth.mean())
    return dict(
        rmse_2d=rms(e_2d),
        rmse_rmaj=rms(p_maj - meta_te[:, 0]),
        rmse_rmin=rms(p_min - meta_te[:, 1]),
        ar_log_rmse=rms(ar_pred - ar_true),
        angle_deg_mae=ang_mae,
    )


# ---------------------------------------------------------------------------
# Training Workers (Level 2 & Level 3)
# ---------------------------------------------------------------------------

def train_ell2_job(args: tuple[str, int, str, int, int]) -> dict:
    arch, seed, method, steps, threads = args
    torch.set_num_threads(threads)
    dest = B17_W / f"ell2_{arch}_{seed}_{method}.{steps}.pt"
    if dest.exists():
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    t0 = time.perf_counter()
    tr_x = np.load(B16_DATA / "ell_train.npy")
    tr_cx = np.load(B16_DATA / "ell_train_cx.npy").astype(np.float32)
    tr_cy = np.load(B16_DATA / "ell_train_cy.npy").astype(np.float32)
    sc_x = np.load(B17_DATA / "ell2_sc_mid.npy")
    sc_cx = np.load(B17_DATA / "ell2_sc_mid_cx.npy").astype(np.float32)
    sc_cy = np.load(B17_DATA / "ell2_sc_mid_cy.npy").astype(np.float32)
    pooled = np.concatenate([tr_cx[:, SPARSE], tr_cy[:, SPARSE]], 0)
    mv, sv = float(pooled.mean()), float(max(pooled.std(), 1e-6))

    free_head = method == "FreeRelNet"
    model = Ell2Model(arch, seed, free_head=free_head)
    if method not in ("Ell2-Base", "FreeRelNet"):
        bcp = load_cp(B17_W / f"ell2_{arch}_{seed}_Ell2-Base.1000.pt")
        model.load_state_dict(bcp["state"], strict=False)
        for p in model.F.parameters():
            p.requires_grad_(False)
        # Init lin_rel on train without labels
        model.eval()
        with torch.no_grad():
            zb_i, q_i = [], []
            for i in range(0, 512, 128):
                _, zb = model.encode(torch.from_numpy(tr_x[i : i + 128, None]).float() / 255.0)
                zb_i.append(zb); q_i.append(model.scale(model.h(zb)).log())
            reg0 = Ridge(alpha=1.0).fit(torch.cat(zb_i, 0).numpy(), torch.cat(q_i, 0).numpy())
            model.lin_rel.weight.copy_(torch.tensor(reg0.coef_, dtype=torch.float32))
            model.lin_rel.bias.copy_(torch.tensor(reg0.intercept_, dtype=torch.float32))

    head_p = list(model.h.parameters()) + list(model.lin_rel.parameters()) + (list(model.F_free.parameters()) if free_head else list(model.F.parameters()))
    opt = torch.optim.Adam([
        {"params": [p for p in head_p if p.requires_grad], "lr": 4e-3 if method in ("Ell2-Base", "FreeRelNet") else 3e-3},
        {"params": list(model.enc.parameters()), "lr": 3e-4 if method in ("Ell2-Base", "FreeRelNet") else 2e-4},
    ])
    gen = torch.Generator().manual_seed(seed + 18250)
    law = (lambda a_col, sc: model.law_1d(a_col, sc, mv, sv)) if not free_head else None
    n_tr, n_sc = len(tr_x), len(sc_x)

    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = (4e-3 if method in ("Ell2-Base", "FreeRelNet") else 3e-3) * fac
        opt.param_groups[1]["lr"] = (3e-4 if method in ("Ell2-Base", "FreeRelNet") else 2e-4) * fac

        if method == "Ell2-Base":
            ix = torch.randint(n_tr, (32,), generator=gen).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            ycx, ycy = torch.from_numpy(tr_cx[ix]), torch.from_numpy(tr_cy[ix])
        else:
            it = torch.randint(n_tr, (16,), generator=gen).numpy()
            is_ = torch.randint(n_sc, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([tr_x[it], sc_x[is_]], 0)[:, None]).float() / 255.0
            ycx = torch.from_numpy(np.concatenate([tr_cx[it], sc_cx[is_]], 0))
            ycy = torch.from_numpy(np.concatenate([tr_cy[it], sc_cy[is_]], 0))

        model.train()
        _, zb = model.encode(xb)
        a0 = model.scale(model.h(zb))
        q0 = a0.log()

        if method == "FreeRelNet":
            pred = model.F_free(q0)
            tgt = torch.cat([(ycx - mv) / sv, (ycy - mv) / sv], dim=1)
            loss = (pred - tgt).square().mean()
        elif method in ("Ell2-Base", "Ell2-DirectStruct"):
            px = law(a0[:, 0:1], SC64); py = law(a0[:, 1:2], SC64)
            loss = 0.5 * (((px - ycx) / sv).square().mean() + ((py - ycy) / sv).square().mean())
        else:
            with torch.no_grad():
                ax_s, rx_s, _ = solve_gn_log(law, a0[:, 0:1], ycx, SC64, steps=5)
                ay_s, ry_s, _ = solve_gn_log(law, a0[:, 1:2], ycy, SC64, steps=5)
                q_star = torch.cat([ax_s.log(), ay_s.log()], dim=1)
                w = ((rx_s < 0.005) & (ry_s < 0.005)).float()
                if w.sum() < 1:
                    w = torch.ones_like(w)
            if method == "Ell2-SC-Learned":
                loss = (w[:, None] * (q0 - q_star).square()).sum() / (2.0 * w.sum())
            elif method == "Ell2-RSL-Unified":
                perm = torch.randperm(len(q0), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                l_ans = (w[:, None] * (q0 - q_star).square()).sum() / (2.0 * w.sum())
                q_lin = model.lin_rel(zb)
                l_rel_z = (wp[:, None] * ((q_lin - q_lin[perm]) - (q_star - q_star[perm])).square()).sum() / (2.0 * wp.sum())
                l_rel_h = (wp[:, None] * ((q0 - q0[perm]) - (q_star - q_star[perm])).square()).sum() / (2.0 * wp.sum())
                loss = 0.4 * l_ans + 0.3 * l_rel_h + 0.5 * l_rel_z
            else:
                raise ValueError(method)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    sec = time.perf_counter() - t0
    cp = dict(job=["ell2", arch, seed, method], steps=steps, state=model.state_dict(), mean=[mv], sd=[sv], seconds=sec, protocol=sha(B17_DIR / "protocol.md"))
    tmp = dest.with_suffix(".tmp"); torch.save(cp, tmp); tmp.replace(dest)
    print(f"Done ell2_{arch}_{seed}_{method:18s}: t={sec:.1f}s", flush=True)
    return dict(job=dest.stem, seconds=sec, skipped=False)


def train_ell3_job(args: tuple[str, int, str, int, int]) -> dict:
    arch, seed, method, steps, threads = args
    torch.set_num_threads(threads)
    dest = B17_W / f"ell3_{arch}_{seed}_{method}.{steps}.pt"
    if dest.exists():
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    t0 = time.perf_counter()
    tr_x = np.load(B17_DATA / "ell3_train.npy")
    tr_4 = np.load(B17_DATA / "ell3_train_4ray.npy")
    sc_x = np.load(B17_DATA / "ell3_sc_pool.npy")
    sc_4 = np.load(B17_DATA / "ell3_sc_pool_4ray.npy")
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)
    mv, sv = float(tr_4.mean()), float(max(tr_4.std(), 1e-6))

    free_head = method == "FreeRelNet"
    use_quot = method == "Ell3-RSL-Unified-Quot"
    model = Ell3SPDModel(arch, seed, free_head=free_head, use_quotient=use_quot)
    if method in ("Ell3-DirectStruct", "Ell3-SC-Learned", "Ell3-RSL-Unified"):
        bcp = load_cp(B17_W / f"ell3_{arch}_{seed}_Ell3-Base.1000.pt")
        model.load_state_dict(bcp["state"], strict=False)
        for p in model.F.parameters():
            p.requires_grad_(False)
        model.eval()
        with torch.no_grad():
            zb_i, p_i = [], []
            for i in range(0, 512, 128):
                _, zb = model.encode(torch.from_numpy(tr_x[i : i + 128, None]).float() / 255.0)
                zb_i.append(zb); p_i.append(model.raw_params(zb))
            reg0 = Ridge(alpha=1.0).fit(torch.cat(zb_i, 0).numpy(), torch.cat(p_i, 0).numpy())
            model.lin_rel.weight.copy_(torch.tensor(reg0.coef_, dtype=torch.float32))
            model.lin_rel.bias.copy_(torch.tensor(reg0.intercept_, dtype=torch.float32))
    elif use_quot:
        # Copy learned 49-param F_phi from Ell3-Base so quotient encoder shares exact same learned law
        bcp = load_cp(B17_W / f"ell3_{arch}_{seed}_Ell3-Base.1000.pt")
        model.F.load_state_dict({k.replace("F.", ""): v for k, v in bcp["state"].items() if k.startswith("F.")})
        for p in model.F.parameters():
            p.requires_grad_(False)

    head_p = list(model.h.parameters()) + list(model.lin_rel.parameters()) + (list(model.F_free.parameters()) if free_head else list(model.F.parameters()))
    is_scratch = method in ("Ell3-Base", "FreeRelNet", "Ell3-RSL-Unified-Quot")
    opt = torch.optim.Adam([
        {"params": [p for p in head_p if p.requires_grad], "lr": 4e-3 if is_scratch else 3e-3},
        {"params": list(model.enc.parameters()), "lr": 3e-4 if is_scratch else 2e-4},
    ])
    gen = torch.Generator().manual_seed(seed + 18350)
    pred_fn = (lambda p, lg: model.predict_4ray(p, lg, mv, sv)) if not free_head else None
    n_tr, n_sc = len(tr_x), len(sc_x)

    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = (4e-3 if is_scratch else 3e-3) * fac
        opt.param_groups[1]["lr"] = (3e-4 if is_scratch else 2e-4) * fac

        if method == "Ell3-Base":
            ix = torch.randint(n_tr, (32,), generator=gen).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            yb = torch.from_numpy(tr_4[ix])
        else:
            it = torch.randint(n_tr, (16,), generator=gen).numpy()
            is_ = torch.randint(n_sc, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([tr_x[it], sc_x[is_]], 0)[:, None]).float() / 255.0
            yb = torch.from_numpy(np.concatenate([tr_4[it], sc_4[is_]], 0))

        model.train()
        _, zb = model.encode(xb)
        p0 = model.raw_params(zb)

        if method == "FreeRelNet":
            pred = model.F_free(p0)
            loss = (pred - ((yb - mv) / sv).reshape(len(xb), -1)).square().mean()
        elif method in ("Ell3-Base", "Ell3-DirectStruct"):
            pred = pred_fn(p0, lags)
            loss = ((pred - yb) / sv).square().mean()
        else:
            with torch.no_grad():
                p_star, res_s = solve_gn_spd_3d(pred_fn, p0, yb, lags, steps=5)
                w = (res_s < 0.005).float()
                if w.sum() < 1:
                    w = torch.ones_like(w)
            if method == "Ell3-SC-Learned":
                loss = (w[:, None] * (p0 - p_star).square()).sum() / (3.0 * w.sum())
            else:
                perm = torch.randperm(len(p0), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                l_ans = (w[:, None] * (p0 - p_star).square()).sum() / (3.0 * w.sum())
                p_lin = model.lin_rel(zb)
                l_rel_z = (wp[:, None] * ((p_lin - p_lin[perm]) - (p_star - p_star[perm])).square()).sum() / (3.0 * wp.sum())
                l_rel_h = (wp[:, None] * ((p0 - p0[perm]) - (p_star - p_star[perm])).square()).sum() / (3.0 * wp.sum())
                loss = 0.4 * l_ans + 0.3 * l_rel_h + 0.5 * l_rel_z

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    sec = time.perf_counter() - t0
    cp = dict(job=["ell3", arch, seed, method], steps=steps, state=model.state_dict(), mean=[mv], sd=[sv], seconds=sec, protocol=sha(B17_DIR / "protocol.md"))
    tmp = dest.with_suffix(".tmp"); torch.save(cp, tmp); tmp.replace(dest)
    print(f"Done ell3_{arch}_{seed}_{method:22s}: t={sec:.1f}s", flush=True)
    return dict(job=dest.stem, seconds=sec, skipped=False)


def evaluate_all_multidim() -> None:
    torch.set_num_threads(4)
    rows = []

    # ================== LEVEL 2 EVALUATION ==================
    tr_x = np.load(B16_DATA / "ell_train.npy")
    tr_meta = np.load(B16_DATA / "ell_train_meta.npy")
    tr_cx = np.load(B16_DATA / "ell_train_cx.npy")
    tr_cy = np.load(B16_DATA / "ell_train_cy.npy")
    l2_tests = {}
    for tname, folder in [("ell_test_id", B16_DATA), ("ell2_test_mid", B17_DATA), ("ell2_test_extreme", B17_DATA)]:
        with np.load(folder / f"{tname}_pairs.npz") as z:
            l2_tests[tname] = (
                np.load(folder / f"{tname}.npy"),
                np.load(folder / f"{tname}_meta.npy"),
                np.load(folder / f"{tname}_cx.npy"),
                np.load(folder / f"{tname}_cy.npy"),
                z["quad"],
                z["cand"],
            )

    # Analytical Baselines for Level 2: ScalarArea_Sqrt, ImageMoments_2nd, FixedLaw_F0+GN5
    area_tr = np.sqrt(tr_x.astype(np.float64).sum((1, 2)) / (255.0 * np.pi))
    a_area_tr = np.stack([area_tr, area_tr], 1)
    mom_tr = image_moments_2nd_ellipse(tr_x, border_mode="median")
    a_mom_tr = np.stack([np.sqrt(np.clip(mom_tr["S"][:, 0, 0], 1e-4, None)), np.sqrt(np.clip(mom_tr["S"][:, 1, 1], 1e-4, None))], 1)
    with torch.no_grad():
        ax_f0_tr, _, _ = solve_gn_log(analytical_disk_law, torch.full((len(tr_cx), 1), 12.0), torch.tensor(tr_cx), SC64, steps=8)
        ay_f0_tr, _, _ = solve_gn_log(analytical_disk_law, torch.full((len(tr_cy), 1), 12.0), torch.tensor(tr_cy), SC64, steps=8)
    a_f0_tr = np.concatenate([ax_f0_tr.numpy(), ay_f0_tr.numpy()], 1)

    for tname, (tx, tm, tcx, tcy, q, c) in l2_tests.items():
        area_te = np.sqrt(tx.astype(np.float64).sum((1, 2)) / (255.0 * np.pi))
        rows.append(dict(level="L2_AxisEllipse", arch="pixels", seed=0, method="ScalarArea_Sqrt", mode="fixed_prior", test=tname, **eval_2d(a_area_tr, tr_meta[:, :2], np.stack([area_te, area_te], 1), tm[:, :2], q, c)))
        mom_te = image_moments_2nd_ellipse(tx, border_mode="median")
        a_mom_te = np.stack([np.sqrt(np.clip(mom_te["S"][:, 0, 0], 1e-4, None)), np.sqrt(np.clip(mom_te["S"][:, 1, 1], 1e-4, None))], 1)
        rows.append(dict(level="L2_AxisEllipse", arch="pixels", seed=0, method="ImageMoments_2nd", mode="analytic_baseline", test=tname, **eval_2d(a_mom_tr, tr_meta[:, :2], a_mom_te, tm[:, :2], q, c)))
        with torch.no_grad():
            ax_f0, _, _ = solve_gn_log(analytical_disk_law, torch.full((len(tcx), 1), 12.0), torch.tensor(tcx), SC64, steps=8)
            ay_f0, _, _ = solve_gn_log(analytical_disk_law, torch.full((len(tcy), 1), 12.0), torch.tensor(tcy), SC64, steps=8)
        rows.append(dict(level="L2_AxisEllipse", arch="pixels", seed=0, method="FixedLaw_F0", mode="fixed_prior_SC", test=tname, **eval_2d(a_f0_tr, tr_meta[:, :2], np.concatenate([ax_f0.numpy(), ay_f0.numpy()], 1), tm[:, :2], q, c)))

    for arch, seed in product(ARCH, SEEDS5):
        for mname, st in [("Ell2-Base", 1000), ("FreeRelNet", 600), ("Ell2-DirectStruct", 600), ("Ell2-SC-Learned", 600), ("Ell2-RSL-Unified", 600)]:
            cp = load_cp(B17_W / f"ell2_{arch}_{seed}_{mname}.{st}.pt")
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = Ell2Model(arch, seed, free_head=(mname == "FreeRelNet"))
            mod.load_state_dict(cp["state"]); mod.eval()
            z_tr, a_tr = forward_ell2(mod, tr_x)
            reg_x = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 0])
            reg_y = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 1])
            reg_ar = Ridge(alpha=1.0).fit(z_tr, tr_meta[:, 3])
            for tname, (tx, tm, tcx, tcy, q, c) in l2_tests.items():
                z_te, a_te = forward_ell2(mod, tx)
                m = eval_2d(a_tr, tr_meta[:, :2], a_te, tm[:, :2], q, c)
                m["enc_ridge_2d"] = float(np.sqrt(np.mean((reg_x.predict(z_te) - tm[:, 0]) ** 2 + (reg_y.predict(z_te) - tm[:, 1]) ** 2)))
                m["enc_ridge_ar"] = rms(reg_ar.predict(z_te) - tm[:, 3])
                rows.append(dict(level="L2_AxisEllipse", arch=arch, seed=seed, method=mname, mode="pure_forward", test=tname, **m))
                if mname == "Ell2-Base":
                    law_fn = lambda a_col, sc: mod.law_1d(a_col, sc, mv, sv)
                    with torch.no_grad():
                        ax_t, _, _ = solve_gn_log(law_fn, torch.tensor(a_tr[:, 0:1]), torch.tensor(tr_cx), SC64, steps=5)
                        ay_t, _, _ = solve_gn_log(law_fn, torch.tensor(a_tr[:, 1:2]), torch.tensor(tr_cy), SC64, steps=5)
                        ax_e, _, _ = solve_gn_log(law_fn, torch.tensor(a_te[:, 0:1]), torch.tensor(tcx), SC64, steps=5)
                        ay_e, _, _ = solve_gn_log(law_fn, torch.tensor(a_te[:, 1:2]), torch.tensor(tcy), SC64, steps=5)
                    mg = eval_2d(np.concatenate([ax_t.numpy(), ay_t.numpy()], 1), tr_meta[:, :2], np.concatenate([ax_e.numpy(), ay_e.numpy()], 1), tm[:, :2], q, c)
                    rows.append(dict(level="L2_AxisEllipse", arch=arch, seed=seed, method="Ell2-Base+2D-GN5", mode="hybrid_SC", test=tname, **mg))

    # ================== LEVEL 3, 4 & 5 EVALUATION ==================
    l3_tr_x = np.load(B17_DATA / "ell3_train.npy")
    l3_tr_meta = np.load(B17_DATA / "ell3_train_meta.npy")
    l3_tr_4 = np.load(B17_DATA / "ell3_train_4ray.npy")
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)

    l3_tests = {}
    for tname, lvl in [
        ("ell3_test_id", "L3_RotEllipse"),
        ("ell3_test_unseen_angle", "L3_RotEllipse"),
        ("ell4_test_pos_rot", "L4_PosRotVisEllipse"),
        ("shape5_rect_test", "L5_RectBoundary"),
    ]:
        l3_tests[tname] = (lvl, np.load(B17_DATA / f"{tname}.npy"), np.load(B17_DATA / f"{tname}_meta.npy"), np.load(B17_DATA / f"{tname}_4ray.npy"))

    # Baselines: ScalarArea_Sqrt, ImageMoments_2nd, FixedLaw_F0+GN3D
    mom3_tr = image_moments_2nd_ellipse(l3_tr_x, border_mode="plane")
    def f0_4ray(p: torch.Tensor, lg: torch.Tensor) -> torch.Tensor:
        inv_a = Ell3SPDModel.params_to_ray_inv_scales(p)  # (B, 4)
        u = (lg[None, :, :] * inv_a[:, :, None] / 2.0).clamp(0.0, 1.0 - 1e-6)
        val = (2.0 / math.pi) * (torch.acos(u) - u * torch.sqrt((1.0 - u * u).clamp(min=1e-12)))
        mask = (lg[None, :, :] * inv_a[:, :, None] < 2.0).to(val.dtype)
        return val * mask

    p0_init_tr = torch.tensor([[-2.485, 0.0, -2.485]]).repeat(len(l3_tr_4), 1)
    p_f0_tr, _ = solve_gn_spd_3d(f0_4ray, p0_init_tr[:512], torch.tensor(l3_tr_4[:512]), lags, steps=8)
    Q_f0_tr = Ell3SPDModel.params_to_Q_np(p_f0_tr.numpy())

    for tname, (lvl, tx, tm, t4) in l3_tests.items():
        # ScalarArea baseline
        ar_r = np.sqrt(np.clip(tx.astype(np.float64) - np.median(tx[:, 0, :], axis=1)[:, None, None], 0, None).sum((1, 2)) / (255.0 * np.pi))
        Q_sc = np.zeros((len(tx), 2, 2)); Q_sc[:, 0, 0] = 1.0 / np.clip(ar_r ** 2, 1.0, None); Q_sc[:, 1, 1] = Q_sc[:, 0, 0]
        rows.append(dict(level=lvl, arch="pixels", seed=0, method="ScalarArea_Sqrt", mode="fixed_prior", test=tname, **eval_spd_Q(mom3_tr["Q"], l3_tr_meta, Q_sc, tm)))

        # Exact 2nd-order central moments baseline
        mom_te = image_moments_2nd_ellipse(tx, border_mode="plane")
        rows.append(dict(level=lvl, arch="pixels", seed=0, method="ImageMoments_2nd", mode="analytic_baseline", test=tname, **eval_spd_Q(mom3_tr["Q"], l3_tr_meta, mom_te["Q"], tm)))

        # Fixed analytical F0 + GN-3D
        p0_te = torch.tensor([[-2.485, 0.0, -2.485]]).repeat(len(t4), 1)
        p_f0_te, r_f0_te = solve_gn_spd_3d(f0_4ray, p0_te, torch.tensor(t4), lags, steps=8)
        m_f0 = eval_spd_Q(Q_f0_tr, l3_tr_meta[:512], Ell3SPDModel.params_to_Q_np(p_f0_te.numpy()), tm)
        m_f0["curve_resid"] = float(r_f0_te.mean())
        rows.append(dict(level=lvl, arch="pixels", seed=0, method="FixedLaw_F0+GN3D", mode="fixed_prior_SC", test=tname, **m_f0))

    @torch.no_grad()
    def fwd_ell3(mod: Ell3SPDModel, imgs: np.ndarray):
        mod.eval()
        ps = []
        for i in range(0, len(imgs), 128):
            _, zb = mod.encode(torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0)
            ps.append(mod.raw_params(zb).numpy())
        return np.concatenate(ps, 0)

    for arch, seed in product(ARCH, SEEDS3):
        for mname, st in [
            ("Ell3-Base", 1000),
            ("FreeRelNet", 600),
            ("Ell3-DirectStruct", 600),
            ("Ell3-SC-Learned", 600),
            ("Ell3-RSL-Unified", 600),
            ("Ell3-RSL-Unified-Quot", 1000),
        ]:
            cp = load_cp(B17_W / f"ell3_{arch}_{seed}_{mname}.{st}.pt")
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = Ell3SPDModel(arch, seed, free_head=(mname == "FreeRelNet"), use_quotient=(mname == "Ell3-RSL-Unified-Quot"))
            mod.load_state_dict(cp["state"]); mod.eval()
            p_tr = fwd_ell3(mod, l3_tr_x[:1024])
            Q_tr = Ell3SPDModel.params_to_Q_np(p_tr)

            for tname, (lvl, tx, tm, t4) in l3_tests.items():
                p_te = fwd_ell3(mod, tx)
                Q_te = Ell3SPDModel.params_to_Q_np(p_te)
                m = eval_spd_Q(Q_tr, l3_tr_meta[:1024], Q_te, tm)
                if mname != "FreeRelNet":
                    with torch.no_grad():
                        m["curve_resid"] = float((mod.predict_4ray(torch.tensor(p_te), lags, mv, sv) - torch.tensor(t4)).square().mean())
                rows.append(dict(level=lvl, arch=arch, seed=seed, method=mname, mode="pure_forward", test=tname, **m))

                if mname == "Ell3-Base":
                    pfn = lambda p, lg: mod.predict_4ray(p, lg, mv, sv)
                    p_tr_s, _ = solve_gn_spd_3d(pfn, torch.tensor(p_tr[:512]), torch.tensor(l3_tr_4[:512]), lags, steps=5)
                    p_te_s, r_te_s = solve_gn_spd_3d(pfn, torch.tensor(p_te), torch.tensor(t4), lags, steps=5)
                    mg = eval_spd_Q(Ell3SPDModel.params_to_Q_np(p_tr_s.numpy()), l3_tr_meta[:512], Ell3SPDModel.params_to_Q_np(p_te_s.numpy()), tm)
                    mg["curve_resid"] = float(r_te_s.mean())
                    rows.append(dict(level=lvl, arch=arch, seed=seed, method="Ell3-Base+GN3D", mode="hybrid_SC", test=tname, **mg))

    df = save_csv(B17_RES / "multidimensional.csv", rows)
    print("\n=== LEVEL 2 EXTREME OOD (0.70, 1.05] (5-seed mean) ===")
    print(df[df["test"] == "ell2_test_extreme"].groupby(["arch", "method", "mode"])[["rmse_2d", "ar_log_rmse", "mrr", "enc_ridge_ar"]].mean().round(4).to_string())
    print("\n=== LEVEL 3/4/5 ROTATED ELLIPSES & RECTANGLE BOUNDARY (3-seed mean) ===")
    print(df[df["level"].isin(["L3_RotEllipse", "L4_PosRotVisEllipse", "L5_RectBoundary"])].groupby(["test", "arch", "method"])[["rmse_2d", "ar_log_rmse", "angle_deg_mae", "curve_resid"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "train_l2", "train_l3", "eval"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.part in ("all", "train_l2"):
        # Train Ell2-Base first, then internalization arms
        b_jobs = [(a, s, "Ell2-Base", 1000, args.threads) for a in ARCH for s in SEEDS5]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rb = list(pool.map(train_ell2_job, b_jobs))
        i_jobs = [(a, s, m, 600, args.threads) for m in ("FreeRelNet", "Ell2-DirectStruct", "Ell2-SC-Learned", "Ell2-RSL-Unified") for a in ARCH for s in SEEDS5]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            ri = list(pool.map(train_ell2_job, i_jobs))
        save_json(B17_RES / "dir_e_l2_resources.json", dict(wall_s=round(time.perf_counter() - t0, 2), n_base=len(rb), n_int=len(ri)))

    if args.part in ("all", "train_l3"):
        t1 = time.perf_counter()
        b3 = [(a, s, "Ell3-Base", 1000, args.threads) for a in ARCH for s in SEEDS3]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rb3 = list(pool.map(train_ell3_job, b3))
        i3 = [
            (a, s, m, 1000 if m == "Ell3-RSL-Unified-Quot" else 600, args.threads)
            for m in ("FreeRelNet", "Ell3-DirectStruct", "Ell3-SC-Learned", "Ell3-RSL-Unified", "Ell3-RSL-Unified-Quot")
            for a in ARCH for s in SEEDS3
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            ri3 = list(pool.map(train_ell3_job, i3))
        save_json(B17_RES / "dir_e_l3_resources.json", dict(wall_s=round(time.perf_counter() - t1, 2), n_base=len(rb3), n_int=len(ri3)))

    if args.part in ("all", "eval"):
        evaluate_all_multidim()

    print(f"Direction E ({args.part}) complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
