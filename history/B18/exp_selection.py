"""Formal Direction E (Exploratory): Mathematical Structure Competition, Evolutionary Elimination & Selection.

7 Mathematical Structure Candidates (shared lightweight CNN backbone):
  C1_1D_Additive, C2_1D_ScaleRatio, C3_1D_LogScale, C4_2D_AxialRatio,
  C5_3D_SPD, C6_2D_RectSeparable (exact separable rotated rectangle), C7_Free_MLP (negative control).

4 Domains x 5 Fresh Seeds (101..105): Circles, AxisEllipses, RotEllipses, Rectangles.
Compares 2-round progressive elimination (CV_1SE, Norm_BIC, Old_B17_MDL, MinLabel_20)
against Budget-Matched Fixed Structure and Random Selection Control.

Produces:
  - B18/results/structure_selection.csv
  - B18/results/structure_selection_summary.csv
  - B18/results/selection_resources.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import B14_DIR, B16_DATA, OOD, radii, rms, save_csv, save_json, sha
from B17.common import B17_DATA, four_ray_curves_batch, lr_cos
from B17.dir_e import Ell3SPDModel, RAY_U
from B18.common import B18_DATA, B18_DIR, B18_LOG, B18_RES, B18_W, SEEDS5_FRESH

EVEN16 = torch.arange(0, 32, 2, dtype=torch.long)
ODD16 = torch.arange(1, 32, 2, dtype=torch.long)

CANDIDATES = [
    "C1_1D_Additive",
    "C2_1D_ScaleRatio",
    "C3_1D_LogScale",
    "C4_2D_AxialRatio",
    "C5_3D_SPD",
    "C6_2D_RectSeparable",
    "C7_Free_MLP",
]


class SharedTinyEnc(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed + 18500)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(),
            nn.Linear(48 * 8 * 8, 96), nn.GELU(),
            nn.Linear(96, 64),
        )
        self.bn = nn.BatchNorm1d(64, affine=False, momentum=0.01)

    def forward(self, x: torch.Tensor):
        z = self.net(x)
        return z, self.bn(z)


class StructCandidate(nn.Module):
    def __init__(self, name: str, seed: int):
        super().__init__()
        self.name = name
        self.enc = SharedTinyEnc(seed)
        torch.manual_seed(seed + 18550)
        if name in ("C1_1D_Additive", "C2_1D_ScaleRatio", "C3_1D_LogScale"):
            self.p_coord = 1
            self.h = nn.Linear(64, 1)  # Native linear readout!
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C4_2D_AxialRatio":
            self.p_coord = 2
            self.h = nn.Linear(64, 2)
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C5_3D_SPD":
            self.p_coord = 3
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 3))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C6_2D_RectSeparable":
            # Predicts (hx, hy, cos(2*theta), sin(2*theta)) -> 3 geometric DOF (hx, hy, theta)
            self.p_coord = 3
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 4))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C7_Free_MLP":
            self.p_coord = 4
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 4))
            self.F = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 128))
        else:
            raise ValueError(name)
        self.p_law = sum(p.numel() for p in self.F.parameters())
        self.p_enc = sum(p.numel() for p in self.enc.parameters())

    def forward_pred(self, x: torch.Tensor, lags: torch.Tensor, mv: float, sv: float):
        z, zb = self.enc(x)
        raw = self.h(zb)
        if self.name == "C1_1D_Additive":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            t = (lags[None, :, :] - a[:, :, None]) / 8.0
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name == "C2_1D_ScaleRatio":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            t = lags[None, :, :] / a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name == "C3_1D_LogScale":
            q = (math.log(12.0) + 0.5 * raw).clamp(math.log(1.0), math.log(80.0))
            log_s = torch.log(lags[None, :, :].clamp(min=0.25))
            t = log_s - q[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, q.exp(), pred
        if self.name == "C4_2D_AxialRatio":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            ux, uy = RAY_U[None, :, 0], RAY_U[None, :, 1]
            inv_a = torch.sqrt((ux / a[:, 0:1]) ** 2 + (uy / a[:, 1:2]) ** 2 + 1e-10)
            t = lags[None, :, :] * inv_a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name == "C5_3D_SPD":
            u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
            l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
            u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
            p = torch.stack([u11, l21, u22], dim=1)
            inv_a = Ell3SPDModel.params_to_ray_inv_scales(p)
            t = lags[None, :, :] * inv_a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, p, pred
        if self.name == "C6_2D_RectSeparable":
            # Exact rotated rectangle separable autocorrelation: F_1D(|e1.v|/hx) * F_1D(|e2.v|/hy)
            hx = 8.0 * softplus(1.0 + raw[:, 0:1]) + 1e-3  # (B, 1)
            hy = 8.0 * softplus(1.0 + raw[:, 1:2]) + 1e-3  # (B, 1)
            ang = 0.5 * torch.atan2(raw[:, 3], raw[:, 2] + 1e-6)  # (B,) in (-pi/2, pi/2]
            ct, st = torch.cos(ang)[:, None], torch.sin(ang)[:, None]  # (B, 1)
            ux, uy = RAY_U[None, :, 0], RAY_U[None, :, 1]  # (1, 4)
            # Projections of unit ray vector u_k onto rotated rectangle axes e1, e2:
            p1 = torch.abs(ct * ux + st * uy)  # (B, 4)
            p2 = torch.abs(-st * ux + ct * uy)  # (B, 4)
            t1 = lags[None, :, :] * (p1 / hx)[:, :, None]  # (B, 4, 32)
            t2 = lags[None, :, :] * (p2 / hy)[:, :, None]  # (B, 4, 32)
            f1 = torch.sigmoid(self.F(t1.unsqueeze(-1)).squeeze(-1) * 3.0)
            f2 = torch.sigmoid(self.F(t2.unsqueeze(-1)).squeeze(-1) * 3.0)
            pred = f1 * f2  # directly in [0, 1] matching normalized autocorrelation!
            coords = torch.cat([hx, hy, ct, st], dim=1)
            return z, coords, pred
        # C7_Free_MLP
        pred = self.F(raw).reshape(len(x), 4, 32) * sv + mv
        return z, raw, pred


def load_selection_domain(domain: str):
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)
    if domain == "Circles":
        tr_x = np.load(B14_DIR / "pilot_train.npy")[:2048]
        va_x = np.load(B14_DIR / "pilot_val.npy")[:384]
        te_x = np.load(B17_DATA / "gap_extrap_hi.npy")[:256]
        tr_y = radii(OOD, "train")[:2048, None]
        va_y = radii(OOD, "val")[:384, None]
        te_y = np.load(B17_DATA / "gap_extrap_hi_meta.npy")[:256, 0:1]
        tr_4, _ = four_ray_curves_batch(tr_x, border_mode="plane")
        va_4, _ = four_ray_curves_batch(va_x, border_mode="plane")
        valid_min = {"C2_1D_ScaleRatio", "C3_1D_LogScale"}
    elif domain == "AxisEllipses":
        # Mix near-circular + mid-elongated (unlabeled!) so 2D aspect variance is well excited
        tr_x = np.concatenate([np.load(B16_DATA / "ell_train.npy")[:1280], np.load(B17_DATA / "ell2_sc_mid.npy")[:768]], 0)
        tr_y = np.concatenate([np.load(B16_DATA / "ell_train_meta.npy")[:1280, :2], np.load(B17_DATA / "ell2_sc_mid_meta.npy")[:768, :2]], 0)
        va_x = np.load(B17_DATA / "ell2_test_mid.npy")[:384]
        va_y = np.load(B17_DATA / "ell2_test_mid_meta.npy")[:384, :2]
        te_x = np.load(B17_DATA / "ell2_test_extreme.npy")[:384]
        te_y = np.load(B17_DATA / "ell2_test_extreme_meta.npy")[:384, :2]
        tr_4, _ = four_ray_curves_batch(tr_x, border_mode="plane")
        va_4 = np.load(B17_DATA / "ell2_test_mid_4ray.npy")[:384]
        valid_min = {"C4_2D_AxialRatio"}
    elif domain == "RotEllipses":
        # Include elongated rotated ellipses from ell3_sc_pool (zero unseen angle [60, 120)!) so 3D SPD is identifiable
        tr_x = np.concatenate([np.load(B17_DATA / "ell3_train.npy")[:1024], np.load(B17_DATA / "ell3_sc_pool.npy")[:1024]], 0)
        tr_y = np.concatenate([np.load(B17_DATA / "ell3_train_meta.npy")[:1024, 8:11], np.load(B17_DATA / "ell3_sc_pool_meta.npy")[:1024, 8:11]], 0)
        tr_4 = np.concatenate([np.load(B17_DATA / "ell3_train_4ray.npy")[:1024], np.load(B17_DATA / "ell3_sc_pool_4ray.npy")[:1024]], 0)
        # Validate on held-out portion of ell3_sc_pool + ell3_val (still ZERO unseen angle!)
        va_x = np.concatenate([np.load(B17_DATA / "ell3_val.npy")[:192], np.load(B17_DATA / "ell3_sc_pool.npy")[1024:1216]], 0)
        va_y = np.concatenate([np.load(B17_DATA / "ell3_val_meta.npy")[:192, 8:11], np.load(B17_DATA / "ell3_sc_pool_meta.npy")[1024:1216, 8:11]], 0)
        va_4 = np.concatenate([np.load(B17_DATA / "ell3_val_4ray.npy")[:192], np.load(B17_DATA / "ell3_sc_pool_4ray.npy")[1024:1216]], 0)
        te_x = np.load(B17_DATA / "ell3_test_unseen_angle.npy")[:384]
        te_y = np.load(B17_DATA / "ell3_test_unseen_angle_meta.npy")[:384, 8:11]
        valid_min = {"C5_3D_SPD"}
    elif domain == "Rectangles":
        tr_x = np.load(B18_DATA / "b18_rect_rot_train.npy")
        tr_4 = np.load(B18_DATA / "b18_rect_rot_train_4ray.npy")
        tr_y = np.load(B18_DATA / "b18_rect_rot_train_meta.npy")[:, [4, 5]]  # (r_maj, r_min)
        va_x = np.load(B18_DATA / "b18_rect_rot_val.npy")
        va_4 = np.load(B18_DATA / "b18_rect_rot_val_4ray.npy")
        va_y = np.load(B18_DATA / "b18_rect_rot_val_meta.npy")[:, [4, 5]]
        te_x = np.load(B18_DATA / "b18_rect_test.npy")
        te_y = np.load(B18_DATA / "b18_rect_test_meta.npy")[:, [4, 5]]
        valid_min = {"C6_2D_RectSeparable"}
    else:
        raise ValueError(domain)
    return dict(tr_x=tr_x, tr_4=tr_4, tr_y=tr_y, va_x=va_x, va_4=va_4, va_y=va_y, te_x=te_x, te_y=te_y, lags=lags, valid_min=valid_min)


def _train_candidate_steps(mod: StructCandidate, opt, gen, tr_x, tr_4, lags, mv, sv, start_step: int, end_step: int, total_steps: int):
    n_tr = len(tr_x)
    for step in range(start_step + 1, end_step + 1):
        fac = lr_cos(step, total_steps, warmup=30)
        opt.param_groups[0]["lr"] = 2e-3 * fac
        ix = torch.randint(n_tr, (32,), generator=gen).numpy()
        xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
        yb = torch.from_numpy(tr_4[ix])
        mod.train()
        _, _, pred = mod.forward_pred(xb, lags, mv, sv)
        # Train strictly on EVEN lags; ODD lags remain held-out for unlabeled validation!
        loss = ((pred[:, :, EVEN16] - yb[:, :, EVEN16]) / sv).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def _eval_candidate(mod: StructCandidate, dom_d: dict, mv: float, sv: float) -> dict:
    mod.eval()
    lags = dom_d["lags"]
    xva_t = torch.from_numpy(dom_d["va_x"][:, None]).float() / 255.0
    xtr_t = torch.from_numpy(dom_d["tr_x"][:512, None]).float() / 255.0
    xte_t = torch.from_numpy(dom_d["te_x"][:, None]).float() / 255.0

    z_va, c_va, p_va = mod.forward_pred(xva_t, lags, mv, sv)
    per_img_odd_mse = (p_va[:, :, ODD16] - torch.from_numpy(dom_d["va_4"][:, :, ODD16])).square().mean(dim=(1, 2)).numpy()
    val_odd_mse = float(per_img_odd_mse.mean())
    val_odd_se = float(per_img_odd_mse.std(ddof=1) / math.sqrt(len(per_img_odd_mse)))

    N_val = len(per_img_odd_mse)
    D_eff = 4.0  # 4 rays effective independent DOF
    old_b17_mdl = N_val * math.log(val_odd_mse + 1e-8) + (mod.p_coord * 35.0 + 0.05 * mod.p_law) * math.log(N_val)
    norm_bic = N_val * D_eff * math.log(val_odd_mse + 1e-8) + (mod.p_coord * D_eff + mod.p_law / N_val) * math.log(N_val * D_eff)

    # Diagnostic downstream OOD probe RMSE (on learned z -> te_y, NEVER used for unlabeled selection)
    z_tr, c_tr, _ = mod.forward_pred(xtr_t, lags, mv, sv)
    z_te, c_te, _ = mod.forward_pred(xte_t, lags, mv, sv)
    reg_ood = Ridge(alpha=1.0).fit(z_tr.numpy().astype(np.float64), dom_d["tr_y"][:512])
    ood_nrmse = float(rms(reg_ood.predict(z_te.numpy().astype(np.float64)) - dom_d["te_y"]) / max(float(dom_d["te_y"].std()), 1e-6))

    # Minimal-label-assisted validation score (uses ONLY 20 true validation labels, counted in budget!)
    reg_20 = Ridge(alpha=1.0).fit(c_va.numpy()[:20].astype(np.float64), dom_d["va_y"][:20])
    # Evaluate on remaining val (or LOO on the 20 labels via 5-fold CV strictly inside those 20 labels!)
    # Strictly use ONLY the 20 labels via 4-fold CV (15 train, 5 val x 4) so ZERO extra labels are touched!
    errs_20 = []
    C20 = c_va.numpy()[:20].astype(np.float64)
    Y20 = dom_d["va_y"][:20]
    for f in range(4):
        va_m = np.zeros(20, dtype=bool); va_m[f * 5 : (f + 1) * 5] = True
        rf = Ridge(alpha=1.0).fit(C20[~va_m], Y20[~va_m])
        errs_20.append(rms(rf.predict(C20[va_m]) - Y20[va_m]))
    minlabel20_cv_nrmse = float(np.mean(errs_20) / max(float(Y20.std()), 1e-6))

    return dict(
        val_odd_mse=val_odd_mse,
        val_odd_se=val_odd_se,
        old_b17_mdl=old_b17_mdl,
        norm_bic=norm_bic,
        minlabel20_cv_nrmse=minlabel20_cv_nrmse,
        downstream_ood_nrmse=ood_nrmse,
    )


def run_domain_seed_job(domain: str, seed: int, threads: int = 6, fresh: bool = False) -> list[dict]:
    cdir = B18_LOG / "selection_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    cp_j = cdir / f"sel_{domain}_{seed}.json"
    if (not fresh) and cp_j.exists():
        return json.loads(cp_j.read_text(encoding="utf-8"))
    torch.set_num_threads(threads)
    dom_d = load_selection_domain(domain)
    mv, sv = float(dom_d["tr_4"].mean()), float(max(dom_d["tr_4"].std(), 1e-6))
    rows = []

    # Round 1: Train all 7 candidates for 300 steps
    models = {}
    opts = {}
    gens = {}
    r1_stats = {}
    for cname in CANDIDATES:
        t0 = time.perf_counter()
        mod = StructCandidate(cname, seed)
        opt = torch.optim.Adam(mod.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(seed + 18600)
        _train_candidate_steps(mod, opt, gen, dom_d["tr_x"], dom_d["tr_4"], dom_d["lags"], mv, sv, 0, 300, 600)
        st = _eval_candidate(mod, dom_d, mv, sv)
        dt = time.perf_counter() - t0
        models[cname] = mod; opts[cname] = opt; gens[cname] = gen
        r1_stats[cname] = (st, dt)

    # Evolutionary elimination: select top-3 survivors by unlabeled held-out odd-lag MSE!
    ranked_r1 = sorted(CANDIDATES, key=lambda c: r1_stats[c][0]["val_odd_mse"])
    survivors = set(ranked_r1[:3])

    # Round 2: Allocate +300 additional steps to top-3 survivors (and also record fixed C2_1D_ScaleRatio at 600 steps as budget-matched control)
    final_eval = {}
    for cname in CANDIDATES:
        mod = models[cname]
        st1, dt1 = r1_stats[cname]
        survived = cname in survivors
        if survived or cname == "C2_1D_ScaleRatio":
            t0 = time.perf_counter()
            _train_candidate_steps(mod, opts[cname], gens[cname], dom_d["tr_x"], dom_d["tr_4"], dom_d["lags"], mv, sv, 300, 600, 600)
            st2 = _eval_candidate(mod, dom_d, mv, sv)
            dt2 = dt1 + (time.perf_counter() - t0)
            steps_used = 600
        else:
            st2 = st1
            dt2 = dt1
            steps_used = 300
        final_eval[cname] = (st2, survived, steps_used, dt2)

    # Apply selection rules ONLY among evolutionary survivors (Round 2)
    surv_list = [c for c in CANDIDATES if c in survivors]
    best_mse_c = min(surv_list, key=lambda c: final_eval[c][0]["val_odd_mse"])
    best_mse = final_eval[best_mse_c][0]["val_odd_mse"]
    best_se = final_eval[best_mse_c][0]["val_odd_se"]
    # Parameter-free CV-1SE: smallest (p_coord, p_law) within 1 SE of best unlabeled val_odd_mse
    elig_1se = [c for c in surv_list if final_eval[c][0]["val_odd_mse"] <= best_mse + best_se]
    sel_cv1se = min(elig_1se, key=lambda c: (models[c].p_coord, models[c].p_law, final_eval[c][0]["val_odd_mse"]))
    sel_norm_bic = min(surv_list, key=lambda c: final_eval[c][0]["norm_bic"])
    sel_old_mdl = min(CANDIDATES, key=lambda c: final_eval[c][0]["old_b17_mdl"])
    sel_minlabel = min(surv_list, key=lambda c: final_eval[c][0]["minlabel20_cv_nrmse"])
    # Random selection control (seeded reproducibly)
    rng_sel = np.random.default_rng(seed + abs(hash(domain)) % 1000)
    sel_random = CANDIDATES[int(rng_sel.integers(0, len(CANDIDATES)))]

    for cname in CANDIDATES:
        st, survived, steps_used, dt = final_eval[cname]
        rows.append(dict(
            domain=domain,
            true_minimal="|".join(sorted(dom_d["valid_min"])),
            seed=seed,
            candidate=cname,
            p_coord=models[cname].p_coord,
            p_law=models[cname].p_law,
            p_enc=models[cname].p_enc,
            survived_round1=survived,
            steps_used=steps_used,
            wall_s=round(dt, 2),
            r1_val_odd_mse=round(r1_stats[cname][0]["val_odd_mse"], 6),
            val_odd_mse=round(st["val_odd_mse"], 6),
            val_odd_se=round(st["val_odd_se"], 6),
            old_b17_mdl=round(st["old_b17_mdl"], 2),
            norm_bic=round(st["norm_bic"], 2),
            minlabel20_cv_nrmse=round(st["minlabel20_cv_nrmse"], 5),
            downstream_ood_nrmse=round(st["downstream_ood_nrmse"], 5),
            selected_cv1se=(cname == sel_cv1se),
            selected_norm_bic=(cname == sel_norm_bic),
            selected_old_mdl=(cname == sel_old_mdl),
            selected_minlabel20=(cname == sel_minlabel),
            selected_random=(cname == sel_random),
            is_true_minimal=(cname in dom_d["valid_min"]),
        ))
    tmp = cp_j.with_suffix(".tmp"); tmp.write_text(json.dumps(rows), encoding="utf-8"); tmp.replace(cp_j)
    print(f"[Selection] {domain:12s} seed={seed}: CV1SE={sel_cv1se:19s} NormBIC={sel_norm_bic:19s} MinLab20={sel_minlabel:19s} OldMDL={sel_old_mdl}", flush=True)
    del models, opts; gc.collect()
    return rows


def main(fresh: bool = False) -> None:
    t0 = time.perf_counter()
    domains = ["Circles", "AxisEllipses", "RotEllipses", "Rectangles"]
    all_rows = []
    for dom in domains:
        for s in SEEDS5_FRESH:
            all_rows.extend(run_domain_seed_job(dom, s, threads=6, fresh=fresh))

    df = save_csv(B18_RES / "structure_selection.csv", all_rows)

    # Build selector comparison summary (hit rate & downstream OOD NRMSE vs Fixed & Random controls)
    sum_rows = []
    for dom in domains:
        sub = df[df.domain == dom]
        for rule_col, label, gt_used in [
            ("selected_cv1se", "Evolutionary_CV1SE", 0),
            ("selected_norm_bic", "Evolutionary_NormBIC", 0),
            ("selected_old_mdl", "Old_B17_MDL", 0),
            ("selected_minlabel20", "MinLabel_20_Assisted", 20),
            ("selected_random", "Random_Control", 0),
        ]:
            picked = sub[sub[rule_col]]
            sum_rows.append(dict(
                domain=dom,
                selector=label,
                gt_labels_used=gt_used,
                n_seeds=int(len(picked)),
                true_minimal_hit_rate=round(float(picked["is_true_minimal"].mean()), 3),
                mean_selected_ood_nrmse=round(float(picked["downstream_ood_nrmse"].mean()), 4),
                mean_selected_val_mse=round(float(picked["val_odd_mse"].mean()), 6),
            ))
        # Fixed 1D ScaleRatio budget-matched control
        fix = sub[sub.candidate == "C2_1D_ScaleRatio"]
        sum_rows.append(dict(
            domain=dom,
            selector="Fixed_1D_ScaleRatio",
            gt_labels_used=0,
            n_seeds=int(len(fix)),
            true_minimal_hit_rate=round(float(fix["is_true_minimal"].mean()), 3),
            mean_selected_ood_nrmse=round(float(fix["downstream_ood_nrmse"].mean()), 4),
            mean_selected_val_mse=round(float(fix["val_odd_mse"].mean()), 6),
        ))
    df_sum = save_csv(B18_RES / "structure_selection_summary.csv", sum_rows)
    save_json(B18_RES / "selection_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_domain_seeds=len(domains) * len(SEEDS5_FRESH)))
    print("\n=== DIRECTION E: STRUCTURE SELECTION SUMMARY (5 FRESH SEEDS) ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    main(fresh=args.fresh)
