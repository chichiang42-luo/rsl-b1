"""Phase 9: Direction F — Exploratory Unlabeled Autonomous Mathematical Structure Selection (MDL / Held-Out Cross-Lag Risk).

Strictly zero ground-truth labels during candidate fitting and structure selection.
Evaluates 6 candidate structural families across Circles, Axis-Aligned Ellipses, Rotated Ellipses, and Rectangles.
Produces: B17/results/autonomous_selection.csv
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import B14_DIR, B16_DATA, OOD, radii, rms, save_csv
from B17.common import B17_DATA, B17_RES, SEEDS3, four_ray_curves_batch, lr_cos
from B17.dir_e import Ell3SPDModel, RAY_U

EVEN16 = torch.arange(0, 32, 2, dtype=torch.long)
ODD16 = torch.arange(1, 32, 2, dtype=torch.long)


class TinyConvEnc(nn.Module):
    """Lightweight fast CNN encoder shared identically across all 6 candidate structures for fair comparison."""

    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed + 19000)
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


class CandidateModel(nn.Module):
    def __init__(self, name: str, seed: int):
        super().__init__()
        self.name = name
        self.enc = TinyConvEnc(seed)
        torch.manual_seed(seed + 19100)
        if name in ("M1_1D_Additive", "M2_1D_ScaleRatio", "M5_FFT_Radial1D"):
            self.p_coord = 1
            self.h = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 1))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "M3_2D_AxialRatio":
            self.p_coord = 2
            self.h = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 2))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "M4_4Ray_SPD":
            self.p_coord = 3
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 3))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "M6_Free_MLP":
            self.p_coord = 4
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 4))
            # Free MLP outputting all 4x32 = 128 curve values with NO shared 1D mathematical template!
            self.F = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 128))
        else:
            raise ValueError(name)
        self.p_law = sum(p.numel() for p in self.F.parameters())

    def forward_pred(self, x: torch.Tensor, lags: torch.Tensor, mv: float, sv: float):
        z, zb = self.enc(x)
        raw = self.h(zb)
        if self.name == "M1_1D_Additive":
            a = 8.0 * softplus(1.0 + raw) + 1e-4  # (B, 1)
            t = (lags[None, :, :] - a[:, :, None]) / 8.0
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name in ("M2_1D_ScaleRatio", "M5_FFT_Radial1D"):
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            t = lags[None, :, :] / a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name == "M3_2D_AxialRatio":
            # Diagonal Q = diag(1/ax^2, 1/ay^2)
            a = 8.0 * softplus(1.0 + raw) + 1e-4  # (B, 2)
            inv_x = 1.0 / a[:, 0:1]
            inv_y = 1.0 / a[:, 1:2]
            ux, uy = RAY_U[None, :, 0], RAY_U[None, :, 1]
            inv_a = torch.sqrt((inv_x * ux) ** 2 + (inv_y * uy) ** 2 + 1e-10)  # (B, 4)
            t = lags[None, :, :] * inv_a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, a, pred
        if self.name == "M4_4Ray_SPD":
            u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
            l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
            u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
            p = torch.stack([u11, l21, u22], dim=1)
            inv_a = Ell3SPDModel.params_to_ray_inv_scales(p)
            t = lags[None, :, :] * inv_a[:, :, None]
            pred = self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
            return z, p, pred
        # M6_Free_MLP
        pred = self.F(raw).reshape(len(x), 4, 32) * sv + mv
        return z, raw, pred


def fft_radial_profile_batch(imgs_u8: np.ndarray) -> np.ndarray:
    """Compute 32-bin 1D radial FFT log-power spectrum (normalized) as frequency-domain candidate target."""
    yy, xx = np.mgrid[0:64, 0:64]
    fy = np.fft.fftfreq(64) * 64.0
    fx = np.fft.fftfreq(64) * 64.0
    rgrid = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    bins = np.clip(np.round(rgrid).astype(int), 0, 31)
    out = np.zeros((len(imgs_u8), 32), dtype=np.float32)
    for i in range(len(imgs_u8)):
        z = imgs_u8[i].astype(np.float64) / 255.0
        z = z - z.mean()
        pw = np.abs(np.fft.fft2(z)) ** 2
        p0 = max(pw.sum(), 1e-12)
        for b in range(32):
            m = bins == b
            out[i, b] = float(pw[m].mean() / p0)
    # Normalize each image's radial spectrum to [0, 1]
    out = out / np.maximum(out[:, 0:1], 1e-12)
    return out


def load_domain(domain: str):
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)
    if domain == "Circles":
        tr_x = np.load(B14_DIR / "pilot_train.npy")[:2048]
        va_x = np.load(B14_DIR / "pilot_val.npy")[:384]
        te_x = np.load(B17_DATA / "gap_extrap_hi.npy")[:256]
        tr_y = radii(OOD, "train")[:2048, None]
        te_y = np.load(B17_DATA / "gap_extrap_hi_meta.npy")[:256, 0:1]
        true_min = "M2_1D_ScaleRatio"
    elif domain == "AxisEllipses":
        tr_x = np.load(B16_DATA / "ell_train.npy")[:2048]
        va_x = np.load(B16_DATA / "ell_val.npy")[:384]
        te_x = np.load(B17_DATA / "ell2_test_extreme.npy")[:256]
        tr_y = np.load(B16_DATA / "ell_train_meta.npy")[:2048, :2]
        te_y = np.load(B17_DATA / "ell2_test_extreme_meta.npy")[:256, :2]
        true_min = "M3_2D_AxialRatio"
    elif domain == "RotEllipses":
        tr_x = np.load(B17_DATA / "ell3_train.npy")[:2048]
        va_x = np.load(B17_DATA / "ell3_val.npy")[:384]
        te_x = np.load(B17_DATA / "ell3_test_unseen_angle.npy")[:256]
        tr_y = np.load(B17_DATA / "ell3_train_meta.npy")[:2048, 8:11]  # (q11, q12, q22)
        te_y = np.load(B17_DATA / "ell3_test_unseen_angle_meta.npy")[:256, 8:11]
        true_min = "M4_4Ray_SPD"
    elif domain == "Rectangles":
        all_x = np.load(B17_DATA / "shape5_rect_test.npy")
        all_m = np.load(B17_DATA / "shape5_rect_test_meta.npy")
        tr_x, va_x, te_x = all_x[:220], all_x[220:300], all_x[300:]
        tr_y, te_y = all_m[:220, :2], all_m[300:, :2]
        true_min = "None_RectBoundary"
    else:
        raise ValueError(domain)

    tr_4, _ = four_ray_curves_batch(tr_x, border_mode="plane")
    va_4, _ = four_ray_curves_batch(va_x, border_mode="plane")
    return tr_x, va_x, te_x, tr_4, va_4, tr_y, te_y, lags, true_min


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    candidates = ["M1_1D_Additive", "M2_1D_ScaleRatio", "M3_2D_AxialRatio", "M4_4Ray_SPD", "M5_FFT_Radial1D", "M6_Free_MLP"]
    domains = ["Circles", "AxisEllipses", "RotEllipses", "Rectangles"]
    rows = []

    for dom in domains:
        tr_x, va_x, te_x, tr_4, va_4, tr_y, te_y, lags, true_min = load_domain(dom)
        mv, sv = float(tr_4.mean()), float(max(tr_4.std(), 1e-6))
        tr_fft = fft_radial_profile_batch(tr_x)
        va_fft = fft_radial_profile_batch(va_x)
        mv_f, sv_f = float(tr_fft.mean()), float(max(tr_fft.std(), 1e-6))
        lags_fft = torch.arange(32, dtype=torch.float32)[None, :].repeat(4, 1)

        for seed in SEEDS3:
            for cname in candidates:
                mod = CandidateModel(cname, seed)
                opt = torch.optim.Adam(mod.parameters(), lr=2e-3)
                gen = torch.Generator().manual_seed(seed + 19500)
                n_tr = len(tr_x)
                steps = 450
                is_fft = cname == "M5_FFT_Radial1D"

                for step in range(1, steps + 1):
                    fac = lr_cos(step, steps, warmup=30)
                    opt.param_groups[0]["lr"] = 2e-3 * fac
                    ix = torch.randint(n_tr, (32,), generator=gen).numpy()
                    xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
                    mod.train()
                    if is_fft:
                        _, _, pred = mod.forward_pred(xb, lags_fft, mv_f, sv_f)
                        yb = torch.from_numpy(tr_fft[ix])
                        # Train strictly on EVEN frequency bins, evaluate held-out ODD bins AND cross-predict 4-ray!
                        loss = ((pred[:, 0, EVEN16] - yb[:, EVEN16]) / sv_f).square().mean()
                    else:
                        _, _, pred = mod.forward_pred(xb, lags, mv, sv)
                        yb = torch.from_numpy(tr_4[ix])
                        # Train strictly on EVEN spatial lags; ODD lags are held out for unlabeled validation!
                        loss = ((pred[:, :, EVEN16] - yb[:, :, EVEN16]) / sv).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()

                # Unlabeled held-out validation evaluation on ODD lags (zero labels!)
                mod.eval()
                with torch.no_grad():
                    xva_t = torch.from_numpy(va_x[:, None]).float() / 255.0
                    xtr_t = torch.from_numpy(tr_x[:512, None]).float() / 255.0
                    xte_t = torch.from_numpy(te_x[:, None]).float() / 255.0
                    if is_fft:
                        # Map learned 1D latent to 4-ray ODD lags via unlabeled linear regression on train for apples-to-apples 4-ray comparison
                        _, c_tr, _ = mod.forward_pred(xtr_t, lags_fft, mv_f, sv_f)
                        _, c_va, _ = mod.forward_pred(xva_t, lags_fft, mv_f, sv_f)
                        reg4 = Ridge(alpha=1.0).fit(c_tr.numpy(), tr_4[: len(c_tr), :, ODD16.numpy()].reshape(len(c_tr), -1))
                        p_va4 = reg4.predict(c_va.numpy())
                        val_odd_mse = float(np.mean((p_va4 - va_4[:, :, ODD16.numpy()].reshape(len(va_4), -1)) ** 2))
                        z_tr, _, _ = mod.forward_pred(xtr_t, lags_fft, mv_f, sv_f)
                        z_te, _, _ = mod.forward_pred(xte_t, lags_fft, mv_f, sv_f)
                    else:
                        _, _, p_va = mod.forward_pred(xva_t, lags, mv, sv)
                        val_odd_mse = float((p_va[:, :, ODD16] - torch.from_numpy(va_4[:, :, ODD16])).square().mean())
                        z_tr, _, _ = mod.forward_pred(xtr_t, lags, mv, sv)
                        z_te, _, _ = mod.forward_pred(xte_t, lags, mv, sv)

                N_val = len(va_x)
                # Complexity-penalized unlabeled MDL score (penalizing both latent DOF p_coord & law params p_law)
                mdl_score = N_val * math.log(val_odd_mse + 1e-8) + (mod.p_coord * 35.0 + 0.05 * mod.p_law) * math.log(N_val)

                # Independent downstream OOD probe RMSE (diagnostic ONLY — NEVER used for selection!)
                reg_ood = Ridge(alpha=1.0).fit(z_tr.numpy(), tr_y[:512])
                ood_err = rms(reg_ood.predict(z_te.numpy()) - te_y)
                # Normalized by target std for cross-domain readability
                ood_nrmse = ood_err / max(float(te_y.std()), 1e-6)

                rows.append(dict(
                    domain=dom,
                    true_minimal=true_min,
                    seed=seed,
                    candidate=cname,
                    p_coord=mod.p_coord,
                    p_law=mod.p_law,
                    val_odd_mse=val_odd_mse,
                    mdl_score=mdl_score,
                    downstream_ood_nrmse=ood_nrmse,
                ))
        print(f"Finished Direction F domain={dom}", flush=True)

    df = save_csv(B17_RES / "autonomous_selection.csv", rows)
    print("\n=== DIRECTION F: UNLABELED AUTONOMOUS STRUCTURE SELECTION (3-seed mean) ===")
    summary = df.groupby(["domain", "true_minimal", "candidate"])[["val_odd_mse", "mdl_score", "downstream_ood_nrmse"]].mean().round(5)
    print(summary.to_string())
    for dom in domains:
        sub = df[df["domain"] == dom].groupby("candidate")[["mdl_score", "downstream_ood_nrmse"]].mean()
        winner = sub["mdl_score"].idxmin()
        rho = float(spearmanr(sub["mdl_score"], sub["downstream_ood_nrmse"]).statistic)
        print(f"  Domain {dom:13s} -> Unlabeled MDL Selected: {winner:18s} | Spearman(MDL, OOD_NRMSE) = {rho:.3f}", flush=True)
    print(f"Direction F complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
