"""Pilot C (Isolated Dev Set pilot_val_gap, seeds 42 & 43):
Verify Progressive Soft-Gated Residual Handover Co-Evolution BEFORE protocol freeze!

Key fix discovered from Pilot C v1:
  When gamma is low (immature law), detaching encoder input while skipping loss_eh freezes the encoder
  and creates a secondary deadlock. Instead, using convex handover:
      loss = (1 - gm) * loss_base_struct + gm * (loss_f_sc + loss_eh_sc)
  allows (enc, F) to keep improving strictly on measured base-support autocorrelation while blocking
  unverified GN pseudo-target feedback on the OOD pool until independent odd-lag validation unlocks gamma!
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from B16.common import B14_DIR, B16_DATA, OOD, SPARSE, old, radii, save_csv, solve_gn_log
from B17.common import EVEN_IDX, ODD_IDX, SC64, adaptive_multi_signal_gate, lr_cos
from B17.dir_d import _load_wrong_additive_law
from B18.common import (
    B18_LOG,
    B18_RES,
    PILOT_SEEDS,
    NativeRSLModel,
    evaluate_predictions_3tier,
    forward_native,
    load_circle_test,
)


def main() -> None:
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    tr_r = radii(OOD, "train")
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    va_c = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    dev_gap = load_circle_test("pilot_val_gap")
    mv, sv = float(tr_c[:, SPARSE].mean()), float(max(tr_c[:, SPARSE].std(), 1e-6))
    y_va_odd = torch.tensor(va_c[:, ODD_IDX])
    x_va_t = torch.from_numpy(va_imgs[:, None]).float() / 255.0

    cdir = B18_LOG / "pilot_c_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in PILOT_SEEDS:
        for init_kind in ("Random0", "VeryWeak35", "WrongAdditive", "WrongRandom"):
            cj = cdir / f"pilotc_v3_{seed}_{init_kind}.json"
            if cj.exists():
                row = json.loads(cj.read_text(encoding="utf-8"))
                rows.append(row)
                continue

            t0 = time.perf_counter()
            lkind = "additive" if init_kind == "WrongAdditive" else "ratio"
            mod = NativeRSLModel("cnn", seed=seed, use_quotient=False, head_kind="H1_RawAffine", with_app_head=False, law_kind=lkind)
            law_mv, law_sv = mv, sv
            if init_kind == "WrongAdditive":
                ah, _, law_mv, law_sv = _load_wrong_additive_law("cnn", seed, mv, sv)
                mod.F.load_state_dict(ah.F.state_dict())
            law_fn = lambda a, sc: mod.law_unstd(a, sc, law_mv, law_sv)

            if init_kind == "VeryWeak35":
                opt0 = torch.optim.AdamW(
                    [
                        {"params": list(mod.readout.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
                        {"params": list(mod.enc.parameters()), "lr": 4e-4},
                    ],
                    weight_decay=1e-4,
                )
                g0 = torch.Generator().manual_seed(seed + 18700)
                for _ in range(35):
                    ix = torch.randint(len(tr_imgs), (32,), generator=g0).numpy()
                    xb = torch.from_numpy(tr_imgs[ix, None]).float() / 255.0
                    yb = torch.from_numpy(tr_c[ix])
                    _, _, a0 = mod.predict_raw(xb)
                    a_s = a0.clamp(0.5, 120.0)
                    loss = ((law_fn(a_s, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    loss = loss + 0.5 * torch.relu(0.5 - a0).square().mean() + 0.05 * (a_s.log().mean() - math.log(12.0)).square()
                    opt0.zero_grad(set_to_none=True)
                    loss.backward()
                    opt0.step()

            opt_eh = torch.optim.AdamW(
                [{"params": list(mod.readout.parameters()), "lr": 3e-3}, {"params": list(mod.enc.parameters()), "lr": 4e-4}],
                weight_decay=1e-4,
            )
            opt_f = torch.optim.AdamW(list(mod.F.parameters()), lr=4e-3, weight_decay=1e-4)
            gen = torch.Generator().manual_seed(seed + 18750)
            gh = []

            for step in range(1, 451):
                fac = lr_cos(step, 450, warmup=30)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 4e-4 * fac
                opt_f.param_groups[0]["lr"] = 4e-3 * fac
                ib = torch.randint(len(tr_imgs), (16,), generator=gen).numpy()
                ip = torch.randint(len(pool_g), (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([tr_imgs[ib], pool_g[ip]], 0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([tr_c[ib], pool_gc[ip]], 0))
                mod.train()
                _, _, a0 = mod.predict_raw(xb)
                a_s = a0.clamp(0.5, 120.0)
                loss_base_struct = (
                    ((law_fn(a_s[:16], SC64[EVEN_IDX]) - yb[:16, EVEN_IDX]) / law_sv).square().mean()
                    + 0.5 * torch.relu(0.5 - a0[:16]).square().mean()
                    + 0.05 * (a_s[:16].log().mean() - math.log(12.0)).square()
                )
                if step <= 120:
                    loss = loss_base_struct
                    gh.append(0.0)
                else:
                    with torch.no_grad():
                        g_out = adaptive_multi_signal_gate(law_fn, a_s, yb, SC64, tau_val=0.0012, max_split_diff=0.06, min_curv=1e-3, steps=5)
                        gamma_global = torch.sigmoid((0.0012 - g_out["res_val"].mean()) / 0.0003)
                        gamma_sample = torch.sigmoid((0.0012 - g_out["res_val"]) / 0.0003) * ((g_out["split_diff"] < 0.06) & (g_out["curv"] > 1e-3)).float()
                        gamma = gamma_global * gamma_sample
                        gm = float(gamma.mean())
                        gh.append(gm)
                        a_st = g_out["a_star"]
                        shift = math.log(12.0) - a_st[:16].log().mean()
                        a_anc = (a_st.log() + shift).exp()
                    loss = (1.0 - gm) * loss_base_struct
                    if gamma.sum() > 0.1:
                        loss_f_sc = (gamma * ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean(dim=1)).sum() / gamma.sum()
                        loss_eh_sc = (gamma * (a0.squeeze(-1) - a_st.squeeze(-1)).square()).sum() / gamma.sum()
                        loss = loss + gm * (loss_f_sc + loss_eh_sc)

                opt_eh.zero_grad(set_to_none=True)
                opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                if init_kind != "WrongRandom":
                    opt_f.step()
                opt_eh.step()

            mod.eval()
            with torch.no_grad():
                _, _, av = mod.predict_raw(x_va_t)
                a_ev, _, _ = solve_gn_log(law_fn, av.clamp(0.5, 120.0), torch.tensor(va_c[:, EVEN_IDX]), SC64[EVEN_IDX], steps=8)
                odd_res = float((law_fn(a_ev, SC64[ODD_IDX]) - y_va_odd).square().mean())
            _, _, a_tr = forward_native(mod, tr_imgs[:2048])
            _, _, a_dg = forward_native(mod, dev_gap["imgs"])
            ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_dg, dev_gap)
            row = dict(
                seed=seed,
                init_kind=init_kind,
                odd_holdout_resid=round(odd_res, 6),
                gamma_mid_mean=round(float(np.mean(gh[120:250])), 4),
                gamma_late_mean=round(float(np.mean(gh[-100:])), 4),
                dev_gap_add_rmse=round(ev["add_transfer_rmse"], 4),
                dev_gap_mrr=round(ev["mrr_add"], 4),
                wall_s=round(time.perf_counter() - t0, 2),
            )
            tmp = cj.with_suffix(".tmp")
            tmp.write_text(json.dumps(row), encoding="utf-8")
            tmp.replace(cj)
            rows.append(row)
            print(f"  [PilotC-v2] s{seed} {init_kind:14s}: odd_res={odd_res:.6f} g_mid={row['gamma_mid_mean']:.3f} g_late={row['gamma_late_mean']:.3f} dev_gap={row['dev_gap_add_rmse']:.4f} t={row['wall_s']}s", flush=True)

    df = save_csv(B18_RES / "pilot_coevo.csv", rows)
    print("\n=== Pilot C v2 Summary (2-seed mean) ===")
    print(df.groupby("init_kind")[["odd_holdout_resid", "gamma_mid_mean", "gamma_late_mean", "dev_gap_add_rmse", "dev_gap_mrr"]].mean().round(5).to_string())


if __name__ == "__main__":
    main()
