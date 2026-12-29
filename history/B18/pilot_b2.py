"""Single-process cached Pilot B2 (6-thread CPU, zero MKL multiprocessing issues, datasets loaded ONCE)
and Pilot C (Progressive Soft-Gated Co-evolution on pilot_val with H1_RawAffine).

Strictly uses ONLY pilot seeds (42, 43) and isolated dev splits (pilot_val, pilot_val_gap, pilot_val_vis).
Saves:
  - B18/results/pilot_minimal_mech.csv
  - B18/results/pilot_compute_calibration.json
  - B18/results/pilot_coevo.csv
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    SPARSE,
    load_cp,
    marginals_batch,
    old,
    radii,
    save_csv,
    save_json,
    solve_gn_log,
)
from B17.base5 import base_ckpt_path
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

CACHE_DIR = B18_LOG / "pilot_b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FINALIST_CONFIGS = [
    ("Std_H0_DirectStruct", False, "H0_HistTanh", "L1_DirectStruct"),
    ("Std_H1_DirectStruct", False, "H1_RawAffine", "L1_DirectStruct"),
    ("Std_H5_NativeLog", False, "H5_NativeLogCoord", "L1_DirectStruct"),
    ("Quot_H0_DirectStruct", True, "H0_HistTanh", "L1_DirectStruct"),
    ("Quot_H1_DirectStruct", True, "H1_RawAffine", "L1_DirectStruct"),
    ("Quot_H5_NativeLog", True, "H5_NativeLogCoord", "L1_DirectStruct"),
    ("Quot_H1_SC_Answer", True, "H1_RawAffine", "L2_SC_Answer"),
    ("Quot_H1_JointScratch", True, "H1_RawAffine", "L5_JointLawScratch"),
    ("Quot_H1_SC_JointScratch", True, "H1_RawAffine", "L2_SC_JointScratch"),
]


def run_pilot_b2(threads: int = 6) -> pd.DataFrame:
    torch.set_num_threads(threads)
    steps = 250
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    tr_m = marginals_batch(tr_imgs)
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_gm = marginals_batch(pool_g)

    all_m = np.concatenate([tr_m[:2048], pool_gm[:2048]], 0)
    m_mu, m_sd = all_m.mean(0, keepdims=True), np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    tr_mt = torch.tensor((tr_m - m_mu) / m_sd, dtype=torch.float32)
    pl_mt = torch.tensor((pool_gm - m_mu) / m_sd, dtype=torch.float32)
    dev_gap = load_circle_test("pilot_val_gap")
    dev_vis = load_circle_test("pilot_val_vis")
    n_b, n_p = len(tr_imgs), len(pool_g)

    all_rows = []
    print(f"=== [Pilot B2] Running 36 cached finalist jobs ({steps} steps, single-process 6 threads) ===", flush=True)
    for arch in ARCH:
        for seed in PILOT_SEEDS:
            base_cp = load_cp(base_ckpt_path(arch, seed))
            f_state = {k.replace("head.F.", ""): v for k, v in base_cp["state"].items() if k.startswith("head.F.")}
            bmv, bsv = float(base_cp["mean"][0]), float(base_cp["sd"][0])

            for tag, use_q, hkind, mech in FINALIST_CONFIGS:
                cpath = CACHE_DIR / f"{arch}_{seed}_{tag}_{steps}.json"
                if cpath.exists():
                    out_rows = json.loads(cpath.read_text(encoding="utf-8"))
                    all_rows.extend(out_rows)
                    print(f"  [Cache  ] {arch} s{seed} {tag:24s}: gap_add={out_rows[0]['add_transfer_rmse']:.3f} vis_add={out_rows[1]['add_transfer_rmse']:.3f} t={out_rows[0]['wall_s']:.1f}s", flush=True)
                    continue

                mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=hkind, with_app_head=use_q)
                joint_law = "Joint" in mech
                if not joint_law:
                    mod.F.load_state_dict(f_state)
                    for p in mod.F.parameters():
                        p.requires_grad_(False)
                law_fn = lambda a, sc: mod.law_unstd(a, sc, bmv, bsv)

                head_p = list(mod.readout.parameters()) + (list(mod.marg_app.parameters()) if mod.marg_app is not None else [])
                if joint_law:
                    head_p = head_p + list(mod.F.parameters())
                params_groups = [{"params": list(mod.enc.parameters()), "lr": 5e-4}]
                if head_p:
                    params_groups.append({"params": head_p, "lr": 3e-3})
                opt = torch.optim.AdamW(params_groups, weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + 18900)

                t0_w = time.perf_counter()
                t0_c = time.process_time()
                res_p = CACHE_DIR / f"{arch}_{seed}_{tag}_{steps}.resume.pt"
                start_step, prev_w, prev_c = 0, 0.0, 0.0
                if res_p.exists():
                    rcp = torch.load(res_p, map_location="cpu", weights_only=False)
                    mod.load_state_dict(rcp["state"])
                    opt.load_state_dict(rcp["opt"])
                    gen.set_state(rcp["rng"])
                    start_step = int(rcp["step"])
                    prev_w = float(rcp["wall_s"])
                    prev_c = float(rcp["cpu_s"])
                warm = steps // 3
                for step in range(start_step + 1, steps + 1):
                    fac = lr_cos(step, steps, warmup=25)
                    opt.param_groups[0]["lr"] = 5e-4 * fac
                    if len(opt.param_groups) > 1:
                        opt.param_groups[1]["lr"] = 3e-3 * fac

                    ib = torch.randint(n_b, (16,), generator=gen).numpy()
                    ip = torch.randint(n_p, (16,), generator=gen).numpy()
                    xb = torch.from_numpy(np.concatenate([tr_imgs[ib], pool_g[ip]], 0)[:, None]).float() / 255.0
                    yb = torch.from_numpy(np.concatenate([tr_c[ib], pool_gc[ip]], 0))
                    mb = torch.cat([tr_mt[ib], pl_mt[ip]], 0)

                    mod.train()
                    z, zbs, zba, fiber = mod.encode(xb)
                    a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim] if hkind.startswith("H5") else zbs)
                    a_safe = a_raw.clamp(min=0.5, max=120.0)

                    if mech in ("L1_DirectStruct", "L5_JointLawScratch") or (mech == "L2_SC_JointScratch" and step <= warm):
                        loss = ((law_fn(a_safe, SC64) - yb) / bsv).square().mean() + 0.5 * torch.relu(0.5 - a_raw).square().mean()
                        if joint_law:
                            loss = loss + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
                    else:
                        with torch.no_grad():
                            g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                            a_st = g_out["a_star"]
                            w = g_out["accept"]
                            if w.sum() < 1:
                                w = torch.ones_like(w)
                            shift = math.log(12.0) - a_st[:16].log().mean()
                            a_anc = (a_st.log() + shift).exp()
                        loss = (w * (a_raw.squeeze(-1) - a_st.squeeze(-1)).square()).sum() / w.sum()
                        if joint_law:
                            loss = loss + 0.5 * ((law_fn(a_anc, SC64) - yb) / bsv).square().mean()

                    if use_q and mod.marg_app is not None:
                        loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()
                    if step % 80 == 0 and step < steps:
                        tmp_r = res_p.with_suffix(".tmp")
                        torch.save(dict(state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(),
                                        step=step, wall_s=prev_w + (time.perf_counter() - t0_w),
                                        cpu_s=prev_c + (time.process_time() - t0_c)), tmp_r)
                        tmp_r.replace(res_p)
                        print(f"    ckpt step {step}/{steps} ({arch} s{seed} {tag}) loss={float(loss.detach()):.4f} elapsed={prev_w + time.perf_counter()-t0_w:.1f}s", flush=True)

                wall_s = prev_w + (time.perf_counter() - t0_w)
                cpu_s = prev_c + (time.process_time() - t0_c)
                if res_p.exists():
                    res_p.unlink()
                _, _, a_tr = forward_native(mod, tr_imgs[:2048])
                pb = mod.transparent_param_breakdown()
                out_rows = []
                for dev_name, dev_d in [("pilot_val_gap", dev_gap), ("pilot_val_vis", dev_vis)]:
                    _, _, a_te = forward_native(mod, dev_d["imgs"])
                    ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_te, dev_d)
                    ev.pop("e_add_vec", None)
                    out_rows.append(dict(
                        arch=arch, seed=seed, config=tag, use_quot=use_q, head=hkind, mech=mech,
                        dev_test=dev_name, steps=steps, wall_s=round(wall_s, 2), cpu_s=round(cpu_s, 2),
                        **pb, **ev,
                    ))
                tmp_c = cpath.with_suffix(".tmp")
                tmp_c.write_text(json.dumps(out_rows), encoding="utf-8")
                tmp_c.replace(cpath)
                all_rows.extend(out_rows)
                print(f"  [PilotB2] {arch} s{seed} {tag:24s}: gap_add={out_rows[0]['add_transfer_rmse']:.3f} vis_add={out_rows[1]['add_transfer_rmse']:.3f} t={wall_s:.1f}s", flush=True)
                del mod, opt; import gc; gc.collect()

    df = save_csv(B18_RES / "pilot_minimal_mech.csv", all_rows)
    print("\n=== PILOT B2 SUMMARY: pilot_val_gap (2-seed mean) ===")
    print(df[df.dev_test == "pilot_val_gap"].groupby(["arch", "config"])[["single_rmse", "add_transfer_rmse", "mrr_add", "illegal_single_rate", "wall_s"]].mean().round(4).to_string())
    print("\n=== PILOT B2 SUMMARY: pilot_val_vis (2-seed mean) ===")
    print(df[df.dev_test == "pilot_val_vis"].groupby(["arch", "config"])[["single_rmse", "add_transfer_rmse", "mrr_add", "wall_s"]].mean().round(4).to_string())

    cal = {}
    for (arch, cfg), grp in df[df.dev_test == "pilot_val_gap"].groupby(["arch", "config"]):
        mw = float(grp["wall_s"].mean())
        mc = float(grp["cpu_s"].mean())
        cal[f"{arch}|{cfg}"] = dict(wall_s=round(mw, 3), cpu_s=round(mc, 3), ms_per_step=round(mw * 1000.0 / steps, 3))
    save_json(B18_RES / "pilot_compute_calibration.json", cal)
    return df


def run_pilot_c() -> pd.DataFrame:
    print("\n=== [Pilot C] Progressive Soft-Gated Co-Evolution Pilot (H1_RawAffine, pilot_val) ===", flush=True)
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    va_c = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    dev_gap = load_circle_test("pilot_val_gap")
    mv, sv = float(tr_c[:, SPARSE].mean()), float(max(tr_c[:, SPARSE].std(), 1e-6))

    rows = []
    for seed in PILOT_SEEDS:
        for init_kind in ("Random0", "VeryWeak35", "WrongAdditive"):
            mod = NativeRSLModel("cnn", seed=seed, use_quotient=False, head_kind="H1_RawAffine", with_app_head=False,
                                 law_kind="additive" if init_kind == "WrongAdditive" else "ratio")
            law_mv, law_sv = mv, sv
            if init_kind == "WrongAdditive":
                ah, _, amv, asv = _load_wrong_additive_law("cnn", seed, mv, sv)
                mod.F.load_state_dict(ah.F.state_dict())
                law_mv, law_sv = amv, asv
            law_fn = lambda a, sc, _m=mod, _mv=law_mv, _sv=law_sv: _m.law_unstd(a, sc, _mv, _sv)

            if init_kind == "VeryWeak35":
                opt0 = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=1e-4)
                g0 = torch.Generator().manual_seed(seed + 18700)
                for _ in range(35):
                    ix = torch.randint(len(tr_imgs), (32,), generator=g0).numpy()
                    xb = torch.from_numpy(tr_imgs[ix, None]).float() / 255.0
                    yb = torch.from_numpy(tr_c[ix])
                    _, _, a0 = mod.predict_raw(xb)
                    loss0 = ((law_fn(a0.clamp(min=0.5, max=120.0), SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    opt0.zero_grad(); loss0.backward(); opt0.step()

            opt_eh = torch.optim.AdamW([{"params": list(mod.readout.parameters()), "lr": 3e-3},
                                        {"params": list(mod.enc.parameters()), "lr": 4e-4}], weight_decay=1e-4)
            opt_f = torch.optim.AdamW(list(mod.F.parameters()), lr=4e-3, weight_decay=1e-4)
            gen = torch.Generator().manual_seed(seed + 18750)
            y_va_odd = torch.tensor(va_c[:, ODD_IDX])
            x_va_t = torch.from_numpy(va_imgs[:, None]).float() / 255.0

            gamma_hist = []
            for step in range(1, 451):
                ib = torch.randint(len(tr_imgs), (16,), generator=gen).numpy()
                ip = torch.randint(len(pool_g), (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([tr_imgs[ib], pool_g[ip]], 0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([tr_c[ib], pool_gc[ip]], 0))
                mod.train()
                _, _, a0 = mod.predict_raw(xb)
                a_safe = a0.clamp(min=0.5, max=120.0)

                if step <= 150:
                    loss = ((law_fn(a_safe[:16], SC64[EVEN_IDX]) - yb[:16, EVEN_IDX]) / law_sv).square().mean()
                    loss = loss + 0.5 * torch.relu(0.5 - a0[:16]).square().mean() + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
                    gamma_hist.append(0.0)
                else:
                    with torch.no_grad():
                        g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.0012, max_split_diff=0.06, min_curv=1e-3, steps=5)
                        soft_res = torch.sigmoid((0.0012 - g_out["res_val"]) / 0.0003)
                        valid_ok = ((g_out["split_diff"] < 0.06) & (g_out["curv"] > 1e-3)).float()
                        gamma = soft_res * valid_ok
                        gamma_hist.append(float(gamma.mean()))
                        a_for_f = torch.where(gamma[:, None] > 0.5, g_out["a_star"], a_safe.detach())
                        shift = math.log(12.0) - a_for_f[:16].log().mean()
                        a_anc = (a_for_f.log() + shift).exp()
                    loss_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    if gamma.sum() > 0.1:
                        loss_eh = (gamma * (a0.squeeze(-1) - g_out["a_star"].squeeze(-1)).square()).sum() / gamma.sum()
                        loss = loss_f + loss_eh
                    else:
                        loss = loss_f

                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt_eh.step(); opt_f.step()

            mod.eval()
            with torch.no_grad():
                _, _, av = mod.predict_raw(x_va_t)
                a_ev, _, _ = solve_gn_log(law_fn, av, torch.tensor(va_c[:, EVEN_IDX]), SC64[EVEN_IDX], steps=8)
                odd_res = float((law_fn(a_ev, SC64[ODD_IDX]) - y_va_odd).square().mean())
            _, _, a_tr = forward_native(mod, tr_imgs[:2048])
            _, _, a_dg = forward_native(mod, dev_gap["imgs"])
            ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_dg, dev_gap)
            rows.append(dict(
                seed=seed, init_kind=init_kind, odd_holdout_resid=round(odd_res, 6),
                gamma_late_mean=round(float(np.mean(gamma_hist[-100:])), 4),
                dev_gap_add_rmse=round(ev["add_transfer_rmse"], 4),
                dev_gap_mrr=round(ev["mrr_add"], 4),
            ))
            print(f"  [PilotC] s{seed} {init_kind:14s}: odd_res={odd_res:.5f} gamma_late={np.mean(gamma_hist[-100:]):.3f} dev_gap={ev['add_transfer_rmse']:.3f}", flush=True)

    return save_csv(B18_RES / "pilot_coevo.csv", rows)


def main() -> None:
    t0 = time.perf_counter()
    run_pilot_b2()
    run_pilot_c()
    print(f"\n[Pilot B2 & C Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
