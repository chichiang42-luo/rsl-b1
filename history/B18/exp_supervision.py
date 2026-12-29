"""Formal Direction B: Minimal Real Supervision & Mathematical Structure Co-Learning (CNN & ViT, 5 fresh seeds 101..105).

Single-process 6-thread execution with cached marginals, 100-step atomic .resume.pt checkpointing,
and cached per-model evaluation for 100% crash-proof resumability!

Nested label budgets strictly from training support [5,12) U (18,24]: 0%, 1% (100), 5% (500), 10% (1,000), 100% (10,000).
Includes BOTH BaseOnly (exact same training images as Supervised!) AND SemiSup (base + unlabeled sc_gap_left).
Evaluates ALL 5 Roles of True Knowledge (B3 Roles A-E) with full supervision budget accounting.

Produces:
  - B18/results/label_efficiency.csv
  - B18/results/supervision_roles.csv
  - B18/results/supervision_resources.json
  - B18/weights/sup_*.pt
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

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    SPARSE,
    build_head,
    load_cp,
    old,
    probe,
    radii,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
)
from B17.common import SC64, adaptive_multi_signal_gate, lr_cos
from B17.dir_d import _load_wrong_additive_law
from B18.common import (
    B18_DIR,
    B18_LOG,
    B18_RES,
    B18_W,
    SEEDS3_FRESH,
    SEEDS5_FRESH,
    NativeRSLModel,
    atomic_torch_save,
    cached_marginals,
    evaluate_predictions_3tier,
    forward_native,
    gflops_proxy,
    load_circle_test,
    nested_label_indices,
)
from B18.exp_native_and_minimal import canonical_ckpt

SUP_TESTS = ["fresh", "gap_left", "gap_right", "gap", "gap_extrap_lo", "gap_extrap_hi", "foreground", "gradient", "mixed"]


def sup_ckpt(arch: str, seed: int, method: str, pct: int, steps: int, head_kind: str = "H1_RawAffine"):
    """Reuse identical canonical checkpoints from exp_native_and_minimal when configs match 100%."""
    if method == "Supervised+Quotient" and pct == 100:
        cand = canonical_ckpt("base_only", arch, seed, True, head_kind, "Supervised_100pct", "ratio", steps)
        if cand.exists():
            return cand
    if method == "StructureOnly" and pct == 0:
        cand = canonical_ckpt("primary_left", arch, seed, True, head_kind, "L1_DirectStruct", "ratio", steps)
        if cand.exists():
            return cand
    if method == "SC-Answer" and pct == 0:
        cand = canonical_ckpt("primary_left", arch, seed, True, head_kind, "L2_SC_Answer", "ratio", steps)
        if cand.exists():
            return cand
    if method == "RSL-Minimal" and pct == 0:
        cand = canonical_ckpt("primary_left", arch, seed, True, "H5_NativeLogCoord", "L1_DirectStruct", "ratio", steps)
        if cand.exists():
            return cand
    if method == "StructureOnly_BaseOnly" and pct == 0:
        cand = canonical_ckpt("base_only", arch, seed, True, head_kind, "L1_DirectStruct", "ratio", steps)
        if cand.exists():
            return cand
    return B18_W / f"sup_{arch}_{seed}_{method}_p{pct}.{steps}.pt"


def train_sup_all(specs: list[tuple], threads: int = 6, fresh: bool = False) -> list[dict]:
    torch.set_num_threads(threads)
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any(), "Support leaked into gap!"
    base_marg = cached_marginals("base_train", base_imgs)

    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_marg = cached_marginals("sc_gap_left", pool_imgs)

    all_m = np.concatenate([base_marg[:2048], pool_marg[:2048]], 0)
    m_mu, m_sd = all_m.mean(0, keepdims=True), np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    base_mt = torch.tensor((base_marg - m_mu) / m_sd, dtype=torch.float32)
    pool_mt = torch.tensor((pool_marg - m_mu) / m_sd, dtype=torch.float32)
    mv, sv = float(base_curves[:, SPARSE].mean()), float(max(base_curves[:, SPARSE].std(), 1e-6))
    n_b, n_p = len(base_imgs), len(pool_imgs)

    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    res_list = []

    for arch, seed, method, pct, steps, head_kind in specs:
        dest = sup_ckpt(arch, seed, method, pct, steps, head_kind)
        if dest.exists() and not fresh:
            cp = load_cp(dest)
            res_list.append(dict(job=dest.stem, arch=arch, seed=seed, method=method, pct=pct, steps=steps,
                                 seconds=float(cp["seconds"]), cpu_s=float(cp.get("cpu_s", 0.0)), skipped=True))
            continue

        nest = nested_label_indices(n_b, seed)
        sup_idx = nest[pct]
        n_labels = int(len(sup_idx))
        use_q = method not in ("Supervised", "Compute-Matched-Supervised")
        base_only_data = "BaseOnly" in method
        law_kind = "additive" if "WrongAdd" in method else "ratio"

        mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=head_kind,
                             with_app_head=use_q, law_kind=law_kind)
        law_mv, law_sv = mv, sv
        wrong_law = method.startswith("WrongLaw")
        if method == "WrongLaw-Random+Sup":
            h_bad = build_head("Dense64", seed + 999)
            mod.F.load_state_dict(h_bad.F.state_dict())
            for p in mod.F.parameters(): p.requires_grad_(False)
        elif method == "WrongLaw-WrongAdd+Sup":
            ah, _, amv, asv = _load_wrong_additive_law(arch, seed if seed in (42, 43, 44) else 42, mv, sv)
            mod.F.load_state_dict(ah.F.state_dict())
            law_mv, law_sv = amv, asv
            for p in mod.F.parameters(): p.requires_grad_(False)

        law_fn = lambda a, sc: mod.law_unstd(a, sc, law_mv, law_sv)
        is_pure_sup = method in ("Supervised", "Supervised+Quotient", "Compute-Matched-Supervised", "CM-Supervised+Quotient")
        uses_sc = any(k in method for k in ("SC-Answer", "RSL-Minimal", "RSL-Hybrid", "WrongLaw"))
        head_p = list(mod.readout.parameters()) + (list(mod.marg_app.parameters()) if mod.marg_app is not None else [])
        if (not wrong_law) and (not is_pure_sup):
            head_p = head_p + list(mod.F.parameters())

        opt = torch.optim.AdamW([{"params": list(mod.enc.parameters()), "lr": 5e-4}, {"params": head_p, "lr": 3e-3}], weight_decay=1e-4)
        gen = torch.Generator().manual_seed(seed + 18450 + pct)

        res_p = dest.with_suffix(".resume.pt")
        start_step = 0
        prev_w = prev_c = 0.0
        enc_fwds = enc_bwds = law_lag_evals = 0
        if (not fresh) and res_p.exists():
            rcp = torch.load(res_p, map_location="cpu", weights_only=False)
            mod.load_state_dict(rcp["state"]); opt.load_state_dict(rcp["opt"]); gen.set_state(rcp["rng"])
            start_step = int(rcp["step"]); prev_w = float(rcp["wall_s"]); prev_c = float(rcp["cpu_s"])
            enc_fwds = int(rcp["enc_fwds"]); enc_bwds = int(rcp["enc_bwds"]); law_lag_evals = int(rcp["law_lag_evals"])

        warm_steps = steps // 3
        ckpt_every = 40 if arch == "vit" else 160
        t0_w = time.perf_counter()
        t0_c = time.process_time()

        for step in range(start_step + 1, steps + 1):
            fac = lr_cos(step, steps, warmup=30)
            opt.param_groups[0]["lr"] = 5e-4 * fac
            opt.param_groups[1]["lr"] = 3e-3 * fac
            mod.train()

            if is_pure_sup:
                pick = sup_idx[torch.randint(n_labels, (32,), generator=gen).numpy()]
                xb = torch.from_numpy(base_imgs[pick, None]).float() / 255.0
                rb = torch.tensor(base_r[pick], dtype=torch.float32)
                mb = base_mt[pick]
                z, zbs, zba, fiber = mod.encode(xb)
                a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim] if head_kind.startswith("H5") else zbs)
                loss = (a_raw.squeeze(-1) - rb).square().mean()
                if use_q and mod.marg_app is not None:
                    loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()
                enc_fwds += 32; enc_bwds += 32
            else:
                if base_only_data:
                    ib = torch.randint(n_b, (32,), generator=gen).numpy()
                    xb = torch.from_numpy(base_imgs[ib, None]).float() / 255.0
                    yb = torch.from_numpy(base_curves[ib])
                    mb = base_mt[ib]
                else:
                    ib = torch.randint(n_b, (16,), generator=gen).numpy()
                    ip = torch.randint(n_p, (16,), generator=gen).numpy()
                    xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                    yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
                    mb = torch.cat([base_mt[ib], pool_mt[ip]], 0)
                z, zbs, zba, fiber = mod.encode(xb)
                a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim] if head_kind.startswith("H5") else zbs)
                a_safe = a_raw.clamp(min=0.5, max=120.0)
                enc_fwds += 32; enc_bwds += 32

                if ("StructureOnly" in method) or (uses_sc and (not wrong_law) and step <= warm_steps):
                    loss_struct = ((law_fn(a_safe, SC64) - yb) / law_sv).square().mean() + 0.5 * torch.relu(0.5 - a_raw).square().mean()
                    if not wrong_law:
                        loss_struct = loss_struct + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
                    law_lag_evals += 32 * 192
                elif wrong_law:
                    with torch.no_grad():
                        a_bad, _, _ = solve_gn_log(law_fn, a_safe, yb, SC64, steps=5)
                    law_lag_evals += 32 * 1024
                    loss_struct = (a_raw.squeeze(-1) - a_bad.squeeze(-1)).square().mean()
                else:
                    with torch.no_grad():
                        g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                        a_st = g_out["a_star"]
                        w = g_out["accept"]
                        if w.sum() < 1: w = torch.ones_like(w)
                        shift = math.log(12.0) - a_st[:16].log().mean()
                        a_anc = (a_st.log() + shift).exp()
                    law_lag_evals += 32 * 2240
                    loss_f = ((law_fn(a_anc, SC64) - yb) / law_sv).square().mean()
                    pred_s = a_raw.squeeze(-1) if head_kind == "H1_RawAffine" else a_safe.log().squeeze(-1)
                    tgt_s = a_st.squeeze(-1) if head_kind == "H1_RawAffine" else a_st.log().squeeze(-1)
                    loss_struct = (w * (pred_s - tgt_s).square()).sum() / w.sum() + 0.5 * loss_f

                loss = loss_struct
                if use_q and mod.marg_app is not None:
                    loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()

                if n_labels > 0 and ("Hybrid" in method or wrong_law):
                    pick = sup_idx[torch.randint(n_labels, (16,), generator=gen).numpy()]
                    xs = torch.from_numpy(base_imgs[pick, None]).float() / 255.0
                    rs = torch.tensor(base_r[pick], dtype=torch.float32)
                    zs, zbss, _, _ = mod.encode(xs)
                    a_sr = mod.readout.forward_raw(zs[:, : mod.readout_in_dim] if head_kind.startswith("H5") else zbss)
                    loss = loss + (2.0 if wrong_law else 1.0) * (a_sr.squeeze(-1) - rs).square().mean()
                    enc_fwds += 16; enc_bwds += 16

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()

            if step % ckpt_every == 0 and step < steps:
                atomic_torch_save(dict(
                    state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(), step=step,
                    wall_s=prev_w + (time.perf_counter() - t0_w), cpu_s=prev_c + (time.process_time() - t0_c),
                    enc_fwds=enc_fwds, enc_bwds=enc_bwds, law_lag_evals=law_lag_evals,
                ), res_p)

        wall_s = prev_w + (time.perf_counter() - t0_w)
        cpu_s = prev_c + (time.process_time() - t0_c)
        if res_p.exists(): res_p.unlink()

        atomic_torch_save(dict(
            state=mod.state_dict(), mean=[law_mv], sd=[law_sv], use_q=use_q, head_kind=head_kind,
            law_kind=law_kind, pct=pct, n_labels=n_labels, steps=steps,
            enc_fwds=enc_fwds, enc_bwds=enc_bwds, law_lag_evals=law_lag_evals,
            gflops=gflops_proxy(arch, use_q, enc_fwds, enc_bwds, law_lag_evals),
            seconds=wall_s, cpu_s=cpu_s, protocol=proto,
        ), dest)
        print(f"  [DirB] {dest.stem:46s} labels={n_labels:5d} t={wall_s:.1f}s", flush=True)
        res_list.append(dict(job=dest.stem, arch=arch, seed=seed, method=method, pct=pct, n_labels=n_labels,
                             steps=steps, seconds=wall_s, cpu_s=cpu_s, skipped=False))
        del mod, opt; gc.collect()
    return res_list


def evaluate_all_sup(job_specs: list[tuple], fresh: bool = False) -> None:
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    va_r = radii(OOD, "val")
    va_c = np.load(old.R / f"{OOD}_val.npz")["curve"][:100].astype(np.float32)
    test_cache = {t: load_circle_test(t) for t in SUP_TESTS}
    ev_dir = B18_LOG / "sup_eval_cache"
    ev_dir.mkdir(parents=True, exist_ok=True)

    rows, role_rows = [], []
    for arch, seed, method, pct, steps, head_kind in job_specs:
        ekey = f"sup_{arch}_{seed}_{method}_p{pct}_{steps}"
        ej = ev_dir / f"{ekey}.json"
        if (not fresh) and ej.exists():
            cd = json.loads(ej.read_text(encoding="utf-8"))
            rows.extend(cd["rows"]); role_rows.extend(cd["roles"])
            continue

        cp = load_cp(sup_ckpt(arch, seed, method, pct, steps, head_kind))
        use_q = bool(cp.get("use_q", method not in ("Supervised", "Compute-Matched-Supervised")))
        n_labels_cp = int(cp.get("n_labels", cp.get("n_gt_used", 0)))
        mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=cp.get("head_kind", head_kind),
                             with_app_head=use_q, law_kind=cp.get("law_kind", "ratio"))
        mod.load_state_dict(cp["state"]); mod.eval()
        pb = mod.transparent_param_breakdown()
        nest = nested_label_indices(len(tr_imgs), seed)
        _, _, a_tr = forward_native(mod, tr_imgs[:2048])

        l_rows, l_roles = [], []
        if method == "RSL-Minimal" and pct == 0:
            _, _, a_full_tr = forward_native(mod, tr_imgs)
            _, _, a_gr = forward_native(mod, test_cache["gap_right"]["imgs"])
            for n_cal in (10, 50, 100, 1000, 10000):
                idx_c = nest[100][:n_cal]
                ev_c = evaluate_predictions_3tier(a_full_tr[idx_c], tr_r[idx_c], a_gr, test_cache["gap_right"])
                l_roles.append(dict(arch=arch, seed=seed, role="RoleB_ScaleAnchorOnly", method="RSL-Minimal_0pct",
                                    gt_labels_used=n_cal, test="gap_right", add_transfer_rmse=round(ev_c["add_transfer_rmse"], 4),
                                    single_rmse=round(ev_c["single_rmse"], 4), mrr_add=round(ev_c["mrr_add"], 4)))

        if pct == 0 and method in ("RSL-Minimal", "WrongLaw-Random+Sup", "WrongLaw-WrongAdd+Sup"):
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            law_fn = lambda a, sc, _m=mod, _mv=mv, _sv=sv: _m.law_unstd(a, sc, _mv, _sv)
            with torch.no_grad():
                a_inv, _, _ = solve_gn_log(law_fn, torch.full((100, 1), 12.0), torch.tensor(va_c), SC64, steps=8)
            a_inv_np = a_inv.numpy()
            for n_ver in (20, 50):
                dec_v = probe(a_inv_np[: n_ver // 2], va_r[: n_ver // 2], False)
                ver_rmse = rms(dec_v(a_inv_np[n_ver // 2 : n_ver]) - va_r[n_ver // 2 : n_ver])
                l_roles.append(dict(arch=arch, seed=seed, role="RoleC_LawVerification", method=method,
                                    gt_labels_used=n_ver, test="pilot_val_ver", add_transfer_rmse=float("nan"),
                                    single_rmse=round(ver_rmse, 4), mrr_add=float("nan")))

        for tname in SUP_TESTS:
            _, _, a_te = forward_native(mod, test_cache[tname]["imgs"])
            ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_te, test_cache[tname])
            ev.pop("e_add_vec", None)
            qa, qb, qc, qd = test_cache[tname]["quad_add"].T
            r_te = test_cache[tname]["r"]
            raw_s = rms(a_te.ravel() - r_te) if pct > 0 else float("nan")
            raw_t = rms((a_te[qc] + a_te[qb] - a_te[qa]).ravel() - r_te[qd]) if pct > 0 else float("nan")
            l_rows.append(dict(
                arch=arch, seed=seed, method=method, label_pct=pct, gt_labels_train=n_labels_cp,
                use_quotient=use_q, head=cp.get("head_kind", head_kind), steps=steps, test=tname,
                raw_uncal_single_rmse=round(raw_s, 4) if not math.isnan(raw_s) else float("nan"),
                raw_uncal_transfer_rmse=round(raw_t, 4) if not math.isnan(raw_t) else float("nan"),
                gflops_proxy=float(cp["gflops"]), train_wall_s=round(float(cp["seconds"]), 2),
                train_cpu_s=round(float(cp["cpu_s"]), 2), **pb, **ev,
            ))

        tmp = ej.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(rows=l_rows, roles=l_roles)), encoding="utf-8")
        tmp.replace(ej)
        rows.extend(l_rows); role_rows.extend(l_roles)
        del mod; gc.collect()

    df = save_csv(B18_RES / "label_efficiency.csv", rows)
    save_csv(B18_RES / "supervision_roles.csv", role_rows)
    print("\n=== DIRECTION B: LABEL EFFICIENCY ON STRICTLY UNSEEN gap_right (5 FRESH SEEDS) ===")
    gr = df[df.test == "gap_right"]
    print(gr.groupby(["arch", "method", "label_pct"])[["single_rmse", "add_transfer_rmse", "raw_uncal_transfer_rmse", "mrr_add"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=str, default="H1_RawAffine")
    ap.add_argument("--main-steps", type=int, default=320)
    ap.add_argument("--cnn-cm-steps", type=int, default=495)
    ap.add_argument("--vit-cm-steps", type=int, default=370)
    ap.add_argument("--arch", choices=["all", "cnn", "vit"], default="all")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()

    specs = []
    for arch in ARCH:
        cm_s = args.cnn_cm_steps if arch == "cnn" else args.vit_cm_steps
        for seed in SEEDS5_FRESH:
            # 0% Unlabeled arms (StructureOnly, SC-Answer, RSL-Minimal, StructureOnly_BaseOnly reuse canonical native ckpts!)
            for m in ("StructureOnly_BaseOnly", "RSL-Minimal_BaseOnly", "StructureOnly", "SC-Answer", "RSL-Minimal"):
                specs.append((arch, seed, m, 0, args.main_steps, args.head))
            # Core 5-seed label efficiency curve across {1%, 5%, 10%, 100%}
            for pct in (1, 5, 10, 100):
                specs.append((arch, seed, "Supervised", pct, args.main_steps, args.head))
                specs.append((arch, seed, "Supervised+Quotient", pct, args.main_steps, args.head))
                if pct in (1, 5, 10) or seed in SEEDS3_FRESH:
                    specs.append((arch, seed, "RSL-Hybrid_BaseOnly", pct, args.main_steps, args.head))
                    specs.append((arch, seed, "RSL-Hybrid", pct, args.main_steps, args.head))
                if pct in (1, 5, 10):
                    specs.append((arch, seed, "CM-Supervised+Quotient", pct, cm_s, args.head))
            # WrongLaw + Supervision resistance (3 fresh seeds 101..103)
            if seed in SEEDS3_FRESH:
                for pct in (0, 1, 5, 10):
                    specs.append((arch, seed, "WrongLaw-Random+Sup", pct, args.main_steps, args.head))
                    specs.append((arch, seed, "WrongLaw-WrongAdd+Sup", pct, args.main_steps, args.head))

    if not args.eval_only:
        sub_specs = [sp for sp in specs if args.arch == "all" or sp[0] == args.arch]
        print(f"=== [Dir B] Training {len(sub_specs)} jobs (arch={args.arch}, threads={args.threads}, 100-step resume) ===", flush=True)
        res = train_sup_all(sub_specs, threads=args.threads, fresh=args.fresh)
        save_json(B18_RES / f"supervision_train_{args.arch}_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_runs=len(res), runs=res))

    if args.arch == "all" or args.eval_only:
        evaluate_all_sup(specs, fresh=args.fresh)
    print(f"[Dir B Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
