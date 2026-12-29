"""Step 8: Pre-registered hypothesis testing (H1-H8), historical G3/G5-style gates, and stage verdict."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from B15.common import ARCH, B15_RES, SEEDS, read_json, save_csv, save_json

INV_CONDS = ["background", "foreground", "contrast", "position"]


def main() -> None:
    inv = pd.read_csv(B15_RES / "inversion_metrics.csv")
    inv_st = pd.read_csv(B15_RES / "inversion_strata.csv")
    bud = pd.read_csv(B15_RES / "budget.csv")
    res = pd.read_csv(B15_RES / "residuals.csv")
    met = pd.read_csv(B15_RES / "metrics.csv")
    st = pd.read_csv(B15_RES / "strata.csv")
    prb = pd.read_csv(B15_RES / "probes.csv")
    reps = pd.read_csv(B15_RES / "representations.csv")

    details = []
    by_seed_rows = []
    gate_rows = []

    # --- H1: Law generalization (B1.4 FullGap Dense64 EI_corr on gap) ---
    h1_pass = {}
    for arch, seed in product(ARCH, SEEDS):
        am = inv.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Dense64' and coord=='amortized' and test=='gap'").iloc[0]
        ei = inv.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Dense64' and coord=='EI_corr' and test=='gap'").iloc[0]
        ok = bool(ei["rmse"] <= 0.30 and ei["mrr"] >= 0.80 and ei["rmse"] < am["rmse"])
        h1_pass[(arch, seed)] = ok
        details.append(dict(gate="H1_LawGeneralization", arch=arch, seed=seed, metric="gap_ei_rmse/mrr_vs_am",
                            val1=float(ei["rmse"]), val2=float(ei["mrr"]), ref=float(am["rmse"]), passed=ok))
    h1_ok = sum(h1_pass.values()) == 6
    gate_rows.append(dict(gate="H1", name="规律泛化 (FullGap Dense64 EI on gap)", cnn_pass=sum(h1_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h1_pass[("vit", s)] for s in SEEDS), total_pass=sum(h1_pass.values()), total=6,
                          rule="6/6: rmse<=0.30 & mrr>=0.80 & rmse<amort", result="PASS" if h1_ok else "FAIL"))

    # --- H2: Extractor localization (gap MSE(EI) <= 0.3 * MSE(amort)) ---
    h2_pass = {}
    for arch, seed in product(ARCH, SEEDS):
        row = bud.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Dense64' and test=='gap'").iloc[0]
        ok = bool(row["mse_ratio"] <= 0.30)
        h2_pass[(arch, seed)] = ok
        details.append(dict(gate="H2_ExtractorLocalization", arch=arch, seed=seed, metric="mse_ei/mse_amort",
                            val1=float(row["mse_ratio"]), val2=float(row["extractor_rms"]), ref=0.30, passed=ok))
    h2_ok = sum(h2_pass.values()) >= 5
    gate_rows.append(dict(gate="H2", name="提取器误差定位 (MSE_EI <= 0.3*MSE_am)", cnn_pass=sum(h2_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h2_pass[("vit", s)] for s in SEEDS), total_pass=sum(h2_pass.values()), total=6,
                          rule=">=5/6: mse_ei <= 0.3*mse_am", result="PASS" if h2_ok else "FAIL"))

    # --- H3a & H3b: Dense measurement mechanism ---
    h3a_pass, h3b_pass = {}, {}
    for arch, seed in product(ARCH, SEEDS):
        ei64 = inv.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Dense64' and coord=='EI_corr' and test=='gap'").iloc[0]
        ei5 = inv.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Scale13' and coord=='EI_corr' and test=='gap'").iloc[0]
        oka = bool(ei64["rmse"] <= ei5["rmse"])
        h3a_pass[(arch, seed)] = oka
        details.append(dict(gate="H3a_DenseLawBetter", arch=arch, seed=seed, metric="ei64_vs_ei5_gap_rmse",
                            val1=float(ei64["rmse"]), val2=np.nan, ref=float(ei5["rmse"]), passed=oka))

        lin = met.query("source=='B15_head' and arch==@arch and seed==@seed and method=='RatioLinear' and coord=='amortized' and test=='gap'").iloc[0]
        tan = inv.query("tag=='FullGap' and arch==@arch and seed==@seed and method=='Dense64' and coord=='amortized' and test=='gap'").iloc[0]
        okb = bool(lin["rmse"] < tan["rmse"])
        h3b_pass[(arch, seed)] = okb
        details.append(dict(gate="H3b_LinearHeadBetter", arch=arch, seed=seed, metric="lin_vs_tanh_gap_rmse",
                            val1=float(lin["rmse"]), val2=np.nan, ref=float(tan["rmse"]), passed=okb))

    h3a_ok = sum(h3a_pass.values()) >= 4
    h3b_ok = sum(h3b_pass.values()) >= 4
    gate_rows.append(dict(gate="H3a", name="密集测量改善规律 (EI64 <= EI5 on gap)", cnn_pass=sum(h3a_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h3a_pass[("vit", s)] for s in SEEDS), total_pass=sum(h3a_pass.values()), total=6,
                          rule=">=4/6: EI64 <= EI5", result="PASS" if h3a_ok else "FAIL"))
    gate_rows.append(dict(gate="H3b", name="线性坐标头改善缺口 (Linear < Tanh)", cnn_pass=sum(h3b_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h3b_pass[("vit", s)] for s in SEEDS), total_pass=sum(h3b_pass.values()), total=6,
                          rule=">=4/6: RatioLinear < RatioTanh", result="PASS" if h3b_ok else "FAIL"))
    gate_rows.append(dict(gate="H3", name="密集退步机制 (H3a & H3b)", cnn_pass=sum(h3a_pass[("cnn", s)] and h3b_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h3a_pass[("vit", s)] and h3b_pass[("vit", s)] for s in SEEDS),
                          total_pass=sum(h3a_pass[k] and h3b_pass[k] for k in h3a_pass), total=6,
                          rule="H3a & H3b both pass", result="PASS" if (h3a_ok and h3b_ok) else ("PARTIAL" if (h3a_ok or h3b_ok) else "FAIL")))

    # --- H4: Unlabeled residual monitor across all 36 FullGap frozen models ---
    res_frz = res.query("source in ['B15_head', 'B14_ref', 'B13_ref']")
    rho_sel, p_sel = spearmanr(res_frz["sel_gap_amort_resid"], res_frz["gap_amort_rmse"])
    rho_tr, p_tr = spearmanr(res_frz["final_train_loss"], res_frz["gap_amort_rmse"])
    h4_ok = bool(rho_sel >= 0.60 and abs(rho_tr) < rho_sel)
    details.append(dict(gate="H4_UnlabeledMonitor", arch="all", seed=0, metric="spearman_sel_gap_vs_train_loss",
                        val1=float(rho_sel), val2=float(rho_tr), ref=0.60, passed=h4_ok))
    gate_rows.append(dict(gate="H4", name="无标签残差监测 (Spearman>=0.60 & >|train|)", cnn_pass=int(h4_ok), vit_pass=int(h4_ok),
                          total_pass=int(h4_ok), total=1, rule=f"rho_sel={rho_sel:.3f}>=0.60 & |rho_tr|={abs(rho_tr):.3f}<rho_sel",
                          result="PASS" if h4_ok else "FAIL"))

    # --- H5: Target invariance (id Dense64 EI_corr on 4 visual conditions <= 0.30) ---
    h5_pass = {}
    for arch, seed in product(ARCH, SEEDS):
        sub = inv.query("tag=='id' and arch==@arch and seed==@seed and method=='Dense64' and coord=='EI_corr' and test in @INV_CONDS")
        mx = float(sub["rmse"].max())
        ok = bool(len(sub) == 4 and mx <= 0.30)
        h5_pass[(arch, seed)] = ok
        details.append(dict(gate="H5_TargetInvariance", arch=arch, seed=seed, metric="max_4cond_ei_corr_rmse",
                            val1=mx, val2=float(sub["mrr"].min()), ref=0.30, passed=ok))
    h5_ok = sum(h5_pass.values()) == 6
    gate_rows.append(dict(gate="H5", name="目标不变性 (id Dense64 EI_corr 4条件<=0.30)", cnn_pass=sum(h5_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h5_pass[("vit", s)] for s in SEEDS), total_pass=sum(h5_pass.values()), total=6,
                          rule="6/6: bg,fg,contrast,pos <= 0.30", result="PASS" if h5_ok else "FAIL"))

    # --- H6: E2E Gap Generalization (P3 Rand-Dense64 amortized) ---
    h6_pass = {}
    for arch, seed in product(ARCH, SEEDS):
        fr = met.query("source=='B15_e2e' and tag=='P3' and arch==@arch and seed==@seed and method=='Rand-Dense64' and coord=='amortized' and test=='fresh'").iloc[0]
        gp = met.query("source=='B15_e2e' and tag=='P3' and arch==@arch and seed==@seed and method=='Rand-Dense64' and coord=='amortized' and test=='gap'").iloc[0]
        ok = bool(fr["rmse"] <= 0.30 and fr["mrr"] >= 0.80 and gp["rmse"] <= 0.30 and gp["mrr"] >= 0.80 and fr["train_var"] > 1e-6)
        h6_pass[(arch, seed)] = ok
        details.append(dict(gate="H6_E2EGap", arch=arch, seed=seed, metric="fresh_and_gap_rmse/mrr",
                            val1=float(gp["rmse"]), val2=float(gp["mrr"]), ref=float(fr["rmse"]), passed=ok))
    h6_cnn = sum(h6_pass[("cnn", s)] for s in SEEDS) == 3
    h6_vit = sum(h6_pass[("vit", s)] for s in SEEDS) == 3
    h6_ok = h6_cnn or h6_vit
    gate_rows.append(dict(gate="H6", name="端到端缺口泛化 (P3 Rand-Dense64)", cnn_pass=sum(h6_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h6_pass[("vit", s)] for s in SEEDS), total_pass=sum(h6_pass.values()), total=6,
                          rule="3/3 in cnn or vit: fresh&gap <=0.30 & MRR>=0.80 & var>1e-6",
                          result="PASS" if h6_ok else ("PARTIAL" if sum(h6_pass.values()) > 0 else "FAIL")))

    # --- H7: E2E Invariance (P4 Corr vs Raw) ---
    h7_pass = {}
    for arch, seed in product(ARCH, SEEDS):
        c_disk = met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='Corr' and coord=='amortized' and test=='disk'").iloc[0]
        cond_ok = c_disk["rmse"] <= 0.30
        max_c = 0.0
        min_imp = 1.0
        for cond in INV_CONDS:
            rc = float(met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='Corr' and coord=='amortized' and test==@cond").iloc[0]["rmse"])
            rr = float(met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='Raw' and coord=='amortized' and test==@cond").iloc[0]["rmse"])
            imp = (rr - rc) / max(rr, 1e-12)
            max_c = max(max_c, rc)
            min_imp = min(min_imp, imp)
            cond_ok = cond_ok and (rc <= 0.30) and (imp >= 0.20)
        h7_pass[(arch, seed)] = bool(cond_ok)
        details.append(dict(gate="H7_E2EInvariance", arch=arch, seed=seed, metric="max_4cond_corr/min_imp_vs_raw",
                            val1=max_c, val2=min_imp, ref=float(c_disk["rmse"]), passed=bool(cond_ok)))
    h7_cnn = sum(h7_pass[("cnn", s)] for s in SEEDS) == 3
    h7_vit = sum(h7_pass[("vit", s)] for s in SEEDS) == 3
    h7_ok = h7_cnn or h7_vit
    gate_rows.append(dict(gate="H7", name="端到端视觉不变性 (P4 Corr vs Raw)", cnn_pass=sum(h7_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h7_pass[("vit", s)] for s in SEEDS), total_pass=sum(h7_pass.values()), total=6,
                          rule="3/3 in cnn or vit: disk&4cond<=0.30 & >=20% better than Raw",
                          result="PASS" if h7_ok else ("PARTIAL" if sum(h7_pass.values()) > 0 else "FAIL")))

    # --- H8: Information Retention (P4 CorrMarg z tanh32 R2>=0.90 on x,y,fg,bg + H7 invariance) ---
    h8_pass = {}
    ret_attrs = ["x", "y", "fg", "bg"]
    for arch, seed in product(ARCH, SEEDS):
        p_sub = prb.query("tag=='P4' and arch==@arch and seed==@seed and method=='CorrMarg' and space=='z' and probe=='tanh32' and attribute in @ret_attrs")
        min_r2 = float(p_sub["r2"].min())
        c_disk = met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='CorrMarg' and coord=='amortized' and test=='disk'").iloc[0]
        inv_ok = c_disk["rmse"] <= 0.30
        max_c = 0.0
        for cond in INV_CONDS:
            rc = float(met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='CorrMarg' and coord=='amortized' and test==@cond").iloc[0]["rmse"])
            rr = float(met.query("source=='B15_e2e' and tag=='P4' and arch==@arch and seed==@seed and method=='Raw' and coord=='amortized' and test==@cond").iloc[0]["rmse"])
            max_c = max(max_c, rc)
            inv_ok = inv_ok and (rc <= 0.30) and ((rr - rc) / max(rr, 1e-12) >= 0.20)
        ok = bool(len(p_sub) == 4 and min_r2 >= 0.90 and inv_ok)
        h8_pass[(arch, seed)] = ok
        details.append(dict(gate="H8_InfoRetention", arch=arch, seed=seed, metric="min_r2_xyfgbg / max_4cond_rmse",
                            val1=min_r2, val2=max_c, ref=0.90, passed=ok))
    h8_cnn = sum(h8_pass[("cnn", s)] for s in SEEDS) == 3
    h8_vit = sum(h8_pass[("vit", s)] for s in SEEDS) == 3
    h8_ok = h8_cnn or h8_vit
    gate_rows.append(dict(gate="H8", name="视觉信息保留 (P4 CorrMarg R2>=0.90 & H7)", cnn_pass=sum(h8_pass[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(h8_pass[("vit", s)] for s in SEEDS), total_pass=sum(h8_pass.values()), total=6,
                          rule="3/3 in cnn or vit: x,y,fg,bg R2>=0.90 & H7 met",
                          result="PASS" if h8_ok else ("PARTIAL" if sum(h8_pass.values()) > 0 else "FAIL")))

    # --- Historical G3_style and G5_gap_style on P3 Rand-Dense64 & B1.4 FullGap EI_corr ---
    def check_g3_g5(df_m, df_s, q_str, label):
        g3_p, g5_p = {}, {}
        for arch, seed in product(ARCH, SEEDS):
            sub_m = df_m.query(f"{q_str} and arch==@arch and seed==@seed")
            sub_s = df_s.query(f"{q_str} and arch==@arch and seed==@seed")
            fr = sub_m.query("test=='fresh'").iloc[0]
            gp = sub_m.query("test=='gap'").iloc[0]
            g3 = bool(
                fr["rmse"] <= 0.30
                and fr["mrr"] >= 0.80
                and fr["train_var"] > 1e-6
                and fr["invalid"] <= 0.01
                and fr["zero"] >= 1.10 * fr["rmse"]
                and fr["random"] >= 1.10 * fr["rmse"]
                and fr["shuffle"] >= 1.10 * fr["rmse"]
            )
            deep_r = float(sub_s.query("test=='gap' and subset=='deep'").iloc[0]["rmse"])
            c_only = float(sub_s.query("test=='fresh' and subset=='C_only'").iloc[0]["rmse"])
            d_only = float(sub_s.query("test=='fresh' and subset=='D_only'").iloc[0]["rmse"])
            cross = float(sub_s.query("test=='fresh' and subset=='cross'").iloc[0]["rmse"])
            g5 = bool(
                gp["rmse"] <= 0.30
                and gp["mrr"] >= 0.80
                and deep_r <= 0.45
                and c_only <= 0.45
                and d_only <= 0.45
                and cross <= 0.45
            )
            g3_p[(arch, seed)] = g3
            g5_p[(arch, seed)] = g5
        gate_rows.append(dict(gate=f"G3_{label}", name=f"历史G3风格 ({label})", cnn_pass=sum(g3_p[("cnn", s)] for s in SEEDS),
                              vit_pass=sum(g3_p[("vit", s)] for s in SEEDS), total_pass=sum(g3_p.values()), total=6,
                              rule="fresh<=0.30/0.80 + controls", result="PASS" if sum(g3_p.values()) == 6 else ("PARTIAL" if sum(g3_p.values()) > 0 else "FAIL")))
        gate_rows.append(dict(gate=f"G5_{label}", name=f"历史G5缺口风格 ({label})", cnn_pass=sum(g5_p[("cnn", s)] for s in SEEDS),
                              vit_pass=sum(g5_p[("vit", s)] for s in SEEDS), total_pass=sum(g5_p.values()), total=6,
                              rule="gap<=0.30/0.80 & deep/C/D/cross<=0.45", result="PASS" if sum(g5_p.values()) == 6 else ("PARTIAL" if sum(g5_p.values()) > 0 else "FAIL")))
        return g3_p, g5_p

    g3_p3, g5_p3 = check_g3_g5(met, st, "source=='B15_e2e' and tag=='P3' and method=='Rand-Dense64' and coord=='amortized'", "P3_RandDense64")
    g3_ei, g5_ei = check_g3_g5(inv, inv_st, "tag=='FullGap' and method=='Dense64' and coord=='EI_corr'", "FullGap_EI_hybrid")

    for arch, seed in product(ARCH, SEEDS):
        by_seed_rows.append(
            dict(
                arch=arch,
                seed=seed,
                H1=h1_pass[(arch, seed)],
                H2=h2_pass[(arch, seed)],
                H3a=h3a_pass[(arch, seed)],
                H3b=h3b_pass[(arch, seed)],
                H5=h5_pass[(arch, seed)],
                H6=h6_pass[(arch, seed)],
                H7=h7_pass[(arch, seed)],
                H8=h8_pass[(arch, seed)],
                G3_P3=g3_p3[(arch, seed)],
                G5_P3=g5_p3[(arch, seed)],
                G5_EI=g5_ei[(arch, seed)],
            )
        )

    # Collapse audit across ALL 36 e2e runs
    any_e2e_collapse = bool(reps["collapse"].any())
    same_arch_h6_h7 = (h6_cnn and h7_cnn) or (h6_vit and h7_vit)
    if h1_ok and same_arch_h6_h7:
        stage_result = "PASS"
    elif h1_ok or h6_ok or h7_ok:
        stage_result = "PARTIAL"
    else:
        stage_result = "FAIL"

    recommend_b2 = bool(same_arch_h6_h7 and not any_e2e_collapse)

    verdict = dict(
        stage="RSL v0.2 Stage B1.5",
        result=stage_result,
        recommend_stage_B2=recommend_b2,
        same_arch_H6_H7=dict(cnn=bool(h6_cnn and h7_cnn), vit=bool(h6_vit and h7_vit)),
        any_e2e_collapse=any_e2e_collapse,
        hypotheses=dict(
            H1=h1_ok,
            H2=h2_ok,
            H3a=h3a_ok,
            H3b=h3b_ok,
            H3=bool(h3a_ok and h3b_ok),
            H4=h4_ok,
            H4_spearman_sel_gap=float(rho_sel),
            H4_p_sel_gap=float(p_sel),
            H4_spearman_train_loss=float(rho_tr),
            H5=h5_ok,
            H6=h6_ok,
            H6_cnn=h6_cnn,
            H6_vit=h6_vit,
            H7=h7_ok,
            H7_cnn=h7_cnn,
            H7_vit=h7_vit,
            H8=h8_ok,
            H8_cnn=h8_cnn,
            H8_vit=h8_vit,
        ),
    )

    save_csv(B15_RES / "gates.csv", gate_rows)
    save_csv(B15_RES / "gate_detail.csv", details)
    save_csv(B15_RES / "by_seed.csv", by_seed_rows)
    save_json(B15_RES / "verdict.json", verdict)

    print("=== STAGE B1.5 GATES ===")
    print(pd.DataFrame(gate_rows)[["gate", "cnn_pass", "vit_pass", "total_pass", "total", "result"]].to_string(index=False))
    print("\n=== VERDICT ===")
    print(verdict)


if __name__ == "__main__":
    main()
