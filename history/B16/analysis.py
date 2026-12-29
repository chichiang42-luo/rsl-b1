"""Step 9b: Compute pre-registered B1.6 hypotheses (H1-H6), fair control comparisons, and stage verdict."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from B16.common import ARCH, B16_RES, SEEDS, save_csv, save_json

VIS_4 = ["background", "foreground", "contrast", "position"]


def main() -> None:
    cs = pd.read_csv(B16_RES / "correction_solvers.csv")
    ca = pd.read_csv(B16_RES / "correction_detection_auc.csv")
    gm = pd.read_csv(B16_RES / "gap_metrics.csv")
    ge = pd.read_csv(B16_RES / "gap_encoder_probes.csv")
    gr = pd.read_csv(B16_RES / "gap_representations.csv")
    vm = pd.read_csv(B16_RES / "vis_metrics.csv")
    vd = pd.read_csv(B16_RES / "vis_drift.csv")
    vp = pd.read_csv(B16_RES / "vis_probes.csv")
    vr = pd.read_csv(B16_RES / "vis_representations.csv")
    co = pd.read_csv(B16_RES / "coevo_metrics.csv")

    gates = []
    details = []
    by_seed = {(a, s): dict(arch=a, seed=s) for a, s in product(ARCH, SEEDS)}

    # --- H1a: GN-log-5 gap self-correction ---
    h1a = {}
    for a, s in product(ARCH, SEEDS):
        r0 = cs.query("arch==@a and seed==@s and test=='gap' and solver=='Amortized_a0'").iloc[0]
        r5 = cs.query("arch==@a and seed==@s and test=='gap' and solver=='GN_log_5' and curve=='BorderMedian'").iloc[0]
        ok = bool(r5["rmse"] <= 0.30 and r5["mrr"] >= 0.80 and r5["rmse"] < r0["rmse"])
        h1a[(a, s)] = ok
        by_seed[(a, s)]["H1a"] = ok
        details.append(dict(gate="H1a", arch=a, seed=s, val1=float(r5["rmse"]), val2=float(r5["mrr"]), ref=float(r0["rmse"]), passed=ok))
    h1a_ok = sum(h1a.values()) == 6

    # --- H1b: GN-log-5 visual stress self-correction ---
    h1b = {}
    for a, s in product(ARCH, SEEDS):
        sub = cs.query("arch==@a and seed==@s and solver=='GN_log_5' and curve=='BorderMedian' and test in @VIS_4")
        mx = float(sub["rmse"].max())
        ok = bool(len(sub) == 4 and mx <= 0.30)
        h1b[(a, s)] = ok
        by_seed[(a, s)]["H1b"] = ok
        details.append(dict(gate="H1b", arch=a, seed=s, val1=mx, val2=float(sub["mrr"].min()), ref=0.30, passed=ok))
    h1b_ok = sum(h1b.values()) == 6

    # --- H1c: Wrong-law detection AUC >= 0.95 & gate accept/reject >= 0.95 ---
    h1c = {}
    for a, s in product(ARCH, SEEDS):
        row = ca.query("arch==@a and seed==@s").iloc[0]
        ok = bool(row["auc_learned_vs_random"] >= 0.95 and row["accept_learned"] >= 0.95 and row["reject_random"] >= 0.95)
        h1c[(a, s)] = ok
        by_seed[(a, s)]["H1c"] = ok
        details.append(dict(gate="H1c", arch=a, seed=s, val1=float(row["auc_learned_vs_random"]), val2=float(row["reject_random"]), ref=0.95, passed=ok))
    h1c_ok = sum(h1c.values()) == 6
    h1_ok = h1a_ok and h1b_ok and h1c_ok

    gates.append(dict(gate="H1", name="数学规律自校正性 (H1a缺口 & H1b视觉 & H1c错律识别)",
                      cnn_pass=sum(h1a[("cnn", s)] and h1b[("cnn", s)] and h1c[("cnn", s)] for s in SEEDS),
                      vit_pass=sum(h1a[("vit", s)] and h1b[("vit", s)] and h1c[("vit", s)] for s in SEEDS),
                      total_pass=sum(h1a[k] and h1b[k] and h1c[k] for k in h1a), total=6,
                      rule="6/6: gap&4vis<=0.30, AUC>=0.95", result="PASS" if h1_ok else "FAIL"))

    # --- H2: Stability & convergence (GN_log_5 vs GD_raw_20 & EI_global) ---
    h2 = {}
    for a, s in product(ARCH, SEEDS):
        g5 = cs.query("arch==@a and seed==@s and test=='gap' and solver=='GN_log_5'").iloc[0]
        gdr = cs.query("arch==@a and seed==@s and test=='gap' and solver=='GD_raw_20'").iloc[0]
        ei = cs.query("arch==@a and seed==@s and test=='gap' and solver=='EI_global'").iloc[0]
        ok = bool(g5["rmse"] < gdr["rmse"] and g5["resid"] < gdr["resid"] and g5["wrong_dir_rate"] <= 0.05 and abs(g5["rmse"] - ei["rmse"]) <= 0.02)
        h2[(a, s)] = ok
        by_seed[(a, s)]["H2"] = ok
        details.append(dict(gate="H2", arch=a, seed=s, val1=float(abs(g5["rmse"] - ei["rmse"])), val2=float(g5["wrong_dir_rate"]), ref=0.02, passed=ok))
    h2_ok = sum(h2.values()) == 6
    gates.append(dict(gate="H2", name="修正稳定性与收敛性 (GN5优于GD_raw且贴近全局EI)",
                      cnn_pass=sum(h2[("cnn", s)] for s in SEEDS), vit_pass=sum(h2[("vit", s)] for s in SEEDS),
                      total_pass=sum(h2.values()), total=6,
                      rule="6/6: GN5<GD_raw, wrong<=5%, |GN5-EI|<=0.02", result="PASS" if h2_ok else "FAIL"))

    # --- H3a: Pure-forward internalization on gap_left ---
    h3a, h3b, h3c = {}, {}, {}
    for a, s in product(ARCH, SEEDS):
        b_gl = gm.query("arch==@a and seed==@s and method=='Base' and test=='gap_left'").iloc[0]
        sc_gl = gm.query("arch==@a and seed==@s and method=='SC-Learned' and test=='gap_left'").iloc[0]
        ho_gl = gm.query("arch==@a and seed==@s and method=='SC-HeadOnly' and test=='gap_left'").iloc[0]
        sc_gp = gm.query("arch==@a and seed==@s and method=='SC-Learned' and test=='gap'").iloc[0]
        ho_gp = gm.query("arch==@a and seed==@s and method=='SC-HeadOnly' and test=='gap'").iloc[0]

        oka = bool(sc_gl["rmse"] <= 0.30 and sc_gl["mrr"] >= 0.80 and sc_gl["rmse"] <= 0.50 * b_gl["rmse"])
        okb = bool(sc_gl["rmse"] <= 0.80 * ho_gl["rmse"] and sc_gp["rmse"] <= 0.80 * ho_gp["rmse"])

        eb_gl = ge.query("arch==@a and seed==@s and method=='Base' and test=='gap_left'").iloc[0]
        es_gl = ge.query("arch==@a and seed==@s and method=='SC-Learned' and test=='gap_left'").iloc[0]
        okc = bool(es_gl["enc_ridge_single_rmse"] <= 0.70 * eb_gl["enc_ridge_single_rmse"] and es_gl["enc_ridge_transfer_rmse"] <= 0.70 * eb_gl["enc_ridge_transfer_rmse"])

        h3a[(a, s)], h3b[(a, s)], h3c[(a, s)] = oka, okb, okc
        by_seed[(a, s)]["H3a"] = oka
        by_seed[(a, s)]["H3b"] = okb
        by_seed[(a, s)]["H3c"] = okc
        details.append(dict(gate="H3a", arch=a, seed=s, val1=float(sc_gl["rmse"]), val2=float(sc_gl["mrr"]), ref=float(b_gl["rmse"]), passed=oka))
        details.append(dict(gate="H3b", arch=a, seed=s, val1=float(sc_gl["rmse"]), val2=float(sc_gp["rmse"]), ref=float(ho_gl["rmse"]), passed=okb))
        details.append(dict(gate="H3c", arch=a, seed=s, val1=float(es_gl["enc_ridge_single_rmse"]), val2=float(es_gl["enc_ridge_transfer_rmse"]), ref=float(eb_gl["enc_ridge_single_rmse"]), passed=okc))

    def arch3(d):
        c = sum(d[("cnn", s)] for s in SEEDS) == 3
        v = sum(d[("vit", s)] for s in SEEDS) == 3
        return c, v, (c or v)

    h3a_c, h3a_v, h3a_ok = arch3(h3a)
    h3b_c, h3b_v, h3b_ok = arch3(h3b)
    h3c_c, h3c_v, h3c_ok = arch3(h3c)
    h3_cnn = h3a_c and h3b_c and h3c_c
    h3_vit = h3a_v and h3b_v and h3c_v
    h3_ok = h3_cnn or h3_vit

    for gcode, gname, d, ok, rule in [
        ("H3a", "纯前向知识内化 (SC-Learned gap_left<=0.30/0.80 & 降>=50%)", h3a, h3a_ok, "3/3 in cnn or vit"),
        ("H3b", "全网络内化超越仅改头 (SC-Learned <= 0.8*SC-HeadOnly)", h3b, h3b_ok, "3/3 in cnn or vit"),
        ("H3c", "独立视觉编码器表征改善 (重训线性读出降>=30%)", h3c, h3c_ok, "3/3 in cnn or vit"),
    ]:
        gates.append(dict(gate=gcode, name=gname, cnn_pass=sum(d[("cnn", s)] for s in SEEDS),
                          vit_pass=sum(d[("vit", s)] for s in SEEDS), total_pass=sum(d.values()), total=6,
                          rule=rule, result="PASS" if ok else ("PARTIAL" if sum(d.values()) > 0 else "FAIL")))

    # --- H4a: Strictly unseen radius gap_right [15, 18] ---
    h4a = {}
    for a, s in product(ARCH, SEEDS):
        b_gr = gm.query("arch==@a and seed==@s and method=='Base' and test=='gap_right'").iloc[0]
        sc_gr = gm.query("arch==@a and seed==@s and method=='SC-Learned' and test=='gap_right'").iloc[0]
        ok = bool(sc_gr["rmse"] <= 0.30 and sc_gr["mrr"] >= 0.80 and sc_gr["rmse"] <= 0.50 * b_gr["rmse"])
        h4a[(a, s)] = ok
        by_seed[(a, s)]["H4a"] = ok
        details.append(dict(gate="H4a", arch=a, seed=s, val1=float(sc_gr["rmse"]), val2=float(sc_gr["mrr"]), ref=float(b_gr["rmse"]), passed=ok))
    h4a_c, h4a_v, h4a_ok = arch3(h4a)
    gates.append(dict(gate="H4a", name="严格未见半径区间外推 (gap_right [15,18] 纯前向<=0.30/0.80)",
                      cnn_pass=sum(h4a[("cnn", s)] for s in SEEDS), vit_pass=sum(h4a[("vit", s)] for s in SEEDS),
                      total_pass=sum(h4a.values()), total=6, rule="3/3 in cnn or vit",
                      result="PASS" if h4a_ok else ("PARTIAL" if sum(h4a.values()) > 0 else "FAIL")))

    # --- H4b: Strictly unseen visual conditions (fg, contrast) + seen (disk, bg, pos) ---
    h4b = {}
    for a, s in product(ARCH, SEEDS):
        ok = True
        max_unseen = 0.0
        max_seen = 0.0
        for cond in ("foreground", "contrast"):
            b_r = float(vm.query("arch==@a and seed==@s and method=='Base' and test==@cond").iloc[0]["rmse"])
            v_r = float(vm.query("arch==@a and seed==@s and method=='Vis-SC-Learned' and test==@cond").iloc[0]["rmse"])
            max_unseen = max(max_unseen, v_r)
            ok = ok and (v_r <= 0.30) and (v_r <= 0.50 * b_r)
        for cond in ("disk", "background", "position"):
            v_r = float(vm.query("arch==@a and seed==@s and method=='Vis-SC-Learned' and test==@cond").iloc[0]["rmse"])
            max_seen = max(max_seen, v_r)
            ok = ok and (v_r <= 0.30)
        h4b[(a, s)] = bool(ok)
        by_seed[(a, s)]["H4b"] = bool(ok)
        details.append(dict(gate="H4b", arch=a, seed=s, val1=max_unseen, val2=max_seen, ref=0.30, passed=bool(ok)))
    h4b_c, h4b_v, h4b_ok = arch3(h4b)
    gates.append(dict(gate="H4b", name="严格未见视觉条件外推 (fg&contrast<=0.30 & 降>=50%, 兼顾disk/bg/pos)",
                      cnn_pass=sum(h4b[("cnn", s)] for s in SEEDS), vit_pass=sum(h4b[("vit", s)] for s in SEEDS),
                      total_pass=sum(h4b.values()), total=6, rule="3/3 in cnn or vit",
                      result="PASS" if h4b_ok else ("PARTIAL" if sum(h4b.values()) > 0 else "FAIL")))

    # --- H5: Information integrity & invariance coexistence (Vis-SC-Marg) ---
    h5 = {}
    ret_attrs = ["x", "y", "fg", "bg"]
    for a, s in product(ARCH, SEEDS):
        ps = vp.query("arch==@a and seed==@s and method=='Vis-SC-Marg' and space=='z' and probe=='tanh32' and attribute in @ret_attrs")
        min_r2 = float(ps["r2"].min())
        # Check drift reduction >= 50% vs Base on 4 conditions AND mean RMSE not worse than Vis-SC-Learned by >0.05
        dr_ok = True
        for cond in VIS_4:
            db = float(vd.query("arch==@a and seed==@s and method=='Base' and condition==@cond").iloc[0]["coord_drift_px"])
            dm = float(vd.query("arch==@a and seed==@s and method=='Vis-SC-Marg' and condition==@cond").iloc[0]["coord_drift_px"])
            dr_ok = dr_ok and (dm <= 0.50 * db)
        m_marg = float(vm.query("arch==@a and seed==@s and method=='Vis-SC-Marg' and test in @VIS_4")["rmse"].mean())
        m_sc = float(vm.query("arch==@a and seed==@s and method=='Vis-SC-Learned' and test in @VIS_4")["rmse"].mean())
        ok = bool(len(ps) == 4 and min_r2 >= 0.85 and dr_ok and (m_marg <= m_sc + 0.05))
        h5[(a, s)] = ok
        by_seed[(a, s)]["H5"] = ok
        details.append(dict(gate="H5", arch=a, seed=s, val1=min_r2, val2=m_marg - m_sc, ref=0.85, passed=ok))
    h5_c, h5_v, h5_ok = arch3(h5)
    gates.append(dict(gate="H5", name="视觉信息完整性与不变性共存 (Vis-SC-Marg R2>=0.85 & 漂移降>=50%)",
                      cnn_pass=sum(h5[("cnn", s)] for s in SEEDS), vit_pass=sum(h5[("vit", s)] for s in SEEDS),
                      total_pass=sum(h5.values()), total=6, rule="3/3 in cnn or vit",
                      result="PASS" if h5_ok else ("PARTIAL" if sum(h5.values()) > 0 else "FAIL")))

    # --- H6: Co-evolution (Alt-CoEvo r3 vs Init r0 and FixedLaw-1R r3) ---
    h6 = {}
    for a, s in product(ARCH, SEEDS):
        ei0 = float(co.query("arch==@a and seed==@s and arm=='Init_r0' and round==0 and mode=='law_EI' and test=='gap'").iloc[0]["rmse"])
        ei3 = float(co.query("arch==@a and seed==@s and arm=='Alt-CoEvo' and round==3 and mode=='law_EI' and test=='gap'").iloc[0]["rmse"])
        eif = float(co.query("arch==@a and seed==@s and arm=='FixedLaw-1R' and round==3 and mode=='law_EI' and test=='gap'").iloc[0]["rmse"])
        fw0 = float(co.query("arch==@a and seed==@s and arm=='Init_r0' and round==0 and mode=='pure_forward' and test=='gap_left'").iloc[0]["rmse"])
        fw3 = float(co.query("arch==@a and seed==@s and arm=='Alt-CoEvo' and round==3 and mode=='pure_forward' and test=='gap_left'").iloc[0]["rmse"])
        ok = bool(ei3 <= 0.80 * ei0 and ei3 < eif and fw3 < fw0)
        h6[(a, s)] = ok
        by_seed[(a, s)]["H6"] = ok
        details.append(dict(gate="H6", arch=a, seed=s, val1=ei3, val2=fw3, ref=ei0, passed=ok))
    h6_c, h6_v, h6_ok = arch3(h6)
    gates.append(dict(gate="H6", name="表征与规律双向协同演化 (Alt-CoEvo规律降>=20%且前向改善)",
                      cnn_pass=sum(h6[("cnn", s)] for s in SEEDS), vit_pass=sum(h6[("vit", s)] for s in SEEDS),
                      total_pass=sum(h6.values()), total=6, rule="3/3 in cnn or vit",
                      result="PASS" if h6_ok else ("PARTIAL" if sum(h6.values()) > 0 else "FAIL")))

    any_collapse = bool(gr["collapse"].any() or vr["collapse"].any())
    same_arch_pass = (h3_cnn and (h4a_c or h4b_c)) or (h3_vit and (h4a_v or h4b_v))
    if h1_ok and h2_ok and same_arch_pass and not any_collapse:
        stage_result = "PASS"
    elif h1_ok and h2_ok and h3a_ok:
        stage_result = "PARTIAL"
    else:
        stage_result = "FAIL"

    recommend_b2 = bool(
        ((h3_cnn and h4a_c and h4b_c and h5_c) or (h3_vit and h4a_v and h4b_v and h5_v)) and not any_collapse
    )

    verdict = dict(
        stage="RSL v0.2 Stage B1.6",
        result=stage_result,
        recommend_stage_B2=recommend_b2,
        any_collapse=any_collapse,
        arch_summary=dict(
            cnn=dict(H3=h3_cnn, H4a=h4a_c, H4b=h4b_c, H5=h5_c, H6=h6_c),
            vit=dict(H3=h3_vit, H4a=h4a_v, H4b=h4b_v, H5=h5_v, H6=h6_v),
        ),
        hypotheses=dict(H1=h1_ok, H2=h2_ok, H3a=h3a_ok, H3b=h3b_ok, H3c=h3c_ok, H3=h3_ok, H4a=h4a_ok, H4b=h4b_ok, H5=h5_ok, H6=h6_ok),
    )

    save_csv(B16_RES / "gates.csv", gates)
    save_csv(B16_RES / "gate_detail.csv", details)
    save_csv(B16_RES / "by_seed.csv", list(by_seed.values()))
    save_json(B16_RES / "verdict.json", verdict)

    print("=== STAGE B1.6 GATES ===")
    print(pd.DataFrame(gates)[["gate", "cnn_pass", "vit_pass", "total_pass", "total", "result"]].to_string(index=False))
    print("\n=== VERDICT ===")
    print(verdict)


if __name__ == "__main__":
    main()
