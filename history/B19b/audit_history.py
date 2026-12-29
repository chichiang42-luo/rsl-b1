"""Phase 0. Recompute historical contrasts from seed-level CSVs; no training or historical imports."""
import os, hashlib, json, itertools, re
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent / "audit"
OUT.mkdir(exist_ok=True)
ROOT = OUT.parent.parent
H = ROOT / "B19"
R = H / "results"
def read(key): return pd.read_csv(R / (key + ".csv"), float_precision="round_trip")
def save(df, name): df.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig", lineterminator="\n")
def dump(file, obj): (OUT / file).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x:x.item())+"\n", encoding="utf8")
def write(file, txt): (OUT / file).write_text(txt.strip()+"\n",encoding="utf8")
def nmeta(p): return len(np.load(ROOT / p, mmap_mode="r"))
def mtext(df, headers):
    return "| " + " | ".join(headers) + " |\n|"+"---|"*len(headers)+"\n" + "\n".join("| "+" | ".join(map(str, r))+" |" for r in df)

ops, ax, mc, co, native, ood, rc, ad, md, rec, old = map(read, (
    "operation_compatibility","op_algebraic_axioms","minimal_mechanism","coevolution","native_stability",
    "ood_generalization","readout_causal","adaptive_readout","multidimensional","recursive_improvement","paired_stats"))
assert not old.duplicated(["group","comparison","arch","test","metric"]).any()
g = "gap_right"
A,M = "add_transfer_rmse","mul_transfer_rmse"
op0,op1,op2,op3,op3c,op5 = "Op0_Naive","Op1_OracleConj_HumanPrior","Op2_UnlabSplineConj","Op3_UnlabOriginOp","Op3_UnlabOriginPowerOp","Op5_WrongOp_Swap"
ar = ["cnn","vit"]
aff = ops[ops.coord=="H1_RawAffine"]
real = aff[aff.test==g]
synthetic = ops[(ops.part=="Part2_8Coords") & (ops.test==g)].copy()
synthetic["balanced"] = (synthetic[A]+synthetic[M])/2
assert len(synthetic)==8*4*5 and synthetic.coord.nunique()==8
joint, sym, alone, fix, init = "CoEvo_Joint_2Ray","CoEvo_EquivSym_2Ray","NoEncoder_IndepLaw_CM","FixLaw_UpdateEnc_CM","Init_r0"
law,sysm,enc,prob="law_indep_holdout_mse","sys_partial_hold_mse","enc_pf_hold_mse","enc_probe_geom_rmse"
three, tanh, l1, l2, l4, l6, h5, cm = ("B17_3Loss_MatchedH1","B17_3Loss_H5Tanh","L1_DirectStruct_H1","L2_SC_Answer_H1",
    "L4_RelCompat_H1","L6_LogNative_HybridSC","L1_DirectStruct_H5Tanh","L1_DirectStruct_H1_CM")
assert not ops.duplicated(["part","coord","seed","arch","op_method","test"]).any()
assert not ax.duplicated(["part","coord","seed","arch","op_method"]).any()
raw, pairs = [], []
def compare(family,df,key,left,right,metric,arch="cnn",test=g,coord="",original=None):
    def get(name):
        s=df[df[key]==name].set_index("seed",verify_integrity=True)[metric].sort_index()
        assert len(s)>=2 and np.isfinite(s).all(),(family,metric,name)
        return s
    x,y = get(left),get(right)
    if left in (l4,cm,"L3_SC_CurvWeight_H1") and not x.index.equals(y.index):
        # B19 prespecified 3-seed sensitivity arm. Use all available matched replicates.
        assert set(x.index).issubset(y.index)
        y=y.loc[x.index]
    assert x.index.equals(y.index),(family,metric,left,right)
    d=(x-y).values
    n=len(x)
    desc=dict(group=family,comparison=original if original else left+"_vs_"+right,metric=metric,arch=arch,
              test=test,coord=coord,treatment=left,reference=right,original_family=original is not None)
    q=stats.t.ppf(.975,n-1)/np.sqrt(n)
    err=q*d.std(ddof=1)
    avg=d.mean()
    t_p=2*stats.t.sf(abs(avg)/(d.std(ddof=1)/np.sqrt(n)),n-1) if d.std(ddof=1)>1e-12 else 1.
    wp=stats.wilcoxon(d).pvalue if (d!=0).all() else np.nan
    flips=np.array(list(itertools.product((-1,1),repeat=n)))
    exact=(abs((flips*d).mean(axis=1))>=abs(avg)-1e-14).mean()
    raw.append(dict(**desc,n_seeds=n,mean=x.mean(),ref_mean=y.mean(),std=x.std(),
        single_ci95_lo=x.mean()-q*x.std(),single_ci95_hi=x.mean()+q*x.std(),paired_diff=avg,
        paired_ci95_lo=avg-err,paired_ci95_hi=avg+err,paired_t_p=t_p,wilcoxon_nozero_p=wp,
        sign_flip_exact_p=exact,wins=int((x<y).sum()),rel_improvement=-avg/max(abs(y.mean()),1e-12)))
    for i in x.index: pairs.append(dict(**desc,seed=i,value=x[i],ref_value=y[i],delta=x[i]-y[i]))
# The old test list supplies contrast identities only. Recompute every mean, effect, CI, p and multiplicity from its underlying arm records.
for r in old.itertuples():
    fam,cmp,arch,metric,test=r.group,r.comparison,r.arch,r.metric,r.test
    k="tag"
    coord=""
    if fam=="H2_OpCompat":
        df,k,coord=real,"op_method","H1_RawAffine"
        a,b=cmp[3:].split("_vs_")[0],op0
    elif fam=="H3_FairReadout":
        df,k=rc[(rc.test==test)&(rc.regime=="Regime2_LinearFrozen_B17Quot")],"head"
        a,b=[dict(H1="H1_RawAffine",H5RetrainedTanh="H5_RetrainedTanh",H0HistCkpt="H0_HistCkpt_B17")[v] for v in cmp.split("_vs_")]
    elif fam=="H3_AdaptReadout":
        reg,b=cmp.split("_Unlab1SE_vs_")
        df,k=ad[(ad.test==test)&(ad.regime==reg)],"selector"
        a="Unlabeled_ValSelect_1SE"
    elif fam=="H4_NativeStab":
        df=native[native.test==test]
        a,b="H0_NativeLog_Stabilized","H0_NativeLog_Unstab"
    elif fam=="H4_CoordCond":
        df=native[native.test==test]
        a=cmp.split("_vs_")[0].replace("DataDriven","DataDrivenUnlab")
        b="Coord_"+cmp.split("_")[1]+"_NaiveInit"
    elif fam=="H5_MinimalMech":
        df=mc[mc.test==test]
        a,b={"L1_H1_vs_B17_3Loss_MatchedH1":(l1,three),"L2_H1_vs_B17_3Loss_MatchedH1":(l2,three),
            "L6_LogNativeSC_vs_B17_3Loss_MatchedH1":(l6,three),"L6_LogNativeSC_vs_B17_3Loss_H5Tanh":(l6,tanh),
            "HeadEffect_L1_H1_vs_L1_H5Tanh":(l1,h5),"HeadEffect_3Loss_H1_vs_3Loss_H5Tanh":(three,tanh),
            "LossEffect_UnderH5_L1_vs_3Loss":(h5,tanh)}[cmp]
    elif fam=="H7_MultiDim":
        df,k=md,"method"
        a,b=("EqC4_MatrixExp_8Ray","MatrixExp_SPD_8Ray") if cmp.startswith("EqC4") else ("RectSep_B19Fixed_8Ray","RectSep_B18Buggy_4Ray")
    elif fam=="H8_CoEvo":
        df,k=co,"arm"
        a,b=("CoEvo_Joint_8Ray","DirectMath_NoEnc_8Ray_CM") if cmp.startswith("FullObs") else (cmp.split("_vs_")[0],alone if metric==law else fix)
    elif fam=="H9_Recursive":
        df,k=rec[rec["round"]==5],"arm"
        a,b="R6_RecursiveValGuided",cmp.split("_vs_")[1].rsplit("_",1)[0]
    else: raise ValueError(fam)
    if "arch" in df: df=df[df.arch==arch]
    compare(fam,df,k,a,b,metric,arch,test,coord,cmp)
for c,df in synthetic.groupby("coord"):
    for m in [A,M,"balanced"]:
        for op in (op2,op3c):
            compare("Audit_coords_balanced16" if m=="balanced" else "Audit_coords_endpoints32",df,"op_method",op,op0,m,"analytic_noisy005",g,c)
for arch in ar:
    for ts,df in aff[aff.arch==arch].groupby("test"):
        if ts==g: continue
        for op in [op2,op3,op5]:
            for m in (A,M): compare("Audit_visual_"+ts,df,"op_method",op,op0,m,arch,ts,"H1_RawAffine")
    aa=ax[(ax.coord=="H1_RawAffine")&(ax.arch==arch)]
    for op in (op2,op3,op5):
        for m in ("unseen_composite_rmse","mul_multistep_L8_rmse"):
            compare("Audit_composition",aa,"op_method",op,op0,m,arch)
        compare("Audit_composition",real[real.arch==arch],"op_method",op,op0,"comp_l4_rmse",arch)
    for arm in [l2,l4,cm]:
        for m in (A,M):
            compare("Audit_objectives",mc[(mc.test==g)&(mc.arch==arch)],"tag",arm,l1,m,arch)
for arm in (joint,sym):
    for m,reference in [(sysm,alone),(prob,fix),(prob,init),(law,init)]:
        compare("Audit_cooperation",co,"arm",arm,reference,m,"cnn","shape_mix_test")
compare("Audit_bridge",md,"method","DualObj_Unlab_TwoPeakLaw","DualObj_Supervised_1024GT","rmse_2d","cnn","two_obj")
def holm(p):
    p=np.asarray(p)
    idx=np.argsort(p)
    adj=np.empty(len(p))
    adj[idx]=np.minimum(1.,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return adj
res=pd.DataFrame(raw)
res["family_n"]=res.groupby("group").metric.transform("size")
res["holm_adj_p"]=res.groupby("group").paired_t_p.transform(holm)
res["holm_using_p6"]=res.groupby("group").paired_t_p.transform(lambda x:holm(np.round(x,6)))
res["holm_better"]=(res.paired_diff<0)&(res.holm_adj_p<.05)
res["source_holdout"]=res.test
res.loc[res.metric==law,"source_holdout"]="8even_to_8odd"
res.loc[res.metric.isin([sysm,enc]),"source_holdout"]="2_to_14"
legacy=res[res.original_family].reset_index(drop=True)
assert len(legacy)==len(old)
for col,tol in [("n_seeds",0),("wins",0),("mean",5.01e-6),("ref_mean",5.01e-6),("paired_diff",5.01e-6),
                ("paired_ci95_lo",5.01e-6),("paired_ci95_hi",5.01e-6),("paired_t_p",5.01e-7),("holm_using_p6",5.01e-7)]:
    err=(legacy[col]-old["holm_adj_p" if col=="holm_using_p6" else col]).abs()
    if err.max()>tol: raise ArithmeticError((col,err.max(),legacy.iloc[err.idxmax()].to_dict(),old.iloc[err.idxmax()].to_dict()))
save(res,"recomputed_statistics")
save(pd.DataFrame(pairs),"paired_seed_values")
save(aff[aff.test==g].merge(ax,on=["part","coord","arch","seed","op_method"],validate="one_to_one"),"real_operation_seeds")
counts=[]
for c,sub in synthetic.groupby("coord"):
    summary=dict(coord=c)
    for op in (op0,op1,op2,op3c):
        rows=sub[sub.op_method==op]
        key=op[:3]
        summary.update({key+"_mul":rows[M].mean(),key+"_add":rows[A].mean(),key+"_illegal_max":rows[["illegal_add_rate","illegal_mul_rate"]].max().max()})
        if op in (op2,op3c):
            q=res[(res.coord==c)&(res.treatment==op)].set_index("metric")
            for m,abbr in [(A,"add"),(M,"mul"),("balanced","balanced")]:
                summary[key+"_"+abbr+"_pH"]=q.at[m,"holm_adj_p"]
                summary[key+"_"+abbr+"_improved"]=q.at[m,"holm_better"]
            summary[key+"_both"]=q.loc[[A,M],"holm_better"].all()
    counts.append(summary)
cs=pd.DataFrame(counts)
save(cs,"coordinate_summary")
print(cs[["coord","Op0_mul","Op2_mul","Op3_mul","Op2_both","Op3_both","Op2_balanced_improved","Op3_balanced_improved"]])
print(res[(res.treatment.isin([op3,joint]))&(res.test.isin([g,"b19_indep_render_gap","shape_mix_test","14ray_holdout"]))][["group","arch","metric","mean","ref_mean","wins","holm_adj_p"]].to_string(index=False))

def one(df,col):
    values=df[col].unique()
    assert len(values)==1, (col,values)
    return values[0]
reg=json.loads((H/"registered.json").read_text(encoding="utf8"))
proto=(H/"protocol.md").read_text(encoding="utf8")
files=[]
for rel,digest in reg["files_sha256"].items():
    actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    files.append(dict(path=rel,at_registration=digest,now=actual,matches=actual==digest))
save(pd.DataFrame(files),"seal_comparison")
changes=[r["path"] for r in files if not r["matches"]]
assert hashlib.sha256((H/"protocol.md").read_bytes()).hexdigest()==reg["protocol_sha256"]
locked=reg["locked_hyperparams"]
old_dec=json.loads((R/"recommendation.json").read_text(encoding="utf8"))
orig=old_dec["verdicts"]
hs=read("hypotheses_summary")
assert orig==dict(zip(hs.hypothesis,hs.verdict))
def metric_row(family,method,metric,arch,ref=None):
    rows=res[(res.group==family)&(res.treatment==method)&(res.metric==metric)&(res.arch==arch)]
    if ref: rows=rows[rows.reference==ref]
    assert len(rows)==1,(family,method,metric,arch,ref)
    return rows.iloc[0]
def result(f,m,a): return metric_row(f,m,M,a)
def type_count(suffix): return int(cs[["Op2_"+suffix,"Op3_"+suffix]].any(axis=1).sum())
nc=cs.coord.nunique()
num_both=type_count("both")
num_balanced=type_count("balanced_improved")
num_mul=type_count("mul_improved")
op1max=synthetic[synthetic.op_method==op1][[A,M]].max().max()
ill=synthetic[synthetic.op_method.isin([op2,op3c])][["illegal_add_rate","illegal_mul_rate"]].max().max()
part2ax=ax[ax.part=="Part2_8Coords"]
axcols=[col for col in ax if "_err_" in col]
ax_n=part2ax.seed.nunique()
axmax=part2ax[axcols].max().max()
h2f="H2_OpCompat"
alt_rows=[]
for arch,op in itertools.product(ar,[op2,op3]):
    mult=result(h2f,op,arch)
    add=metric_row(h2f,op,A,arch)
    ind=result("Audit_visual_b19_indep_render_gap",op,arch)
    sub=real[(real.op_method==op)&(real.arch==arch)]
    partial=(mult.rel_improvement>=.20 and mult.wins>=4)
    stronger=(mult.rel_improvement>=.50 and mult["mean"]<=(.30 if arch=="cnn" else .45))
    alt_rows.append(dict(arch=arch,method=op,add=add["mean"],mul=mult["mean"],rel=mult.rel_improvement,
        wins=mult.wins,p=mult.paired_t_p,pH=mult.holm_adj_p,pH_legacy=mult.holm_using_p6,
        renderer_mul=ind["mean"],renderer_ref=ind.ref_mean,renderer_wins=ind.wins,renderer_pH=ind.holm_adj_p,
        meets_partial=partial,meets_note=stronger,meets_literal=partial and stronger and add["mean"]<=.30
        and sub.gt_select_labels.max()==0 and sub[["illegal_add_rate","illegal_mul_rate"]].max().max()<.01))
alt=pd.DataFrame(alt_rows)
save(alt,"visual_gate_components")
visual_full=alt.groupby("arch").meets_literal.any().all()
visual_part=alt.groupby("arch").meets_partial.any().all()
# Axiom logs lack a registered numerical tolerance. Do not grant extra passes via assumed tolerance.
coord_ok=op1max<=.12 and num_both>=6 and ill<.01 and axmax==0
new_h2="PASS" if visual_full and coord_ok else ("PARTIAL" if visual_part else "FAIL")
updated={**orig,"H2":new_h2}
def gate(v):
    p0=[v[f"H{i}"] for i in range(1,6)]
    if all(v["H"+str(i)]=="PASS" for i in range(1,7)) and all(v["H"+str(i)] in ["PARTIAL","PASS"] for i in [7,8]):
        return "RECOMMEND_STAGE_B2"
    if p0.count("PASS")>=4 and "FAIL" not in p0: return "CONDITIONAL_B2_WITH_BOUNDARIES"
    if "FAIL" in p0[1:] or p0.count("PASS")<3: return "HOLD_STAGE_B1_FURTHER_WORK"
    return "UNSPECIFIED_IN_HISTORICAL_PROTOCOL"
assert gate(orig)==old_dec["decision"]
hs["audit_verdict"]=hs.hypothesis.map(updated)
hs["scope"]=np.where(hs.hypothesis=="H2","readjudicated","original_preserved")
save(hs,"historical_verdicts")
dump("audit_summary.json",dict(original=orig,after_H2_audit=updated,original_gate=gate(orig),gate_after_H2_audit=gate(updated),
      matched_historical_contrasts=len(old),additional_audit_contrasts=len(res)-len(old),orig_coords=json.loads((R/"analysis_facts.json").read_text(encoding="utf8"))["h2"]["n_coords_beating_op0"],
      coords_both_adjusted=num_both,coords_mean_adjusted=num_balanced,coords_mul_adjusted=num_mul,registered_file_diffs=changes,independent_retraining=False))
# Budget ledger: counts are numbers of images with any labels in the corresponding role, not summed scalar observations.
ledger=[]
def budget(stage,method,source,tr=0,val=0,sel=0,screen=0,cal=0,probe=0,test="",note="",relation=0,synthetic=0):
    ledger.append(dict(stage=stage,method=method,train_gt_images=tr,val_gt_images=val,
        model_select_gt_images=sel,law_or_operator_select_gt_images=screen,calibration_gt_images=cal,
        diagnostic_probe_gt_images=probe,validation_gt_derived_relation_support=relation,
        synthetic_train_input_gt_images=synthetic,test_gt_support=test,source=source,detail=note))
ng=nmeta("B16/data/gap_right_meta.npy")
def bn(name): return nmeta("B19/data/b19_"+name+"_meta.npy")
cal1=one(aff,"n_calib_gt_labels")
tests={t:ng if t==g else bn(t[4:]) for t in sorted(aff.test.unique())}
tests_str=" / ".join(f"{t}={n}" for t,n in tests.items())
b18src=(ROOT/"B18/exp_supervision.py").read_text(encoding="utf8")
n18=int(re.search(r"evaluate_predictions_3tier\(a_tr, tr_r\[:(\d+)\]",b18src).group(1))
lbl=pd.read_csv(ROOT/"B18/results/label_efficiency.csv")
for (pct,labels),df in lbl.groupby(["label_pct","gt_labels_train"]):
    budget("B18",f"label_efficiency {pct}% "+",".join(sorted(df.method.unique())),"B18/exp_supervision.py L325, B18/results/label_efficiency.csv",
        tr=labels,cal=n18,test="B18/results/label_efficiency.csv:test",note="校准与训练可能重合，未按不相交相加。raw_uncal_transfer_rmse 不需额外校准。")
for (coord,op,selection),df in ops[ops.part=="Part1_RealB18Visual"].groupby(["coord","op_method","gt_select_labels"]):
    budget("B19",f"{coord} {op}","B19/exp_op_compat.py L389–545, B18/exp_native_and_minimal.py",
        val=selection,screen=selection,cal=one(df,"n_calib_gt_labels"),test=tests_str,
        note="B18 Quot L1 冻结。Op6 在同一批验证图上拟合临时标定并选运算，未重复计入最终物理尺度标定。")
for op,df in synthetic.groupby("op_method"):
    budget("B19",f"Part2_8Coords {op}","B19/exp_op_compat.py L554–676",cal=one(df,"n_calib_gt_labels"),synthetic=cal1,
        test=f"{g}={ng} / extrap_hi={bn('extrap_hi')}",note="带噪真值构造数学坐标，含测试坐标；伪坐标生成与尺度校准使用相同训练真值。")
for (regime,sel),df in ad.groupby(["regime","gt_select_labels"]):
    budget("B19",f"readout {regime}, GT={sel}","B19/exp_adaptive_readout.py L269–426",val=sel,sel=sel,cal=one(df,"n_calib_gt_labels"),
        test="、".join(f"{k}={tests[k]}" for k in df.test.unique()),note="本次读出拟合，含冻结特征；主候选用验证图奇数滞后选型，少标注分支用验证真值。")
for (pool,gt,cal),df in ood.groupby(["pool_mode","gt_train_labels","n_calib_gt_labels"]):
    test=" / ".join(f"{k}="+str(ng if k==g else (nmeta("B14/data/fresh_meta.npy") if k=="fresh" else bn(k[4:]))) for k in sorted(df.test.unique()))
    budget("B19",pool+" "+",".join(sorted(df.tag.unique())),"B19/exp_native_stability.py L118–132, L382–390, L488",tr=gt,cal=cal,test=test,
           note="双缺口组按真值构造隔离支持，校准标签只取排除缺口的训练子集。")
mix_n=nmeta("B14/data/mixtrain_meta.npy")
budget("B19","encoder_probe C4","B19/exp_native_stability.py L447–484, B15/common.py L278",probe=mix_n,test=nmeta("B14/data/mixed_meta.npy"),
       note="多个属性共用样本，探针训练未计作编码器训练。")
for (selector,sampling,B,oracle),df in read("structure_selection").groupby(["selector","sampling_strategy","gt_val_labels","attr_used_in_sampling"],dropna=False):
    budget("B19",f"D {selector} {sampling} B={B}","B19/exp_structure_competition.py nested_sample_indices, reg_ood",val=384 if oracle else B,
        screen=B,probe=512,test="Circles=256 / others=384",note="UniformAttr 为抽样读取全部候选的第一属性。" if oracle else "按域、按种子；OOD Ridge 仅用于诊断。")
for name,cal,test in [("ellipse",1024,384),("rectangle",1024,384),("mixed",512,bn("shape_mix_test"))]:
    budget("B19","E "+name,"B19/exp_multidim.py, B17/dir_e.py eval_spd_Q",cal=cal,test=test,note="神经组长短轴标尺，解析矩基线不需训练标签。")
for name in md[md.task=="E5_DualObject_UnseenDist"].method.unique():
    budget("B19",name,"B19/exp_multidim.py L541–608",tr=bn("two_obj_train") if "Supervised" in name else 0,
           cal=512 if name.startswith("DualObj") else 0,test=bn("two_obj_test"),
           note="神经组同批标定平均半径与距离，监督距离评分直接使用原值。训练计可用上限。")
for name,df in co.groupby("arm"):
    n=512 if df.enc_probe_geom_rmse.notna().any() else 0
    budget("B19","F "+name,"B19/exp_coevolution.py L288–333",cal=n,probe=n,test=bn("shape_mix_test"),
           note="相同训练样本两轴真值分别用于几何标尺和诊断探针，结构 MSE 不使用真值几何。")
for arm in sorted(rec.arm.unique()):
    relation=5*76 if arm=="R6_FreshFoldVal" else (bn("dev_val") if arm.startswith(("R6","R4")) else 0)
    budget("B19","G "+arm,"B19/exp_recursive.py eval_system_state, make_sub_val, B19/data_b19.py trials",val=bn("dev_val"),
        relation=relation,cal=1024,probe=1024,test=f"{g}={ng} / render={bn('indep_render_gap')} / high={bn('extrap_hi')}",
        note="验证数包括共同起点诊断；数值标签未直接用于选型，关系验证依赖真值生成的四元组。规律 EI 标定取前512，探针和运算标定共用前1024。")
save(pd.DataFrame(ledger),"label_and_calibration_ledger")

# Evidence views. Tables are assembled from seed records after matching, without float literals from reports.
p1=real.merge(ax,on=["part","coord","arch","seed","op_method"],validate="one_to_one")
p1["axiom_max"]=p1[axcols].max(axis=1)
p1["illegal_max"]=p1[["illegal_add_rate","illegal_mul_rate"]].max(axis=1)
summ=p1.groupby(["arch","op_method"]).agg({**{k:"mean" for k in (A,M,"comp_l4_rmse","unseen_composite_rmse","mul_multistep_L8_rmse")},"axiom_max":"max","illegal_max":"max"})
save(summ.reset_index(),"real_operation_summary")
tab1=mtext([(a,o.split("_")[0],*[f"{x:.5f}" for x in summ.loc[(a,o)]]) for a,o in summ.index],
           ["骨干","算子","加","乘","加法 L4","未见复合","乘法 L8","公理最大残差","非法率上界"])
tab2=mtext([(x.arch,x.method[:3],f"{x.rel:.1%}",x.wins,f"{x.p:.7f}",f"{x.pH:.7f}",f"{x.pH_legacy:.6f}",f"{x.renderer_ref:.4f} → {x.renderer_mul:.4f}",x.renderer_wins,f"{x.renderer_pH:.5g}") for x in alt.itertuples()],
           ["骨干","算子","乘法改善","胜出数","原始 p","Holm","旧精度 Holm","独立渲染乘法","胜出数","渲染 Holm"])
tab3=mtext([(x.coord,*[f"{a:.4f}" for a in [x.Op0_add,x.Op0_mul,x.Op2_add,x.Op2_mul,x.Op3_add,x.Op3_mul]],
             "、".join([k for k in ["Op2","Op3"] if getattr(x,k+"_both")]) or "无") for x in cs.itertuples()],
           ["坐标","原始加","原始乘","Op2 加","Op2 乘","Op3 加","Op3 乘","双项均改善"])
idrow=cs.set_index("coord").loc["identity"]
sub=mc[mc.test==g]
tab4=mtext([(a,t,len(s),one(s,"steps"),f"{s[A].mean():.5f}",f"{s[M].mean():.5f}",one(s,"extra_head_params"),f"{s.gflops_proxy.mean():.1f}",f"{s.train_wall_s.mean():.2f}") for (a,t),s in sub.groupby(["arch","tag"])],
           ["骨干","机制","n","步","加","乘","额外头参数","GFLOPs 估计","训练秒"])
tb=[]
for a in ar:
    for f,m,b in [("H5_MinimalMech",three,tanh),("H5_MinimalMech",l1,h5),("H5_MinimalMech",l1,three),("H5_MinimalMech",l2,three),
                  ("Audit_objectives",l4,l1),("Audit_objectives",cm,l1),("H3_FairReadout","H1_RawAffine","H5_RetrainedTanh")]:
        r=metric_row(f,m,A,a,b)
        tb.append([a,m+" 对 "+b,f"{r['mean']:.5f}",f"{r.ref_mean:.5f}",f"{r.paired_diff:.5f} [{r.paired_ci95_lo:.5f}, {r.paired_ci95_hi:.5f}]",f"{r.wins}/{r.n_seeds}",f"{r.holm_adj_p:.5g}"])
tab5=mtext(tb,["骨干","加法配对","候选","参考","差和 95% CI","胜","Holm"])
tb=[]
for m in [joint,sym]:
    for f,k,b in [("Audit_cooperation",sysm,alone),("H8_CoEvo",law,alone),("H8_CoEvo",enc,fix),("H8_CoEvo","enc_pf_geom_rmse",fix),("Audit_cooperation",prob,fix)]:
        r=metric_row(f,m,k,"cnn",b)
        tb.append([m,k,f"{r['mean']:.7f}",f"{r.ref_mean:.7f}",f"{r.paired_diff:.7f} [{r.paired_ci95_lo:.7f}, {r.paired_ci95_hi:.7f}]",f"{r.wins}/{r.n_seeds}",f"{r.holm_adj_p:.5g}"])
tab6=mtext(tb,["联合组","观测","联合","独立","差和 95% CI","胜","Holm"])
mg=ood[ood.test=="b19_multigap_test"]
hist_ood=ood[ood.tag.isin([l1,three,l2,l6,"MultiGap_L1_H1","MultiGap_L6_LogNative_SC"])].groupby(["arch","tag","test"]).agg({A:"mean",M:"mean","seed":"size","collapse":"sum"}).reset_index()
save(hist_ood.rename(columns={"seed":"n_seeds"}),"historical_ood")
tab7=mtext([(a,t,*(f"{s[s.test==v][A].mean():.4f} / {s[s.test==v][M].mean():.4f}" for v in (basis,"b19_extrap_lo","b19_extrap_hi"))) for (a,t),s in hist_ood.groupby(["arch","tag"]) for basis in ["b19_multigap_test" if t.startswith("MultiGap") else g]],["骨干","方法","缺口 加 / 乘","下外推","上外推"])
gate_table=mtext([(x.hypothesis,x.name,x.verdict,x.audit_verdict) for x in hs.itertuples()],["假设","主题","原始","仅纠偏 H2 后"])
code=(H/"analysis.py").read_text(encoding="utf8")
assert 'or cname == "identity"' in code
history=json.loads((R/"analysis_facts.json").read_text(encoding="utf8"))
old_n=history["h2"]["n_coords_beating_op0"]
raw10=(cs[["Op2_add","Op3_add"]].to_numpy()+cs[["Op2_mul","Op3_mul"]].to_numpy()).min(axis=1)<.9*(cs.Op0_add+cs.Op0_mul)
assert int((raw10|(cs.coord=="identity")).sum())==old_n
assert (sub.gt_train_labels==0).all()
assert np.array_equal(sorted(real.seed.unique()),reg["locked_hyperparams"]["b18_frozen_seeds5"])
assert np.array_equal(sorted(synthetic.seed.unique()),reg["locked_hyperparams"]["formal_fresh_seeds5"])
keys=["pool_mode","arch","seed","head","coord","init_mode","mech","stabilized","steps"]
dedup=ood.groupby(keys).collapse.any()
weight_count=len(list((H/"weights").glob("*.pt")))
sel=read("structure_selection")
sel=sel[sel.selector=="Unlab_8Ray_CV1SE_Pruned"]
stab=native[(native.test==g)&(native.tag=="H0_NativeLog_Stabilized")]
ust=native[(native.test==g)&(native.tag=="H0_NativeLog_Unstab")]
failures=md[md.method=="RectSep_B19Fixed_8Ray"]
r7=res[(res.group=="H9_Recursive")&(res.reference=="R7_ComputeMatchedIndep")]
c3=result(h2f,op3,"cnn")
v3=result(h2f,op3,"vit")
sl=metric_row("Audit_cooperation",joint,sysm,"cnn")
lw=metric_row("H8_CoEvo",joint,law,"cnn")
rp=metric_row("Audit_cooperation",joint,prob,"cnn",fix)
bridge=metric_row("Audit_bridge","DualObj_Unlab_TwoPeakLaw","rmse_2d","cnn")
wrong_max=summ.xs(op5,level="op_method").axiom_max.max()
old_audit=history["b18_audit"]
claims=[]
def claim(h,statement,status,support,src):
    assert status in ("VERIFIED","PARTIALLY_SUPPORTED","CORRECTED","REFUTED","UNVERIFIED")
    claims.append(dict(topic=h,claim=statement,status=status,evidence=support,source=src,scope="archived records / code, no retraining"))
claim("H1","B19 曾对 B18 进行复算","VERIFIED",f"历史复算表有 {len(pd.read_csv(H/'audit/recomputed_statistics.csv'))} 行。旧清单的全部溯源不在本裁决范围。","B19/audit/recomputed_statistics.csv")
claim("H2","真实坐标下 Op3 降低缺口乘法均值","VERIFIED",f"CNN {c3.ref_mean:.5f}→{c3['mean']:.5f}，ViT {v3.ref_mean:.5f}→{v3['mean']:.5f}。标定方式有差异。","operation_compatibility.csv")
claim("H2","CNN Op3 乘法经 Holm 后仍显著","VERIFIED" if c3.holm_better else "REFUTED",f"p={c3.paired_t_p:.8f}，Holm={c3.holm_adj_p:.8f}。","paired_stats.csv + operation_compatibility.csv")
claim("H2","八类坐标都获显著改善","CORRECTED",f"同算子双项 Holm 为 {num_both}/{nc}，均分为 {num_balanced}/{nc}。","coordinate_summary.csv")
claim("H2","预注册 H2 总判定","CORRECTED" if orig["H2"]!=new_h2 else "VERIFIED",f"{orig['H2']} → {new_h2}；两架构加法门槛合取={visual_full}。","B19/protocol.md §3 + visual_gate_components.csv")
claim("H2","已知逆变换下 Op1 在本缺口的数值相容性","VERIFIED" if op1max<=.12 else "REFUTED",f"跨种子、坐标和两运算最大 RMSE={op1max:.6f}。","operation_compatibility.csv Part2")
claim("H2","代数自洽充分保证客观语义","REFUTED",f"错置算子的记录公理残差最大值 {wrong_max:.5g}，L8 仍有物理误差。","op_algebraic_axioms.csv")
claim("H2","八类坐标所有种子均进行了完整原坐标公理检验","REFUTED",f"仅 {ax_n} 个种子，且使用变换后通用算子。","exp_op_compat.py L651–676")
claim("H3","跨域读出可自动稳定适应","PARTIALLY_SUPPORTED","有相对随机策略的优势；见 H3_AdaptReadout，未显示所有目标域按预期切换。","adaptive_readout.csv")
claim("H4","稳定化在历史样本消除了观察到的坍缩","VERIFIED" if stab.collapse.sum()==0 else "PARTIALLY_SUPPORTED",f"稳定组 {stab.collapse.sum()}/{len(stab)}，未稳定组 {ust.collapse.sum()}/{len(ust)}。","native_stability.csv")
claim("H5","读出与学习目标都能影响加法迁移","PARTIALLY_SUPPORTED","方向和跨种子证据依架构及损失变化，不能把两项同时变化归因给单个因素。","minimal_mechanism.csv + readout_causal.csv")
l4n=sub[sub.tag==l4].groupby("arch").seed.nunique().to_dict()
claim("H5","历史 L4 经两骨干各五种子证明最优","REFUTED" if min(l4n.values())<5 else "UNVERIFIED",f"每骨干样本量 {l4n}。缺乏跨架构、固定预算的优效证据。","minimal_mechanism.csv")
claim("H6","行为达标等价于恢复最小结构","REFUTED",f"行为 {sel.layer1_beh_curve_correct.mean():.1%}，最小 {sel.layer3_struct_minimal.mean():.1%}。","structure_selection.csv")
claim("H7","修复后矩形不再发散","REFUTED" if failures.diverged.any() else "VERIFIED",f"仍有 {failures.diverged.sum()}/{len(failures)} 发散。","multidimensional.csv")
claim("H7","双物体无标签方法证明优于普通监督","PARTIALLY_SUPPORTED",f"距离 {bridge['mean']:.5f} 对 {bridge.ref_mean:.5f}，标定和推理批统计限制因果解释。","exp_multidim.py L591–608")
claim("H8","编码器辅助系统的留出重建均值降低","VERIFIED",f"{sl.ref_mean:.7f}→{sl['mean']:.7f}，{sl.wins}/{sl.n_seeds}。","coevolution.csv")
claim("H8","协同组抽离规律超越独立训练","REFUTED" if lw.wins==0 else "PARTIALLY_SUPPORTED",f"{lw['mean']:.7f} 对 {lw.ref_mean:.7f}，{lw.wins}/{lw.n_seeds}。","coevolution.csv")
claim("H8","独立规律按十四条射线留出评估","CORRECTED","实际为偶数八条反演，奇数八条评价。","exp_coevolution.py L293–301")
claim("H9","已验证递归自我改进","REFUTED",f"R6 对 R7 在两任务的胜出数 {r7.wins.tolist()}。","recursive_improvement.csv")
claim("预算","B18 低预算物理 RMSE 只用训练额度内标签","CORRECTED",f"额外存在 {n18} 图像标定支撑。","B18/exp_supervision.py L325")
claim("归因","已孤立测出人工归一化和训练数据量的独立增益","UNVERIFIED","本组差值没有同时覆盖这些单因素对照。","exp_native_stability.py")
claim("门槛","正式 Stage B2 暂缓","VERIFIED",f"原门槛 {gate(orig)}，纠偏后 {gate(updated)}。","B19/protocol.md §4 + recommendation.json")
save(pd.DataFrame(claims),"historical_claims")

steps_actual=[int(one(mc[mc.tag==l1],"steps"))]+[int(one(mc[(mc.tag==cm)&(mc.arch==a)],"steps")) for a in ar]
steps_reg=[locked[key] for key in ["main_steps","cnn_cm_steps","vit_cm_steps"]]
opsrc=(H/"exp_op_compat.py").read_text(encoding="utf8")
fit_steps=[int(re.search(f"= fit_{fn}.*?steps=([0-9]+)",opsrc).group(1)) for fn in ("op2_unlabeled_spline","op3_origin_power")]
anchor=re.search(r"([\d.]+) \* q_raw\[:16\]",(H/"exp_native_stability.py").read_text(encoding="utf8")).group(1)
registered_rules=proto[proto.index("## 4. 进入 Stage B2"):].strip()
exp_s=lambda arm:co[co.arm==arm].wall_s.mean()
nn=one(mg,"n_calib_gt_labels")
write("B19_final_audit.md",f"""
# B1.9 最终证据审计

【实验事实】仅复核 B1.9 的存档数值和实现。H2 从 **{orig['H2']}** 纠正为 **{new_h2}**，原正式 B2 决策仍为 **{gate(updated)}**。原有判定表完整保留在 historical_verdicts.csv。此处假设编号均属于 B1.9。

## 证据范围

【实验事实】从 B19/results 的各方法逐种子 CSV 重建 {len(old)} 项原比较，旧 paired_stats.csv 仅提供比较标识和核对值。所有比较的种子数、胜数、两组均值、配对差与区间、配对 t 检验和旧精度 Holm 均通过原舍入精度校验。另有 {len(res)-len(old)} 项事后审计对照，按 Audit_ 前缀分族，未作为新预注册发现。明细见 recomputed_statistics.csv 和 paired_seed_values.csv。独立单位为训练或扰动种子，重复测试集与同一图像参与的多个关系不扩充样本量。历史 C 组 {len(ood)} 行按权重键归并为 {len(dedup)} 次训练，归档 {weight_count} 份权重。{int(ood.collapse.sum())} 行坍缩对应 {int(dedup.sum())} 个独立模型，全部保留。

【实验事实】误差表采用候选减参考，负差有利。双侧配对 t 检验、未经多重校正的单项 95% t 区间与组内 Holm 分开报告。holm_adj_p 使用完整精度，holm_using_p6 先将未校正 p 保留六位，复核历史实现。另报精确符号翻转 p 和无零差时的 Wilcoxon p。五个种子的两侧符号翻转最小 p 为 {2/2**len(real.seed.unique()):.4f}，不能将小样本参数显著性解读为稳健分布无关结论。

【未验证】未从原始图像重算每一个历史评分，未独立重训或复现历史实验。种子区间只描述给定测试集上的变动；不复核逐图像层级 bootstrap。预注册文件哈希对照见 seal_comparison.csv。封存后与原散列不同的文件有 {len(changes)} 个，逐项见勘误。

## 真实编码器与运算相容性

【实验事实】B1.8 冻结 Quot H1，种子 {sorted(map(int,real.seed.unique()))}。各项为逐种子均值，物理误差单位 px。公理列取记录的七项残差及所有种子的最大值，非法列为加、乘两种记录非法率的最大值。Op5 对调加乘。L4 为合法域内四次重复加法，L8 为小对数比下八次乘法，未见复合先加后乘。算子行共享底层编码器。

{tab1}

【实验事实】真实 H1 乘法相对 Op0。原 H2 族含 {c3.family_n} 个比较，独立渲染为事后新增对照。原始和校正 p 的差异直接影响对 CNN 的解释。

{tab2}

【实验事实】CNN Op3 乘法差为 {c3.paired_diff:.5f} px，95% CI [{c3.paired_ci95_lo:.5f}, {c3.paired_ci95_hi:.5f}]，Holm 校正后{"达到" if c3.holm_better else "未达到"}显著水平。ViT 对应差为 {v3.paired_diff:.5f} px，95% CI [{v3.paired_ci95_lo:.5f}, {v3.paired_ci95_hi:.5f}]，Holm 校正后{"达到" if v3.holm_better else "未达到"}显著水平。CNN 的单步收益未一致延续到 L8 和未见复合。独立渲染、上外推与双缺口另见统计表。Part1 用旧编码器，双缺口含其已见尺度，不视作严格新双缺口。

【数学证明】对正实数，有 c+b−a 与 c·b/a 两种迁移。各自都有以 a=b 恢复 c、交换 a 与 b 逆转、交换 b 与 c 不变的性质，并满足连接中间锚点的复合恒等式。加法要求中间点在合法域内。交换二者名称仍可通过这些恒等式。取 a=2、b=3、c=4，两个物理目标分别为 5 与 6，互换即出错。故记录中的公理残差不足以确认物理语义。

## 八类坐标重新判定

【实验事实】合成输入由真值半径加扰动再变换得到，使用种子 {sorted(map(int,synthetic.seed.unique()))}。Op1 具有人为给定的逆变换，跨坐标、种子与两运算最大误差为 {op1max:.6f} px，原界值 0.12 px。Op2/3 记录最大非法率为 {ill:.4%}。以下只针对 gap_right。

{tab3}

【实验事实】原协议未指定八坐标显著性检验的具体终点组合。审计对 8 坐标 × 2 算子 × 2 终点统一 Holm，要求同一算子加乘两项都显著改善，计 {num_both}/{nc}。只看其中乘法为 {num_mul}/{nc}。另对等权均值做 16 项独立敏感性分析，计 {num_balanced}/{nc}。这些是事后分析，未追认旧统计逻辑。即便合格坐标数仍达至少六类，恒等坐标的乘法均值 Op0 / Op2 / Op3 分别为 {idrow.Op0_mul:.5f} / {idrow.Op2_mul:.5f} / {idrow.Op3_mul:.5f}。八类全胜被反例否定。Part2 公理记录只有 {ax_n} 个种子，最大残差 {axmax:.5g}，检验发生在变换后的坐标上。

【实验事实】重新裁决仅兑现 B19/protocol.md 的明文条件。H2 正文要求双架构加法 ≤0.30 px，括注又强调乘法改善及分架构容限。原文条件保留，括注另列于 visual_gate_components.csv。两种候选都未让 ViT 加法达到明文标准。历史独立渲染也未在 CNN 重现同等胜数。按历史 PARTIAL 的量化条件检查真实 H1 的相对改善 ≥20% 和胜出 ≥4/5，双架构{"均成立" if visual_part else "未全部成立"}。据此记 {new_h2}。这项判定表示部分行为支持，未宣称双架构都达到校正后显著。纠正 8/8 这一处本身不足以推翻 6/8 门槛。

## 读出与训练机制

【实验事实】B19/results/minimal_mechanism.csv。每行汇总同一训练条件在历史缺口的记录。计算量为历史估计，训练耗时不含所有预处理。

{tab4}

【实验事实】H1_RawAffine 对 H5_RetrainedTanh 为冻结 B1.7 Quot 编码器配对。其他对照均在同一架构内共同重训。L4 和 CM 配对实际留档的共同种子，未删除其他组的完整记录。

{tab5}

【实验事实】三损失内改变读出，两个架构均值都降低；同线性读出下改变目标，均值优劣依架构变化。历史 L4 在 CNN 和 ViT 分别有 {l4n["cnn"]} 和 {l4n["vit"]} 个种子。冻结对照保持相同表征与伪目标，仍有 Ridge 与 AdamW 求解器差异。共同重训时编码器也随梯度改变。多种条件共享商归一化、外观辅助分支与相同数据池。延长 L1 步数仅提供有限计算敏感性证据。

【未验证】缺少同条件下逐一移除归一化、调整数据量、固定实际计算成本及统一优化器的完整反事实，不能将以上差值分摊为各自独立的因果贡献，更不能仅由原头成绩确认编码器内化。

【实验事实】外推与插值分列。以 MultiGap 开头的行使用严格旧双缺口训练池，其余为 gap_right。各单元格均按加、乘顺序，单位 px。

{tab7}

## 训练标签、校准及验证

【实验事实】label_and_calibration_ledger.csv 共 {len(ledger)} 行，按每模型可用的带真值图像计，单图多属性计一图。列分别记录训练、验证、模型选择、规律或运算选择、尺度校准、探针、真值派生的验证关系和合成坐标输入。验证及子用途、训练及重合校准支撑均不可相加。测试真值只列评测支撑。计数来自 B19 与 B18 代码、CSV 与元数据维度；列为零仅表示这一拟合步骤未把数值真值用于该角色。用于切分的生成元数据、构造测试四元组的关系知识、上游人工先验和历史研究者据既有结果制定方法，均不等于模型直接监督。

【实验事实】B18 低预算监督及混合模型的校准版使用 {n18} 张训练支撑，B19 常规圆形物理误差使用 {cal1} 张，严格双缺口模型使用 {nn} 张。历史 B19 的 Spearman 显式读取真值半径，MRR 和 ratio_free_err 使用真值构造的配对。它们可免数值标定，不能称为完全不需真实知识。

## 混合形状与双向协同

【实验事实】系统与独立规律对照为 NoEncoder_IndepLaw_CM，其余编码器列对照为 FixLaw_UpdateEnc_CM。前两项严格分开。独立规律用偶数八射线反演再测奇数八射线。系统用两射线辅助反演再测另十四条。纯前向结构 MSE 同时依赖规律和编码器。几何误差与独立 Ridge 探针以 px 计；后者按分量均方，前者按两轴距离均方，不能跨列直接比较。

{tab6}

【实验事实】直接联合组系统误差均值降低，独立规律 {lw.wins}/{lw.n_seeds} 胜出，独立编码器探针相对固定规律组 {rp.wins}/{rp.n_seeds} 胜出。两组训练加评测记录的平均时间分别为联合 {exp_s(joint):.2f} s 与独立规律 {exp_s(alone):.2f} s。共用起点训练另计。只支持这个预算和反演条件下的系统级协作，未证实互相超越。

【假设/推测】坐标测量误差、局部优化路径、模型失配和观测信息差均可能影响规律，既有对照不能唯一定位根因。

## 原判定与准入规则

【实验事实】除 H2 外均保留历史裁决，不把本审计理解为逐一重新认证。

{gate_table}

{registered_rules}

【实验事实】历史结果 {gate(orig)}。仅变更 H2 后的规则结果 {gate(updated)}。正式准入与探索性建议分开。
""")
write("B19_errata.md",f"""
# B1.9 勘误与证据边界

【实验事实】以下定位均指向只读 B19，另有注明的文件除外。计算入口为 B19b/audit_history.py，详表见同目录 B19_final_audit.md。

1. 【实验事实】analysis.py 的 H2 在算子两项均值之和下降超过 10% 时计一胜，并无条件纳入 identity。去掉特例后原启发式仅计 {int(raw10.sum())}/{nc}，旧值为 {old_n}/{nc}。启发式比较取两者更佳者，未检验显著性。严格双终点与均分的事后校正计数分别为 {num_both}/{nc}、{num_balanced}/{nc}。
2. 【实验事实】analysis.py 把 Op1 的 0.12 px 判据放至 0.15 px，且未把两架构加法上限、独立渲染、公理和合成坐标非法率全部纳入 PASS。Op1 实测 {op1max:.6f}，恢复原阈值不单独改变这一子项。总裁决 {orig['H2']} → {new_h2}。不据此改动原始档案。
3. 【实验事实】CNN Op3 的原 p={c3.paired_t_p:.8f}，原精度 Holm={c3.holm_using_p6:.6f}，完整精度 Holm={c3.holm_adj_p:.8f}。不能据原始 p 断言已通过多重校正。
4. 【实验事实】common.py 的 evaluate_b19_3tier 对默认乘法采用中位比例标定，对显式运算采用带截距仿射标定。真实 H1 下 Op0 与 Op2/3 的对比混合了标定方式。Part2 先变换坐标，再使用默认算子；exp_op_compat.py L651–676 没有将原坐标回映射函数传给公理测试，且仅记了首个种子。monotone_learned 在该实验中是手写单调函数；multi_2d 对非先验算子先求和降维。
5. 【实验事实】Op5 将加乘互换，已存公理残差最大 {wrong_max:.5g}，CNN 乘法单步 {summ.loc[('cnn',op5),M]:.5f} px，L8 为 {summ.loc[('cnn',op5),'mul_multistep_L8_rmse']:.5f} px。局部单步与少数公理都无法替代长程物理行为检验。所谓乘法结合性实际检查锚点串接，并无独立加法结合性列。
6. 【实验事实】registered.json 与正式记录存在预算不一致。主训练、CNN CM、ViT CM 分别登记 {steps_reg} 步，CSV 记录 {steps_actual}，后者与 protocol.md 一致。Op2/3 登记 {[locked['op2_steps'],locked['op3_steps']]} 步，exp_op_compat.py 调用为 {fit_steps}。原生锚权重登记 {locked['stab_unclamped_anchor_w']}，exp_native_stability.py 实现为 {anchor}，且仅锚定批次前半。L3、L4 和 CM 的次级消融说明为三种子，实际代码对 CNN 使用全部五个，ViT 使用三个。现有证据不能判断是否为看结果后改动。当前文件与最初登记散列不同的有 {', '.join(changes)}。STATE.md 记有封存后修复；仅凭散列不能还原完整变更过程。
7. 【实验事实】exp_native_stability.py L220–309 在主数学目标以外包含外观分支及按条件生效的锚定、势垒或规律重拟合。历史“单损失”仅指核心数学信号。exp_adaptive_readout.py 对 H1 用 Ridge，对 H5 用 AdamW，注释称 GN 五步，实际 solve_gn_log 传入六步。
8. 【实验事实】B18/exp_supervision.py L325 对已标定列使用 {n18} 个训练半径，低训练预算不可替代校准披露。B19/exp_recursive.py 用验证四元组参与取舍，data_b19.py 的 trials 由半径真值构造。该过程有关系知识参与。exp_structure_competition.py 的 UniformAttr 抽样读取全验证池首属性，申报预算仅计抽样之后的打分支撑。
9. 【实验事实】exp_coevolution.py L293–330 的独立规律测量实际为 8→8。paired_stats.csv 中相关 14ray_holdout 标签错误。系统 2→14 中，带编码器反演用 20 步，无编码器用 35 步，学习率也不同。所谓独立训练共享经过 {one(co[co.arm==init],'steps')} 步联合预热的规律。独立规律每步 64 图、联合每步 32 图，CM 名称不保证样本次数和算力真正相等。F4 的强编码器还接受过八射线训练。纯前向结构误差不能替代独立编码器诊断。
10. 【实验事实】exp_multidim.py L591–608 的双物体距离无直接监督组 {bridge['mean']:.5f} px 使用前 512 个距离真值做仿射标定，监督组 {bridge.ref_mean:.5f} px 直接读出。两组平均半径另经同批标定。独立 bn 未随 enc 和 head 切到推理模式，输出依测试批统计而变。该结果不能确认等标签、等标定、单图推理下的优势。
11. 【实验事实】历史 H9 的 R6 对 R7 两任务胜数分别为 {r7.wins.tolist()}，H9 族 Holm 后改善数为 {int(res[res.group=="H9_Recursive"].holm_better.sum())}。原 PARTIAL 作为历史记录保留，不将其解释为达到原文全部显著性描述，亦不推断 RSI。
""")
print("Audit complete:",len(res),"paired tests,",len(ledger),"ledger records,",len(claims),"claims.",orig["H2"],"->",new_h2,gate(updated))

