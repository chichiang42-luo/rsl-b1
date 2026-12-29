from pathlib import Path
import hashlib,json,datetime
B=Path("outputs/rsl_v02/stage_b1")
A=B.parent/"stage_a"
ID="circles_v1"
OOD="circles_radius_holdout"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    t.replace(p)
def lock(p,obj):
    if p.exists():
        if read(p)!=obj:raise ValueError(f"sealed: {p}")
    else:save(p,obj)
modes=["only","preserve","diff","local","explicit","Wdiff","Wtransfer","Wexplicit"]
protocol=dict(datasets=[ID,OOD],seeds=[42,43,44],arch=["cnn","vit"],group="D01",k=1,
 references="frozen A/B/D01 and their differences, pixel PCA128 -> PC1, raw pixel difference retrieval, .01 Stage A explicit and historical AE, matched reconstruction AE diff, constant, random R",
 h="128->16 tanh->1 primary; linear sensitivity on diff/local/Wtransfer/Wdiff",R="2->8 tanh->1 or quadratic [1,a,b,a²,ab,b²] or b-a",T="c+q fixed",G="linear 1->128",modes=modes,
 data="original full train/val; train mean and sqrt covariance trace; test after freeze. Independent encoders per split design.",
 grouping="W only: 4 distinct, abs(start gap)>=0.5 px, abs(delta)>=0.1, both magnitudes outside [2,3], nearest D, mismatch <=0.01 px, indices only. U random triples. Evaluation matched within test, no amplitude exclusion.",
 objectives=dict(C="mean of identity, inverse, composition squared errors",A="mean squared Euclidean reconstruction of normalized z on A",P="mean squared Euclidean G(h(C)+qAB) vs fixed normalized zD. U local uses C=A,D=B. W grouped.",only="C",preserve="A+C",diff="A",local="A+P",explicit="A+P",Wdiff="A+P",Wtransfer="A+P",Wexplicit="A+P"),
 optimizer="Adam lr .005, batch 256, 400 steps, fixed final; same iid stream per seed within protocol; validation every 40; no tuning",prune="set |coefficient|<.01 to zero if validation objective <=1.01x original; no refit",probes="train-only centered unit trace OLS rcond 1e-8 and fixed tanh32 seed34194 ridge 1e-6 per row, primary nonlinear",
 evaluation="2048 test matched transfers; 32-way retrieval with 1 match and 31 random distractors >=.1 px away in signed delta, no shared endpoints within trial, seeded tie break. random chance analytic. 4096 random pairs/triples. Interior [13,17], W unseen 2-3 separately. No pooling across datasets.")
rules=dict(test_used=False,selection="all final checkpoints, no ranking for selection; Stage A frozen .01 seal",primary=["local","Wtransfer"],secondary="others diagnostic; no substitution",order="42 ID then OOD, expansion only if same primary passes G0-2 on ID and G1-3 OOD on both architectures; if blocked diagnose, still run locked 43/44 for scalar tests",
 baselines="per source/seed best of D01 z, PCA1, pixel PC1, StageA, historical AE, diff, plus Wdiff for W; include raw pixels & analytic random for retrieval. Compare separately per endpoint.")
criteria=dict(G0="no within-task pixel overlap/duplicates, support and provenance, all controls, finite metrics and independent formula max abs <=1e-5 (including reused explicit exports), reproducible",
 G1="test u,q trace >1e-6, nonlinear radius and delta R2 >=.80, RMS response to shuffling either endpoint >=.05 q RMS; no identity-only claim",
 G2="matched radius RMSE <=.90 best baseline and MRR > best; zero, random and shuffled q each increase RMSE >=10%",
 G3="OOD must repeat G1-2 and improve absolute radius nonlinear RMSE >=10% vs best baseline including Stage A. Joint unseen factors required for full generalization.",
 G4="R2 must meet G1/2 and OOD comparison, fewer total parameters vs R3 MLP and identical sign-aligned support across seeds; no inference from count alone",
 G5="each primary judged separately, all three seeds and both architectures must pass. Mean & sample sd descriptive; PASS all gates, PARTIAL credible transfer missing generalization, FAIL no primary replicates ID G1-2 with valid engineering, INCONCLUSIVE invalid engineering or incomplete scalar tests. No B2.")
def verify():
    for p,h in read(B/"configs/seal.json")["sha256"].items():
        assert sha(p)==h,p
if __name__=="__main__":
    paths=[B/"audit/stage_b1_audit.md",A/"final_selection_seal.json",Path(__file__).resolve().relative_to(Path.cwd())]
    for name,obj in zip(["experiment_protocol","selection_rules","success_criteria"],[protocol,rules,criteria]):
        p=B/(name+".json");lock(p,obj);paths.append(p)
    seal=B/"configs/seal.json"
    if not seal.exists():lock(seal,dict(time=datetime.datetime.now().astimezone().isoformat(),sha256={str(p):sha(p) for p in paths}))
    verify();print(read(seal))
