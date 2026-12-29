from .base import *
from itertools import product
ARCH=['cnn','vit']
SEEDS=[42,43,44]
SUB=['Uniform','HighRadius','Bimodal','DownstreamGap']
BUDGET=[400,1600,6400]
HIDDEN=[3,6,12]
DIAG=[1,2,4,8,16,3,6,12]
SPARSE=[1,2,4,8,16]
MEDIUM=sorted(SPARSE+[5,7,9,10,11,13,14,15,18,22,26])
DENSE=sorted(MEDIUM+[x for x in range(17,36) if x not in MEDIUM])
SH={'Scale':SPARSE,'Medium16':MEDIUM,'Dense32':DENSE,'Dense64':list(range(64)),'Random':DENSE}
SOFT={'Soft01':.1,'Soft1':1.,'Soft10':10.}
def jobs():
    for a,s in product(ARCH,SEEDS):
        for n in ['Scale','Correlation']:yield 'id',a,s,n
    for a,s in product(ARCH,SEEDS):
        yield 'id',a,s,'PositiveFree'
        if s==42:
            for n in ['Exp','PositiveNet','Medium16','Dense32','Dense64','Random','Shape','Keep','Permute',*SOFT]:
                yield 'id',a,s,n
    for t,a,s in product(SUB,ARCH,SEEDS):
        yield t,a,s,'Scale'
        if a=='cnn' and s==42:
            for n in ['Correlation','Preserve']:yield t,a,s,n
    for a,s in product(ARCH,SEEDS):yield 'FullGap',a,s,'Scale'
def protocol(n):
    return {'Correlation':'U1-Free','Preserve':'U0','AE-CDF':'U0','ACLength':'G','SqrtPixelSum':'G','S1':'W'}.get(n,'U1-Constrained')
def register():
    matrix=[dict(tag=t,arch=a,encoder=s,head=s,batch_seed=s,subset_seed=1717 if t in SUB else '',method=n,steps=6400,protocol=protocol(n),shifts=n if n in SH else 'Scale') for t,a,s,n in jobs()]
    assert len(matrix)==len(set(key(j).lower() for j in jobs()))==80 and len(DENSE)==32
    table(D/'matrix.csv',matrix)
    lock(O/'experiment_protocol.json',dict(stage='B1.3',generator='scripts/circle_render.py scale64, stress via B1.2 stress.render scale8, per-bin counts, seeds, ordered hashes in confirmation_tests/*.json, reject 54018 prior and all within stage',matrix='configs/matrix.csv',split='B1.2 ID 10000/1000 or FullGap independent D01 10000/1000. Four ID subsets 3000 from archived indices, train only normalization and probes. No val alignment. Old fresh regression only. New fresh, shift, gap, four stress groups. 2048 B1.1 trials/test seed568, 32 retrieval, .01 match. Composition repeat same relation twice for physical [5,24], score against exact target.',
    methods='Original B1.2 Scale, Exp, PositiveNet, Correlation and Preserve. C1 and soft F(a/8,log2(s)/2-1) tanh12=49 params. C2 F(s/a) tanh16=49. C3 coverage only. C4 decreasing tanh via positive weights. C5 plus linear reconstruction weight 1. C6 permutation seed s+901. Soft penalty mean squared joint rescale prediction differences lambda .1,1,10 at factors 2 and 1/2 on sparse grid within [1,16], no labels. Evaluation off-grid k=1.5. U1 no truth, fixed ACLength & sqrt G. AE-CDF on matched Preserve. S1 B1.1 frozen 1600 reference.',
    training='Torch CPU Adam .005 batch256 first of four indices, paired RNG. checkpoints every 400; main 6400. Scale, Correlation recorded 400/1600/6400; ID42 variants sensitivity. C3 same pooled train normalization as sparse. Random five without replacement per batch seed s+7700 over Dense32.',coverage=SH,unseen_axial=HIDDEN,shared_diagonal=DIAG,
    profiles='Oracle only, r0=14 alpha .25 to 2 by .125, first 1024 train twice disjoint, full val. log linear splines 64 knots or tensor 8x8, equal 64 coefficients, constrained nonincreasing ratio. Random 5 per image fixed draw. No feedback.',
    complexity='Count scalar operations per explicit tree, variables & constants as leaves, no simplification or common subexpression reuse. log exp powers listed separately. Network linear MAC excludes bias/norm/activation. Parameter count includes encoder separately, compare deployment parameters, median CPU time on fixed batches, fresh/shift RMSE by Pareto dominance. Exclude scoring probes.'))
    lock(O/'selection_rules.json',dict(primary='ID Scale Softplus a, Track A u+ and Track B native positive mapping then a+. No inverse learned, analytic roundtrip only where one-to-one and in range. Nonratio free uses u+ only. No test refit. Diagnostic alternatives never promoted.',distribution='Scale on all four subsets all six pairs, Free Preserve and its CDF CNN42 only. S1 and fixed baselines on full ID and independent gap, G on subsets. Mixed fresh and deep gap. Stress fixed first then frozen Scale ID42 both; no extra training since unchanged training image backgrounds.',selection='Last 6400 only; report all. No B2.'))
    lock(O/'success_criteria.json',dict(G0='Require historical and new split hashes, FFT max <1e-9, exact analytical equivalent error <1e-9 vs continuous target, matched <=.01, constant flagged, numerical checks & resume, isolated.',
    G1='Conditional proof and explicit finite counterexamples; profile evidence supportive if ratio validation minimizers within .125 of one on both disjoint fits for Sparse5 and Dense32.',
    G2='For each of six ID fresh Scale a runs 6400 <=.30 px and strictly improves over 400. Separately exact B1.2 ID42 replay.',
    G3='Fresh 6400 a vs PositiveFree a same F parameter count, lower RMSE by >=10% on each pair and MRR no lower. Also report original Free.',
    G4='Judge u+ and native a+ separately. Each fresh run <=.30 px, MRR>=.80, noncollapsed train variance >1e-6, each relation replacement worsens >=10%, positive output invalid <=1% if constrained. W separately same rule.',
    G5='Pareto descriptive. Simple feasible if G4 native and shift <=.30 on each pair, no relation weights and deployed head <=2100 weights incl bias.',
    G6='Scale a each pair <=.30 and MRR>=.80 on ID shift, subset fresh, both gap-only tests, full and downstream gap mixed C-only/D-only/cross plus deep <=.45. Max subset drift vs Uniform <=.15. Report fixed equivalence separately <= ACLength+.02 on ID fresh. Stress external scope.',
    G7='All six meet G2 G3 G4 native G6. Descriptive sample SD and paired mean, dz. No significance.',
    G8='PASS G0-G7 (G4 native). PARTIAL if G0 and at least one of G2, G3, G4 native fully replicated or >=3 native passes. FAIL otherwise; incomplete/invalid INCONCLUSIVE. Per gate partial if some pairs pass. No B2.'))
    fields='constraint_id mathematical_definition information_source training_or_evaluation architectural_or_soft expected_property known_degenerate_solutions required_assumptions'.split()
    data=[
    ('A1','a>0','h(z)','training','architectural','legal ratio','constant','positive support'),
    ('A2','F(s/a)','observed shifts','training','architectural','joint scale invariance','finite lookup, disjoint domains','overlap and injective target'),
    ('A3','F nonincreasing','disk prior','training','architectural','ordered profile','plateaus','solid disk only'),
    ('A4','u in R','frozen D01','training','architectural','low complexity','collapse or invertible warp','scalar diagnostic only'),
    ('A5','T=c+b-a or mapped equivalent','native or oracle','evaluation','architectural','limited operations','identity cycles','valid domain'),
    ('L1','MSE(C,F)','intact pixels','training','soft','predict profile','memorization','aligned rows'),
    ('L2','E||G(u)-z||^2','z','training','soft','retain features','nonlinear gauge','suitable decoder'),
    ('L3','E|F(ka,ks)-F(a,s)|^2','same two inputs','training','soft','scale invariance','constant, log-periodic','representative k and coverage'),
    ('E1','Var(u)>1e-6 and retrieval','frozen features and pairs','evaluation','test','exclude collapse','random variance','matched trials'),
    ('E2','RMSE of transfer and composition','r after freeze','evaluation','test','physical correctness','probe bias','train-only probes'),
    ('E3','shift, gap and background RMSE','held out images','evaluation','test','generalization','distribution shortcut','independent supports'),
    ('E4','time, parameters, operations','actual execution','evaluation','test','simplicity','hidden encoder cost','fixed hardware'),
    ('E5','uA-uA=0, qAB+qBC=qAC','arithmetic','evaluation','identity','none','every coordinate','not evidence')]
    lock(O/'constraint_manifest.json',[dict(zip(fields,r)) for r in data])
    seal('design',[SRC/'design.py',D/'matrix.csv',D/'images.json',*[O/(k+'.json') for k in ['experiment_protocol','constraint_manifest','selection_rules','success_criteria']]])
if __name__=='__main__':
    verify('images');register()
