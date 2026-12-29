from .learn import *
import shutil,tempfile
def phase(j):
    t,a,s,n=j
    if s!=42:return 7
    if t!='id':return 6
    return 5 if n in CONTROLS else 4
def register():
    for name in ['math','prepared','pilot']:verify(name)
    steps=read(D/'budget.json')['steps']
    matrix=[dict(tag=t,architecture=a,encoder=s,head=s,data=42,subset=1717 if t in TAGS else '',method=n,phase=phase(j),steps=steps,prefix=j in PILOT) for j in jobs() for t,a,s,n in [j]]
    assert len(matrix)<=120
    table(D/'matrix.csv',matrix)
    lock(O/'experiment_protocol.json',dict(stage='B1.2',date='2026-12-17',matrix=len(matrix),steps=steps,
        data='D01 100 epoch final per source. ID v1 and independent holdout gap 10000. Fixed ID encoder with B1.1 Uniform/Nonuniform/Clustered 3000 and Gap 3000 outside [12,18] seed1717. val for alignment only, no test fit. All train subsets independently normalized.',
        confirmation='circle_render.py 64x supersampling, round half up, 64x64, bins and seeds in confirmation_tests/*.json, reject old and new hashes, independent of all B1.1 including fresh gap shift. id and density test fresh, shift. gap encoder gap and mixed fresh. downstream Gap also gap. additive all and multiplicative fresh, B1.1 measure/trials seeds unchanged. Independent affine alignment fit on val.',
        targets='corr axes average noncircular C/C0. multi valid boxes mean RMS, within variance, gradient L1 of local means, mean square local / global mean. Pooled training scale and image means/std per channel. Train [1,2,4,8,16], unseen [3,6,12].',
        arch='h d-16 tanh-k or linear, G linear zero bias weight /sqrt(d); joint True=I2 recon squared L2 + 1*corr MSE. I0 Preserve same capacity F inactive. shuffled row permutation, random matched per-scale mean/sd, constant per-scale mean, target RNG seed+901. Independent MultiHead I1. I3 Correlation & Multiscale shared tanh16 with log2(s)/2-1. LinearF, PolyF total degree 2. Spatial mean of final map or normalized last patch, K2/K4 on correlation. I4 tanh16 F(s/a) softplus, exp, positive MLP; exact formulas in learn.py.',
        fit='Adam .005 batch 256 four indices take first, paired init. Last step from pilot rule. No stage B2.',
        transform='m=mean I^2+1e-8, positive powers restricted to alpha .05 to 2 inclusive linear grid, affine decoding of 5 standardized corr columns, train only optimizer starts .15,.7,1.7; use .7 start for evaluation, validation curve descriptive. Also regression on first PC of targets with affine, quadratic, monotone hinges and positive sigmoid basis. Separate diagnostics, no gate promotion.',
        stress='seed 1718, 24 proposals each: centered disks, fg varied, bg varied, translated, 96x96 with 1.5 scale, annuli, ellipses varying aspect and rectangles. 8x subpixel coverage. Native resolution stats, no resized encoder. Transfer fitted circle readouts only to defined disk radii.'))
    lock(O/'selection_rules.json',dict(primary='True shared joint for U1; Scale positive a for explicitly biased U1; u and log(a) secondary. AE-CDF for U0. Sqrt for G. S1 for W. Others diagnostic, never promoted.',gates='Each architecture x paired seed separately. All six required, downstream four subsets seed42 only, no cross-seed stability claim for density.',benchmarks=['AE','AE-CDF','PCA','Arc','PixelSum','PixelSum-Rank','StatPC','ACLength','Geo','z'],scope='Both fresh and shift ID, gap independent, mixed fresh for gap. B1.1 AE Geo Wdiff S1 on corresponding full data, O ID42. For density use B1.1 matching AE and Geo if available, Gap AE=Preserve. Reuse only already saved pilot 1600/6400 prefixes on ID fresh additive for budget sensitivity, never promoted. All registered jobs, keys from metrics.KEYS plus Sinh, spatial moment/perimeter/Sqrt, all scale variants, power and function library diagnostics.'))
    lock(O/'success_criteria.json',dict(
        G0='past and new hashes, no overlap, correct frozen weights, mathematical controls and scale check, direct FFT diff <1e-9, train-only normalization, replay.',
        G1='ID fresh corr normalized RMSE <=.2 all six; report vs frozen AE and StatPC fitted quadratic readouts separately; not required to beat them for learnability.',
        info='nonlinear u,q R2 >=.80; train u and q variance >1e-6 (q from test); replacing q by zero, random, shuffle each increases RMSE >=10%.',
        G2='fresh additive info, >=10% lower transfer RMSE and normalized mismatch vs per-metric best registered benchmark, MRR strictly higher. Floor override when best transfer <=.02: transfer <=.02, normalized <=.005, MRR >=.99.',
        G3='True fresh additive info, transfer >=10% lower than each Preserve, AE, Shuffled and StatPC, MRR no worse than any. Same architecture and steps for matched controls; B1.1 historical AE 1600 additional. Matched 400 Preserve has same h and G, unused F. Only applies to True.',
        G4='Repeat G2 on shift ID and fresh for all four fixed-encoder subsets seed42. Additionally max absolute transfer change vs Uniform <=.15 px across subsets and RMS aligned-curve difference <=.20 px. No full pass from uniform alone.',
        G5='Repeat G2 on independent gap. Mixed fresh start_only and end_only normalized <=.25 and transfer <=1.5x ID+.05. Report G separately.',
        G6='All six pass G2 and G5. Paired effect in px, descriptive sample sd, no significance claim.',
        G7='Separate U0,U1,explicit I4,G,W. G/W assessed on info and <=.30 px transfer and >=.80 MRR on fresh, shift, gap; not autonomous. U0 compare excluding itself. U1 requires G1/2/3/4/5/6; explicit and U0 G2/4/5/6, explicit additionally G1. No attribution from I4 alone.',
        G8='PASS all primary True gates. PARTIAL valid G0 and replicated G1 for True or Scale or G2 without full success. FAIL if none despite complete protocol. INCONCLUSIVE invalid or incomplete. Never auto B2.'))
    files=[*O.glob('*.json'),D/'matrix.csv',D/'prepared.json',D/'math.json',D/'pilot.json',SRC/'register.py',H/'evidence_snapshot.json',H/'configs/sources.json',H/'configs/registration.json',H/'configs/freeze.json',H/'configs/baseline.json']
    files=[p for p in files if p.name not in ['summary.json','evidence_snapshot.json'] or p.parent==H]
    for name in ['registration','freeze','baseline']:
        for path,h in read(H/f'configs/{name}.json')['sha256'].items():assert sha(path)==h,path
    seal('registration',files)
    return steps
def run():
    steps=register()
    for j in PILOT:
        f=CP/(key(j)+'.pt');src=O/f'pilot/{key(j)}.{steps}.pt'
        if not f.exists():shutil.copyfile(src,f)
        assert sha(f)==sha(src)
    with ProcessPoolExecutor(4) as pool:
        for i in range(4,8):
            batch=[j for j in jobs() if phase(j)==i]
            hist=list(pool.map(train,[(j,steps,CP) for j in batch]))
            f=D/f'phase{i}.csv'
            table(f,[dict(job=key(j),**r) for j,rows in zip(batch,hist) for r in rows])
            seal('phase'+str(i),[f]+[CP/(key(j)+'.pt') for j in batch])
    with tempfile.TemporaryDirectory(dir=O/'audit') as dr:
        j=PILOT[0];f=key(j)+'.pt'
        shutil.copyfile(O/f'pilot/{key(j)}.400.pt',Path(dr)/f)
        train((j,1600,Path(dr)))
        orig,replay=[torch.load(p,weights_only=True) for p in [O/f'pilot/{key(j)}.1600.pt',Path(dr)/f]]
        assert orig['history']==replay['history'] and all(torch.equal(v,replay['state'][k]) for k,v in orig['state'].items())
        lock(D/'replay.json',dict(job=key(j),start=400,end=1600,exact=True))
    seal('freeze',[D/'registration.json',D/'replay.json',*D.glob('phase*.json'),*CP.glob('*.pt')])
if __name__=='__main__':run()

