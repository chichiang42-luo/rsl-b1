from .common import *
from scripts.stage_b1.train import provenance,load,Normalizer
from scripts.final_vit_holdout import locations
from scripts.train_rsl_v02_structure import fingerprint
from itertools import product

ARCH=['cnn','vit']
SEEDS=[42,43,44]
STRESS=['Uniform','Nonuniform','Clustered','Holdout']
def dataset(tag):return OOD if tag in ('gap','Holdout') else ID
def jobs():
    for tag,arch,s in product(['id','gap'],ARCH,SEEDS):
        names=['AE','Wdiff','WA','Only','S0','S1','S2','Shuffle','Geo']
        if s==42 and tag=='id':
            names+=['LinearAE','LinearS1','Order','Clock','Speed','DefaultS1','DefaultGeo']
        for name in names:yield tag,arch,s,s,name
        if tag=='id' and s in (42,43):
            for name in ['AE','S1','Geo']:yield tag,arch,s,85-s,name
    for tag,arch,s in product(STRESS,ARCH,SEEDS):
        for name in ['AE','Geo']:yield tag,arch,s,s,name
def key(job):return '_'.join(map(str,job))
def phase(job):
    tag,_,s,h,n=job
    if s!=42 or h!=42:return 7
    if tag in STRESS or n in ['Order','Clock','Speed']:return 6
    return 5 if n.endswith('Geo') else 4
def protocol(n):
    if n in ['AE','LinearAE','Uniformize']:return 'U0'
    if n.endswith('Geo'):return 'U1'
    if n in ['Order','Clock','Speed']:return 'O'
    return 'W'
def training(tag,arch,s):
    cache=Path(read(D/'sources.json')[f'{dataset(tag)}_{arch}_{s}']['cache'])
    X,V=[load(cache,k) for k in ('train','val')]
    if tag in STRESS:X=X[np.load(D/(tag+'.npy'))]
    norm=Normalizer.fit(X)
    return norm.apply(X),norm.apply(V),norm

if __name__=='__main__':
    for part in ('oracle_pass','pilot','splits'):verify(part)
    files=[]
    sources={}
    for ds,arch,s in product([ID,OOD],ARCH,SEEDS):
        src=provenance(ds,arch,s)
        run,ev,cache,_=locations(arch,ds,'D01',s)
        assert src['encoder_sha']==read(ev/'metrics.json')['checkpoint_sha256']
        prior=read(B/f'evaluations/{ds}/{arch}/{s}/results.json')['provenance']['D01']
        for split in ['train','val','test']:
            assert fingerprint(load(cache,split))==prior[split]
            files.extend([cache/(split+'.npy'),cache/(split+'_files.json')])
        files.append(run/'checkpoints/final.pt')
        sources[f'{ds}_{arch}_{s}']=src
    lock(D/'sources.json',sources)
    lock(O/'experiment_protocol.json',dict(version='B1.1',budget=read(D/'budget.json'),seed=SEEDS,
        sources='D01 CNN and ViT per dataset. k=1; head seed paired and crossed for 42/43. No encoder updates.',
        optimizer='Adam .005 batch 256 final. h 128-16 tanh-1 or linear, linear G bias zero weight /sqrt128 unless Default. AE only preserve, WA same on W first endpoint, Wdiff literal B1 A+P. Only raw parallelogram. S0 A+raw. S1 A+raw on standardized latent. S2 A+ratio. Shuffle uses S1.',
        scale='epsilon=1e-8, lambda=1, S1 differentiable four-endpoint batch moments then frozen all train statistics. S2 same differentiable population variance denominator. Geo train batch scale on A, local 32-NN z edge L2 stress divided by training mean squared edge length plus reconstruction. Uniformize piecewise linear mid-ECDF of AE. No labels.',
        distribution='train and validation per original task. Stress downstream training only n=3000 without replacement, seed 1717, Uniform, increasing weights .1+(r-5)/19, two peaks .04+exp(-((r-9)/1.45)^2)+exp(-((r-19)/1.45)^2), Holdout outside [12,18]. No resampling information to learner. Original D01 fixed.',
        observation='Order uses increasing sorted frames with weak ranking hinge. Clock assumes consecutive equal time, actual velocity variable, impose equal differences. Speed uses nearest constant radius increments. See prepare.py.',
        graph='32NN symmetric train z, check components, bridge across adjacent PC1 if disconnected. Double sweep shortest distance, OOS inverse distance 4NN.',
        splits='See configs/splits.json. Full new center circles 64x supersampling, per integer bin sampled with rejection. fresh seed261216 n1140, gap seed261217 n600, shift seed261218 n874. No change in renderer. New true targets for evaluation only.',
        evaluation='B1 train-only probes and 2048 trials, 32-way. Additive and 10 log(r) multiplicative. Fresh, shift on id. gap and mixed fresh on gap. Stress uses fresh and gap where relevant. Legacy regression diagnostics separate.'))
    lock(O/'selection_rules.json',dict(primary={'W':'S1','U1':'Geo','U0':'Uniformize'},secondary='all others including S2, no promotion',
        no_test_selection=True,optimizer='pilot_rule.json',unit='per architecture and paired encoder/head seed. No pooling for gates. stress comparisons on matched subsets.',
        baseline='G2 AE, WA and Shuffle. G3 strongest per metric of AE,PCA,z,Rank,Arc,PixelSum. G4 same plus Wdiff for W. Geometric Sqrt separately.'))
    lock(O/'success_criteria.json',dict(
        G0='pilot oracle assertions, hashes, no duplicate or cross-split new pixels, scale sensitivity, separate point and bias, valid trials.',
        G1='primary and AE validation reconstruction <= .20 and <= min(last 3 logged values)+.02; ID42 default vs rescaled validation reconstruction gap <=.02 for S1,Geo,AE. Failure flags optimization uncertainty independently.',
        information='nonlinear u and q R2 >=.80, both raw train u and test q variances >1e-6. For S1 use raw u before scale control. Three q replacements each increase transfer RMSE >=10%.',
        G2='fresh additive S1 information, >=10% lower transfer RMSE than AE,WA,Shuffle and lower normalized mismatch than AE and Shuffle.',
        G3='fresh additive U candidate information, >=10% lower transfer RMSE and normalized mismatch vs best generic per metric, MRR at least best. Repeat against subset baselines in Uniform,Nonuniform,Clustered.',
        G4='fresh shift and gap additive repeat information + 10% transfer and normalized advantage vs applicable best, MRR at least best. On mixed fresh gap-encoder unseen start-only and end-only require normalized error <=.25, transfer <=1.5x ID +.05. Also report deep and 2-3 separately.',
        floor='If best transfer <=.02 px allow transfer <=.02, normalized mismatch <=.005 and MRR >=.99 in lieu of relative comparisons.',
        G5='all paired seeds 42/43/44 on both architectures pass same protocol; descriptive only.',
        G6='PASS all gates. PARTIAL if G0 and reproducible G2 or G3 but incomplete robustness. FAIL if neither G2 nor G3 replicates with G1 valid. INCONCLUSIVE if invalid G0/incomplete or neither replicates with G1 unresolved. Multivariable only on PASS. No B2.'))
    matrix=[dict(tag=t,arch=a,encoder=s,head=h,method=n,protocol=protocol(n),phase=phase(j),
        reused=(t=='id' and s==h==42 and n in ['AE','Wdiff'])) for j in jobs() for t,a,s,h,n in [j]]
    table(D/'matrix.csv',matrix)
    count=16+sum(not r['reused'] for r in matrix)
    print('pilot 16 formal slots',len(matrix),'distinct runs',count)
    assert count<=200
    seal('registration',files+[D/(k+'.json') for k in ['oracle_pass','pilot','splits','budget','sources']]+
        [O/(k+'.json') for k in ['experiment_protocol','selection_rules','success_criteria']]+[D/'matrix.csv',Path(__file__),Path(__file__).with_name('common.py'),Path(__file__).with_name('optimize.py'),O/'optimization_metrics.csv'])
