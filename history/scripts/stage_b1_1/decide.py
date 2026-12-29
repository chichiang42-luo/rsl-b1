"""Apply frozen criteria per source, retaining failed and unconverged candidates."""
from .protocol import *
import pandas as pd
import sys
HERE=Path(__file__).parent
GEN=['AE','PCA','z','Rank','Arc','PixelSum']
def register():
    seal('assessment',[HERE/f'{k}.py' for k in ('metrics','evaluate','decide')]+
         [Path('scripts/stage_b1')/f'{k}.py' for k in ('groups','metrics','train','protocol')]+
         [D/'registration.json',D/'learning.json'])

def decide():
    for part in ['assessment','scoring','registration','freeze','oracle_pass','splits']:verify(part)
    df=pd.read_csv(O/'metrics_by_seed.csv')
    detail=pd.read_csv(O/'transfer_metrics.csv')
    labels=['tag','test','relation','arch','encoder','head','method','protocol']
    assert not df.duplicated(labels).any()
    assert df[['u_nl_r2','q_nl_r2','norm_rmse','transfer_rmse','bias_rmse','point_rmse','mrr']].notna().all().all()
    def write(data,path):
        p=O/(path+'.csv')
        p.parent.mkdir(exist_ok=True,parents=True)
        data.to_csv(p,index=False,encoding='utf-8-sig')
    for name,cols in [('coordinate_metrics',[k for k in df if k.startswith(('u_','q_','affine','slope','spearman','aligned','inverse','invalid'))]),
      ('retrieval_metrics',['recall1','recall5','mrr']),
      ('scale_metrics',['raw_train_var','raw_test_var','train_var','norm_var','u_rank','q_rank','u_z_residual','decoder_residual','collapsed','G_norm','latent_rmse','norm_rmse','mismatch_mse','relative','within_delta_var','within_delta_n'])]:
        write(df[labels+cols],name)
    for proto,folder in [('W','weak_supervised'),('U','unsupervised'),('O','observation_structure')]:
        write(df[df.protocol.str.startswith(proto)],folder+'/results')
    write(df[df.tag.isin(STRESS)|(df.relation=='mul')],'identifiability_metrics')
    write(df[df.encoder!=df['head']],'evaluations/crossed')
    paired=df[df.encoder==df['head']]
    groups=['tag','test','relation','arch','method','protocol']
    values=['u_nl_r2','q_nl_r2','u_nl_rmse','q_nl_rmse','u_z_residual','latent_rmse','norm_rmse','point_rmse','bias_rmse','transfer_rmse','transfer_mae','recall1','recall5','mrr','raw_train_var','G_norm']
    agg=paired.groupby(groups)[values].agg(['mean','std','count'])
    agg.columns=['_'.join(c) for c in agg.columns]
    write(agg.reset_index(),'metrics_summary')
    half=paired[paired.relation=='add']
    idx=half.set_index(['tag','test','arch','encoder','method'])
    sub=detail[(detail.encoder==detail['head'])&(detail.relation=='add')].set_index(['tag','test','arch','encoder','method','subset'])
    opt=pd.read_csv(O/'optimization_metrics.csv')
    g1=[]
    for job in jobs():
        tag,a,s,h,n=job
        cp=__import__('torch').load(CP/(key(job)+'.pt'),weights_only=True)
        vv=[r['val_rec'] for r in cp['history'][-3:]]
        conv=vv[-1] is not None and vv[-1]<=.20 and vv[-1]<=min(vv)+.02
        main=tag in ['id','gap'] and s==h and n in ['AE','Geo','S1']
        gap=None
        if main and tag=='id' and s==42:
            init=opt.query('arch==@a and mode=="diff" and init=="default" and step==1600').rec_val.iloc[0] if n=='AE' else idx.loc[('id','fresh',a,s,'Default'+n)].val_rec
            gap=abs(init-vv[-1])
        g1.append(dict(run=key(job),primary=main,val=vv[-1],converged=conv if vv[-1] is not None else None,
                       init_gap=gap,valid=conv and (gap is None or gap<=.02)))
    table(O/'optimization_diagnostics/convergence.csv',g1)
    G1=all(r['valid'] for r in g1 if r['primary'])
    gates=[]
    for a,s,n in product(ARCH,SEEDS,['S1','Geo','Uniformize']):
        def check(tag,test,g):
            row=idx.loc[(tag,test,a,s,n)]
            weak=n=='S1'
            refs=['AE','WA','Shuffle'] if g==2 else GEN+(['Wdiff'] if weak else [])
            ref=idx.loc[[(tag,test,a,s,x) for x in refs]].reset_index().set_index('method')
            best=ref.transfer_rmse.min()
            norm=ref.loc[['AE','Shuffle'] if g==2 else refs].norm_rmse.min()
            mr=ref.mrr.max()
            info=min(row.u_nl_r2,row.q_nl_r2)>=.8 and min(row.raw_train_var,row.q_var)>1e-6
            controls=min(row.zero_rmse,row.random_rmse,row.shuffled_rmse)>=1.1*row.transfer_rmse
            advantage=row.transfer_rmse<=.9*best and (row.norm_rmse<norm if g==2 else row.norm_rmse<=.9*norm and row.mrr>=mr)
            floor=best<=.02 and row.transfer_rmse<=.02 and row.norm_rmse<=.005 and row.mrr>=.99
            separate=True
            if g==4 and tag=='gap':
                for part in ['start_only','end_only']:
                    mixed=sub.loc[('gap','fresh',a,s,n,part)]
                    separate&=mixed.norm_rmse<=.25 and mixed.transfer_rmse<=1.5*idx.loc[('id','fresh',a,s,n)].transfer_rmse+.05
            good=bool(info and controls and (advantage or floor) and separate)
            gates.append(dict(gate=g,tag=tag,test=test,arch=a,seed=s,method=n,information=info,controls=controls,
                best=ref.transfer_rmse.idxmin(),best_rmse=best,rmse=row.transfer_rmse,delta_px=best-row.transfer_rmse,
                gain=1-row.transfer_rmse/best,norm_best=norm,norm_delta=norm-row.norm_rmse,mrr_best=mr,mrr_delta=row.mrr-mr,
                near_floor=floor,isolated=separate,passed=good))
        check('id','fresh',2 if n=='S1' else 3)
        if n!='S1':
            for tag in STRESS[:3]:check(tag,'fresh',3)
        check('id','shift',4)
        check('gap','gap',4)
    table(O/'gates.csv',gates)
    G=pd.DataFrame(gates)
    by={}
    for n,g in G.groupby('method'):
        by[n]={str(i):dict(passed=int(j.passed.sum()),n=len(j),all=bool(j.passed.all())) for i,j in g.groupby('gate')}
    G2=by['S1']['2']['all']
    G3=any(by[n]['3']['all'] for n in ['Geo','Uniformize'])
    G4=any(v['4']['all'] for v in by.values())
    G5=any(all(t['all'] for t in v.values()) for v in by.values())
    full=G1 and G2 and G3 and any(by[n]['4']['all'] and by[n]['3']['all'] for n in ['Geo','Uniformize'])
    verdict='PASS' if full else 'PARTIAL' if G2 or G3 else 'FAIL' if G1 else 'INCONCLUSIVE'
    summary=dict(verdict=verdict,G0=True,G1=G1,G2=G2,G3=G3,G4=G4,G5=G5,G6=full,B2=False,
        protocols=by,pilot=16,formal=len(list(jobs())),reused=4,unique_runs=194,score_rows=len(df),subset_rows=len(detail),
        fresh_images=2614,paired=[42,43,44],steps=1600)
    save(O/'summary.json',summary)
    print(summary)
if __name__=='__main__':
    if 'register' in sys.argv:register()
    else:decide()
