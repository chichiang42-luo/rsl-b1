"""Supplementary paired B1.3 five-point comparator. Uses the new test once, without selecting any model."""
from score import *
from scripts.stage_b1_3.validation import model
@torch.no_grad()
def compare():
    scores=[];details=[];paths0=[]
    for t,a,s in product(['DownstreamGap','FullGap'],ARCH,SEEDS):
        m,cp=model((t,a,s,'Scale'),6400)
        tx,_,norm=l.getz(tag(t),a,s)
        train=radii(ds(t),'train')[ids(t)]
        assert not ((train>=12)&(train<=18)).any()
        def coord(z):return m.scale(m.h(torch.from_numpy(z))).numpy()
        src='gap' if t=='FullGap' else 'id'
        for k in ['fresh','gap']:
            v=norm.apply(np.load(Q/f'{a}_{s}_{src}_{k}.npy'))
            base=dict(tag=t,arch=a,seed=s,method='Scale13',step=6400,test=k)
            grade(base,coord(tx),coord(v),train,True,scores,details,paths0,True)
    table(R/'gap_reference.csv',scores);table(R/'gap_reference_strata.csv',details)
    print(pd.DataFrame(scores).query("test=='gap'")[['tag','arch','seed','rmse','mrr']])
if __name__=='__main__':compare()
