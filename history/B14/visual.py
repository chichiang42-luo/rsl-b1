"""Score matched E2 supplemental models and measure paired nuisance shifts."""
from score import *
@torch.no_grad()
def main():
    names=['disk','background','foreground','contrast','position','aa','gradient']
    y=attr('disk')[:,0]
    target=[];rows=[];supp=[];summary=[];logs=[]
    for k in names:
        assert np.array_equal(attr(k)[:,0],y) and np.array_equal(dataset(k)[1],dataset('disk')[1])
        target.append(dict(test=k,raw=rms(dataset(k)[3][:,:64]-dataset('disk')[3][:,:64]),border=rms(dataset(k)[4]-dataset('disk')[4])))
    for a,s in product(ARCH,SEEDS):
        x=np.load(Q/f'{a}_{s}_id_mixtrain.npy')
        assert np.allclose(x,np.load(R/f'{a}_{s}_mixed_train.npy'),atol=1e-5)
        for tag0,root in [('id',W),('E2',W),('MixRaw',R/'supplement')]:
            j=(tag0,a,s,'Dense64')
            cp=load(root/(key(j)+'.6400.pt'))
            m=build('Dense64',s);m.load_state_dict(cp['state'])
            def coord(z):return m.scale(m.h(normalize(z,cp))).numpy()
            def embed(k):return np.load(Q/f'{a}_{s}_id_{k}.npy')
            ref=embed('disk');u=coord(ref)
            base=dict(tag=tag0,arch=a,seed=s,method='Dense64',step=6400)
            for k in names:
                z=embed(k)
                rows.append(dict(**base,test=k,z_ratio=rms(z-ref)/rms(ref-ref.mean(0)),coord_ratio=rms(coord(z)-u)/u.std()))
            if tag0=='MixRaw':
                summary.append(dict(**base,seconds=cp['seconds'],prep=cp['prep'],queries=cp['queries'],effective=cp['effective']))
                logs.extend({**base,**h} for h in cp['history'])
                for k in tests:grade(dict(**base,test=k),coord(x),coord(embed(k)),attr('mixtrain')[:,0],True,supp,[],[],True)
    for name,data in [('target_drift',target),('representation_drift',rows),('supplement_metrics',supp),('supplement_trajectory',logs),('supplement_resources',summary)]:table(R/(name+'.csv'),data)
    print(len(supp),len(rows))
if __name__=='__main__':main()

