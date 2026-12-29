from .decide import *
def run():
    verify('evaluated')
    # Matched subset sensitivity: unregularized OLS vs trace-scaled ridge.
    n=1200
    t,y=[truth(ID,k)[:l] for k,l in [('train',n),('val',500)]]
    rows=[]
    for a in ARCH:
        z=np.load(R/f'{ID}_{a}_probe.npz')['z'].astype(float)
        x=z[:n];v=z[n:]
        for level in [0,1e-12,1e-10,1e-8,1e-6]:
            q=x-x.mean(0)
            if not level:pred=probe(x,t,False)(v)
            else:
                coef=np.linalg.solve(q.T@q+level*np.sum(q*q)*np.eye(128),q.T@(t-t.mean()))
                pred=(v-x.mean(0))@coef+t.mean()
            rows.append(dict(arch=a,trace_ridge=level,rmse=rms(pred-y),r2=1-np.mean((pred-y)**2)/y.var()))
    table(O/'representation_audit/ridge.csv',rows)
    # Count multiply-accumulates per example, excluding bias, norm & nonlinearities.
    cnn=32**2*16*9+16**2*32*16*9+8**2*64*32*9+4096*256+256*128
    vit=64*64*128+4*(65*4*128**2+2*65**2*128+2*65*128*512)+128**2
    costs=[]
    for j in jobs():
        t,a,s,n=j
        cp=torch.load(CP/(filekey(j)+'.pt'),weights_only=True)
        assert cp['cfg']['job']==list(j) and cp['step']==400
        m=Model(n,s,64 if a=='cnn' and n=='Spatial' else 128)
        def mac(module):
            if module is None:return 0
            return sum(k.in_features*k.out_features for k in module.modules() if isinstance(k,nn.Linear))
        costs.append(dict(tag=t,arch=a,encoder=s,head=s,method=n,encoder_params=1105024 if a=='cnn' else 826624,
            encoder_MAC=cnn if a=='cnn' else vit,h_MAC=mac(m.h)+mac(m.positive),F_MAC_5=mac(m.F)*(1 if n=='MultiHead' else 5) if n!='Preserve' else 0,
            G_MAC=mac(m.G),active=cp['total']-(cp['F'] if n=='Preserve' else 0),**{k:cp[k] for k in ['h','G','F','positive','total','seconds']}))
    table(O/'coordinate_learning/complexity.csv',costs)
    print(cnn,vit,sum(c['seconds'] for c in costs))
    # Autocorrelation at fixed 2-D displacements & multiscale summaries.
    im=np.load(F/'fresh.npy')
    y=np.load(F/'fresh_r.npy')
    q=np.load(E/'fresh_obs.npz')
    rec=[]
    for j,s in enumerate(S):
        for i in range(19):
            ix=(y>=5+i)&(y<6+i)
            rec.append(dict(bin_left=5+i,s=s,seen=j<5,n=int(ix.sum()),ac=q['curve'][ix,s].mean(),ac_diag=q['diag'][ix,j].mean(),ac_centered=q['centered'][ix,s].mean(),
                local_rms=q['multi'][ix,j,0].mean(),variance=q['multi'][ix,j,1].mean(),gradient=q['multi'][ix,j,2].mean(),ratio=q['multi'][ix,j,3].mean()))
    table(O/'multiscale/by_bin.csv',rec)
    sample=np.argsort(y)[25::150]
    np.savez(O/'autocorrelation/maps.npz',y=y[sample],autocov_sum=np.fft.fftshift(corr(im[sample].astype(float)/255),axes=(1,2)))
    c=q['geom'][:,6]
    cf=np.polyfit(y,c,1)
    save(O/'autocorrelation/length.json',dict(slope=cf[0],intercept=cf[1],rmse=rms(c-np.polyval(cf,y)),analytic=8/(3*np.pi),scope='Postfreeze descriptive regression only. Not used for calibration or scoring.'))
    print(rows,cf)
if __name__=='__main__':run()
