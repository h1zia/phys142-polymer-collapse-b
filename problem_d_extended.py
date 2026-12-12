import argparse
import csv
from pathlib import Path
import numpy as np
from numba import njit

K, R0 = 50., 1.
SEQUENCES = {'All-H':'H'*16, '(HP)8':'HP'*8, '(HHPP)4':'HHPP'*4, 'H8P8':'H'*8+'P'*8}
TEMPERATURES = [.2,.3,.4,.5,.6,.8,1.,1.2,1.4,1.6,1.8,2.,2.4,2.8,3.2,3.6,4.]
KEYS = ['rg_rms','cv_per_bead','hh_contacts','h_rms','p_rms']


def bead_types(seq):
    return np.array([c=='H' for c in seq],dtype=np.int8)


def straight_chain(n):
    x=np.zeros((n,3))
    x[:,0]=R0*np.arange(n)
    return x


@njit(cache=True)
def distance_sq(x,i,j):
    a=x[i,0]-x[j,0]
    b=x[i,1]-x[j,1]
    c=x[i,2]-x[j,2]
    return a*a+b*b+c*c


@njit(cache=True)
def pair_energy(r2,c):
    if r2==0.: return np.inf
    inv6=(1./r2)**3
    return 4.*inv6*(inv6-c)


@njit(cache=True)
def energy(x,types):
    u=0.
    for i in range(len(x)-1):
        u+=K*(np.sqrt(distance_sq(x,i,i+1))-R0)**2
    for i in range(len(x)):
        for j in range(i+2,len(x)):
            u+=pair_energy(distance_sq(x,i,j),types[i]*types[j])
    return u


@njit(cache=True)
def local_energy(x,i,types):
    u=0.
    if i>0: u+=K*(np.sqrt(distance_sq(x,i,i-1))-R0)**2
    if i<len(x)-1: u+=K*(np.sqrt(distance_sq(x,i,i+1))-R0)**2
    for j in range(len(x)):
        if abs(i-j)>=2:
            u+=pair_energy(distance_sq(x,i,j),types[i]*types[j])
    return u


@njit(cache=True)
def radial_observables(x,types):
    n=len(x)
    cm=np.zeros(3)
    for i in range(n): cm+=x[i]/n
    h,p,nh=0.,0.,0
    for i in range(n):
        r2=0.
        for a in range(3): r2+=(x[i,a]-cm[a])**2
        if types[i]:
            h+=r2; nh+=1
        else: p+=r2
    return (h+p)/n,h/max(nh,1),p/max(n-nh,1)


@njit(cache=True)
def contacts(x,types,counts,collect_map):
    hh=0
    for i in range(len(x)):
        for j in range(i+2,len(x)):
            if distance_sq(x,i,j)<1.5**2:
                hh+=types[i]*types[j]
                if collect_map:
                    counts[i,j]+=1; counts[j,i]+=1
    return hh


@njit(cache=True)
def metropolis(x,types,T,burn,sweeps,step,seed,collect_map=False,snapshot_stride=100):
    """One sweep = N attempted moves. Return samples [U,Rg2,nHH,RH2,RP2],
    acceptance, final x, contact map, energy tracking discrepancy, snapshots.
    """
    np.random.seed(seed)
    x=x.copy(); n=len(x); u=energy(x,types)
    samples=np.empty((sweeps,5)); counts=np.zeros((n,n)); accepted=0
    frames=np.empty((1+(sweeps-1)//snapshot_stride,n,3))
    for sweep in range(burn+sweeps):
        for _ in range(n):
            i=np.random.randint(n)
            old_u=local_energy(x,i,types); old=x[i].copy()
            for a in range(3): x[i,a]+=np.random.normal(0.,step)
            du=local_energy(x,i,types)-old_u
            if np.isfinite(du) and (du<=0. or np.random.random()<np.exp(-du/T)):
                u+=du
                if sweep>=burn: accepted+=1
            else: x[i]=old
        if (sweep+1)%1000==0:
            for a in range(3):
                cm=0.
                for i in range(n): cm+=x[i,a]/n
                for i in range(n): x[i,a]-=cm
        if sweep>=burn:
            t=sweep-burn
            rg2,h2,p2=radial_observables(x,types)
            samples[t,0]=u; samples[t,1]=rg2
            samples[t,2]=contacts(x,types,counts,collect_map)
            samples[t,3]=h2; samples[t,4]=p2
            if t%snapshot_stride==0:
                frame=frames[t//snapshot_stride]
                for a in range(3):
                    cm=0.
                    for i in range(n): cm+=x[i,a]/n
                    for i in range(n): frame[i,a]=x[i,a]-cm
    return samples,accepted/(n*sweeps),x,counts/sweeps,abs(u-energy(x,types)),frames


def tau_int(y):
    y=np.asarray(y,dtype=float); y=y-y.mean(); n=len(y)
    if np.dot(y,y)==0: return np.nan
    f=np.fft.rfft(y,n=2*n)
    ac=np.fft.irfft(f*f.conj(),n=2*n)[:n]; ac/=ac[0]
    m=(n-1)//2
    pairs=ac[1:2*m+1].reshape(-1,2).sum(axis=1)
    stop=np.flatnonzero(pairs<=0)
    if len(stop): pairs=pairs[:stop[0]]
    return max(.5,.5+pairs.sum())


def moments(s):
    return np.array([s[:,0].mean(),np.mean(s[:,0]**2),*s[:,1:].mean(axis=0)])


def estimate(m,T,n):
    return np.stack([np.sqrt(np.maximum(m[...,2],0)),
        np.maximum(m[...,1]-m[...,0]**2,0)/(n*T*T),m[...,3],
        np.sqrt(np.maximum(m[...,4],0)),np.sqrt(np.maximum(m[...,5],0))],axis=-1)


def jk_error(loo):
    b=len(loo)
    return np.sqrt((b-1)/b*np.sum((loo-loo.mean(axis=0))**2,axis=0))


def summarize(chains,types,T):
    """Block jackknife and independent-run jackknife. Plot larger SE.
    Try blocks >=10*tau and >=20 blocks per run, flag when impossible.
    """
    R,M=len(chains),len(chains[0]); taus=[]
    for s in chains:
        E=s[:,0]
        series=[E,(E-E.mean())**2,s[:,1],s[:,2],s[:,3]]
        if np.any(types==0): series.append(s[:,4])
        taus.extend(tau_int(v) for v in series)
    finite=np.array(taus)[np.isfinite(taus)]
    tau=max(.5,finite.max()) if finite.size else .5
    target=max(1,int(np.ceil(10*tau)))
    block=min(target,max(1,M//20)); B=M//block
    blocks=np.empty((R,B,6))
    for r,s in enumerate(chains):
        a=s[:B*block].reshape(B,block,5)
        blocks[r,:,0]=a[:,:,0].mean(axis=1)
        blocks[r,:,1]=(a[:,:,0]**2).mean(axis=1)
        blocks[r,:,2:]=a[:,:,1:].mean(axis=1)
    flat=blocks.reshape(R*B,6); total=flat.sum(axis=0)
    v=estimate(total/(R*B),T,len(types))
    eb=jk_error(estimate((total-flat)/(R*B-1),T,len(types)))
    rm=blocks.mean(axis=1)
    er=jk_error(estimate((rm.sum(axis=0)-rm)/(R-1),T,len(types)))
    se=np.maximum(eb,er); flags=[]
    if block<target: flags.append('short_blocks')
    if np.any(~np.isfinite(taus)): flags.append('constant_series')
    if np.any(er>2*eb+1e-12): flags.append('seed_disagreement')
    if not np.any(types==0): v[4]=se[4]=eb[4]=er[4]=np.nan
    return v,se,eb,er,tau,block,B,';'.join(flags)


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def plots(out,rows,maps,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key,label,file in [('rg_rms',r'$\sqrt{\langle R_g^2\rangle}$','radius_of_gyration'),
                           ('cv_per_bead',r'$C_V/N$','heat_capacity'),
                           ('hh_contacts',r'$\langle n_{HH}\rangle$','hh_contacts')]:
        fig,ax=plt.subplots(figsize=(6.4,4.4),layout='constrained')
        for name in SEQUENCES:
            r=sorted([v for v in rows if v['sequence']==name],key=lambda v:v['T'])
            ax.errorbar([v['T'] for v in r],[v[key] for v in r],yerr=[v[key+'_se'] for v in r],fmt='o-',ms=3,capsize=2,label=name)
        ax.set(xlabel='Temperature T',ylabel=label); ax.legend()
        fig.savefig(out/(file+'.png'),dpi=200); plt.close(fig)
    final=[v for v in rows if np.isclose(v['T'],.3)]
    fig,ax=plt.subplots(figsize=(6.4,4.4),layout='constrained')
    for key,shift,label in [('h_rms',-.12,'H beads'),('p_rms',.12,'P beads')]:
        idx=[i for i,v in enumerate(final) if np.isfinite(v[key])]
        ax.errorbar(np.array(idx)+shift,[final[i][key] for i in idx],yerr=[final[i][key+'_se'] for i in idx],fmt='o',capsize=4,label=label)
    ax.set_xticks(range(4),list(SEQUENCES)); ax.legend()
    ax.set(ylabel='RMS distance from whole-chain center of mass',title='T = 0.3')
    fig.savefig(out/'hp_radial_distances.png',dpi=200); plt.close(fig)
    fig,axs=plt.subplots(4,runs,figsize=(2.8*runs+.6,10.5),squeeze=False,layout='constrained')
    idx=np.arange(16)
    for i,name in enumerate(SEQUENCES):
        for j,(p,seed) in enumerate(maps[name]):
            ax=axs[i,j]
            p=np.ma.masked_where(abs(idx[:,None]-idx[None,:])<2,p)
            im=ax.imshow(p,origin='lower',vmin=0,vmax=1,cmap='viridis',extent=(.5,16.5,.5,16.5),interpolation='nearest')
            ax.set_title(f'{name} | run {j+1}',fontsize=9)
            ax.set_xticks([1,4,8,12,16]); ax.set_yticks([1,4,8,12,16])
            if i==3: ax.set_xlabel('Bead j')
            if j==0: ax.set_ylabel('Bead i')
    fig.colorbar(im,ax=axs,label='Contact probability',shrink=.75)
    fig.suptitle('Independent contact maps at T = 0.3')
    fig.savefig(out/'contact_maps.png',dpi=200); plt.close(fig)


def frame_features(frames):
    n=frames.shape[1]; i,j=np.triu_indices(n,k=1)
    d=np.linalg.norm(frames[:,i]-frames[:,j],axis=-1)
    return d,d[:,j-i>=2]<1.5


def pair_metrics(da,ca,db,cb):
    inter=np.count_nonzero(ca&cb,axis=1)
    union=np.count_nonzero(ca|cb,axis=1)
    q=np.full(len(union),np.nan)
    np.divide(inter,union,out=q,where=union>0)
    return q,np.sqrt(np.mean((da-db)**2,axis=1))


def finite_mean(a):
    a=np.asarray(a); a=a[np.isfinite(a)]
    return a.mean() if len(a) else np.nan


def group_jackknife(records,nruns,kind,index):
    def mean(rec):
        return finite_mean([r[index] for r in rec])
    full=mean(records)
    loo=np.array([mean([r for r in records if k not in r[:2]]) for k in range(nruns)])
    valid=all(np.isfinite(r[index]) for r in records)
    return (full if valid else np.nan), float(jk_error(loo)) if valid and np.all(np.isfinite(loo)) else np.nan


def structural_analysis(frames,chains,stride,pairs,rng,name,T):
    features=[frame_features(x) for x in frames]
    nr=len(frames); within=[]; between=[]; rows=[]; raw={}
    min_lags=[]; flags=[]
    for k,((d,c),s) in enumerate(zip(features,chains)):
        ts=[tau_int(s[:,i]) for i in (0,1,2)]
        for col in c.T:
            if np.any(col!=col[0]): ts.append(tau_int(col)*stride)
        for col in d.T:
            if np.ptp(col)>0: ts.append(tau_int(col)*stride)
        finite=[t for t in ts if np.isfinite(t)]
        lag=max(1,int(np.ceil(10*max(finite,default=.5)/stride)))
        min_lags.append(lag)
        m=len(d)
        if np.all(c==c[0]): flags.append('constant_contact_history')
        if lag>=m or m-lag<5: flags.append('insufficient_within_lag')
        if lag<m and m-lag>=5:
            first=np.arange(m-lag)
            weights=(m-lag-first).astype(float); weights/=weights.sum()
            a=rng.choice(first,size=pairs,p=weights)
            b=rng.integers(a+lag,m)
            q,dr=pair_metrics(d[a],c[a],d[b],c[b])
        else: q=dr=np.array([],dtype=float)
        raw[f'within_{k+1}_q']=q; raw[f'within_{k+1}_drmsd']=dr
        row=dict(sequence=name,T=T,kind='within',run_a=k+1,run_b=k+1,min_lag_sweeps=lag*stride,comparisons=len(q),valid_q=int(np.isfinite(q).sum()),empty_union_fraction=float(np.mean(~np.isfinite(q))) if len(q) else np.nan,mean_q=finite_mean(q),mean_drmsd=finite_mean(dr))
        rows.append(row); within.append((k,k,row['mean_q'],row['mean_drmsd']))
    for a in range(nr):
        for b in range(a+1,nr):
            da,ca=features[a]; db,cb=features[b]
            ia=rng.integers(len(da),size=pairs); ib=rng.integers(len(db),size=pairs)
            q,dr=pair_metrics(da[ia],ca[ia],db[ib],cb[ib])
            raw[f'between_{a+1}_{b+1}_q']=q; raw[f'between_{a+1}_{b+1}_drmsd']=dr
            row=dict(sequence=name,T=T,kind='between',run_a=a+1,run_b=b+1,min_lag_sweeps=0,comparisons=len(q),valid_q=int(np.isfinite(q).sum()),empty_union_fraction=float(np.mean(~np.isfinite(q))),mean_q=finite_mean(q),mean_drmsd=finite_mean(dr))
            rows.append(row); between.append((a,b,row['mean_q'],row['mean_drmsd']))
    summary=dict(sequence=name,T=T,frames_per_run=len(frames[0]),snapshot_stride=stride,max_within_lag_sweeps=max(min_lags)*stride,structural_diagnostics=';'.join(sorted(set(flags))))
    for kind,recs in [('within',within),('between',between)]:
        for metric,idx in [('q',2),('drmsd',3)]:
            summary[f'{kind}_{metric}'],summary[f'{kind}_{metric}_se']=group_jackknife(recs,nr,kind,idx)
        summary[f'{kind}_empty_union_fraction']=finite_mean([r['empty_union_fraction'] for r in rows if r['kind']==kind])
    return summary,rows,raw


def response_analysis(chains,types,T,block,name):
    def estimate_response(m):
        e,r,h,er,eh,e2=np.moveaxis(m,-1,0)
        return np.stack([(er-e*r)/(2*T*T*np.sqrt(r)),(eh-e*h)/(T*T), (e2-e*e)/(len(types)*T*T)],axis=-1)
    mats=[]
    for s in chains:
        e,r,h=s[:,:3].T
        a=np.column_stack((e,r,h,e*r,e*h,e*e))
        B=len(a)//block
        mats.append(a[:B*block].reshape(B,block,6).mean(axis=1))
    mats=np.asarray(mats); R,B,_=mats.shape; flat=mats.reshape(-1,6)
    flags=[]
    for s in chains:
        e,r,h=s[:,:3].T
        for v in ((e-e.mean())*(r-r.mean()),(e-e.mean())*(h-h.mean())):
            t=tau_int(v)
            if np.isfinite(t) and block<10*t: flags.append('short_response_blocks')
    v=estimate_response(flat.mean(axis=0))
    eb=jk_error(estimate_response((flat.sum(axis=0)-flat)/(len(flat)-1)))
    rm=mats.mean(axis=1)
    er=jk_error(estimate_response((rm.sum(axis=0)-rm)/(R-1)))
    row=dict(sequence=name,T=T,response_diagnostics=';'.join(sorted(set(flags))))
    for k,a,b in zip(('d_rg_rms_dT','d_hh_dT','cv_per_bead'),v,np.maximum(eb,er)):
        row[k]=a; row[k+'_se']=b
    return row


def shape_values(frames,types):
    x=frames-frames.mean(axis=1,keepdims=True)
    S=np.einsum('f ia,f ib->fab',x,x)/x.shape[1]
    tr=np.trace(S,axis1=1,axis2=2)
    kappa=np.clip(1.5*np.sum(S*S,axis=(1,2))/tr**2-.5,0,1)
    h=x[:,types==1]; fh=h.shape[1]/x.shape[1]; fp=1-fh
    hc=h.mean(axis=1); hterm=fh*np.mean(np.sum((h-hc[:,None])**2,axis=-1),axis=1)
    if fp:
        p=x[:,types==0]; pc=p.mean(axis=1)
        pterm=fp*np.mean(np.sum((p-pc[:,None])**2,axis=-1),axis=1)
        sep=fh*fp*np.sum((hc-pc)**2,axis=1)
    else: pterm=np.zeros(len(x)); sep=pterm.copy()
    return np.column_stack((kappa,hterm,pterm,sep,tr))


def shape_analysis(frames,types,name,T):
    vals=np.array([shape_values(x,types).mean(axis=0) for x in frames]); n=len(vals)
    v=vals.mean(axis=0); se=vals.std(axis=0,ddof=1)/np.sqrt(n)
    row=dict(sequence=name,T=T)
    for k,a,b in zip(('shape_anisotropy','H_internal_contribution','P_internal_contribution','HP_separation_contribution','rg2_snapshot'),v,se):
        row[k]=a; row[k+'_se']=b
    return row


def structural_self_test():
    rng=np.random.default_rng(11); x=rng.normal(size=(3,16,3)); d,c=frame_features(x)
    assert d.shape==(3,120) and c.shape==(3,105)
    q,r=pair_metrics(d,c,d,c); np.testing.assert_allclose(q,1); np.testing.assert_allclose(r,0)
    rot=np.linalg.qr(rng.normal(size=(3,3)))[0]
    dr,cr=frame_features(x@rot+5); np.testing.assert_allclose(dr,d,atol=1e-12); np.testing.assert_array_equal(cr,c)
    q,r=pair_metrics(np.zeros((1,2)),np.array([[True,True,False]]),np.ones((1,2)),np.array([[True,False,True]])); np.testing.assert_allclose(q,1/3); np.testing.assert_allclose(r,1)
    q,_=pair_metrics(d[:1],np.zeros_like(c[:1]),d[:1],np.zeros_like(c[:1])); assert np.isnan(q[0])
    for seq in SEQUENCES.values():
        sv=shape_values(x,bead_types(seq)); np.testing.assert_allclose(sv[:,1:4].sum(axis=1),sv[:,4]); assert np.all((sv[:,0]>=0)&(sv[:,0]<=1))
    rod=straight_chain(16)[None]; np.testing.assert_allclose(shape_values(rod,bead_types('H'*16))[0,0],1)
    f=[rng.normal(size=(200,16,3)) for _ in range(3)]
    chains=[rng.normal(size=(200,5)) for _ in f]
    summary,rows,raw=structural_analysis(f,chains,1,50,rng,'synthetic',.3)
    assert len(rows)==6 and all(r['comparisons']==50 for r in rows)
    assert np.isfinite(summary['within_q']) and np.isfinite(summary['between_q_se'])
    print('PASS: contact overlap, dRMSD, rigid transformation invariance, empty contacts, shape decomposition, rod anisotropy and pair analysis.')


def extension_plots(out,structural,responses,shapes,temperatures,nruns):
    import matplotlib.pyplot as plt
    def series(ax,rows,key,label):
        for name in SEQUENCES:
            a=sorted([r for r in rows if r['sequence']==name],key=lambda r:r['T'])
            y=np.array([r[key] for r in a]); e=np.array([r[key+'_se'] for r in a]); t=np.array([r['T'] for r in a])
            ax.plot(t,y,'o-',ms=3,label=name)
            good=np.isfinite(y)&np.isfinite(e)
            if np.any(good): ax.errorbar(t[good],y[good],yerr=e[good],fmt='none',capsize=2,color=ax.lines[-1].get_color())
        ax.set(xlabel='Temperature T',ylabel=label); ax.legend(fontsize=8)
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=200); plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for a,key,label in zip(ax.flat,('within_q','between_q','within_drmsd','between_drmsd'),('Within-run contact overlap Q','Between-run contact overlap Q','Within-run dRMSD','Between-run dRMSD')): series(a,structural,key,label)
    for a in ax[0]: a.set_ylim(0,1.05)
    fig.suptitle('Structural ordering versus temperature (replica jackknife SE)'); save(fig,'structural_order_vs_T')
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True,sharey=True)
    fig2,axs2=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True)
    for (name,seq),ax,ax2 in zip(SEQUENCES.items(),axs.flat,axs2.flat):
        with np.load(out/f'{seq}_similarity_T0.3.npz') as z:
            for kind,color in [('within','C0'),('between','C1')]:
                keys=[k for k in z.files if k.startswith(kind) and k.endswith('_q')]
                q=np.concatenate([z[k] for k in keys]); d=np.concatenate([z[k[:-2]+'_drmsd'] for k in keys]); good=np.isfinite(q)&np.isfinite(d)
                ax.scatter(q[good],d[good],s=7,alpha=.18,label=kind,color=color,rasterized=True)
                if good.any(): ax2.hist(q[good],bins=np.linspace(0,1,21),density=True,histtype='step',linewidth=2,label=kind,color=color)
                else: ax2.plot([],[],label=f'{kind} (unavailable)',color=color)
            ax.set(title=name,xlabel='Contact overlap Q',ylabel='dRMSD'); ax.set_xlim(0,1.02); ax.legend()
            ax2.set(title=name,xlabel='Contact overlap Q',ylabel='Probability density'); ax2.legend()
    fig.suptitle('Structural similarity at T = 0.3'); save(fig,'similarity_scatter_T0.3')
    fig2.suptitle('Within- and between-run overlap at T = 0.3'); save(fig2,'overlap_distributions_T0.3')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    series(ax[0],responses,'d_rg_rms_dT',r'$d\sqrt{\langle R_g^2\rangle}/dT$'); series(ax[1],responses,'d_hh_dT',r'$d\langle n_{HH}\rangle/dT$'); save(fig,'collapse_responses')
    fig,ax=plt.subplots(figsize=(6.5,4.5),layout='constrained'); series(ax,shapes,'shape_anisotropy',r'Relative shape anisotropy $\kappa^2$'); ax.set_ylim(0,1.02); save(fig,'shape_anisotropy')
    fig,ax=plt.subplots(figsize=(6.5,4.5),layout='constrained'); vals=[r for r in shapes if np.isclose(r['T'],.3)]; bottom=np.zeros(len(vals))
    for key,label in [('H_internal_contribution','H internal size'),('P_internal_contribution','P internal size'),('HP_separation_contribution','H/P separation')]:
        y=np.array([r[key] for r in vals]); ax.bar(range(len(vals)),y,bottom=bottom,label=label); bottom+=y
    ax.errorbar(range(len(vals)),bottom,yerr=[r['rg2_snapshot_se'] for r in vals],fmt='none',color='black',capsize=4)
    ax.set_xticks(range(len(vals)),[r['sequence'] for r in vals]); ax.set(ylabel=r'Contribution to $\langle R_g^2\rangle$',title='Size decomposition at T = 0.3'); ax.legend(); save(fig,'hp_size_decomposition')
    with (out/'temperature_scan.csv').open() as f: scan=list(csv.DictReader(f))
    sat=[]
    for r in scan:
        typ=bead_types(SEQUENCES[r['sequence']]); i,j=np.triu_indices(len(typ),k=2); eligible=int(np.sum(typ[i]*typ[j])); sat.append(dict(sequence=r['sequence'],T=float(r['T']),eligible_hh_pairs=eligible,saturation=float(r['hh_contacts'])/eligible,saturation_se=float(r['hh_contacts_se'])/eligible))
    save_csv(out/'contact_saturation.csv',sat)
    fig,ax=plt.subplots(figsize=(6.5,4.5),layout='constrained'); series(ax,sat,'saturation','Fraction of eligible H-H pairs in contact'); save(fig,'contact_saturation')
    # Reference selected ONLY from run 1 at .3; all other runs are held out.
    # One fixed reference per sequence, same reference at every temperature.
    landscape_rows=[]
    for name,seq in SEQUENCES.items():
        with np.load(out/f'{seq}_T0.3_run1_frames.npz') as z:
            k=int(np.argmin(z['energy'])); ref=z['frames'][k]; ref_u=float(z['energy'][k]); ref_sweep=int(z['sweep'][k])
        _,cref=frame_features(ref[None]); np.savez_compressed(out/f'{seq}_reference.npz',x=ref,energy=ref_u,sweep=ref_sweep,T=.3,run=1)
        data=[]; selected=[t for t in (.3,1.,4.) if t in temperatures]
        for T in selected:
            rg=[]; qs=[]
            for r in range(2,nruns+1):
                with np.load(out/f'{seq}_T{T:g}_run{r}_frames.npz') as z: x=z['frames']
                d,c=frame_features(x); q,_=pair_metrics(d,c,d,np.broadcast_to(cref,c.shape)); rg.extend(np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=1))); qs.extend(q)
            data.append((T,np.asarray(rg),np.asarray(qs)))
        xmin=min(r.min() for _,r,_ in data); xmax=max(r.max() for _,r,_ in data)
        xe=np.linspace(max(0,xmin-.05),xmax+.05,26); ye=np.linspace(0,1,21)
        fig,axs=plt.subplots(1,len(data),figsize=(4*len(data),4),layout='constrained',squeeze=False,sharex=True,sharey=True)
        fields=[]
        for T,r,q in data:
            mask=np.isfinite(q); counts,_,_=np.histogram2d(r[mask],q[mask],bins=(xe,ye)); F=np.full_like(counts,np.nan); good=counts>0
            if good.any(): F[good]=-T*np.log(counts[good]/counts.max())
            fields.append((counts,F)); landscape_rows.append(dict(sequence=name,T=T,reference_T=.3,reference_run=1,reference_sweep=ref_sweep,reference_energy=ref_u,held_out_frames=len(q),valid_q=int(mask.sum()),populated_bins=int(good.sum())))
        vmax=max([np.nanmax(F) for _,F in fields if np.isfinite(F).any()],default=1); vmax=max(vmax,1e-9)
        for (T,r,q),(counts,F),ax in zip(data,fields,axs[0]):
            im=ax.pcolormesh(xe,ye,np.ma.masked_invalid(F.T),vmin=0,vmax=vmax,cmap='viridis',shading='flat'); ax.set(title=f'T = {T:g}',xlabel='Instantaneous Rg',ylabel='Overlap with reference Q')
            np.savez_compressed(out/f'{seq}_landscape_T{T:g}.npz',counts=counts,F=F,rg_edges=xe,q_edges=ye)
        fig.colorbar(im,ax=axs,label='Projected F - min(F) (energy units)'); fig.suptitle(f'{name}: held-out runs, low-energy reference from run 1'); save(fig,f'landscape_{seq}')
    save_csv(out/'landscape_metadata.csv',landscape_rows)
    peaks=[]
    for name in SEQUENCES:
        rr=[r for r in responses if r['sequence']==name]
        for key in ('d_rg_rms_dT','d_hh_dT','cv_per_bead'):
            r=max(rr,key=lambda r:abs(r[key]) if key=='d_hh_dT' else r[key]); peaks.append(dict(sequence=name,observable=key,grid_peak_T=r['T'],value=r[key],at_grid_boundary=r['T'] in (min(temperatures),max(temperatures))))
    save_csv(out/'crossover_candidates.csv',peaks)


def self_test():
    rng=np.random.default_rng(123); maxerr=0.
    for seq in SEQUENCES.values():
        types=bead_types(seq)
        def reference(x):
            b=np.linalg.norm(np.diff(x,axis=0),axis=1)
            i,j=np.triu_indices(len(x),k=2); r=np.linalg.norm(x[i]-x[j],axis=1)
            return K*np.sum((b-R0)**2)+4*np.sum(r**-12-types[i]*types[j]*r**-6)
        for _ in range(50):
            x=straight_chain(16)+rng.normal(0,.1,(16,3)); i=rng.integers(16)
            y=x.copy(); y[i]+=rng.normal(0,.1,3)
            np.testing.assert_allclose(energy(x,types),reference(x),atol=1e-12)
            du=local_energy(y,i,types)-local_energy(x,i,types)
            exact=reference(y)-reference(x)
            np.testing.assert_allclose(du,exact,atol=1e-10,rtol=1e-10)
            maxerr=max(maxerr,abs(du-exact))
        s,acc,x,p,drift,frames=metropolis(straight_chain(16),types,.8,200,1000,.1,91,True)
        assert 0<acc<=1 and drift<1e-7
        np.testing.assert_allclose(s[-1,0],reference(x),atol=1e-7)
        rg2,h2,p2=radial_observables(x,types)
        np.testing.assert_allclose(s[-1,1],rg2)
        np.testing.assert_allclose(rg2,(types.sum()*h2+(16-types.sum())*p2)/16)
        np.testing.assert_allclose(p,p.T)
        assert np.all((p>=0)&(p<=1)) and np.all(np.diag(p,1)==0) and np.all(np.diag(p)==0)
        np.testing.assert_allclose(s[:,2].mean(),np.triu(p*np.outer(types,types),k=2).sum())
        np.testing.assert_array_equal(s,metropolis(straight_chain(16),types,.8,200,1000,.1,91,True)[0])
    structural_self_test()
    print(f'PASS: 200 energy-difference tests, max error {maxerr:.3g}; contact, radial, energy tracking and seed tests.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--burn',type=int,default=100_000)
    parser.add_argument('--sweeps',type=int,default=500_000)
    parser.add_argument('--runs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=142)
    parser.add_argument('--step-scale',type=float,default=.1)
    parser.add_argument('--output',type=Path,default=Path('problem_d_extended_results'))
    parser.add_argument('--save-raw',action='store_true')
    parser.add_argument('--snapshot-stride',type=int,default=100,help='Save one centered configuration every N production sweeps')
    parser.add_argument('--pairs',type=int,default=1000,help='Random comparisons per run or run pair')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    if args.test: self_test(); return
    temperatures=TEMPERATURES
    if args.quick:
        args.burn,args.sweeps=200,1000; temperatures=[.2,.3,1.,4.]
        args.snapshot_stride=min(args.snapshot_stride,10)
        if args.output==Path('problem_d_extended_results'): args.output=Path('problem_d_extended_quick_results')
        print('QUICK MODE: software test only, not equilibrium data.')
    if args.snapshot_stride<1 or args.snapshot_stride>=args.sweeps or args.pairs<10:
        parser.error('Require 1 <= snapshot stride < sweeps and pairs >=10')
    if args.runs<3 or args.burn<0 or args.sweeps<100 or args.step_scale<=0 or args.seed<0:
        parser.error('Require runs>=3, burn>=0, sweeps>=100, positive step scale and nonnegative seed')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    seeds=iter([int(s.generate_state(1)[0]) for s in np.random.SeedSequence(args.seed).spawn(4*args.runs*len(temperatures))])
    structural_rows, pair_rows, response_rows, shape_rows=[],[],[],[]
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,2026]))
    rows,run_rows,diffs=[],[],[]; maps={name:[] for name in SEQUENCES}
    for name,seq in SEQUENCES.items():
        types=bead_types(seq)
        # Each independently seeded replica cools from T=4 using its own state.
        states=[straight_chain(16) for _ in range(args.runs)]
        for T in sorted(temperatures,reverse=True):
            step=args.step_scale*np.sqrt(T); collect=bool(np.isclose(T,.3))
            chains,accs,frame_runs=[],[],[]
            for r in range(args.runs):
                seed=next(seeds)
                s,acc,states[r],p,drift,frames=metropolis(states[r],types,T,args.burn,args.sweeps,step,seed,collect,args.snapshot_stride)
                frame_runs.append(frames)
                np.savez_compressed(out/f"{seq}_T{T:g}_run{r+1}_frames.npz", frames=frames, sweep=np.arange(0,args.sweeps,args.snapshot_stride)+1, energy=s[::args.snapshot_stride,0], seed=seed)
                if drift>1e-6 or not np.all(np.isfinite(s)):
                    raise RuntimeError(f'Energy tracking/numerical error: {name}, T={T}, drift={drift}')
                chains.append(s); accs.append(acc)
                v=estimate(moments(s),T,16)
                if 'P' not in seq: v[4]=np.nan
                row=dict(sequence=name,T=T,run=r+1,seed=seed,acceptance=acc,tau_rg2=tau_int(s[:,1]),energy_drift=drift)
                row.update(dict(zip(KEYS,v))); run_rows.append(row)
                if collect: maps[name].append((p,seed))
                if args.save_raw: np.savez_compressed(out/f'{seq}_T{T:g}_run{r+1}.npz',samples=s,final_x=states[r],seed=seed)
            v,se,eb,er,tau,block,B,flags=summarize(chains,types,T)
            row=dict(sequence=name,T=T,runs=args.runs,burn=args.burn,sweeps=args.sweeps,step=step,acceptance=np.mean(accs),max_tau=tau,block_size=block,blocks_per_run=B,diagnostics=flags)
            for k,a,b,c,d in zip(KEYS,v,se,eb,er): row.update({k:a,k+'_se':b,k+'_block_se':c,k+'_run_se':d})
            rows.append(row)
            sr,pr,pair_data=structural_analysis(frame_runs,chains,args.snapshot_stride,args.pairs,rng,name,T)
            structural_rows.append(sr); pair_rows.extend(pr)
            if collect: np.savez_compressed(out/f"{seq}_similarity_T0.3.npz",**pair_data)
            response_rows.append(response_analysis(chains,types,T,block,name))
            shape_rows.append(shape_analysis(frame_runs,types,name,T))
            save_csv(out/"structural_order.csv",structural_rows); save_csv(out/"structural_pairs.csv",pair_rows)
            save_csv(out/"collapse_responses.csv",response_rows); save_csv(out/"shape_decomposition.csv",shape_rows)
            print(f'{name:8s} T={T:.2f} Rg={v[0]:.3f} +/- {se[0]:.3f} Cv/N={v[1]:.3f} HH={v[2]:.2f} acc={np.mean(accs):.2f} {flags}',flush=True)
            if collect:
                np.savez_compressed(out/f'{seq}_contact_maps_T0.3.npz',maps=np.stack([p for p,seed in maps[name]]),seeds=[seed for p,seed in maps[name]])
                idx=np.triu_indices(16,k=2)
                for a in range(args.runs):
                    for b in range(a+1,args.runs):
                        d=(maps[name][a][0]-maps[name][b][0])[idx]
                        diffs.append(dict(sequence=name,run_a=a+1,run_b=b+1,map_rms_difference=np.sqrt(np.mean(d*d))))
            save_csv(out/'temperature_scan.csv',rows); save_csv(out/'per_run.csv',run_rows)
    save_csv(out/'radial_distances_T0.3.csv',[r for r in rows if np.isclose(r['T'],.3)])
    save_csv(out/'contact_map_differences.csv',diffs)
    plots(out,rows,maps,args.runs)
    extension_plots(out,structural_rows,response_rows,shape_rows,temperatures,args.runs)
    print(f'Results saved in {out.resolve()}. Inspect diagnostics and independent maps; no flag does not prove convergence.')


if __name__=='__main__': main()
