import json
from pathlib import Path
import numpy as np
from scipy.special import expit, ndtr

def sample_targets(rng, group, hub, sources):
    n = len(group)
    p = hub/hub.sum()
    dst = rng.choice(n, len(sources), p=p)
    within = rng.random(len(sources)) < .65
    members = {g:np.flatnonzero(group==g) for g in np.unique(group)}
    for i in np.flatnonzero(within):
        m = members[group[sources[i]]]
        candidates = m[m!=sources[i]]
        if len(candidates):
            dst[i] = rng.choice(candidates)
    return np.where(dst==sources, (dst+1)%n, dst)

def cascade(seed, src, dst, weight, buffer):
    failed = seed.copy()
    new = failed.copy()
    losses = np.zeros(len(failed))
    while new.any():
        e = new[src] & ~failed[dst]
        losses += np.bincount(dst[e], weight[e], minlength=len(failed))
        new = (losses >= buffer) & ~failed
        failed |= new
    return failed

def impacts(n, src, dst, weight, buffer, alive):
    adj = [[] for _ in range(n)]
    for i,j,w in zip(src,dst,weight):
        adj[i].append((j,w))
    impact = np.zeros(n, np.float32)
    for seed in np.flatnonzero(alive):
        failed = {int(seed)}
        frontier = [int(seed)]
        loss = {}
        while frontier:
            i = frontier.pop()
            for j,w in adj[i]:
                if j not in failed:
                    loss[j] = loss.get(j,0.)+w
                    if loss[j] >= buffer[j]:
                        failed.add(j)
                        frontier.append(j)
        impact[seed] = len(failed)-1
    return impact

def build(calibration, seed, strength, n=1200, tmax=48):
    rng = np.random.default_rng(seed)
    c = calibration
    corr = np.array(c["gaussian_rank_correlation"])
    base = rng.multivariate_normal(np.zeros(6),corr,n)
    sectors = rng.choice(len(c["sector_counts"]), n, p=np.array(list(c["sector_counts"].values()))/sum(c["sector_counts"].values()))
    group = np.zeros(n,dtype=int)
    g = 0
    for sector in np.unique(sectors):
        members = rng.permutation(np.flatnonzero(sectors==sector))
        for chunk in np.array_split(members,max(1,round(len(members)/6))):
            group[chunk] = g
            g += 1
    hub = np.clip(rng.lognormal(0,1.05,n),.15,25)
    sector_effect = rng.normal(0,.28,len(c["sector_counts"]))
    group_effect = rng.normal(0,.25,int(group.max())+1)
    source = np.repeat(np.arange(n),rng.choice([0,1,2,3,4,5],n,p=[.06,.22,.30,.25,.12,.05]))
    dest = sample_targets(rng,group,hub,source)
    weights = np.clip(rng.lognormal(np.log(.07),.70,len(source)),.013,.28)
    eq_src = np.repeat(np.arange(n),2)
    eq_dst = np.empty_like(eq_src)
    for g in np.unique(group):
        members = np.flatnonzero(group==g)
        for i in np.flatnonzero(group[eq_src]==g):
            candidates=members[members!=eq_src[i]]
            eq_dst[i]=rng.choice(candidates) if len(candidates) else eq_src[i]
    keep=eq_src!=eq_dst
    eq_src,eq_dst=eq_src[keep],eq_dst[keep]
    ind_src = np.repeat(np.arange(n),2)
    ind_dst = np.empty_like(ind_src)
    for s in np.unique(sectors):
        idx = np.flatnonzero(sectors[ind_src]==s)
        ind_dst[idx] = rng.choice(np.flatnonzero(sectors==s),len(idx))
    ind_dst = np.where(ind_dst==ind_src,(ind_dst+1)%n,ind_dst)
    z = np.zeros((tmax,2))
    innovations = rng.normal(size=(tmax,2))
    for t in range(tmax):
        z[t] = (.45*z[t-1] if t else 0)+innovations[t]*.75
        if rng.random()<.18:
            z[t] += [1.3,.9]
    z = np.clip(z,-2.5,3.0)
    state = base.copy()
    latent = np.empty((tmax+1,n,6))
    for t in range(tmax+1):
        state = .83*state+.17*base+rng.multivariate_normal(np.zeros(6),corr,n)*.23
        latent[t] = state
    uniforms = rng.random((tmax,n))
    q = np.array(c["quantiles"])
    p = np.array(c["probabilities"])
    x = np.stack([np.interp(ndtr(latent[:-1,:,j]),p,q[:,j]) for j in range(6)],axis=-1).astype(np.float32)
    alive = np.ones(n,bool)
    masks,y,di,graphs,events,initial_count,cascade_count,edge_count = [],[],[],[],[],[],[],[]
    for t in range(tmax):
        old_dst,old_w = dest.copy(),weights.copy()
        change = rng.random(len(source)) < (.11 if t else 1.)
        new_dst = sample_targets(rng,group,hub,source[change])
        dest[change] = new_dst
        weights[change] = np.clip(rng.lognormal(np.log(.07),.70,change.sum()),.013,.28)
        valid = alive[source] & alive[dest] & (source!=dest)
        su,sv,w = source[valid],dest[valid],weights[valid]
        su,sv,w = su.astype(np.int64),sv.astype(np.int64),w.astype(np.float32)
        graphs.append([(su,sv,w), (eq_src[alive[eq_src]&alive[eq_dst]],eq_dst[alive[eq_src]&alive[eq_dst]],np.ones((alive[eq_src]&alive[eq_dst]).sum(),np.float32)),(ind_src[alive[ind_src]&alive[ind_dst]],ind_dst[alive[ind_src]&alive[ind_dst]],np.ones((alive[ind_src]&alive[ind_dst]).sum(),np.float32))])
        ev = []
        for a in range(2):
            selected = change & ((np.arange(len(source))%2)==a)
            pos = selected & alive[source] & alive[dest]
            neg = selected & alive[source] & alive[old_dst] & (t>0)
            u=np.r_[source[pos],source[neg]]
            v=np.r_[dest[pos],old_dst[neg]]
            f=np.column_stack([np.r_[weights[pos],old_w[neg]],np.r_[np.ones(pos.sum()),-np.ones(neg.sum())],np.full(len(u),.25+.5*a)]).astype(np.float32)
            ev.append((u,v,f))
        events.append(ev)
        unreported=latent[t+1]
        reported=latent[t]
        risk=.65*unreported[:,1]-.48*unreported[:,2]-.32*unreported[:,3]-.62*unreported[:,4]-.12*unreported[:,0]+sector_effect[sectors]+group_effect[group]
        direct=expit(-6.65+.90*risk+.48*z[t,0]+.25*z[t,1])
        starters=(uniforms[t]<direct)&alive
        reported_fragility=.46*reported[:,1]-.34*reported[:,2]-.31*reported[:,3]-.23*reported[:,4]
        actual_fragility=.46*unreported[:,1]-.34*unreported[:,2]-.31*unreported[:,3]-.23*unreported[:,4]
        buffer=np.clip(.12*np.exp(-.52*actual_fragility),.028,.40)
        known_buffer=np.clip(.12*np.exp(-.52*reported_fragility),.028,.40)
        stress=z[t,0]+.50*z[t,1]
        multiplier=1+strength*np.tanh(stress)
        failed=cascade(starters,su,sv,w*multiplier,buffer)&alive
        masks.append(alive.copy())
        y.append(failed)
        di.append(impacts(n,su,sv,w,known_buffer,alive))
        initial_count.append(int(starters.sum()))
        cascade_count.append(int(failed.sum()-starters.sum()))
        edge_count.append(len(su))
        alive &= ~failed
    return {"x":x,"z":z.astype(np.float32),"y":np.array(y),"mask":np.array(masks),"di":np.array(di),"graphs":graphs,"events":events,"sectors":sectors,"initial_count":initial_count,"cascade_count":cascade_count,"edge_count":edge_count,"seed":seed,"strength":strength}

def dump(data, path):
    d={k:v for k,v in data.items() if k not in ("graphs","events")}
    for t, relations in enumerate(data["graphs"]):
        for k,(u,v,w) in enumerate(relations):
            d[f"g{t}_{k}_src"],d[f"g{t}_{k}_dst"],d[f"g{t}_{k}_w"]=u,v,w
    for t, events in enumerate(data["events"]):
        for k,(u,v,w) in enumerate(events):
            d[f"e{t}_{k}_src"],d[f"e{t}_{k}_dst"],d[f"e{t}_{k}_features"]=u,v,w
    np.savez_compressed(path, **d)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=13)
    p.add_argument("--strength",type=float,default=.75)
    p.add_argument("--n",type=int,default=1200)
    p.add_argument("--quarters",type=int,default=48)
    p.add_argument("--out",type=Path,default=Path("panel.npz"))
    a=p.parse_args()
    d=build(json.loads(Path(__file__).with_name("calibration.json").read_text()),a.seed,a.strength,a.n,a.quarters)
    dump(d,a.out)
    print("rows",d["mask"].sum(),"defaults",d["y"].sum(),"initial",sum(d["initial_count"]),"cascade",sum(d["cascade_count"]),"test",d["y"][-12:].sum(),"mean edges",np.mean(d["edge_count"]),"DI",np.quantile(d["di"],[.5,.9,.99,1]))
