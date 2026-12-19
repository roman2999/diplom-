import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def tensors(data, train_end):
    x=data["x"].copy()
    mask=data["mask"][:train_end]
    train=x[:train_end][mask]
    lo,hi=np.quantile(train,[.01,.99],axis=0)
    x=np.clip(x,lo,hi)
    mu=x[:train_end][mask].mean(0)
    sd=x[:train_end][mask].std(0).clip(1e-6)
    x=(x-mu)/sd
    z=data["z"]
    z=(z-z[:train_end].mean(0))/z[:train_end].std(0).clip(.01)
    t,n,_=x.shape
    edges=[]
    for k in range(3):
        parts=[(g[k][0]+i*n,g[k][1]+i*n,g[k][2]) for i,g in enumerate(data["graphs"])]
        edges.append(tuple(torch.from_numpy(np.concatenate([a[j] for a in parts])) for j in range(3)))
    events=[[tuple(torch.from_numpy(a) for a in event) for event in row] for row in data["events"]]
    return {"x":torch.from_numpy(x.astype(np.float32)), "z":torch.from_numpy(z.astype(np.float32)), "y":torch.from_numpy(data["y"].astype(np.float32)), "mask":torch.from_numpy(data["mask"]), "di":torch.from_numpy(data["di"]), "edges":edges,"events":events}

class Relation(nn.Module):
    def __init__(self, din,h,guarantee):
        super().__init__()
        self.guarantee=guarantee
        self.proj=nn.Linear(din,h)
        self.att=nn.Linear(2*h+1,1)
        if guarantee:
            self.gate=nn.Sequential(nn.Linear(13,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self, x, edge, rawx, macro, gate_macro):
        u,v,w=edge
        h=self.proj(x)
        weight=torch.log1p(w*10).unsqueeze(-1) if self.guarantee else w.unsqueeze(-1)
        score=F.leaky_relu(self.att(torch.cat([h[u],h[v],weight],-1)).squeeze(-1),.2)
        n=x.shape[0]
        mx=score.new_full((n,),-1e9).scatter_reduce_(0,v,score.detach(),reduce="amax",include_self=True)
        a=(score-mx[v]).exp()
        denom=a.new_zeros(n).index_add(0,v,a)
        a=a/(denom[v]+1e-12)
        if self.guarantee:
            z=macro[v] if gate_macro else torch.zeros_like(macro[v])
            edge_input=torch.cat([weight,rawx[u,1:5],rawx[v,1:5],z,z*weight],-1)
            gate=torch.exp(torch.tanh(self.gate(edge_input).squeeze(-1)))
            a=a*gate*w.sqrt()
        out=h.new_zeros((n,h.shape[1])).index_add(0,v,h[u]*a[:,None])
        return F.elu(out)

class DKCredit(nn.Module):
    def __init__(self,variant,h=16,mem=8,window=4):
        super().__init__()
        self.variant=variant
        self.window=window
        self.mem=mem
        self.event_msg=nn.Sequential(nn.Linear(2*mem+5,mem),nn.Tanh(),nn.Linear(mem,mem))
        self.event_gru=nn.GRUCell(mem,mem)
        self.relations=nn.ModuleList(Relation(8+mem,h,k==0) for k in range(3))
        self.semantic=nn.Sequential(nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1,bias=False))
        self.self_proj=nn.Linear(8+mem,h)
        self.lstm=nn.LSTM(h+mem,h,batch_first=True)
        self.temporal=nn.Sequential(nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1,bias=False))
        self.default=nn.Sequential(nn.Linear(h+2,h),nn.ReLU(),nn.Linear(h,1))
        self.contagion=nn.Sequential(nn.Linear(h+2,h),nn.ReLU(),nn.Linear(h,1))
        nn.init.constant_(self.default[-1].bias,-2.)
    def memory(self,events,t,n,template):
        s=template.new_zeros((n,self.mem))
        last=template.new_full((n,),-1.)
        states=[]
        for q in range(t):
            for b,(u,v,f) in enumerate(events[q]):
                if len(u)==0:
                    continue
                now=q+.25+.5*b
                uu=torch.cat([u,v])
                vv=torch.cat([v,u])
                direction=torch.cat([torch.ones_like(f[:,:1]),-torch.ones_like(f[:,:1])])
                ff=torch.cat([f,f],0)
                gap=torch.log1p(now-last[uu]).unsqueeze(-1)
                m=self.event_msg(torch.cat([s[uu],s[vv],ff,direction,gap],-1))
                aggregate=s.new_zeros(s.shape).index_add(0,uu,m)
                count=s.new_zeros(n).index_add(0,uu,torch.ones_like(uu,dtype=s.dtype))
                proposed=self.event_gru(aggregate/count.clamp_min(1)[:,None],s)
                s=torch.where(count[:,None]>0,proposed,s)
                last=torch.where(count>0,torch.full_like(last,now),last)
            states.append(s)
        return torch.stack(states)
    def forward(self,data,t):
        x=data["x"][:t]
        z=data["z"][:t]
        n=x.shape[1]
        macro=z[:,None,:].expand(t,n,2)
        early=macro if self.variant in ("M4","M5") else torch.zeros_like(macro)
        late=macro if self.variant!="M0" else torch.zeros_like(macro)
        mem=self.memory(data["events"],t,n,x)
        graph_x=torch.cat([x,early,mem],-1).flatten(0,1)
        outs=[]
        for k,layer in enumerate(self.relations):
            u,v,w=data["edges"][k]
            keep=(u<t*n)&(v<t*n)
            out=layer(graph_x,(u[keep],v[keep],w[keep]),x.flatten(0,1),macro.flatten(0,1),self.variant=="M5")
            outs.append(out.reshape(t,n,-1))
        relations=torch.stack(outs,dim=2)
        mask=data["mask"][:t,:,None,None]
        scores=(self.semantic(relations)*mask).sum(1)/mask.sum(1).clamp_min(1)
        beta=scores.softmax(1)
        g=(relations*beta[:,None]).sum(2)+self.self_proj(graph_x).reshape(t,n,-1)
        seq=torch.cat([g,mem],-1)
        padded=torch.cat([seq[:1].expand(self.window-1,-1,-1),seq],0)
        windows=padded.unfold(0,self.window,1).permute(0,1,3,2).reshape(t*n,self.window,-1)
        hidden,_=self.lstm(windows)
        attention=self.temporal(hidden).softmax(1)
        rep=(hidden*attention).sum(1).reshape(t,n,-1)
        # Residual current representation preserves quarter-specific shock information.
        rep=rep+g
        rep=torch.cat([rep,late],-1)
        return self.default(rep).squeeze(-1), F.softplus(self.contagion(rep).squeeze(-1))
