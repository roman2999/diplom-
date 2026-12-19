import argparse
import copy
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from scipy.stats import spearmanr
from simulate import build, dump
from model import DKCredit, tensors

def evaluate(y, score, di, dhat):
    p=1/(1+np.exp(-np.clip(score,-40,40)))
    return {"ap":float(average_precision_score(y,p)),"auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p)),"logloss":float(log_loss(y,p,labels=[0,1])),"di_spearman":float(spearmanr(di,dhat).statistic),"di_rmse_firms":float(np.sqrt(np.mean((di-dhat)**2)))}

def train_variant(data, variant, epochs, seed, out):
    tmax,n=data["y"].shape
    train_end=tmax-20
    val_end=tmax-12
    d=tensors(data,train_end)
    torch.manual_seed(seed+10000)
    model=DKCredit(variant)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0005)
    mask=d["mask"][:train_end]
    y=d["y"][:train_end][mask]
    di=d["di"][:train_end][mask]
    di_scale=max(float(di.std()),1.)
    prevalence=float(y.mean())
    w=min(12.,max(1.,.12/max(prevalence,1e-5)))
    correction=np.log(w)
    best=None
    best_ap=-1.
    best_epoch=0
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        opt.zero_grad()
        logits,impact=model(d,train_end)
        loss=F.binary_cross_entropy_with_logits(logits[mask],y,pos_weight=torch.tensor(w))+.10*F.mse_loss(impact[mask],di/di_scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        model.eval()
        with torch.no_grad():
            logit,ih=model(d,val_end)
            vm=d["mask"][train_end:val_end]
            ap=average_precision_score(d["y"][train_end:val_end][vm].numpy(),logit[train_end:val_end][vm].numpy())
        history.append({"epoch":epoch,"train_loss":float(loss),"val_ap":float(ap)})
        if ap>best_ap:
            best_ap=ap
            best_epoch=epoch
            best=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=7 and epoch>=12:
            break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        logits,impact=model(d,tmax)
        mask=d["mask"][val_end:]
        yy=d["y"][val_end:][mask].numpy()
        score=logits[val_end:][mask].numpy()-correction
        it=d["di"][val_end:][mask].numpy()
        ih=impact[val_end:][mask].numpy()*di_scale
        metrics=evaluate(yy,score,it,ih)
        quarter_metrics=[]
        for t in range(val_end,tmax):
            m=d["mask"][t]
            yq=d["y"][t,m].numpy()
            pq=torch.sigmoid(logits[t,m]-correction).numpy()
            quarter_metrics.append({"quarter":t,"n":int(m.sum()),"events":int(yq.sum()),"ap":float(average_precision_score(yq,pq)) if yq.sum()>0 else None})
    metrics.update({"model":variant,"seed":seed,"strength":data["strength"],"train_events":int(y.sum()),"val_events":int(d["y"][train_end:val_end].sum()),"test_events":int(yy.sum()),"test_rows":len(yy),"test_prevalence":float(yy.mean()),"val_ap":best_ap,"best_epoch":best_epoch,"epochs_run":epoch,"parameters":sum(p.numel() for p in model.parameters()),"train_positive_weight":w,"test_initial":sum(data["initial_count"][val_end:]),"test_cascade":sum(data["cascade_count"][val_end:]),"history":history,"quarter_metrics":quarter_metrics})
    base=str(data["strength"]).replace(".","p")+"_"+str(seed)+"_"+variant
    np.savez_compressed(out/(base+"_pred.npz"),y=yy,score=score,di=it,di_hat=ih,quarter=np.repeat(np.arange(val_end,tmax),d["mask"][val_end:].sum(1).numpy()))
    (out/(base+".json")).write_text(json.dumps(metrics,indent=2)+"\n")
    print({k:v for k,v in metrics.items() if k not in ("history","quarter_metrics")},flush=True)
    return metrics

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=13)
    p.add_argument("--strength",type=float,default=.75)
    p.add_argument("--n",type=int,default=1600)
    p.add_argument("--quarters",type=int,default=48)
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--models",nargs="+",default=["M0","M3","M4","M5"])
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--save-panel",action="store_true")
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=True)
    c=json.loads(Path(__file__).with_name("calibration.json").read_text())
    data=build(c,args.seed,args.strength,args.n,args.quarters)
    summary={k:data[k] for k in ("seed","strength","initial_count","cascade_count","edge_count")}
    summary.update({"firms":args.n,"quarters":args.quarters,"rows":int(data["mask"].sum()),"defaults":int(data["y"].sum()),"train_events":int(data["y"][:-20].sum()),"val_events":int(data["y"][-20:-12].sum()),"test_events":int(data["y"][-12:].sum())})
    label=str(args.strength).replace(".","p")+"_"+str(args.seed)
    (args.out/("panel_"+label+".json")).write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
    if args.save_panel:
        dump(data,args.out/("panel_"+label+".npz"))
    for model in args.models:
        train_variant(data,model,args.epochs,args.seed,args.out)
if __name__=="__main__":
    main()
