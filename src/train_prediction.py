"""First controlled comparison, no test-set selection."""
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from scipy.stats import spearmanr
from src.prediction_data import dataset
from src.prediction_models import GraphPredictor

OUT=Path("results/prediction")
MODES=("mlp","guarantee","hetero","fs")
SEEDS=(11,22,33)


def tensors(d):
    return {k:torch.from_numpy(v.astype(np.float32)) for k,v in d.items()}


def probs(net,d):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net({k:v[i:i+32] for k,v in d.items()}))
                          for i in range(0,len(d["y"]),32)]).numpy()


def train(mode,seed,train,val):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=GraphPredictor(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    loss=nn.BCEWithLogitsLoss()
    best=float("inf")
    state=None
    for epoch in range(30):
        net.train()
        order=rng.permutation(len(train["y"]))
        for i in range(0,len(order),16):
            batch={k:v[order[i:i+16]] for k,v in train.items()}
            opt.zero_grad()
            l=loss(net(batch),batch["y"])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
        pred=probs(net,val)
        score=float(np.mean((pred-val["y"].numpy())**2))
        if score<best:
            best=score
            state=copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net,best


def metrics(y,p,mask):
    yt,pt=y[mask],p[mask]
    if len(np.unique(yt))!=2:
        raise ValueError("both classes required")
    return dict(ap=float(average_precision_score(yt,pt)),
                auc=float(roc_auc_score(yt,pt)),
                brier=float(np.mean((yt-pt)**2)),
                f1=float(f1_score(yt,pt>=.5,zero_division=0)),
                prevalence=float(yt.mean()))


def report_row(mode,seed,split,d,p):
    y=d["y"]
    row=dict(model=mode,seed=seed,split=split)
    for mask_name,mask in [("all",np.ones_like(y,dtype=bool)),("nonhit",d["nonhit"])]:
        row.update({mask_name+"_"+k:v for k,v in metrics(y,p,mask).items()})
    row["cascade_mae"]=float(np.mean(np.abs(y.mean(1)-p.mean(1))))
    rho=float(spearmanr(y.mean(1),p.mean(1)).statistic)
    row["cascade_spearman"]=rho if np.isfinite(rho) else None
    return row


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    data={s:dataset(s) for s in ("train","val","test","ood")}
    td={s:tensors(d) for s,d in data.items()}
    logistic=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    logistic.fit(data["train"]["x"].reshape(-1,9),data["train"]["y"].ravel())
    rows=[]
    for split in ("test","ood"):
        d=data[split]
        p=logistic.predict_proba(d["x"].reshape(-1,9))[:,1].reshape(d["y"].shape)
        rows.append(report_row("logistic",0,split,d,p))
    for mode in MODES:
        for seed in SEEDS:
            net,val_score=train(mode,seed,td["train"],td["val"])
            for split in ("test","ood"):
                p=probs(net,td[split])
                rows.append(report_row(mode,seed,split,data[split],p))
            print(f"{mode} seed={seed} val_brier={val_score:.6f}",flush=True)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary=[]
    for mode in ("logistic",*MODES):
        for split in ("test","ood"):
            rr=[r for r in rows if r["model"]==mode and r["split"]==split]
            d=dict(model=mode,split=split,reps=len(rr))
            for k in ("all_ap","all_auc","all_brier","all_f1","nonhit_ap",
                      "nonhit_auc","nonhit_brier","nonhit_f1","nonhit_prevalence",
                      "cascade_mae","cascade_spearman"):
                values=[r[k] for r in rr if r[k] is not None]
                d[k]=float(np.mean(values)) if values else None
                d[k+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
            summary.append(d)
    report=dict(counts={s:len(d["y"]) for s,d in data.items()},
                prevalence={s:float(d["y"].mean()) for s,d in data.items()},
                summary=summary)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("PREDICTION_REPORT="+json.dumps(report),flush=True)
    # Table of means across initialization seeds; test and OOD never used for selection.
    lines=[r"\begin{center}",r"\begin{tabular}{llrrrr}",
           r"Модель & Набор & AP & AUC & Brier & MAE \\",r"\hline"]
    for r in summary:
        lines.append(r["model"]+" & "+r["split"]+" & "+
                     " & ".join(f'{r[k]:.3f}' for k in
                                ("nonhit_ap","nonhit_auc","nonhit_brier","cascade_mae"))+
                     r" \\")
    lines += [r"\end{tabular}",r"\end{center}"]
    (OUT/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
