"""Paired factorial stress test; run from repository root."""
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np
from src.generator import generate
from src.contagion import simulate

TOPS = ("preferential","core-periphery")
DEGREES = (2,4,8)
OVERLAPS = (0.1,0.5,0.9)
SEVERITIES = (0,0.5,2,5,10,20)
REPS = 20
N = 100
M = 10
OUT = Path("results/stress")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    raw, summary = [], []
    for ti,di,oi,si in product(range(len(TOPS)),range(len(DEGREES)),
                                range(len(OVERLAPS)),range(len(SEVERITIES))):
        top,deg,over,sev=TOPS[ti],DEGREES[di],OVERLAPS[oi],SEVERITIES[si]
        key=dict(topology=top,degree=deg,overlap=over,severity=sev)
        cell=[]
        for rep in range(REPS):
            # Same seed across overlap and severity; independent across rep.
            seed=int(np.random.SeedSequence([20261216,ti,di,rep]).generate_state(1)[0])
            d=generate(seed,n=N,m=M,degree=deg,overlap=over,
                       topology=top,severity=sev)
            vals=[simulate(**d,guarantees=g,fire_sales=f).risk
                  for g,f in [(False,False),(True,False),(False,True),(True,True)]]
            r00,r10,r01,r11=vals
            row=dict(**key,rep=rep,seed=seed,r00=r00,r10=r10,r01=r01,r11=r11,
                     delta=r11-r10-r01+r00,extra=r11-r10)
            raw.append(row)
            cell.append(row)
        s=dict(**key)
        for k in ("r00","r10","r01","r11","delta","extra"):
            s[k]=float(np.mean([r[k] for r in cell]))
        delta=np.array([r["delta"] for r in cell])
        rng=np.random.default_rng(np.random.SeedSequence([41,ti,di,oi,si]))
        boot=delta[rng.integers(0,REPS,(2000,REPS))].mean(1)
        s["delta_lo"],s["delta_hi"]=map(float,np.quantile(boot,[.025,.975]))
        summary.append(s)
    write_csv(OUT/"scenarios.csv",raw)
    write_csv(OUT/"summary.csv",summary)
    assert max(abs(r["delta"]) for r in raw if r["severity"]==0)<1e-12
    hi=max(summary,key=lambda r:r["delta"])
    lo=min(summary,key=lambda r:r["delta"])
    report=dict(scenarios=len(raw),simulations=4*len(raw),cells=len(summary),
                repetitions=REPS,maximum=hi,minimum=lo,
                positive_cells=sum(r["delta"]>1e-10 for r in summary),
                negative_cells=sum(r["delta"]< -1e-10 for r in summary))
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
    return summary, report


def render(summary, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vmax=max(1e-9,max(abs(r["delta"])*100 for r in summary))
    fig,axes=plt.subplots(2,3,figsize=(10,5.6),layout="constrained")
    for ti,top in enumerate(TOPS):
        for di,deg in enumerate(DEGREES):
            ax=axes[ti,di]
            z=np.array([[next(r["delta"]*100 for r in summary
                               if r["topology"]==top and r["degree"]==deg
                               and r["overlap"]==o and r["severity"]==s)
                          for s in SEVERITIES] for o in OVERLAPS])
            im=ax.imshow(z,origin="lower",aspect="auto",cmap="RdBu_r",
                         vmin=-vmax,vmax=vmax)
            ax.set_xticks(range(len(SEVERITIES)),SEVERITIES)
            ax.set_yticks(range(len(OVERLAPS)),OVERLAPS)
            ax.set_title(f"{top}, d={deg}",fontsize=10)
            ax.set_xlabel("Price impact")
            if di==0: ax.set_ylabel("Common portfolio weight")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Interaction (percentage points)")
    fig.savefig(OUT/"interaction.pdf")
    fig.savefig(OUT/"interaction.png",dpi=160)
    plt.close(fig)
    # Fixed, prespecified slice rather than cherry-picked extreme.
    rows=[r for r in summary if r["topology"]=="core-periphery"
          and r["degree"]==4 and r["overlap"]==.5]
    lines=[r"\begin{center}",r"\begin{tabular}{r|rrrr|r}",
           r"$\beta$ & $R_{00}$ & $R_{10}$ & $R_{01}$ & $R_{11}$ & $\Delta R$ \\",
           r"\hline"]
    for r in rows:
        lines.append(f'{r["severity"]:g} & '+' & '.join(f'{100*r[k]:.2f}' for k in
                    ("r00","r10","r01","r11","delta"))+r" \\")
    lines += [r"\end{tabular}",r"\end{center}",
              r"\begin{center}",
              r"\includegraphics[width=\linewidth]{../results/stress/interaction.pdf}",
              r"\end{center}"]
    (OUT/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    render(*run())
