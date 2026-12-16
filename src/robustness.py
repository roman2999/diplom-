"""Fresh paired scenarios comparing full and partial liquidation."""
import json
from itertools import product
from pathlib import Path
import numpy as np
from src.generator import generate
from src.contagion import simulate
from src.stress import TOPS, DEGREES, OVERLAPS, SEVERITIES, write_csv
from src.optimization import benchmark, evaluate, grid_search

OUT=Path("results/robustness")
REPS=20


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw, summary=[],[]
    for ti,di,oi,si in product(range(len(TOPS)),range(len(DEGREES)),
                                range(len(OVERLAPS)),range(len(SEVERITIES))):
        top,deg,over,sev=TOPS[ti],DEGREES[di],OVERLAPS[oi],SEVERITIES[si]
        key=dict(topology=top,degree=deg,overlap=over,severity=sev)
        cell=[]
        for rep in range(REPS):
            seed=int(np.random.SeedSequence([20261217,ti,di,rep]).generate_state(1)[0])
            d=generate(seed,n=100,m=10,degree=deg,overlap=over,topology=top,severity=sev)
            row=dict(**key,rep=rep,seed=seed)
            for mode in ("full","partial"):
                vals=[simulate(**d,guarantees=g,fire_sales=f,liquidation=mode).risk
                      for g,f in [(False,False),(True,False),(False,True),(True,True)]]
                for k,v in zip(("r00","r10","r01","r11"),vals):
                    row[mode+"_"+k]=v
                row[mode+"_delta"]=vals[3]-vals[1]-vals[2]+vals[0]
                row[mode+"_extra"]=vals[3]-vals[1]
            row["gap"]=row["full_delta"]-row["partial_delta"]
            if sev==0:
                assert abs(row["full_delta"])<1e-12 and abs(row["partial_delta"])<1e-12
            raw.append(row)
            cell.append(row)
        s=dict(**key)
        metrics=[k for k in cell[0] if k.startswith(("full_","partial_"))]+["gap"]
        for k in metrics:
            s[k]=float(np.mean([r[k] for r in cell]))
        rng=np.random.default_rng(np.random.SeedSequence([918,ti,di,oi,si]))
        ids=rng.integers(0,REPS,(2000,REPS))
        for k in ("partial_delta","gap"):
            boot=np.array([r[k] for r in cell])[ids].mean(1)
            s[k+"_lo"],s[k+"_hi"]=map(float,np.quantile(boot,[.025,.975]))
        summary.append(s)
    write_csv(OUT/"scenarios.csv",raw)
    write_csv(OUT/"summary.csv",summary)
    focus=next(s for s in summary if s["topology"]=="core-periphery"
               and s["degree"]==2 and s["overlap"]==.9 and s["severity"]==5)
    fixed=[s for s in summary if s["topology"]=="core-periphery"
           and s["degree"]==4 and s["overlap"]==.5]
    train=benchmark()
    hold=benchmark((.04,.06,.09),(9.5,10.5))
    alloc=[]
    for mode,g in product(("full","partial"),(False,True)):
        a=grid_search(train,.25,48,1/3,fire_sales=g,liquidation=mode)
        assert a is not None
        alloc.append(dict(rule=mode,fire_sales=g,cost=a.cost,capital=a.capital.tolist(),
                          train_full=evaluate(train,a.capital,liquidation="full"),
                          train_partial=evaluate(train,a.capital,liquidation="partial"),
                          hold_partial=evaluate(hold,a.capital,liquidation="partial")))
    report=dict(scenarios=len(raw),simulations=8*len(raw),cells=len(summary),
                full_positive=sum(s["full_delta"]>1e-10 for s in summary),
                partial_positive=sum(s["partial_delta"]>1e-10 for s in summary),
                partial_max=max(summary,key=lambda s:s["partial_delta"]),
                focus=focus,allocations=alloc)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained")
    for mode in ("full","partial"):
        ax.plot([s["severity"] for s in fixed],
                [100*s[mode+"_delta"] for s in fixed],marker="o",label=mode)
    ax.axhline(0,color="gray",lw=.8)
    ax.set(xlabel="Price impact",ylabel="Interaction (percentage points)")
    ax.legend()
    fig.savefig(OUT/"comparison.pdf")
    plt.close(fig)
    lines=[r"\begin{center}",r"\begin{tabular}{r|rrrr}",
           r"$\beta$ & $R_{11}^{full}$ & $R_{11}^{part}$ & $\Delta R^{full}$ & $\Delta R^{part}$ \\",
           r"\hline"]
    for s in fixed:
        lines.append(f'{s["severity"]:g} & '+" & ".join(f'{100*s[k]:.2f}' for k in
            ("full_r11","partial_r11","full_delta","partial_delta"))+r" \\")
    lines += [r"\end{tabular}",r"\end{center}",
              r"\includegraphics[width=\linewidth]{../results/robustness/comparison.pdf}"]
    (OUT/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
