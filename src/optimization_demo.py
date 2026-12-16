"""Generate optimization outputs from exact lattice searches."""
import csv
import json
from pathlib import Path
from src.demo import example
from src.optimization import benchmark, evaluate, grid_search

OUT=Path("results/optimization")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    target=1/3
    rows=[]
    for name,scenarios,measure in [
        ("single",[example()],"mean"),
        ("nine_mean",benchmark(),"mean"),
        ("nine_worst",benchmark(),"worst"),
    ]:
        for fire in (False,True):
            a=grid_search(scenarios,.25,48,target,fire,measure)
            assert a is not None
            row=dict(case=name,design_fire_sales=int(fire),cost=a.cost,
                     y1=float(a.capital[0]),y2=float(a.capital[1]),y3=float(a.capital[2]),
                     design_risk=a.risk,
                     full_risk=evaluate(scenarios,a.capital,True,measure),
                     holdout_risk=evaluate(benchmark((.04,.06,.09),(9.5,10.5)),
                                           a.capital,True,measure),
                     evaluated=a.evaluated)
            rows.append(row)
    with (OUT/"allocations.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT/"report.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows))
    lines=[r"\begin{center}",r"\begin{tabular}{llrrrr}",
           r"Сценарии & Модель & $Y_1$ & $Y_2$ & $Y_3$ & $R_{full}$ \\",
           r"\hline"]
    labels={"single":"Один","nine_mean":"Среднее","nine_worst":"Максимум"}
    for r in rows:
        mode="FS" if r["design_fire_sales"] else "Base"
        lines.append(labels[r["case"]]+" & "+mode+" & "+
                     " & ".join(f'{r[k]:.2f}' for k in ("y1","y2","y3"))+
                     f' & {100*r["full_risk"]:.2f}'+r" \\")
    lines += [r"\end{tabular}",r"\end{center}"]
    (OUT/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
