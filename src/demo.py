"""Small exact benchmark, with paired channel switches."""
import csv
from pathlib import Path
import numpy as np
from src.contagion import simulate


def example():
    return dict(W=[[0,4,0],[0,0,0],[0,0,0]], H=[[0],[10],[10]],
                cash=[0,0,0], debt=[0,0,8], prices=[1], impact=[0.05],
                shock=[10,0,0])


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    for g, f in [(False,False),(True,False),(False,True),(True,True)]:
        r = simulate(**example(), guarantees=g, fire_sales=f)
        rows.append(dict(guarantees=int(g), fire_sales=int(f),
                         defaults=int(r.defaults.sum()), risk=r.risk,
                         price=float(r.prices[0]), sold=float(r.sold[0])))
    with (out / "demo.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    delta = rows[3]["risk"] - rows[1]["risk"] - rows[2]["risk"] + rows[0]["risk"]
    print(*rows, sep="\n")
    print("Interaction:", delta)


if __name__ == "__main__":
    main()
