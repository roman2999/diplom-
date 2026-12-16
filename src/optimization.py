"""Exhaustive search on a nonnegative capital grid (small networks only)."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from src.contagion import simulate
from src.demo import example


@dataclass
class Allocation:
    capital: np.ndarray
    cost: float
    risk: float
    evaluated: int


def compositions(total, n):
    """All n-tuples of nonnegative integers with the given sum."""
    if n == 1:
        yield (total,)
    else:
        for i in range(total+1):
            for rest in compositions(total-i,n-1):
                yield (i,*rest)


def evaluate(scenarios, capital, fire_sales=True, measure="mean", liquidation="full"):
    if not scenarios or measure not in ("mean","worst"):
        raise ValueError("Nonempty scenarios and valid risk measure required")
    losses=np.array([simulate(**d,capital=capital,fire_sales=fire_sales,liquidation=liquidation).risk
                     for d in scenarios])
    return float(losses.mean() if measure=="mean" else losses.max())


def grid_search(scenarios, step, max_units, target, fire_sales=True, measure="mean", liquidation="full"):
    """Exact minimum on bounded lattice, or None if no feasible point.
    Ties are resolved lexicographically in integer coordinates.
    No monotonicity of the simulator is assumed.
    """
    if not scenarios or not np.isfinite(step) or step<=0 or max_units<0 or not 0<=target<=1:
        raise ValueError("Invalid grid search configuration")
    n=len(scenarios[0]["cash"])
    evaluated=0
    for units in range(max_units+1):
        for v in compositions(units,n):
            y=step*np.array(v,dtype=float)
            risk=evaluate(scenarios,y,fire_sales,measure,liquidation)
            evaluated+=1
            if risk<=target+1e-12:
                return Allocation(y,float(y.sum()),risk,evaluated)
    return None


def benchmark(impacts=(.03,.05,.07), shocks=(9,10,11)):
    """Finite, equally weighted scenario set; one common pre-shock allocation."""
    out=[]
    for impact,shock in product(impacts,shocks):
        d=example()
        d["impact"]=[impact]
        d["shock"]=[shock,0,0]
        out.append(d)
    return out
