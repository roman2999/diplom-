"""Synthetic corporate guarantees and asset portfolios; not calibrated data."""
import numpy as np


def generate(seed, n=100, m=10, degree=4, overlap=0.5,
             topology="preferential", severity=2.0):
    if not (n >= 2 and m >= 2 and 1 <= degree < n and
            0 <= overlap <= 1 and severity >= 0):
        raise ValueError("Invalid generator parameters")
    if topology not in ("preferential", "core-periphery"):
        raise ValueError("Unknown topology")
    rng = np.random.default_rng(seed)
    assets = rng.lognormal(0, 0.65, n)
    cash = assets * rng.uniform(.04, .16, n)
    equity = assets * rng.uniform(.12, .30, n)
    debt = assets - equity
    local = rng.dirichlet(np.full(m, .18), size=n)
    common = np.full(m, 1/m)
    portfolio = (1-overlap)*local + overlap*common
    H = (assets-cash)[:,None]*portfolio
    W = np.zeros((n,n))
    core = rng.choice(n, max(1,n//5), replace=False)
    attractiveness = np.ones(n)
    if topology == "core-periphery":
        attractiveness[core] = 8
    for i in rng.permutation(n):
        p = attractiveness.copy()
        p[i] = 0
        j = rng.choice(n, degree, replace=False, p=p/p.sum())
        W[i,j] = assets[i]*rng.uniform(.12,.38)*rng.dirichlet(np.ones(degree))
        if topology == "preferential":
            attractiveness[j] += 1
    shock = np.zeros(n)
    hit = rng.choice(n, max(1, round(.03*n)), replace=False)
    shock[hit] = assets[hit]*rng.uniform(.8,1.3,len(hit))
    # Impact uses the total initial stock as a scale; severity is dimensionless.
    impact = severity / H.sum(axis=0)
    return dict(W=W,H=H,cash=cash,debt=debt,prices=np.ones(m),
                impact=impact,shock=shock)
