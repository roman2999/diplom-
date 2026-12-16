"""Graph-disjoint synthetic data for conditional cascade prediction."""
import numpy as np
from src.generator import generate
from src.contagion import simulate

SPLITS = {"train": (10000, 320), "val": (20000, 64),
          "test": (30000, 96), "ood": (40000, 96)}


def features(d):
    # All quantities are observed before the cascade. Initial prices are one
    # in this generator, but value conversion also handles other prices.
    H = d["H"] * d["prices"][None, :]
    A = d["cash"] + H.sum(1)
    stock = H.sum(0)
    W = d["W"].T / A[:, None]  # recipient row, source column
    portfolio = H / A[:, None]
    exposure = H / stock[None, :]
    beta = d["impact"] * d["H"].sum(0)
    x = np.stack([np.log(A), d["cash"]/A, (A-d["debt"])/A,
                  d["debt"]/A, d["shock"]/A, W.sum(1),
                  d["W"].sum(1)/A,
                  np.square(H/H.sum(1)[:,None]).sum(1),
                  portfolio @ beta], axis=-1)
    asset_x = np.stack([np.log(stock), beta], axis=-1)
    return dict(x=x, w=W, portfolio=portfolio, exposure=exposure,
                beta=beta, asset_x=asset_x)


def sample(seed, ood=False, n=60, m=8):
    rng = np.random.default_rng(seed)
    topology = rng.choice(["preferential", "core-periphery"])
    degree = int(rng.choice([6,8] if ood else [2,4]))
    overlap = float(rng.uniform(.1,.9))
    severity = float(rng.uniform(8,12) if ood else rng.uniform(.5,6))
    d = generate(seed, n=n, m=m, degree=degree, overlap=overlap,
                 topology=topology, severity=severity)
    x = features(d)
    x["y"] = simulate(**d, liquidation="partial").defaults.astype(float)
    x["nonhit"] = d["shock"] == 0
    return x


def dataset(split):
    start, count = SPLITS[split]
    rows = [sample(seed, split=="ood") for seed in range(start,start+count)]
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
