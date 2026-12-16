"""Discrete synchronous guarantee and fire-sale model (research prototype)."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    defaults: np.ndarray
    default_round: np.ndarray
    cash: np.ndarray
    holdings: np.ndarray
    prices: np.ndarray
    unpaid: np.ndarray
    paid: np.ndarray
    claims: np.ndarray
    sold: np.ndarray

    @property
    def risk(self):
        return float(self.defaults.mean())


def simulate(W, H, cash, debt, prices, impact, shock, capital=None,
             guarantees=True, fire_sales=True, tol=1e-9):
    """W[i,j]: claim against j upon i's default. All arrays nonnegative.
    debt is non-maturing debt, shock is newly incurred immediate external demand.
    Distressed firms sell their entire portfolio at the common end-of-round price.
    fire_sales=False suppresses price impact, not access to asset liquidation.
    Defaulted firms are frozen, with no recovery or automatic further liquidation.
    """
    W, H, cash, debt, p0, impact, due = [
        np.array(v, dtype=float, copy=True)
        for v in (W, H, cash, debt, prices, impact, shock)]
    if H.ndim != 2 or min(H.shape) == 0:
        raise ValueError("H must be a nonempty matrix")
    n, m = H.shape
    capital = np.zeros(n) if capital is None else np.array(capital, dtype=float)
    for v, shape in [(W,(n,n)), (H,(n,m)), (cash,(n,)), (debt,(n,)),
                     (p0,(m,)), (impact,(m,)), (due,(n,)), (capital,(n,))]:
        if v.shape != shape or not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Invalid shape or nonnegative finite input required")
    if (p0 <= 0).any() or np.any(np.diag(W) != 0):
        raise ValueError("Prices must be positive; self guarantees prohibited")
    cash += capital
    sold = np.zeros(m)
    p = p0.copy()
    default_round = np.full(n, -1, dtype=int)
    claims = np.zeros(n)
    paid = np.zeros(n)
    for t in range(n + 1):
        active = default_round < 0
        liquidate = active & (due > cash + tol)
        sales = np.where(liquidate[:,None], H, 0)
        sold += sales.sum(axis=0)
        p = p0 * np.exp(-impact * sold) if fire_sales else p0.copy()
        cash += sales @ p
        H -= sales
        payment = np.where(active, np.minimum(cash, due), 0)
        paid += payment
        cash -= payment
        due -= payment
        equity = cash + H @ p - debt - due
        new = active & ((due > tol) | (equity < -tol))
        if not new.any():
            break
        default_round[new] = t
        if guarantees:
            new_claims = W[new].sum(axis=0)
            claims += new_claims
            due += new_claims
    else:
        raise RuntimeError("Cascade exceeded finite-round bound")
    return Result(default_round >= 0, default_round, cash, H, p, due,
                  paid, claims, sold)
