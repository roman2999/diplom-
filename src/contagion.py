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


def proportional_sales(H, gap, p0, impact, sold, tol=1e-9):
    """Least fixed point of proportional liquidation fractions.
    Starting at zero selects the smallest clearing solution of this rule.
    Nonconvergence is explicit, never replaced with an arbitrary default.
    """
    f = np.zeros(len(gap))
    for _ in range(5000):
        p = p0 * np.exp(-impact * (sold + f @ H))
        value = H @ p
        next_f = np.zeros_like(f)
        need = gap > tol
        next_f[need] = 1.0
        np.divide(gap, value, out=next_f, where=need & (value > 0))
        next_f = np.clip(next_f, 0, 1)
        if (np.max(np.abs(next_f-f)) <= 1e-13 and
                np.max(np.abs(next_f-f)*value) <= max(tol*.01, 1e-14)):
            return next_f[:, None] * H
        f = np.maximum(f, next_f)
    raise RuntimeError("Partial liquidation fixed point did not converge")


def simulate(W, H, cash, debt, prices, impact, shock, capital=None,
             guarantees=True, fire_sales=True, tol=1e-9, liquidation="full"):
    """W[i,j]: claim against j upon i's default. All arrays nonnegative.
    debt is non-maturing debt, shock is newly incurred immediate external demand.
    Full or proportional liquidation at the common end-of-round price.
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
    if liquidation not in ("full", "partial"):
        raise ValueError("Unknown liquidation rule")
    cash += capital
    sold = np.zeros(m)
    p = p0.copy()
    default_round = np.full(n, -1, dtype=int)
    claims = np.zeros(n)
    paid = np.zeros(n)
    for t in range(n + 1):
        active = default_round < 0
        liquidate = active & (due > cash + tol)
        if liquidation == "full":
            sales = np.where(liquidate[:,None], H, 0)
        else:
            gap = np.where(liquidate, due-cash, 0)
            sales = proportional_sales(H, gap, p0,
                                       impact if fire_sales else np.zeros(m), sold, tol)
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
