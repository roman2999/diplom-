import numpy as np
import pytest
from src.contagion import simulate, proportional_sales
from src.demo import example
from src.generator import generate
from src.optimization import grid_search, evaluate


def test_partial_without_price_impact():
    r=simulate(**example(),fire_sales=False,liquidation="partial")
    assert r.sold[0]==pytest.approx(4)
    assert r.holdings[1,0]==pytest.approx(6)
    assert r.defaults.sum()==1


def test_partial_clears_endogenous_price():
    d=example()
    d["impact"]=[.03]
    r=simulate(**d,liquidation="partial")
    assert 4<r.sold[0]<10
    assert r.sold[0]*r.prices[0]==pytest.approx(4,abs=1e-9)
    assert r.prices[0]==pytest.approx(np.exp(-.03*r.sold[0]))
    assert r.defaults.sum()==1
    assert simulate(**d).defaults.sum()==2


def test_least_root():
    # q exp(-q/10)=3 has two roots in [0,30]; select smaller one.
    q=proportional_sales(np.array([[30.]]),np.array([3.]),
                         np.array([1.]),np.array([.1]),np.array([0.]))[0,0]
    assert 3<q<10
    assert q*np.exp(-.1*q)==pytest.approx(3)


def test_partial_insufficient_proceeds():
    r=simulate([[0]],[[1]],[0],[0],[1],[2],[2],liquidation="partial")
    assert r.defaults[0] and r.sold[0]==pytest.approx(1)


@pytest.mark.parametrize("seed",range(5))
def test_partial_invariants(seed):
    d=generate(seed,n=30,degree=3,severity=5)
    r=simulate(**d,liquidation="partial")
    np.testing.assert_allclose(r.sold+r.holdings.sum(0),d["H"].sum(0))
    np.testing.assert_allclose(r.unpaid+r.paid,d["shock"]+r.claims)
    assert np.all(r.cash>=0) and np.all(r.holdings>=0)
    assert np.all(r.prices<=d["prices"])
    a=simulate(**d,fire_sales=False,liquidation="partial")
    b=simulate(**d,fire_sales=False,liquidation="full")
    np.testing.assert_array_equal(a.defaults,b.defaults)


def test_partial_grid():
    d=example()
    d["impact"]=[.03]
    a=grid_search([d],.25,48,1/3,liquidation="partial")
    assert a.cost==0
    assert evaluate([d],a.capital,liquidation="full")==pytest.approx(2/3)
