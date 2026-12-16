import numpy as np
import pytest
from src.contagion import simulate
from src.demo import example


def test_four_regimes():
    results = [simulate(**example(), guarantees=g, fire_sales=f)
               for g,f in [(False,False),(True,False),(False,True),(True,True)]]
    assert [r.defaults.sum() for r in results] == [1,1,1,2]
    r = results[-1]
    np.testing.assert_array_equal(r.default_round, [0,-1,1])
    assert r.prices[0] == pytest.approx(np.exp(-0.5))
    assert r.cash[1] == pytest.approx(10*np.exp(-0.5)-4)
    assert r.claims[1] == 4


def test_conservation():
    d = example()
    r = simulate(**d)
    np.testing.assert_allclose(r.holdings.sum(axis=0)+r.sold,
                               np.sum(d["H"],axis=0))
    np.testing.assert_allclose(r.unpaid+r.paid, np.array(d["shock"])+r.claims)
    assert np.all(r.cash >= 0) and np.all(r.holdings >= 0)


def test_zero_impact():
    d = example()
    d["impact"] = [0]
    a = simulate(**d)
    b = simulate(**d, fire_sales=False)
    np.testing.assert_array_equal(a.defaults,b.defaults)
    np.testing.assert_allclose(a.cash,b.cash)


def test_cycle_claims_once():
    r = simulate([[0,2],[3,0]], [[0],[0]], [0,0], [0,0], [1],[0],[1,0])
    np.testing.assert_array_equal(r.default_round,[0,1])
    np.testing.assert_allclose(r.claims,[3,2])


def test_permutation_equivariance():
    d = {k:np.asarray(v) for k,v in example().items()}
    p = [2,0,1]
    a = simulate(**d)
    d["W"] = d["W"][np.ix_(p,p)]
    for k in ["H","cash","debt","shock"]:
        d[k] = d[k][p]
    b = simulate(**d)
    np.testing.assert_array_equal(a.default_round[p],b.default_round)
    np.testing.assert_allclose(a.prices,b.prices)


def test_capital_intervention():
    r = simulate(**example(), capital=[10,0,0])
    assert not r.defaults.any()


def test_invalid():
    d = example()
    d["impact"] = [-1]
    with pytest.raises(ValueError):
        simulate(**d)
