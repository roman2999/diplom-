import numpy as np
import pytest
from src.demo import example
from src.optimization import compositions, evaluate, grid_search, benchmark


def test_compositions():
    rows=list(compositions(4,3))
    assert len(rows)==len(set(rows))==15
    assert all(sum(x)==4 for x in rows)


def test_nonconvex_feasible_set():
    s=[example()]
    a=np.array([10,0,0])
    b=np.array([0,4,0])
    assert evaluate(s,a)<=1/3
    assert evaluate(s,b)<=1/3
    assert evaluate(s,(a+b)/2)>1/3


def test_exact_grid_and_transfer():
    s=[example()]
    base=grid_search(s,.25,48,1/3,fire_sales=False)
    full=grid_search(s,.25,48,1/3)
    assert base.cost==0
    assert evaluate(s,base.capital)==pytest.approx(2/3)
    assert full.cost==2
    np.testing.assert_array_equal(full.capital,[0,0,2])
    assert full.risk==pytest.approx(1/3)


def test_fixed_allocation_under_uncertainty():
    s=benchmark()
    for measure in ("mean","worst"):
        a=grid_search(s,.25,48,1/3,measure=measure)
        assert a.cost==pytest.approx(3.25)
        assert a.risk<=1/3
        np.testing.assert_array_equal(a.capital,[0,0,3.25])


def test_infeasible_budget():
    assert grid_search([example()],.25,4,1/3) is None
