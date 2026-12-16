import numpy as np
import pytest
from src.generator import generate
from src.contagion import simulate


@pytest.mark.parametrize("topology", ["preferential", "core-periphery"])
def test_generator(topology):
    d = generate(7, n=30, m=5, degree=3, topology=topology)
    e = generate(7, n=30, m=5, degree=3, topology=topology)
    for k in d:
        np.testing.assert_array_equal(d[k], e[k])
    assert np.all(np.diag(d["W"]) == 0)
    assert np.all((d["W"]>0).sum(axis=1)==3)
    assert np.all(d["cash"]+d["H"].sum(axis=1)-d["debt"]>0)
    assert np.isfinite(simulate(**d).risk)


def test_zero_impact_pair():
    d=generate(22, n=25, degree=3, severity=0)
    for g in [True,False]:
        a=simulate(**d, guarantees=g, fire_sales=True)
        b=simulate(**d, guarantees=g, fire_sales=False)
        np.testing.assert_array_equal(a.defaults,b.defaults)


def test_overlap_keeps_balance_and_graph():
    a=generate(4, overlap=0)
    b=generate(4, overlap=1)
    np.testing.assert_allclose(a["H"].sum(1),b["H"].sum(1))
    np.testing.assert_array_equal(a["W"],b["W"])
    np.testing.assert_array_equal(a["shock"],b["shock"])
    np.testing.assert_allclose(b["H"],np.repeat(b["H"].mean(1)[:,None],10,axis=1))
