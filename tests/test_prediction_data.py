import numpy as np
from src.prediction_data import sample, SPLITS


def test_disjoint_graph_seeds():
    sets=[set(range(s,s+n)) for s,n in SPLITS.values()]
    assert len(set.union(*sets)) == sum(map(len,sets))


def test_sample():
    a=sample(10001,n=24,m=4)
    b=sample(10001,n=24,m=4)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
        assert np.isfinite(a[k]).all()
    assert a["x"].shape==(24,9)
    assert a["w"].shape==(24,24)
    assert a["portfolio"].shape==(24,4)
    assert a["y"].shape==(24,)
    np.testing.assert_allclose(a["exposure"].sum(0),1)
    assert np.all(a["nonhit"]==(a["x"][:,4]==0))
