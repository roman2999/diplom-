import json
from pathlib import Path
import numpy as np
import torch
from simulate import build, cascade
from model import DKCredit, tensors

def main():
    torch.set_num_threads(1)
    cal=json.loads(Path(__file__).with_name("calibration.json").read_text())
    d=build(cal,17,.75,80,24)
    assert (d["y"]<=d["mask"]).all()
    assert (d["y"].sum(0)<=1).all()
    assert np.array_equal(d["mask"][1:],d["mask"][:-1]&~d["y"][:-1])
    for t,graphs in enumerate(d["graphs"]):
        for u,v,w in graphs:
            assert (d["mask"][t,u]&d["mask"][t,v]).all()
            assert (w>0).all()
    assert np.array_equal(cascade(np.array([True,False,False]),np.array([0,1]),np.array([1,2]),np.array([.2,.2]),np.array([.1,.1,.1])),[True,True,True])
    td=tensors(d,4)
    model=DKCredit("M5").eval()
    with torch.no_grad():
        a,_=model(td,5)
        b,_=model(td,8)
        assert torch.allclose(a,b[:5],atol=1e-5)
        old=td["z"].clone()
        td["z"][5:]+=100
        c,_=model(td,8)
        assert torch.allclose(b[:5],c[:5],atol=1e-5)
        td["z"]=torch.zeros_like(old)
        other=DKCredit("M4").eval()
        other.load_state_dict(model.state_dict())
        a,b=model(td,4)
        c,e=other(td,4)
        assert torch.allclose(a,c,atol=1e-6) and torch.allclose(b,e,atol=1e-6)
    print("PASS: absorbing first defaults, active edges, directed cascade, temporal prefix invariance, M4/M5 equivalence at zero macro.")
if __name__=="__main__":
    main()
