import numpy as np
import pytest
torch=pytest.importorskip("torch")
from src.prediction_data import sample
from src.prediction_models import GraphPredictor


@pytest.mark.parametrize("mode",["mlp","guarantee","hetero","fs"])
def test_equivariance_and_gradients(mode):
    torch.manual_seed(3)
    raw=sample(101,n=12,m=4)
    b={k:torch.tensor(v[None],dtype=torch.float32) for k,v in raw.items()}
    net=GraphPredictor(mode,width=12)
    z=net(b)
    assert z.shape==(1,12)
    p=torch.randperm(12)
    q=torch.randperm(4)
    c=dict(b,x=b["x"][:,p],w=b["w"][:,p][:,:,p],
           portfolio=b["portfolio"][:,p][:,:,q],
           exposure=b["exposure"][:,p][:,:,q],
           asset_x=b["asset_x"][:,q],beta=b["beta"][:,q])
    torch.testing.assert_close(net(c),z[:,p],rtol=1e-4,atol=1e-5)
    z.square().mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in net.parameters()
               if v.grad is not None)
