"""Dense batched graph networks; messages are permutation equivariant."""
import torch
from torch import nn


class GraphPredictor(nn.Module):
    def __init__(self, mode, width=48, layers=3):
        super().__init__()
        if mode not in ("mlp","guarantee","hetero","fs"):
            raise ValueError("unknown mode")
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(9,width),nn.SiLU())
        self.layers = nn.ModuleList()
        self.assets = nn.ModuleList()
        self.readouts = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.Sequential(nn.Linear(3*width+3,width),
                                             nn.LayerNorm(width),nn.SiLU()))
            self.assets.append(nn.Sequential(nn.Linear(width+2,width),nn.SiLU()))
            self.readouts.append(nn.Linear(width,1))
        self.output = nn.Linear(width,1)

    @staticmethod
    def mechanism(batch, q):
        """Differentiable, truncated price-impact proxy, not the exact simulator."""
        W,H,E,beta = (batch[k] for k in ("w","portfolio","exposure","beta"))
        x = batch["x"]
        guarantee = (W @ q.unsqueeze(-1)).squeeze(-1)
        gap = torch.relu(x[...,4]+guarantee-x[...,1])
        f = torch.zeros_like(gap)
        for _ in range(3):
            sold = (E.transpose(-1,-2) @ f.unsqueeze(-1)).squeeze(-1)
            p = torch.exp(-beta*sold)
            val = (H @ p.unsqueeze(-1)).squeeze(-1)
            f = (gap/val.clamp_min(1e-8)).clamp(0,1)
        sold = (E.transpose(-1,-2) @ f.unsqueeze(-1)).squeeze(-1)
        p = torch.exp(-beta*sold)
        loss = (H @ (1-p).unsqueeze(-1)).squeeze(-1)
        shortage = torch.relu(gap-f*(H @ p.unsqueeze(-1)).squeeze(-1))
        return torch.stack([guarantee,loss,shortage],dim=-1)

    def forward(self,batch):
        x,W,H,E,a = (batch[k] for k in
                     ("x","w","portfolio","exposure","asset_x"))
        z = self.encoder(x)
        for update,asset,readout in zip(self.layers,self.assets,self.readouts):
            g = W @ z if self.mode!="mlp" else torch.zeros_like(z)
            if self.mode in ("hetero","fs"):
                asset_z = asset(torch.cat([E.transpose(-1,-2) @ z,a],dim=-1))
                market = H @ asset_z
            else:
                market = torch.zeros_like(z)
            if self.mode=="fs":
                proxy = self.mechanism(batch,torch.sigmoid(readout(z).squeeze(-1)))
            else:
                proxy = torch.zeros_like(x[...,:3])
            z = z + update(torch.cat([z,g,market,proxy],dim=-1))
        return self.output(z).squeeze(-1)
