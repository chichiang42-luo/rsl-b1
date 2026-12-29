from torch import nn
class LatentEncoder(nn.Module):
    def __init__(self,d,k,kind='mlp'):
        super().__init__(); self.d=d; self.k=k; self.kind=kind
        self.net=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,k),nn.Tanh()) if kind=='mlp' else nn.Sequential(nn.Linear(d,k))
    def forward(self,z): return self.net(z)
