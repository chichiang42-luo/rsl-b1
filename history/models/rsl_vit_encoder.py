"""Pure per-image ViT. No pretrained weights, cross-sample attention or output normalization."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, width))

    def forward(self, x, diagnostic=False):
        q = self.norm1(x)
        a, weights = self.attn(q, q, q, need_weights=diagnostic, average_attn_weights=False)
        x = x + a
        return x + self.mlp(self.norm2(x)), weights


class RSLViTEncoder(nn.Module):
    def __init__(self, patch_size=8, hidden_dim=128, num_layers=4, num_heads=4,
                 mlp_dim=512, embedding_dim=128, pooling_type='cls'):
        super().__init__()
        if 64 % patch_size or hidden_dim % num_heads or pooling_type not in ('cls','mean'):
            raise ValueError('Invalid patch, head or pooling configuration')
        self.patch_size = patch_size
        self.pooling_type = pooling_type
        self.patch_embedding = nn.Linear(patch_size**2, hidden_dim)
        self.cls = nn.Parameter(torch.zeros(1,1,hidden_dim))
        self.position = nn.Parameter(torch.zeros(1,(64//patch_size)**2+1,hidden_dim))
        # Construct separately: no cloned identical initial block weights.
        self.blocks = nn.ModuleList([Block(hidden_dim,num_heads,mlp_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim,embedding_dim)
        # Linear/MHA/LayerNorm retain native PyTorch initializers; tokens use truncated normal.
        nn.init.trunc_normal_(self.cls,std=.02)
        nn.init.trunc_normal_(self.position,std=.02)

    def patchify(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1,64,64):
            raise ValueError('Expected [B,1,64,64]')
        p=self.patch_size; g=64//p
        return x.reshape(len(x),1,g,p,g,p).permute(0,2,4,1,3,5).reshape(len(x),g*g,p*p)

    def _forward(self,x,diagnostic):
        x=self.patch_embedding(self.patchify(x))
        layers={'patch':x} if diagnostic else {}
        x=torch.cat((self.cls.expand(len(x),-1,-1),x),dim=1)+self.position
        weights=[]
        for i,block in enumerate(self.blocks):
            x,w=block(x,diagnostic)
            if diagnostic:
                layers[f'layer{i+1}']=x; weights.append(w)
        x=self.norm(x)
        z=self.output(x[:,0] if self.pooling_type=='cls' else x[:,1:].mean(1))
        return z,layers,weights

    def forward(self,x):
        return self._forward(x,False)[0]

    def diagnose(self,x):
        return self._forward(x,True)
