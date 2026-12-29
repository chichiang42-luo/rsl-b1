"""Fixed-scale mathematical basis. No generator-specific functions."""
import math
import torch
from torch import nn

class Basis(nn.Module):
    def __init__(self,k,family='F2',terms=None):
        super().__init__(); self.k=k; self.family=family
        if family not in ('F1','F2','F3'): raise ValueError(family)
        if terms is None:
            terms=[dict(op='constant',vars=[],degree=0,name='1')]
            for i in range(k):
                for p in range(1,2 if family=='F1' else 6):
                    terms.append(dict(op='power',vars=[i],degree=p,name=f'u{i+1}^{p}'))
                if family=='F3':
                    for freq in (1,2):
                        for op in ('sin','cos'):
                            terms.append(dict(op=op,vars=[i],degree=3,freq=freq,name=f'{op}({freq}*pi*u{i+1})'))
            if family!='F1':
                for i in range(k):
                    for j in range(i+1,k):
                        for p,q in ((1,1),(2,1),(1,2)):
                            terms.append(dict(op='product',vars=[i,j],powers=[p,q],degree=p+q,name=f'u{i+1}^{p}*u{j+1}^{q}'))
        self.terms=terms
        self.register_buffer('weights',torch.tensor([t['degree'] for t in terms],dtype=torch.float32))
    def forward(self,u):
        values=[]
        for t in self.terms:
            op=t['op']; ids=t['vars']
            if op=='constant': v=torch.ones_like(u[:,0])
            elif op=='power': v=u[:,ids[0]]**t['degree']
            elif op=='product': v=u[:,ids[0]]**t['powers'][0]*u[:,ids[1]]**t['powers'][1]
            else: v=getattr(torch,op)(t['freq']*math.pi*u[:,ids[0]])
            values.append(v)
        return torch.stack(values,dim=1)
