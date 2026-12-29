import torch
def group_sparse(a,weights,equal=False):
    w=(weights>0).to(a.dtype) if equal else weights
    return (torch.linalg.vector_norm(a,dim=1)*w).sum()
