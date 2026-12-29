from models.rsl_encoder import RSLEncoder
from models.rsl_vit_encoder import RSLViTEncoder

def build_encoder(cfg):
    kind=cfg.get('encoder_type','cnn')
    if kind=='cnn':
        return RSLEncoder(dim=cfg['dim'],channels=cfg['channels'],hidden=cfg['hidden'])
    if kind=='vit':
        return RSLViTEncoder(**cfg['vit'])
    raise ValueError(f'Unknown encoder_type: {kind}')
