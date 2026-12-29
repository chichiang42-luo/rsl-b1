"""ViT entry point using the original image-only trainer and losses."""
import sys
from scripts import train_rsl

if __name__=='__main__':
    train_rsl.GROUPS['E01']=train_rsl.GROUPS.pop('E1')
    if '--config' not in sys.argv:
        sys.argv.extend(['--config','configs/rsl_vit_v01.json'])
    train_rsl.main()
