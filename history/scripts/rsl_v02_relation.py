"""Image-aligned supplemental relation objective; no separate training loop.

The shared structure trainer owns fitting, fit-only validation, resumable
checkpoints, pruning/refitting and formula export. This module reads only the
training filename manifest and original training images, never metadata.
Singleton minibatches have no pairs and contribute zero relation loss.
"""
from scripts.eval_runtime import configure
configure()
import argparse
import importlib
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from datasets.circles import CircleDataset


def load_train_pixels(cache_directory, dataset_root, expected_rows=None):
    """Return complete original FP32 images in cached representation row order.

    Only ``cache_directory/train_files.json`` is read from the embedding cache.
    Names must be unique basenames and resolve in CircleDataset's train files
    index. No pixel transformation beyond the original dataset's /255 scaling
    is introduced. A valid ordered subset of training files is supported.
    """
    names=json.loads((Path(cache_directory)/'train_files.json').read_text(encoding='utf-8'))
    if (not isinstance(names,list) or not names
            or any(not isinstance(name,str) or not name or '/' in name or '\\' in name
                   or Path(name).name!=name for name in names)):
        raise ValueError('training filenames must be a nonempty list of basenames')
    if len(names)!=len(set(names)):
        raise ValueError('duplicate cached training filenames')
    if expected_rows is not None and len(names)!=expected_rows:
        raise ValueError('cached filename count does not match representation rows')
    dataset=CircleDataset(dataset_root,split='train')
    index={path.name:i for i,path in enumerate(dataset.files)}
    if len(index)!=len(dataset.files):
        raise ValueError('ambiguous training image filenames')
    missing=[name for name in names if name not in index]
    if missing:
        raise ValueError(f'cached training images missing from dataset: {missing[:5]}')
    # __getitem__ enforces original grayscale PNG dimensions and no augmentation.
    return torch.stack([dataset[index[name]] for name in names]).contiguous()


def relation_batch_loss(pixels, prediction, p=2):
    """Original relation_loss on complete images and fitted representation.

    Inputs must already be on the same device; pixels never receive gradients.
    A singleton tail contributes differentiable zero, since it has no pairs.
    """
    if p not in (1,2):
        raise ValueError('relation distance p must be 1 or 2')
    if (pixels.ndim!=4 or tuple(pixels.shape[1:])!=(1,64,64)
            or prediction.ndim!=2 or len(pixels)!=len(prediction) or len(pixels)<1):
        raise ValueError('expected aligned full grayscale 64x64 images and predictions')
    if pixels.device!=prediction.device:
        raise ValueError('relation images and predictions must share a device')
    if len(prediction)<2:
        return prediction.sum()*0.
    original=importlib.import_module('losses.relation_loss')
    return original.relation_loss(pixels.detach(),prediction,p=p)


def train_relation(train_array,val_array,directory,config,cache_directory,dataset_root):
    """Thin shared-trainer entry, requiring its optional train_pixels argument.

    Training defaults remain 200 epochs, seed 42, FP32, lr .001, batch 256.
    Short epoch counts are allowed only when explicitly supplied for smoke tests.
    Validation and pruning use the same fit criterion as the main method.
    """
    from scripts.train_rsl_v02_structure import train
    if 'train_pixels' not in inspect.signature(train).parameters:
        raise RuntimeError('shared structure trainer requires the train_pixels integration patch')
    cfg=dict(epochs=200,seed=42,encoder='mlp',relation_alpha=.1,relation_p=2)
    cfg.update(config)
    if cfg['relation_alpha']!=.1 or cfg['relation_p'] not in (1,2):
        raise ValueError('supplement uses relation_alpha=0.1 and relation_p in (1,2)')
    pixels=load_train_pixels(cache_directory,dataset_root,expected_rows=len(train_array))
    return train(train_array,val_array,directory,cfg,train_pixels=pixels)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--k',type=int,choices=[1,2,3,4,8],required=True)
    parser.add_argument('--family',choices=['F1','F2','F3'],default='F2')
    parser.add_argument('--beta',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--relation-p',type=int,choices=[1,2],default=2)
    args=parser.parse_args()
    cfg={n:getattr(args,n) for n in ('k','family','beta','seed','epochs','device','relation_p')}
    train_relation(np.load(args.cache/'train.npy',allow_pickle=False),
                   np.load(args.cache/'val.npy',allow_pickle=False),
                   args.output,cfg,args.cache,args.dataset)


if __name__=='__main__': main()
