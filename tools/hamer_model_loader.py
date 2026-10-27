"""Strict HaMeR checkpoint loader for the CUDA worker; no training or renderer."""
import __future__
import contextlib
import importlib
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch


def package(name, path):
    module=ModuleType(name)
    module.__path__=[str(path)]
    sys.modules[name]=module
    return module


def no_renderer(*args,**kwargs):
    raise RuntimeError('Rendering is deliberately unavailable in a numeric comparison')


@contextlib.contextmanager
def checkpoint_initialization(skip_random=False):
    """Skip disposable random Linear/Conv initialization before a strict load.

    Every parameter/buffer is still supplied by load_state_dict(strict=True).
    The context is process-local to the isolated single-model loader.
    """
    if not skip_random:
        yield
        return
    from unittest.mock import patch
    def unchanged(tensor,*args,**kwargs): return tensor
    with patch.object(torch.nn.init,'kaiming_uniform_',unchanged), \
         patch.object(torch.nn.init,'uniform_',unchanged):
        yield


def load_model(kind,vendor,weights,config,mano,mean,*,skip_random_init=False,progress=None):
    if kind != 'hamer':
        raise ValueError('This loader supports HaMeR only')
    vendor=Path(vendor).resolve()
    # Needed only by the existing MANO pickle, not by image inference.
    for name,value in [('bool',bool),('int',int),('float',float),('complex',complex),('object',object),('str',str),('unicode',str)]:
        if name not in np.__dict__:setattr(np,name,value)
    package(kind,vendor/kind)
    utils=package(kind+'.utils',vendor/kind/'utils')
    utils.SkeletonRenderer=utils.MeshRenderer=no_renderer
    models=package(kind+'.models',vendor/kind/'models')
    models.MANO=importlib.import_module(kind+'.models.mano_wrapper').MANO
    model_class=getattr(importlib.import_module(kind+'.models.'+kind),kind.upper())
    configs=importlib.import_module(kind+'.configs')
    cfg=configs.get_config(str(config))
    cfg.defrost()
    cfg.MANO.MODEL_PATH=str(mano)
    cfg.MANO.MEAN_PARAMS=str(mean)
    cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS=None
    if 'PRETRAINED_WEIGHTS_INIT_REGRESSION' in cfg.MODEL:
        cfg.MODEL.PRETRAINED_WEIGHTS_INIT_REGRESSION=None
    if cfg.MODEL.BACKBONE.TYPE=='vit' and 'BBOX_SHAPE' not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE=[192,256]
    cfg.freeze()
    if progress:progress('architecture')
    with checkpoint_initialization(skip_random_init):
        model=model_class(cfg,init_renderer=False)
    if progress:progress('weights')
    state=torch.load(weights,map_location='cpu')
    state=state['state_dict']
    model.load_state_dict(state,strict=True)
    del state
    if progress:progress('preprocessing')
    # Import inference data preparation without the unrelated training datasets.
    package(kind+'.datasets',vendor/kind/'datasets')
    name=kind+'.datasets.utils'
    utils_module=ModuleType(name)
    utils_module.__package__=kind+'.datasets'
    utils_source=vendor/kind/'datasets/utils.py'
    utils_module.__file__=str(utils_source)
    sys.modules[name]=utils_module
    exec(compile(utils_source.read_text('utf8'),str(utils_source),'exec',flags=__future__.annotations.compiler_flag),utils_module.__dict__)
    dataset=importlib.import_module(kind+'.datasets.vitdet_dataset').ViTDetDataset
    return model,cfg,dataset


