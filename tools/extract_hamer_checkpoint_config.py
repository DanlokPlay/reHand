"""Extract author's configuration without allocating checkpoint tensor storage."""
import argparse
import io
import pickle
from pathlib import Path
import zipfile

from omegaconf import OmegaConf


class Metadata(pickle.Unpickler):
    def persistent_load(self,pid):return None
    def find_class(self,module,name):
        if module=='torch._utils' and name.startswith('_rebuild'):
            return lambda *args,**kwargs:None
        return super().find_class(module,name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    with zipfile.ZipFile(args.checkpoint) as archive:
        names=[n for n in archive.namelist() if n.endswith('/data.pkl')]
        if len(names)!=1:raise ValueError('Ambiguous PyTorch metadata')
        checkpoint=Metadata(io.BytesIO(archive.read(names[0]))).load()
    cfg=checkpoint['hyper_parameters']['cfg']
    if cfg.MODEL.BACKBONE.TYPE!='vit' or cfg.MODEL.IMAGE_SIZE!=256:
        raise ValueError('Unexpected architecture: do not substitute a configuration')
    args.out.write_text(OmegaConf.to_yaml(cfg,resolve=False),'utf8')
    print('Saved author config; state keys',len(checkpoint['state_dict']),flush=True)


if __name__=='__main__':main()
