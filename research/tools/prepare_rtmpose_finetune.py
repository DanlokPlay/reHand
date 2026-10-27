"""Prepare an MMPose config from manually verified sessions; never start training."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rehand.training.dataset import export_verified

BASE='projects/rtmpose/rtmpose/hand_2d_keypoint/rtmpose-m_8xb32-210e_coco-wholebody-hand-256x256.py'


def prepare(dataset,mmpose,checkpoint,destination):
    dataset,mmpose,checkpoint=map(lambda p:Path(p).resolve(),(dataset,mmpose,checkpoint))
    base=mmpose/BASE
    if not base.is_file():raise ValueError('Не найден официальный конфиг RTMPose в каталоге MMPose')
    if not checkpoint.is_file():raise ValueError('Не найдены исходные PyTorch-веса Hand5')
    counts=export_verified(dataset)
    # Architecture and input resolution are inherited unchanged. All samples
    # are local, explicitly reviewed, and separated by complete recording.
    config=f'''# Prepared from reviewed sessions. No training has run yet.
_base_ = {base.as_posix()!r}
load_from = {checkpoint.as_posix()!r}
resume = False
model = dict(backbone=dict(init_cfg=None), test_cfg=dict(flip_test=False))
train_cfg = dict(max_epochs=30, val_interval=1)
optim_wrapper = dict(optimizer=dict(lr=0.0001))
auto_scale_lr = dict(enable=False)
param_scheduler = [dict(type='CosineAnnealingLR', eta_min=0.000005,
                       begin=0, end=30, T_max=30, by_epoch=True)]
custom_hooks = []
train_pipeline = [
    dict(type='LoadImage'), dict(type='GetBBoxCenterScale'),
    dict(type='RandomBBoxTransform', shift_factor=0.05,
         scale_factor=[0.85,1.15], rotate_factor=45),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='TopdownAffine', input_size=(256,256)),
    dict(type='mmdet.YOLOXHSVRandomAug'),
    dict(type='GenerateTarget', encoder=_base_.codec), dict(type='PackPoseInputs')]
train_dataloader = dict(batch_size=8, num_workers=0, persistent_workers=False,
    dataset=dict(_delete_=True, type='OneHand10KDataset', data_mode='topdown',
        data_root={dataset.as_posix()!r}, ann_file='export/train.json',
        data_prefix=dict(img=''), pipeline=train_pipeline))
val_dataloader = dict(batch_size=8, num_workers=0, persistent_workers=False,
    dataset=dict(_delete_=True, type='OneHand10KDataset', data_mode='topdown',
        data_root={dataset.as_posix()!r}, ann_file='export/val.json',
        data_prefix=dict(img=''), test_mode=True, pipeline=_base_.val_pipeline))
test_dataloader = dict(batch_size=8, num_workers=0, persistent_workers=False,
    dataset=dict(_delete_=True, type='OneHand10KDataset', data_mode='topdown',
        data_root={dataset.as_posix()!r}, ann_file='export/test.json',
        data_prefix=dict(img=''), test_mode=True, pipeline=_base_.val_pipeline))
default_hooks = dict(checkpoint=dict(save_best='EPE', rule='less', max_keep_ckpts=2))
randomness = dict(seed=21)
'''
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(config,encoding='utf8')
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,type=Path)
    parser.add_argument('--mmpose',required=True,type=Path)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    print(prepare(args.dataset,args.mmpose,args.checkpoint,args.output))
    print('Конфиг готов. Обучение не запускалось.')
