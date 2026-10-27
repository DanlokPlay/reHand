import copy
import hashlib
import json

import cv2
import numpy as np
import pytest

from rehand.training.experiment_data import (box_from_prediction,load_labels,
    prepare_sample,recording_folds,summarize_errors,transform_xy)


def labelled_row():
    xy=np.array([[150+i%5*25,100+i//5*25] for i in range(21)],float)
    return dict(camera='phone',source_video_sha256='a'*64,video_index=1,source_size=[640,480],
        annotation=dict(xy=xy.tolist(),visible=[True]*21,proposals=[dict(provider='MP forward',xy=xy.tolist())]),
        changes=[dict(action='place_visible_joint',joint=4)],accepted=True,inspected=True,
        reviewer='assistant_visual',no_hand=False,user_confirmed=False)


def test_manual_targets_do_not_change_the_comparison_image_or_prediction_box():
    row=labelled_row();image=np.random.default_rng(1).integers(0,255,(480,640,3),np.uint8)
    before=prepare_sample(image,row)
    row['annotation']['xy'][8][0]+=40
    after=prepare_sample(image,row)
    np.testing.assert_array_equal(before[0],after[0])
    assert after[1][8,0]>before[1][8,0]
    center,size=box_from_prediction(row)
    np.testing.assert_array_equal(center,[200,150]);assert size==125


@pytest.mark.parametrize('augmentation',[None,dict(shift=(.03,-.02),scale=1.1,angle=23,flip=True)])
def test_augmented_labels_and_images_use_one_invertible_affine(augmentation):
    row=labelled_row();row['annotation']['visible'][8]=False
    image=np.zeros((480,640,3),np.uint8)
    tensor,xy,visible,inverse=prepare_sample(image,row,augmentation)
    assert tensor.shape==(3,256,256) and tensor.dtype==np.float32
    assert not visible[8]
    np.testing.assert_allclose(transform_xy(xy,inverse),row['annotation']['xy'],atol=2e-5)


def test_complete_recording_stays_out_of_training_for_each_fold():
    rows=[]
    for camera,source in [('phone','a'),('webcam','b')]:
        for index in range(3):
            row=labelled_row();row.update(camera=camera,source_video_sha256=source*64,video_index=index);rows.append(row)
    for fold in recording_folds(rows):
        train={rows[i]['source_video_sha256'] for i in fold['train']}
        held={rows[i]['source_video_sha256'] for i in fold['held_out']}
        assert not train&held and len(held)==1 and len(fold['held_out'])==3


def test_pose_metrics_ignore_hidden_joints_and_reject_missing_predictions():
    row=labelled_row();row['annotation']['visible'][8]=False
    prediction=np.array(row['annotation']['xy']);prediction[8]+=[1000,1000];prediction[4]+=[3,4]
    result=summarize_errors([row],[prediction])
    assert result['visible_joints']==20 and result['tip_observations']==1
    assert result['tip_4_8_epe_px']==5 and result['manually_moved_epe_px']==5
    assert result['epe_px']==.25
    with pytest.raises(ValueError,match='every evaluated'):summarize_errors([row],[])


def test_experiment_reader_preserves_user_status_and_rejects_changed_images(tmp_path):
    image=tmp_path/'source.jpg';image.write_bytes(cv2.imencode('.jpg',np.zeros((480,640,3),np.uint8))[1].tobytes())
    row=labelled_row();row.update(cache_image=str(image),source_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    path=tmp_path/'assistant.json';payload=json.dumps(dict(format=1,author='assistant_visual',frames=[row]));path.write_text(payload)
    assert len(load_labels(path))==1 and path.read_text()==payload and not row['user_confirmed']
    duplicate=copy.deepcopy(row)
    path.write_text(json.dumps(dict(format=1,author='assistant_visual',frames=[row,duplicate])))
    with pytest.raises(ValueError,match='Repeated source'):load_labels(path)
    path.write_text(payload);image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='source image has changed'):load_labels(path)
