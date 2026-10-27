"""Metrics with explicit denominators, missing detections and label provenance."""
from collections import Counter

import numpy as np


def validate_replay_frames(rows):
    if not rows:
        raise ValueError('Empty replay manifest')
    clips = {}
    for row in rows:
        at = float(row['video_seconds'])
        if not np.isfinite(at):
            raise ValueError('Non-finite source timestamp')
        key = row['clip']
        previous = clips.get(key)
        if previous is not None and (at <= previous[0] or row['camera'] != previous[1]):
            raise ValueError('Each clip needs one camera and strictly increasing timestamps')
        clips[key] = at, row['camera']
        if not row['cache_image'] or len(row['source_image_sha256']) != 64:
            raise ValueError('Missing source image identity')


def distribution(values):
    values = np.asarray(values, float)
    if not len(values):
        return dict(n=0, median=None, p95=None, maximum=None)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite measurement')
    return dict(n=len(values), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(values.max()))


def contact_metrics(rows):
    columns = ('open', 'closed', 'uncertain', 'unavailable')
    classes = ('open', 'closed')
    matrix = {truth: dict.fromkeys(columns, 0) for truth in classes}
    excluded = 0
    for row in rows:
        truth, predicted = row['expected'], row['predicted']
        if truth not in (*classes, 'uncertain') or predicted not in columns:
            raise ValueError('Unexpected contact label')
        if truth == 'uncertain':
            excluded += 1
        else:
            matrix[truth][predicted] += 1
    n = sum(sum(v.values()) for v in matrix.values())
    correct = sum(matrix[c][c] for c in classes)
    recall = {c: matrix[c][c]/sum(matrix[c].values()) if sum(matrix[c].values()) else None
              for c in classes}
    decided = sum(matrix[c][p] for c in classes for p in classes)
    return dict(frames=n, excluded_ambiguous_truth=excluded, correct=correct,
                accuracy_all=correct/n if n else None, recall=recall,
                decision_coverage=decided/n if n else None,
                confusion_rows_expected=matrix, columns=columns,
                physical_temporal_click_accuracy=False)


def pose_metrics(rows):
    errors, normalized, tip_errors, manual_errors = [], [], [], []
    frames = detected = 0
    for row in rows:
        expected = np.asarray(row['expected_xy'], float)
        visible = np.asarray(row['visible'], bool)
        if expected.shape != (21, 2) or visible.shape != (21,):
            raise ValueError('Expected 21 joints with visibility')
        scale = float(row['scale_px'])
        if not np.isfinite(expected).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid coordinates or normalization scale')
        if not visible.any():
            continue
        frames += 1
        error = np.full(21, np.inf)
        if row['xy'] is not None:
            xy = np.asarray(row['xy'], float)
            if xy.shape != (21, 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid prediction')
            error = np.linalg.norm(xy-expected, axis=1)
            detected += 1
        errors.extend(error[visible])
        normalized.extend(error[visible]/scale)
        tip_errors.extend(error[visible & np.isin(np.arange(21), (4, 8))])
        manual_errors.extend(error[visible & np.isin(np.arange(21), row.get('moved', []))])
    errors = np.asarray(errors)
    normalized = np.asarray(normalized)
    finite = errors[np.isfinite(errors)]
    def finite_mean(v):
        a = np.asarray(v); a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else None
    return dict(frames=frames, detected_frames=detected, visible_joints=len(errors),
                detected_visible_joints=len(finite), epe_detected_px=finite_mean(errors),
                tip_4_8_epe_detected_px=finite_mean(tip_errors),
                manually_moved_epe_detected_px=finite_mean(manual_errors),
                manually_moved_observations=len(manual_errors),
                nme_detected_roi=finite_mean(normalized),
                pck_05_all=float(np.mean(normalized <= .05)) if len(errors) else None,
                pck_10_all=float(np.mean(normalized <= .10)) if len(errors) else None,
                missing_joints_count_as_pck_failures=True)


def replay_metrics(samples, duration):
    if duration <= 0:
        raise ValueError('Positive source duration required')
    ages = [s['age_ms'] for s in samples if s['hands']]
    intervals = sorted((max(0., s['completed_s']), min(duration, s['source_s']+.09))
                       for s in samples if s['hands'])
    end = covered = gap = 0.
    for left, right in intervals:
        if right <= left:
            continue
        gap = max(gap, max(0., left-end))
        covered += max(0., right-max(left, end))
        end = max(end, right)
    gap = max(gap, duration-end)
    return dict(results=len(samples), hand_results=len(ages),
                no_hand_results=sum(not s['hands'] for s in samples),
                results_per_second=len(samples)/duration,
                completed_age_ms=distribution(ages),
                hand_results_within_90ms=sum(a <= 90 for a in ages),
                fresh_hand_time_fraction=min(1., covered/duration),
                longest_without_fresh_hand_ms=1000*gap,
                states=dict(Counter(s['state'] for s in samples)))
