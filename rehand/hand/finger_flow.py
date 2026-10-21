"""Short image-validated continuity; tracked points are never new contact."""
from types import SimpleNamespace as NS

import cv2
import numpy as np


class FingerFlow:
    MAX_GAP = .12
    MAX_BRIDGE = .10
    FINGERS = (3,4,7,8)

    def __init__(self):
        self.gray = self.points = self.at = self.bridged_at = None

    def update(self, frame, hand, at):
        height, width = frame.shape[:2]
        factor = min(1.,640/width)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if factor < 1:
            gray = cv2.resize(gray,(round(width*factor),round(height*factor)),interpolation=cv2.INTER_AREA)
        h,w = gray.shape
        raw = np.array([(p.x*w,p.y*h) for p in hand.landmark],np.float32)
        if raw.shape != (21,2) or not np.isfinite(raw).all():
            self.__init__()
            return hand, True
        predicted = None
        if (self.gray is not None and gray.shape == self.gray.shape
                and self.at is not None and 0 < at-self.at <= self.MAX_GAP):
            forward,status,error = cv2.calcOpticalFlowPyrLK(self.gray,gray,self.points[:,None],None,
                winSize=(21,21),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
            if forward is not None:
                backward,back_status,_ = cv2.calcOpticalFlowPyrLK(gray,self.gray,forward,None,
                    winSize=(21,21),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
                if backward is not None:
                    forward,backward = forward[:,0],backward[:,0]
                    valid = (status[:,0].astype(bool)&back_status[:,0].astype(bool)
                        &np.isfinite(forward).all(1)&np.isfinite(backward).all(1)
                        &(np.linalg.norm(backward-self.points,axis=1)<1.5)&(error[:,0]<25))
                    scale = max(np.linalg.norm(raw[0]-raw[9]),np.linalg.norm(raw[5]-raw[17]),8.)
                    palms = (0,5,9,17)
                    palm_ok = sum(bool(valid[i]) for i in palms)>=3
                    palm_error = np.median([np.linalg.norm(forward[i]-raw[i]) for i in palms if valid[i]]) if palm_ok else np.inf
                    bad = [i for i in self.FINGERS if valid[i] and np.linalg.norm(forward[i]-raw[i])>max(5.,.25*scale)]
                    if palm_error < .18*scale and bad:
                        predicted = raw.copy()
                        for i in self.FINGERS:
                            if valid[i]: predicted[i] = forward[i]
        measured = True
        if predicted is not None:
            if self.bridged_at is None: self.bridged_at = at
            if at-self.bridged_at < self.MAX_BRIDGE:
                raw, measured = predicted, False
            else:
                self.bridged_at = None
        else:
            self.bridged_at = None
        self.gray,self.points,self.at = gray,raw,at
        if measured:
            return hand, True
        return NS(landmark=[NS(x=float(x/w),y=float(y/h),z=p.z)
                            for (x,y),p in zip(raw,hand.landmark)]), False
