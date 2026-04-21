from ultralytics import YOLO
import sys
sys.path.append("../")
from utils import save_stubs,load_stubs
class KeyPointDetector:
    def __init__(self,model_path):
        self.model=YOLO(model_path)
    def get_court_keypoints(self,frames,read_from_stub=False,stub_path=None):
        court_keypoints=load_stubs(read_from_stub=read_from_stub,stub_path=stub_path)
        if court_keypoints is not None:
            if len(court_keypoints)==len(frames):
                return court_keypoints
        batch_size=20
        court_keypoints=[]
        for i in range(0,len(frames),batch_size):
            batch_frame=frames[i:i+batch_size]
            detection_batch=self.model(batch_frame,conf=0.5)
            for detection in detection_batch:
                court_keypoints.append(detection)
        save_stubs(stubs_path=stub_path,object=court_keypoints)    
        return court_keypoints    
