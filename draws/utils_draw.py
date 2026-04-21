import cv2
import sys
import numpy as np
sys.path.append("../")
from utils import get_center_of_bbox,get_width_of_bbox

def draw_ellipse(color,frame,bbox,track_id=None):
    y2=int(bbox[3])
    center_x,_=get_center_of_bbox(bbox)
    width=get_width_of_bbox(bbox=bbox)
    cv2.ellipse(img=frame,
                center=(center_x,y2),
                axes=(int(width),int(0.35*width)),
                angle=0,
                startAngle=-45,
                endAngle=235,
                color=color,
                thickness=2,
                lineType=cv2.LINE_4
                )
    rectangle_width=40
    rectangle_hieght=20
    x1_rect=center_x-rectangle_width//2
    x2_rect=center_x+rectangle_width//2
    y1_rect=(y2-rectangle_hieght//2)+15
    y2_rect=(y2+rectangle_hieght//2)+15
    if track_id is not None:
        cv2.rectangle(img=frame,
                      pt1=(int(x1_rect),int(y1_rect)),
                      pt2=(int(x2_rect),int(y2_rect)),
                      color=color,
                      thickness=cv2.FILLED)
        x1_text=x1_rect+12
        if track_id>99:
            x1_text-=10
        cv2.putText(img=frame,
                    text=str(track_id),
                    org=(int(x1_text),int(y1_rect+15)),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX,
                    fontScale=0.3,
                    color=(0,0,0),
                    thickness=2)
    return frame



def draw_triangle(frame,bbox,color):
    if not isinstance(frame, np.ndarray):
        frame = np.array(frame)

    y=int(bbox[1])
    x,_=get_center_of_bbox(bbox=bbox)
    triangle_points=np.array([
        [x,y],
        [x-10,y-20],
        [x+10,y-20]]
    )
    contors=[triangle_points]
    cv2.drawContours(image=frame,
                     contours=contors,
                     contourIdx=0,
                     color=color,
                     thickness=cv2.FILLED)

    cv2.drawContours(image=frame,
                     contours=contors,
                     contourIdx=0,
                     color=(0,0,0),
                     thickness=2)
    return frame
