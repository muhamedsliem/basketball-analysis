import numpy as np
import cv2
class TaemBallDrawer:
    def __init__ (self):
        pass
    def get_team_ball_control (self,player_assigment,ball_aquisition):
        team_ball_control=[]
        for player_assigment_frame,ball_aquisition_frame in zip(player_assigment,ball_aquisition):
            if ball_aquisition_frame==-1:
                team_ball_control.append(-1)
                continue
            if ball_aquisition_frame  not in player_assigment_frame:
                team_ball_control.append(-1)
                continue
            if player_assigment_frame[ball_aquisition_frame]==1:
                team_ball_control.append(1)
            else:
                team_ball_control.append(2)
        team_ball_control=np.array(team_ball_control)
        return team_ball_control
    
    def draw (self,video_frames,player_assigment,ball_aquisition):
        team_ball_control=self.get_team_ball_control(player_assigment,ball_aquisition)
        output_video_frames=[]
        for frame_num,frame in enumerate(video_frames):
            frame_drawn=self.draw_frame(frame,frame_num,team_ball_control)
            output_video_frames.append(frame_drawn)
        return output_video_frames
    def draw_frame(self,frame,frame_num,team_ball_control):
        overlay=frame.copy()
        font_scale=0.7
        font_thickness=2
        frame_hieght,frame_width=overlay.shape[:2]
        #overlay position
        rect_x1=int(frame_width*0.60)
        rect_y1=int(frame_hieght*0.75)
        rect_x2=int(frame_width*0.99) 
        rect_y2=int(frame_hieght*0.90)
        #overlay text
        text_x=int(frame_width*0.63)
        text_y1=int(frame_hieght*0.8)
        text_y2=int(frame_hieght*0.88)
        cv2.rectangle(img=frame,pt1=(rect_x1,rect_y1),pt2=(rect_x2,rect_y2),color=(255,255,255),thickness=-1)        
        alpha=0.6
        cv2.addWeighted(overlay,alpha,frame,1-alpha,0,frame)
        team_ball_control_till_frame=team_ball_control[:frame_num+1]
        team_1_num_frame=team_ball_control_till_frame[team_ball_control_till_frame==1].shape[0]
        team_2_num_frame=team_ball_control_till_frame[team_ball_control_till_frame==2].shape[0]
        team_1=team_1_num_frame/(team_ball_control_till_frame.shape[0])
        team_2=team_2_num_frame/(team_ball_control_till_frame.shape[0])
        cv2.putText(img=frame,
                    text=f"Team 1 Control Balls{team_1*100:.2f}%",
                    org=(text_x,text_y1),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX,
                    fontScale=font_scale,
                    color=(0,0,0),
                    thickness=font_thickness)
        cv2.putText(img=frame,
                    text=f"Team 2 Control Balls{team_2*100:.2f}%",
                    org=(text_x,text_y2),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX,
                    fontScale=font_scale,
                    color=(0,0,0),
                    thickness=font_thickness)
        return frame        




