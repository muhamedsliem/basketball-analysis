import cv2

class PassesAndInterceptionDraw:
    def __init__(self):
        pass
    def get_stats(self,passes,interception):
        team_1_passes=[]
        team_2_passes=[]
        team_1_interception=[]
        team_2_interception=[]
        for frame in range(len(passes)):
            if passes[frame]==1:
                team_1_passes.append(frame)
            elif passes[frame]==2:
                team_2_passes.append(frame)
            if interception[frame]==1:
                team_1_interception.append(frame)
            elif interception[frame]==2:
                team_2_interception.append(frame)
        return len(team_1_passes),len(team_2_passes),len(team_1_interception),len(team_1_interception)                
    def draw(self,video_frames,passes,interception):
        output_video_frames=[]
        for frame_num , frame in enumerate(video_frames):
            frame_drawn=self.draw_frame(frame,frame_num,passes,interception)
            output_video_frames.append(frame_drawn)
        return output_video_frames
    def draw_frame(self,frame,frame_num,passes,interception):
        overlay=frame.copy()
        font_scale=0.7
        font_thickness=2
        frame_hieght,frame_width=overlay.shape[:2]
        #overlay position
        rect_x1=int(frame_width*0.18)
        rect_y1=int(frame_hieght*0.75)
        rect_x2=int(frame_width*0.55) 
        rect_y2=int(frame_hieght*0.90)
        #overlay text
        text_x=int(frame_width*0.19)
        text_y1=int(frame_hieght*0.8)
        text_y2=int(frame_hieght*0.88)
        cv2.rectangle(img=frame,pt1=(rect_x1,rect_y1),pt2=(rect_x2,rect_y2),color=(255,255,255),thickness=-1)        
        alpha=0.6
        cv2.addWeighted(overlay,alpha,frame,1-alpha,0,frame)
        passes_till_frame=passes[:frame_num+1]
        interception_till_frame=interception[:frame_num+1]
        team_1_passes,team_2_passes,team_1_interception,team_2_interception=self.get_stats(passes=passes_till_frame,
                                                                                           interception=interception_till_frame)
        cv2.putText(img=frame,
                    text=f"Team 1 Passes:{team_1_passes} | Team 1 Interception:{team_1_interception}",
                    org=(text_x,text_y1),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX,
                    fontScale=font_scale,
                    thickness=font_thickness,
                    color=(0,0,0))
        cv2.putText(img=frame,
                    text=f"Team 2 Passes:{team_2_passes} | Team 2 Interception:{team_2_interception}",
                    org=(text_x,text_y2),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX,
                    fontScale=font_scale,
                    thickness=font_thickness,
                    color=(0,0,0))
        return frame