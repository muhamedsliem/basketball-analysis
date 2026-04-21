from .utils_draw import draw_triangle

class DrawBall:
    def __init__(self):
        self.ball_pointer_color=(0,255,0)
    def draw(self,video_frames,tracks):
        output_video_frames=[]
        for num_frame,frame in enumerate(video_frames):
            output_frame=frame.copy()  
            ball_dict=tracks[num_frame]
            
            for _,track in ball_dict.items():
                bbox=track.get("bbox")
                if not bbox:
                    continue
                output_frame=draw_triangle(frame=output_frame,bbox=bbox,color=self.ball_pointer_color)
            output_video_frames.append(output_frame)
        return output_video_frames        


