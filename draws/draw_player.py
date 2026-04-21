from .utils_draw import draw_ellipse,draw_triangle
class PlayerTraksDraw:
    def __init__(self,team_1_color=[255,245,238],team_2_color=[128,0,0]):
        self.default_player_team_id=1
        self.team_1_color=team_1_color
        self.team_2_color=team_2_color
    def draw(self,video_frame,tracks,player_assigment,ball_aquisition):
        output_video_frames=[]
        for num_frame , frame in enumerate(video_frame):
            frame=frame.copy()
            player_dict=tracks[num_frame]
            player_assigment_for_frame=player_assigment[num_frame]
            player_id_has_ball=ball_aquisition[num_frame]
            for track_id,player in player_dict.items():
                team_id=player_assigment_for_frame.get(track_id,self.default_player_team_id)
                if team_id == 1:
                    color=self.team_1_color
                else:
                    color=self.team_2_color    
                if track_id==player_id_has_ball:
                    frame=draw_triangle(frame=frame,bbox=player["bbox"],color=(0,0,255))

                frame=draw_ellipse(color,frame,player["bbox"],track_id)
            output_video_frames.append(frame)
        return output_video_frames       
