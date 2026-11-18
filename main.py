from utils import read_video ,save_video
from tracks import PlayerTracker,BallTracks
from draws import( PlayerTraksDraw,
                  DrawBall,
                  TaemBallDrawer,
                  PassesAndInterceptionDraw,
                  KeyPointsDrawer,
                  TacticalViewDrawer,
                  SpeedAndDistanceDrawer )

from team_assigner import TeamAssigner
from ball_acquisition import BallAcquisition
from pass_and_interception_detector import PassAndInterceptionDetector
from court_keypoints_detector import KeyPointDetector
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator

def main():
    #read video
    video_frames=read_video(video_path="input_videos/video_3.mp4")
    ################################################################
    player_tracks=PlayerTracker(model_path="models/detector_model_1.pt")
    player=player_tracks.get_objects_tracks(frames=video_frames,
                                            read_from_stub=False,
                                            stub_path="stubs/player_stubs.pkl")
    ##################################################################
    ball_tracker=BallTracks(model_path="models/detector_model_1.pt")
    ball=ball_tracker.get_objects_tracks(frames=video_frames,
                                         read_from_stub=False,
                                         stub_path="stubs/ball_stubs.pkl")
    #remove wrong detections
    ball=ball_tracker.remove_wrong_detections(ball_position=ball)
    #remove interpolate ball position
    ball=ball_tracker.interpolate_ball_position(ball_position=ball)
    #######################################################################
    # team assigner
    team_assigner=TeamAssigner()
    player_assignment=team_assigner.get_players_team_across_frame(video_frames=video_frames,
                                                                  player_tracks=player,
                                                                  read_from_stubs=False,
                                                                  stub_path="stubs/player_assignment_stubs.pkl")
    ##########################################################################
    #ball aquisition 
    ball_aquisition=BallAcquisition()
    ball_aquisition=ball_aquisition.detect_ball_position(ball,player)
    
    ###########################################################################
    #pass and interception detector
    passes_and_interception=PassAndInterceptionDetector()
    passes=passes_and_interception.detect_passes(ball_acquisition=ball_aquisition,
                                                 player_assignment=player_assignment)
    interception=passes_and_interception.detect_interception(ball_acquisition=ball_aquisition,
                                                             player_assignment=player_assignment)
    ############################################################################
    # keypoint detector
    key_point_detector=KeyPointDetector(model_path="models/model_keypoints.pt")
    key_point_detector=key_point_detector.get_court_keypoints(frames=video_frames,
                                                              read_from_stub=False,
                                                              stub_path="stubs/stub_court_keypoints.pkl")
    ##############################################################################
    # tactical view converter
    tactical_view_cinverter=TacticalViewConverter(court_image_path="images/basketball_court.png")
    court_keypoint=tactical_view_cinverter.validate_keypoints(keypoints_list=key_point_detector)
    tactical_player_position=tactical_view_cinverter.transform_players_to_tactical_view(court_keypoint,player)
    ################################################################################
    #speed and distance calculator
    speed_and_distance=SpeedAndDistanceCalculator(tactical_view_cinverter.width,
                                                  tactical_view_cinverter.height,
                                                  tactical_view_cinverter.actual_width_in_meters,
                                                  tactical_view_cinverter.actual_height_in_meters)
    player_distance_per_frame=speed_and_distance.calculate_distance(tactical_player_position)
    player_speed_per_frame=speed_and_distance.calculate_speed(player_distance_per_frame)
    ##################################################################################
    #draw player
    draw_player_tracks=PlayerTraksDraw()
    output_video_frame=draw_player_tracks.draw(video_frames,player,player_assignment,ball_aquisition)
    ####################################################################################
    #draw ball
    draw_ball_tracks=DrawBall()
    output_video_frame=draw_ball_tracks.draw(video_frames=output_video_frame,
                                             tracks=ball)

    #################################################################################################
    #draw ball team control
    team_ball_control_drawer=TaemBallDrawer()
    output_video_frame=team_ball_control_drawer.draw(output_video_frame,player_assignment,
                                                     ball_aquisition)
    #####################################################################################################
    # draw team passes and interception
    draw_passes_and_interception=PassesAndInterceptionDraw()
    output_video_frame=draw_passes_and_interception.draw(video_frames=output_video_frame,
                                                         passes=passes,
                                                         interception=interception)
    #####################################################################################################
    # draw keypoints
    draw_keypoints=KeyPointsDrawer()
    output_video_frame=draw_keypoints.draw(frames=output_video_frame,
                                           court_keypoints=key_point_detector)
    ######################################################################################################
    # draw tactical view converter
    draw_tactical=TacticalViewDrawer()
    output_video_frame=draw_tactical.draw(video_frames=output_video_frame,
                                          court_image_path=tactical_view_cinverter.court_image_path,
                                          width=tactical_view_cinverter.width,
                                          height=tactical_view_cinverter.height,
                                          tactical_court_keypoints=tactical_view_cinverter.key_points,
                                          tactical_player_positions=  tactical_player_position,
                                          player_assignment=player_assignment,
                                          ball_acquisition=ball_aquisition

                                          )
    ###########################################################################################################
    #draw speed and distance
    speed_and_distance_draw=SpeedAndDistanceDrawer()
    output_video_frame=speed_and_distance_draw.draw(output_video_frame,
                                                    player_tracks=player,
                                                    player_distances_per_frame=player_distance_per_frame,
                                                    player_speed_per_frame=player_speed_per_frame)
    
    ###################################################################################################

    #save_video
    saving_video=save_video(output_video_frames=output_video_frame,
                            output_video_path="output_videos/output_video.avi")


    

















if __name__=="__main__":
    main()