from tracks import PlayerTracker, BallTracks
from team_assigner import TeamAssigner
from ball_acquisition import BallAcquisition
from pass_and_interception_detector import PassAndInterceptionDetector
from utils import read_video, save_video
from draws import (
    PlayerTraksDraw,
    DrawBall,
    TaemBallDrawer,
    PassesAndInterceptionDraw,
    KeyPointsDrawer,
    TacticalViewDrawer,
    SpeedAndDistanceDrawer,
)
from court_keypoints_detector import KeyPointDetector
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator
def run_pipeline(input_path: str, output_path: str, use_stubs: bool = False) -> dict:
    """Run the full basketball analysis on one video."""

    video_frames = read_video(video_path=input_path)

    player_tracker = PlayerTracker(model_path="models/detector_model_1.pt")
    player_tracks = player_tracker.get_objects_tracks(
        frames=video_frames,
        read_from_stub=use_stubs,
        stub_path="stubs/player_stubs.pkl",
    )

    ball_tracker = BallTracks(model_path="models/detector_model_1.pt")
    ball_tracks = ball_tracker.get_objects_tracks(
        frames=video_frames,
        read_from_stub=use_stubs,
        stub_path="stubs/ball_stubs.pkl",
    )
    ball_tracks = ball_tracker.remove_wrong_detections(ball_position=ball_tracks)
    ball_tracks = ball_tracker.interpolate_ball_position(ball_position=ball_tracks)

    team_assigner = TeamAssigner()
    player_assignment = team_assigner.get_players_team_across_frame(
        video_frames=video_frames,
        player_tracks=player_tracks,
        read_from_stubs=use_stubs,
        stub_path="stubs/player_assignment_stubs.pkl",
    )

    ball_acquisition = BallAcquisition().detect_ball_position(ball_tracks, player_tracks)

    detector = PassAndInterceptionDetector()
    passes = detector.detect_passes(
        ball_acquisition=ball_acquisition,
        player_assignment=player_assignment,
    )
    interceptions = detector.detect_interception(
        ball_acquisition=ball_acquisition,
        player_assignment=player_assignment,
    )
    keypoint_detector = KeyPointDetector(model_path="models/model_keypoints.pt")
    court_keypoints = keypoint_detector.get_court_keypoints(
        frames=video_frames,
        read_from_stub=use_stubs,
        stub_path="stubs/stub_court_keypoints.pkl",
    )

    tactical_converter = TacticalViewConverter(court_image_path="images/basketball_court.png")
    valid_keypoints = tactical_converter.validate_keypoints(keypoints_list=court_keypoints)
    tactical_player_positions = tactical_converter.transform_players_to_tactical_view(
        valid_keypoints, player_tracks
    )

    speed_calculator = SpeedAndDistanceCalculator(
        tactical_converter.width,
        tactical_converter.height,
        tactical_converter.actual_width_in_meters,
        tactical_converter.actual_height_in_meters,
    )
    player_distance_per_frame = speed_calculator.calculate_distance(tactical_player_positions)
    
    player_speed_per_frame = speed_calculator.calculate_speed(player_distance_per_frame)
    output_frames = PlayerTraksDraw().draw(
        video_frames, player_tracks, player_assignment, ball_acquisition
    )
    output_frames = DrawBall().draw(video_frames=output_frames, tracks=ball_tracks)
    output_frames = TaemBallDrawer().draw(
        output_frames, player_assignment, ball_acquisition
    )
    output_frames = PassesAndInterceptionDraw().draw(
        video_frames=output_frames, passes=passes, interception=interceptions
    )
    output_frames = KeyPointsDrawer().draw(
        frames=output_frames, court_keypoints=court_keypoints
    )
    output_frames = TacticalViewDrawer().draw(
        video_frames=output_frames,
        court_image_path=tactical_converter.court_image_path,
        width=tactical_converter.width,
        height=tactical_converter.height,
        tactical_court_keypoints=tactical_converter.key_points,
        tactical_player_positions=tactical_player_positions,
        player_assignment=player_assignment,
        ball_acquisition=ball_acquisition,
    )
    output_frames = SpeedAndDistanceDrawer().draw(
        output_frames,
        player_tracks=player_tracks,
        player_distances_per_frame=player_distance_per_frame,
        player_speed_per_frame=player_speed_per_frame,
    )

    save_video(output_video_frames=output_frames, output_video_path=output_path)
    
    team_passes = {team: passes.count(team) for team in (1, 2)}
    team_interceptions = {team: interceptions.count(team) for team in (1, 2)}

    return {
        "frames": len(video_frames),
        "output_path": output_path,
        "passes": team_passes,
        "interceptions": team_interceptions,
    }