import cv2


class SpeedAndDistanceDrawer():
    """
    A utility class for drawing player speed and total distance traveled on video frames.
    Displays speed (km/h) and cumulative distance (meters) for each player.
    """
    
    def __init__(self):
        """
        Initialize the SpeedAndDistanceDrawer.
        No initialization parameters needed as all configuration is handled in the draw method.
        """
        pass
    
    def draw(self, video_frames, player_tracks, player_distances_per_frame, player_speed_per_frame):
        """
        Draw player speed and total distance on each frame of the video.
        
        This method:
        1. Calculates cumulative total distance for each player across all frames
        2. For each player, displays their current speed and total distance traveled
        3. Positions the text below each player's bounding box
        
        Args:
            video_frames (list): List of video frames (numpy arrays) to annotate
            player_tracks (list): List of player tracking dictionaries for each frame
                                  Format: [{player_id: {"bbox": [x1,y1,x2,y2]}}, ...]
            player_distances_per_frame (list): List of distance dictionaries for each frame
                                               Format: [{player_id: distance_in_meters}, ...]
            player_speed_per_frame (list): List of speed dictionaries for each frame
                                           Format: [{player_id: speed_in_kmh}, ...]
        
        Returns:
            list: List of annotated frames with speed and distance text drawn
                  Same length as input video_frames list
        """
        
        # List to store all annotated frames
        output_video_frames = []
        
        # Dictionary to track cumulative total distance for each player across all frames
        # Format: {player_id: total_distance_in_meters}
        total_distances = {}
        
        # Iterate through all frames simultaneously using zip
        # This processes one frame, its tracks, distances, and speeds together
        for frame, player_track, player_distance, player_speed in zip(
            video_frames, 
            player_tracks, 
            player_distances_per_frame, 
            player_speed_per_frame
        ):
            # Create a copy of the original frame to avoid modifying it
            output_frame = frame.copy()
            
            # ===== STEP 1: Update cumulative total distances for each player =====
            # Add the distance traveled in this frame to each player's total
            for player_id, distance in player_distance.items():
                # Initialize total distance for new players (first time seeing them)
                if player_id not in total_distances:
                    total_distances[player_id] = 0
                
                # Add this frame's distance to the player's cumulative total
                total_distances[player_id] += distance
            
            # ===== STEP 2: Draw speed and distance text for each player =====
            for player_id, track_info in player_track.items():
                # Extract player bounding box coordinates
                # bbox format: [x1, y1, x2, y2] where:
                # (x1,y1) = top-left corner
                # (x2,y2) = bottom-right corner
                bbox = track_info['bbox']
                x1, y1, x2, y2 = bbox
                
                # Calculate text position - place it below the player
                # Use the bottom-center of the bounding box as reference
                position = [int((x1 + x2) / 2), int(y2)]  # [center_x, bottom_y]
                position[1] += 40  # Shift 40 pixels down to avoid overlapping with player
                
                # Get this player's total distance and current speed
                total_distance = total_distances.get(player_id, None)
                current_speed = player_speed.get(player_id, None)
                
                # Draw SPEED text (km/h) if available
                if current_speed is not None:
                    cv2.putText(
                        output_frame,                    # Frame to draw on
                        f"{current_speed:.2f} km/h",    # Text with 2 decimal places
                        position,                        # Text position (x,y)
                        cv2.FONT_HERSHEY_SIMPLEX,       # Font type
                        0.5,                             # Font scale (size)
                        (0, 0, 0),                       # Color: Black (BGR format)
                        2                                # Thickness in pixels
                    )
                
                # Draw DISTANCE text (meters) if available
                # Position it 20 pixels below the speed text
                if total_distance is not None:
                    cv2.putText(
                        output_frame,                    # Frame to draw on
                        f"{total_distance:.2f} m",      # Text with 2 decimal places
                        (position[0], position[1] + 20), # Position below speed text
                        cv2.FONT_HERSHEY_SIMPLEX,       # Font type
                        0.5,                             # Font scale (size)
                        (0, 0, 0),                       # Color: Black (BGR format)
                        2                                # Thickness in pixels
                    )
            
            # Add the annotated frame to the output list
            output_video_frames.append(output_frame)
        
        # Return all annotated frames
        return output_video_frames