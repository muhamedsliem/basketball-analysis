import sys
sys.path.append("../")
from utils import measure_distance, get_center_of_bbox


class BallAcquisition:
    """
    Determines which player has possession of the ball in each video frame.
    Uses multiple strategies: ball containment ratio, distance to player, and temporal consistency.
    
    Note: This class is designed for basketball/football where the ball is tracked separately
    from players and possession needs to be assigned based on proximity and containment.
    """
    
    def __init__(self):
        """
        Initialize the BallAcquisition detector with threshold parameters.
        """
        # Maximum distance in pixels between ball and player to consider possession
        # If ball is further than this from any player, no possession is assigned
        self.possession_threshold = 50
        
        # Minimum number of consecutive frames a player must have the ball to confirm possession
        # Prevents false positives from brief interactions, deflections, or detection errors
        self.min_frame = 13
        
        # Minimum ratio of ball area contained within player's bounding box to consider "close possession"
        # 0.8 means 80% of the ball's area must be inside the player's bounding box
        # Used for situations where the player is holding/carrying the ball
        self.containment_threshold = 0.8
    
    def get_key_basketball_player_assignment_point(self, player_bbox, ball_center):
        """
        Generate key points on the player's bounding box for distance calculations.
        These points represent strategic locations to measure ball-player proximity.
        
        The method creates points:
        - On the edges of the bounding box aligned with ball's x/y coordinates (horizontal/vertical alignment)
        - At all four corners of the bounding box
        - At midpoints of each edge (8 additional points)
        
        Args:
            player_bbox (list/tuple): Player bounding box [x1, y1, x2, y2]
            ball_center (tuple): Ball center coordinates (x, y)
        
        Returns:
            list: List of (x, y) points on the player's bounding box
        """
        # Extract ball center coordinates
        ball_center_x = ball_center[0]
        ball_center_y = ball_center[1]
        
        # Extract player bounding box coordinates
        x1, y1, x2, y2 = player_bbox
        
        # Calculate width and height of player bounding box
        width = x2 - x1
        height = y2 - y1
        
        # List to store all key points
        output_points = []
        
        # Add points on horizontal edges at ball's y-coordinate (if ball vertically aligned with player)
        # This captures the closest point when ball is above/below the player
        if ball_center_y > y1 and ball_center_y < y2:
            output_points.append((x1, ball_center_y))  # Left edge point at ball's height
            output_points.append((x2, ball_center_y))  # Right edge point at ball's height
        
        # Add points on vertical edges at ball's x-coordinate (if ball horizontally aligned with player)
        # This captures the closest point when ball is left/right of the player
        if ball_center_x > x1 and ball_center_x < x2:
            output_points.append((ball_center_x, y1))  # Top edge point at ball's x
            output_points.append((ball_center_x, y2))  # Bottom edge point at ball's x
        
        # Add all four corners of the bounding box
        output_points += [
            (x1, y1),  # Top-left corner
            (x2, y1),  # Top-right corner
            (x1, y2),  # Bottom-left corner
            (x2, y2),  # Bottom-right corner
            # Add midpoints of each edge for better coverage
            (x1 + width // 2, y1),  # Top edge midpoint
            (x1 + width // 2, y2),  # Bottom edge midpoint
            (x1, y1 + height // 2),  # Left edge midpoint
            (x2, y1 + height // 2)   # Right edge midpoint
        ]
        
        return output_points
    
    def find_minimum_distance_ball(self, ball_center, player_bbox):
        """
        Calculate the minimum distance between the ball center and the player's bounding box.
        
        This function finds the closest point on the player's bounding box to the ball
        and returns that distance. This is more accurate than just using the center
        of the player, especially for large players or when ball is near edges.
        
        Args:
            ball_center (tuple): Ball center coordinates (x, y)
            player_bbox (list/tuple): Player bounding box [x1, y1, x2, y2]
        
        Returns:
            float: Minimum Euclidean distance from ball to any key point on player
        """
        # Generate all key points on the player's bounding box
        key_points = self.get_key_basketball_player_assignment_point(player_bbox, ball_center)
        
        # Find and return the minimum distance from ball to any key point
        return min(measure_distance(ball_center, key_point) for key_point in key_points)
    
    def calculate_ball_containment_ratio(self, player_bbox, ball_bbox):
        """
        Calculate what percentage of the ball's area is inside the player's bounding box.
        
        This is useful for determining when a player has "close control" of the ball,
        such as when dribbling in basketball or carrying in football.
        
        Args:
            player_bbox (list/tuple): Player bounding box [x1, y1, x2, y2]
            ball_bbox (list/tuple): Ball bounding box [x1, y1, x2, y2]
        
        Returns:
            float: Ratio of ball area contained within player's bbox (0.0 to 1.0)
                  1.0 means the ball is completely inside the player's bounding box
                  0.0 means there's no overlap at all
        """
        # Unpack player bounding box coordinates
        px1, py1, px2, py2 = player_bbox
        
        # Unpack ball bounding box coordinates
        bx1, by1, bx2, by2 = ball_bbox
        
        # Calculate total area of the ball's bounding box
        ball_area = (bx2 - bx1) * (by2 - by1)
        
        # Calculate the intersection rectangle between player and ball
        # The intersection is the overlapping region between the two bounding boxes
        intersection_x1 = max(px1, bx1)
        intersection_y1 = max(py1, by1)
        intersection_x2 = min(px2, bx2)
        intersection_y2 = min(py2, by2)
        
        # If there's no overlap (intersection is invalid), return 0
        if intersection_x1 > intersection_x2 or intersection_y1 > intersection_y2:
            return 0
        
        # Calculate area of the intersection (overlap between ball and player)
        intersection_area = (intersection_x2 - intersection_x1) * (intersection_y2 - intersection_y1)
        
        # Calculate containment ratio: how much of the ball is inside the player
        containment_ratio = intersection_area / ball_area
        
        return containment_ratio
    
    def find_best_candidate_for_possession(self, ball_bbox, ball_center, tracks_for_frames):
        """
        Determine which player most likely has possession of the ball in the current frame.
        
        Strategy (Two-Tier Priority System):
        1. FIRST PRIORITY: Check for players with high ball containment (> containment_threshold)
           - This indicates the ball is mostly inside the player's body (close control)
           - Select the player with the HIGHEST containment ratio
        
        2. SECOND PRIORITY: If no high containment players, check players based on distance
           - Find the player with the smallest distance to the ball
           - Only assign possession if distance < possession_threshold
        
        3. If no good candidate found, return -1 (no possession)
        
        Args:
            ball_bbox (list/tuple): Ball bounding box coordinates [x1, y1, x2, y2]
            ball_center (tuple): Ball center coordinates (x, y)
            tracks_for_frames (dict): Player tracking info for current frame
                                      Format: {player_id: {"bbox": [x1,y1,x2,y2]}, ...}
        
        Returns:
            int: Player ID of best possession candidate, or -1 if none found
        """
        # Lists to store potential candidates
        high_containment_players = []  # Players with ball mostly inside their bbox
        regular_distance_players = []  # Players with ball near them (but not contained)
        
        # Iterate through all players detected in the current frame
        for player_id, player_info in tracks_for_frames.items():
            # Get player's bounding box for this frame
            player_bbox = player_info.get("bbox", [])
            
            # Skip if player has no valid bounding box
            if not player_bbox:
                continue
            
            # Calculate how much of the ball overlaps with the player's bounding box
            containment = self.calculate_ball_containment_ratio(
                player_bbox=player_bbox,
                ball_bbox=ball_bbox
            )
            
            # Calculate minimum distance from ball to any part of the player
            min_distance = self.find_minimum_distance_ball(
                ball_center=ball_center,
                player_bbox=player_bbox
            )
            
            # Categorize player based on containment ratio
            if containment > self.containment_threshold:
                # Player has high ball containment (ball is mostly inside them)
                high_containment_players.append((player_id, containment))
            else:
                # Player has regular distance-based relationship with ball
                regular_distance_players.append((player_id, min_distance))
        
        # PRIORITY 1: If any player has high ball containment, select the one with highest containment
        if high_containment_players:
            # Find player with maximum containment ratio
            best_candidate = max(high_containment_players, key=lambda x: x[1])
            return best_candidate[0]
        
        # PRIORITY 2: Otherwise, find the closest player by distance
        if regular_distance_players:
            # Find player with minimum distance to ball
            best_candidate = min(regular_distance_players, key=lambda x: x[1])
            
            # Only assign possession if the ball is close enough to the player
            if best_candidate[1] < self.possession_threshold:
                return best_candidate[0]
        
        # No valid possession candidate found in this frame
        return -1
    
    def detect_ball_position(self, ball_tracks, player_tracks):
        """
        Main method to detect ball possession across all video frames.
        Uses temporal consistency (consecutive frames) to filter out false positives.
        
        The algorithm:
        1. For each frame, find the best player candidate for ball possession
        2. Track how many consecutive frames the same player is the best candidate
        3. Only assign possession after the player maintains it for min_frame frames
        4. Reset counter when no candidate or candidate changes
        
        Args:
            ball_tracks (list): Ball tracking data for each frame
                                Format: [{1: {"bbox": [x1,y1,x2,y2]}}, ...]
                                Key 1 represents the ball object
            player_tracks (list): Player tracking data for each frame
                                  Format: [{player_id: {"bbox": [x1,y1,x2,y2]}}, ...]
        
        Returns:
            list: Ball possession list where each element is the player_id who has the ball
                  Format: [player_id_frame0, player_id_frame1, ...]
                  Value -1 means no player has possession in that frame
        """
        # Get total number of frames (assuming ball_tracks and player_tracks have same length)
        num_frames = len(ball_tracks)
        
        # Initialize possession list with -1 (no possession) for all frames
        possession_list = [-1] * num_frames
        
        # Dictionary to track consecutive frames a player has been the best candidate
        # Format: {player_id: consecutive_frame_count}
        consecutive_possession_count = {}
        
        # Process each frame sequentially
        for frame_num in range(num_frames):
            # Get ball information for current frame (key 1 represents the ball)
            ball_info = ball_tracks[frame_num].get(1, {})
            
            # Skip frame if no ball detected at all
            if not ball_info:
                continue
            
            # Extract ball bounding box
            ball_bbox = ball_info.get("bbox", [])
            
            # Skip if bounding box is invalid
            if not ball_bbox:
                continue
            
            # Calculate ball center coordinates from bounding box
            ball_center = get_center_of_bbox(ball_bbox)
            print(ball_center)  # Debug output - can be removed in production
            
            # Find the best player candidate for ball possession in this frame
            best_player_id = self.find_best_candidate_for_possession(
                ball_bbox=ball_bbox,
                ball_center=ball_center,
                tracks_for_frames=player_tracks[frame_num]
            )
            
            # If a valid candidate was found
            if best_player_id != -1:
                # Increment consecutive frames count for this player
                number_of_consecutive_frame = consecutive_possession_count.get(best_player_id, 0) + 1
                
                # Reset counter for this player only (clear other players' counts)
                consecutive_possession_count = {best_player_id: number_of_consecutive_frame}
                
                # Only assign possession if the player has maintained it for minimum required frames
                # This prevents false positives from:
                # - Brief ball touches (passes, deflections)
                # - Detection noise or errors
                # - Players running near the ball without controlling it
                if consecutive_possession_count[best_player_id] >= self.min_frame:
                    possession_list[frame_num] = best_player_id
            else:
                # No valid candidate found in this frame
                # Reset the consecutive counter completely
                consecutive_possession_count = {}
        
        return possession_list
    







    