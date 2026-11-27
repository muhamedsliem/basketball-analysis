class PassAndInterceptionDetector:
    """
    Detects passes and interceptions in a football match based on ball possession changes.
    
    A pass occurs when the ball moves from one player to another player on the SAME team.
    An interception occurs when the ball moves from one player to another player on the OPPOSITE team.
    """
    
    def __init__(self):
        """
        Initialize the PassAndInterceptionDetector.
        No initialization parameters needed as detection is purely logic-based.
        """
        pass
    
    def detect_passes(self, ball_acquisition, player_assignment):
        """
        Detect passes by analyzing ball possession changes between frames.
        
        A pass is identified when:
        1. Ball changes possession from one player to a different player
        2. Both players are on the SAME team
        3. Both players are valid (not -1, meaning they exist)
        
        Args:
            ball_acquisition (list): List of player IDs who possess the ball in each frame.
                                     Format: [player_id_0, player_id_1, ...]
                                     Value -1 indicates no player has the ball in that frame.
            player_assignment (list): List of dictionaries mapping player_id -> team_id for each frame.
                                     Format: [{player_id: team_id}, ...]
        
        Returns:
            list: Pass detection results for each frame.
                  Format: [team_id_of_passer, ...]
                  -1 means no pass occurred in that frame.
                  Positive integer (1 or 2) indicates a pass was made by that team.
        """
        
        # Initialize result list with -1 (no pass) for all frames
        passes = [-1] * len(ball_acquisition)
        
        # Track the player who had the ball in the previous frame
        prev_holder = -1
        
        # Track the index of the previous frame (needed for looking up team assignments)
        prev_frame = -1
        
        # Iterate through frames starting from frame 1 (need previous frame for comparison)
        for frame in range(1, len(ball_acquisition)):
            
            # Update previous frame information
            # Check if frame-1 is valid (always true since frame >= 1)
            if ball_acquisition[frame - 1] != -1:
                prev_holder = ball_acquisition[frame - 1]
                prev_frame = frame - 1            
            # Get the current ball holder (player ID) for this frame
            current_holder = ball_acquisition[frame]
            
            # Check if a possession change occurred:
            # - Previous frame had a valid player (prev_holder != -1)
            # - Current frame has a valid player (current_holder != -1)
            # - The ball holder changed to a different player (prev_holder != current_holder)
            if prev_holder != -1 and current_holder != -1 and prev_holder != current_holder:
                
                # Get the team of the previous ball holder
                # .get(prev_holder, -1) returns -1 if player_id not found
                prev_team = player_assignment[prev_frame].get(prev_holder, -1)
                
                # Get the team of the current ball holder
                current_team = player_assignment[frame].get(current_holder, -1)
                
                # Check if both players are on the SAME team and both are valid teams (not -1)
                if prev_team == current_team and prev_team != -1:
                    # PASS DETECTED!
                    # Record the team that made the pass (previous holder's team)
                    passes[frame] = prev_team
        
        return passes
    
    def detect_interception(self, ball_acquisition, player_assignment):
        """
        Detect interceptions by analyzing ball possession changes between frames.
        
        An interception is identified when:
        1. Ball changes possession from one player to a different player
        2. The two players are on DIFFERENT teams
        3. Both players are valid (not -1, meaning they exist)
        
        Args:
            ball_acquisition (list): List of player IDs who possess the ball in each frame.
                                     Format: [player_id_0, player_id_1, ...]
                                     Value -1 indicates no player has the ball in that frame.
            player_assignment (list): List of dictionaries mapping player_id -> team_id for each frame.
                                     Format: [{player_id: team_id}, ...]
        
        Returns:
            list: Interception detection results for each frame.
                  Format: [team_id_of_interceptor, ...]
                  -1 means no interception occurred in that frame.
                  Positive integer (1 or 2) indicates an interception was made by that team.
        """
        
        # Initialize result list with -1 (no interception) for all frames
        interceptions = [-1] * len(ball_acquisition)
        
        # Track the player who had the ball in the previous frame
        prev_holder = -1
        
        # Track the index of the previous frame
        prev_frame = -1
        
        # Iterate through frames starting from frame 1 (need previous frame for comparison)
        for frame in range(1, len(ball_acquisition)):
            
            # Update previous frame information
            if ball_acquisition[frame - 1] != -1:
                prev_holder = ball_acquisition[frame - 1]
                prev_frame = frame - 1            
            # Get the current ball holder for this frame
            current_holder = ball_acquisition[frame]
            
            # Check if a possession change occurred
            if prev_holder != -1 and current_holder != -1 and prev_holder != current_holder:
                
                # Get the team of the previous ball holder
                prev_team = player_assignment[prev_frame].get(prev_holder, -1)
                
                # Get the team of the current ball holder
                current_team = player_assignment[frame].get(current_holder, -1)
                
                # Check if the two players are on DIFFERENT teams AND both are valid teams
                if prev_team != current_team and prev_team != -1 and current_team != -1:
                    # INTERCEPTION DETECTED!
                    # Record the team that made the interception (previous holder's team)
                    # The previous holder lost the ball to the opposing team
                    interceptions[frame] = prev_team
        
        return interceptions