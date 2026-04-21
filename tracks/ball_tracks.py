from ultralytics import YOLO
import supervision as sv
import numpy as np 
import pandas as pd 
import sys
sys.path.append("../")
from utils import save_stubs, load_stubs


class BallTracks:
    """
    Tracks the ball in video frames using YOLO object detection.
    Includes post-processing features like removing wrong detections and interpolating missing positions.
    """
    
    def __init__(self, model_path):
        """
        Initialize the BallTracks tracker with a YOLO model.
        
        Args:
            model_path (str): Path to the YOLO model weights file (.pt file)
        """
        # Load the YOLO model for ball detection
        self.model = YOLO(model_path)
    
    def detect_frame(self, frames):
        """
        Detect balls in frames using YOLO model with batch processing.
        
        Args:
            frames (list): List of image frames (numpy arrays)
            
        Returns:
            list: YOLO detection results for all frames
        """
        batch_size = 20  # Process 20 frames at a time to optimize memory usage
        detections = []  # Store all detection results
        
        # Loop through frames in batches
        for i in range(0, len(frames), batch_size):
            # Extract current batch of frames
            batch_frame = frames[i:i + batch_size]
            
            # Run YOLO prediction with confidence threshold 0.5
            detect = self.model.predict(batch_frame, conf=0.5)
            
            # Add batch results to overall detections list
            detections += detect
        
        return detections
    
    def get_objects_tracks(self, frames, stub_path=None, read_from_stub=False):
        """
        Track the ball across all frames and return bounding boxes.
        Selects the highest confidence ball detection per frame.
        
        Args:
            frames (list): List of video frames to process
            stub_path (str): File path to save/load cached tracking results
            read_from_stub (bool): If True, load cached results instead of processing
            
        Returns:
            list: List of dictionaries containing ball tracking for each frame
                  Format: [{1: {"bbox": [x1,y1,x2,y2]}}, ...] where key 1 represents the ball
        """
        
        # Try to load pre-computed tracks from stub file (cache)
        tracks = load_stubs(read_from_stub=read_from_stub, stub_path=stub_path)
        
        # If stub loading successful and matches number of frames, return cached results
        if tracks is not None:
            if len(tracks) == len(frames):
                return tracks
        
        # Step 1: Detect objects in all frames using YOLO
        detections = self.detect_frame(frames)
        
        # Step 2: Initialize tracks list
        tracks = []
        
        # Step 3: Process each frame's detections
        for num_frame, detection in enumerate(detections):
            # Get class names mapping (e.g., {0: "Ball", 1: "Player", ...})
            class_names = detection.names
            
            # Create inverse mapping (e.g., {"Ball": 0, "Player": 1, ...})
            class_names_inv = {v: k for k, v in class_names.items()}
            
            # Convert YOLO detection to Supervision format for compatibility
            detection_with_supervision = sv.Detections.from_ultralytics(detection)
            
            # Add empty dictionary for this frame
            tracks.append({})
            
            # Variables to track the best ball detection in this frame
            chosen_box = None   # Store the bounding box of the chosen ball
            max_conf = 0        # Track the highest confidence score found
            
            # Iterate through all detections in the current frame
            for detect in detection_with_supervision:
                # Extract bounding box coordinates and convert to list
                bbox = detect[0].tolist()
                
                # Get class ID (e.g., 0 for ball, 1 for player)
                cls = detect[3]
                
                # Get confidence score of this detection
                conf = detect[2]
                
                # Check if this detection is a ball
                if cls == class_names_inv["Ball"]:
                    # Keep the ball with highest confidence score
                    if max_conf < conf:
                        chosen_box = bbox
                        max_conf = conf
            
            # If a ball was found in this frame, store it with key 1
            if chosen_box is not None:
                tracks[num_frame][1] = {"bbox": chosen_box}
        
        # Save the tracking results to stub file for future use (caching)
        save_stubs(stubs_path=stub_path, object=tracks)
        
        return tracks
    
    def remove_wrong_detections(self, ball_position):
        """
        Remove incorrect ball detections based on movement consistency.
        If the ball moves too far between frames, that detection is considered wrong.
        
        Args:
            ball_position (list): List of ball position dictionaries per frame
            
        Returns:
            list: Filtered ball positions with wrong detections removed
        """
        max_allowed_distance = 25  # Maximum pixels the ball can move between frames
        last_good_frame_idx = -1   # Index of the last frame with valid ball detection
        
        # Iterate through all frames
        for i in range(len(ball_position)):
            # Extract bounding box for current frame (if exists)
            current_box = ball_position[i].get(1, {}).get("bbox", [])
            
            # Skip frames with no ball detection
            if len(current_box) == 0:
                continue
            
            # If this is the first valid detection, just record it and continue
            if last_good_frame_idx == -1:
                last_good_frame_idx = i
                continue
            
            # Get bounding box from the last valid frame
            last_good_bbox = ball_position[last_good_frame_idx].get(1, {}).get("bbox", [])
            
            # Calculate number of frames between current and last valid detection
            frame_gap = i - last_good_frame_idx
            
            # Adjust maximum allowed distance based on frame gap
            # More frames between detections = larger allowed movement
            adjusted_max_distance = max_allowed_distance * frame_gap
            
            # Calculate Euclidean distance between ball positions
            # Using top-left corners (x1, y1) of bounding boxes
            distance = np.linalg.norm(
                np.array(last_good_bbox[:2]) - 
                np.array(current_box[:2])
            )
            
            # If movement is too large, consider it a wrong detection and remove it
            if distance > adjusted_max_distance:
                ball_position[i] = {}  # Remove the detection
            else:
                # Update the last good frame index
                last_good_frame_idx = i
        
        return ball_position
    
    def interpolate_ball_position(self, ball_position):
        """
        Interpolate missing ball positions using pandas interpolation.
        Fills gaps where the ball wasn't detected.
        
        Args:
            ball_position (list): List of ball position dictionaries per frame
            
        Returns:
            list: Ball positions with missing values interpolated
        """
        
        # Extract bounding boxes from the dictionary format
        # Convert from [{1: {"bbox": [x1,y1,x2,y2]}}, ...] to [[x1,y1,x2,y2], ...]
        ball_position = [x.get(1, {}).get("bbox", []) for x in ball_position]
        
        # Convert to pandas DataFrame for easy interpolation
        # Columns: x1, y1, x2, y2 (bounding box coordinates)
        df_ball_position = pd.DataFrame(ball_position, columns=["x1", "y1", "x2", "y2"])
        
        # Interpolate missing values (linear interpolation by default)
        df_ball_position = df_ball_position.interpolate()
        
        # Fill any remaining NaN values at the beginning or end
        # bfill() = backward fill (use next valid value)
        # ffill() = forward fill (use previous valid value)
        df_ball_position = df_ball_position.bfill().ffill()
        
        # Convert back to the original dictionary format
        # [[x1,y1,x2,y2], ...] -> [{1: {"bbox": [x1,y1,x2,y2]}}, ...]
        ball_position = [{1: {"bbox": x}} for x in df_ball_position.to_numpy().tolist()]
        
        return ball_position