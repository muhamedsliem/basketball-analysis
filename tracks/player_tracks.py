from ultralytics import YOLO
import supervision as sv 
import sys
sys.path.append("../")
from utils import save_stubs, load_stubs


class PlayerTracker:
    """
    Tracks players in video frames using YOLO object detection and ByteTrack algorithm.
    Handles batch processing, object tracking, and caching results using stubs.
    """
    
    def __init__(self, model_path):
        """
        Initialize the PlayerTracker with a YOLO model and ByteTrack tracker.
        
        Args:
            model_path (str): Path to the YOLO model weights file (.pt file)
        """
        # Load the YOLO model for object detection
        self.model = YOLO(model_path)
        
        # Initialize ByteTrack for tracking objects across frames
        self.tracker = sv.ByteTrack()
    
    def detect_frame(self, frames):
        """
        Detect objects in frames using YOLO model with batch processing.
        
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
            batch_frames = frames[i:i + batch_size]
            
            # Run YOLO prediction on the batch with confidence threshold 0.5
            batch_detection = self.model.predict(batch_frames, conf=0.5)
            
            # Add batch results to overall detections list
            detections += batch_detection
        
        return detections
    
    def get_objects_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Track objects (players) across all frames and return their bounding boxes with track IDs.
        
        Args:
            frames (list): List of video frames to process
            read_from_stub (bool): If True, load cached results instead of processing
            stub_path (str): File path to save/load cached tracking results
            
        Returns:
            list: List of dictionaries containing tracking information for each frame
                  Format: [{track_id: {"bbox": [x1,y1,x2,y2]}}, ...]
        """
        
        # Try to load pre-computed tracks from stub file (cache)
        tracks = load_stubs(read_from_stub=read_from_stub, stub_path=stub_path)
        
        # If stub loading successful and matches number of frames, return cached results
        if tracks is not None:
            if len(tracks) == len(frames):
                return tracks
        
        # Step 1: Detect objects in all frames using YOLO
        detections = self.detect_frame(frames)
        
        # Step 2: Initialize tracks list - one dictionary per frame
        tracks = [{} for _ in range(len(frames))]
        
        # Step 3: Process each frame's detections
        for num_frame, detection in enumerate(detections):
            # Get class names mapping (e.g., {0: "Player", 1: "Ball", ...})
            cls_names = detection.names
            
            # Create inverse mapping (e.g., {"Player": 0, "Ball": 1, ...})
            cls_names_inv = {v: k for k, v in cls_names.items()}
            
            # Convert YOLO detection to Supervision format for compatibility
            detection_supervision = sv.Detections.from_ultralytics(detection)
            
            # Update tracker with current frame's detections to assign track IDs
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)
            
            # Step 4: Filter and store only player detections
            for frame_detection in detection_with_tracks:
                # Extract bounding box coordinates and convert to list
                bbox = frame_detection[0].tolist()
                
                # Get class ID (e.g., 0 for player, 1 for ball)
                cls_id = frame_detection[3]
                
                # Get unique track ID assigned by ByteTrack
                track_id = frame_detection[4]
                
                # Only store detections that are classified as "Player"
                if cls_id == cls_names_inv["Player"]:
                    # Store player's bounding box with their track ID for this frame
                    tracks[num_frame][track_id] = {"bbox": bbox}
        
        # Save the tracking results to stub file for future use (caching)
        save_stubs(stub_path, tracks)
        
        return tracks