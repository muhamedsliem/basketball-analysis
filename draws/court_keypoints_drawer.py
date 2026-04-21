import supervision as sv


class KeyPointsDrawer:
    """
    A utility class for drawing keypoints on video frames.
    Used for visualizing court/pitch keypoints (e.g., corners, lines, goal posts) 
    detected by models like YOLO keypoint detection.
    """
    
    def __init__(self):
        """
        Initialize the KeyPointsDrawer with default styling parameters.
        """
        # Define the color for keypoints using hex format (bright red)
        # This color will be used for both the points and their labels
        self.keypoint_color = "#ff2c2c"  # Bright red color
    
    def draw(self, frames, court_keypoints):
        """
        Draw keypoints and their labels on each frame in the video sequence.
        
        Args:
            frames (list): List of video frames (numpy arrays) to annotate
            court_keypoints (list): List of keypoint detection results for each frame
                                    Typically comes from YOLO keypoint detection model
                                    Format: YOLO KeyPoints detection objects
        
        Returns:
            list: List of annotated frames with keypoints and labels drawn
                  Same length as input frames list
        """
        
        # Initialize the vertex (point) annotator for drawing the keypoints
        # This annotator draws circles at each keypoint location
        vertex_annotator = sv.VertexAnnotator(
            color=sv.Color.from_hex(self.keypoint_color),  # Convert hex color to supervision Color object
            radius=8  # Radius of the drawn points in pixels
        )
        
        # Initialize the vertex label annotator for adding text labels to keypoints
        # This annotator adds numeric labels next to each keypoint
        vertex_annotator_label = sv.VertexLabelAnnotator(
            color=sv.Color.from_hex(self.keypoint_color),  # Outline color of the label
            text_color=sv.Color.WHITE,  # Color of the text inside the label
            text_thickness=1  # Thickness of the text stroke
        )
        
        # List to store all annotated frames
        output_frames = []
        
        # Iterate through each frame with its corresponding keypoints
        for index, frame in enumerate(frames):
            # Create a copy of the original frame to avoid modifying it
            # This preserves the original frames for other processing
            annotated_frame = frame.copy()
            
            # Get the keypoints for the current frame
            keypoints = court_keypoints[index]
            
            # Convert YOLO keypoints format to supervision KeyPoints format
            # This makes the keypoints compatible with supervision annotators
            sv_keypoints = sv.KeyPoints.from_ultralytics(keypoints)
            
            # Step 1: Draw the keypoints (circles) on the frame
            annotated_frame = vertex_annotator.annotate(
                scene=annotated_frame,  # The frame to draw on
                key_points=sv_keypoints  # The keypoints to draw
            )
            
            # Step 2: Draw labels (numbers) for each keypoint
            annotated_frame = vertex_annotator_label.annotate(
                scene=annotated_frame,  # The frame to draw on
                key_points=sv_keypoints  # The keypoints to label
            )
            
            # Add the annotated frame to the output list
            output_frames.append(annotated_frame)
        
        # Return all annotated frames
        return output_frames