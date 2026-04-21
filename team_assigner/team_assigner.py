import cv2
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import sys
sys.path.append("../")
from utils import load_stubs, save_stubs


class TeamAssigner:
    """
    Assigns players to teams based on their shirt colors using a CLIP (Contrastive Language-Image Pre-training) model.
    Uses fashion-focused CLIP model to classify player clothing into predefined team categories.
    """
    
    def __init__(self, team_1_class_names="white shirt", team_2_class_names="dark red shirt"):
        """
        Initialize the TeamAssigner with team descriptions.
        
        Args:
            team_1_class_names (str): Text description of team 1's appearance (e.g., "white shirt")
            team_2_class_names (str): Text description of team 2's appearance (e.g., "dark red shirt")
        """
        # Store team description texts for classification
        self.team_1_class_names = team_1_class_names
        self.team_2_class_names = team_2_class_names
        
        # Dictionary to cache team assignments for each player ID
        # Format: {player_id: team_id} where team_id is 1 or 2
        self.player_team_dict = {}
    
    def load_model(self):
        """
        Load the CLIP model and processor for image-text matching.
        Uses a fashion-specialized CLIP model for better clothing recognition.
        """
        # Load pre-trained fashion CLIP model for clothing classification
        self.model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
        
        # Load the corresponding processor to handle text and image inputs
        self.processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
    
    def get_player_color(self, frame, bbox):
        """
        Extract player's shirt region from frame and classify using CLIP model.
        
        Args:
            frame (numpy.ndarray): Video frame containing the player
            bbox (list): Bounding box coordinates [x1, y1, x2, y2] of the player
            
        Returns:
            str: Team description that best matches the player's shirt
        """
        # Step 1: Crop the player region from the frame using bounding box
        # Extract region from y1:y2 and x1:x2
        image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
        
        # Step 2: Convert color space from BGR (OpenCV default) to RGB (PIL default)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Step 3: Convert numpy array to PIL Image for CLIP processor
        pil_image = Image.fromarray(rgb_image)
        
        # Step 4: Prepare text descriptions for both teams
        classes = [self.team_1_class_names, self.team_2_class_names]
        
        # Step 5: Process the image and text for the model
        inputs = self.processor(
            text=classes,           # Team descriptions
            images=pil_image,       # Player cropped image
            return_tensors="pt",    # Return PyTorch tensors
            padding=True            # Pad text inputs to same length
        )
        
        # Step 6: Run inference through CLIP model
        outputs = self.model(**inputs)
        
        # Get similarity scores between image and each text description
        logits_per_image = outputs.logits_per_image
        
        # Convert logits to probabilities using softmax
        probs = logits_per_image.softmax(dim=1)
        
        # Select the class with highest probability (best matching team)
        class_names = classes[probs.argmax(dim=1)[0]]
        
        return class_names
    
    def get_player_team(self, frame, player_bbox, player_id):
        """
        Determine team assignment for a single player.
        Uses caching to avoid re-classifying the same player in different frames.
        
        Args:
            frame (numpy.ndarray): Video frame containing the player
            player_bbox (list): Bounding box coordinates of the player
            player_id (int): Unique identifier for the player (from tracker)
            
        Returns:
            int: Team ID (1 for team 1, 2 for team 2)
        """
        # Check if we already assigned this player in a previous frame
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        
        # Classify the player's shirt color using CLIP
        player_color = self.get_player_color(frame, player_bbox)
        
        # Default to team 2 (2 is usually the away/second team)
        team_id = 2
        
        # If player matches team 1 description, assign to team 1
        if player_color == self.team_1_class_names:
            team_id = 1
        
        # Cache the assignment for future frames
        self.player_team_dict[int(player_id)] = team_id
        
        return team_id
    
    def get_players_team_across_frame(self, video_frames, player_tracks, read_from_stubs=False, stub_path=None):
        """
        Assign teams to all players across all video frames.
        
        Args:
            video_frames (list): List of all video frames
            player_tracks (list): Tracking information for players in each frame
                                  Format: [{player_id: {"bbox": [x1,y1,x2,y2]}}, ...]
            read_from_stubs (bool): If True, load cached assignments instead of processing
            stub_path (str): File path to save/load cached team assignments
            
        Returns:
            list: Team assignments for each frame
                  Format: [{player_id: team_id}, ...] where team_id is 1 or 2
        """
        
        # Try to load pre-computed team assignments from stub file (cache)
        player_assignment = load_stubs(read_from_stub=read_from_stubs, stub_path=stub_path)
        
        # If stub loading successful and matches number of frames, return cached results
        if player_assignment is not None:
            if len(player_assignment) == len(video_frames):
                return player_assignment
        
        # Load the CLIP model (only once)
        self.load_model()
        
        # Initialize list to store assignments for each frame
        player_assignment = []
        
        # Process each frame in the video
        for num_frame, player_track in enumerate(player_tracks):
            # Add empty dictionary for this frame's assignments
            player_assignment.append({})
            
            # Reset the player-team cache every 50 frames
            # This prevents stale assignments if a player changes jersey or lighting changes
            if num_frame % 50 == 0:
                self.player_team_dict = {}
            
            # Process each player detected in the current frame
            for player_id, track in player_track.items():
                # Get team assignment for this player
                team = self.get_player_team(
                    video_frames[num_frame],  # Current frame
                    track["bbox"],            # Player's bounding box
                    player_id                 # Unique player identifier
                )
                
                # Store assignment for this frame and player
                player_assignment[num_frame][player_id] = team
        
        # Save the team assignments to stub file for future use (caching)
        save_stubs(stubs_path=stub_path, object=player_assignment)
        
        return player_assignment