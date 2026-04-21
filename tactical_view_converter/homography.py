import numpy as np
import cv2 


class Homography:
    """
    A class to compute and apply homography transformations between two planes.
    Homography maps points from a source plane to a target plane using a 3x3 transformation matrix.
    Useful for perspective correction, image stitching, and projecting coordinates onto a field/pitch.
    """
    
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        """
        Initialize the homography transformation by computing the transformation matrix.
        
        Args:
            source (np.ndarray): Source points in the original image/plane.
                                 Shape: (N, 2) where N is number of points.
                                 Each row: [x, y] coordinates.
            target (np.ndarray): Target points in the destination plane.
                                 Shape: (N, 2) where N is number of points.
                                 Each row: [x, y] coordinates.
        
        Raises:
            ValueError: If source and target have different shapes.
            ValueError: If points are not 2D coordinates (x, y only).
            ValueError: If homography matrix cannot be computed (e.g., insufficient points or collinear points).
        """
        
        # Validate that source and target have the same number of points
        if source.shape != target.shape:
            raise ValueError("Source and target must have the same shape.")
        
        # Validate that points are 2D (x and y coordinates only, no z)
        if source.shape[1] != 2:
            raise ValueError("Source and target points must be 2D coordinates.")
        
        # Convert points to float32 for better precision in OpenCV calculations
        source = source.astype(np.float32)
        target = target.astype(np.float32)
        
        # Compute the homography matrix using Direct Linear Transform (DLT) algorithm
        # cv2.findHomography finds the perspective transformation between two planes
        # Returns: (homography_matrix, mask_of_inliers)
        # We only need the matrix, so we ignore the mask with '_'
        self.m, _ = cv2.findHomography(source, target)
        
        # Check if homography computation was successful
        # This can fail if:
        # - Less than 4 points provided (need minimum 4 point correspondences)
        # - Points are collinear or degenerate
        # - No valid transformation exists
        if self.m is None:
            raise ValueError("Homography matrix could not be calculated.")
    
    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        Apply the homography transformation to a set of points.
        Projects points from the source plane to the target plane.
        
        Args:
            points (np.ndarray): Points to transform in the source plane.
                                 Shape: (N, 2) where N is number of points.
                                 Each row: [x, y] coordinates.
        
        Returns:
            np.ndarray: Transformed points in the target plane.
                        Shape: (N, 2) with same number of points as input.
                        Returns empty array if input is empty.
        
        Raises:
            ValueError: If points are not 2D coordinates.
        """
        
        # Handle empty input gracefully - return as-is
        if points.size == 0:
            return points
        
        # Validate that input points are 2D coordinates
        if points.shape[1] != 2:
            raise ValueError("Points must be 2D coordinates.")
        
        # Reshape points to the format expected by cv2.perspectiveTransform
        # Expected shape: (N, 1, 2) where N is number of points
        # -1 tells numpy to infer the dimension automatically
        points = points.reshape(-1, 1, 2).astype(np.float32)
        
        # Apply perspective transformation using the homography matrix
        # This performs the actual projection: point' = H * point
        # Where H is the 3x3 homography matrix
        points = cv2.perspectiveTransform(points, self.m)
        
        # Reshape back to original format (N, 2) and return as float32
        return points.reshape(-1, 2).astype(np.float32)