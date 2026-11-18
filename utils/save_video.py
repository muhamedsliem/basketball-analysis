import cv2
import os


def read_video(video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Video has no frames: {video_path}")
    return frames



def save_video(output_video_frames, output_video_path, fps=24.0):
    if not output_video_frames:
        raise ValueError("No frames to save")

    folder = os.path.dirname(output_video_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    height, width = output_video_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Cannot open video writer: {output_video_path}")

    try:
        for frame in output_video_frames:
            out.write(frame)
    finally:
        out.release()            
        