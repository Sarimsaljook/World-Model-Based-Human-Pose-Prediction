from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose


@dataclass
class PoseSequence:
    pose: np.ndarray  # (T,33,4) -> x,y,z,visibility
    fps: float
    frame_count: int
    video_name: str


class MediaPipeSinglePoseExtractor:
    def __init__(self, model_complexity: int = 1) -> None:
        self.model_complexity = model_complexity

    def extract(self, video_path: str | Path, max_frames: int = 0) -> Optional[PoseSequence]:
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        name = video_path.stem

        poses = []
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                if max_frames > 0 and idx > max_frames:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose_model.process(rgb)

                if res.pose_landmarks is None:
                    # Fill with NaNs for missing frame (we’ll handle later)
                    poses.append(np.full((33, 4), np.nan, dtype=np.float32))
                else:
                    lm = res.pose_landmarks.landmark
                    arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)
                    poses.append(arr)

        cap.release()
        if len(poses) == 0:
            return None

        pose_arr = np.stack(poses, axis=0)  # (T,33,4)
        return PoseSequence(pose=pose_arr, fps=fps, frame_count=frames, video_name=name)
