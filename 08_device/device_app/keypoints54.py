"""Map MediaPipe Holistic output to the 54-point layout used in training (data contract, meeting point 2).

Body (12): nose, neck, rightEye, leftEye, rightEar, leftEar, rightShoulder, leftShoulder,
rightElbow, leftElbow, rightWrist, leftWrist. Neck = midpoint of the shoulders.
Then 21 left-hand and 21 right-hand points. Missing points are zeros. The face mesh is never kept.

MediaPipe Pose indices: nose 0, left eye 2, right eye 5, left ear 7, right ear 8, left shoulder 11,
right shoulder 12, left elbow 13, right elbow 14, left wrist 15, right wrist 16.
"""
import numpy as np

POSE_IDX = {"nose": 0, "rightEye": 5, "leftEye": 2, "rightEar": 8, "leftEar": 7, "rightShoulder": 12,
            "leftShoulder": 11, "rightElbow": 14, "leftElbow": 13, "rightWrist": 16, "leftWrist": 15}
BODY_ORDER = ["nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar", "rightShoulder", "leftShoulder",
              "rightElbow", "leftElbow", "rightWrist", "leftWrist"]


def to54(pose, left_hand, right_hand):
    """pose: (33, 2) or None. left_hand, right_hand: (21, 2) or None. Image coordinates 0 to 1. Returns (54, 2)."""
    out = np.zeros((54, 2), dtype=np.float32)
    if pose is not None:
        pose = np.asarray(pose, dtype=np.float32)
        for i, name in enumerate(BODY_ORDER):
            if name == "neck":
                out[i] = (pose[11] + pose[12]) / 2.0
            else:
                out[i] = pose[POSE_IDX[name]]
    if left_hand is not None:
        out[12:33] = np.asarray(left_hand, dtype=np.float32)
    if right_hand is not None:
        out[33:54] = np.asarray(right_hand, dtype=np.float32)
    return out


def from_mediapipe(results):
    """Convert a MediaPipe Holistic result object. Face landmarks are ignored on purpose (data minimisation)."""
    def arr(lms, n):
        return None if lms is None else np.array([[p.x, p.y] for p in lms.landmark[:n]], dtype=np.float32)
    return to54(arr(results.pose_landmarks, 33), arr(results.left_hand_landmarks, 21), arr(results.right_hand_landmarks, 21))
