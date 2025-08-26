import cv2
import socket
import json
import time
import mediapipe as mp
import numpy as np

SEND_IP = "127.0.0.1"
SEND_PORT = 5006
SMOOTHING = 0.6
DRAW = True
USE_WORLD = True

# MediaPipe init
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

cap = cv2.VideoCapture(0)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

IDX = {
    "L_SHOULDER": 11,
    "R_SHOULDER": 12,
    "L_ELBOW": 13,
    "R_ELBOW": 14,
    "L_WRIST": 15,
    "R_WRIST": 16,
    "L_HIP": 23,
    "R_HIP": 24,
}

prev_pts = None

def lowpass(prev, cur, a: float):
    if prev is None:
        return cur
    return prev * a + cur * (1.0 - a)

def mp_to_np(landmarks):
    if landmarks is None:
        return None
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

def calc_vectors(pts):
    V = {}

    def v(a, b):
        return pts[b] - pts[a]

    V["L_UPPERARM"] = v(IDX["L_SHOULDER"], IDX["L_ELBOW"])
    V["R_UPPERARM"] = v(IDX["R_SHOULDER"], IDX["R_ELBOW"])
    V["L_FOREARM"] = v(IDX["L_ELBOW"], IDX["L_WRIST"])
    V["R_FOREARM"] = v(IDX["R_ELBOW"], IDX["R_WRIST"])
    V["L_PALM"] = V["L_FOREARM"].copy()
    V["R_PALM"] = V["R_FOREARM"].copy()
    V["HIPS"] = v(IDX["L_HIP"], IDX["R_HIP"])

    return V

def normalize_vec(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v * 0.0

try:
    if not cap.isOpened():
        raise RuntimeError("Camera failed to open. Try a different index (e.g., 1) or check permissions.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(frame_rgb)

        if res.pose_landmarks:
            pts_cam = mp_to_np(res.pose_landmarks.landmark)
            pts_world = (
                mp_to_np(getattr(res, "pose_world_landmarks", None).landmark)
                if (USE_WORLD and getattr(res, "pose_world_landmarks", None))
                else None
            )
            pts = pts_world if pts_world is not None else pts_cam
            
            pts = pts.copy()
            pts[:, 2] *= -1.0

            if prev_pts is None:
                prev_pts = pts.copy()
            else:
                prev_pts = lowpass(prev_pts, pts, SMOOTHING)

            V = calc_vectors(prev_pts)
            Vn = {k: normalize_vec(v) for k, v in V.items()}

            payload = {
                "t": time.time(),
                "vectors": {k: Vn[k].tolist() for k in Vn},
            }
            sock.sendto(json.dumps(payload).encode("utf-8"), (SEND_IP, SEND_PORT))

            if DRAW:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                cv2.putText(
                    frame,
                    "Streaming arms & hips -> Blender (UDP 5006)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

        if DRAW:
            cv2.imshow("Pose Stream", frame)

        # ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
