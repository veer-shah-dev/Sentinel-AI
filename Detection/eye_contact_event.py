from typing import Any, Dict, List

import cv2


class EyeContactDetector:
    def __init__(self):
        # Lazy import to avoid forcing mediapipe import when not requested.
        import mediapipe as mp  # type: ignore

        self.mp = mp
        self.face_mesh = self.mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=3,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )

    def _estimate_facing_confidence(self, landmarks) -> float:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]

        eye_span = right_eye.x - left_eye.x
        if eye_span <= 1e-6:
            return 0.0

        ratio = (nose.x - left_eye.x) / eye_span
        yaw_score = max(0.0, 1.0 - abs(ratio - 0.5) * 2.0)
        return float(yaw_score)

    def detect(self, frame) -> List[Dict[str, Any]]:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        events: List[Dict[str, Any]] = []
        if not results.multi_face_landmarks:
            return events

        for face_landmarks in results.multi_face_landmarks:
            pts = face_landmarks.landmark
            facing_conf = self._estimate_facing_confidence(pts)

            if facing_conf < 0.7:
                continue

            xs = [int(p.x * w) for p in pts]
            ys = [int(p.y * h) for p in pts]
            x1, x2 = max(0, min(xs)), min(w - 1, max(xs))
            y1, y2 = max(0, min(ys)), min(h - 1, max(ys))

            events.append({
                "label": "eye_contact_candidate",
                "confidence": round(facing_conf, 4),
                "bounding_box": [x1, y1, x2, y2],
            })

        return events
