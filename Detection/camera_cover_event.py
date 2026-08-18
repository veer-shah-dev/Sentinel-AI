from typing import Any, Dict

import cv2


class CameraCoverDetector:
    def detect(self, frame) -> Dict[str, Any]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())
        std_dev = float(gray.std())
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        dark_score = max(0.0, (45.0 - mean_brightness) / 45.0)
        flat_score = max(0.0, (25.0 - std_dev) / 25.0)
        texture_score = max(0.0, (80.0 - lap_var) / 80.0)

        cover_conf = min(1.0, 0.45 * dark_score + 0.25 * flat_score + 0.3 * texture_score)
        is_cover = cover_conf >= 0.6

        return {
            "is_cover": is_cover,
            "confidence": round(cover_conf, 4),
            "stats": {
                "mean_brightness": round(mean_brightness, 3),
                "std_dev": round(std_dev, 3),
                "laplacian_variance": round(lap_var, 3),
            },
        }
