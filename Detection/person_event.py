from typing import Any, Dict, List

from ultralytics import YOLO


class PersonEventDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35, imgsz: int = 320):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(self.model_path)

    def detect(self, frame) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        results = self.model(
            frame,
            verbose=False,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=[0],
            max_det=30,
        )

        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                events.append({
                    "label": "person",
                    "confidence": round(confidence, 4),
                    "bounding_box": [x1, y1, x2, y2],
                })

        return events
