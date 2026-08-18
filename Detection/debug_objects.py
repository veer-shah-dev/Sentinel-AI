from ultralytics import YOLO
from Detection.base import BaseDetection, DetectionResult


class DebugObjectDetection(BaseDetection):
    """
    Debug-only detector:
    - Draws purple boxes for all detected objects
    - Shows class name + confidence
    - Never raises alerts
    """

    def __init__(self, model_path="yolo8-weapon-detection.pt", conf=0.35, imgsz=320, max_det=40):
        self.model_path = model_path
        self.model = None
        self.conf = conf
        self.imgsz = imgsz
        self.max_det = max_det

    def setup(self):
        print("[DebugObjectDetection] Loading YOLO model...")
        self.model = YOLO(self.model_path)
        print("[DebugObjectDetection] Model ready")

    def name(self):
        return "Debug Object Overlay"

    def analyze(self, frame, context):
        annotations = []

        results = self.model(
            frame,
            verbose=False,
            conf=self.conf,
            imgsz=self.imgsz,
            max_det=self.max_det,
        )

        for result in results:
            names = result.names

            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = names.get(cls_id, f"class_{cls_id}")
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                annotations.append({
                    "type": "bbox",
                    "label": f"{label} {confidence:.2f}",
                    "coords": (x1, y1, x2, y2),
                    "color": (255, 0, 255),
                })

        if annotations:
            return DetectionResult(
                threat=False,
                annotations=annotations,
            )

        return None
