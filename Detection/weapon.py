from ultralytics import YOLO
from Detection.base import BaseDetection, DetectionResult


class WeaponDetection(BaseDetection):

    def __init__(self, model_path="yolov8n.pt", conf=0.45, imgsz=320):
        self.model_path = model_path
        self.model = None
        self.conf = conf
        self.imgsz = imgsz
        self.weapon_classes = [43, 76]  # knife, gun
        self.persistence_frames = 30
        self.persistence_counter = 0

    def setup(self):
        print("[WeaponDetection] Loading YOLO model...")
        self.model = YOLO(self.model_path)
        print("[WeaponDetection] Model ready")

    def name(self):
        return "Weapon Detection"

    def analyze(self, frame, context):
        detected = False
        annotations = []

        results = self.model(
            frame,
            verbose=False,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.weapon_classes,
            max_det=10,
        )

        for result in results:
            for box in result.boxes:
                detected = True
                self.persistence_counter = self.persistence_frames

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                annotations.append({
                    "type": "bbox",
                    "label": "WEAPON",
                    "coords": (x1, y1, x2, y2),
                    "color": (0, 0, 255),
                })

        if self.persistence_counter > 0:
            detected = True
            self.persistence_counter -= 1

        if detected:
            return DetectionResult(
                threat=True,
                threat_type="WEAPON",
                priority=100,
                annotations=annotations,
            )

        return None
