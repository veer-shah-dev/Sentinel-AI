import cv2
import time
import os
import threading
from datetime import datetime
import winsound
import numpy as np

from Detection.context import DetectionContext
from alerts.event_bus import alert_bus
from Detection.debug_objects import DebugObjectDetection


class SentinelCamera:
    def __init__(self, video_source, width=640, height=360, output_fps=15, detection_fps=5):
        print("--- SENTINEL SYSTEM STARTUP ---")

        self.source = video_source
        self.width = width
        self.height = height
        self.output_fps = max(1, int(output_fps))
        self.output_interval = 1.0 / self.output_fps
        self.detection_interval = 1.0 / max(float(detection_fps), 0.5)

        self.context = DetectionContext()

        self.detections = [
            DebugObjectDetection(imgsz=256),
            # WeaponDetection(imgsz=256)
        ]

        for detector in self.detections:
            detector.setup()

        self.last_alert_time = 0
        self.alert_cooldown = 10

        self._running = True
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)

        self._latest_raw = None
        self._latest_jpeg = self.get_idle_frame()
        self._latest_seq = 0

        self._cached_annotations = []
        self._cached_threat = None

        os.makedirs("captures", exist_ok=True)

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self._capture_thread.start()
        self._detect_thread.start()
        self._render_thread.start()

        print("--- SENTINEL IS LIVE ---")

    # ---------------- ALERTS ---------------- #

    def play_siren(self):
        for _ in range(3):
            winsound.Beep(1000, 150)
            winsound.Beep(2500, 150)

    def trigger_alert(self, threat_type, frame):
        now = time.time()
        if now - self.last_alert_time < self.alert_cooldown:
            return

        self.last_alert_time = now
        threading.Thread(target=self.play_siren, daemon=True).start()

        filename = self.save_evidence(frame)

        alert_bus.publish({
            "type": threat_type,
            "timestamp": datetime.now().isoformat(),
            "image": filename,
        })

    def save_evidence(self, frame):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"threat_{timestamp}.jpg"
        path = os.path.join("captures", filename)
        cv2.imwrite(path, frame)
        print(f"[EVIDENCE] Saved {path}")
        return filename

    # ---------------- IDLE FRAME ---------------- #

    def get_idle_frame(self, message="NO VIDEO INPUT"):
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        cv2.putText(
            frame,
            message,
            (160, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            "CONNECT CAMERA OR UPLOAD FOOTAGE",
            (110, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

        _, buffer = cv2.imencode(".jpg", frame)
        return buffer.tobytes()

    # ---------------- INTERNAL PIPELINE ---------------- #

    def _capture_loop(self):
        while self._running:
            frame = self.source.read()
            if frame is None:
                time.sleep(0.01)
                continue

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            with self._lock:
                self._latest_raw = frame

    def _detect_loop(self):
        next_tick = time.perf_counter()

        while self._running:
            with self._lock:
                raw = None if self._latest_raw is None else self._latest_raw.copy()

            if raw is not None:
                self._run_detection(raw)

            self._sleep_to_next_tick(next_tick)
            next_tick += self.detection_interval

    def _render_loop(self):
        next_tick = time.perf_counter()

        while self._running:
            with self._lock:
                raw = None if self._latest_raw is None else self._latest_raw.copy()
                annotations = list(self._cached_annotations)
                active_threat = self._cached_threat

            if raw is None:
                self._publish_jpeg(self.get_idle_frame())
                self._sleep_to_next_tick(next_tick)
                next_tick += self.output_interval
                continue

            frame = raw

            for ann in annotations:
                if ann.get("type") != "bbox":
                    continue

                x1, y1, x2, y2 = ann["coords"]
                color = ann["color"]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    ann["label"],
                    (x1, max(y1 - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

            if active_threat:
                cv2.rectangle(frame, (0, 0), (self.width, self.height), (0, 0, 255), 6)

            _, buffer = cv2.imencode(".jpg", frame)
            self._publish_jpeg(buffer.tobytes())

            self._sleep_to_next_tick(next_tick)
            next_tick += self.output_interval

    def _run_detection(self, frame):
        self.context.frame_count += 1

        all_annotations = []
        threat_results = []

        for detector in self.detections:
            result = detector.analyze(frame, self.context)
            if not result:
                continue

            all_annotations.extend(result.annotations)

            if result.threat:
                threat_results.append(result)

        active_threat = (
            max(threat_results, key=lambda r: r.priority)
            if threat_results else None
        )

        if active_threat:
            self.trigger_alert(active_threat.threat_type, frame.copy())

        with self._lock:
            self._cached_annotations = all_annotations
            self._cached_threat = active_threat

    def _publish_jpeg(self, jpeg_bytes):
        with self._frame_ready:
            self._latest_jpeg = jpeg_bytes
            self._latest_seq += 1
            self._frame_ready.notify_all()

    def _sleep_to_next_tick(self, next_tick):
        delay = next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    # ---------------- EXTERNAL API ---------------- #

    def get_latest_jpeg(self, last_seq=None, timeout=1.0):
        with self._frame_ready:
            if last_seq is not None:
                deadline = time.time() + timeout
                while self._running and self._latest_seq == last_seq:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    self._frame_ready.wait(remaining)

            return self._latest_seq, self._latest_jpeg

    def get_frame(self):
        _, jpeg = self.get_latest_jpeg(timeout=0)
        return jpeg

    def release(self):
        if not self._running:
            return

        self._running = False
        try:
            self.source.release()
        finally:
            with self._frame_ready:
                self._frame_ready.notify_all()

        self._capture_thread.join(timeout=1.0)
        self._detect_thread.join(timeout=1.0)
        self._render_thread.join(timeout=1.0)
