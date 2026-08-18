import os
import cv2
import json
import uuid
import time
import hmac
import queue
import hashlib
import threading
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from Detection.camera_cover_event import CameraCoverDetector
from Detection.eye_contact_event import EyeContactDetector
from Detection.person_event import PersonEventDetector
from Detection.weapon_event import WeaponEventDetector
from temporal_tracking import FrameDifferenceGate, TemporalBoxTracker, TemporalObjectTrack

SUPPORTED_DETECTIONS = (
    "weapon",
    "restricted_area_entry",
    "restricted_area_loitering",
    "unusual_eye_contact",
    "camera_covering",
    "person_detected",
    "crowd_detected",
    "no_person_present",
)

THREAT_LEVELS = {
    "weapon": "high",
    "restricted_area_entry": "medium",
    "restricted_area_loitering": "high",
    "unusual_eye_contact": "medium",
    "camera_covering": "high",
    "person_detected": "low",
    "crowd_detected": "medium",
    "no_person_present": "low",
}

DESCRIPTIONS = {
    "weapon": "Potential weapon detected in the scene.",
    "restricted_area_entry": "A person entered a restricted area.",
    "restricted_area_loitering": "A person is loitering in a restricted area.",
    "unusual_eye_contact": "Sustained direct eye contact detected.",
    "camera_covering": "Camera appears to be obstructed or covered.",
    "person_detected": "At least one person is visible in the stream.",
    "crowd_detected": "Crowd threshold exceeded for the configured duration.",
    "no_person_present": "No people detected for the configured duration.",
}


@dataclass
class LiveStreamSession:
    stream_id: str
    source_url: str
    payload: Dict[str, Any]
    status: str = "starting"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    started_at: Optional[str] = None
    stopped_at: Optional[str] = None
    error: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    source_fps: Optional[float] = None
    processed_frames: int = 0
    events_count: int = 0


class LiveStreamAnalysisService:
    def __init__(self, captures_dir: str = "captures"):
        self.captures_dir = captures_dir
        os.makedirs(self.captures_dir, exist_ok=True)

        self.lock = threading.Lock()
        self.sessions: Dict[str, LiveStreamSession] = {}
        self.events_by_stream: Dict[str, List[Dict[str, Any]]] = {}
        self.subscribers: Dict[str, List["queue.Queue[Dict[str, Any]]"]] = {}
        self.stop_flags: Dict[str, threading.Event] = {}
        self.threads: Dict[str, threading.Thread] = {}
        self.max_events_per_stream = 1000

        self.weapon_detector: Optional[WeaponEventDetector] = None
        self.person_detector: Optional[PersonEventDetector] = None
        self.eye_detector: Optional[EyeContactDetector] = None
        self.cover_detector: Optional[CameraCoverDetector] = None

    def start_session(self, source_url: str, payload: Dict[str, Any]) -> LiveStreamSession:
        stream_id = str(uuid.uuid4())
        session = LiveStreamSession(
            stream_id=stream_id,
            source_url=source_url,
            payload=payload,
        )

        stop_event = threading.Event()
        worker = threading.Thread(
            target=self._run_session,
            args=(stream_id,),
            daemon=True,
        )

        with self.lock:
            self.sessions[stream_id] = session
            self.events_by_stream[stream_id] = []
            self.subscribers[stream_id] = []
            self.stop_flags[stream_id] = stop_event
            self.threads[stream_id] = worker

        worker.start()
        return session

    def get_session(self, stream_id: str) -> Optional[LiveStreamSession]:
        with self.lock:
            return self.sessions.get(stream_id)

    def list_sessions(self, limit: int = 25) -> List[LiveStreamSession]:
        with self.lock:
            sessions = list(self.sessions.values())
        sessions.sort(key=lambda s: s.created_at, reverse=True)
        return sessions[:limit]

    def stop_session(self, stream_id: str) -> bool:
        with self.lock:
            stop_flag = self.stop_flags.get(stream_id)
            session = self.sessions.get(stream_id)

        if not stop_flag or not session:
            return False

        stop_flag.set()
        self._set_session_status(session, "stopping")
        return True

    def subscribe(self, stream_id: str) -> Optional["queue.Queue[Dict[str, Any]]"]:
        with self.lock:
            if stream_id not in self.sessions:
                return None
            q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
            self.subscribers[stream_id].append(q)
            return q

    def unsubscribe(self, stream_id: str, q: "queue.Queue[Dict[str, Any]]"):
        with self.lock:
            subscribers = self.subscribers.get(stream_id)
            if not subscribers:
                return
            try:
                subscribers.remove(q)
            except ValueError:
                pass

    def list_events(self, stream_id: str, after_seq: int = 0, limit: int = 100) -> Optional[List[Dict[str, Any]]]:
        with self.lock:
            events = self.events_by_stream.get(stream_id)
            if events is None:
                return None
            filtered = [event for event in events if int(event.get("seq", 0)) > after_seq]
        return filtered[:limit]

    def _set_session_status(self, session: LiveStreamSession, status: str, error: Optional[str] = None):
        with self.lock:
            session.status = status
            session.error = error
            session.updated_at = datetime.utcnow().isoformat() + "Z"
            if status == "running" and session.started_at is None:
                session.started_at = session.updated_at
            if status in ("stopped", "failed") and session.stopped_at is None:
                session.stopped_at = session.updated_at

    def _ensure_detectors(self, detections: List[str]):
        if "weapon" in detections and self.weapon_detector is None:
            self.weapon_detector = WeaponEventDetector()

        person_needed = {
            "restricted_area_entry",
            "restricted_area_loitering",
            "person_detected",
            "crowd_detected",
            "no_person_present",
        }
        if any(name in detections for name in person_needed) and self.person_detector is None:
            self.person_detector = PersonEventDetector()

        if "unusual_eye_contact" in detections and self.eye_detector is None:
            self.eye_detector = EyeContactDetector()

        if "camera_covering" in detections and self.cover_detector is None:
            self.cover_detector = CameraCoverDetector()

    def _normalize_polygon(self, polygon: List[List[float]], width: int, height: int) -> List[Tuple[int, int]]:
        points: List[Tuple[int, int]] = []
        for point in polygon:
            if len(point) != 2:
                continue

            x, y = float(point[0]), float(point[1])
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                px = int(x * width)
                py = int(y * height)
            else:
                px = int(x)
                py = int(y)

            points.append((px, py))

        return points

    def _save_screenshot(self, stream_id: str, event_type: str, frame) -> str:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
        filename = f"live_{stream_id[:8]}_{event_type}_{ts}.jpg"
        path = os.path.join(self.captures_dir, filename)
        cv2.imwrite(path, frame)
        return filename

    def _weapon_track_details(self, track: TemporalObjectTrack) -> Dict[str, Any]:
        duration_sec = max(0.0, float(track.end_ts - track.start_ts))
        return {
            "track_id": int(track.track_id),
            "from_frame": int(track.start_frame),
            "to_frame": int(track.end_frame),
            "from_stream_elapsed_sec": round(float(track.start_ts), 3),
            "to_stream_elapsed_sec": round(float(track.end_ts), 3),
            "duration_sec": round(duration_sec, 3),
            "sampled_steps": int(track.observed_steps),
            "detection_hits": int(track.hit_count),
            "missed_steps": int(track.observed_steps - track.hit_count),
            "presence_ratio": round(float(track.presence_ratio), 4),
            "avg_confidence": round(float(track.avg_confidence), 4),
            "peak_confidence": round(float(track.best_confidence), 4),
        }

    def _publish_event(self, stream_id: str, event: Dict[str, Any]):
        subscribers: List["queue.Queue[Dict[str, Any]]"] = []

        with self.lock:
            session = self.sessions.get(stream_id)
            if not session:
                return

            events = self.events_by_stream.setdefault(stream_id, [])
            seq = int(events[-1]["seq"]) + 1 if events else 1
            event["seq"] = seq
            events.append(event)
            if len(events) > self.max_events_per_stream:
                del events[: len(events) - self.max_events_per_stream]

            session.events_count += 1
            session.updated_at = datetime.utcnow().isoformat() + "Z"

            subscribers = list(self.subscribers.get(stream_id, []))

        for q in subscribers:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

        self._post_event_callback(stream_id, event)

    def _event_payload(
        self,
        stream_id: str,
        event_type: str,
        confidence: float,
        frame_index: int,
        stream_elapsed_sec: float,
        bounding_box: List[int],
        screenshot_filename: str,
        details: Optional[Dict[str, Any]] = None,
        label: Optional[str] = None,
        from_frame: Optional[int] = None,
        to_frame: Optional[int] = None,
        from_stream_elapsed_sec: Optional[float] = None,
        to_stream_elapsed_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        effective_from_frame = int(frame_index if from_frame is None else from_frame)
        effective_to_frame = int(frame_index if to_frame is None else to_frame)
        effective_from_ts = float(stream_elapsed_sec if from_stream_elapsed_sec is None else from_stream_elapsed_sec)
        effective_to_ts = float(stream_elapsed_sec if to_stream_elapsed_sec is None else to_stream_elapsed_sec)
        payload = {
            "stream_id": stream_id,
            "event_type": event_type,
            "threat": THREAT_LEVELS.get(event_type, "low"),
            "description": DESCRIPTIONS.get(event_type, event_type),
            "confidence": round(float(confidence), 4),
            "frame_index": int(frame_index),
            "stream_elapsed_sec": round(float(stream_elapsed_sec), 3),
            "from_frame": effective_from_frame,
            "to_frame": effective_to_frame,
            "from_stream_elapsed_sec": round(effective_from_ts, 3),
            "to_stream_elapsed_sec": round(effective_to_ts, 3),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "bounding_box": [int(v) for v in bounding_box],
            "screenshot": {
                "filename": screenshot_filename,
                "url": f"/captures/{screenshot_filename}",
            },
            "label": label or event_type,
            "details": details or {},
        }
        return payload

    def _post_event_callback(self, stream_id: str, event: Dict[str, Any]):
        with self.lock:
            session = self.sessions.get(stream_id)
            if not session:
                return
            callback_url = session.payload.get("callback_url")
            callback_secret = session.payload.get("callback_secret")
            custom_headers = session.payload.get("callback_headers") or {}
            callback_retries = int(session.payload.get("callback_retries", 2))

        if not callback_url:
            return

        callback_retries = max(1, min(callback_retries, 10))

        body = json.dumps(event, separators=(",", ":"))
        headers = {"Content-Type": "application/json"}

        if callback_secret:
            signature = hmac.new(
                callback_secret.encode("utf-8"),
                body.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            headers["X-Sentinel-Signature"] = f"sha256={signature}"

        if isinstance(custom_headers, dict):
            for k, v in custom_headers.items():
                headers[str(k)] = str(v)

        for _ in range(callback_retries):
            try:
                response = requests.post(callback_url, data=body, headers=headers, timeout=5)
                if 200 <= response.status_code < 300:
                    return
            except Exception:
                pass
            time.sleep(1)

    def _run_session(self, stream_id: str):
        with self.lock:
            session = self.sessions.get(stream_id)
            stop_flag = self.stop_flags.get(stream_id)

        if not session or not stop_flag:
            return

        try:
            payload = session.payload
            detections = payload.get("detections") or []
            if not detections:
                raise ValueError("No detections requested")

            self._ensure_detectors(detections)

            cap = cv2.VideoCapture(session.source_url)
            if not cap.isOpened():
                raise RuntimeError("Failed to open live stream URL")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if source_fps <= 0:
                source_fps = 25.0

            with self.lock:
                session.width = width
                session.height = height
                session.source_fps = round(source_fps, 3)

            sample_fps = float(payload.get("frame_sample_fps", 2.0))
            sample_fps = max(0.5, min(sample_fps, source_fps))
            sample_interval = 1.0 / sample_fps

            restricted_areas_cfg = payload.get("restricted_areas", [])
            restricted_areas: List[Dict[str, Any]] = []
            for area in restricted_areas_cfg:
                area_id = str(area.get("id", f"area_{len(restricted_areas) + 1}"))
                polygon = self._normalize_polygon(area.get("polygon", []), width, height)
                if len(polygon) >= 3:
                    restricted_areas.append({"id": area_id, "polygon": polygon})

            eye_duration = max(0.5, float(payload.get("eye_contact_duration_sec", 2.0)))
            cover_duration = max(0.5, float(payload.get("camera_cover_duration_sec", 2.0)))
            crowd_min_people = max(2, min(30, int(payload.get("crowd_min_people", 3))))
            crowd_duration = max(0.5, float(payload.get("crowd_duration_sec", 2.0)))
            no_person_duration = max(0.5, float(payload.get("no_person_duration_sec", 5.0)))
            loiter_duration = max(0.5, float(payload.get("restricted_area_loiter_duration_sec", 3.0)))
            event_cooldown_sec = max(0.0, float(payload.get("event_cooldown_sec", 1.5)))
            frame_change_threshold = max(0.0, min(1.0, float(payload.get("frame_change_threshold", 0.012))))
            frame_change_keyframe_interval = max(1, min(60, int(payload.get("frame_change_keyframe_interval", 5))))
            weapon_track_iou = max(0.05, min(0.95, float(payload.get("weapon_track_iou", 0.25))))
            weapon_track_miss = max(1, min(20, int(payload.get("weapon_track_max_missed_frames", 3))))
            weapon_track_confirm_hits = max(1, min(10, int(payload.get("weapon_track_confirm_hits", 2))))
            weapon_track_high_conf = max(0.0, min(1.0, float(payload.get("weapon_track_high_confidence", 0.8))))

            eye_start_ts: Optional[float] = None
            eye_last_bbox: Optional[List[int]] = None
            eye_last_conf = 0.0
            eye_event_open = False

            cover_start_ts: Optional[float] = None
            cover_last_conf = 0.0
            cover_event_open = False

            person_event_open = False
            crowd_start_ts: Optional[float] = None
            crowd_peak_count = 0
            crowd_event_open = False
            no_person_start_ts: Optional[float] = None
            no_person_event_open = False

            loiter_start_by_area: Dict[str, Optional[float]] = {area["id"]: None for area in restricted_areas}
            loiter_event_open_by_area: Dict[str, bool] = {area["id"]: False for area in restricted_areas}
            area_presence_open_by_area: Dict[str, bool] = {area["id"]: False for area in restricted_areas}
            weapon_tracker = TemporalBoxTracker(
                iou_threshold=weapon_track_iou,
                max_missed_steps=weapon_track_miss,
                confirm_hits=weapon_track_confirm_hits,
                high_confidence_confirm=weapon_track_high_conf,
            )
            weapon_frame_gate = FrameDifferenceGate(
                change_threshold=frame_change_threshold,
                max_skip_steps=frame_change_keyframe_interval,
            )

            last_emit_by_key: Dict[str, float] = {}

            def can_emit(key: str, ts_value: float) -> bool:
                last_ts = last_emit_by_key.get(key)
                if last_ts is not None and (ts_value - last_ts) < event_cooldown_sec:
                    return False
                last_emit_by_key[key] = ts_value
                return True

            frame_index = -1
            start_wall_time = time.time()
            next_sample_at = start_wall_time
            self._set_session_status(session, "running")
            miss_count = 0
            last_sampled_frame = None

            while not stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    miss_count += 1
                    if miss_count > 100:
                        raise RuntimeError("Live stream stopped returning frames")
                    time.sleep(0.05)
                    continue

                miss_count = 0
                frame_index += 1

                now = time.time()
                if now < next_sample_at:
                    continue
                next_sample_at = now + sample_interval

                stream_ts = now - start_wall_time
                last_sampled_frame = frame

                with self.lock:
                    session.processed_frames = frame_index + 1

                if "weapon" in detections and self.weapon_detector:
                    _, should_analyze_weapon = weapon_frame_gate.evaluate(
                        frame,
                        force_run=weapon_tracker.has_active_tracks(),
                    )
                    weapon_hits: List[Dict[str, Any]] = []
                    if should_analyze_weapon:
                        weapon_hits = self.weapon_detector.detect(frame)

                    tracking_update = weapon_tracker.update(
                        detections=weapon_hits,
                        frame_index=frame_index,
                        timestamp_sec=stream_ts,
                    )

                    for track in tracking_update["newly_confirmed"]:
                        if track.emitted_start:
                            continue
                        track.emitted_start = True
                        start_details = self._weapon_track_details(track)
                        start_details["state"] = "started"
                        screenshot = self._save_screenshot(stream_id, "weapon", frame)
                        event = self._event_payload(
                            stream_id=stream_id,
                            event_type="weapon",
                            confidence=weapon_tracker.confidence(track),
                            frame_index=track.start_frame,
                            stream_elapsed_sec=track.start_ts,
                            bounding_box=track.best_bbox,
                            screenshot_filename=screenshot,
                            label=track.label,
                            details=start_details,
                            from_frame=track.start_frame,
                            to_frame=track.end_frame,
                            from_stream_elapsed_sec=track.start_ts,
                            to_stream_elapsed_sec=track.end_ts,
                        )
                        self._publish_event(stream_id, event)

                    for track in tracking_update["ended"]:
                        end_details = self._weapon_track_details(track)
                        end_details["state"] = "ended"
                        screenshot = self._save_screenshot(stream_id, "weapon", frame)
                        event = self._event_payload(
                            stream_id=stream_id,
                            event_type="weapon",
                            confidence=weapon_tracker.confidence(track),
                            frame_index=track.end_frame,
                            stream_elapsed_sec=track.end_ts,
                            bounding_box=track.best_bbox,
                            screenshot_filename=screenshot,
                            label=track.label,
                            details=end_details,
                            from_frame=track.start_frame,
                            to_frame=track.end_frame,
                            from_stream_elapsed_sec=track.start_ts,
                            to_stream_elapsed_sec=track.end_ts,
                        )
                        self._publish_event(stream_id, event)

                people: List[Dict[str, Any]] = []
                area_hits: Dict[str, Dict[str, Any]] = {}

                person_detection_events = {
                    "restricted_area_entry",
                    "restricted_area_loitering",
                    "person_detected",
                    "crowd_detected",
                    "no_person_present",
                }
                if any(name in detections for name in person_detection_events) and self.person_detector:
                    people = self.person_detector.detect(frame)

                has_people = len(people) > 0
                people_count = len(people)

                if "person_detected" in detections:
                    if has_people and not person_event_open:
                        best_person = max(people, key=lambda x: x["confidence"])
                        screenshot = self._save_screenshot(stream_id, "person_detected", frame)
                        event = self._event_payload(
                            stream_id=stream_id,
                            event_type="person_detected",
                            confidence=best_person["confidence"],
                            frame_index=frame_index,
                            stream_elapsed_sec=stream_ts,
                            bounding_box=best_person["bounding_box"],
                            screenshot_filename=screenshot,
                            details={"people_count": people_count},
                        )
                        self._publish_event(stream_id, event)
                        person_event_open = True
                    elif not has_people:
                        person_event_open = False

                if "crowd_detected" in detections:
                    if people_count >= crowd_min_people:
                        if crowd_start_ts is None:
                            crowd_start_ts = stream_ts
                            crowd_peak_count = people_count
                        else:
                            crowd_peak_count = max(crowd_peak_count, people_count)

                        if not crowd_event_open and stream_ts - crowd_start_ts >= crowd_duration:
                            screenshot = self._save_screenshot(stream_id, "crowd_detected", frame)
                            event = self._event_payload(
                                stream_id=stream_id,
                                event_type="crowd_detected",
                                confidence=1.0,
                                frame_index=frame_index,
                                stream_elapsed_sec=stream_ts,
                                bounding_box=[0, 0, max(width - 1, 0), max(height - 1, 0)],
                                screenshot_filename=screenshot,
                                details={
                                    "min_people_threshold": crowd_min_people,
                                    "duration_sec": round(stream_ts - crowd_start_ts, 3),
                                    "peak_people_count": crowd_peak_count,
                                    "current_people_count": people_count,
                                },
                            )
                            self._publish_event(stream_id, event)
                            crowd_event_open = True
                    else:
                        crowd_start_ts = None
                        crowd_peak_count = 0
                        crowd_event_open = False

                if "no_person_present" in detections:
                    if not has_people:
                        if no_person_start_ts is None:
                            no_person_start_ts = stream_ts

                        if not no_person_event_open and stream_ts - no_person_start_ts >= no_person_duration:
                            screenshot = self._save_screenshot(stream_id, "no_person_present", frame)
                            event = self._event_payload(
                                stream_id=stream_id,
                                event_type="no_person_present",
                                confidence=1.0,
                                frame_index=frame_index,
                                stream_elapsed_sec=stream_ts,
                                bounding_box=[0, 0, max(width - 1, 0), max(height - 1, 0)],
                                screenshot_filename=screenshot,
                                details={
                                    "duration_sec": round(stream_ts - no_person_start_ts, 3),
                                },
                            )
                            self._publish_event(stream_id, event)
                            no_person_event_open = True
                    else:
                        no_person_start_ts = None
                        no_person_event_open = False

                if ("restricted_area_entry" in detections or "restricted_area_loitering" in detections) and restricted_areas:
                    for person in people:
                        x1, y1, x2, y2 = person["bounding_box"]
                        foot_point = (int((x1 + x2) / 2), int(y2))

                        for area in restricted_areas:
                            area_id = area["id"]
                            polygon_np = np.array(area["polygon"], dtype=np.int32)
                            if cv2.pointPolygonTest(polygon_np, foot_point, False) >= 0:
                                area_hits[area_id] = {
                                    "person": person,
                                    "foot_point": foot_point,
                                }

                if "restricted_area_entry" in detections and restricted_areas:
                    for area in restricted_areas:
                        area_id = area["id"]
                        hit = area_hits.get(area_id)
                        if hit and not area_presence_open_by_area[area_id] and can_emit(f"restricted_area_entry:{area_id}", stream_ts):
                            person = hit["person"]
                            screenshot = self._save_screenshot(stream_id, "restricted_area_entry", frame)
                            event = self._event_payload(
                                stream_id=stream_id,
                                event_type="restricted_area_entry",
                                confidence=person["confidence"],
                                frame_index=frame_index,
                                stream_elapsed_sec=stream_ts,
                                bounding_box=person["bounding_box"],
                                screenshot_filename=screenshot,
                                details={
                                    "area_id": area_id,
                                    "foot_point": [hit["foot_point"][0], hit["foot_point"][1]],
                                },
                            )
                            self._publish_event(stream_id, event)
                            area_presence_open_by_area[area_id] = True
                        elif not hit:
                            area_presence_open_by_area[area_id] = False

                if "restricted_area_loitering" in detections and restricted_areas:
                    for area in restricted_areas:
                        area_id = area["id"]
                        hit = area_hits.get(area_id)
                        if hit:
                            if loiter_start_by_area[area_id] is None:
                                loiter_start_by_area[area_id] = stream_ts

                            start_ts = loiter_start_by_area[area_id]
                            if (
                                start_ts is not None
                                and not loiter_event_open_by_area[area_id]
                                and stream_ts - start_ts >= loiter_duration
                                and can_emit(f"restricted_area_loitering:{area_id}", stream_ts)
                            ):
                                person = hit["person"]
                                screenshot = self._save_screenshot(stream_id, "restricted_area_loitering", frame)
                                event = self._event_payload(
                                    stream_id=stream_id,
                                    event_type="restricted_area_loitering",
                                    confidence=person["confidence"],
                                    frame_index=frame_index,
                                    stream_elapsed_sec=stream_ts,
                                    bounding_box=person["bounding_box"],
                                    screenshot_filename=screenshot,
                                    details={
                                        "area_id": area_id,
                                        "foot_point": [hit["foot_point"][0], hit["foot_point"][1]],
                                        "duration_sec": round(stream_ts - start_ts, 3),
                                    },
                                )
                                self._publish_event(stream_id, event)
                                loiter_event_open_by_area[area_id] = True
                        else:
                            loiter_start_by_area[area_id] = None
                            loiter_event_open_by_area[area_id] = False

                if "unusual_eye_contact" in detections and self.eye_detector:
                    eye_hits = self.eye_detector.detect(frame)
                    if eye_hits:
                        best = max(eye_hits, key=lambda x: x["confidence"])
                        if eye_start_ts is None:
                            eye_start_ts = stream_ts
                        eye_last_bbox = best["bounding_box"]
                        eye_last_conf = best["confidence"]

                        if not eye_event_open and stream_ts - eye_start_ts >= eye_duration and can_emit("unusual_eye_contact", stream_ts):
                            screenshot = self._save_screenshot(stream_id, "unusual_eye_contact", frame)
                            event = self._event_payload(
                                stream_id=stream_id,
                                event_type="unusual_eye_contact",
                                confidence=eye_last_conf,
                                frame_index=frame_index,
                                stream_elapsed_sec=stream_ts,
                                bounding_box=eye_last_bbox,
                                screenshot_filename=screenshot,
                                details={
                                    "duration_sec": round(stream_ts - eye_start_ts, 3),
                                },
                            )
                            self._publish_event(stream_id, event)
                            eye_event_open = True
                    else:
                        eye_start_ts = None
                        eye_last_bbox = None
                        eye_last_conf = 0.0
                        eye_event_open = False

                if "camera_covering" in detections and self.cover_detector:
                    cover_state = self.cover_detector.detect(frame)
                    if cover_state["is_cover"]:
                        if cover_start_ts is None:
                            cover_start_ts = stream_ts
                        cover_last_conf = cover_state["confidence"]

                        if not cover_event_open and stream_ts - cover_start_ts >= cover_duration and can_emit("camera_covering", stream_ts):
                            screenshot = self._save_screenshot(stream_id, "camera_covering", frame)
                            event = self._event_payload(
                                stream_id=stream_id,
                                event_type="camera_covering",
                                confidence=cover_last_conf,
                                frame_index=frame_index,
                                stream_elapsed_sec=stream_ts,
                                bounding_box=[0, 0, max(width - 1, 0), max(height - 1, 0)],
                                screenshot_filename=screenshot,
                                details={
                                    "duration_sec": round(stream_ts - cover_start_ts, 3),
                                    "stats": cover_state["stats"],
                                },
                            )
                            self._publish_event(stream_id, event)
                            cover_event_open = True
                    else:
                        cover_start_ts = None
                        cover_last_conf = 0.0
                        cover_event_open = False

            if "weapon" in detections and self.weapon_detector:
                flush_frame = last_sampled_frame
                if flush_frame is None:
                    flush_frame = np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8)

                for track in weapon_tracker.flush_confirmed():
                    end_details = self._weapon_track_details(track)
                    end_details["state"] = "ended"
                    screenshot = self._save_screenshot(stream_id, "weapon", flush_frame)
                    event = self._event_payload(
                        stream_id=stream_id,
                        event_type="weapon",
                        confidence=weapon_tracker.confidence(track),
                        frame_index=track.end_frame,
                        stream_elapsed_sec=track.end_ts,
                        bounding_box=track.best_bbox,
                        screenshot_filename=screenshot,
                        label=track.label,
                        details=end_details,
                        from_frame=track.start_frame,
                        to_frame=track.end_frame,
                        from_stream_elapsed_sec=track.start_ts,
                        to_stream_elapsed_sec=track.end_ts,
                    )
                    self._publish_event(stream_id, event)

            cap.release()
            self._set_session_status(session, "stopped")
        except Exception as exc:
            self._set_session_status(session, "failed", error=str(exc))
