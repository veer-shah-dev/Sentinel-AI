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


@dataclass
class AnalysisJob:
    job_id: str
    video_path: str
    original_filename: str
    payload: Dict[str, Any]
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class VideoAnalysisService:
    def __init__(self, uploads_dir: str = "uploads"):
        self.uploads_dir = uploads_dir
        self.jobs_dir = os.path.join(uploads_dir, "api_jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)

        self.jobs: Dict[str, AnalysisJob] = {}
        self.lock = threading.Lock()
        self.queue: "queue.Queue[str]" = queue.Queue()

        self.weapon_detector: Optional[WeaponEventDetector] = None
        self.person_detector: Optional[PersonEventDetector] = None
        self.eye_detector: Optional[EyeContactDetector] = None
        self.cover_detector: Optional[CameraCoverDetector] = None

        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def submit_job(self, video_file, payload: Dict[str, Any]) -> AnalysisJob:
        original_filename = video_file.filename or "video.mp4"
        ext = os.path.splitext(original_filename)[1] or ".mp4"

        job_id = str(uuid.uuid4())
        safe_name = f"{job_id}{ext}"
        video_path = os.path.join(self.jobs_dir, safe_name)
        video_file.save(video_path)

        job = AnalysisJob(
            job_id=job_id,
            video_path=video_path,
            original_filename=original_filename,
            payload=payload,
        )

        with self.lock:
            self.jobs[job_id] = job

        self.queue.put(job_id)
        return job

    def get_job(self, job_id: str) -> Optional[AnalysisJob]:
        with self.lock:
            return self.jobs.get(job_id)

    def list_jobs(self, limit: int = 25) -> List[AnalysisJob]:
        with self.lock:
            jobs = list(self.jobs.values())

        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    def _set_status(self, job: AnalysisJob, status: str):
        with self.lock:
            job.status = status
            job.updated_at = datetime.utcnow().isoformat() + "Z"

    def _worker_loop(self):
        while True:
            job_id = self.queue.get()
            job = self.get_job(job_id)
            if not job:
                continue

            try:
                self._set_status(job, "running")
                job.started_at = datetime.utcnow().isoformat() + "Z"

                result = self._analyze_video(job)

                with self.lock:
                    job.status = "completed"
                    job.result = result
                    job.completed_at = datetime.utcnow().isoformat() + "Z"
                    job.updated_at = job.completed_at

                self._post_callback(job)
            except Exception as exc:
                with self.lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.completed_at = datetime.utcnow().isoformat() + "Z"
                    job.updated_at = job.completed_at

                self._post_callback(job)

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

    def _weapon_event_from_track(self, track: TemporalObjectTrack, confidence: float) -> Dict[str, Any]:
        duration_sec = max(0.0, float(track.end_ts - track.start_ts))
        return {
            "type": "weapon",
            "label": track.label,
            "timestamp_sec": round(float(track.start_ts), 3),
            "frame_index": int(track.start_frame),
            "from_frame": int(track.start_frame),
            "to_frame": int(track.end_frame),
            "from_timestamp_sec": round(float(track.start_ts), 3),
            "to_timestamp_sec": round(float(track.end_ts), 3),
            "confidence": round(float(confidence), 4),
            "bounding_box": [int(v) for v in track.best_bbox],
            "details": {
                "track_id": int(track.track_id),
                "duration_sec": round(duration_sec, 3),
                "sampled_steps": int(track.observed_steps),
                "detection_hits": int(track.hit_count),
                "missed_steps": int(track.observed_steps - track.hit_count),
                "presence_ratio": round(float(track.presence_ratio), 4),
                "avg_confidence": round(float(track.avg_confidence), 4),
                "peak_confidence": round(float(track.best_confidence), 4),
            },
        }

    def _analyze_video(self, job: AnalysisJob) -> Dict[str, Any]:
        payload = job.payload
        detections = payload.get("detections", [])
        if not detections:
            raise ValueError("No detection tasks provided")

        self._ensure_detectors(detections)

        cap = cv2.VideoCapture(job.video_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open uploaded video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        sample_fps = float(payload.get("frame_sample_fps", 2.0))
        sample_fps = max(0.2, min(sample_fps, fps))
        frame_step = max(1, int(round(fps / sample_fps)))

        restricted_areas_cfg = payload.get("restricted_areas", [])
        restricted_areas: List[Dict[str, Any]] = []
        for area in restricted_areas_cfg:
            area_id = str(area.get("id", f"area_{len(restricted_areas) + 1}"))
            polygon = self._normalize_polygon(area.get("polygon", []), width, height)
            if len(polygon) >= 3:
                restricted_areas.append({"id": area_id, "polygon": polygon})

        eye_duration = float(payload.get("eye_contact_duration_sec", 2.0))
        cover_duration = float(payload.get("camera_cover_duration_sec", 2.0))
        crowd_min_people = int(payload.get("crowd_min_people", 3))
        crowd_min_people = max(2, min(crowd_min_people, 30))
        crowd_duration = float(payload.get("crowd_duration_sec", 2.0))
        crowd_duration = max(0.5, crowd_duration)
        no_person_duration = float(payload.get("no_person_duration_sec", 5.0))
        no_person_duration = max(0.5, no_person_duration)
        loiter_duration = float(payload.get("restricted_area_loiter_duration_sec", 3.0))
        loiter_duration = max(0.5, loiter_duration)
        frame_change_threshold = max(0.0, min(1.0, float(payload.get("frame_change_threshold", 0.012))))
        frame_change_keyframe_interval = max(1, min(60, int(payload.get("frame_change_keyframe_interval", 2))))
        weapon_track_iou = max(0.05, min(0.95, float(payload.get("weapon_track_iou", 0.25))))
        weapon_track_miss = max(1, min(20, int(payload.get("weapon_track_max_missed_frames", 3))))
        weapon_track_confirm_hits = max(1, min(10, int(payload.get("weapon_track_confirm_hits", 2))))
        weapon_track_high_conf = max(0.0, min(1.0, float(payload.get("weapon_track_high_confidence", 0.8))))

        events: List[Dict[str, Any]] = []
        event_counts: Dict[str, int] = {name: 0 for name in SUPPORTED_DETECTIONS}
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
        weapon_inference_steps = 0
        weapon_skipped_steps = 0

        eye_start_ts: Optional[float] = None
        eye_last_bbox: Optional[List[int]] = None
        eye_last_conf: float = 0.0
        eye_event_open = False

        cover_start_ts: Optional[float] = None
        cover_last_conf: float = 0.0
        cover_event_open = False
        person_event_open = False
        crowd_start_ts: Optional[float] = None
        crowd_peak_count = 0
        crowd_event_open = False
        no_person_start_ts: Optional[float] = None
        no_person_event_open = False
        loiter_start_by_area: Dict[str, Optional[float]] = {}
        loiter_event_open_by_area: Dict[str, bool] = {}
        for area in restricted_areas:
            loiter_start_by_area[area["id"]] = None
            loiter_event_open_by_area[area["id"]] = False

        frame_index = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            ts = frame_index / fps

            if "weapon" in detections and self.weapon_detector:
                _, should_analyze_weapon = weapon_frame_gate.evaluate(
                    frame,
                    force_run=weapon_tracker.has_active_tracks(),
                )
                weapon_hits: List[Dict[str, Any]] = []
                if should_analyze_weapon:
                    weapon_hits = self.weapon_detector.detect(frame)
                    weapon_inference_steps += 1
                else:
                    weapon_skipped_steps += 1

                tracking_update = weapon_tracker.update(
                    detections=weapon_hits,
                    frame_index=frame_index,
                    timestamp_sec=ts,
                )
                for closed_track in tracking_update["ended"]:
                    confidence = weapon_tracker.confidence(closed_track)
                    events.append(self._weapon_event_from_track(closed_track, confidence))
                    event_counts["weapon"] += 1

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
                    events.append({
                        "type": "person_detected",
                        "timestamp_sec": round(ts, 3),
                        "frame_index": frame_index,
                        "label": "person_detected",
                        "confidence": best_person["confidence"],
                        "bounding_box": best_person["bounding_box"],
                        "details": {
                            "people_count": people_count,
                        },
                    })
                    event_counts["person_detected"] += 1
                    person_event_open = True
                elif not has_people:
                    person_event_open = False

            if "crowd_detected" in detections:
                if people_count >= crowd_min_people:
                    if crowd_start_ts is None:
                        crowd_start_ts = ts
                        crowd_peak_count = people_count
                    else:
                        crowd_peak_count = max(crowd_peak_count, people_count)

                    if not crowd_event_open and ts - crowd_start_ts >= crowd_duration:
                        events.append({
                            "type": "crowd_detected",
                            "timestamp_sec": round(ts, 3),
                            "frame_index": frame_index,
                            "label": "crowd_detected",
                            "confidence": 1.0,
                            "bounding_box": [0, 0, width, height],
                            "details": {
                                "min_people_threshold": crowd_min_people,
                                "duration_sec": round(ts - crowd_start_ts, 3),
                                "peak_people_count": crowd_peak_count,
                                "current_people_count": people_count,
                            },
                        })
                        event_counts["crowd_detected"] += 1
                        crowd_event_open = True
                else:
                    crowd_start_ts = None
                    crowd_peak_count = 0
                    crowd_event_open = False

            if "no_person_present" in detections:
                if not has_people:
                    if no_person_start_ts is None:
                        no_person_start_ts = ts

                    if not no_person_event_open and ts - no_person_start_ts >= no_person_duration:
                        events.append({
                            "type": "no_person_present",
                            "timestamp_sec": round(ts, 3),
                            "frame_index": frame_index,
                            "label": "no_person_present",
                            "confidence": 1.0,
                            "bounding_box": [0, 0, width, height],
                            "details": {
                                "duration_sec": round(ts - no_person_start_ts, 3),
                            },
                        })
                        event_counts["no_person_present"] += 1
                        no_person_event_open = True
                else:
                    no_person_start_ts = None
                    no_person_event_open = False

            if ("restricted_area_entry" in detections or "restricted_area_loitering" in detections) and restricted_areas:
                for person in people:
                    x1, y1, x2, y2 = person["bounding_box"]
                    foot_point = (int((x1 + x2) / 2), int(y2))

                    for area in restricted_areas:
                        polygon = area["polygon"]
                        polygon_np = np.array(polygon, dtype=np.int32)
                        if cv2.pointPolygonTest(
                            contour=polygon_np,
                            pt=foot_point,
                            measureDist=False,
                        ) >= 0:
                            area_hits[area["id"]] = {
                                "person": person,
                                "foot_point": foot_point,
                            }

                            if "restricted_area_entry" not in detections:
                                break

                            events.append({
                                "type": "restricted_area_entry",
                                "timestamp_sec": round(ts, 3),
                                "frame_index": frame_index,
                                "label": "person_in_restricted_area",
                                "confidence": person["confidence"],
                                "bounding_box": person["bounding_box"],
                                "details": {
                                    "area_id": area["id"],
                                    "foot_point": [foot_point[0], foot_point[1]],
                                },
                            })
                            event_counts["restricted_area_entry"] += 1
                            break

            if "restricted_area_loitering" in detections and restricted_areas:
                for area in restricted_areas:
                    area_id = area["id"]
                    hit = area_hits.get(area_id)
                    if hit:
                        if loiter_start_by_area[area_id] is None:
                            loiter_start_by_area[area_id] = ts

                        area_start_ts = loiter_start_by_area[area_id]
                        if (
                            area_start_ts is not None
                            and not loiter_event_open_by_area[area_id]
                            and ts - area_start_ts >= loiter_duration
                        ):
                            person = hit["person"]
                            foot_point = hit["foot_point"]
                            events.append({
                                "type": "restricted_area_loitering",
                                "timestamp_sec": round(ts, 3),
                                "frame_index": frame_index,
                                "label": "person_loitering_in_restricted_area",
                                "confidence": person["confidence"],
                                "bounding_box": person["bounding_box"],
                                "details": {
                                    "area_id": area_id,
                                    "foot_point": [foot_point[0], foot_point[1]],
                                    "duration_sec": round(ts - area_start_ts, 3),
                                },
                            })
                            event_counts["restricted_area_loitering"] += 1
                            loiter_event_open_by_area[area_id] = True
                    else:
                        loiter_start_by_area[area_id] = None
                        loiter_event_open_by_area[area_id] = False

            if "unusual_eye_contact" in detections and self.eye_detector:
                eye_hits = self.eye_detector.detect(frame)
                if eye_hits:
                    best = max(eye_hits, key=lambda x: x["confidence"])
                    if eye_start_ts is None:
                        eye_start_ts = ts
                    eye_last_bbox = best["bounding_box"]
                    eye_last_conf = best["confidence"]

                    if not eye_event_open and ts - eye_start_ts >= eye_duration:
                        events.append({
                            "type": "unusual_eye_contact",
                            "timestamp_sec": round(ts, 3),
                            "frame_index": frame_index,
                            "label": "sustained_eye_contact",
                            "confidence": round(eye_last_conf, 4),
                            "bounding_box": eye_last_bbox,
                            "details": {
                                "duration_sec": round(ts - eye_start_ts, 3),
                            },
                        })
                        event_counts["unusual_eye_contact"] += 1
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
                        cover_start_ts = ts
                    cover_last_conf = cover_state["confidence"]

                    if not cover_event_open and ts - cover_start_ts >= cover_duration:
                        events.append({
                            "type": "camera_covering",
                            "timestamp_sec": round(ts, 3),
                            "frame_index": frame_index,
                            "label": "camera_obstructed",
                            "confidence": round(cover_last_conf, 4),
                            "bounding_box": [0, 0, width, height],
                            "details": {
                                "duration_sec": round(ts - cover_start_ts, 3),
                                "stats": cover_state["stats"],
                            },
                        })
                        event_counts["camera_covering"] += 1
                        cover_event_open = True
                else:
                    cover_start_ts = None
                    cover_last_conf = 0.0
                    cover_event_open = False

            frame_index += 1

        cap.release()

        for closed_track in weapon_tracker.flush_confirmed():
            confidence = weapon_tracker.confidence(closed_track)
            events.append(self._weapon_event_from_track(closed_track, confidence))
            event_counts["weapon"] += 1

        duration_sec = (total_frames / fps) if total_frames > 0 else (frame_index / fps)
        events.sort(
            key=lambda event: (
                float(event.get("timestamp_sec", 0.0)),
                int(event.get("frame_index", 0)),
            )
        )

        return {
            "job_id": job.job_id,
            "video": {
                "filename": job.original_filename,
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "duration_sec": round(duration_sec, 3),
                "total_frames": total_frames,
                "sample_fps": sample_fps,
                "sample_step_frames": frame_step,
                "frame_change_threshold": frame_change_threshold,
                "frame_change_keyframe_interval": frame_change_keyframe_interval,
            },
            "requested_detections": detections,
            "summary": {
                "events_total": len(events),
                "event_counts": {name: event_counts.get(name, 0) for name in SUPPORTED_DETECTIONS},
                "weapon_tracking": {
                    "inference_steps": weapon_inference_steps,
                    "skipped_steps_no_change": weapon_skipped_steps,
                    "track_iou": weapon_track_iou,
                    "track_max_missed_frames": weapon_track_miss,
                    "track_confirm_hits": weapon_track_confirm_hits,
                    "track_high_confidence": weapon_track_high_conf,
                },
            },
            "events": events,
            "generated_at": datetime.utcnow().isoformat() + "Z",
        }

    def _callback_payload(self, job: AnalysisJob) -> Dict[str, Any]:
        return {
            "job_id": job.job_id,
            "status": job.status,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "error": job.error,
            "result": job.result,
        }

    def _post_callback(self, job: AnalysisJob):
        callback_url = job.payload.get("callback_url")
        if not callback_url:
            return

        payload = self._callback_payload(job)
        body = json.dumps(payload, separators=(",", ":"))
        headers = {
            "Content-Type": "application/json",
        }

        callback_secret = job.payload.get("callback_secret")
        if callback_secret:
            signature = hmac.new(
                callback_secret.encode("utf-8"),
                body.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            headers["X-Sentinel-Signature"] = f"sha256={signature}"

        custom_headers = job.payload.get("callback_headers") or {}
        if isinstance(custom_headers, dict):
            for key, value in custom_headers.items():
                headers[str(key)] = str(value)

        retry_count = int(job.payload.get("callback_retries", 3))
        retry_count = max(1, min(retry_count, 10))

        for _ in range(retry_count):
            try:
                response = requests.post(callback_url, data=body, headers=headers, timeout=10)
                if 200 <= response.status_code < 300:
                    return
            except Exception:
                pass
            time.sleep(2)
