import os
import json
import threading
import queue
from urllib.parse import urlparse
from flask import (
    Flask, render_template, Response,
    jsonify, send_from_directory, request, stream_with_context
)

from camera import SentinelCamera
from sources.live_camera import LiveCameraSource
from sources.video_file import VideoFileSource
from alerts.event_bus import alert_bus
from analysis_jobs import VideoAnalysisService, SUPPORTED_DETECTIONS
from live_stream_analysis import LiveStreamAnalysisService

app = Flask(__name__)

os.makedirs("uploads", exist_ok=True)
os.makedirs("captures", exist_ok=True)

camera_lock = threading.Lock()
camera = SentinelCamera(LiveCameraSource())
analysis_service = VideoAnalysisService()
live_stream_service = LiveStreamAnalysisService()


# @app.route("/")
# def index():
#     return render_template("index.html")


def generate_frames():
    last_seq = None
    current_camera = None

    while True:
        with camera_lock:
            selected_camera = camera

        if selected_camera is not current_camera:
            current_camera = selected_camera
            last_seq = None

        seq, frame = current_camera.get_latest_jpeg(last_seq=last_seq, timeout=1.0)
        last_seq = seq

        if frame is None:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/alerts/stream")
def alert_stream():
    def event_stream():
        q = alert_bus.subscribe()
        while True:
            event = q.get()
            yield f"data: {json.dumps(event)}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.route("/use_live")
def use_live():
    global camera
    new_camera = SentinelCamera(LiveCameraSource())

    with camera_lock:
        old_camera = camera
        camera = new_camera

    old_camera.release()
    return jsonify({"status": "live"})


@app.route("/upload", methods=["POST"])
def upload():
    global camera
    file = request.files.get("video")
    if not file:
        return jsonify({"error": "No file"}), 400

    path = os.path.join("uploads", file.filename)
    file.save(path)

    new_camera = SentinelCamera(VideoFileSource(path))

    with camera_lock:
        old_camera = camera
        camera = new_camera

    old_camera.release()
    return jsonify({"status": "uploaded"})


@app.route("/get_alerts")
def get_alerts():
    files = sorted(os.listdir("captures"), reverse=True)
    return jsonify(files[:5])


@app.route("/captures/<filename>")
def get_image(filename):
    return send_from_directory("captures", filename)


@app.route("/")
def temp_frontend_index():
    return send_from_directory("TempFrontend", "index.html")


@app.route("/temp-frontend/<path:filename>")
def temp_frontend_assets(filename):
    return send_from_directory("TempFrontend", filename)


def _parse_json_field(name, default=None):
    raw = request.form.get(name)
    if raw is None:
        return default

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _request_field(name, default=None):
    if request.is_json:
        body = request.get_json(silent=True) or {}
        return body.get(name, default)
    return request.form.get(name, default)


def _parse_request_json_field(name, default=None):
    if request.is_json:
        body = request.get_json(silent=True) or {}
        value = body.get(name, default)
        return default if value is None else value

    raw = request.form.get(name)
    if raw is None:
        return default

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _validate_stream_url(source_url: str):
    parsed = urlparse(source_url)
    if parsed.scheme.lower() not in {"rtsp", "http", "https"}:
        return "source_url must use rtsp://, http://, or https://"
    # Temporary compatibility: allow host-less RTSP URLs like rtsp://:8554/app.
    if not parsed.hostname and not (parsed.scheme.lower() == "rtsp" and parsed.netloc.startswith(":")):
        return "source_url is missing a host (example: rtsp://127.0.0.1:8554/app)"
    return None


def _normalize_stream_url(source_url: str) -> str:
    parsed = urlparse(source_url)
    if parsed.scheme.lower() == "rtsp" and not parsed.hostname and parsed.netloc.startswith(":"):
        # Interpret rtsp://:PORT/... as localhost for local VLC streams.
        return f"rtsp://127.0.0.1{parsed.netloc}{parsed.path or '/'}"
    return source_url


@app.route("/api/v1/analysis/jobs", methods=["POST"])
def create_analysis_job():
    video = request.files.get("video")
    if not video:
        return jsonify({"error": "Missing required file field: video"}), 400

    detections = _parse_json_field("detections")
    if detections is None:
        detections = request.form.get("detections", "").strip()
        if detections:
            detections = [item.strip() for item in detections.split(",") if item.strip()]

    if not isinstance(detections, list) or not detections:
        return jsonify({"error": "detections must be a non-empty list"}), 400

    allowed = set(SUPPORTED_DETECTIONS)
    unknown = [d for d in detections if d not in allowed]
    if unknown:
        return jsonify({"error": f"Unsupported detection(s): {unknown}"}), 400

    try:
        payload = {
            "detections": detections,
            "restricted_areas": _parse_json_field("restricted_areas", []),
            "frame_sample_fps": float(request.form.get("frame_sample_fps", 2.0)),
            "frame_change_threshold": float(request.form.get("frame_change_threshold", 0.012)),
            "frame_change_keyframe_interval": int(request.form.get("frame_change_keyframe_interval", 5)),
            "weapon_track_iou": float(request.form.get("weapon_track_iou", 0.25)),
            "weapon_track_max_missed_frames": int(request.form.get("weapon_track_max_missed_frames", 3)),
            "weapon_track_confirm_hits": int(request.form.get("weapon_track_confirm_hits", 2)),
            "weapon_track_high_confidence": float(request.form.get("weapon_track_high_confidence", 0.8)),
            "eye_contact_duration_sec": float(request.form.get("eye_contact_duration_sec", 2.0)),
            "camera_cover_duration_sec": float(request.form.get("camera_cover_duration_sec", 2.0)),
            "crowd_min_people": int(request.form.get("crowd_min_people", 3)),
            "crowd_duration_sec": float(request.form.get("crowd_duration_sec", 2.0)),
            "no_person_duration_sec": float(request.form.get("no_person_duration_sec", 5.0)),
            "restricted_area_loiter_duration_sec": float(request.form.get("restricted_area_loiter_duration_sec", 3.0)),
            "callback_url": request.form.get("callback_url"),
            "callback_secret": request.form.get("callback_secret"),
            "callback_headers": _parse_json_field("callback_headers", {}),
            "callback_retries": int(request.form.get("callback_retries", 3)),
        }
    except ValueError:
        return jsonify({"error": "Invalid numeric parameter in request"}), 400

    try:
        job = analysis_service.submit_job(video, payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "status_url": f"/api/v1/analysis/jobs/{job.job_id}",
    }), 202


@app.route("/api/v1/analysis/options", methods=["GET"])
def get_analysis_options():
    return jsonify({
        "supported_detections": list(SUPPORTED_DETECTIONS),
        "defaults": {
            "frame_sample_fps": 2.0,
            "frame_change_threshold": 0.012,
            "frame_change_keyframe_interval": 5,
            "weapon_track_iou": 0.25,
            "weapon_track_max_missed_frames": 3,
            "weapon_track_confirm_hits": 2,
            "weapon_track_high_confidence": 0.8,
            "eye_contact_duration_sec": 2.0,
            "camera_cover_duration_sec": 2.0,
            "crowd_min_people": 3,
            "crowd_duration_sec": 2.0,
            "no_person_duration_sec": 5.0,
            "restricted_area_loiter_duration_sec": 3.0,
        },
    })


@app.route("/api/v1/analysis/jobs/<job_id>", methods=["GET"])
def get_analysis_job(job_id):
    job = analysis_service.get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    response = {
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "error": job.error,
    }

    if job.result is not None:
        response["result"] = job.result

    return jsonify(response)


@app.route("/api/v1/analysis/jobs", methods=["GET"])
def list_analysis_jobs():
    limit = int(request.args.get("limit", 25))
    limit = max(1, min(limit, 100))

    jobs = analysis_service.list_jobs(limit=limit)
    return jsonify({
        "jobs": [
            {
                "job_id": job.job_id,
                "status": job.status,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "started_at": job.started_at,
                "completed_at": job.completed_at,
                "error": job.error,
            }
            for job in jobs
        ]
    })


@app.route("/api/v1/live-streams", methods=["POST"])
def create_live_stream():
    source_url = (
        _request_field("source_url")
        or _request_field("stream_url")
        or _request_field("url")
    )
    if not source_url:
        return jsonify({"error": "Missing source_url (or stream_url/url)"}), 400

    stream_url_error = _validate_stream_url(str(source_url))
    if stream_url_error:
        return jsonify({"error": stream_url_error}), 400

    source_url = _normalize_stream_url(str(source_url))

    detections = _parse_request_json_field("detections")
    if detections is None:
        raw = _request_field("detections", "")
        if isinstance(raw, str) and raw.strip():
            detections = [item.strip() for item in raw.split(",") if item.strip()]

    if not isinstance(detections, list) or not detections:
        return jsonify({"error": "detections must be a non-empty list"}), 400

    allowed = set(SUPPORTED_DETECTIONS)
    unknown = [d for d in detections if d not in allowed]
    if unknown:
        return jsonify({"error": f"Unsupported detection(s): {unknown}"}), 400

    try:
        payload = {
            "detections": detections,
            "restricted_areas": _parse_request_json_field("restricted_areas", []),
            "frame_sample_fps": float(_request_field("frame_sample_fps", 2.0)),
            "frame_change_threshold": float(_request_field("frame_change_threshold", 0.012)),
            "frame_change_keyframe_interval": int(_request_field("frame_change_keyframe_interval", 5)),
            "weapon_track_iou": float(_request_field("weapon_track_iou", 0.25)),
            "weapon_track_max_missed_frames": int(_request_field("weapon_track_max_missed_frames", 3)),
            "weapon_track_confirm_hits": int(_request_field("weapon_track_confirm_hits", 2)),
            "weapon_track_high_confidence": float(_request_field("weapon_track_high_confidence", 0.8)),
            "eye_contact_duration_sec": float(_request_field("eye_contact_duration_sec", 2.0)),
            "camera_cover_duration_sec": float(_request_field("camera_cover_duration_sec", 2.0)),
            "crowd_min_people": int(_request_field("crowd_min_people", 3)),
            "crowd_duration_sec": float(_request_field("crowd_duration_sec", 2.0)),
            "no_person_duration_sec": float(_request_field("no_person_duration_sec", 5.0)),
            "restricted_area_loiter_duration_sec": float(_request_field("restricted_area_loiter_duration_sec", 3.0)),
            "event_cooldown_sec": float(_request_field("event_cooldown_sec", 1.5)),
            "callback_url": _request_field("callback_url"),
            "callback_secret": _request_field("callback_secret"),
            "callback_headers": _parse_request_json_field("callback_headers", {}),
            "callback_retries": int(_request_field("callback_retries", 2)),
        }
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid numeric parameter in request"}), 400

    try:
        session = live_stream_service.start_session(source_url=source_url, payload=payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "stream_id": session.stream_id,
        "status": session.status,
        "created_at": session.created_at,
        "status_url": f"/api/v1/live-streams/{session.stream_id}",
        "events_url": f"/api/v1/live-streams/{session.stream_id}/events",
        "events_stream_url": f"/api/v1/live-streams/{session.stream_id}/events/stream",
        "stop_url": f"/api/v1/live-streams/{session.stream_id}/stop",
    }), 202


@app.route("/api/v1/live-streams", methods=["GET"])
def list_live_streams():
    limit = int(request.args.get("limit", 25))
    limit = max(1, min(limit, 100))

    sessions = live_stream_service.list_sessions(limit=limit)
    return jsonify({
        "streams": [
            {
                "stream_id": s.stream_id,
                "source_url": s.source_url,
                "status": s.status,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "started_at": s.started_at,
                "stopped_at": s.stopped_at,
                "error": s.error,
                "width": s.width,
                "height": s.height,
                "source_fps": s.source_fps,
                "processed_frames": s.processed_frames,
                "events_count": s.events_count,
            }
            for s in sessions
        ]
    })


@app.route("/api/v1/live-streams/<stream_id>", methods=["GET"])
def get_live_stream(stream_id):
    session = live_stream_service.get_session(stream_id)
    if not session:
        return jsonify({"error": "Stream not found"}), 404

    return jsonify({
        "stream_id": session.stream_id,
        "source_url": session.source_url,
        "status": session.status,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "started_at": session.started_at,
        "stopped_at": session.stopped_at,
        "error": session.error,
        "width": session.width,
        "height": session.height,
        "source_fps": session.source_fps,
        "processed_frames": session.processed_frames,
        "events_count": session.events_count,
    })


@app.route("/api/v1/live-streams/<stream_id>/stop", methods=["POST"])
def stop_live_stream(stream_id):
    stopped = live_stream_service.stop_session(stream_id)
    if not stopped:
        return jsonify({"error": "Stream not found"}), 404
    return jsonify({"stream_id": stream_id, "status": "stopping"})


@app.route("/api/v1/live-streams/<stream_id>/events", methods=["GET"])
def list_live_stream_events(stream_id):
    after_seq = int(request.args.get("after_seq", 0))
    limit = int(request.args.get("limit", 100))
    limit = max(1, min(limit, 500))

    events = live_stream_service.list_events(stream_id, after_seq=after_seq, limit=limit)
    if events is None:
        return jsonify({"error": "Stream not found"}), 404

    next_seq = after_seq
    if events:
        next_seq = int(events[-1]["seq"])

    return jsonify({
        "stream_id": stream_id,
        "events": events,
        "next_after_seq": next_seq,
    })


@app.route("/api/v1/live-streams/<stream_id>/events/stream", methods=["GET"])
def stream_live_stream_events(stream_id):
    subscriber = live_stream_service.subscribe(stream_id)
    if subscriber is None:
        return jsonify({"error": "Stream not found"}), 404

    def event_stream():
        try:
            while True:
                try:
                    event = subscriber.get(timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            live_stream_service.unsubscribe(stream_id, subscriber)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )
