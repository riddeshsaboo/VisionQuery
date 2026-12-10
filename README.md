# VisionQuery: Natural Language Surveillance Video Search

Search CCTV footage by describing what you're looking for, e.g. *"Show the person wearing a red shirt after 10 PM."*

VisionQuery turns raw video into a searchable index of events (who or what appeared, where, when, and with what colors), then uses a local LLM to translate plain-English queries into structured filters over that index.

> This repository is the **video processing pipeline**. The natural-language search backend lives in a companion repository: **[VisionQuery Retrieval Pipeline](https://github.com/riddeshsaboo/video-search-pipeline)**.
> Built as a B.Tech final-year project at MGM's Jawaharlal Nehru Engineering College, in a team of four.


## How It Works

```
OFFLINE / CONTINUOUS (this repo)
Camera / Video -> Motion Detection -> YOLOv8n + ByteTrack -> Track Manager
               -> Attribute Extraction -> Event JSON store

ONLINE / ON-DEMAND (retrieval repo)
Query -> Ollama (Llama) intent JSON -> Event filtering -> Video source (HTTP / NVR RTSP)
```

Expensive video understanding happens once, during ingestion. Searches then run over lightweight event records and never repeat neural inference.

1. **Motion gating:** OpenCV MOG2 on a 160x90 downscaled frame, checked every 5th frame. YOLO is skipped when nothing moves.
2. **Detection:** YOLOv8n (Ultralytics), limited to person and vehicle COCO classes.
3. **Tracking:** ByteTrack assigns persistent IDs. A Track Manager confirms tracks and ignores very short ones, which filters noise.
4. **Best-crop selection:** keeps the crop with the highest area x Laplacian-sharpness score for each track.
5. **Attribute extraction:** HSV color heuristics estimate shirt and pants color for people and body color for vehicles.
6. **Eventization:** one event per confirmed track, with object, camera, start and end time, and attributes.

### Example event

```json
{
  "event_id": 1,
  "track_id": 13,
  "camera_id": 1,
  "camera_name": "Front Gate",
  "object_type": "person",
  "start_time": "2026-10-07 11:48:08",
  "end_time": "2026-10-07 11:48:12",
  "attributes": { "shirt": "blue", "pants": "white" },
  "nvr_ip": "192.168.0.112",
  "nvr_channel": 6,
  "video_file": null
}
```

Uploaded videos use relative `HH:MM:SS` offsets instead of wall-clock times.

## Features

- Sources: IP/RTSP cameras, webcams and uploaded video files (MP4, AVI, MOV, MKV, WEBM)
- Flask camera-management dashboard with a live MJPEG annotated feed
- Capture and AI processing run in separate threads, so a slow model never blocks the camera reader
- Shared model instance with locked inference across multiple cameras
- Automatic device selection: CUDA, then Apple MPS, then CPU
- Automatic reconnection for network streams
- Runtime telemetry: display FPS, YOLO FPS, CPU and RAM
- Retrieval side: schema-constrained LLM intent extraction with a keyword fallback, deterministic filtering, NVR playback URLs (Dahua, Hikvision, CP Plus) and a range-request video proxy

## Tech Stack

| Area | Technology |
|------|------------|
| Vision | OpenCV, Ultralytics YOLOv8n, ByteTrack, PyTorch |
| Backend | Python, Flask, Flask-CORS |
| LLM | Ollama with a Llama-family model (local) |
| Frontend | Vue 3 + Vite (search UI), HTML dashboard (camera management) |
| Storage | JSON event store (prototype) |

## Getting Started

### Prerequisites

- Python 3.10+
- `yolov8n.pt` weights (downloaded automatically by Ultralytics on first run, or place it in the project root)
- [Optional] Ollama with a Llama model, for the retrieval side

### Install and run

```bash
git clone https://github.com/riddeshsaboo/[repo-name].git
cd [repo-name]
pip install -r requirements.txt
python web/app.py
```

Open `http://localhost:[port]`, then add a webcam, an RTSP camera or upload a video file. Events are written to `events.json`.

### Connecting the retrieval backend

Set the processing server URL in the retrieval app (`POST /api/config/computer-1`) and run its Flask backend and Vue frontend.

## Example Queries

| Query | Parsed intent |
|-------|---------------|
| Show the person wearing a red shirt after 10 PM | person, shirt=red, time_after=22:00 |
| Find vehicles in camera 2 before 9 PM | vehicle, camera_id=CAM_02, time_before=21:00 |
| Show the person near the front gate wearing a red shirt | person, camera_name=Front Gate, shirt=red |

## Performance Notes

- Motion gating skips inference on static scenes
- Inference is rate-limited to a target FPS (3 FPS in the modular configuration)
- Frames are resized to 704x576 and YOLO runs at image size 640
- One best crop per track, and one event per track instead of one per frame

"On a [MacBook M2] with MPS, 3 simultaneous streams used upot 90% less CPU than running YOLO on every frame, with RAM under 600 MB."

## Limitations

- Color attributes use an HSV heuristic, not a trained classifier, so lighting, shadows and reflections can cause errors
- JSON storage is not suited to high-volume or concurrent workloads
- Search supports only a fixed vocabulary: object type, shirt/pants/vehicle color, camera and time constraints
- No face recognition, re-identification or activity recognition
- No formal accuracy or FPS benchmarks; the target FPS values are configuration settings, not measured guarantees
- No authentication on the API or video proxy; intended for trusted networks

## Future Work

SQLite/PostgreSQL event store, learned attribute models, CLIP-style embeddings for semantic search, zone-based queries, multi-camera re-identification, authentication and encrypted transport.

## License

[MIT]
