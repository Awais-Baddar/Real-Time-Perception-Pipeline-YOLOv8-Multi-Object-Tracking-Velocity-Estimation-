import sys
sys.argv = sys.argv[:1]
import argparse
import os
from datetime import datetime

from src.io.video import open_source
from src.vision.detector import YoloV8Detector
from src.vision.tracker import IoUTracker
from src.utils.timing import FPSTimer


def parse_args():
    p = argparse.ArgumentParser(description="Kalmar Perception Mini - Evaluation")
    p.add_argument("--source", type=str, required=True, help="Video path (recommended) or webcam index")
    p.add_argument("--device", type=str, default="cpu", help="cpu or 0 (cuda device index)")
    p.add_argument("--frames", type=int, default=600, help="Number of frames to evaluate")
    return p.parse_args()


def run_once(source: str, conf: float, imgsz: int, device: str, frames: int):
    cap = open_source(source)

    detector = YoloV8Detector(
        model="yolov8n.pt",
        conf=conf,
        device=device,
        imgsz=imgsz
    )

    tracker = IoUTracker(iou_threshold=0.3, max_age=10, min_conf=conf)
    fps_timer = FPSTimer()

    frame_count = 0
    fps_values = []

    total_detections = 0
    sum_track_counts = 0
    frames_with_tracks = 0
    unique_ids = set()

    while frame_count < frames:
        ok, frame = cap.read()
        if not ok:
            break

        frame_count += 1
        fps_values.append(fps_timer.tick())

        dets = detector.infer(frame)
        total_detections += len(dets)

        tracks = tracker.update([(d.xyxy, d.conf) for d in dets])

        sum_track_counts += len(tracks)
        if len(tracks) > 0:
            frames_with_tracks += 1

        for t in tracks:
            unique_ids.add(t.track_id)

    cap.release()

    avg_fps = (sum(fps_values) / len(fps_values)) if fps_values else 0.0
    dets_per_frame = (total_detections / frame_count) if frame_count else 0.0
    tracks_per_frame = (sum_track_counts / frame_count) if frame_count else 0.0
    tracks_presence_pct = (100.0 * frames_with_tracks / frame_count) if frame_count else 0.0

    return {
        "conf": conf,
        "imgsz": imgsz,
        "frames": frame_count,
        "avg_fps": round(avg_fps, 2),
        "dets_per_frame": round(dets_per_frame, 2),
        "tracks_per_frame": round(tracks_per_frame, 2),
        "unique_track_ids": len(unique_ids),
        "frames_with_tracks_pct": round(tracks_presence_pct, 1),
    }


def main():
    args = parse_args()
    os.makedirs("runs", exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join("runs", f"eval_{run_id}.txt")

    configs = [
        (0.35, 480),
        (0.35, 320),
        (0.50, 480),
        (0.50, 320),
    ]

    results = []
    for conf, imgsz in configs:
        results.append(run_once(args.source, conf=conf, imgsz=imgsz, device=args.device, frames=args.frames))

    lines = []
    lines.append("Kalmar Perception Mini - Evaluation Results\n")
    lines.append(f"Source: {args.source}\nDevice: {args.device}\nFrames target: {args.frames}\n\n")
    lines.append("conf\timgsz\tframes\tavg_fps\tdets/f\ttracks/f\tunique_ids\ttracks_presence%\n")

    for r in results:
        lines.append(
            f"{r['conf']}\t{r['imgsz']}\t{r['frames']}\t{r['avg_fps']}\t"
            f"{r['dets_per_frame']}\t{r['tracks_per_frame']}\t{r['unique_track_ids']}\t"
            f"{r['frames_with_tracks_pct']}\n"
        )

 
    # Pick best FPS with decent tracks presence
    best = max(results, key=lambda x: x["avg_fps"])
    lines.append("\nConclusion (auto):\n")
    lines.append(
        f"Best FPS config: conf={best['conf']} imgsz={best['imgsz']} "
        f"avg_fps={best['avg_fps']} tracks_presence%={best['frames_with_tracks_pct']}\n"
    )

    report = "".join(lines)
    print(report)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Saved evaluation report: {out_path}")


if __name__ == "__main__":
    main()