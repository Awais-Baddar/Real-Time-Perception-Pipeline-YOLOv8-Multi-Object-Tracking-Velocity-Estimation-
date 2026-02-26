import argparse
import os
import sys
from datetime import datetime

import cv2

from src.io.video import open_source
from src.vision.detector import YoloV8Detector
from src.vision.draw import draw_tracks
from src.vision.tracker import IoUTracker
from src.utils.timing import FPSTimer

def parse_args():
    p = argparse.ArgumentParser(description="Kalmar Perception Mini - Detection Demo")
    p.add_argument("--source", type=str, default="0", help="Webcam index or video file path")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--device", type=str, default="cpu", help="cpu or 0")
    p.add_argument("--imgsz", type=int, default=480, help="Inference image size")
    p.add_argument("--save", action="store_true", help="Save output to reports/videos/")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames")
    return p.parse_args()

def main():
    args = parse_args()

    # --- Directories ---
    os.makedirs("reports/videos", exist_ok=True)
    os.makedirs("reports/summaries", exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Using .mp4 as the primary format for better compatibility
    video_path = os.path.join("reports/videos", f"demo_{run_id}.mp4")
    summary_path = os.path.join("reports/summaries", f"summary_{run_id}.txt")

    cap = open_source(args.source)
    detector = YoloV8Detector(args.model, args.conf, args.device, args.imgsz)
    tracker = IoUTracker(iou_threshold=0.3, max_age=10, min_conf=args.conf)
    fps_timer = FPSTimer()

    # --- Video Writer Setup ---
    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS)
        if fps_out is None or fps_out <= 0:
            fps_out = 30.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, fps_out, (w, h))
        print(f"[INFO] Saving video to: {video_path}")

    frame_count = 0
    fps_values = []
    total_detections = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of video stream.")
                break

            frame_count += 1
            fps = fps_timer.tick()
            fps_values.append(fps)

            # 1. Detection & Tracking
            dets = detector.infer(frame)
            total_detections += len(dets)
            tracks = tracker.update([(d.xyxy, d.conf) for d in dets])

            # 2. Visualization
            vis = draw_tracks(frame, tracks, fps)

            # 3. Save Frame (Safety: Resize to match writer dimensions)
            if writer is not None:
                if (vis.shape[1], vis.shape[0]) != (w, h):
                    vis_to_save = cv2.resize(vis, (w, h))
                else:
                    vis_to_save = vis
                writer.write(vis_to_save)

            cv2.imshow("Kalmar Perception Mini", vis)

            # Exit logic
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                print("[INFO] Stop requested by user.")
                break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    finally:
        # --- Crucial: Cleanup ensures video is saved even if you hit ESC ---
        print("[INFO] Finalizing resources...")
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[SUCCESS] Video file finalized at: {video_path}")
        cv2.destroyAllWindows()

        # --- Generate Summary ---
        if frame_count > 0:
            avg_fps = sum(fps_values) / len(fps_values)
            avg_det = total_detections / frame_count
            summary = (
                f"Run: {run_id}\nSource: {args.source}\nModel: {args.model}\n"
                f"Frames: {frame_count}\nAvg FPS: {avg_fps:.2f}\n"
                f"Total Dets: {total_detections}\nAvg Dets/Frame: {avg_det:.2f}\n"
            )
            print("\n=== SUMMARY ===\n" + summary)
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(summary)

if __name__ == "__main__":
    main()