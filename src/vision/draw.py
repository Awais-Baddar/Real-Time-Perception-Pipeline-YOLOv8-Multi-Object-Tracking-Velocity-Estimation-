from typing import List
import cv2
import numpy as np
from .detector import Detection
from .tracker import Track

def draw_detections(frame: np.ndarray, detections: List[Detection], fps: float) -> np.ndarray:
    out = frame.copy()
    cv2.putText(out, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    for d in detections:
        x1, y1, x2, y2 = d.xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), 2)
        label = f"{d.cls_name} {d.conf:.2f}"
        cv2.putText(out, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    return out

def draw_tracks(frame: np.ndarray, tracks: List[Track], fps: float) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    cv2.putText(out, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    risk_count = 0

    for t in tracks:
        # Optional: ignore very new tracks to reduce noise
        if t.hits < 2:
            continue

        x1, y1, x2, y2 = t.xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        speed = (t.vx**2 + t.vy**2) ** 0.5

        in_center = (0.25 * w) <= cx <= (0.75 * w)
        in_bottom = cy >= (0.60 * h)
        approaching = t.vy > 60.0  # px/sec threshold (tune)

        risk = in_center and in_bottom and approaching
        if risk:
            risk_count += 1

        color = (0, 0, 255) if risk else (0, 255, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"ID {t.track_id} | v={speed:.0f}px/s"
        cv2.putText(out, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # draw velocity arrow (scaled + clamped)
        arrow_scale = 0.03
        ax = int(cx + t.vx * arrow_scale)
        ay = int(cy + t.vy * arrow_scale)

        ax = max(0, min(w - 1, ax))
        ay = max(0, min(h - 1, ay))

        cv2.arrowedLine(out, (int(cx), int(cy)), (ax, ay), color, 2, tipLength=0.3)

    if risk_count > 0:
        cv2.putText(out, f"WARNING: {risk_count} approaching object(s)",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    return out