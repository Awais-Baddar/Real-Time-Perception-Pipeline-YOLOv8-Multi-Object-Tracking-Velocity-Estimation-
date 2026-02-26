from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import time

@dataclass
class Track:
    track_id: int
    xyxy: Tuple[int, int, int, int]
    age: int = 0
    hits: int = 0

    # --- added for velocity estimation ---
    last_cx: Optional[float] = None
    last_cy: Optional[float] = None
    last_t: Optional[float] = None
    vx: float = 0.0  # px/sec
    vy: float = 0.0  # px/sec

def iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea <= 0:
        return 0.0

    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = areaA + areaB - interArea
    return interArea / union if union > 0 else 0.0

class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 10, min_conf: float = 0.35):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_conf = min_conf
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections_xyxy_conf: List[Tuple[Tuple[int, int, int, int], float]]) -> List[Track]:
        # age all tracks
        for t in self.tracks.values():
            t.age += 1

        # filter detections by confidence
        dets = [(box, conf) for (box, conf) in detections_xyxy_conf if conf >= self.min_conf]

        assigned_tracks = set()
        assigned_dets = set()

        track_items = list(self.tracks.items())

        # Greedy match: for each detection, find best IoU track
        for di, (d_box, d_conf) in enumerate(dets):
            best_tid = None
            best_iou = 0.0

            for tid, trk in track_items:
                if tid in assigned_tracks:
                    continue
                score = iou(d_box, trk.xyxy)
                if score > best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is not None and best_iou >= self.iou_threshold:
                # update matched track + compute velocity
                trk = self.tracks[best_tid]

                x1, y1, x2, y2 = d_box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                now = time.time()

                if trk.last_t is not None and trk.last_cx is not None and trk.last_cy is not None:
                    dt = now - trk.last_t
                    if dt > 1e-6:
                        trk.vx = (cx - trk.last_cx) / dt
                        trk.vy = (cy - trk.last_cy) / dt

                trk.last_cx = cx
                trk.last_cy = cy
                trk.last_t = now

                trk.xyxy = d_box
                trk.age = 0
                trk.hits += 1

                assigned_tracks.add(best_tid)
                assigned_dets.add(di)

        # create new tracks for unassigned detections
        for di, (d_box, d_conf) in enumerate(dets):
            if di in assigned_dets:
                continue

            x1, y1, x2, y2 = d_box
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            now = time.time()

            tid = self.next_id
            self.next_id += 1

            self.tracks[tid] = Track(
                track_id=tid,
                xyxy=d_box,
                age=0,
                hits=1,
                last_cx=cx,
                last_cy=cy,
                last_t=now,
                vx=0.0,
                vy=0.0
            )

        # remove old tracks
        to_delete = [tid for tid, trk in self.tracks.items() if trk.age > self.max_age]
        for tid in to_delete:
            del self.tracks[tid]

        return list(self.tracks.values())