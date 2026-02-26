from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from ultralytics import YOLO

@dataclass
class Detection:
    xyxy: Tuple[int, int, int, int]
    conf: float
    cls_id: int
    cls_name: str

class YoloV8Detector:
    def __init__(self, model: str = "yolov8n.pt", conf: float = 0.25, device: str = "cpu", imgsz: int = 480):
        self.model = YOLO(model)
        self.conf = conf
        self.device = device
        self.imgsz = imgsz
        self.names = self.model.names

    def infer(self, frame_bgr: np.ndarray) -> List[Detection]:
   
        results = self.model.predict(
            frame_bgr,
            conf=self.conf,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False
        )

        r0 = results[0]
        dets: List[Detection] = []

        if r0.boxes is None:
            return dets

        for b in r0.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0].item())
            cls_id = int(b.cls[0].item())
            name = str(self.names.get(cls_id, str(cls_id)))

            dets.append(
                Detection(
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    conf=conf,
                    cls_id=cls_id,
                    cls_name=name,
                )
            )

        return dets