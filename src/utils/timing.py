import time

class FPSTimer:
    def __init__(self, smooth: float = 0.9):
        self.smooth = smooth
        self.last = time.time()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.time()
        dt = now - self.last
        self.last = now
        inst = 1.0 / dt if dt > 1e-6 else 0.0
        self.fps = self.smooth * self.fps + (1.0 - self.smooth) * inst
        return self.fps