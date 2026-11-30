"""纯 YOLO 运行器"""
from src.base_runner import BaseRunner
from src.utils import draw_yolo_custom


class YoloRunner(BaseRunner):
    OUTPUT_PREFIX = "yolo_"

    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        self.model = model

    def _process_frame(self, frame):
        results = self.model(frame, conf=0.5, iou=0.45, verbose=False)
        return draw_yolo_custom(frame, results)
