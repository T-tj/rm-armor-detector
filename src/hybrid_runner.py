"""YOLO + 传统 CV 双引擎融合运行器（融合编排内联在此）"""
import cv2
import numpy as np

from src.base_runner import BaseRunner
from src.detector import find_light_bars
from src.geometry import match_armors
from src.utils import draw_yolo_boxes


class HybridRunner(BaseRunner):
    OUTPUT_PREFIX = "hybrid_"

    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        self.model = model

    def _process_frame(self, frame):
        """双引擎融合：YOLO 定位 → 干净原图上传统 CV 精修（边界截断）"""
        clean_frame = frame.copy()          # 备份干净原图，杜绝 YOLO 画框污染

        # 1. YOLO 识别，只在展示帧上画框
        results = self.model(frame, conf=0.5, iou=0.45, verbose=False)
        yolo_boxes = draw_yolo_boxes(frame, results)

        # 2. 传统 CV 在干净原图上裁剪识别
        for (x1, y1, x2, y2) in yolo_boxes:
            padding = 0
            x1c, y1c = max(0, x1 - padding), max(0, y1 - padding)
            x2c, y2c = min(clean_frame.shape[1], x2 + padding), min(clean_frame.shape[0], y2 + padding)

	    # 从 clean_frame 里切，不让紫框污染传统 CV
            roi = clean_frame[y1c:y2c, x1c:x2c]
            if roi.size == 0:
                continue

            bars = find_light_bars(roi)
            armors = match_armors(bars)

            for armor in armors:
                for bar in armor["bars"]:
                    draw_color = (0, 0, 255) if bar["color"] == "red" else (255, 0, 0)
                    global_box = bar["box"] + [x1c, y1c]

                    # 把灯条框压回 YOLO 框内部，杜绝外扩
                    global_box[:, 0] = np.clip(global_box[:, 0], x1c, x2c)
                    global_box[:, 1] = np.clip(global_box[:, 1], y1c, y2c)

                    cv2.drawContours(frame, [global_box], 0, draw_color, 2)
                    cx, cy = int(bar["center"][0] + x1c), int(bar["center"][1] + y1c)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

        return frame
