"""传统 CV 装甲板检测运行器"""
from src.base_runner import BaseRunner
from src.detector import find_light_bars
from src.geometry import match_armors
from src.utils import draw_matched_bars, draw_armors


class DetectionRunner(BaseRunner):
    OUTPUT_PREFIX = "cv_"

    def _process_frame(self, frame):
        # 传统 CV 流水线：灯条粗筛 -> 装甲板配对
        bars = find_light_bars(frame)
        armors = match_armors(bars)

        # 挂到实例上，供外部读取（返回值仍是单帧，不改契约）
        self.last_bars = bars
        self.last_armors = armors
        if self.verbose:
            print(f"找到 {len(bars)} 个疑似灯条")
            print(f"找到 {len(armors)} 个装甲板")
        return draw_armors(draw_matched_bars(frame, armors), armors)
