import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.cv_runner import DetectionRunner


def main():
    """传统 CV · 单图检测入口"""
    DetectionRunner().run_image(os.path.join(config.DATA_DIR, "robot.jpg"))


if __name__ == "__main__":
    main()
