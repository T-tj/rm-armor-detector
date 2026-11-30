import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.cv_runner import DetectionRunner


def main():
    """传统 CV · 视频/摄像头检测入口。"""
    # 摄像头：0；视频文件：config.DATA_DIR/armors.mp4
    DetectionRunner().run_video(os.path.join(config.DATA_DIR, "armors.mp4"))


if __name__ == "__main__":
    main()
