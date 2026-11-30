import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO
from src import config
from src.hybrid_runner import HybridRunner

# ================= 配置区 =================
# 输入源设置：

# 1. 读图片：
# source_path = os.path.join(config.DATA_DIR, "rm_armor.jpg")
# 2. 读文件夹：
# source_path = config.DATA_DIR
# 3. 读视频：
source_path = os.path.join(config.DATA_DIR, "armors.mp4")     
# 4. 读摄像头：
# source_path = 0
# ==========================================

def main():
    # 1. 检查模型
    if not os.path.exists(config.MODEL_PATH):
        print(f"❌ 找不到模型文件: {config.MODEL_PATH}")
        return
        
    print(f"🔄 正在加载模型: {config.MODEL_PATH} ...")
    model = YOLO(config.MODEL_PATH)
    
    HybridRunner(model, output_dir=config.OUTPUT_HYBRID_DIR).run_source(source_path)


if __name__ == "__main__":
    main()
