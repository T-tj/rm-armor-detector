"""BaseRunner：统一 输入分流 / 逐帧处理 / 保存 / 实时显示 的样板"""
import os
import cv2
from src import config


class BaseRunner:
    VIDEO_SUFFIXES = (".mp4", ".avi", ".mov")
    IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
    OUTPUT_PREFIX = "out_"

    def __init__(self, output_dir=None, target_width=1280,
                 window_name="RM Armor Detector", verbose=True):
        self.output_dir = output_dir or getattr(config, "OUTPUT_CV_DIR", "outputs")
        self.target_width = target_width
        self.window_name = window_name
        self.verbose = verbose

        # 最近一次检测结果（供外部读取，不改变 run_* 的单帧返回契约）
        self.last_result = None
        self.last_bars = []
        self.last_armors = []


    # ---------- 子类必须实现 ----------
    def _process_frame(self, frame):
        """输入 BGR 帧，返回画好的帧。子类实现。"""
        raise NotImplementedError

    # ---------- 可选钩子 ----------
    def _preprocess(self, frame):
        return self._resize(frame)

    def _on_frame(self, result):
        """每帧处理完的回调（可选，子类/使用方覆盖，用于实时取坐标等）。"""
        pass


    # ---------- 通用能力 ----------
    @classmethod
    def _is_video(cls, source):
        """判断输入源是否为视频文件路径。"""
        return isinstance(source, str) and source.lower().endswith(cls.VIDEO_SUFFIXES)
    
    def _resize(self, frame):
        """按统一宽度等比缩放图像，宽度一致时直接返回原图。"""
        h, w = frame.shape[:2]
        if w == self.target_width:
            return frame
        return cv2.resize(frame, (self.target_width, int(h * self.target_width / w)))
    
    def output_path(self, source):
        """生成 ``cv_<原文件名>`` 形式的结果保存路径。"""
        return os.path.join(self.output_dir, f"cv_{os.path.basename(source)}")
    

    def run_source(self, source, show=True):
        """统一入口：自动分流 图片 / 文件夹 / 视频 / 摄像头。"""
        if isinstance(source, int) or self._is_video(source):
            return self.run_video(source, show=show)
        if isinstance(source, str) and os.path.isdir(source):
            return self.run_folder(source, show=show)
        if isinstance(source, str) and source.lower().endswith(self.IMAGE_SUFFIXES):
            return self.run_image(source, show=show)
        print(f"❌ 不支持的输入格式: {source}")
        return False

    def run_folder(self, folder, show=True):
        """处理文件夹"""
        import glob
        imgs = sorted(sum((glob.glob(os.path.join(folder, f"*{e}"))
                           for e in self.IMAGE_SUFFIXES), []))
        if self.verbose:
            print(f"🟪 发现文件夹，共 {len(imgs)} 张图片")
        ok = True
        for p in imgs:
            ok = self.run_image(p, show=False) and ok
        return ok

    def run_image(self, image_path, show=True):
        """处理图片"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ 无法读取图片: {image_path}")
            return False
        if self.verbose:
            print(f"🟨 正在处理图片: {image_path}")

        result = self._process_frame(self._preprocess(img))

        os.makedirs(self.output_dir, exist_ok=True)
        save_path = self.output_path(image_path)
        cv2.imwrite(save_path, result)
        if self.verbose:
            print(f"🟩 图片已保存至: {save_path}")

        if show:
            cv2.imshow(self.window_name, result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return True

    def run_video(self, source, show=True):
        """处理视频"""
        is_camera = isinstance(source, int)
        is_video = self._is_video(source)
        cap = (cv2.VideoCapture(source, cv2.CAP_V4L2) if is_camera
               else cv2.VideoCapture(source))
        if not cap.isOpened():
            print(f"❌ 无法打开输入源: {source}")
            return False

        os.makedirs(self.output_dir, exist_ok=True)
        out, save_path = None, None
        if is_video:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            target_height = int(height * self.target_width / width)
            save_path = self.output_path(source)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(save_path, fourcc, fps,
                                  (self.target_width, target_height))
            if self.verbose:
                print(f"🎬 正在处理视频并保存至: {save_path}")
        elif self.verbose:
            print("🎥 正在读取摄像头，按 'q' 退出（不保存视频）...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = self._process_frame(self._preprocess(frame))
            if out is not None:
                out.write(result)
            if show:
                cv2.imshow(self.window_name, result)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if out is not None:
            out.release()
        if self.verbose and save_path:
            print(f"🟩 视频处理完成，已保存至: {save_path}")
        if show:
            cv2.destroyAllWindows()
        return True
