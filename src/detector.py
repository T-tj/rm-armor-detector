"""传统 CV 灯条粗筛（纯函数，只返回数据）"""
import cv2
from src import config


def find_light_bars(img):
    """检测图像中的红/蓝灯条并完成几何过滤"""
    h_img, _ = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    masks = [
        ("red", cv2.bitwise_or(cv2.inRange(hsv, config.LOWER_RED, config.UPPER_RED),
                               cv2.inRange(hsv, config.LOWER_RED2, config.UPPER_RED2))),
        ("blue", cv2.inRange(hsv, config.LOWER_BLUE, config.UPPER_BLUE)),
    ]

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, config.KERNEL_CLOSE_SIZE)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, config.KERNEL_OPEN_SIZE)

    light_bars = []
    for color_name, mask in masks:
        # 闭运算连接断点，开运算去外围光晕
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < config.MIN_AREA:
                continue

            rect = cv2.minAreaRect(contour)
            (cx, cy), (w, h), angle = rect
            if cy > h_img * 0.85:  # 底部 ROI 屏蔽
                continue

            if w > h:  # 统一让长边为 h
                w, h = h, w
                angle += 90

            aspect_ratio = h / w
            fill_ratio = area / (w * h) if (w * h) > 0 else 0
            if (config.MIN_RATIO < aspect_ratio < config.MAX_RATIO and
                    h > config.MIN_HEIGHT and
                    fill_ratio > config.MIN_FILL_RATIO):
                light_bars.append({
                    'color': color_name,
                    'center': (cx, cy),
                    'size': (w, h),
                    'angle': angle,
                    'box': cv2.boxPoints(rect).astype(int),
                })
    return light_bars
