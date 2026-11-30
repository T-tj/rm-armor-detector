"""绘制层（纯函数，只吃数据结构、只画图，不做检测）

合并自 原 utils.py + yolo_detector.draw_yolo_custom + hybrid_core 的
draw_yolo_boxes / get_armor_color_by_roi
"""
import math
import cv2
import numpy as np
from src import config


# ===================== 传统 CV 绘制 =====================


def draw_light_bars(img, light_bars):
    """画出所有候选灯条"""
    result_img = img.copy()
    for bar in light_bars:
        color = {'red': (0, 0, 255), 'blue': (255, 0, 0)}.get(bar['color'], (0, 255, 0))
        cv2.drawContours(result_img, [bar['box']], 0, color, 4)
        cx, cy = int(bar['center'][0]), int(bar['center'][1])
        cv2.circle(result_img, (cx, cy), 4, (0, 255, 255), -1)
    return result_img


def draw_matched_bars(img, armors):
    """只画出配对成功的灯条"""
    result_img = img.copy()
    for armor in armors:
        for bar in armor['bars']:
            color = {'red': (0, 0, 255), 'blue': (255, 0, 0)}.get(bar['color'], (0, 255, 0))
            cv2.drawContours(result_img, [bar['box']], 0, color, 5)
            cx, cy = int(bar['center'][0]), int(bar['center'][1])
            cv2.circle(result_img, (cx, cy), 3, (0, 255, 255), -1)
    return result_img


def draw_armors(img, armors):
    """画出装甲板（倾斜大框 + 中心点 + 坐标 + 数字框）"""
    result_img = img.copy()
    bar1 = bar2 = None
    for armor in armors:
        cx, cy = armor['center']
        bar1, bar2 = armor['bars']

        p1, p2 = bar1['center'], bar2['center']
        angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

        dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
        total_width = dist + (bar1['size'][0] + bar2['size'][0]) / 2.0
        height = ((bar1['size'][1] + bar2['size'][1]) / 2.0) * 1.7

        box = cv2.boxPoints(((cx, cy), (total_width, height), angle)).astype(int)
        cv2.drawContours(result_img, [box], 0, (255, 0, 255), 2)
        cv2.circle(result_img, (cx, cy), 3, (0, 255, 0), -1)
        cv2.putText(result_img, f"({cx}, {cy})", (cx - 40, cy - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 255, 255), 5)

    # 数字框：与原始实现一致，循环结束后只对最后一对灯条执行一次
    try:
        pts = np.vstack((bar1['box'], bar2['box']))
        rx, ry, rw, rh = cv2.boundingRect(pts)
        shrink_w = int(rw * 0.15)
        if rw > shrink_w * 2:
            rx += shrink_w
            rw -= shrink_w * 2

        roi = img[ry:ry + rh, rx:rx + rw]
        if roi.size > 0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 50:
                    x, y, w, h = cv2.boundingRect(largest)
                    cv2.rectangle(result_img, (rx + x, ry + y),
                                  (rx + x + w, ry + y + h), (0, 255, 255), 2)
    except Exception:
        pass  # 防御性编程，防止数字框报错

    return result_img

# ===================== YOLO 绘制 =====================
def draw_yolo_custom(frame, results):
    """纯 YOLO：用默认 plot + 叠加中心准星、坐标"""
    annotated_frame = results[0].plot()

    boxes = results[0].boxes
    if boxes is not None:
        for box in boxes:
            cx = int(box.xywh[0][0])
            cy = int(box.xywh[0][1])
            cv2.drawMarker(annotated_frame, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 20, 5)
            text = f"({cx}, {cy})"
            cv2.putText(annotated_frame, text, (cx + 15, cy - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    return annotated_frame


def get_armor_color_by_roi(frame, x1, y1, x2, y2):
    """按两侧灯条区域的红/蓝像素数判定颜色，抵抗背景干扰"""
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown"

    h_img, w_img = roi.shape[:2]
    # 把框切成三份，取左右 1/3（避开中间数字）
    left_roi = roi[:, :w_img // 3]
    right_roi = roi[:, -w_img // 3:]

    def count_colors(img_part):
        hsv = cv2.cvtColor(img_part, cv2.COLOR_BGR2HSV)
        mask_red1 = cv2.inRange(hsv, config.LOWER_RED, config.UPPER_RED)
        mask_red2 = cv2.inRange(hsv, config.LOWER_RED2, config.UPPER_RED2)
        mask_blue = cv2.inRange(hsv, config.LOWER_BLUE, config.UPPER_BLUE)
        red_cnt = cv2.countNonZero(mask_red1) + cv2.countNonZero(mask_red2)
        blue_cnt = cv2.countNonZero(mask_blue)
        return red_cnt, blue_cnt

    r1, b1 = count_colors(left_roi)
    r2, b2 = count_colors(right_roi)
    total_red, total_blue = r1 + r2, b1 + b2

    if total_red > total_blue:
        return "red"
    elif total_blue > total_red:
        return "blue"
    return "unknown"


def draw_yolo_boxes(frame, results):
    """画出 YOLO 装甲板框（红/蓝区分）+ 中心点 + 坐标 + 数字框。原地绘制并返回 box 列表"""
    yolo_boxes = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            yolo_boxes.append((x1, y1, x2, y2))

            # 1. 判断颜色
            color_type = get_armor_color_by_roi(frame, x1, y1, x2, y2)
            if color_type == "red":
                draw_color = (255, 0, 255)      # 粉色
            elif color_type == "blue":
                draw_color = (0, 255, 0)        # 青色
            else:
                draw_color = (255, 255, 255)    # 白色

            # 2. 画装甲板大框
            cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 4)

            # 3. 画中心点、坐标
            cx, cy = int(box.xywh[0][0]), int(box.xywh[0][1])
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
            cv2.putText(frame, f"({cx}, {cy})", (cx + 15, cy - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # 4. 数字框
            shrink_x = int((x2 - x1) * 0.25)
            rx1, rx2 = x1 + shrink_x, x2 - shrink_x
            if rx2 > rx1:
                roi_digit = frame[y1:y2, rx1:rx2]
                if roi_digit.size > 0:
                    gray = cv2.cvtColor(roi_digit, cv2.COLOR_BGR2GRAY)
                    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest_cnt = max(contours, key=cv2.contourArea)
                        if cv2.contourArea(largest_cnt) > 50:
                            dx, dy, dw, dh = cv2.boundingRect(largest_cnt)
                            cv2.rectangle(frame, (rx1 + dx, y1 + dy),
                                          (rx1 + dx + dw, y1 + dy + dh), (0, 255, 255), 2)
    return yolo_boxes
