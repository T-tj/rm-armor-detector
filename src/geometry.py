"""传统 CV 装甲板自适应配对（纯函数）"""
import math
from src import config


def match_armors(light_bars):
    """对灯条两两配对，输出装甲板列表"""
    armors = []
    used_bars = set()

    for i in range(len(light_bars)):
        if i in used_bars:
            continue
        for j in range(i + 1, len(light_bars)):
            if j in used_bars:
                continue

            bar1, bar2 = light_bars[i], light_bars[j]
            if bar1['color'] != bar2['color']:
                continue

            avg_h = (bar1['size'][1] + bar2['size'][1]) / 2.0
            if avg_h < 15:          # 灯条太短，跳过
                continue

            if abs(bar1['center'][1] - bar2['center'][1]) > avg_h * config.MAX_Y_DIFF_RATIO:
                continue

            if abs(bar1['size'][1] - bar2['size'][1]) > avg_h * config.MAX_H_DIFF_RATIO:
                continue

            dist = math.sqrt((bar1['center'][0] - bar2['center'][0]) ** 2 +
                             (bar1['center'][1] - bar2['center'][1]) ** 2)
            if dist < config.MIN_DISTANCE_PIXELS:
                continue

            ratio = dist / avg_h
            if not (config.MIN_DISTANCE_RATIO < ratio < config.MAX_DISTANCE_RATIO):
                print(f"🛑 差点就配上了! 但比例不对: {ratio:.2f}, 距离:{dist:.1f}, 高度:{avg_h:.1f}")
                continue

            armors.append({
                'color': bar1['color'],
                'center': (int((bar1['center'][0] + bar2['center'][0]) / 2),
                           int((bar1['center'][1] + bar2['center'][1]) / 2)),
                'bars': [bar1, bar2],
            })
            used_bars.add(i)
            used_bars.add(j)
            print(f"✅ 成功配对一对 {bar1['color']} 装甲板！")
            break

    return armors
