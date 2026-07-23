#画数字白色和背景黑色的图像

import os
import cv2
import numpy as np

# 输出目录
out_dir = r"D:\python project\guangshan\input_views_8"
os.makedirs(out_dir, exist_ok=True)

# 分辨率
W = 3360
H = 3360

# 图片数量
N = 48

# 每一块宽度
block_w = W // N   # 160

for i in range(N):
    # 全黑背景
    img = np.zeros((H, W, 3), dtype=np.uint8)

    # 当前白块位置
    x1 = i * block_w
    x2 = (i + 1) * block_w if i < N - 1 else W

    # 画白块
    img[:, x1:x2] = 255

    # 数字内容
    text = str(i + 1)

    # 字体参数
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 8
    thickness = 20

    # 计算文字大小，方便居中
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # 让数字居中放在白块里
    text_x = x1 + (x2 - x1 - tw) // 2
    text_y = (H + th) // 2

    # 在白块中写黑色数字
    cv2.putText(
        img,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA
    )

    # 保存
    save_path = os.path.join(out_dir, f"{i+1}.png")
    cv2.imwrite(save_path, img)

print("8张图片生成完成")
