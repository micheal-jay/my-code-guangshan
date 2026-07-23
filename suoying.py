import os
import re
import cv2
import numpy as np


# =========================
# 配置参数
# =========================

# 存放多张视图图片的文件夹
INPUT_DIR = "./input_images"

# 输出图片路径
OUTPUT_PATH = "./output_reverse_interlaced.png"

# 是否反着读取图片
# True  表示原来 1,2,3,4,5 会变成 5,4,3,2,1
# False 表示正常读取
REVERSE_READ = True

# 柱镜光栅 pitch，单位：像素
# 这个值需要根据你的屏幕和光栅实际标定
LENS_PITCH = 8.0

# 光栅倾斜参数
# 如果你的光栅是竖直的，先用 0
# 如果是斜贴的，需要慢慢调这个值
SLANT = 0.0

# 视图偏移参数，用来微调左右眼/角度位置
OFFSET = 0.0

# 是否把所有图片缩放到第一张图片大小
RESIZE_TO_FIRST = True


# =========================
# 工具函数
# =========================

def natural_sort_key(filename):
    """
    自然排序：
    例如 1.png, 2.png, 10.png
    会按照 1,2,10 排，而不是 1,10,2
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", filename)
    ]


def read_view_images(input_dir):
    """
    读取文件夹中的所有图片，并根据 REVERSE_READ 决定是否反着读取
    """
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    image_files = [
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in supported_exts
    ]

    if not image_files:
        raise FileNotFoundError("输入文件夹里没有找到图片")

    image_files = sorted(image_files, key=natural_sort_key)

    print("原始读取顺序：")
    for f in image_files:
        print(f)

    if REVERSE_READ:
        image_files = image_files[::-1]

    print("\n实际使用顺序：")
    for f in image_files:
        print(f)

    images = []

    first_size = None

    for filename in image_files:
        path = os.path.join(input_dir, filename)
        img = cv2.imread(path, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError(f"图片读取失败：{path}")

        if first_size is None:
            first_size = (img.shape[1], img.shape[0])
        else:
            if RESIZE_TO_FIRST:
                img = cv2.resize(img, first_size, interpolation=cv2.INTER_AREA)
            else:
                if (img.shape[1], img.shape[0]) != first_size:
                    raise ValueError("所有图片尺寸必须一致，或者把 RESIZE_TO_FIRST 设为 True")

        images.append(img)

    return images


def make_lenticular_interlaced(images, lens_pitch, slant=0.0, offset=0.0):
    """
    生成柱镜光栅交织图

    images:
        多视图图片列表

    lens_pitch:
        单个柱镜周期对应的像素宽度

    slant:
        光栅倾斜参数

    offset:
        视图偏移参数
    """
    num_views = len(images)

    if num_views < 2:
        raise ValueError("至少需要 2 张视图图片")

    height, width, channels = images[0].shape

    for img in images:
        if img.shape != images[0].shape:
            raise ValueError("所有图片尺寸必须一致")

    stack = np.stack(images, axis=0)

    y_indices, x_indices = np.indices((height, width), dtype=np.float32)

    # 根据屏幕像素位置计算当前像素应该取哪一张视图
    position = x_indices + y_indices * slant + offset

    phase = (position % lens_pitch) / lens_pitch

    view_indices = np.floor(phase * num_views).astype(np.int32)

    view_indices = np.clip(view_indices, 0, num_views - 1)

    yy = y_indices.astype(np.int32)
    xx = x_indices.astype(np.int32)

    output = stack[view_indices, yy, xx]

    return output


def main():
    images = read_view_images(INPUT_DIR)

    print(f"\n共读取 {len(images)} 张视图图片")

    output = make_lenticular_interlaced(
        images=images,
        lens_pitch=LENS_PITCH,
        slant=SLANT,
        offset=OFFSET
    )

    cv2.imwrite(OUTPUT_PATH, output)

    print(f"\n输出完成：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
