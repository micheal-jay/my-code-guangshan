import os
import math
from PIL import Image

# =========================
# 输出参数
# =========================
OUT_W = 3360
OUT_H = 3360

QUILT_WIDTH = 3360
QUILT_HEIGHT = 3360

# =========================
# quilt 排布参数
# =========================
# 新规则：
# 4 行 × 4 列，一共 16 个 tile
# 左下角是 1，右上角是 16
# 从左到右排列，一行排完后往上一行
# =========================
COLS = 4
ROWS = 4

TILE_W = OUT_W // COLS   # 840
TILE_H = OUT_H // ROWS   # 840

NUM_TILES = COLS * ROWS  # 16
NUM_VIEWS = 16

# =========================
# 输入 / 输出路径
# =========================
# 输入文件夹中需要有：
# 1.png ~ 16.png
# 或 1.jpg ~ 16.jpg
# 或 1.jpeg ~ 16.jpeg
INPUT_DIR = r"D:\python project\guangshan\Point"

# 输出文件
QUILT_FILE = r"D:\python project\guangshan\Quilt Render Result_qs4x4.png"
SIM_FILE   = r"D:\python project\guangshan\simulated_view_qs4x4.png"

# =========================
# 贴图缩放控制
# =========================
# 不允许把原图放大
ALLOW_UPSCALE = False

# 在 fit 基础上再额外缩小一点
# 1.0 = 不额外缩小
# 0.9 = 再缩小到 90%
# 0.8 = 再缩小到 80%
CONTENT_SCALE = 0.82

# tile 内边距，避免内容贴边
MARGIN_X = 5
MARGIN_Y = 10


# =========================
# 新 quilt 排布规则
# =========================
# 一共 16 张图：1.png ~ 16.png
# 一共 16 个 tile：4列 x 4行
#
# row: 0 表示最上面一排
# col: 0 表示最左边一列
#
# 左下角为 1，向右递增：
#
# 最上面一排: 13 14 15 16
# 第三排:      9 10 11 12
# 第二排:      5  6  7  8
# 最下面一排:  1  2  3  4
# =========================
def tile_to_view_label(row, col):
    """
    row: 0 表示最上面一排
    col: 0 表示最左边一列

    规则：
    左下角是 1；
    从左到右递增；
    一行排完后往上一行；
    右上角是 16。
    """
    row_from_bottom = (ROWS - 1) - row
    linear_index = row_from_bottom * COLS + col

    label = linear_index + 1

    if label < 1 or label > NUM_VIEWS:
        raise RuntimeError(f"Invalid view label: {label}")

    return label


# =========================
# quilt tile 编号
# 左下角是 0，向右增加，再逐行向上
# 这个主要给模拟采样函数使用
# =========================
def tile_index_from_row_col(row, col):
    row_from_bottom = (ROWS - 1) - row
    return row_from_bottom * COLS + col


def row_col_from_tile_index(index):
    row_from_bottom = index // COLS
    col = index % COLS
    row = (ROWS - 1) - row_from_bottom
    return row, col


# =========================
# 读取 1.png ~ 16.png
# =========================
def load_view_image(label):
    candidates = [
        os.path.join(INPUT_DIR, f"{label}.png"),
        os.path.join(INPUT_DIR, f"{label}.jpg"),
        os.path.join(INPUT_DIR, f"{label}.jpeg"),
    ]

    path = None

    for p in candidates:
        if os.path.exists(p):
            path = p
            break

    if path is None:
        raise FileNotFoundError(
            f"找不到视点图: {label}.png / {label}.jpg / {label}.jpeg"
        )

    print(f"Loading view {label}: {path}")

    img = Image.open(path).convert("RGB")

    src_w, src_h = img.size

    # 预留边距后的可用区域
    avail_w = TILE_W - 2 * MARGIN_X
    avail_h = TILE_H - 2 * MARGIN_Y

    if avail_w <= 0 or avail_h <= 0:
        raise RuntimeError(
            f"Margin is too large for tile size: "
            f"TILE_W={TILE_W}, TILE_H={TILE_H}, "
            f"MARGIN_X={MARGIN_X}, MARGIN_Y={MARGIN_Y}"
        )

    # 先按可用区域 fit
    fit_scale = min(
        avail_w / src_w,
        avail_h / src_h,
    )

    # 是否允许放大
    if not ALLOW_UPSCALE:
        fit_scale = min(fit_scale, 1.0)

    # 再额外缩小
    scale = fit_scale * CONTENT_SCALE

    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    img = img.resize(
        (new_w, new_h),
        Image.LANCZOS,
    )

    canvas = Image.new(
        "RGB",
        (TILE_W, TILE_H),
        "black",
    )

    paste_x = (TILE_W - new_w) // 2
    paste_y = (TILE_H - new_h) // 2

    canvas.paste(
        img,
        (paste_x, paste_y),
    )

    return canvas


# =========================
# 打印当前排布，方便检查
# =========================
def print_layout():
    print("Current quilt layout:")
    print("top row first, bottom row last")

    for row in range(ROWS):
        labels = []

        for col in range(COLS):
            labels.append(tile_to_view_label(row, col))

        print(labels)

    print("")
    print("Expected layout:")
    print("[13, 14, 15, 16]")
    print("[ 9, 10, 11, 12]")
    print("[ 5,  6,  7,  8]")
    print("[ 1,  2,  3,  4]")


# =========================
# 生成 quilt
# =========================
def generate_quilt():
    quilt = Image.new(
        "RGB",
        (OUT_W, OUT_H),
        "black",
    )

    # 预先读取 1 ~ 16
    cache = {}

    for label in range(1, NUM_VIEWS + 1):
        cache[label] = load_view_image(label)

    # 按 4×4 规则贴图
    for row in range(ROWS):
        for col in range(COLS):
            label = tile_to_view_label(row, col)
            tile = cache[label]

            x = col * TILE_W
            y = row * TILE_H

            quilt.paste(
                tile,
                (x, y),
            )

            print(
                f"Paste view {label:02d} "
                f"to row={row}, col={col}, "
                f"x={x}, y={y}"
            )

    quilt.save(
        QUILT_FILE,
        format="PNG",
    )

    print("Saved:", QUILT_FILE)

    return quilt


# =========================
# 从 quilt 中采样
# =========================
def sample_quilt_pixel(quilt, tile_index, u, v):
    row, col = row_col_from_tile_index(tile_index)

    px = col * TILE_W + min(
        TILE_W - 1,
        max(
            0,
            int(u * TILE_W),
        ),
    )

    py = row * TILE_H + min(
        TILE_H - 1,
        max(
            0,
            int(v * TILE_H),
        ),
    )

    return quilt.getpixel((px, py))


# =========================
# 模拟 Looking Glass 倾斜采样
# 这里只是示意，不是设备精确标定值
# =========================
def simulate_lenticular(
    quilt,
    out_w=1200,
    out_h=1800,
    pitch=14.0,
    tilt=0.18,
    phase=20.0,
):
    out = Image.new(
        "RGB",
        (out_w, out_h),
        "black",
    )

    for y in range(out_h):
        y_norm = y / out_h

        for x in range(out_w):
            x_norm = x / out_w

            raw = (x_norm + y_norm * tilt) * pitch + phase

            tile_index = int(
                math.floor(raw % NUM_TILES)
            )

            u = x_norm % 1.0
            v = y_norm % 1.0

            color = sample_quilt_pixel(
                quilt,
                tile_index,
                u,
                v,
            )

            out.putpixel(
                (x, y),
                color,
            )

    out.save(
        SIM_FILE,
        format="PNG",
    )

    print("Saved:", SIM_FILE)

    return out


# =========================
# 主程序
# =========================
if __name__ == "__main__":
    print_layout()

    quilt = generate_quilt()

    simulate_lenticular(
        quilt,
        out_w=1200,
        out_h=1800,
        pitch=14.0,
        tilt=0.18,
        phase=20.0,
    )
