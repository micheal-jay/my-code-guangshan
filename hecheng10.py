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
# 5 列 × 2 行，一共 10 个 tile
# 左下角是 1，右上角是 10
# =========================
COLS = 5
ROWS = 2

TILE_W = OUT_W // COLS   # 672
TILE_H = OUT_H // ROWS   # 1680

NUM_TILES = COLS * ROWS  # 10
NUM_VIEWS = 10

# =========================
# 输入 / 输出路径
# =========================
# 输入文件夹中需要有：
# 1.png ~ 10.png
# 或 1.jpg ~ 10.jpg
# 或 1.jpeg ~ 10.jpeg
INPUT_DIR = r"D:\python project\guangshan\Point"

# 输出文件
QUILT_FILE = r"D:\python project\guangshan\Quilt Render Result_qs5x2.png"
SIM_FILE   = r"D:\python project\guangshan\simulated_view_qs5x2.png"

# =========================
# 贴图缩放控制
# =========================
ALLOW_UPSCALE = False

CONTENT_SCALE = 0.82

MARGIN_X = 5
MARGIN_Y = 10


# =========================
# quilt 排布规则
# =========================
# row: 0 表示最上面一排
# col: 0 表示最左边一列
#
# 最上面一排: 6 7 8 9 10
# 最下面一排: 1 2 3 4 5
# =========================
def tile_to_view_label(row, col):
    row_from_bottom = (ROWS - 1) - row
    linear_index = row_from_bottom * COLS + col

    label = linear_index + 1

    if label < 1 or label > NUM_VIEWS:
        raise RuntimeError(f"Invalid view label: {label}")

    return label


# =========================
# tile 编号
# 左下角是 0，向右增加，再逐行向上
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
# 读取 1.png ~ 10.png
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

    avail_w = TILE_W - 2 * MARGIN_X
    avail_h = TILE_H - 2 * MARGIN_Y

    if avail_w <= 0 or avail_h <= 0:
        raise RuntimeError(
            f"Margin is too large for tile size: "
            f"TILE_W={TILE_W}, TILE_H={TILE_H}, "
            f"MARGIN_X={MARGIN_X}, MARGIN_Y={MARGIN_Y}"
        )

    fit_scale = min(
        avail_w / src_w,
        avail_h / src_h,
    )

    if not ALLOW_UPSCALE:
        fit_scale = min(fit_scale, 1.0)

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
# 打印当前排布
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
    print("[ 6,  7,  8,  9, 10]")
    print("[ 1,  2,  3,  4,  5]")


# =========================
# 生成 quilt
# =========================
def generate_quilt():
    quilt = Image.new(
        "RGB",
        (OUT_W, OUT_H),
        "black",
    )

    cache = {}

    for label in range(1, NUM_VIEWS + 1):
        cache[label] = load_view_image(label)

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
