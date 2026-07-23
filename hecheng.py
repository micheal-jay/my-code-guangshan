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


COLS = 8
ROWS = 6

TILE_W = OUT_W // COLS   # 420
TILE_H = OUT_H // ROWS   # 560

NUM_TILES = COLS * ROWS  # 48

# 输入视点图文件夹
# INPUT_DIR = r"D:\python project\guangshan\copies"   D:\python project\distortion\promised images1           D:\python project\distortion\promised images1           r"D:\python project\distortion\predistorted_output_fast"
INPUT_DIR =  r"D:\python project\guangshan\input_views_8"
# 输出文件
QUILT_FILE = r"D:\python project\guangshan\Quilt Render Result_qs8x6a0.75.png"
SIM_FILE   = r"D:\python project\guangshan\simulated_view.png"
# =========================
# 贴图缩放控制
# =========================
# 不允许把原图放大。这样可以避免“做出来比原图二更大”
ALLOW_UPSCALE = False

# 在 fit 基础上再额外缩小一点。
# 1.0 = 不额外缩小
# 0.9 = 再缩小到 90%
# 0.8 = 再缩小到 80%
CONTENT_SCALE = 0.82

# tile 内边距，避免内容贴边
MARGIN_X = 5
MARGIN_Y = 10

# =========================
# 图二对应规则
# 8x6 quilt，内容是：
# 11 11 11 11 12 12 12 12
#  9  9  9  9 10 10 10 10
#  7  7  7  7  8  8  8  8
#  5  5  5  5  6  6  6  6
#  3  3  3  3  4  4  4  4
#  1  1  1  1  2  2  2  2
# =========================
def tile_to_view_label(row, col):
    row_from_bottom = (ROWS - 1) - row
    left_label = row_from_bottom * 2 + 1
    right_label = left_label + 1
    return left_label if col < 4 else right_label


# =========================
# quilt tile 编号
# 左下角是0，向右增加，再逐行向上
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
# 读取 1.png ~ 12.png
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
        raise FileNotFoundError(f"找不到视点图: {label}.png / .jpg / .jpeg")

    print(f"Loading: {path}")
    img = Image.open(path).convert("RGB")

    src_w, src_h = img.size

    # 预留边距后的可用区域
    avail_w = TILE_W - 2 * MARGIN_X
    avail_h = TILE_H - 2 * MARGIN_Y

    # 先按可用区域 fit
    fit_scale = min(avail_w / src_w, avail_h / src_h)

    # 是否允许放大
    if not ALLOW_UPSCALE:
        fit_scale = min(fit_scale, 1.0)

    # 再额外缩小一点，让内容更接近你原图二的视觉大小
    scale = fit_scale * CONTENT_SCALE

    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    img = img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (TILE_W, TILE_H), "black")
    paste_x = (TILE_W - new_w) // 2
    paste_y = (TILE_H - new_h) // 2
    canvas.paste(img, (paste_x, paste_y))

    return canvas


# =========================
# 生成 quilt
# =========================
def generate_quilt():
    quilt = Image.new("RGB", (OUT_W, OUT_H), "black")

    cache = {}
    for label in range(1, 13):
        cache[label] = load_view_image(label)

    for row in range(ROWS):
        for col in range(COLS):
            label = tile_to_view_label(row, col)
            tile = cache[label]
            x = col * TILE_W
            y = row * TILE_H
            quilt.paste(tile, (x, y))

    quilt.save(QUILT_FILE, format="PNG")
    print("Saved:", QUILT_FILE)
    return quilt


# =========================
# 从 quilt 中采样
# =========================
def sample_quilt_pixel(quilt, tile_index, u, v):
    row, col = row_col_from_tile_index(tile_index)

    px = col * TILE_W + min(TILE_W - 1, max(0, int(u * TILE_W)))
    py = row * TILE_H + min(TILE_H - 1, max(0, int(v * TILE_H)))

    return quilt.getpixel((px, py))


# =========================
# 模拟 Looking Glass 倾斜采样
# 这里只是示意，不是设备精确标定值
# =========================
def simulate_lenticular(quilt, out_w=1200, out_h=1800, pitch=14.0, tilt=0.18, phase=20.0):
    out = Image.new("RGB", (out_w, out_h), "black")

    for y in range(out_h):
        y_norm = y / out_h
        for x in range(out_w):
            x_norm = x / out_w

            raw = (x_norm + y_norm * tilt) * pitch + phase
            tile_index = int(math.floor(raw % NUM_TILES))

            u = x_norm % 1.0
            v = y_norm % 1.0

            color = sample_quilt_pixel(quilt, tile_index, u, v)
            out.putpixel((x, y), color)

    out.save(SIM_FILE, format="PNG")
    print("Saved:", SIM_FILE)
    return out


if __name__ == "__main__":
    quilt = generate_quilt()
    simulate_lenticular(
        quilt,
        out_w=1200,
        out_h=1800,
        pitch=14.0,
        tilt=0.18,
        phase=20.0
    )
