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
# 4 排，每排 6 个
# 也就是 6 列 × 4 行，一共 24 个 tile
#
# 左下角是 1
# 从左到右递增
# 一行排满后往上一行
#
# 最终排布：
# 最上排: 19 20 21 22 23 24
# 第3排: 13 14 15 16 17 18
# 第2排:  7  8  9 10 11 12
# 最下排: 1  2  3  4  5  6
# =========================
COLS = 6
ROWS = 4

TILE_W = OUT_W // COLS   # 560
TILE_H = OUT_H // ROWS   # 840

NUM_TILES = COLS * ROWS  # 24
NUM_VIEWS = 24

# =========================
# 输入 / 输出路径
# =========================
INPUT_DIR = r"D:\python project\guangshan\Point"

QUILT_FILE = r"D:\python project\guangshan\Quilt Render Result_qs6x4.png"
SIM_FILE   = r"D:\python project\guangshan\simulated_view_qs6x4.png"

# =========================
# 是否生成模拟图
# =========================
DO_SIMULATE = True

# =========================
# 贴图缩放控制
# =========================
# 不允许把原图放大
ALLOW_UPSCALE = False

# 在 fit 基础上再额外缩小一点
CONTENT_SCALE = 0.82

# tile 内边距，避免内容贴边
MARGIN_X = 5
MARGIN_Y = 10


# =========================
# quilt 排布规则
# =========================
def tile_to_view_label(row, col):
    """
    row: 0 表示最上面一排
    col: 0 表示最左边一列

    左下角为 1；
    从左到右递增；
    一行排完后向上一排继续。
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
# =========================
def tile_index_from_row_col(row, col):
    row_from_bottom = (ROWS - 1) - row
    return row_from_bottom * COLS + col


def row_col_from_tile_index(index):
    if index < 0 or index >= NUM_TILES:
        raise RuntimeError(f"Invalid tile index: {index}")

    row_from_bottom = index // COLS
    col = index % COLS
    row = (ROWS - 1) - row_from_bottom

    return row, col


# =========================
# 查找图片文件
# =========================
def find_image_path(label):
    """
    支持以下命名：
    1.png
    1.jpg
    1.jpeg
    1.bmp
    1.tif
    1.tiff
    1.webp

    也支持：
    01.png
    001.png

    如果 Windows 隐藏扩展名，文件实际还是有扩展名，本函数也能找到。
    如果文件真的没有扩展名，只要 PIL 能打开，也会尝试读取。
    """

    if not os.path.isdir(INPUT_DIR):
        raise FileNotFoundError(f"输入文件夹不存在: {INPUT_DIR}")

    exts = [
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    ]

    name_candidates = [
        str(label),
        f"{label:02d}",
        f"{label:03d}",
    ]

    candidates = []

    for name in name_candidates:
        # 无扩展名
        candidates.append(os.path.join(INPUT_DIR, name))

        # 有扩展名
        for ext in exts:
            candidates.append(os.path.join(INPUT_DIR, name + ext))
            candidates.append(os.path.join(INPUT_DIR, name + ext.upper()))

    # 先精确匹配
    for path in candidates:
        if os.path.isfile(path):
            return path

    # 再扫描整个文件夹，按 stem 数字匹配
    # 例如 1.PNG、01.JPG、001.webp 都可以匹配 label=1
    for filename in os.listdir(INPUT_DIR):
        full_path = os.path.join(INPUT_DIR, filename)

        if not os.path.isfile(full_path):
            continue

        stem, ext = os.path.splitext(filename)

        if ext and ext.lower() not in exts:
            continue

        try:
            number = int(stem)
        except ValueError:
            continue

        if number == label:
            return full_path

    print("")
    print("当前 INPUT_DIR =", INPUT_DIR)
    print("该文件夹中实际存在的文件：")

    for filename in sorted(os.listdir(INPUT_DIR)):
        print("  ", filename)

    raise FileNotFoundError(
        f"找不到视点图: {label}.png / {label}.jpg / {label}.jpeg"
    )


# =========================
# 读取并缩放单张图
# =========================
def load_view_image(label):
    path = find_image_path(label)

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
    print("[19, 20, 21, 22, 23, 24]")
    print("[13, 14, 15, 16, 17, 18]")
    print("[ 7,  8,  9, 10, 11, 12]")
    print("[ 1,  2,  3,  4,  5,  6]")


# =========================
# 生成 quilt
# =========================
def generate_quilt():
    quilt = Image.new(
        "RGB",
        (OUT_W, OUT_H),
        "black",
    )

    # 预先读取 1 ~ 24
    cache = {}

    for label in range(1, NUM_VIEWS + 1):
        cache[label] = load_view_image(label)

    # 按 6×4 规则贴图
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

    output_dir = os.path.dirname(QUILT_FILE)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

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

    output_dir = os.path.dirname(SIM_FILE)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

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

    if DO_SIMULATE:
        simulate_lenticular(
            quilt,
            out_w=1200,
            out_h=1800,
            pitch=14.0,
            tilt=0.18,
            phase=20.0,
        )
