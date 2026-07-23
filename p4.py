#合成图代码

import os
import math
import numpy as np
from PIL import Image


# =========================
# 输入 / 输出参数
# =========================
INPUT_DIR = r"D:\python project\guangshan\input_views_8"

QUILT_FILE = r"D:\python project\guangshan\Quilt Render Result_qs8x6a0.75.png"
NATIVE_FILE = r"D:\python project\guangshan\output_native.png"
SIM_FILE = r"D:\python project\guangshan\simulated_view.png"

# =========================
# quilt 参数
# =========================
QUILT_W = 3840
QUILT_H = 2160

COLS = 8
ROWS = 6

TILE_W = QUILT_W // COLS   # 420
TILE_H = QUILT_H // ROWS   # 560
NUM_TILES = COLS * ROWS    # 48

# =========================
# native 输出分辨率
# Portrait 常见原生分辨率
# =========================
NATIVE_W = 280
NATIVE_H = 120

# =========================
# 输入视点图数量
# 根据你的规则，实际只用 1~12
# =========================
NUM_VIEWS = 12

# =========================
# 图片缩放控制
# =========================
ALLOW_UPSCALE = False
CONTENT_SCALE = 0.82
MARGIN_X = 20
MARGIN_Y = 30

# =========================
# Looking Glass 参考 calibration
# 这组值只是参考值，需要你自己再调
# =========================
CALIBRATION = {
    "pitch": 52.59267044067383,
    "tilt": -7.083540916442871,
    "center": 0.8167931437492371,
    "subp": 1.0 / (NATIVE_W * 3.0),   # 先用归一化近似
    "ri": 0,
    "bi": 2,
    "invview": 0,
}

# 是否在视图维做线性插值
INTERP_VIEW = True

# 是否翻转输出 y
FLIP_Y = False


# =========================
# 你的 quilt 排列逻辑
# 8x6 quilt，内容：
# 11 11 11 11 12 12 12 12
#  9  9  9  9 10 10 10 10
#  7  7  7  7  8  8  8  8
#  5  5  5  5  6  6  6  6
#  3  3  3  3  4  4  4  4
#  1  1  1  1  2  2  2  2
# =========================

def tile_to_view_label(row, col):
    row_from_bottom = (ROWS - 1) - row
    return row_from_bottom * 4 + (col // 2) + 1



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
# 读取 1~12 视点图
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

    avail_w = TILE_W - 2 * MARGIN_X
    avail_h = TILE_H - 2 * MARGIN_Y

    fit_scale = min(avail_w / src_w, avail_h / src_h)

    if not ALLOW_UPSCALE:
        fit_scale = min(fit_scale, 1.0)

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
# 生成 quilt（严格按你的逻辑）
# =========================
def generate_quilt():
    quilt = Image.new("RGB", (QUILT_W, QUILT_H), "black")

    cache = {}
    for label in range(1, NUM_VIEWS + 1):
        cache[label] = load_view_image(label)

    for row in range(ROWS):
        for col in range(COLS):
            label = tile_to_view_label(row, col)
            tile = cache[label]
            x = col * TILE_W
            y = row * TILE_H
            quilt.paste(tile, (x, y))

    quilt.save(QUILT_FILE, format="PNG")
    print("Saved quilt:", QUILT_FILE)
    return quilt


# =========================
# 生成“唯一视图列表”
# 因为 quilt 中 tile 是重复的，但 native 映射应该在 12 个逻辑视图上连续变化
# 所以这里把 1~12 单独取出来，作为逻辑视图序列
# =========================
def build_unique_view_stack():
    views = []
    for label in range(1, NUM_VIEWS + 1):
        img = load_view_image(label)
        views.append(np.array(img).astype(np.float32))
    return np.stack(views, axis=0)   # (12, H, W, 3)


# =========================
# 连续视图坐标采样
# z_view 是连续值，比如 3.4，表示第4和第5个逻辑视图之间
# =========================
def sample_view_stack(view_stack, u, v, z_view, interp_view=True):
    total_views, h, w, _ = view_stack.shape

    def bilinear_sample(img):
        x = np.clip(u * (w - 1), 0, w - 1)
        y = np.clip(v * (h - 1), 0, h - 1)

        x0 = int(np.floor(x))
        y0 = int(np.floor(y))
        x1 = min(x0 + 1, w - 1)
        y1 = min(y0 + 1, h - 1)

        dx = x - x0
        dy = y - y0

        c00 = img[y0, x0]
        c10 = img[y0, x1]
        c01 = img[y1, x0]
        c11 = img[y1, x1]

        c0 = c00 * (1 - dx) + c10 * dx
        c1 = c01 * (1 - dx) + c11 * dx
        return c0 * (1 - dy) + c1 * dy

    if not interp_view:
        idx = int(round(z_view))
        idx = max(0, min(total_views - 1, idx))
        return bilinear_sample(view_stack[idx])

    z0 = int(np.floor(z_view))
    z1 = min(z0 + 1, total_views - 1)
    t = z_view - z0

    z0 = max(0, min(total_views - 1, z0))
    z1 = max(0, min(total_views - 1, z1))

    c0 = bilinear_sample(view_stack[z0])
    c1 = bilinear_sample(view_stack[z1])
    return c0 * (1 - t) + c1 * t


# =========================
# phase -> 连续逻辑视图坐标
# =========================
def phase_to_view(phase, total_views, invview=False):
    phase = phase - math.floor(phase)   # wrap to [0,1)
    z = (1.0 - phase) * (total_views - 1)
    if invview:
        z = (total_views - 1) - z
    return z


# =========================
# 逻辑视图 -> native interlaced
# 这才是更接近 Looking Glass 的方法
# =========================
def render_native_from_views(
    view_stack,
    out_w,
    out_h,
    pitch,
    tilt,
    center,
    subp,
    ri,
    bi,
    invview,
    interp_view=True,
    flip_y=False,
):
    total_views = view_stack.shape[0]
    out = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # RGB 子像素顺序
    channel_positions = [None, None, None]
    channel_positions[0] = ri
    channel_positions[2] = bi
    channel_positions[1] = 3 - ri - bi

    for y in range(out_h):
        v = y / out_h
        if flip_y:
            v = 1.0 - v

        for x in range(out_w):
            u = x / out_w
            rgb = [0.0, 0.0, 0.0]

            for ch in range(3):
                sub_index = channel_positions[ch]

                # per-subpixel 相位公式
                phase = ((u + v * tilt) + sub_index * subp) * pitch - center

                z_view = phase_to_view(
                    phase=phase,
                    total_views=total_views,
                    invview=bool(invview)
                )

                c = sample_view_stack(
                    view_stack=view_stack,
                    u=u,
                    v=v,
                    z_view=z_view,
                    interp_view=interp_view
                )

                rgb[ch] = c[ch]

            out[y, x] = np.clip(rgb, 0, 255).astype(np.uint8)

    return Image.fromarray(out)


# =========================
# 你原来的示意模拟函数
# 保留，但这里只是示意，不是精确标定
# =========================
def sample_quilt_pixel(quilt, tile_index, u, v):
    row, col = row_col_from_tile_index(tile_index)

    px = col * TILE_W + min(TILE_W - 1, max(0, int(u * TILE_W)))
    py = row * TILE_H + min(TILE_H - 1, max(0, int(v * TILE_H)))

    return quilt.getpixel((px, py))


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
    print("Saved simulated view:", SIM_FILE)
    return out


# =========================
# 主程序
# =========================
if __name__ == "__main__":
    # 1. 先生成你自己的 quilt
    quilt = generate_quilt()

    # 2. 保留你原先的示意模拟
    simulate_lenticular(
        quilt,
        out_w=1200,
        out_h=1800,
        pitch=14.0,
        tilt=0.18,
        phase=20.0
    )

    # 3. 构建逻辑视图序列（1~12）
    view_stack = build_unique_view_stack()

    # 4. 用 Looking Glass 风格方法输出 native 图
    native_img = render_native_from_views(
        view_stack=view_stack,
        out_w=NATIVE_W,
        out_h=NATIVE_H,
        pitch=CALIBRATION["pitch"],
        tilt=CALIBRATION["tilt"],
        center=CALIBRATION["center"],
        subp=CALIBRATION["subp"],
        ri=CALIBRATION["ri"],
        bi=CALIBRATION["bi"],
        invview=CALIBRATION["invview"],
        interp_view=INTERP_VIEW,
        flip_y=FLIP_Y,
    )

    native_img.save(NATIVE_FILE, format="PNG")
    print("Saved native interlaced image:", NATIVE_FILE)
