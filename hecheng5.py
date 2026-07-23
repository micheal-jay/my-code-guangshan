# -*- coding: utf-8 -*-

import os
import math
import re
import numpy as np
from PIL import Image

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from numba import njit, prange

# 如果你不需要可视化，可以不用管 matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


# ============================================================
# 基础几何工具
# ============================================================

@njit
def polygon_area_numba(poly):
    area = 0.0
    n = len(poly)

    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1

    return abs(area) * 0.5


def clip_polygon_with_line(poly, k, b, keep_above=True):
    def inside(p):
        x, y = p
        kx = k * x + b
        if keep_above:
            return y - kx >= -1e-9
        else:
            return y - kx <= 1e-9

    def intersect(p1, p2):
        x1, y1 = p1
        x2, y2 = p2

        dx = x2 - x1
        dy = y2 - y1

        denom = dy - k * dx

        if abs(denom) < 1e-12:
            return x1, y1

        t = (k * x1 + b - y1) / denom

        return x1 + t * dx, y1 + t * dy

    new_poly = []
    n = len(poly)

    for i in range(n):
        curr = poly[i]
        prev = poly[i - 1]

        curr_in = inside(curr)
        prev_in = inside(prev)

        if curr_in:
            if not prev_in:
                new_poly.append(intersect(prev, curr))
            new_poly.append(curr)

        elif prev_in:
            new_poly.append(intersect(prev, curr))

    return new_poly


# ============================================================
# 单个 cell 面积处理
# ============================================================

def process_one_cell(cell_poly, d, k, p, N, offset=0.0):
    bs = [y - k * x for x, y in cell_poly]

    bmin = min(bs)
    bmax = max(bs)

    step = abs(k) * p

    n_min = math.floor((bmin - k * offset) / step) - 1
    n_max = math.floor((bmax - k * offset) / step) + 1

    cell_result = []
    poly_list = []

    for n in range(n_min, n_max + 1):
        b0 = n * step + k * offset
        b1 = (n + 1) * step + k * offset

        poly = clip_polygon_with_line(cell_poly, k, b0, True)
        if not poly:
            continue

        poly = clip_polygon_with_line(poly, k, b1, False)
        if not poly:
            continue

        area = polygon_area_numba(np.array(poly, dtype=np.float64))

        if area < 1e-8:
            continue

        n_cyclic = n % (N + 1)

        ratio = area / (d * 3 * d)

        cell_result.append((n_cyclic, ratio))
        poly_list.append((poly, n_cyclic, ratio))

    return cell_result, poly_list


# ============================================================
# 栅格处理
# ============================================================

def process_grid_rect_cached(
    x_cells,
    y_cells,
    d,
    k,
    p,
    N,
    build_poly_map=False,
    vis_x=15,
    vis_y=5,
    offset=0.0
):
    results = {}
    poly_map = {} if build_poly_map else None
    cache = {}

    for i in range(x_cells):
        for j in range(y_cells):
            x0 = i * d
            x1 = (i + 1) * d

            y0 = j * 3 * d
            y1 = (j + 1) * 3 * d

            cell_poly = [
                (x0, y0),
                (x1, y0),
                (x1, y1),
                (x0, y1)
            ]

            key = round(y0 - k * x0, 12)

            if key not in cache:
                cell_result, local_poly_list = process_one_cell(
                    cell_poly=cell_poly,
                    d=d,
                    k=k,
                    p=p,
                    N=N,
                    offset=offset
                )

                rel_poly_list = []

                for poly, n_cyclic, ratio in local_poly_list:
                    rel_poly = [(px - x0, py - y0) for px, py in poly]
                    rel_poly_list.append((rel_poly, n_cyclic, ratio))

                cache[key] = (cell_result, rel_poly_list)

            cell_result, rel_poly_list = cache[key]
            results[(i, j)] = cell_result

            if build_poly_map and i < vis_x and j < vis_y:
                abs_poly_list = []

                for rel_poly, n_cyclic, ratio in rel_poly_list:
                    abs_poly = [(px + x0, py + y0) for px, py in rel_poly]
                    abs_poly_list.append((abs_poly, n_cyclic, ratio))

                poly_map[(i, j)] = abs_poly_list

    return results, poly_map


# ============================================================
# 图片读取
# ============================================================

def natural_sort_key(filename):
    """
    用于让 image_01.png, image_02.png, ..., image_12.png 正确排序
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", filename)
    ]


def load_images_from_folder(folder_path, reverse_order=False):
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"输入文件夹不存在: {folder_path}")

    file_list = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".png")
    ]

    file_list = sorted(file_list, key=natural_sort_key)

    if reverse_order:
        file_list = file_list[::-1]

    if len(file_list) == 0:
        raise ValueError(f"文件夹里没有 png 图片: {folder_path}")

    print("\n面积法读取到的图片顺序:")

    for f in file_list:
        print("  ", f)

    images = []

    for f in file_list:
        img_path = os.path.join(folder_path, f)
        img = Image.open(img_path).convert("RGB")
        images.append(np.array(img))

    h0, w0 = images[0].shape[:2]

    for idx, img in enumerate(images):
        h, w = img.shape[:2]

        if h != h0 or w != w0:
            raise ValueError(
                f"第 {idx + 1} 张图片尺寸不一致: {file_list[idx]}, "
                f"当前尺寸={w}x{h}, 第一张尺寸={w0}x{h0}"
            )

    print(f"\n面积法共读取 {len(images)} 张图片")
    print(f"图片尺寸: {w0} x {h0}")

    return images


# ============================================================
# 面积结果打包 + Numba 合成
# ============================================================

def pack_results(results, x_cells, y_cells):
    max_len = max((len(v) for v in results.values()), default=0)

    idx_map = -np.ones((y_cells, x_cells, max_len), dtype=np.int32)
    weight_map = np.zeros((y_cells, x_cells, max_len), dtype=np.float32)
    count_map = np.zeros((y_cells, x_cells), dtype=np.int32)

    for (i, j), cell_info in results.items():
        count_map[j, i] = len(cell_info)

        for t, (n_idx, w) in enumerate(cell_info):
            idx_map[j, i, t] = n_idx
            weight_map[j, i, t] = w

    return idx_map, weight_map, count_map


@njit(parallel=True)
def compose_canvas_numba(img_stack, idx_map, weight_map, count_map):
    num_imgs, H, W, C = img_stack.shape

    x_cells = idx_map.shape[1]

    canvas = np.zeros((H, W, 3), dtype=np.float32)

    for j in prange(H):
        for i in range(x_cells):
            px = i // 3
            subpixel_idx = i % 3

            cnt = count_map[j, i]

            s = 0.0

            for t in range(cnt):
                n_idx = idx_map[j, i, t]
                w = weight_map[j, i, t]

                if n_idx >= 0:
                    s += img_stack[n_idx, j, px, subpixel_idx] * w

            canvas[j, px, subpixel_idx] = s

    return np.clip(canvas, 0, 255).astype(np.uint8)


def compose_canvas_fast(results, images):
    H, W = images[0].shape[:2]

    x_cells = 3 * W
    y_cells = H

    img_stack = np.stack(images, axis=0).astype(np.float32)

    idx_map, weight_map, count_map = pack_results(
        results=results,
        x_cells=x_cells,
        y_cells=y_cells
    )

    canvas = compose_canvas_numba(
        img_stack=img_stack,
        idx_map=idx_map,
        weight_map=weight_map,
        count_map=count_map
    )

    return canvas


# ============================================================
# 可视化
# ============================================================

def visualize(
    x_cells,
    y_cells,
    d,
    k,
    p,
    N,
    poly_map,
    offset=0.0,
    max_x=15,
    max_y=5
):
    if poly_map is None:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = plt.cm.tab10.colors

    x_cells_vis = min(x_cells, max_x)
    y_cells_vis = min(y_cells, max_y)

    for i in range(x_cells_vis):
        for j in range(y_cells_vis):
            rect = plt.Rectangle(
                (i * d, j * 3 * d),
                d,
                3 * d,
                edgecolor="black",
                facecolor="none",
                linewidth=0.5
            )
            ax.add_patch(rect)

    for (i, j), plist in poly_map.items():
        if i >= x_cells_vis or j >= y_cells_vis:
            continue

        for poly, n, ratio in plist:
            color = colors[n % len(colors)]

            ax.add_patch(
                Polygon(
                    poly,
                    facecolor=color,
                    alpha=0.5
                )
            )

            cx = sum(point[0] for point in poly) / len(poly)
            cy = sum(point[1] for point in poly) / len(poly)

            ax.text(
                cx,
                cy,
                f"{n}\n{ratio:.2f}",
                fontsize=6,
                ha="center",
                va="center"
            )

    x_min = 0
    x_max = x_cells_vis * d

    step = abs(k) * p

    for n in range(-10, 20):
        ys = [
            k * x_min + n * step + k * offset,
            k * x_max + n * step + k * offset
        ]

        ax.plot(
            [x_min, x_max],
            ys,
            "k--",
            linewidth=0.5
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, y_cells_vis * 3 * d)
    ax.set_aspect("equal")
    ax.set_title(f"Subpixel stripes offset={offset}")

    plt.gca().invert_yaxis()
    plt.show()


# ============================================================
# 面积法：直接处理指定文件夹
# ============================================================

def process_area_folder_direct(
    input_folder,
    output_file,
    d,
    k,
    pixel,
    cp,
    reverse_order=False,
    offset=0.0,
    vis_x=15,
    vis_y=5,
    show_visualize=False
):
    """
    直接读取指定文件夹里的图片做面积法。

    例如：
    input_folder = r"D:\\python project\\guangshan-c\\number_area_images"

    文件夹里应该是：
    image_01.png
    image_02.png
    ...
    image_12.png
    """

    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)

    print("\n===== 面积权重法：直接读取指定文件夹 =====")
    print("输入文件夹:", input_folder)
    print("输出文件:", output_file)

    images = load_images_from_folder(
        folder_path=input_folder,
        reverse_order=reverse_order
    )

    N = len(images) - 1

    H, W = images[0].shape[:2]

    x_cells = 3 * W
    y_cells = H

    p = cp / (
        d
        * math.cos(math.atan(1 / k))
        * len(images)
        * pixel
    )

    print("N =", N)
    print("H =", H)
    print("W =", W)
    print("x_cells =", x_cells)
    print("y_cells =", y_cells)
    print("p =", p)
    print("offset =", offset)

    results, poly_map = process_grid_rect_cached(
        x_cells=x_cells,
        y_cells=y_cells,
        d=d,
        k=k,
        p=p,
        N=N,
        build_poly_map=show_visualize,
        vis_x=vis_x,
        vis_y=vis_y,
        offset=offset
    )

    canvas = compose_canvas_fast(
        results=results,
        images=images
    )

    Image.fromarray(canvas).save(output_file)

    print("面积法完成:", output_file)

    if show_visualize:
        visualize(
            x_cells=x_cells,
            y_cells=y_cells,
            d=d,
            k=k,
            p=p,
            N=N,
            poly_map=poly_map,
            offset=offset,
            max_x=vis_x,
            max_y=vis_y
        )

    return output_file


# ============================================================
# 融合函数
# ============================================================

def fuse_two_images(
    area_path,
    index_path,
    fuse_path,
    w_area=0.5,
    w_index=0.5
):
    os.makedirs(os.path.dirname(fuse_path), exist_ok=True)

    if not os.path.exists(area_path):
        raise FileNotFoundError(f"缺少面积法结果: {area_path}")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"缺少索引法结果: {index_path}")

    img_area = np.array(Image.open(area_path).convert("RGB")).astype(np.float32)
    img_index = np.array(Image.open(index_path).convert("RGB")).astype(np.float32)

    if img_area.shape != img_index.shape:
        raise ValueError(
            "尺寸不一致:\n"
            f"面积法尺寸: {img_area.shape}\n"
            f"索引法尺寸: {img_index.shape}"
        )

    fused = w_area * img_area + w_index * img_index
    fused = np.clip(fused, 0, 255).astype(np.uint8)

    Image.fromarray(fused).save(fuse_path)

    print("融合完成:", fuse_path)

    return fuse_path


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # 1. 路径设置
    # ========================================================

    # 面积法直接读取这个文件夹
    # 这里放你的 image_01.png 到 image_12.png
    AREA_INPUT_DIR = r"D:\python project\guangshan-c\number_area_images"

    # 索引法仍然使用原来的 base_input_dir
    # 如果 index_method 仍然需要读取 0000 文件夹，就保持这个路径
    INDEX_BASE_INPUT_DIR = r"D:\python project\guangshan-c"

    # 输出文件夹
    AREA_OUTPUT_DIR = r"D:\python project\guangshan-c\area_output"
    INDEX_OUTPUT_DIR = r"D:\python project\guangshan-c\index_output"
    FUSE_OUTPUT_DIR = r"D:\python project\guangshan-c\fused_output"

    # 这次只处理 0000
    START_INDEX = 0
    END_INDEX = 0

    # 当前输出文件名
    current_name = f"{START_INDEX:04d}.png"

    AREA_OUTPUT_FILE = os.path.join(AREA_OUTPUT_DIR, current_name)
    INDEX_OUTPUT_FILE = os.path.join(INDEX_OUTPUT_DIR, current_name)
    FUSE_OUTPUT_FILE = os.path.join(FUSE_OUTPUT_DIR, current_name)

    # ========================================================
    # 2. 参数设置
    # ========================================================

    k = -65 / 9
    offset = 3.7

    # 索引法参数
    x = 1
    d_lens = 6.16

    P = d_lens / (
        x * math.cos(math.atan(1 / k))
    )

    loffset = 0

    # 面积法参数
    d = 1
    pixel = 1 / 3
    cp = 6.16

    # 是否反向读取面积法的 12 张图片
    AREA_REVERSE_ORDER = True

    # 是否显示面积法可视化窗口
    SHOW_AREA_VISUALIZE = False

    print("P =", P)
    print("loffset =", loffset)

    # ========================================================
    # 3. 面积法：直接读取 AREA_INPUT_DIR
    # ========================================================

    process_area_folder_direct(
        input_folder=AREA_INPUT_DIR,
        output_file=AREA_OUTPUT_FILE,
        d=d,
        k=k,
        pixel=pixel,
        cp=cp,
        reverse_order=AREA_REVERSE_ORDER,
        offset=offset,
        vis_x=15,
        vis_y=5,
        show_visualize=SHOW_AREA_VISUALIZE
    )

    # ========================================================
    # 4. 索引法
    # ========================================================

    print("\n===== 索引法 =====")

    from index_method import batch_process_folders_auto_n

    batch_process_folders_auto_n(
        base_input_dir=INDEX_BASE_INPUT_DIR,
        base_output_dir=INDEX_OUTPUT_DIR,
        k=k,
        P=P,
        offset=loffset,
        reverse=False,
        start_index=START_INDEX,
        end_index=END_INDEX,
        device="cpu"
    )

    # ========================================================
    # 5. 融合
    # ========================================================

    print("\n===== 融合结果 =====")

    fuse_two_images(
        area_path=AREA_OUTPUT_FILE,
        index_path=INDEX_OUTPUT_FILE,
        fuse_path=FUSE_OUTPUT_FILE,
        w_area=1,
        w_index=0
    )

    print("\n全部完成")
