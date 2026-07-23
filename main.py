import math
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from numba import njit

# =========================
# 基础几何工具
# =========================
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
        return (y - kx >= -1e-9) if keep_above else (y - kx <= 1e-9)

    def intersect(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1
        t = (k*x1 + b - y1) / (dy - k*dx + 1e-12)
        return (x1 + t*dx, y1 + t*dy)

    new_poly = []
    n = len(poly)
    for i in range(n):
        curr = poly[i]
        prev = poly[i - 1]
        if inside(curr):
            if not inside(prev):
                new_poly.append(intersect(prev, curr))
            new_poly.append(curr)
        elif inside(prev):
            new_poly.append(intersect(prev, curr))
    return new_poly

# =========================
# 栅格处理
# =========================
def process_grid_rect(x_cells, y_cells, d, k, p, N):
    results = {}
    poly_map = {}

    for i in range(x_cells):
        for j in range(y_cells):
            x0, x1 = i*d, (i+1)*d
            y0, y1 = j*3*d, (j+1)*3*d  # 高度3d
            cell_poly = [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]

            bs = [y - k*x for (x,y) in cell_poly]
            bmin, bmax = min(bs), max(bs)

            n_min = math.floor(bmin / (k*p)) - 1
            n_max = math.floor(bmax / (k*p)) + 1

            cell_result = []
            poly_list = []

            for n in range(n_min, n_max + 1):
                poly = clip_polygon_with_line(cell_poly, k, n*k*p, True)
                if not poly: continue
                poly = clip_polygon_with_line(poly, k, (n+1)*k*p, False)
                if not poly: continue

                area = polygon_area_numba(np.array(poly))
                if area < 1e-8: continue

                n_cyclic = n % (N+1)
                ratio = area / (d*3*d)

                cell_result.append((n_cyclic, ratio))
                poly_list.append((poly, n_cyclic, ratio))

            results[(i,j)] = cell_result
            poly_map[(i,j)] = poly_list

    return results, poly_map

# =========================
# 读取图片文件夹
# =========================
def load_images(folder_path):
    file_list = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')])
    images = []
    for fname in file_list:
        img = Image.open(os.path.join(folder_path, fname)).convert('RGB')
        images.append(np.array(img))
    return images

# =========================
# 子像素画布合成（向量化）
# =========================
def compose_canvas_fast(results, images):
    H, W = images[0].shape[:2]
    x_cells = 3 * W
    y_cells = H
    canvas = np.zeros((H, W, 3), dtype=np.float32)

    img_stack = np.stack(images, axis=0).astype(np.float32)  # (N+1,H,W,3)

    for i in range(x_cells):
        px = i // 3
        subpixel_idx = i % 3
        for j in range(y_cells):
            cell_info = results.get((i,j), [])
            if not cell_info:
                continue
            n_idxs, weights = zip(*cell_info)
            n_idxs = np.array(n_idxs, dtype=int)
            weights = np.array(weights, dtype=np.float32)
            canvas[j, px, subpixel_idx] = np.sum(img_stack[n_idxs, j, px, subpixel_idx] * weights)

    return np.clip(canvas, 0, 255).astype(np.uint8)

# =========================
# 可视化
# =========================
def visualize(x_cells, y_cells, d, k, p, N, poly_map, max_x=15, max_y=5):
    x_cells_vis = min(x_cells, max_x)
    y_cells_vis = min(y_cells, max_y)
    fig, ax = plt.subplots(figsize=(10,5))
    colors = plt.cm.tab10.colors

    for i in range(x_cells_vis):
        for j in range(y_cells_vis):
            rect = plt.Rectangle((i*d, j*3*d), d, 3*d, edgecolor='black', facecolor='none', linewidth=0.5)
            ax.add_patch(rect)

    for (i,j), plist in poly_map.items():
        if i >= x_cells_vis or j >= y_cells_vis:
            continue
        for poly, n, ratio in plist:
            color = colors[n % len(colors)]
            patch = Polygon(poly, facecolor=color, alpha=0.5)
            ax.add_patch(patch)
            cx = sum(p[0] for p in poly)/len(poly)
            cy = sum(p[1] for p in poly)/len(poly)
            ax.text(cx, cy, f"{n}\n{ratio:.2f}", fontsize=6, ha='center', va='center')

    x_min, x_max = 0, x_cells_vis*d
    for n in range(-10,10):
        xs = [x_min, x_max]
        ys = [k*x_min + n*k*p, k*x_max + n*k*p]
        ax.plot(xs, ys, 'k--', linewidth=0.5)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, y_cells_vis*3*d)
    ax.set_aspect('equal')
    ax.set_title(f"Subpixel stripes (Max grid: {x_cells_vis}x{y_cells_vis})")
    plt.gca().invert_yaxis()
    plt.show()

# =========================
# 主程序
# =========================
if __name__ == "__main__":
    folder = r"D:\python project\guangshan\input_views"
    images = load_images(folder)
    N = len(images) - 1

    H, W = images[0].shape[:2]
    x_cells = 3 * W
    y_cells = H
    d = 1
    k = 3
    pixel = 0.0807/3
    cp = 0.50725
    p = cp/(d*math.cos(math.atan(1/k))*len(images)*pixel)
    print("水平周期 p =", p)

    results, poly_map = process_grid_rect(x_cells, y_cells, d, k, p, N)
    canvas = compose_canvas_fast(results, images)
    Image.fromarray(canvas).save(os.path.join(folder, r"D:\python project\guangshan\output_canvas.png"))
    print("合成画布已保存为 output_canvas.png")
    visualize(x_cells, y_cells, d, k, p, N, poly_map)