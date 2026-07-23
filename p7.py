import os
import re
import math
import torch
import numpy as np
from PIL import Image


# ============================================================
# 1. 文件自然排序
# ============================================================

def natural_sort_key(filename):
    """
    让文件按数字自然排序：
    1.png, 2.png, 10.png
    而不是：
    1.png, 10.png, 2.png
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", filename)
    ]


# ============================================================
# 2. 参数处理
# ============================================================

def _as_1d_param(value, n, device, dtype=torch.float32, name="param"):
    """
    将标量或长度为 n 的数组转成 torch 向量
    """
    if torch.is_tensor(value):
        t = value.to(device=device, dtype=dtype).flatten()
    else:
        t = torch.as_tensor(value, device=device, dtype=dtype).flatten()

    if t.numel() == 1:
        t = t.repeat(n)
    elif t.numel() != n:
        raise ValueError(f"{name} 必须是标量或长度为 {n} 的数组")

    return t


# ============================================================
# 3. 基础光强响应模型 g_i(theta)
# ============================================================

def generalized_gaussian_response(
    theta_samples,
    theta_centers,
    sigma_L,
    sigma_R,
    p_L,
    p_R
):
    """
    计算所有视点 j 在 theta_samples 上的响应 g_j(theta)

    g_j(theta) =
        exp(-((theta_j - theta) / sigma_j,L) ^ p_j,L), theta < theta_j
        exp(-((theta - theta_j) / sigma_j,R) ^ p_j,R), theta >= theta_j

    theta_samples: (S,)
    theta_centers: (N,)

    返回：
        responses: (S, N)
    """
    theta = theta_samples[:, None]
    centers = theta_centers[None, :]

    left_mask = theta < centers

    dist_left = torch.clamp(centers - theta, min=0.0)
    dist_right = torch.clamp(theta - centers, min=0.0)

    sigma_L = sigma_L[None, :]
    sigma_R = sigma_R[None, :]
    p_L = p_L[None, :]
    p_R = p_R[None, :]

    g_left = torch.exp(-torch.pow(dist_left / sigma_L, p_L))
    g_right = torch.exp(-torch.pow(dist_right / sigma_R, p_R))

    return torch.where(left_mask, g_left, g_right)


# ============================================================
# 4. 默认积分区间 Omega_i
# ============================================================

def default_omega_ranges(theta_centers):
    """
    根据相邻 theta_i 的中点自动生成 Omega_i
    """
    centers = theta_centers.detach().cpu().numpy()
    n = len(centers)

    if n == 1:
        return [(centers[0] - 0.5, centers[0] + 0.5)]

    ranges = []

    for i in range(n):
        if i == 0:
            left = centers[i] - (centers[i + 1] - centers[i]) / 2
            right = (centers[i] + centers[i + 1]) / 2
        elif i == n - 1:
            left = (centers[i - 1] + centers[i]) / 2
            right = centers[i] + (centers[i] - centers[i - 1]) / 2
        else:
            left = (centers[i - 1] + centers[i]) / 2
            right = (centers[i] + centers[i + 1]) / 2

        ranges.append((float(left), float(right)))

    return ranges


# ============================================================
# 5. 计算光强响应矩阵 H
# ============================================================

def compute_light_response_matrix(
    n_views,
    theta_centers=None,
    sigma_L=1.0,
    sigma_R=1.0,
    p_L=2.0,
    p_R=2.0,
    omega_ranges=None,
    samples_per_omega=256,
    p_weight=None,
    device="cpu",
    dtype=torch.float32
):
    """
    计算光强响应矩阵 H：

        H_ij = ∫ Omega_i P_i(theta) g_j(theta) dtheta
               ----------------------------------------
               ∫ Omega_i P_i(theta) g_i(theta) dtheta

    返回：
        H: (n_views, n_views)
    """
    device = torch.device(device)

    if theta_centers is None:
        theta_centers = torch.arange(n_views, device=device, dtype=dtype)
    else:
        theta_centers = _as_1d_param(
            theta_centers,
            n_views,
            device,
            dtype,
            "theta_centers"
        )

    sigma_L = _as_1d_param(sigma_L, n_views, device, dtype, "sigma_L")
    sigma_R = _as_1d_param(sigma_R, n_views, device, dtype, "sigma_R")
    p_L = _as_1d_param(p_L, n_views, device, dtype, "p_L")
    p_R = _as_1d_param(p_R, n_views, device, dtype, "p_R")

    if omega_ranges is None:
        omega_ranges = default_omega_ranges(theta_centers)

    if len(omega_ranges) != n_views:
        raise ValueError("omega_ranges 的长度必须等于 n_views")

    H = torch.zeros((n_views, n_views), device=device, dtype=dtype)
    eps = torch.tensor(1e-8, device=device, dtype=dtype)

    for i, (left, right) in enumerate(omega_ranges):
        theta_samples = torch.linspace(
            left,
            right,
            samples_per_omega,
            device=device,
            dtype=dtype
        )

        responses = generalized_gaussian_response(
            theta_samples,
            theta_centers,
            sigma_L,
            sigma_R,
            p_L,
            p_R
        )

        if p_weight is None:
            weights = torch.ones_like(theta_samples)
        else:
            w = p_weight(i, theta_samples)

            if torch.is_tensor(w):
                weights = w.to(device=device, dtype=dtype).flatten()
            else:
                weights = torch.as_tensor(w, device=device, dtype=dtype).flatten()

        weights = torch.clamp(weights, min=0.0)

        numerator = torch.mean(weights[:, None] * responses, dim=0)
        denominator = torch.mean(weights * responses[:, i]) + eps

        H[i, :] = numerator / denominator

    return H


# ============================================================
# 6. 构造正则矩阵 L
# ============================================================

def build_L_matrix(
    n_views,
    mode="second_difference",
    device="cpu",
    dtype=torch.float32
):
    """
    L 矩阵用于抑制预抵消后视图间的局部振荡。

    mode:
        "none"              不使用正则
        "identity"          抑制整体能量
        "first_difference"  抑制相邻视图跳变
        "second_difference" 抑制二阶振荡，推荐
    """
    device = torch.device(device)

    if mode is None or mode == "none":
        return torch.zeros((0, n_views), device=device, dtype=dtype)

    if mode == "identity":
        return torch.eye(n_views, device=device, dtype=dtype)

    if mode == "first_difference":
        if n_views < 2:
            return torch.zeros((0, n_views), device=device, dtype=dtype)

        L = torch.zeros((n_views - 1, n_views), device=device, dtype=dtype)

        for i in range(n_views - 1):
            L[i, i] = -1.0
            L[i, i + 1] = 1.0

        return L

    if mode == "second_difference":
        if n_views < 3:
            return build_L_matrix(
                n_views,
                mode="first_difference",
                device=device,
                dtype=dtype
            )

        L = torch.zeros((n_views - 2, n_views), device=device, dtype=dtype)

        for i in range(n_views - 2):
            L[i, i] = 1.0
            L[i, i + 1] = -2.0
            L[i, i + 2] = 1.0

        return L

    raise ValueError(f"未知 L mode: {mode}")


# ============================================================
# 7. 带约束预抵消求解 X*
# ============================================================

@torch.no_grad()
def precompensate_views_projected_gradient(
    D_views,
    H,
    lambda_reg=1e-3,
    L_mode="second_difference",
    x_max=1.0,
    n_iter=120,
    chunk_size=262144
):
    """
    求解：

        X* = argmin ||H X - D||^2 + lambda ||L X||^2
             0 <= X <= Xmax

    D_views:
        原始目标视图图像，形状 (N, 3, H, W)，数值范围 0~1

    H:
        光强响应矩阵，形状 (N, N)

    返回：
        X_views:
            预抵消后的视图图像，形状 (N, 3, H, W)，数值范围 0~x_max
    """
    device = D_views.device
    dtype = D_views.dtype

    n_views, c, h, w = D_views.shape

    H = H.to(device=device, dtype=dtype)

    L = build_L_matrix(
        n_views,
        mode=L_mode,
        device=device,
        dtype=dtype
    )

    A = H.T @ H

    if L.numel() > 0 and lambda_reg > 0:
        A = A + lambda_reg * (L.T @ L)

    HT = H.T

    eye = torch.eye(n_views, device=device, dtype=dtype)
    A_safe = A + 1e-6 * eye

    # 初始解：Tikhonov 闭式解
    init_matrix = torch.linalg.solve(A_safe, HT)

    # 投影梯度步长
    eig_max = torch.linalg.eigvalsh(A_safe).max()
    step = 0.95 / eig_max

    D_flat = D_views.reshape(n_views, -1)
    X_flat = torch.empty_like(D_flat)

    total = D_flat.shape[1]

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)

        D_chunk = D_flat[:, start:end]

        X = init_matrix @ D_chunk
        X = torch.clamp(X, 0.0, x_max)

        for _ in range(n_iter):
            grad = A @ X - HT @ D_chunk
            X = X - step * grad
            X = torch.clamp(X, 0.0, x_max)

        X_flat[:, start:end] = X

    X_views = X_flat.reshape(n_views, c, h, w)

    return X_views


# ============================================================
# 8. 读取文件夹图片
# ============================================================

def load_images_to_stack(input_folder, reverse=False, device="cpu"):
    """
    读取 input_folder 文件夹中的图片。

    返回：
        img_stack: (N, 3, H, W), uint8
        img_files: 文件名列表
    """
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"输入文件夹不存在: {input_folder}")

    img_files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    ]

    img_files = sorted(img_files, key=natural_sort_key)

    if reverse:
        img_files = img_files[::-1]

    if len(img_files) == 0:
        raise ValueError("输入文件夹中没有图片")

    print("读取图片顺序：")
    for i, fname in enumerate(img_files):
        print(f"  view {i}: {fname}")

    first_img = Image.open(os.path.join(input_folder, img_files[0])).convert("RGB")
    width, height = first_img.size

    img_stack = torch.zeros(
        (len(img_files), 3, height, width),
        dtype=torch.uint8,
        device=device
    )

    for i, fname in enumerate(img_files):
        img_path = os.path.join(input_folder, fname)
        img = Image.open(img_path).convert("RGB")

        if img.size != (width, height):
            raise ValueError(
                f"图片尺寸不一致: {fname}, "
                f"当前尺寸 {img.size}, 第一张尺寸 {(width, height)}"
            )

        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).to(device)
        img_stack[i] = img_tensor

    return img_stack, img_files


# ============================================================
# 9. 消串扰 + 柱栅合成
# ============================================================

def generate_image_from_folder_auto_n(
    input_folder,
    k,
    P,
    offset,
    reverse=False,
    output_path=None,
    device="cpu",

    # 是否启用消串扰
    enable_precompensation=True,

    # 光强响应矩阵 H 参数
    theta_centers=None,
    sigma_L=1.25,
    sigma_R=1.25,
    p_L=2.0,
    p_R=2.0,
    omega_ranges=None,
    samples_per_omega=256,

    # 预抵消求解参数
    lambda_reg=1e-3,
    L_mode="second_difference",
    x_max=1.0,
    n_iter=120,
    chunk_size=262144
):
    """
    自动读取指定文件夹中的多张图片，
    可先进行消串扰预抵消，
    再根据柱栅公式生成最终图片。

    enable_precompensation:
        True  启用消串扰预抵消
        False 关闭消串扰，直接柱栅合成
    """
    device = torch.device(device)

    # --------------------------------------------------------
    # 读取图片
    # --------------------------------------------------------
    img_stack_uint8, img_files = load_images_to_stack(
        input_folder=input_folder,
        reverse=reverse,
        device=device
    )

    n_imgs, _, height, width = img_stack_uint8.shape
    n = n_imgs

    print(f"\n读取到 {n_imgs} 张视图图")
    print(f"图像尺寸: {width} x {height}")

    # --------------------------------------------------------
    # 消串扰预抵消
    # --------------------------------------------------------
    if enable_precompensation:
        print("\n开始计算光强响应矩阵 H...")

        H_matrix = compute_light_response_matrix(
            n_views=n_imgs,
            theta_centers=theta_centers,
            sigma_L=sigma_L,
            sigma_R=sigma_R,
            p_L=p_L,
            p_R=p_R,
            omega_ranges=omega_ranges,
            samples_per_omega=samples_per_omega,
            device=device
        )

        print("H 矩阵：")
        print(H_matrix.detach().cpu().numpy())

        print("\n开始进行带约束预抵消 X* 求解...")

        D_views = img_stack_uint8.float() / 255.0

        X_views = precompensate_views_projected_gradient(
            D_views=D_views,
            H=H_matrix,
            lambda_reg=lambda_reg,
            L_mode=L_mode,
            x_max=x_max,
            n_iter=n_iter,
            chunk_size=chunk_size
        )

        img_stack = torch.clamp(
            torch.round(X_views * 255.0),
            0,
            255
        ).to(torch.uint8)

        print("消串扰预抵消完成")

    else:
        print("\n未启用消串扰，直接进行柱栅合成")
        img_stack = img_stack_uint8

    # --------------------------------------------------------
    # 柱栅合成
    # --------------------------------------------------------
    print("\n开始柱栅合成...")

    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij"
    )

    channels = torch.tensor(
        [0 / 3, 1 / 3, 2 / 3],
        device=device,
        dtype=torch.float32
    ).reshape(1, 1, 3)

    D = (
        x_coords[:, :, None].float()
        + channels
        - y_coords[:, :, None].float() / k
        - offset
    )

    idx = torch.round(
        n * torch.remainder(D, P) / P
    ).long()

    idx = torch.clamp(idx, 0, n_imgs - 1)

    output_tensor = torch.zeros(
        (3, height, width),
        dtype=torch.uint8,
        device=device
    )

    for c in range(3):
        channel_idx = idx[:, :, c]
        output_tensor[c] = img_stack[channel_idx, c, y_coords, x_coords]

    # --------------------------------------------------------
    # 保存图片
    # --------------------------------------------------------
    if output_path:
        output_dir = os.path.dirname(output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        output_array = output_tensor.permute(1, 2, 0).cpu().numpy()
        output_img = Image.fromarray(output_array, mode="RGB")
        output_img.save(output_path)

        print(f"\n图片已保存到 {output_path}")

    return output_tensor


# ============================================================
# 10. 批量处理文件夹
# ============================================================

def batch_process_folders_auto_n(
    base_input_dir,
    base_output_dir,
    k,
    P,
    offset,
    reverse=True,
    start_index=1,
    end_index=2,
    device="cpu",

    enable_precompensation=True,

    theta_centers=None,
    sigma_L=1.25,
    sigma_R=1.25,
    p_L=2.0,
    p_R=2.0,
    omega_ranges=None,
    samples_per_omega=256,

    lambda_reg=1e-3,
    L_mode="second_difference",
    x_max=1.0,
    n_iter=120,
    chunk_size=262144
):
    """
    批量处理 0001、0002、0003 这种子文件夹。
    """
    os.makedirs(base_output_dir, exist_ok=True)

    for i in range(start_index, end_index + 1):
        folder_name = f"{i:04d}"

        input_folder = os.path.join(base_input_dir, folder_name)
        output_file = os.path.join(base_output_dir, f"{folder_name}.png")

        print(f"\nProcessing folder {folder_name}...")

        if not os.path.exists(input_folder):
            print(f"文件夹 {input_folder} 不存在，跳过")
            continue

        try:
            generate_image_from_folder_auto_n(
                input_folder=input_folder,
                k=k,
                P=P,
                offset=offset,
                reverse=reverse,
                output_path=output_file,
                device=device,

                enable_precompensation=enable_precompensation,

                theta_centers=theta_centers,
                sigma_L=sigma_L,
                sigma_R=sigma_R,
                p_L=p_L,
                p_R=p_R,
                omega_ranges=omega_ranges,
                samples_per_omega=samples_per_omega,

                lambda_reg=lambda_reg,
                L_mode=L_mode,
                x_max=x_max,
                n_iter=n_iter,
                chunk_size=chunk_size
            )

            print(f"成功处理文件夹 {folder_name}")

        except Exception as e:
            print(f"处理文件夹 {folder_name} 时出错: {e}")


# ============================================================
# 11. 主程序：单个文件夹处理
# ============================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # --------------------------------------------------------
    # 输入和输出路径
    # --------------------------------------------------------
    input_folder = r"D:\python project\guangshan\0003"
    output_path = r"D:\python project\guangshan\output\result1.png"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # --------------------------------------------------------
    # 柱栅参数
    # --------------------------------------------------------
    k = -65 / 9
    offset = 3.7

    x = 1
    d = 6.16

    P = d / (x * math.cos(math.atan(1 / k)))

    print(f"单个柱栅节距覆盖 {P} 个像素")

    # --------------------------------------------------------
    # 消串扰参数
    # --------------------------------------------------------
    enable_precompensation = True

    # 如果没有实测角度，默认 theta_i = 0, 1, 2, ..., N-1
    theta_centers = None

    # 左右串扰宽度
    # 数值越大，表示认为串扰越强，预抵消越明显
    sigma_L = 1.25
    sigma_R = 1.25

    # 响应曲线指数
    # p = 2 类似高斯
    p_L = 2.0
    p_R = 2.0

    # 正则强度
    # 太小容易振荡，太大预抵消变弱
    lambda_reg = 1e-3

    generate_image_from_folder_auto_n(
        input_folder=input_folder,
        k=k,
        P=P,
        offset=offset,

        # 保留你第二段主程序里的 reverse=True
        reverse=True,

        output_path=output_path,
        device=device,

        enable_precompensation=enable_precompensation,

        theta_centers=theta_centers,
        sigma_L=sigma_L,
        sigma_R=sigma_R,
        p_L=p_L,
        p_R=p_R,
        omega_ranges=None,
        samples_per_omega=256,

        lambda_reg=lambda_reg,
        L_mode="second_difference",
        x_max=1.0,
        n_iter=120,

        # 显存不够时可以改小，比如 65536
        chunk_size=262144
    )
