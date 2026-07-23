import torch
import numpy as np
from PIL import Image
import os
import math
import cv2
import re


# ============================================================
# 1. 文件自然排序
# ============================================================

def natural_sort_key(filename):
    """
    自然排序：
    1.png, 2.png, 10.png
    而不是：
    1.png, 10.png, 2.png
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", filename)
    ]


# ============================================================
# 2. 核心算法：1x5 物理逆滤波消串扰
# ============================================================

def apply_manual_crosstalk_reduction(
    img_bgr,
    a1,
    a2,
    av,
    c_gain,
    protect_ratio=0.75
):
    """
    1x5 物理逆滤波算法：
    通过减去周围子像素的泄漏分量来恢复中心像素清晰度。
    适合柱栅合成后做离焦消串扰处理。
    """

    # --------------------------------------------------------
    # 1. BGR -> RGB，并归一化到 [0, 1]
    # --------------------------------------------------------
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # sRGB -> 线性能量空间
    img_lin = np.power(img_rgb, 2.2)

    # --------------------------------------------------------
    # 2. 动态对比度与去雾
    # --------------------------------------------------------
    v_min = np.min(img_lin)
    v_max = np.max(img_lin)

    img_lin = (img_lin - (v_min + 0.015)) / (v_max - v_min + 1e-6)
    img_lin = np.clip(img_lin, 0, 1)

    # --------------------------------------------------------
    # 3. 展平成子像素序列
    # --------------------------------------------------------
    h, w, _ = img_lin.shape

    subpix = img_lin.reshape(h, w * 3)

    l1_sub = np.zeros_like(subpix)
    r1_sub = np.zeros_like(subpix)
    l2_sub = np.zeros_like(subpix)
    r2_sub = np.zeros_like(subpix)

    l1_sub[:, 1:] = subpix[:, :-1]
    r1_sub[:, :-1] = subpix[:, 1:]
    l2_sub[:, 2:] = subpix[:, :-2]
    r2_sub[:, :-2] = subpix[:, 2:]

    # RGB 来源通道亮度权重
    base_weights = np.tile(
        np.array([0.59, 0.30, 0.11], dtype=np.float32),
        w
    )[None, :]

    l1_wmap = np.zeros_like(subpix)
    r1_wmap = np.zeros_like(subpix)
    l2_wmap = np.zeros_like(subpix)
    r2_wmap = np.zeros_like(subpix)

    l1_wmap[:, 1:] = base_weights[:, :-1]
    r1_wmap[:, :-1] = base_weights[:, 1:]
    l2_wmap[:, 2:] = base_weights[:, :-2]
    r2_wmap[:, :-2] = base_weights[:, 2:]

    l1_sub_w = l1_sub * l1_wmap
    r1_sub_w = r1_sub * r1_wmap
    l2_sub_w = l2_sub * l2_wmap
    r2_sub_w = r2_sub * r2_wmap

    l1_w = l1_sub_w.reshape(h, w, 3)
    r1_w = r1_sub_w.reshape(h, w, 3)
    l2_w = l2_sub_w.reshape(h, w, 3)
    r2_w = r2_sub_w.reshape(h, w, 3)

    # --------------------------------------------------------
    # 4. 泄漏估计与补偿
    # --------------------------------------------------------
    leak_coeff_sub = a1 * (l1_wmap + r1_wmap) + a2 * (l2_wmap + r2_wmap)

    denom = np.clip(
        (1.0 - leak_coeff_sub).reshape(h, w, 3),
        0.1,
        None
    )

    total_leak = a1 * (l1_w + r1_w) + a2 * (l2_w + r2_w)

    clamped_leak = np.minimum(
        total_leak,
        img_lin * protect_ratio
    )

    img_h = (img_lin - clamped_leak) / denom

    # --------------------------------------------------------
    # 5. 垂直方向串扰补偿
    # --------------------------------------------------------
    if av > 0:
        up = np.zeros_like(img_h)
        dn = np.zeros_like(img_h)

        up[1:, :, :] = img_h[:-1, :, :]
        dn[:-1, :, :] = img_h[1:, :, :]

        img_h = (img_h - av * (up + dn)) / max(1 - 2 * av, 0.5)

    # --------------------------------------------------------
    # 6. 整体增益
    # --------------------------------------------------------
    img_h = img_h * c_gain

    # --------------------------------------------------------
    # 7. 高亮软压缩
    # --------------------------------------------------------
    img_h = np.where(
        img_h > 0.8,
        0.8 + (img_h - 0.8) * 0.2,
        img_h
    )

    img_h = np.clip(img_h, 0, 1)

    # --------------------------------------------------------
    # 8. 线性空间 -> sRGB
    # --------------------------------------------------------
    img_res = np.power(img_h, 1.0 / 2.2)

    res_u8 = np.clip(
        img_res * 255.0,
        0,
        255
    ).astype(np.uint8)

    # --------------------------------------------------------
    # 9. Unsharp Mask 锐化
    # --------------------------------------------------------
    blur = cv2.GaussianBlur(res_u8, (0, 0), 1.1)

    final = cv2.addWeighted(
        res_u8,
        1.3,
        blur,
        -0.3,
        0
    )

    # RGB -> BGR
    return cv2.cvtColor(final, cv2.COLOR_RGB2BGR)


# ============================================================
# 3. 柱栅合成 + 消串扰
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
    enable_crosstalk_reduction=True,

    # 消串扰参数
    a1=0.24,
    a2=0.08,
    av=0.04,
    gain=0.7,
    protect=0.8
):
    """
    自动读取指定文件夹中的多张图片，
    根据柱栅公式计算索引，
    从对应视点图片的同位置读取像素值生成输出图片。

    合成完成后，可选择启用 1x5 物理逆滤波消串扰。

    参数说明：
        input_folder: 输入视点图文件夹
        k: 柱栅倾斜参数
        P: 单个柱栅节距覆盖的像素数
        offset: 偏移量
        reverse: 是否倒序读取视点图
        output_path: 输出图片路径
        device: "cuda" 或 "cpu"

        enable_crosstalk_reduction:
            True  启用消串扰
            False 不启用消串扰

        a1: 一阶邻居补偿系数
        a2: 二阶邻居补偿系数
        av: 垂直方向补偿系数
        gain: 整体增益
        protect: 保护比例，防止过度补偿
    """

    device = torch.device(device)

    # --------------------------------------------------------
    # 1. 获取图片列表，并自然排序
    # --------------------------------------------------------
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"输入文件夹不存在: {input_folder}")

    img_files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    ]

    img_files = sorted(img_files, key=natural_sort_key)

    if reverse:
        img_files = img_files[::-1]

    n_imgs = len(img_files)

    if n_imgs == 0:
        raise ValueError("输入文件夹中没有图片")

    print("读取图片顺序：")
    for i, fname in enumerate(img_files):
        print(f"view {i}: {fname}")

    n = n_imgs

    # --------------------------------------------------------
    # 2. 打开第一张图片获取尺寸
    # --------------------------------------------------------
    first_img = Image.open(
        os.path.join(input_folder, img_files[0])
    ).convert("RGB")

    width, height = first_img.size

    print(f"\n读取到 {n_imgs} 张视点图")
    print(f"图像尺寸: {width} x {height}")
    print(f"k = {k}")
    print(f"P = {P}")
    print(f"offset = {offset}")
    print(f"reverse = {reverse}")

    # --------------------------------------------------------
    # 3. 将所有图片读入 PyTorch 张量
    # --------------------------------------------------------
    img_stack = torch.zeros(
        (n_imgs, 3, height, width),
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

        img_tensor = torch.from_numpy(
            np.array(img)
        ).permute(2, 0, 1).to(device)

        img_stack[i] = img_tensor

    # --------------------------------------------------------
    # 4. 创建坐标网格
    # --------------------------------------------------------
    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij"
    )

    # RGB 三个子像素偏移
    channels = torch.tensor(
        [0 / 3, 1 / 3, 2 / 3],
        device=device,
        dtype=torch.float32
    ).reshape(1, 1, 3)

    # --------------------------------------------------------
    # 5. 计算柱栅索引
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 6. 根据索引合成输出图像
    # --------------------------------------------------------
    output_tensor = torch.zeros(
        (3, height, width),
        dtype=torch.uint8,
        device=device
    )

    for c in range(3):
        channel_idx = idx[:, :, c]

        output_tensor[c] = img_stack[
            channel_idx,
            c,
            y_coords,
            x_coords
        ]

    # --------------------------------------------------------
    # 7. 转为 RGB numpy
    # --------------------------------------------------------
    output_rgb = output_tensor.permute(1, 2, 0).cpu().numpy()

    # --------------------------------------------------------
    # 8. 应用物理消串扰
    # --------------------------------------------------------
    if enable_crosstalk_reduction:
        print("\n正在应用 1x5 物理逆滤波消串扰...")

        # RGB -> BGR，送入 OpenCV 消串扰函数
        output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

        final_bgr = apply_manual_crosstalk_reduction(
            output_bgr,
            a1=a1,
            a2=a2,
            av=av,
            c_gain=gain,
            protect_ratio=protect
        )

        # BGR -> RGB，用于 PIL 保存
        final_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)

        print("消串扰完成")

    else:
        final_rgb = output_rgb

    # --------------------------------------------------------
    # 9. 保存图片
    # --------------------------------------------------------
    if output_path:
        output_dir = os.path.dirname(output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        output_img = Image.fromarray(final_rgb, mode="RGB")
        output_img.save(output_path)

        print(f"\n图片已保存到 {output_path}")

    # 返回最终结果张量，形状仍然是 (3, H, W)
    final_tensor = torch.from_numpy(
        final_rgb
    ).permute(2, 0, 1).to(device)

    return final_tensor


# ============================================================
# 4. 批量处理文件夹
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

    enable_crosstalk_reduction=True,

    a1=0.24,
    a2=0.08,
    av=0.04,
    gain=0.7,
    protect=0.8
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

                enable_crosstalk_reduction=enable_crosstalk_reduction,

                a1=a1,
                a2=a2,
                av=av,
                gain=gain,
                protect=protect
            )

            print(f"成功处理文件夹 {folder_name}")

        except Exception as e:
            print(f"处理文件夹 {folder_name} 时出错: {e}")


# ============================================================
# 5. 主程序：单个文件夹处理
# ============================================================

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # --------------------------------------------------------
    # 输入和输出路径
    # --------------------------------------------------------
    input_folder = r"D:\python project\guangshan\0003"
    output_path = r"D:\python project\guangshan\output\result3.png"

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
    enable_crosstalk_reduction = True

    # 一阶邻居补偿系数
    a1 = 0.24

    # 二阶邻居补偿系数
    a2 = 0.08

    # 垂直方向补偿系数
    av = 0.04

    # 整体增益
    gain = 0.7

    # 保护比例
    protect = 0.8

    # --------------------------------------------------------
    # 执行单个文件夹处理
    # --------------------------------------------------------
    generate_image_from_folder_auto_n(
        input_folder=input_folder,
        k=k,
        P=P,
        offset=offset,

        # 这里保持你第二段代码里的倒序读取
        reverse=True,

        output_path=output_path,
        device=device,

        enable_crosstalk_reduction=enable_crosstalk_reduction,

        a1=a1,
        a2=a2,
        av=av,
        gain=gain,
        protect=protect
    )
