import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import math


def gaussian_kernel_1d(radius=1, sigma=0.6, device='cpu'):
    """
    生成一维高斯核，用于空间低通滤波。
    """
    x = torch.arange(-radius, radius + 1, device=device).float()
    kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel


def spatial_prefilter(img_stack, sigma=0.4):
    """
    空间轻微低通滤波。
    作用：减少细节破碎、摩尔纹、彩边、高频闪烁。

    img_stack: (N, 3, H, W), uint8
    sigma: 建议 0.3 ~ 0.6
    """
    if sigma <= 0:
        return img_stack

    device = img_stack.device
    x = img_stack.float() / 255.0

    radius = max(1, int(3 * sigma))

    # 如果图像太小，reflect padding 可能报错，这里做保护
    _, _, H, W = x.shape
    radius = min(radius, H - 1, W - 1)
    if radius < 1:
        return img_stack

    kernel_1d = gaussian_kernel_1d(radius=radius, sigma=sigma, device=device)

    # 横向高斯卷积
    kernel_x = kernel_1d.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode='reflect')
    x = F.conv2d(x, kernel_x, groups=3)

    # 纵向高斯卷积
    kernel_y = kernel_1d.view(1, 1, -1, 1).repeat(3, 1, 1, 1)
    x = F.pad(x, (0, 0, radius, radius), mode='reflect')
    x = F.conv2d(x, kernel_y, groups=3)

    return (x * 255.0).clamp(0, 255).byte()


def angular_prefilter(img_stack, strength=0.12):
    """
    视点方向抗锯齿。
    作用：减小相邻视点突变，让 24 视点这种高视点数更稳定。

    img_stack: (N, 3, H, W), uint8
    strength: 建议 0.08 ~ 0.18

    公式：
    V'_i = strength * V_{i-1}
         + (1 - 2 * strength) * V_i
         + strength * V_{i+1}
    """
    if strength <= 0:
        return img_stack

    if strength >= 0.5:
        raise ValueError("angular strength 必须小于 0.5，否则中心视点权重会变成负数")

    x = img_stack.float()
    N = x.shape[0]

    if N <= 1:
        return img_stack

    out = torch.empty_like(x)

    for i in range(N):
        left_i = max(i - 1, 0)
        right_i = min(i + 1, N - 1)

        out[i] = (
            strength * x[left_i] +
            (1.0 - 2.0 * strength) * x[i] +
            strength * x[right_i]
        )

    return out.clamp(0, 255).byte()


def generate_image_from_folder_auto_n(
    input_folder,
    k,
    P,
    offset,
    reverse=False,
    output_path=None,
    device='cpu',
    spatial_sigma=0.4,
    angular_strength=0.12,
    use_prefilter=True
):
    """
    自动读取指定文件夹中的多张 PNG 图片，
    根据柱栅公式计算索引，从对应视点图读取像素值生成合成图。

    版本 C：
    1. 空间轻微低通 spatial_prefilter
    2. 视点方向抗锯齿 angular_prefilter
    3. 使用 floor 代替 round，使视点区域更均匀

    参数：
    input_folder: 输入视点图文件夹
    k: 柱栅斜率
    P: 柱栅节距覆盖的像素个数
    offset: 柱栅水平相位偏移
    reverse: 是否倒序读取视点图
    spatial_sigma: 空间低通强度，建议 0.3 ~ 0.6
    angular_strength: 视点方向平滑强度，建议 0.08 ~ 0.18
    use_prefilter: 是否启用版本 C 预滤波
    """

    # 获取 PNG 图片列表，并按文件名排序
    img_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith('.png')])

    if reverse:
        img_files = img_files[::-1]

    n_imgs = len(img_files)

    if n_imgs == 0:
        raise ValueError("输入文件夹中没有 PNG 图片")

    n = n_imgs

    # 打开第一张图片获取尺寸
    first_img = Image.open(os.path.join(input_folder, img_files[0])).convert('RGB')
    width, height = first_img.size

    print(f"读取到 {n_imgs} 张视点图")
    print(f"图像尺寸: {width} x {height}")
    print(f"柱栅周期 P: {P:.6f} 像素")
    print(f"每视点周期宽度 P/N: {P / n:.6f} 像素")

    # 读取所有视点图，形状为 (N, 3, H, W)
    img_stack = torch.zeros((n_imgs, 3, height, width), dtype=torch.uint8, device=device)

    for i, fname in enumerate(img_files):
        img_path = os.path.join(input_folder, fname)
        img = Image.open(img_path).convert('RGB')

        if img.size != (width, height):
            raise ValueError(f"图片尺寸不一致: {fname}, 尺寸为 {img.size}, 应为 {(width, height)}")

        img_np = np.array(img)
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous().to(device)
        img_stack[i] = img_tensor

    # =========================
    # 版本 C 预滤波核心部分
    # =========================
    if use_prefilter:
        print(f"启用空间低通: sigma = {spatial_sigma}")
        img_stack = spatial_prefilter(img_stack, sigma=spatial_sigma)

        print(f"启用视点方向抗锯齿: strength = {angular_strength}")
        img_stack = angular_prefilter(img_stack, strength=angular_strength)
    else:
        print("未启用预滤波")

    # 创建坐标网格
    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing='ij'
    )

    # RGB 子像素偏移
    channels = torch.tensor(
        [0.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0],
        device=device
    ).reshape(1, 1, 3)

    # 计算柱栅相位
    D = (x_coords[:, :, None] + channels) - y_coords[:, :, None] / k - offset

    phase = torch.remainder(D, P)

    # 用 floor 而不是 round，让每个视点分布更均匀
    idx = torch.floor(n * phase / P).long()

    # 防止越界
    idx = torch.clamp(idx, 0, n_imgs - 1)

    # 输出图像张量
    output_tensor = torch.zeros((3, height, width), dtype=torch.uint8, device=device)

    for c in range(3):
        channel_idx = idx[:, :, c]
        output_tensor[c] = img_stack[channel_idx, c, y_coords, x_coords]

    # 保存输出
    if output_path:
        output_array = output_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        output_img = Image.fromarray(output_array)
        output_img.save(output_path)
        print(f"图片已保存到: {output_path}")

    return output_tensor


def batch_process_folders_auto_n(
    base_input_dir,
    base_output_dir,
    k,
    P,
    offset,
    reverse=True,
    start_index=1,
    end_index=2,
    device='cpu',
    spatial_sigma=0.4,
    angular_strength=0.12,
    use_prefilter=True
):
    """
    批量处理多个文件夹。
    每个文件夹内自动读取所有 PNG 作为多视点图。
    """

    os.makedirs(base_output_dir, exist_ok=True)

    for i in range(start_index, end_index + 1):
        folder_name = f"{i:04d}"
        input_folder = os.path.join(base_input_dir, folder_name)
        output_file = os.path.join(base_output_dir, f"{folder_name}.png")

        print(f"\n📁 Processing folder {folder_name}...")

        if not os.path.exists(input_folder):
            print(f"⚠ 文件夹不存在，跳过: {input_folder}")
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
                spatial_sigma=spatial_sigma,
                angular_strength=angular_strength,
                use_prefilter=use_prefilter
            )
            print(f"✔ 成功处理文件夹 {folder_name}")

        except Exception as e:
            print(f"⚠ 处理文件夹 {folder_name} 时出错: {e}")


if __name__ == "__main__":
    # 选择设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 输入输出路径
    base_input = r"D:\python project\guangshan"
    base_output = r"D:\python project\guangshan\output"

    # 起始和结束文件夹编号
    start_index = 7
    end_index = 7

    # 柱栅参数
    k = 7.18          # 柱栅斜率
    offset = 0        # 柱栅水平偏移值

    x = 1             # 单个像素宽度，按像素单位时为 1
    d = 13.081        # 光栅节距

    # 修正倾斜后的柱栅周期，单位：像素
    P = d / (x * math.cos(math.atan(1 / k)))

    # 你的原始 offset 写法
    loffset = 3 * P - offset * 3

    print(f"单个柱栅节距覆盖 {P:.6f} 个像素")

    # =========================
    # 版本 C 推荐参数
    # =========================
    spatial_sigma = 0.4       # 空间低通强度，建议 0.3 ~ 0.6
    angular_strength = 0.12   # 视点方向抗锯齿强度，建议 0.08 ~ 0.18

    batch_process_folders_auto_n(
        base_input_dir=base_input,
        base_output_dir=base_output,
        k=k,
        P=P,
        offset=loffset,
        reverse=True,
        start_index=start_index,
        end_index=end_index,
        device=device,
        spatial_sigma=spatial_sigma,
        angular_strength=angular_strength,
        use_prefilter=True
    )
