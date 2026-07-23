import torch
import numpy as np
from PIL import Image
import os
import math

def generate_image_from_folder_auto_n(input_folder, k, P, offset,reverse=False, output_path=None, device='cpu'):
    """
    自动读取指定文件夹中的多张PNG图片（命名为0001.png, 0002.png, ...），
    根据公式计算索引，从对应图片的同位置读取像素值生成输出图片。
    自动将图片数量作为 n。
    支持 reverse=True 时倒序读取图片。
    支持在CUDA或CPU上运行。
    """
    # 获取图片列表，并按数字排序
    img_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.png')])
    if reverse:
        img_files = img_files[::-1]  # 倒序

    n_imgs = len(img_files)
    if n_imgs == 0:
        raise ValueError("输入文件夹中没有PNG图片")

    n = n_imgs  # 自动设置 n 为图片数量

    # 打开第一张图片获取大小
    first_img = Image.open(os.path.join(input_folder, img_files[0])).convert('RGB')
    width, height = first_img.size

    # 将所有图片读入 PyTorch 张量，形状 (n_imgs, 3, H, W)
    img_stack = torch.zeros((n_imgs, 3, height, width), dtype=torch.uint8, device=device)
    for i, fname in enumerate(img_files):
        img = Image.open(os.path.join(input_folder, fname)).convert('RGB')
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).to(device)  # (H, W, 3) -> (3, H, W)
        img_stack[i] = img_tensor

    # 创建坐标网格 (H, W)
    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing='ij'
    )

    # 通道偏移量 (1,1,3)
    channels = torch.tensor([0 / 3, 1 / 3, 2 / 3], device=device).reshape(1, 1, 3)

    # 计算索引 D
    D = (x_coords[:, :, None] + channels) - y_coords[:, :, None] / k - offset
    idx = torch.round((n * (torch.remainder(D, P))) / P).long()

    # 限制索引在 0 ~ n_imgs-1
    idx = torch.clamp(idx, 0, n_imgs - 1)

    # 使用索引从 img_stack 取值
    # 注意：img_stack 的形状是 (n_imgs, 3, H, W)
    # 我们需要为每个位置 (y, x, channel) 选择正确的图像索引
    output_tensor = torch.zeros((3, height, width), dtype=torch.uint8, device=device)

    for c in range(3):
        # 为每个通道选择正确的图像索引
        channel_idx = idx[:, :, c]
        # 使用高级索引获取值
        output_tensor[c] = img_stack[channel_idx, c, y_coords, x_coords]

    # 转换为 numpy 数组并保存
    if output_path:
        # 将张量移回CPU并转换为numpy数组
        if device != 'cpu':
            output_array = output_tensor.permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
        else:
            output_array = output_tensor.permute(1, 2, 0).numpy()  # (H, W, 3)

        output_img = Image.fromarray(output_array, mode='RGB')
        output_img.save(output_path)
        print(f"图片已保存到 {output_path}")

    return output_tensor


def batch_process_folders_auto_n(base_input_dir, base_output_dir, k, P, offset , reverse=True, start_index=1, end_index=2,
                                 device='cpu'):

    os.makedirs(base_output_dir, exist_ok=True)

    for i in range(start_index, end_index + 1):
        folder_name = f"{i:04d}"  # 格式化为4位数字，如0001, 0002, ..., 0060
        input_folder = os.path.join(base_input_dir, folder_name)
        output_file = os.path.join(base_output_dir, f"{folder_name}.png")

        print(f"\n📁 Processing folder {folder_name}...")

        # 检查输入文件夹是否存在
        if not os.path.exists(input_folder):
            print(f"⚠ 文件夹 {input_folder} 不存在，跳过")
            continue

        try:
            # 调用原始函数处理单个文件夹
            generate_image_from_folder_auto_n(
                input_folder=input_folder,
                k=k,
                P=P,
                offset=offset,
                reverse=reverse,
                output_path=output_file,
                device=device
            )
            print(f"✔ 成功处理文件夹 {folder_name}")
        except Exception as e:
            print(f"⚠ 处理文件夹 {folder_name} 时出错: {e}")


# 示例调用 - 单个文件夹处理
if __name__ == "__main__":
    # 选择设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    # 批量处理从0001到0060的文件夹
    base_input = r"D:\python project\guangshan"
    base_output = r"D:\python project\guangshan\output"
    start_index=7 #起始
    end_index=7#结束
    k =  7.18  # 柱栅斜率
    offset = 0 #柱栅水平偏移值
    x = 1 #单个像素宽度
    d = 13.081 #光栅节距
    P = d/(x*math.cos(math.atan(1/k)))  # 柱栅节距覆盖像素个数
    loffset = 3*P - offset*3
    print(f"单个柱栅节距覆盖{P}个像素")
    batch_process_folders_auto_n(
        base_input_dir=base_input,
        base_output_dir=base_output,
        k=k,
        P=P,
        offset=loffset,
        reverse=True,#倒序读取图片
        start_index=start_index,
        end_index=end_index,
        device=device
    )