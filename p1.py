import torch
import numpy as np
from PIL import Image
import os
import math

import torch
import numpy as np
from PIL import Image
import os
import math

def generate_image_from_folder_auto_n(
    input_folder, k, P, offset,
    reverse=False,
    output_path=None,
    device='cpu',
    slope_sign=-1,          # -1 或 +1
    subpixel_order='RGB'    # 'RGB' 或 'BGR'
):
    img_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.png')])
    if reverse:
        img_files = img_files[::-1]

    n_imgs = len(img_files)
    if n_imgs == 0:
        raise ValueError("输入文件夹中没有PNG图片")

    first_img = Image.open(os.path.join(input_folder, img_files[0])).convert('RGB')
    width, height = first_img.size

    img_stack = torch.zeros((n_imgs, 3, height, width), dtype=torch.uint8, device=device)
    for i, fname in enumerate(img_files):
        img = Image.open(os.path.join(input_folder, fname)).convert('RGB')
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).to(device)
        img_stack[i] = img_tensor

    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing='ij'
    )

    # 子像素中心位置
    if subpixel_order == 'RGB':
        channels = torch.tensor([1/6, 3/6, 5/6], device=device, dtype=torch.float32).reshape(1, 1, 3)
    else:  # BGR
        channels = torch.tensor([5/6, 3/6, 1/6], device=device, dtype=torch.float32).reshape(1, 1, 3)

    D = (x_coords[:, :, None] + channels) + slope_sign * (y_coords[:, :, None] / k) - offset

    # 均匀分箱，不能用 round
    phase = torch.remainder(D, P) / P   # [0,1)
    idx = torch.floor(phase * n_imgs).long()
    idx = torch.clamp(idx, 0, n_imgs - 1)

    output_tensor = torch.zeros((3, height, width), dtype=torch.uint8, device=device)
    for c in range(3):
        channel_idx = idx[:, :, c]
        output_tensor[c] = img_stack[channel_idx, c, y_coords.long(), x_coords.long()]

    if output_path:
        output_array = output_tensor.permute(1, 2, 0).cpu().numpy()
        Image.fromarray(output_array, mode='RGB').save(output_path)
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




if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    input_folder =  r"D:\python project\guangshan\input_views"
    output_path  = r"D:\python project\guangshan\screen.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    offset = 0.0
    k = 3
    x = 0.0807
    d = 0.50725
    P = d/(x*math.cos(math.atan(1/k)))
    print(f"单个柱栅节距覆盖{P}个像素")

    generate_image_from_folder_auto_n(
        input_folder=input_folder,
        k=k,
        P=P,
        offset=offset,
        reverse=False,
        output_path=output_path,
        device=device
    )
