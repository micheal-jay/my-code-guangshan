#复制图像

import os
import shutil

import os
import shutil

def copy_image_x_times(image_path, x, output_dir):
    if not os.path.isfile(image_path):
        print(f"Source file does not exist: {image_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    for i in range(1, x + 1):
        new_name = f"{i}{ext}"
        new_path = os.path.join(output_dir, new_name)

        try:
            # 避免把文件复制到自己
            if os.path.abspath(image_path) == os.path.abspath(new_path):
                print(f"Skipped: source and destination are the same -> {new_path}")
                continue

            shutil.copy2(image_path, new_path)
            print(f"Copied: {new_path}")

        except PermissionError as e:
            print(f"Permission error: {new_path}")
            print("The file may be open in another program.")
            print(e)

        except Exception as e:
            print(f"Failed to copy to {new_path}: {e}")



# ===== 直接修改这里即可使用 =====
# image_path = r"D:\python project\distortion\pre_distorted_result.png"   # 原图路径
image_path =r"D:\python project\guangshan\2.png"
x =12                             # 要复制的张数
output_dir = "0007"                     # 输出目录

copy_image_x_times(image_path, x, output_dir)
