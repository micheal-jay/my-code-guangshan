from PIL import Image
import os

# ====================== 你的文件夹路径（已经帮你填好） ======================
IMAGE_FOLDER = r"D:\python project\guangshan\Point"


# ==========================================================================

def batch_vertical_flip(input_folder):
    """
    批量垂直翻转文件夹内所有图片
    """
    # 支持的图片格式
    img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')

    # 遍历文件夹
    for filename in os.listdir(input_folder):
        # 获取文件完整路径
        file_path = os.path.join(input_folder, filename)

        # 只处理图片文件
        if filename.lower().endswith(img_extensions) and os.path.isfile(file_path):
            try:
                # 打开图片
                img = Image.open(file_path)

                # 垂直翻转（上下颠倒）
                flipped_img = img.transpose(Image.FLIP_TOP_BOTTOM)

                # 生成新文件名（例如：test.jpg → test_vertical.jpg）
                name, ext = os.path.splitext(filename)
                new_filename = f"{name}{ext}"
                new_path = os.path.join(input_folder, new_filename)

                # 保存
                flipped_img.save(new_path)
                print(f"✅ 已处理：{filename} → {new_filename}")

            except Exception as e:
                print(f"❌ 处理失败 {filename}：{str(e)}")


# 开始批量处理
if __name__ == "__main__":
    print("开始批量垂直翻转图片...\n")
    batch_vertical_flip(IMAGE_FOLDER)
    print("\n🎉 全部处理完成！")