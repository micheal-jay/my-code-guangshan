from PIL import Image

# 创建一张 280x120 的黑色图像（RGB模式）
width, height = 3840, 2160
black_color = (0, 0, 0)

image = Image.new("RGB", (width, height), black_color)

# 保存图像
image.save("2.png")

print("图像已生成：black_image.png")
