from PIL import Image, ImageDraw, ImageFont
import os

# 总画布分辨率
WIDTH = 3840
HEIGHT = 2160

# 横向分成 12 个区域
PARTS = 24
PART_WIDTH = WIDTH // PARTS

# 输出文件夹
OUTPUT_DIR = "0008"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 字体大小
FONT_SIZE = 180

# 字体路径，可以根据你的电脑系统自动选择
font_paths = [
    "C:/Windows/Fonts/arialbd.ttf",                          # Windows
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",      # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"    # Linux
]

font = None
for path in font_paths:
    if os.path.exists(path):
        font = ImageFont.truetype(path, FONT_SIZE)
        break

if font is None:
    font = ImageFont.load_default()

for i in range(1, PARTS + 1):
    # 创建黑色背景
    img = Image.new("RGB", (WIDTH, HEIGHT), "black")
    draw = ImageDraw.Draw(img)

    # 当前数字对应的区域
    x_start = (i - 1) * PART_WIDTH
    x_end = i * PART_WIDTH

    # 把该区域填充为白色
    draw.rectangle(
        [x_start, 0, x_end, HEIGHT],
        fill="white"
    )

    # 显示的数字
    text = str(i)

    # 获取文字大小
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # 数字放在白色区域中间
    x = x_start + (PART_WIDTH - text_width) // 2
    y = (HEIGHT - text_height) // 2

    # 因为区域是白色，所以数字用黑色显示
    draw.text((x, y), text, fill="black", font=font)

    # 保存图片
    filename = os.path.join(OUTPUT_DIR, f"{i:2d}.png")
    img.save(filename)

print("完成！已生成 12 张 3840x2160 图片。")
