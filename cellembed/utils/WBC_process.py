import os
from PIL import Image

def invert_black_white_pixels(input_folder, output_folder):
    """
    读取文件夹中的图像，调换黑白像素并保存到输出文件夹
    :param input_folder: 输入图像文件夹路径
    :param output_folder: 输出处理后图像的文件夹路径
    """
    # 创建输出文件夹（如果不存在）
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 支持的图像格式（可根据需要扩展）
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')

    # 遍历输入文件夹中的文件
    for filename in os.listdir(input_folder):
        # 跳过非图像文件
        if not filename.lower().endswith(supported_formats):
            continue

        # 拼接完整的文件路径
        file_path = os.path.join(input_folder, filename)

        try:
            # 打开图像
            with Image.open(file_path) as img:
                # 转换为灰度图（如果是彩色图，先转灰度再处理）
                gray_img = img.convert('L')
                # 像素取反：255 - 原灰度值（黑白调换）
                inverted_img = Image.eval(gray_img, lambda x: 255 - x)

                # 拼接输出文件路径
                output_path = os.path.join(output_folder, filename)
                # 保存处理后的图像（保留原格式）
                inverted_img.save(output_path)
                print(f"处理完成：{filename} → 保存至 {output_path}")

        except Exception as e:
            print(f"处理文件 {filename} 时出错：{str(e)}")

if __name__ == "__main__":
    # *************************
    # 请修改以下两个路径为实际路径
    # *************************
    input_folder_path = r"D:/Datasets_BCCD_Whiteblood/WBCsMask"  # 输入图像文件夹
    output_folder_path = r"D:/Datasets_BCCD_Whiteblood/WBCsMask0"  # 输出文件夹（自动创建）

    # 调用函数处理图像
    invert_black_white_pixels(input_folder_path, output_folder_path)