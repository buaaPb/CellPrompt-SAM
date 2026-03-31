import os
import cv2
import numpy as np
from pathlib import Path


def resize_images_to_512(parent_dir, output_parent_dir, target_size=(512, 512)):
    """
    读取父文件夹下的两个子文件夹中的所有图片，统一调整为512×512尺寸
    :param parent_dir: 父文件夹路径（包含两个子文件夹）
    :param output_parent_dir: 输出父文件夹路径（会自动创建与子文件夹同名的目录）
    :param target_size: 目标尺寸，默认(512, 512)
    """
    # 获取父文件夹下的所有子文件夹
    subdirs = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

    # 确保父文件夹下只有两个子文件夹（按需求处理）
    if len(subdirs) != 2:
        print(f"警告：父文件夹下需包含且仅包含2个子文件夹，当前找到{len(subdirs)}个")
        return

    print(f"找到两个子文件夹：{subdirs[0]}、{subdirs[1]}")

    # 遍历两个子文件夹
    for subdir in subdirs:
        subdir_path = os.path.join(parent_dir, subdir)
        # 创建对应的输出子文件夹
        output_subdir = os.path.join(output_parent_dir, subdir)
        Path(output_subdir).mkdir(parents=True, exist_ok=True)

        # 获取子文件夹下的所有图片文件
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        image_files = [f for f in os.listdir(subdir_path) if f.lower().endswith(image_extensions)]

        if not image_files:
            print(f"子文件夹 {subdir} 中未找到图片文件，跳过")
            continue

        # 处理每张图片
        for img_file in image_files:
            img_path = os.path.join(subdir_path, img_file)
            # 读取图片（保留原始通道）
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"警告：无法读取图片 {img_file}，跳过")
                continue

            # 调整尺寸（使用INTER_AREA插值，平衡缩放质量）
            resized_img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

            # 保存调整后的图片（保持原文件名）
            output_img_path = os.path.join(output_subdir, img_file)
            cv2.imwrite(output_img_path, resized_img)

            # 打印进度
            print(f"已处理：{subdir}/{img_file} → 尺寸：{resized_img.shape[:2]}")

    print(f"\n所有图片已调整为{target_size[0]}×{target_size[1]}，保存至：{output_parent_dir}")


# --------------------------
# 使用示例
# --------------------------
if __name__ == "__main__":
    # 父文件夹路径（包含两个子文件夹，例如：images和masks）
    parent_directory = r"D:\CellEmbed-SAM-main\raw_datasets\Nucleus_Segmentation\DSB"  # 替换为你的父文件夹路径
    # 输出父文件夹路径（会自动创建）
    output_directory = r"D:\CellEmbed-SAM-main\raw_datasets\Nucleus_Segmentation\DSB\DSB2018"  # 替换为你的输出路径

    # 调用函数，将所有图片调整为512×512
    resize_images_to_512(
        parent_dir=parent_directory,
        output_parent_dir=output_directory,
        target_size=(512, 512)  # 固定为512×512
    )