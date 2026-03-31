import os
import cv2
import numpy as np
import random
from matplotlib import pyplot as plt


def show_matching_images(folder1, folder2, num_samples=20):
    """
    从两个文件夹中读取文件名相同的图片，随机展示指定数量，支持手动切换

    参数:
        folder1: 第一个文件夹路径（如预测掩码文件夹）
        folder2: 第二个文件夹路径（如真实掩码文件夹）
        num_samples: 随机展示的图片数量
    """

    # 获取两个文件夹中的所有图片文件名（不含后缀）
    def get_image_names(folder):
        extensions = ('.png', '.jpg', '.jpeg', '.tif', '.bmp')
        return {
            os.path.splitext(f)[0]: f
            for f in os.listdir(folder)
            if f.lower().endswith(extensions)
        }

    # 获取两个文件夹的图片名映射
    names1 = get_image_names(folder1)
    names2 = get_image_names(folder2)

    # 找到文件名相同的图片（匹配不含后缀的名称）
    common_names = set(names1.keys()) & set(names2.keys())
    if not common_names:
        print("错误：两个文件夹中没有文件名相同的图片！")
        return

    # 随机选择指定数量的图片（若不足20张则全部展示）
    sample_names = random.sample(list(common_names), min(num_samples, len(common_names)))
    print(f"找到 {len(common_names)} 对同名图片，将随机展示 {len(sample_names)} 张（按空格键切换，按q退出）")

    # 配置matplotlib交互模式
    plt.ion()  # 开启交互模式
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))  # 并排显示两张图

    for i, name in enumerate(sample_names):
        # 读取图片
        img1_path = os.path.join(folder1, names1[name])
        img2_path = os.path.join(folder2, names2[name])

        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)

        # 转换为RGB格式（OpenCV默认BGR）
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB) if img1 is not None else None
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB) if img2 is not None else None

        # 清空上一张图
        ax1.clear()
        ax2.clear()

        # 显示图片
        ax1.imshow(img1)
        ax1.set_title(f"图片1: {names1[name]}")
        ax1.axis('off')

        ax2.imshow(img2)
        ax2.set_title(f"图片2: {names2[name]}")
        ax2.axis('off')

        # 显示当前进度
        plt.suptitle(f"第 {i + 1}/{len(sample_names)} 对（按空格键继续，q退出）", fontsize=12)
        plt.tight_layout()
        plt.draw()

        # 等待用户按键（空格键继续，q退出）
        key = plt.waitforbuttonpress()
        if key is None:  # 若按了q或关闭窗口
            print("提前退出")
            break

    # 关闭交互模式
    plt.ioff()
    plt.close()
    print("展示结束")


# --------------------------
# 使用示例（修改为你的文件夹路径）
# --------------------------
if __name__ == "__main__":
    # 第一个文件夹路径（如预测掩码文件夹）
    folder_a = r"D:\CellEmbed-SAM-main\raw_datasets\Nucleus_Segmentation\DSB\stage1_train_instance_images"
    # 第二个文件夹路径（如真实掩码文件夹）
    folder_b = r"D:\CellEmbed-SAM-main\raw_datasets\Nucleus_Segmentation\DSB\stage1_train_instance_masks"

    # 随机展示20张同名图片
    show_matching_images(folder_a, folder_b, num_samples=20)