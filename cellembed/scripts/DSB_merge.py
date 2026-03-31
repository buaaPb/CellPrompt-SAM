import os
import cv2
import numpy as np
from pathlib import Path


def merge_binary_masks(root_dir, output_dir):
    """
    合并后输出单个实例分割掩码图（与项目示例格式一致）：
    1. 合并流程完全不变（尺寸匹配、缩放、文件处理逻辑与原始代码一致）
    2. 每个masks文件夹下的每张图对应一个细胞实例，分配唯一ID（1,2,3...）
    3. 输出：单个.png文件（文件名= masks上一级文件夹名称）
    4. 格式：背景=0，细胞=唯一正整数ID，test.py可直接识别实例数
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "masks" in dirnames:
            masks_dir = os.path.join(dirpath, "masks")
            parent_folder_name = os.path.basename(dirpath)
            output_filename = f"{parent_folder_name}.png"  # 与原始文件名规则一致
            output_path = os.path.join(output_dir, output_filename)
            print(f"\n处理: {masks_dir} → 输出: {output_filename}")

            # 1. 获取文件+确定目标尺寸（完全复用原始逻辑）
            all_files = [f for f in os.listdir(masks_dir) if os.path.isfile(os.path.join(masks_dir, f))]
            target_size = None
            if all_files:
                for file in all_files:
                    file_path = os.path.join(masks_dir, file)
                    try:
                        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            target_size = (img.shape[1], img.shape[0])  # (width, height)
                            print(f"  目标尺寸: {img.shape[0]}×{img.shape[1]}（基于{file}）")
                            break
                    except:
                        continue
            if target_size is None:
                target_size = (256, 256)
                print(f"  默认尺寸: 256×256")

            # 2. 初始化实例掩码（背景=0，ID从1开始）
            instance_mask = np.zeros((target_size[1], target_size[0]), dtype=np.uint16)  # 兼容多实例
            current_id = 1

            # 3. 合并+分配ID（复用原始缩放逻辑，仅改叠加为ID标记）
            if all_files:
                for file in all_files:
                    file_path = os.path.join(masks_dir, file)
                    try:
                        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            print(f"  跳过: {file}无法读取")
                            continue

                        # 缩放至目标尺寸（原始逻辑不变）
                        img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_NEAREST)

                        # 核心：非黑区域分配当前唯一ID（替换原始的=255）
                        instance_mask[img_resized > 0] = current_id
                        current_id += 1  # 下一个细胞ID递增

                    except Exception as e:
                        print(f"  跳过: {file}处理出错 [{str(e)}]")
                        continue

                print(f"  合并完成：共{current_id - 1}个细胞实例")
            else:
                print(f"  生成全黑图（无细胞）")

            # 4. 保存实例掩码（与原始保存逻辑一致）
            cv2.imwrite(output_path, instance_mask)
            print(f"  已保存: {output_path}（尺寸: {instance_mask.shape[0]}×{instance_mask.shape[1]}）")

    print("\n所有处理完成！输出掩码格式与项目示例一致：")
    print("- 背景=0，每个细胞=唯一正整数ID")
    print("- test.py可直接识别实例数，无需额外处理")


if __name__ == "__main__":
    root_dir = r"D:\Datasets_DSB2018\stage1_train"  # 你的输入根目录
    output_dir = r"D:\CellEmbed-SAM-main\merge2"    # 你的输出目录

    merge_binary_masks(root_dir, output_dir)
    print("合并完成！")