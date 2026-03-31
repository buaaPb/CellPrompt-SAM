from pathlib import Path
import numpy as np
from skimage import io, measure
from scipy import ndimage
from tqdm import tqdm


def batch_fill_cells(input_dir: str, output_dir: str):
    """针对闭合边界（含重合）的掩码，逐个细胞填充内部"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    mask_files = [f for f in input_path.glob("*") if f.is_file() and not f.name.startswith('.')]

    for mask_file in tqdm(mask_files, desc="填充细胞内部"):
        # 读取掩码并二值化
        mask = io.imread(str(mask_file))
        binary = (mask > 0).astype(np.uint8)

        # 标记每个独立的细胞边界（连通域）
        labeled = measure.label(binary, connectivity=2)  # 8连通标记
        filled = np.zeros_like(binary)

        # 逐个细胞填充内部
        for cell_id in np.unique(labeled):
            if cell_id == 0:
                continue
            cell_mask = (labeled == cell_id)
            filled_cell = ndimage.binary_fill_holes(cell_mask)
            filled[filled_cell] = 1

        # 保存为白色填充的掩码
        io.imsave(str(output_path / mask_file.name), (filled * 255).astype(np.uint8), check_contrast=False)

    print(f"完成！结果保存在：{output_path}")

# 使用示例
if __name__ == "__main__":
    # 替换为你的路径
    INPUT_DIR = "D:/Datasets_BBBC018/BBBC018_v1_outlines"  # 含边界的掩码文件夹
    OUTPUT_DIR = "D:/Datasets_BBBC018/masks2"  # 保存填充后的掩码

    batch_fill_cells(INPUT_DIR, OUTPUT_DIR)