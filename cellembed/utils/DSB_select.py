import os
import shutil


def copy_matching_files(source_name_dir, search_dir, target_save_dir):
    """
    从搜索文件夹中找到与源文件名文件夹中文件名匹配的文件，复制到新文件夹

    参数：
    source_name_dir (str): 存放需要匹配的文件名的文件夹路径
    search_dir (str): 要搜索文件的文件夹路径
    target_save_dir (str): 保存匹配文件的目标文件夹路径
    """
    # 1. 检查源文件名文件夹是否存在
    if not os.path.isdir(source_name_dir):
        print(f"错误：源文件名文件夹 '{source_name_dir}' 不存在！")
        return

    # 2. 检查搜索文件夹是否存在
    if not os.path.isdir(search_dir):
        print(f"错误：搜索文件夹 '{search_dir}' 不存在！")
        return

    # 3. 创建目标保存文件夹（如果不存在）
    os.makedirs(target_save_dir, exist_ok=True)

    # 4. 获取源文件名文件夹中的所有文件名（仅保留名称，过滤子文件夹）
    source_filenames = set()  # 使用集合去重，避免重复处理
    for item in os.listdir(source_name_dir):
        item_path = os.path.join(source_name_dir, item)
        if os.path.isfile(item_path):  # 只处理文件，忽略子文件夹
            source_filenames.add(item)

    if not source_filenames:
        print("警告：源文件名文件夹中没有找到任何文件！")
        return

    # 5. 遍历搜索文件夹，查找匹配的文件并复制
    copied_count = 0
    for root, dirs, files in os.walk(search_dir):  # 递归遍历子文件夹
        for file in files:
            if file in source_filenames:
                # 构建源文件路径和目标文件路径
                source_file_path = os.path.join(root, file)
                target_file_path = os.path.join(target_save_dir, file)

                # 处理目标文件夹中已存在同名文件的情况（避免覆盖）
                if os.path.exists(target_file_path):
                    print(f"提示：文件 '{file}' 已存在于目标文件夹，跳过复制")
                    continue

                try:
                    # 复制文件到目标文件夹
                    shutil.copy2(source_file_path, target_file_path)  # copy2 保留文件元数据
                    print(f"成功复制：{source_file_path} -> {target_file_path}")
                    copied_count += 1
                except PermissionError:
                    print(f"错误：没有权限访问文件 '{source_file_path}'")
                except Exception as e:
                    print(f"错误：复制文件 '{source_file_path}' 时发生异常 - {str(e)}")

    # 6. 输出结果统计
    print(f"\n处理完成！共找到并复制 {copied_count} 个匹配文件")
    print(f"未匹配的文件名：{source_filenames - set(os.listdir(target_save_dir))}")


# ------------------- 配置参数（请根据实际情况修改）-------------------
if __name__ == "__main__":
    # 源文件名文件夹：存放需要匹配的文件名的文件夹
    SOURCE_NAME_DIR = r"D:/datasets_DSB2018_selection"
    # 搜索文件夹：要从中查找文件的文件夹（会递归遍历子文件夹）
    SEARCH_DIR = r"D:/Datasets_DSB2018/stage1_train_instance_images"
    # 目标保存文件夹：匹配的文件将被复制到这里
    TARGET_SAVE_DIR = r"D:/DSB2018/images"

    # 执行函数
    copy_matching_files(SOURCE_NAME_DIR, SEARCH_DIR, TARGET_SAVE_DIR)