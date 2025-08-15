# 拼接两张同一时间戳的图片

import os
from PIL import Image
import concurrent.futures
from tqdm import tqdm
import argparse
import time

def get_files(root, suffix='.png'):
    filenames = []
    scenario_folders = os.listdir(root)
    for scenario_folder in tqdm(scenario_folders):
        files = os.listdir(os.path.join(root, scenario_folder))
        for filename in files:
            if filename.endswith(suffix):
                filenames.append(os.path.join(scenario_folder, filename))
    return filenames

def fast_merge_images(img1_path, img2_path, output_path, direction='vertical'):
    """
    极速拼接图片（需所有图片尺寸相同）
    """
    import cv2
    images = [cv2.imread(img1_path), cv2.imread(img2_path)]

    if direction == 'horizontal':
        concatenated = cv2.hconcat(images)
    else:
        concatenated = cv2.vconcat(images)

    # 禁用压缩优化（节省20%保存时间）
    cv2.imwrite(output_path, concatenated, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])

def merge_images(img1_path, img2_path, output_path, direction='vertical'):
    """
    拼接两张 PNG 图片
    :param img1_path: 第一张图片路径
    :param img2_path: 第二张图片路径
    :param output_path: 输出图片路径
    :param direction: 拼接方向，可选 'horizontal'（水平）或 'vertical'（垂直）
    """
    # 加载图片并确保处理 RGBA 模式（保留透明度）[2,7](@ref)
    img1 = Image.open(img1_path).convert('RGBA')
    img2 = Image.open(img2_path).convert('RGBA')

    if direction == 'horizontal':
        # 计算新画布尺寸：宽度相加，高度取最大值
        new_width = img1.width + img2.width
        new_height = max(img1.height, img2.height)
        new_img = Image.new('RGBA', (new_width, new_height), (0, 0, 0, 0))  # 透明背景
        # 粘贴图片（允许高度不一致，留空部分透明）[1,6](@ref)
        new_img.paste(img1, (0, 0))
        new_img.paste(img2, (img1.width, 0))
    else:
        # 计算新画布尺寸：高度相加，宽度取最大值
        new_width = max(img1.width, img2.width)
        new_height = img1.height + img2.height
        new_img = Image.new('RGBA', (new_width, new_height), (0, 0, 0, 0))
        new_img.paste(img1, (0, 0))
        new_img.paste(img2, (0, img1.height))

    # 保存为 PNG 格式（保留透明度）[4,7](@ref)
    new_img.save(output_path, format='PNG', optimize=True)

def generate_new_images(common_file, baseline_root, compare_root, save_root):
    baseline_file = os.path.join(baseline_root, common_file)
    compare_file = os.path.join(compare_root, common_file)
    assert(os.path.exists(baseline_file))
    assert(os.path.exists(compare_file))
    common_folder = os.path.dirname(common_file)
    common_name = os.path.basename(common_file)
    save_folder = os.path.join(save_root, common_folder)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, common_name)
    merge_images(baseline_file, compare_file, save_path)
    return True

def main(baseline_root, compare_root, save_root='./compare', num_workers=1):
    start_time = time.time()
    baseline_files = get_files(baseline_root)
    compare_files = get_files(compare_root)
    common_files = set(baseline_files) & set(compare_files)
    print(f"[diff] common:{len(common_files)}, baseline:{len(baseline_files)}, compare:{len(compare_files)}")
    if num_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(
                generate_new_images,
                common_file, baseline_root, compare_root, save_root)
                for common_file in common_files]

            for future in tqdm(concurrent.futures.as_completed(futures), total=len(common_files)):
                try:
                    result = future.result()
                except Exception as e:
                    print(f"An error occurred: {e}")
    else:
        for common_file in tqdm(common_files):
            generate_new_images(common_file, baseline_root, compare_root, save_root)
    print(f"cost:{time.time() - start_time}s")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline_root', type=str, required=False,
                        help='')
    parser.add_argument('--compare_root', type=str, required=False,
                        help='')
    parser.add_argument('--save_root', type=str, required=False, default='',
                        help='')
    parser.add_argument('--num_workers', type=int, required=False, default=1,
                        help='')
    parser.add_argument('--multi_folder', type=bool, required=False, default=False,
                        help='')
    args = parser.parse_args()
    return args

def set_args(args):
    args.baseline_root=''
    args.compare_root=''
    args.save_root=''
    args.multi_folder=True
    args.num_workers=1
    return args

if __name__ == "__main__":
    args = get_args()
    if args.multi_folder:
        folders = os.listdir(args.baseline_root)
        for folder_name in folders:
            base_path = os.path.join(args.baseline_root, folder_name, 'eval', 'image')
            compare_path = os.path.join(args.compare_root, folder_name, 'eval', 'image')
            if os.path.isdir(base_path) and os.path.isdir(compare_path):
                save_path = os.path.join(args.save_root, folder_name)
                if not os.path.exists(save_path):
                    os.makedirs(save_path, exist_ok=True)
                print(f"baseline:{base_path}\ncompare_path:{compare_path}\nsave_path:{save_path}")
                main(base_path, compare_path, save_path, args.num_workers)
            else:
                print(f"PATH NOT FOUND.\nbase_path:{base_path}\ncompare_path:{compare_path}\n")
    else:
        main(args.baseline_root, args.compare_root, args.save_root, args.num_workers)