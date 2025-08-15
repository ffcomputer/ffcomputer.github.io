import subprocess
import argparse
import time
import os

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_folder', type=str, required=False, default='',
                        help='')
    parser.add_argument('--image_extension', type=str, required=False, default='.png',
                        help='')
    parser.add_argument('--video_name', type=str, required=False, default='',
                        help='')
    parser.add_argument('--multi_sub_folder', type=bool, required=False, default=False,
                        help='')
    args = parser.parse_args()
    return args

def main(image_folder, video_name='', image_extension='.png'):
    if image_folder.endswith('/'):
        image_folder = image_folder[:-1]
    cmd_prefix = 'ffmpeg -y -r 12 -pattern_type glob -i'
    cmd_pad = "pad='ceil(iw/2)*2:ceil(ih/2)*2'"
    subprocess.run(
        f"{cmd_prefix} '{image_folder}/*/*{image_extension}' -vf {cmd_pad} -b 6000k {video_name}",
        shell=True)

if __name__ == '__main__':
    start_time = time.time()
    args = get_args()
    if len(args.video_name) < 1:
        basedir = os.path.dirname(args.image_folder)
        args.video_name = os.path.join(basedir, "video.mp4")
    if not args.multi_sub_folder:
        main(args.image_folder, args.video_name, args.image_extension)
        print(f"generate video save to {args.video_name}")
        print(f"cost {time.time() - start_time}s")
    else:
        subdirs = os.listdir(args.image_folder)
        for subdir in subdirs:
            # subdir_path = os.path.join(args.image_folder, subdir, 'eval', 'image')
            subdir_path = os.path.join(args.image_folder, subdir)
            save_path = os.path.join(args.image_folder, 'mp4')
            if not os.path.exists(save_path):
                os.makedirs(save_path, exist_ok=True)
            if os.path.isdir(subdir_path):
                video_name = os.path.join(save_path, f"{subdir}.mp4")
                print(f"{subdir_path} : {video_name}\n")
                main(subdir_path, video_name, args.image_extension)
                print(f"generate video save to {video_name}")
