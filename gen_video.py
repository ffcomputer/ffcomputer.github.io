import subprocess
import os

if __name__ == '__main__':
    task_path = 'xx/xx/'
    output_path = '../xx'
    os.makedirs(output_path, exist_ok=True)
    subdirectories = [name for name in os.listdir(task_path) if os.path.isdir(os.path.join(task_path, name))]
    for subdir in subdirectories:
        video_name = os.path.join(output_path, subdir)
        image_folder = os.path.join(task_path, subdir, 'eval', 'image')
        image_extension = '.png'
        if image_folder.endswith('/'):
            image_folder = image_folder[:-1]

        cmd_prefix = 'ffmpeg -y -r 12 -pattern_type glob -i'
        cmd_pad = "pad='ceil(iw/2)*2:ceil(ih/2)*2'"
        cmd_compatible = "-pix_fmt yuv420p -movflags +faststart"  # QuickTime 兼容性参数

        subprocess.run(
            f"{cmd_prefix} '{image_folder}/*/*{image_extension}' -vf {cmd_pad} -c:v libx264 -crf 18 -preset veryfast {cmd_compatible} -c:a aac -b:a 128k {video_name}.mp4",
            shell=True
        )
