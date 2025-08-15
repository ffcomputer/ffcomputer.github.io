import os
import subprocess
import argparse
import logging
import sys

sys.path.append(".")
from engine.mlp_submit.generate_cfg_file import generate_bash_file, generate_yaml_file
from engine.k8s_submit.generate_submit_files import generate_upload_folder
from engine.k8s_submit.config_wrapper import Config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def submit(
        config: str,
        job_name: str = None,
        upload_folder: str = "./",
        save_upload_folder: bool = False,
        sleep: bool = False
):
    """Submit cluster function.

    Args:
        config: Config file path.
        job_name: job name, if None, use default in config.
        upload_folder: Upload folder path.
        save_upload_folder: Wheather save the upload folder.
        sleep: Sleep in cluster for debug.
    """

    cfg = Config.fromfile(config)
    if "k8s_config" in cfg:
        cfg = Config(cfg["k8s_config"])

    upload_folder = generate_upload_folder(
        cfg, upload_folder, cfg.upload_folder_name
    )
    folder_mount_point = cfg['folder_mount_point']
    generate_bash_file(cfg, upload_folder, sleep, folder_mount_point)
    try:
        job_name = job_name if job_name is not None else cfg.job_name
        yaml_file_path = generate_yaml_file(cfg, upload_folder, job_name)
        subprocess.check_call(["volc", "ml_task", "submit", "--conf", yaml_file_path])

    except Exception as e:
        logger.error("submit failed! " + str(e))
        raise e
    finally:
        if not save_upload_folder:
            if os.path.exists(upload_folder):
                subprocess.check_call(["rm", "-rf", upload_folder])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
    )
    parser.add_argument("--upload-folder", type=str, default="./")
    parser.add_argument(
        "--save-upload-folder",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--job-name",
        default=None,
        type=str,
        required=False,
        help="if set, will override job_name in config",
    )
    parser.add_argument(
        "--sleep",
        dest="sleep",
        action="store_true",
        help="sleep in cluster for debug",
    )

    known_args, unknown_args = parser.parse_known_args()
    return known_args, unknown_args


if __name__ == "__main__":
    args, args_env = parse_args()
    submit(
        config=args.config,
        job_name=args.job_name,
        upload_folder=args.upload_folder,
        save_upload_folder=args.save_upload_folder,
        sleep=args.sleep
    )
