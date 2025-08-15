import os

job_name = "bev_perception"
job_password = "newk8s666"

# aidi training setting
num_machines = int(os.getenv('NUM_MACHINES'))
num_gpus_per_machine = int(os.getenv('NUM_GPUS_PER_MACHINE'))
project_id = "Carizon_general_project"
max_jobtime = int(os.getenv('MAX_JOB_TIME_MINUTES'))  # default 7200min = 5days
launcher = 'torch'
priority = 5

# 4090 docker is deprecated
docker_config = {
    "4090": "cr-aidi-harbor-cn-shanghai-selfdriving-vecps.cr.autodriving.volcengine.com/bev_perception/bev_perception:4090_torch2.2_v7_sparse",
    "a100": "cr-aidi-harbor-cn-shanghai-selfdriving-vecps.cr.autodriving.volcengine.com/imagesys/bev:a100_driving_v5.0.0"
}
cluster = os.getenv('CLUSTER')
docker_image = None
for gpu in docker_config:
    if gpu in cluster:
        docker_image = docker_config[gpu]
        break
assert docker_image is not None

# aidi file setting
upload_folder_name = "bev_perception"

folder_list = [
    'assets',
    'config',
    'dataset',
    'engine',
    'infra',
    'model',
    'ops',
    'optimizer',
    'task',
    'util',
    'train.py',
    'eval.py',
    "engine/k8s_submit/url2IP.py",
    "engine/k8s_submit/ssh_launcher.py"
]
input_bucket = "carizon_perception,carizon_perception_3"
output_bucket = None

custom_cmds_before_job_list = [
    "export NUM_MACHINES=%d" % num_machines,
    "export NUM_GPUS_PER_MACHINE=%d" % num_gpus_per_machine
]
# startswith 'python' command
job_list = [os.getenv('RUN_CMD')]
if os.getenv('RUN_QAT'):
    job_list.append(os.getenv('RUN_CMD').replace('float', 'calib') + ' --ckpt_path /job_data/models/model/last.ckpt')
    job_list.append(
        os.getenv('RUN_CMD').replace('float', 'qat') + ' --ckpt_path /job_data/models/model/calib/last.ckpt')
