import os
import getpass

job_name = 'bev_perception_h20test'
num_machines = int(os.getenv('NUM_MACHINES'))
num_gpus_per_machine = int(os.getenv('NUM_GPUS_PER_MACHINE'))
max_jobtime = int(os.getenv('MAX_JOB_TIME_SECONDS'))
launcher = 'torch'
vepfs_config = {
    'carizon-h20_perception-model': {
        'vepfs_id': 'vepfs-cnshb24ea9e625e8',
        'sub_path': '/plat_dmp/buckets/carizon_perception_model',
        'mount_path': '/horizon-bucket/carizon_perception_model'
    },
    'carizon-h20_perception-model-3': {
        'vepfs_id': 'vepfs-cnshb24ea9e625e8',
        'sub_path': '/plat_dmp/buckets/carizon_perception_model_3',
        'mount_path': '/horizon-bucket/carizon_perception_model_3'
    }
}

mlp_worker_config = {
    8: 'ml.hpcpni3ln.45xlarge'
}
cluster = os.getenv('CLUSTER')
docker_image = 'cr-aidi-harbor-cn-shanghai-selfdriving-vecps.cr.autodriving.volcengine.com/bev_perception/bev_perception:h20_parking_v9.1.0'
upload_folder_name = 'bev_perception'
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
    'eval.py'
]

# startswith 'python' command
job_list = [os.getenv('RUN_CMD')]
if os.getenv('RUN_QAT'):
    job_list.append(os.getenv('RUN_CMD').replace('float', 'calib') + ' --ckpt_path /job_data/models/model/last.ckpt')
    job_list.append(
        os.getenv('RUN_CMD').replace('float', 'qat') + ' --ckpt_path /job_data/models/model/calib/last.ckpt')

folder_mount_point = '/root/code'
username = getpass.getuser()
model_save_user_dir = f'/horizon-bucket/carizon_perception_model/bev_model/{username}'
