import os
import subprocess
import yaml


def generate_bash_file(cfg, upload_folder, run_in_sleep, folder_mount_point):
    bash_file = os.path.join(upload_folder, "job.sh")
    with open(bash_file, "w") as fn:
        fn.write("set -e\n")
        fn.write(f"export WORKING_PATH={os.path.join(folder_mount_point, upload_folder)}\n")
        fn.write("export PYTHONPATH=${WORKING_PATH}:$PYTHONPATH\n")
        fn.write("date\n")
        fn.write("env\n")
        fn.write("pip3 list\n")
        fn.write("export PYTHONUNBUFFERED=0\n")
        fn.write("export NUM_MACHINES=${MLP_WORKER_NUM}\n")
        fn.write("export NUM_GPUS_PER_MACHINE=${MLP_WORKER_GPU}\n")
        fn.write(f"TASK_DATA_SAVE_PREFIX={cfg.model_save_user_dir}" + "/${MLP_TASK_NAME}_$(date +\"%Y%m%d_%H%M%S\")\n")
        fn.write("if [ ${MLP_WORKER_RACK_RANK_INDEX} -eq 0 ]; then\n")
        fn.write("    mkdir -p ${TASK_DATA_SAVE_PREFIX}/models/model\n")
        fn.write("    ln -s ${TASK_DATA_SAVE_PREFIX} /job_data\n")
        fn.write("    echo ${TASK_DATA_SAVE_PREFIX}\n")
        fn.write("fi\n")
        fn.write("cd ${WORKING_PATH}\n")
        if run_in_sleep:
            fn.write("sleep 1000000m\n")

        for job in cfg.job_list:
            if cfg.launcher == "torch":
                job = (
                        "torchrun --nnode=${MLP_WORKER_NUM} --nproc_per_node=${MLP_WORKER_GPU}"
                        + " --master_addr=${MLP_WORKER_0_HOST} --node_rank=${MLP_ROLE_INDEX}"
                        + " --master_port=${MLP_WORKER_0_PORT} " + job.replace("python3 ", "")
                )
            fn.write("%s\n" % job)
        if hasattr(cfg, "custom_cmds_after_job_list"):
            for cmd in cfg.custom_cmds_after_job_list:
                fn.write("%s\n" % cmd)

        for cmd in getattr(cfg, "suffix_cmds_on_master", []):
            fn.write(f"{cmd}\n")

    subprocess.check_call(["chmod", "777", bash_file])


def generate_yaml_file(cfg, upload_folder, task_name, desc='', tags=None, tensorboard=True):
    yaml_file_path = os.path.join(upload_folder, 'mlp_config.yaml')
    task_role_spec = {
        'RoleName': 'worker',
        'RoleReplicas': cfg['num_machines'],
        'Flavor': cfg['mlp_worker_config'][cfg['num_gpus_per_machine']]
    }
    mount_list = []
    if cfg.get('vepfs_config') is not None:
        for _, vephs_item in cfg.vepfs_config.items():
            mount_item = dict(
                Type="Vepfs",
                VepfsId=vephs_item['vepfs_id'],
                MountPath=vephs_item['mount_path'],
                SubPath=vephs_item['sub_path'],
                ReadOnly=vephs_item.get('is_read_only', False)
            )
            mount_list.append(mount_item)
    res_config = {
        'TaskName': task_name,
        'Description': desc,
        'Entrypoint': os.path.join(cfg['folder_mount_point'], upload_folder, 'job.sh'),
        'Tags': tags,
        'UserCodePath': os.path.join('./', cfg.get('upload_folder_name')),
        'RemoteMountCodePath': cfg.get('folder_mount_point'),
        'ImageUrl': cfg['docker_image'],
        'ResourceQueueName': cfg['cluster'],
        'TaskRoleSpecs': [task_role_spec],
        'ActiveDeadlineSeconds': cfg['max_jobtime'],
        'DelayExitTimeSeconds': 3600,
        'AccessType': 'Public',
        'Preemptible': False,
        'Priority': 4,
        'EnableTensorBoard': False,
        'Storages': mount_list
    }
    if cfg.launcher == "torch":
        res_config['Framework'] = 'PyTorchDDP'
    else:
        raise NotImplementedError

    if tensorboard:
        res_config['EnableTensorBoard'] = True
        res_config['TensorBoardStorage'] = {
            'Type': 'Vepfs',
            'VepfsId': mount_list[0]['VepfsId'],
            'SubPath': 'plat_dmp/buckets/carizon_perception_model/tensorboard_logs'
        }
    yaml.dump(res_config, open(yaml_file_path, 'w'), Dumper=yaml.SafeDumper, sort_keys=False)
    return yaml_file_path
