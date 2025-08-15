import torch
import yaml
import argparse


def main(qat_cfg_path, version_name):
    with open(qat_cfg_path, "r") as fid:
        cfg_dict = yaml.load(fid, Loader=yaml.Loader)
    setters_list = cfg_dict['custom_setters']['setters_list']
    setter_ratio = cfg_dict['custom_setters']['setter_ratio']

    all_list = []
    all_ops_cnt = len(torch.load(setters_list[0]))
    assert len(setters_list) == len(setter_ratio)
    for file, topk in zip(setters_list, setter_ratio):
        # all_list.extend([i[0] for i in reference[: int(torch.load(file))*ratio)]])
        all_list.extend([i[0] for i in torch.load(file)[:topk]])

    all_list = set(all_list)
    all_list = sorted(all_list)
    custom_qint16_ops_cnt = len(all_list)
    print("total ops: ", all_ops_cnt)
    print("qint16 ratio: ", custom_qint16_ops_cnt / all_ops_cnt)

    with open(f"ops_{version_name}.txt", "w") as f:
        f.write('\n'.join(all_list))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qat_cfg_path",
        default="config/release/parking_v5.0.0_temporal_qat.yaml",
        type=str,
    )
    parser.add_argument(
        "--version_name",
        default="vx.x.x",
        type=str,
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args.qat_cfg_path, args.version_name)
