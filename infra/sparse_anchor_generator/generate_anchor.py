import os
import numpy as np
import tqdm
import argparse
from sklearn.cluster import KMeans
from dataset.bev_concat_dataset import BevConcatDataset
from util.config_util import load_config
import copy

X, Y, Z, H, W, L, SIN_YAW, COS_YAW, VX, VY, VZ = list(range(11))
Category_list = ['Car', 'Van', 'Bus', 'Truck', 'Construction', 'Cyclist', 'BigMot', 'Tricycle', 'Pedestrian']


def get_dataset(config):
    transform_config = config.pop('train_transform')
    config['train_dataset']['transform'] = copy.deepcopy(transform_config)
    dataset_temp = BevConcatDataset('train_dataset', config, None, shuffle=False)
    return dataset_temp


def get_anchor(res, anchor_num):
    estimator = KMeans(n_clusters=anchor_num)
    print(f"obj num: {res.shape[0]}")
    print('begin KMeans fit....')

    estimator.fit(res)
    print('end fit....')
    centroids = estimator.cluster_centers_

    result = np.zeros([anchor_num, 6])
    # xyz
    result[:, [X, Y, Z]] = centroids[:, [X, Y, Z]]
    result[:, [H, W, L]] = np.log(centroids[:, [H, W, L]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True,
                        help='config file path')
    parser.add_argument('--sample_interval', default=500)  # 抽帧间隔
    parser.add_argument('--frame_number', default=15000)  # 最大统计帧数
    parser.add_argument('--save_dir', default='./anchor')
    parser.add_argument('--anchor_num', default=900)  # anchor聚类个数
    args = parser.parse_args()

    phase = 'training'
    os.makedirs(args.save_dir, exist_ok=True)
    config = load_config(args, phase=phase, stage='float')
    dataset_bev = get_dataset(config['Dataset'])
    print(f"dataset_len:{len(dataset_bev)}")
    res = []
    bs_idx = 0

    for fid, data in tqdm.tqdm(enumerate(dataset_bev)):
        if fid % args.sample_interval != 0:
            continue
        for idx, label_dict in enumerate(dataset_bev[0]['obstacle_labels'][0]['obstacle_label']):
            category = label_dict['category']
            if category in Category_list:
                gt_list = np.zeros(6)
                gt_list[:3] = label_dict['location']  # xyz
                gt_list[3:6] = label_dict['dimension']  # hwl
                res.append(gt_list)
        bs_idx += 1
        if bs_idx % args.frame_number == 0 or bs_idx == len(dataset_bev):
            print(f'save {bs_idx}')
            np.save(f"{args.save_dir}/carzion_gt_{bs_idx}.npy", np.array(res))
            break

    anchor = get_anchor(np.array(res), args.anchor_num)
    np.save(f"{args.save_dir}/carizon_kmeans{args.anchor_num}.npy", anchor)
    print('finish')
