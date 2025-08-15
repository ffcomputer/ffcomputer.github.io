import numpy as np
import torch
from task.base.builder import POSTPROCESSOR
from task.base.base_postprocessor import BasePostprocessor
from sklearn.cluster import DBSCAN


@POSTPROCESSOR.register()
class MapSegPostprocessor():
    def __init__(self, attributes, config):
        self.task_config = config['Task']['map']['head']['output_seg']
        self.process_config = self.task_config['postprocessor']
        self.category_hm_range = self.task_config['cls_range']
        self.offset_hm_range = self.task_config['offset_range']
        self.ins_embed_hm_range = self.task_config['instance_range']
        self.gt_ins_index = -1
        self.cls_thre = self.process_config['conf_threshold']
        self.cluster_eps = self.process_config['eps']
        self.cluster_min_samples = self.process_config['min_samples']

    def process(self, map_mask, mask, is_gt, extra_args):
        cls_mask = torch.Tensor(map_mask[self.category_hm_range])
        if not is_gt:
            cls_mask = np.array(cls_mask.sigmoid())
            ins_embed = np.array(map_mask[self.ins_embed_hm_range])
            ins_mask = simple_embed_cluster(cls_mask, ins_embed, cls_thre=self.cls_thre, eps=self.cluster_eps,
                                            min_samples=self.cluster_min_samples, output_mode='hw')
        else:
            cls_mask = np.array(cls_mask)
            ins_mask = map_mask[self.gt_ins_index].astype(np.uint8)
        return ins_mask


def simple_embed_cluster(pred_cls, pred_embedding, cls_thre=0.5, eps=0.5, min_samples=5, output_mode='hw'):
    C, H, W = pred_cls.shape
    if output_mode == 'chw':
        instance_mask = np.zeros((C, H, W), dtype=np.int32)
    else:
        instance_mask = np.zeros((H, W), dtype=np.int32)
    pred_embedding = pred_embedding.transpose(1, 2, 0)
    next_instance_id = 1

    for c in range(C):
        mask = (pred_cls[c] > cls_thre)
        coords = np.argwhere(mask)
        if coords.size == 0:
            continue
        embeddings = pred_embedding[mask]
        clusterer = DBSCAN(eps=eps, min_samples=min_samples)
        cluster_labels = clusterer.fit_predict(embeddings)

        if output_mode == 'chw':
            for label_id, (r, col) in zip(cluster_labels, coords):
                if label_id >= 0:
                    instance_mask[c, r, col] = label_id + 1
        else:
            max_label_id = -1
            for label_id, (r, col) in zip(cluster_labels, coords):
                if label_id >= 0:
                    instance_mask[r, col] = label_id + next_instance_id
                    if label_id > max_label_id:
                        max_label_id = label_id
            if max_label_id >= 0:
                next_instance_id += (max_label_id + 1)

    return instance_mask
