import math
import numpy as np
from shapely.geometry import LineString
from task.base.builder import PREPROCESSOR
from task.base.base_preprocessor import BasePreprocessor
from task.logic.preprocessor.logic_preprocess_driving import LogicPreprocessDriving


@PREPROCESSOR.register()
class LogicPreprocessor(BasePreprocessor):
    """compute vcs ego trajectory, image_gt, and route"""
    def __init__(self, attributes, task_config):
        super().__init__(attributes, task_config)
        self.num_history_frames = 1
        self.num_future_frames = self.global_config['num_future_frames']
        self.logic_config = task_config['Task'].get('logic', {})
        self.num_navi_points = self.logic_config['head'].get('num_navi_points', 25)
        self.num_query = self.logic_config['head'].get('num_trajectory', 5)
        self.navi_points_scale =  self.logic_config['head'].get('navi_points_scale', 0.01) # rescale
        self.navi_roi = self.logic_config['head'].get("navi_roi", [200, 20])
        self.num_pts_per_polyline = self.logic_config['head'].get("num_pts_per_polyline", 100)
        self.preprocess_pipeline = LogicPreprocessDriving(self.num_pts_per_polyline, 200,20,10,10)

    def process(self, label_json):
        hm = np.ones((self.num_pts_per_polyline[-1], 2))
        mask = np.zeros((1, self.num_pts_per_polyline[-1], 1))
        if label_json["logic_label"][0]['pts'] is None:
            return hm, mask
        objs = self.preprocess_pipeline(label_json["logic_label"])
        hm = objs[0]['pts']
        if objs[0]['guide_line_tag']==0:
            mask = mask + 1
        return hm, mask

    def adapt_target(self, data_dict):
        """
            imgs: list of multiview image tensor, the first one is frontview in default
        """
        assert 'label' in data_dict and isinstance(data_dict['label'], dict)
        assert 'mask' in data_dict and isinstance(data_dict['mask'], dict)
        task_name = 'logic'
        task_label_dict = {}
        task_mask_dict = {}
        task_label_list = []
        task_mask_list = []
        navi_info_list = []
        ego_info_list = []
        for t_idx, cur_time_label in enumerate(data_dict[f'{task_name}_labels']):
            hm, mask = self.process(cur_time_label)
            task_label_list.append(hm)
            task_mask_list.append(mask)
            if 'navi_info_resample' not in data_dict:
                navi_info = {'invalid': 0} # 1:valid 0:invalid
            else:
                navi_info = data_dict['navi_info_resample'][t_idx]
            extra_args = {
                'frame_idx': t_idx,
                'navi_info_resample': navi_info,
                'metadata': data_dict['metadata'],
            }

            ndm_navi = data_dict['navi_info_resample']
            navi_info = get_navi_line(ndm_navi[t_idx], self.num_navi_points)
            navi_info[:, :2] = navi_info[:, :2] * self.navi_points_scale
            navi_info_list.append(navi_info)          
        # meta data add commands
        task_label_dict['label'] = np.stack(task_label_list)
        navi_mask = np.any(np.stack(navi_info_list) != 0, axis=(1, 2))[:, None, None, None]
        task_mask_dict['mask'] = np.stack(task_mask_list) * navi_mask
        data_dict['label'][task_name] = task_label_dict
        data_dict['mask'][task_name] = task_mask_dict
        data_dict['navi_info_resample'] = np.stack(navi_info_list)
        
        navi_resample = self.process_coordinates(data_dict['navi_info_resample'] / self.navi_points_scale)
        data_dict['navi_anchor'] = self.offset_and_enhance(navi_resample, num_intervals=self.num_query)
        data_dict['logic_labels'] = {} # for proto case
        if f'{task_name}_valids' in data_dict:
            valids = np.array(data_dict[f'{task_name}_valids'])
        else:
            valids = np.ones(len(task_label_list))
        data_dict['valid'][task_name] = {'valid': valids.astype(np.float32)}
        # data_dict.pop('all_odo')


    def process_coordinates(self, input_data):
        batch_size = input_data.shape[0]
        output_data = np.zeros((batch_size, self.num_pts_per_polyline[-1], 2))
        
        for batch_idx in range(batch_size):
            # 获取当前批次的坐标数据
            coords = input_data[batch_idx]
            
            # 1. 过滤无效点：xy都为0的点，x>120的点，y>50或y<-50的点
            valid_mask = ~((coords[:, 0] == 0) & (coords[:, 1] == 0)) & \
                        (coords[:, 0] <= 120) & \
                        (coords[:, 1] <= 50) & \
                        (coords[:, 1] >= -50)
            valid_coords = coords[valid_mask]
            
            # 2. 对剩余点进行插值处理（如果有足够的点）
            if len(valid_coords) > 1:  # 至少需要两个点进行插值
                # 按x坐标排序
                sorted_indices = np.argsort(valid_coords[:, 0])
                valid_coords = valid_coords[sorted_indices]
                
                # 提取x和y坐标
                x = valid_coords[:, 0]
                y = valid_coords[:, 1]
                
                # 3. 确保有x=0或计算x=0处的插值
                if 0 in x:
                    # 如果已经有x=0的点，找到它的索引
                    zero_idx = np.where(x == 0)[0][0]
                    y_zero = y[zero_idx]
                else:
                    # 找到最接近0的两个点进行线性插值
                    closest_idx = np.argmin(np.abs(x))
                    
                    if closest_idx > 0 and closest_idx < len(x):
                        # 0在两个点之间，可以进行线性插值
                        x0, x1 = x[closest_idx-1], x[closest_idx]
                        y0, y1 = y[closest_idx-1], y[closest_idx]
                        slope = (y1 - y0) / (x1 - x0)
                        y_zero = y0 + slope * (0 - x0)
                    elif closest_idx == 0:
                        # 所有点都在0的右侧，使用最接近的点
                        y_zero = y[closest_idx]
                    else:
                        # 所有点都在0的左侧，使用最接近的点
                        y_zero = y[closest_idx]
                
                # 4. 构建插值函数，确保包含x=0的点
                interp_x = np.concatenate([np.array([0.0]), x])
                interp_y = np.concatenate([np.array([y_zero]), y])
                
                # 5. 确定插值范围
                x_min = 0.0  # 第一个点必须是x=0
                x_max = np.max(interp_x)
                
                # 限制最大x为120
                x_max = min(x_max, 120.0)
                
                # 6. 在[0, x_max]范围内生成60个等间距的点
                if x_max > x_min:
                    x_target = np.linspace(x_min, x_max, 60)
                    
                    # 使用NumPy实现线性插值
                    y_target = np.zeros_like(x_target)
                    
                    # 找到每个目标点在插值点中的位置
                    indices = np.searchsorted(interp_x, x_target)
                    
                    # 处理边界情况
                    indices = np.clip(indices, 1, len(interp_x) - 1)
                    
                    # 线性插值
                    x0 = interp_x[indices - 1]
                    x1 = interp_x[indices]
                    y0 = interp_y[indices - 1]
                    y1 = interp_y[indices]
                    
                    # 计算权重
                    weights = (x_target - x0) / (x1 - x0)
                    y_target = y0 + weights * (y1 - y0)
                    
                    # 组合成输出格式
                    output_data[batch_idx] = np.stack([x_target, y_target], axis=1)
                else:
                    # 如果x_max <= x_min，生成60个x=0的点
                    output_data[batch_idx, :, 0] = 0.0
                    output_data[batch_idx, :, 1] = y_zero
            else:
                # 点数量不足时，生成60个x=0的点，y值设为0
                output_data[batch_idx, :, 0] = 0.0
        
        return output_data

    def offset_and_enhance(self, points, y_min: float = -3.5, y_max: float = 3.5, num_intervals: int = 10):
        bs = points.shape[0]
        
        # 1. 减去第一个点的y坐标，使第一个点的y=0
        first_y = points[:, 0:1, 1:2]  # 形状为[bs, 1, 1]
        points_shifted = points.copy()
        points_shifted[:, :, 1] -= first_y.squeeze(1)  # 减去第一个点的y值
        
        # 2. 生成y轴偏移量
        y_offsets = np.linspace(y_min, y_max, num_intervals)  # 形状为[10]
        
        # 3. 对每条线应用y轴偏移
        # 扩展维度以便广播
        points_expanded = np.expand_dims(points_shifted, axis=1)  # 形状为[bs, 1, 60, 2]
        
        # 调整y_offsets的维度以匹配points_expanded
        y_offsets_expanded = y_offsets.reshape(1, num_intervals, 1, 1)  # 形状为[1, 10, 1, 1]
        
        # 复制points_expanded以生成10条线
        output = np.repeat(points_expanded, num_intervals, axis=1)  # 形状为[bs, 10, 60, 2]
        
        # 对y坐标应用偏移
        output[:, :, :, 1:] = output[:, :, :, 1:] + y_offsets_expanded  # 现在维度匹配
        
        return output

def get_navi_line(ndm_navi, num_points):
    navi_info = np.zeros([num_points, 3])
    if 'invalid' in ndm_navi:
        return navi_info
    if 'is_navi_valid' in ndm_navi and ndm_navi['is_navi_valid'] == 0:
        return navi_info
    if 'valid_guideline' in ndm_navi and ndm_navi['valid_guideline'] == 0:
        return navi_info
    if 'resamples_points' not in ndm_navi:
        return navi_info
    resamples_points = ndm_navi['resamples_points']
    resamples_points = np.array(resamples_points)
    n_point = resamples_points.shape[0]
    max_n = min(n_point, num_points)
    for i in range(max_n):
        navi_info[i][:2] = resamples_points[i][:2]
        navi_info[i][2] = 1
    padding_n = num_points - max_n
    if 0 < padding_n < num_points and len(resamples_points) > 0:
        for i in range(max_n, num_points):
            navi_info[i][:2] = resamples_points[-1][:2]
            navi_info[i][2] = 0
    return navi_info
