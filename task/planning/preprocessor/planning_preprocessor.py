import numpy as np
from shapely.geometry import LineString
from task.base.builder import PREPROCESSOR
from task.base.base_preprocessor import BasePreprocessor
import logging

@PREPROCESSOR.register()
class PlanningPreprocessor(BasePreprocessor):
    """compute vcs ego trajectory, image_gt, and route"""
    def __init__(self, attributes, task_config):
        super().__init__(attributes, task_config)
        self.num_future_frames = self.global_config['num_future_frames']
        self.planning_config = task_config['Task']['planning']['head']
        self.num_navi_points = self.planning_config.get('num_navi_points', 25)
        self.navi_points_scale =  self.planning_config.get('navi_points_scale', 0.01) # rescale
        self.navi_roi = self.planning_config.get("navi_roi", [200, 20])
        self.use_navi_resample = self.planning_config.get('use_navi_resample', True)
        self.navi_resample_version = self.planning_config.get('navi_resample_version', 'v2')
        self.use_navi_valid = self.planning_config.get('use_navi_valid', True)

    def process(self, label_json):
        hm = -1 * np.ones(self.total_hm_numbers)
        mask = np.zeros(self.total_hm_numbers)
        # transform pose into current timestep vcs
        seq_pose = label_json['seq_pose']
        seq_odo = label_json['seq_odo']
        current_timestep_idx = 0
        xyz, yaws, speeds = compute_trajectory_states(seq_pose, seq_odo, current_timestep_idx)
        future_trajectory = xyz[1:, :2] # remove cur pos
        future_yaws = yaws[1:]
        future_speeds = speeds[1:]

        cur_odo = seq_odo[0]
        future_odos = seq_odo[1:]
        ##### filtering out jumped GPS
        gt_valid_check = True if np.max(np.abs(future_trajectory)) < 1000 else False
        #####
        for future_idx in range(self.num_future_frames):
            XY = future_trajectory[future_idx]
            yaw = future_yaws[future_idx]
            speed = future_speeds[future_idx]
            state = XY.tolist() + [yaw, speed]
            fut_odo = future_odos[future_idx]
            valid = 1.
            if not gt_valid_check or len(cur_odo) == 0 or cur_odo['state'] == 'OdometryStatue_UNNORMAL' or len(fut_odo) == 0 or fut_odo['state'] == 'OdometryStatue_UNNORMAL':
                valid = 0
            self.attributes['PlanningWaypoint'].set_points(state, future_idx, hm, mask, valid)

        # vehicle status
        # kappa, speed, acc
        # TODO 只需要在这里填好相应的值就可以使用
        ego_info = np.zeros(16)
        if len(cur_odo) > 0 and cur_odo['state'] == 'OdometryStatue_NORMAL':
            speed = cur_odo['speed']
            ax = cur_odo['ax']
            ay = cur_odo['ay']
            ego_info[1] = speed
            ego_info[2] = ax
            ego_info[3] = ay

        # get navi line and rescaling
        ndm_navi = label_json['navi_info']
        if self.use_navi_resample:
            navi_info, navi_valid = get_navi_line_v2(ndm_navi, self.num_navi_points, self.navi_resample_version)
        else:
            navi_info, navi_valid = get_navi_line(ndm_navi, self.num_navi_points, navi_roi=self.navi_roi)
        navi_info[:, :2] = navi_info[:, :2] * self.navi_points_scale
        return hm, mask, ego_info, navi_info, navi_valid

    def adapt_target(self, data_dict):
        """
            imgs: list of multiview image tensor, the first one is frontview in default
        """
        assert 'label' in data_dict and isinstance(data_dict['label'], dict)
        assert 'mask' in data_dict and isinstance(data_dict['mask'], dict)
        task_name = 'planning'
        task_label_dict = {}
        task_mask_dict = {}
        task_label_list = []
        task_mask_list = []
        navi_info_list = []
        navi_valid_list = []
        ego_info_list = []
        temporal_len = len(data_dict['ego_pose'])
        for t_idx in range(temporal_len):
            t_start = t_idx
            t_end = t_idx + 1 + self.num_future_frames # cur_pos+future_pose
            # create ego_pose for the time window
            seq_pose = data_dict["all_pose"][t_start:t_end]
            seq_odo = data_dict['all_odo'][t_start:t_end]

            # start_x,start_y, mask
            # navi_info = data_dict['navi_info'][t_idx]
            navi_info = data_dict['navi_info'][t_idx]

            label_json = {'seq_pose': seq_pose,
                          'seq_odo': seq_odo,
                          'navi_info': navi_info,
                          'frame_idx': t_idx}

            hm, mask, ego_info, navi_info, navi_valid = self.process(label_json)
            task_label_list.append(hm)
            task_mask_list.append(mask)
            navi_info_list.append(navi_info)
            navi_valid_list.append(1 if navi_valid else 0)
            ego_info_list.append(ego_info)

        # meta data add commands
        task_label_dict['label'] = np.stack(task_label_list)
        task_mask_dict['mask'] = np.stack(task_mask_list)
        data_dict['label'][task_name] = task_label_dict
        data_dict['mask'][task_name] = task_mask_dict
        data_dict['navi_info'] = np.stack(navi_info_list)
        data_dict['ego_info'] = np.stack(ego_info_list)
        data_dict['planning_labels'] = {} # for proto case
        if self.use_navi_valid:
            valids = np.array(navi_valid_list)
            if len(valids) > np.sum(valids):
                logging.info(f"use_navi_valid {np.sum(valids)} : {len(valids)}, {valids}")
        elif f'{task_name}_valids' in data_dict:
            valids = np.array(data_dict[f'{task_name}_valids'])
        else:
            valids = np.ones(len(task_label_list))
        data_dict['valid'][task_name] = {'valid': valids.astype(np.float32)}
        data_dict.pop('all_odo')


def compute_relative_positions(poses, t):
    # compute inverse matrix at t
    T_t = poses[t]
    T_t_inv = np.linalg.inv(T_t)

    # compute relative pos
    poses_array = np.stack(poses, axis=0)
    relative_poses = np.einsum('ij,kjl->kil', T_t_inv, poses_array)
    relative_positions = relative_poses[:, :3, 3]
    return relative_positions


def compute_trajectory_states(poses, odos, t):
    xyz = compute_relative_positions(poses, t)
    seq_yaws = []
    seq_speed = []
    # compute relative yaw from current time
    cur_yaw = odos[t].get('yaw', 0)
    for cur_odo in odos:
        yaw_norm = cur_odo.get('yaw', 0) - cur_yaw
        yaw_norm = np.fmod(yaw_norm, 2*np.pi)
        seq_yaws.append(yaw_norm)
        seq_speed.append(cur_odo.get('speed', 0))
    return xyz, seq_yaws, seq_speed

def get_navi_line_v2(ndm_navi, num_points, navi_version='v1'):
    navi_info = np.zeros([num_points, 3])
    # navi_check_code = ndm_navi['navi_check_code']
    # if navi_check_code != 0:
    #     return navi_info, False
    valid = ndm_navi['valid']
    if valid == 0:
        return navi_info, False

    if navi_version == 'v1':
        resamples_points = ndm_navi.get('resamples_points_tao', [])
    elif navi_version == 'v2':
        resamples_points = ndm_navi.get('resamples_points', [])
    else:
        resamples_points = ndm_navi.get('resamples_points_tao', [])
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
    return navi_info, True


def get_navi_line(ndm_navi, num_points, navi_roi=[200, 20]):
    """Extract and process navigation line waypoints from NDM message.

    Returns:
        np.ndarray: Array of shape (1024,3) containing processed navigation info
                   Each row contains [x, y, valid_flag], 1: valid, 0:invalid
    """
    navi_info = np.zeros([num_points, 3])
    waypoints = np.array([])
    if ndm_navi is not None:
        # Extract waypoints from guidance if available
        # https://carizon.feishu.cn/wiki/Q2S1w360tikEzekNbCJcVGNQnhc?from=from_copylink
        if 'guidence' in ndm_navi and ndm_navi['navi_code'] == 0:
            ori_waypoints = []
            guidences = ndm_navi['guidence']
            for guidence in guidences:
                for pt in guidence['waypoints']:
                    vcs_x, vcs_y = pt['vcsX'], pt['vcsY']
                    if vcs_x != 'NaN' and vcs_y != 'NaN':
                        ori_waypoints.append([vcs_x, vcs_y])

            if len(ori_waypoints) >= 2:
                points = np.array(ori_waypoints)
                points_roi = get_points_by_roi_3(points, front=navi_roi[0], back=navi_roi[1])
                waypoints= resampling(points_roi, num_points)

    if not np.array_equal(waypoints, np.array([])):
        navi_info[:, :2] = waypoints
        navi_info[:, -1] = 1

    return navi_info, True

def get_points_by_roi(points, front, back, dist=1):
    """
    Extracts points within a region of interest (ROI) along a trajectory.

    Parameters:
        points (Nx2 array-like): Input waypoints (x, y).
        front (float): Distance forward to include (meters).
        back (float): Distance backward to include (meters).
        dist (float): Resampling distance (meters).

    Returns:
        np.ndarray: Extracted waypoints within the ROI.
    """
    # Convert to LineString
    line = LineString(points)
    total_length = line.length

    # Resample trajectory at uniform spacing
    num_points = int(total_length / dist) + 1
    distances = np.linspace(0, total_length, num_points)
    resampled_points = np.array([line.interpolate(d).coords[0] for d in distances])

    # Find closest point to origin (using path distance, not Euclidean)
    closest_idx = np.argmin(np.linalg.norm(resampled_points, axis=1))

    # Compute ROI boundaries in terms of path length
    idx_start = max(closest_idx - int(back / dist), 0)
    idx_end = min(closest_idx + int(front / dist), len(resampled_points))

    # TODO: proj point and its drection is close to ego
    return resampled_points[idx_start:idx_end]


def point_to_segment_projection(point, seg_start, seg_end):
    """
    Compute the projection of a point onto multiple line segments and the perpendicular distance.

    Parameters:
        point (array-like): Coordinates of the point [x, y].
        seg_start (array-like): Start points of the segments (Nx2).
        seg_end (array-like): End points of the segments (Nx2).

    Returns:
        tuple:
            - Projected points on segments (Nx2)
            - Perpendicular distances (N,)
            - Yaw angles of the segments (N,)
    """
    P = np.asarray(point)  # (M, 2)
    A = np.asarray(seg_start)  # (N, 2)
    B = np.asarray(seg_end)  # (N, 2)

    AB = B - A  # (N, 2) Direction vectors of the segments
    AP = P - A  # (M, N, 2) Vector from segment start to the point

    AB_norm_sq = np.sum(AB**2, axis=1, keepdims=True)  # Squared segment length (N,1)
    t = np.sum(AP * AB, axis=1, keepdims=True) / (AB_norm_sq + 1e-9)  # Projection scalar (N,1)
    t = np.clip(t, 0, 1)  # Clamp to segment bounds

    P_proj = A + t * AB  # Projected points (N, 2)
    distance = np.linalg.norm(P - P_proj, axis=1)  # Distances (N,)

    yaw = np.arctan2(AB[:, 1], AB[:, 0])  # Compute yaw of each segment (N,)

    return P_proj, distance, yaw


def interpolate(point1, point2, distance):
    """
    Linearly interpolates a point between two points based on a given distance.

    Parameters:
        point1 (np.array): Start point [x, y].
        point2 (np.array): End point [x, y].
        distance (float): Distance from point1 along the segment.

    Returns:
        np.array: Interpolated point [x, y].
    """
    vec = point2 - point1
    total_length = np.linalg.norm(vec)
    if total_length == 0:
        return point1  # Avoid division by zero
    return point1 + (vec / total_length) * distance


def get_points_by_roi_3(points, front=160, back=20):
    """
    Selects points within a region of interest (ROI) along a trajectory.

    Steps:
    1. Find the closest projection of (0,0) onto the trajectory.
    2. Identify the segment index where the projection occurs.
    3. Traverse backward (back distance) and forward (front distance) to strictly select points.

    Parameters:
        points (Nx2 array): Input waypoints.
        front (float): Distance forward to include (meters).
        back (float): Distance backward to include (meters).

    Returns:
        np.ndarray: Points in the ROI.
    """
    points = np.asarray(points)  # Ensure array input
    seg_start = points[:-1]  # Each segment starts at a point
    seg_end = points[1:]  # Each segment ends at the next point
    zero_point = np.zeros((1, 2))  # Reference point (0,0)

    # Find projection point, distances, and yaw angles
    p_projs, p_dists, p_yaws = point_to_segment_projection(zero_point, seg_start, seg_end)

    # Sort indices based on distance (closest first)
    sort_indices = np.argsort(p_dists)

    # Select the closest projection point with yaw < 90 degrees
    closest_proj = None
    closest_seg_idx = None
    for i in sort_indices:
        if np.abs(p_yaws[i]) < np.pi / 2:  # Yaw constraint: must be within [-90°, 90°]
            closest_proj = p_projs[i]
            closest_seg_idx = i
            break

    # If no valid projection was found, use the closest segment
    if closest_proj is None:
        closest_seg_idx = sort_indices[0]
        closest_proj = p_projs[closest_seg_idx]

    # Collect points within the back and front distances
    points_roi = []

    # BACKWARD SEARCH (Back 20m)
    back_cum_length = 0
    seg_end_point = closest_proj
    for i in range(closest_seg_idx, -1, -1):  # Traverse backward
        seg_start_point = seg_start[i]
        segment_length = np.linalg.norm(seg_start_point - seg_end_point)
        if back_cum_length + segment_length >= back:
            interpo_dist = back - back_cum_length
            interpo_point = interpolate(seg_end_point, seg_start_point, interpo_dist)
            points_roi.insert(0, interpo_point)  # insertion
            break
        else:
            points_roi.insert(0, seg_start_point)
            back_cum_length += segment_length
            seg_end_point = seg_start_point

    # FORWARD SEARCH (Front 160m)
    front_cum_length = 0
    seg_start_point = closest_proj
    for i in range(closest_seg_idx, len(seg_end)):  # Traverse forward
        seg_end_point = seg_end[i]
        segment_length = np.linalg.norm(seg_start_point - seg_end_point)
        if front_cum_length + segment_length >= front:
            interpo_dist = front - front_cum_length
            interpo_point = interpolate(seg_start_point, seg_end_point, interpo_dist)
            points_roi.append(interpo_point)
            break
        else:
            points_roi.append(seg_end_point)
            front_cum_length += segment_length
            seg_start_point = seg_end_point

    return np.array(points_roi)


def resampling(points, num_samples=32):
    """
    Resample a given set of points to a fixed number of samples along the curve.

    Parameters:
    points (list of tuples): A list of (x, y) coordinates.
    num_samples (int): The desired number of output points.

    Returns:
    np.ndarray: Resampled points with shape (num_samples, 2).
    """
    assert len(points) >= 2, "At least two points are required for resampling."

    # Create a LineString from input points
    line = LineString(points)
    total_length = line.length

    # Generate evenly spaced interpolation distances
    distances = np.linspace(0, total_length, num_samples)

    # Interpolate points at specified distances
    resampled = np.array([list(line.interpolate(d).coords)[0] for d in distances])

    return resampled