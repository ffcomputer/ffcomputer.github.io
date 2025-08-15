import cv2
import copy
import bisect
import numpy as np
from shapely.geometry import Point, Polygon, MultiPolygon, LineString
from util.nms_util import Box3d, get_length, map_nms
from task.base.util.eval_util import dist_pt2line
from task.map.preprocessor.map_preprocess_utils import ccw, get_category_id
from task.map.preprocessor.map_preprocess_utils import sample_points
from task.map.preprocessor.map_preprocess_utils import is_clockwise
from task.map.preprocessor.map_preprocess_utils import douglas_peucker
from util.projection_util import project_bev_to_image
from scipy.optimize import least_squares


class MapPreprocessDriving:
    def __init__(self, category_dict, point_level_attribute_dict, enable_visibility,
                 thres_visibility, num_pts_per_polyline, key_point_config,
                 front, back, left, right):
        self.category_dict = category_dict
        self.point_level_attribute_dict = point_level_attribute_dict
        self.enable_visibility = enable_visibility
        self.thres_visibility = thres_visibility
        self.num_pts_per_polyline = num_pts_per_polyline
        self.key_point_config = key_point_config
        self.front, self.back, self.left, self.right = front, back, left, right
        self.curve_segment_thresh = 3.0
        self.filter_by_length_threshold = {
            'roadedge': 3, 'lane': 5, 'arrow': 0.5, 'stopline': 2, 'crosswalk': 5,
            'slot': 1, 'speedbump': 0.5, 'rod': 0.1, 'noparking': 1, 'diversion': 1,
            'lock': 0.1
        }
        self.filter_roadedge_by_length_threshold = {
            'roadedge': 10, 'lane': 5, 'arrow': 0.5, 'stopline': 2, 'crosswalk': 5,
            'slot': 1, 'speedbump': 0.5, 'rod': 0.1, 'noparking': 1, 'diversion': 1,
            'lock': 0.1
        }
        self.map_nms_param = {
            'roadedge': {'method': 'dis', 'thre': 0.04},
            'lane': {'method': 'dis', 'thre': 0.04},
            'arrow': {'method': 'iou', 'thre': 0.02},
            'stopline': {'method': 'dis', 'thre': 0.04},
            'crosswalk': {'method': 'iou', 'thre': 0.02},
            'slot': {'method': 'iou', 'thre': 0.02},
            'speedbump': {'method': 'dis', 'thre': 0.04},
            'rod': {'method': 'dis', 'thre': 0.02},
            'noparking': {'method': 'iou', 'thre': 0.02},
            'diversion': {'method': 'iou', 'thre': 0.02},
            'lock': {'method': 'iou', 'thre': 0.02}
        }
        self.occ_filter_category = {
            "lane": {"type": ["stay", "guid"]},
            "stopline": {"type": None},
            "crosswalk": {"type": None},
        }

    def __call__(self, objs, extra_args):
        objs = self.parse_data(objs)
        objs = self.filter_by_region(objs, ratio_thresh=0.8, length_thresh=20,
                                     filter_by_ratio_list=['arrow', 'crosswalk', 'noparking', 'slot', 'lock'],
                                     filter_by_length_list=['diversion'])
        objs = self.bind_to_slot(objs)
        objs = self.attribute_instance_to_point(objs)
        objs = self.assign_diversion(objs, dist_thresh=1.0)
        objs = self.merge_nearby(objs, merge_list=['roadedge', 'lane'], dist_delta=0.8, dist_max_delta=7.5,
                                 circle_thresh=0.35, curve_segment_thresh=self.curve_segment_thresh)
        objs = self.merge_crosswalk(objs)
        objs = self.merge_roadedges(objs, merge_list=['roadedge'], circle_thresh=0.35)
        objs = self.split_u_shape(objs, split_list=['lane'], dist_thresh=0.35, ushape_ratio=0.4,
                                  length_thresh=20, cos_thresh=0.5, curve_segment_thresh=self.curve_segment_thresh)
        objs = self.split_roadedge(objs, split_list=['roadedge'], dist_thresh=0.35, cos_thresh=0.5,
                                   curve_segment_thresh=5)
        objs = self.remove_side_curve(objs, curve_ratio_thresh=0.1, total_thresh=10, angle_cos_thresh=0.5,
                                      curve_segment_thresh=self.curve_segment_thresh / 2,
                                      remove_list=['roadedge', 'lane'])
        objs = self.filter_short_curve(objs, self.filter_by_length_threshold)
        objs = self.ensure_clockwise_order(objs, ignore_list=['slot'])
        objs = self.nms(objs)
        objs = self.convert_polygon_to_polyline(objs)
        objs = self.resample_pts(objs)
        if self.enable_visibility:
            objs = self.get_visibility(objs, extra_args)
            objs = self.set_obj_index(objs)
            origin_objs = copy.deepcopy(objs)
            roi_objs = self.filter_roadedge_occ(origin_objs, white_list=[],
                                                hard_config={},
                                                enable_visibility=self.enable_visibility,
                                                anchor_points=[-2, 2, 6])
            roi_objs, _ = self.remove_invisibility(roi_objs, thre=self.thres_visibility)
            roi_objs = self.sort_by_invisibility(roi_objs)

            long_range_roi_objs = self.filter_roadedge_occ(origin_objs, white_list=[],
                                                           hard_config={},
                                                           enable_visibility=self.enable_visibility,
                                                           anchor_points=[-2, 2, 6, 20])

            long_range_roi_objs, _ = self.remove_invisibility(long_range_roi_objs, thre=self.thres_visibility)

            long_range_roi_objs = self.filter_short_curve(long_range_roi_objs, self.filter_roadedge_by_length_threshold)

            long_range_roi_objs = self.rm_same_obj(roi_objs, long_range_roi_objs)

            category_dict = {
                'crosswalk': [],
                'roadedge': [],
                'stopline': [],
                'lane': [],
                'arrow': [],
                'noparking': [],
                'speedbump': [],

            }

            long_range_roi_objs = sorted(long_range_roi_objs, key=lambda x: np.linalg.norm(x['pts'], axis=0).mean())

            category_dict = self.collect_by_category(long_range_roi_objs, category_dict)
            category_dict = self.sort_lane_by_need(category_dict)

            objs = []
            objs.extend(roi_objs)
            for category, category_objs in category_dict.items():
                objs.extend(category_objs)

        return objs

    def parse_data(self, objs):
        new_objs = []
        for obj in objs:
            if obj['category'] == 'lane' and obj['lane_old'] == 'old':
                continue

            pts = obj['pts']
            if pts.shape[0] < 2:
                continue

            pts = pts[:, :2] if pts.shape[1] <= 3 else np.vstack(
                (pts[:, :2], pts[-1, pts.shape[1] // 2:pts.shape[1] // 2 + 2]))
            pts = pts.astype(np.float32)

            if obj["category"] == "arrow":
                segments = np.diff(pts[:3], axis=0)
                angle = np.degrees(np.arccos(
                    np.dot(segments[0], segments[1]) / (np.linalg.norm(segments[0]) * np.linalg.norm(segments[1])).clip(
                        min=1e-6)))
                if not (60 <= angle <= 120):
                    continue
                pts = np.vstack([pts[:3], pts[2] - pts[1] + pts[0]])

            if obj["category"] in ['arrow', 'crosswalk', 'diversion', 'slot', 'noparking', 'lock']:
                pts = np.vstack([pts, pts[0]])

            if obj["category"] in ['stopline', 'speedbump']:
                rect = cv2.minAreaRect(pts)
                box = cv2.boxPoints(rect)
                edges = np.diff(box[:3], axis=0)
                short_edge_index = np.argmin(np.linalg.norm(edges, axis=-1))
                pts = np.vstack([(box[short_edge_index] + box[short_edge_index + 1]) / 2,
                                 (box[short_edge_index + 2] + box[(short_edge_index + 3) % 4]) / 2])

            obj.update({'pts': douglas_peucker(pts, 0.01)})
            new_objs.append(obj)

        return new_objs

    def split_object(self, obj, pts, curve_segments, is_closed):
        split_objs = []
        if is_closed:
            start = curve_segments[-1][-1]
        else:
            start = 0
        for curve_segment in curve_segments:
            new_obj = self.create_split_objects(obj, pts, start, curve_segment[-1] + 1)
            if new_obj is not None:
                split_objs.append(new_obj)
                start = curve_segment[-1]
        if not is_closed and start < len(pts) - 1:
            new_obj = self.create_split_objects(obj, pts, start, len(pts))
            if new_obj is not None:
                split_objs.append(new_obj)

        return split_objs

    def get_curve_segments(self, pts, cos_thresh, curve_segment_thresh, is_closed):
        curve_segments = []
        start_id = -1
        non_curve_id = 0
        turning_cos_angles, norms, _ = self.calculate_turning_cos_angles(pts, is_closed)
        consecutive_lens = norms[:-1] + norms[1:]
        if is_closed:
            min_turning_cos = np.max(turning_cos_angles)
            if min_turning_cos < cos_thresh and np.max(norms[1:-1]) < curve_segment_thresh:
                return curve_segments
            non_curve_id = np.argmax(turning_cos_angles)
        for i, turning_cos_angle in enumerate(np.roll(turning_cos_angles, -non_curve_id)):
            idx = (i + non_curve_id) % len(turning_cos_angles)
            if start_id < 0 and (turning_cos_angle < cos_thresh or consecutive_lens[idx] < curve_segment_thresh):
                start_id = idx
            elif start_id >= 0 and turning_cos_angle >= cos_thresh and norms[idx + 1] >= curve_segment_thresh:
                if start_id < idx:
                    curve_cos_angles = turning_cos_angles[start_id:idx]
                else:
                    curve_cos_angles = np.concatenate([turning_cos_angles[start_id:], turning_cos_angles[:idx]])
                max_curve_id = (np.argmin(curve_cos_angles) + start_id) % len(turning_cos_angles)
                curve_segments.append((start_id, idx, max_curve_id))
                start_id = -1
        return curve_segments

    def split_roadedge(self, objs, split_list, dist_thresh, cos_thresh, curve_segment_thresh):
        new_objs = []
        for _, obj in enumerate(objs):
            if obj['category'] not in split_list:
                new_objs.append(obj)
                continue

            pts = obj['pts']
            start_end_dist = np.linalg.norm(pts[0, :2] - pts[-1, :2])
            is_closed = start_end_dist < dist_thresh
            origin_obj = copy.deepcopy(obj)

            obj, index_remap_list = self.rm_same_point(obj, 0.2)

            if len(pts) < 2:
                continue
            elif len(pts) < 3:
                new_objs.append(origin_obj)
                continue

            curve_segments = self.get_curve_segments_roadedge(obj['pts'], cos_thresh, curve_segment_thresh, is_closed,
                                                              index_remap_list)
            if len(curve_segments) < 1:
                new_objs.append(obj)
                continue

            split_objs = self.split_roadedge_object(origin_obj, origin_obj['pts'], curve_segments, is_closed)
            new_objs.extend(split_objs if split_objs else [obj])

        return new_objs

    def get_curve_segments_roadedge(self, pts, cos_thresh, curve_segment_thresh, is_closed, index_remap_list):
        curve_segments = []
        center_segment = []
        start_id = -1
        non_curve_id = 0
        turning_cos_angles, norms, vectors = self.calculate_turning_cos_angles(pts, is_closed)
        consecutive_lens = norms[:-1] + norms[1:]

        if is_closed:
            min_turning_cos = np.max(turning_cos_angles)
            if min_turning_cos < cos_thresh and np.max(norms[1:-1]) < curve_segment_thresh:
                return curve_segments
            non_curve_id = np.argmax(turning_cos_angles)
        skip_idx = None
        for i, turning_cos_angle in enumerate(np.roll(turning_cos_angles, -non_curve_id)):
            if skip_idx is not None and i < skip_idx:
                continue
            idx = (i + non_curve_id) % len(turning_cos_angles)
            # if right angle point, split in current point
            if start_id < 0 and np.abs(turning_cos_angle) < 0.27:  # 75~105
                # avoid unmarked items
                if idx + 2 < len(turning_cos_angles):
                    curr_vector = vectors[idx]
                    nn_vector = vectors[idx + 2]
                    angle = calculate_angle_between_vectors(curr_vector, nn_vector, return_0_90=False)
                    if angle < 10 and norms[idx + 1] < 0.5:  # current vector and next next vector is parallel
                        skip_idx = idx + 2  # skip next
                        continue
                center_segment.append(idx)
                continue

            if start_id < 0 and (turning_cos_angle < cos_thresh or consecutive_lens[idx] < 4):
                # find start point
                start_id = idx
                # if index is end continue
                roll_pts = np.roll(pts, -non_curve_id, axis=0)

                if i + 1 >= len(turning_cos_angles):
                    start_id = -1
                    continue

                current_vector = roll_pts[i] - roll_pts[i - 1]
                current_vector_norm = np.linalg.norm(current_vector, axis=-1)
                next_vector = roll_pts[i + 1:] - roll_pts[i]
                next_vector_norm = np.linalg.norm(next_vector, axis=-1)
                cos_res = np.sum(current_vector * next_vector, axis=-1) / (
                        current_vector_norm * next_vector_norm + 1e-6).clip(min=1e-6)
                nearest_idx = np.argmin(np.abs(cos_res))
                idx = (i + 1 + nearest_idx + non_curve_id) % len(turning_cos_angles)

                # find by next 
                search_idx = None
                for j in range(i + 1, len(turning_cos_angles)):
                    turning_cos_angle_curr = np.roll(turning_cos_angles, -non_curve_id)[j]
                    origin_idx_j = (j + non_curve_id) % len(turning_cos_angles)
                    if turning_cos_angle_curr >= cos_thresh and norms[origin_idx_j + 1] >= curve_segment_thresh - 1:
                        search_idx = j
                        break
                # use nearest split point as next split point
                if search_idx is not None:
                    idx = (min(search_idx, i + 1 + nearest_idx) + non_curve_id) % len(turning_cos_angles)

                if start_id < idx:
                    center_id = (start_id + idx) // 2

                    if norms[start_id] < curve_segment_thresh:
                        curve_pts = pts[max(start_id - 1, 0):idx + 1]
                    else:
                        curve_pts = pts[start_id:idx + 1]

                else:
                    center_id = ((start_id + idx + len(turning_cos_angles)) // 2) % len(turning_cos_angles)

                    if norms[start_id] < curve_segment_thresh:
                        curve_pts = np.concatenate([pts[max(start_id - 1, 0):], pts[:idx + 1]])
                    else:
                        curve_pts = np.concatenate([pts[start_id:], pts[:idx + 1]])

                curvature, _, curvature_len = fit_circle(curve_pts)

                # skip to next split point, whaterever the curvature is splited
                if search_idx is not None:
                    skip_idx = min(search_idx, i + 1 + nearest_idx)
                else:
                    skip_idx = i + 1 + nearest_idx

                # if curvature is small or inf, or the curve is too short, skip
                if curvature < 0.2 or np.isinf(curvature) or len(curve_pts) < 3 \
                        or curvature_len < 1 or curvature_len > 30:
                    start_id = -1
                    continue

                # cal split in center or two sides
                if norms[start_id] < curve_segment_thresh:
                    if is_closed:
                        angle1 = calculate_angle_between_vectors(pts[start_id - 1] - pts[start_id - 2],
                                                                 pts[(idx + 1) % len(turning_cos_angles)] - pts[idx],
                                                                 return_0_90=False)
                    else:
                        if start_id - 2 < 0 or idx + 1 >= len(turning_cos_angles):
                            angle1 = 180
                        else:
                            angle1 = calculate_angle_between_vectors(pts[start_id - 1] - pts[start_id - 2],
                                                                     pts[idx + 1] - pts[idx], return_0_90=False)
                else:
                    if is_closed:
                        angle1 = calculate_angle_between_vectors(pts[start_id] - pts[start_id - 1],
                                                                 pts[(idx + 1) % len(turning_cos_angles)] - pts[idx],
                                                                 return_0_90=False)
                    else:
                        if start_id - 1 < 0 or idx + 1 >= len(turning_cos_angles):
                            angle1 = 180
                        else:
                            angle1 = calculate_angle_between_vectors(pts[start_id] - pts[start_id - 1],
                                                                     pts[idx + 1] - pts[idx], return_0_90=False)
                # if angle1 < 160, split in center
                if_split_center = angle1 < 160

                # filter parallel line error split
                if angle1 < 10:
                    start_id = -1
                    continue

                if if_split_center:
                    center_segment.append(center_id)
                else:
                    center_segment.extend([start_id, idx])

                start_id = -1
        # convert split point to [start, end] format
        if len(center_segment) > 0:
            if len(center_segment) == 1 and is_closed:
                return curve_segments
            if len(center_segment) == 1:
                curve_segments.append((index_remap_list[center_segment[0]], len(pts)))
            else:
                for center_index in range(len(center_segment) - 1):
                    curve_segments.append((index_remap_list[center_segment[center_index]],
                                           index_remap_list[center_segment[center_index + 1]]))
        return curve_segments

    def is_curve(self, pts, curve_segment_thresh):
        _, norms, _ = self.calculate_turning_cos_angles(pts, False)
        return np.max(norms[1:-1]) < curve_segment_thresh

    def calculate_turning_cos_angles(self, pts, is_closed):
        if is_closed:
            pts = np.vstack([pts[-1], pts, pts[0]])
        v = np.diff(pts, axis=0)
        dot_products = np.sum(v[:-1] * v[1:], axis=1)
        norms = np.linalg.norm(v, axis=1)
        cos_angles = dot_products / (norms[:-1] * norms[1:]).clip(min=1e-6)
        if not is_closed:
            cos_angles = np.pad(cos_angles, (1, 1), 'constant', constant_values=1)
            norms = np.pad(norms, (1, 1), 'constant', constant_values=np.inf)
            vectors = np.pad(v, ((1, 0), (0, 0)), 'constant', constant_values=np.inf)
        else:
            vectors = v
        return cos_angles, norms, vectors

    def split_roadedge_object(self, obj, pts, curve_segments, is_closed):
        split_objs = []
        if is_closed:
            start = curve_segments[-1][1]
        else:
            start = 0
        for seg_index, curve_segment in enumerate(curve_segments):
            new_obj = self.create_split_objects(obj, pts, start, curve_segment[0] + 1, roadedge_flag=True)
            if new_obj is not None:
                split_objs.append(new_obj)
                start = curve_segment[0]
            split_obj = self.create_split_objects(obj, pts, start, curve_segment[1] + 1, roadedge_flag=True)
            if split_obj is not None:
                split_objs.append(split_obj)
                start = curve_segment[1]

        if not is_closed and start < len(pts) - 1:
            new_obj = self.create_split_objects(obj, pts, start, len(pts), roadedge_flag=True)
            if new_obj is not None:
                split_objs.append(new_obj)
        split_objs = [obj for obj in split_objs if len(obj['pts']) >= 2]

        return split_objs

    def create_split_objects(self, obj, pts, start, end, roadedge_flag=False):
        if start == end and roadedge_flag:
            return None
        split_pts = pts[start:end] if start < end else np.vstack([pts[start:], pts[:end]])
        if len(split_pts) < 2:
            return None
        new_obj = copy.deepcopy(obj)
        new_obj['pts'] = split_pts
        category_id = get_category_id(obj['category'], self.category_dict)
        if category_id in self.point_level_attribute_dict:
            for attribute in self.point_level_attribute_dict[category_id]:
                new_obj[attribute] = obj[attribute][start:end] if start < end else np.concatenate(
                    [obj[attribute][start:], obj[attribute][:end]])
        return new_obj

    def filter_by_region(self, objs, ratio_thresh, length_thresh, filter_by_ratio_list, filter_by_length_list):
        vcs_polygon = Polygon([(self.front, self.left), (self.front, self.right),
                               (self.back, self.right), (self.back, self.left)])
        new_objs = []
        for obj in objs:
            pts = obj['pts']
            if obj['category'] in filter_by_ratio_list:
                obj_polygon = Polygon(pts).buffer(0)
                if obj_polygon.area > 0 and obj_polygon.intersection(
                        vcs_polygon).area / obj_polygon.area > ratio_thresh:
                    new_objs.append(obj)
            elif obj['category'] in filter_by_length_list:
                obj_polygon = Polygon(pts).buffer(0)
                inter = obj_polygon.intersection(vcs_polygon)
                if isinstance(inter, Polygon) and inter.length > length_thresh:
                    obj['pts'] = np.array(inter.exterior.coords)
                    new_objs.append(obj)
            else:
                filtered_pts = self.filter_polyline_by_region(pts)
                new_objs.extend([{**obj, 'pts': segment} for segment in filtered_pts if get_length(segment) >= 0.1])
        return new_objs

    def filter_polyline_by_region(self, pts):
        in_range = (self.back < pts[:, 0]) & (pts[:, 0] < self.front) & \
                   (self.right < pts[:, 1]) & (pts[:, 1] < self.left)

        changes = np.diff(in_range.astype(np.int32))
        start_indices = np.where(changes == 1)[0] + 1
        end_indices = np.where(changes == -1)[0] + 1
        if in_range[0]:
            start_indices = np.insert(start_indices, 0, 0)
        if in_range[-1]:
            end_indices = np.append(end_indices, len(pts))

        region_edges = np.array([
            [self.back, self.right, self.front, self.right],
            [self.front, self.right, self.front, self.left],
            [self.front, self.left, self.back, self.left],
            [self.back, self.left, self.back, self.right]
        ])
        filtered_segments = []
        for start, end in zip(start_indices, end_indices):
            segment = pts[start:end]
            if len(segment) < 1:
                continue
            if start > 0:
                prev = start - 1
                intersections = self.line_intersections(pts[prev], pts[start], region_edges)
                if intersections:
                    segment = np.vstack((max(intersections, key=lambda x: np.linalg.norm(x - pts[start])), segment))
            if end < len(pts):
                prev = end - 1
                intersections = self.line_intersections(pts[prev], pts[end], region_edges)
                if intersections:
                    segment = np.vstack((segment, max(intersections, key=lambda x: np.linalg.norm(x - pts[prev]))))
            filtered_segments.append(segment)

        for i in range(len(pts) - 1):
            if not in_range[i] and not in_range[i + 1]:
                segment = pts[i:i + 2]
                intersections = self.line_intersections(segment[0], segment[1], region_edges)
                if len(intersections) > 1:
                    intersections = sorted(intersections, key=lambda x: np.linalg.norm(x - segment[0]))
                    intersections = np.array([intersections[0], intersections[-1]])
                    filtered_segments.append(intersections)

        return filtered_segments

    def line_intersections(self, p1, p2, edges):
        intersections = []
        for edge in edges:
            p3, p4 = edge[:2], edge[2:]
            if ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4):
                cross1 = (p3[0] - p1[0]) * (p1[1] - p2[1]) - (p3[1] - p1[1]) * (p1[0] - p2[0])
                cross2 = (p3[0] - p4[0]) * (p1[1] - p2[1]) - (p3[1] - p4[1]) * (p1[0] - p2[0])
                if abs(cross2) >= 1e-6:
                    t = cross1 / cross2
                    intersections.append([p3[0] + t * (p4[0] - p3[0]), p3[1] + t * (p4[1] - p3[1])])

        return intersections

    def filter_roadedge_occ(self, objs, white_list, hard_config, enable_visibility, anchor_points):
        roadedge_objs = [obj for obj in objs if obj["category"] == 'roadedge']
        segments = []
        for obj in roadedge_objs:
            obj["occ_flag"] = True
            pts = obj["pts"]
            if not enable_visibility:
                valid_idxs = np.where(pts[:, -1] >= 1)[0]
                segments.append(np.hstack([pts[valid_idxs, :2], pts[valid_idxs + 1, :2]]))
            else:
                segments.append(np.hstack([pts[:-1, :2], pts[1:, :2]]))

        if len(segments) == 0:
            return objs
        segments = np.vstack(segments)

        # refine anchor_points to make sure pts within roadedges ranges
        origin_pts = refine_occ_anchor_points(segments, anchor_points)
        if len(origin_pts) == 0:
            return objs

        # remove instance segments behind closed curb
        for obj in objs:
            if len(obj["pts"]) < 2 or obj["category"] in white_list:
                continue
            occ_flag = obj.get("occ_flag", False)
            hard_flag = obj["category"] in hard_config
            thresh = hard_config.get(obj["category"], 1)
            obj["pts"] = disable_occlusion(
                segments, obj["pts"], origin_pts, occ_flag, hard_flag, thresh, enable_visibility
            )
        return objs

    def attribute_instance_to_point(self, objs):
        if len(self.point_level_attribute_dict) < 1:
            return objs

        for obj in objs:
            num_pts = obj['pts'].shape[0]
            category_id = get_category_id(obj['category'], self.category_dict)
            if category_id >= 0 and category_id in self.point_level_attribute_dict:
                for attribute in self.point_level_attribute_dict[category_id]:
                    if isinstance(obj[attribute], str):
                        obj[attribute] = np.full(num_pts, obj[attribute], dtype=object)
                    elif isinstance(obj[attribute], np.ndarray):
                        obj[attribute] = np.tile(obj[attribute][None], (num_pts,) + (1,) * (obj[attribute].ndim))
                    else:
                        obj[attribute] = np.full(num_pts, obj[attribute])
        return objs

    def merge_nearby(self, objs, merge_list, dist_delta, dist_max_delta, circle_thresh, curve_segment_thresh):
        objs_to_merge = []
        new_objs = []
        for obj in objs:
            if obj['category'] in merge_list and not is_circle(obj, circle_thresh) and not self.is_curve(obj['pts'],
                                                                                                         curve_segment_thresh):
                objs_to_merge.append(obj)
            else:
                new_objs.append(obj)

        if len(objs_to_merge) < 2:
            return objs

        start_end_pts = np.array([[obj['pts'][0], obj['pts'][-1]] for obj in objs_to_merge])
        dists = np.linalg.norm(start_end_pts[:, None, :, None] - start_end_pts[None, :, None], axis=-1)
        warp_obj_dict = {i: WrapperObject(obj, (i, 0), (i, 1)) for i, obj in enumerate(objs_to_merge)}

        for i in range(len(objs_to_merge)):
            for j in range(i + 1, len(objs_to_merge)):
                warp_obj_i, warp_obj_j = warp_obj_dict[i], warp_obj_dict[j]
                if warp_obj_i.obj['category'] != warp_obj_j.obj['category']:
                    continue
                min_dist = np.min(dists[i, j])
                k, l = np.unravel_index(np.argmin(dists[i, j]), dists[i, j].shape)
                if min_dist >= dist_delta or dists[i, j, 1 - k, 1 - l] < dist_max_delta:
                    continue
                start, end = None, None
                if warp_obj_i.ids[0][0] == i and warp_obj_i.ids[0][1] == k:
                    start = 0
                    vec1 = warp_obj_i.obj['pts'][1] - warp_obj_i.obj['pts'][0]
                elif warp_obj_i.ids[-1][0] == i and warp_obj_i.ids[-1][1] == k:
                    start = -1
                    vec1 = warp_obj_i.obj['pts'][-2] - warp_obj_i.obj['pts'][-1]
                if warp_obj_j.ids[0][0] == j and warp_obj_j.ids[0][1] == l:
                    end = 0
                    vec2 = warp_obj_j.obj['pts'][0] - warp_obj_j.obj['pts'][1]
                elif warp_obj_j.ids[-1][0] == j and warp_obj_j.ids[-1][1] == l:
                    end = -1
                    vec2 = warp_obj_j.obj['pts'][-1] - warp_obj_j.obj['pts'][-2]
                cos_value = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)).clip(min=1e-6)
                if start is not None and end is not None and cos_value > 0.25:
                    self._merge_objects(warp_obj_i, warp_obj_j, start, end)
                    for s in warp_obj_j.ids:
                        warp_obj_dict[s[0]] = warp_obj_i

        new_objs.extend([warp_obj.obj for warp_obj in set(warp_obj_dict.values())])
        return new_objs

    def _merge_objects(self, obj1, obj2, start, end):
        inverse_1, inverse_2 = start == 0, end == -1
        obj1.ids = (obj1.ids[::-1] if inverse_1 else obj1.ids) + (obj2.ids[::-1] if inverse_2 else obj2.ids)

        pts_1 = obj1.obj['pts'][::-1] if inverse_1 else obj1.obj['pts']
        pts_2 = obj2.obj['pts'][::-1] if inverse_2 else obj2.obj['pts']
        obj1.obj['pts'] = np.concatenate([pts_1, pts_2], axis=0)

        category_id = get_category_id(obj1.obj['category'], self.category_dict)
        if category_id in self.point_level_attribute_dict:
            for attribute in self.point_level_attribute_dict[category_id]:
                attr_1 = obj1.obj[attribute][::-1] if inverse_1 else obj1.obj[attribute]
                attr_2 = obj2.obj[attribute][::-1] if inverse_2 else obj2.obj[attribute]
                obj1.obj[attribute] = np.concatenate([attr_1, attr_2], axis=0)

    def filter_short_curve(self, objs, length_thresh):
        new_objs = []
        for obj in objs:
            pts = obj["pts"]
            total_length = get_length(pts)
            if total_length < length_thresh[obj['category']]:
                continue
            new_objs.append(obj)
        return new_objs

    def ensure_clockwise_order(self, objs, ignore_list):
        """
        Ensure that the polygon vertices are in a clockwise order.
        """
        for obj in objs:
            if obj['category'] in ignore_list:
                continue
            pts = obj["pts"]
            if np.linalg.norm(pts[0] - pts[-1]) < 0.01:
                if not is_clockwise(pts):
                    obj["pts"] = pts[::-1]
        return objs

    def nms(self, objs):
        for obj in objs:
            obj['length'] = get_length(obj['pts'])
        objs = map_nms(objs, self.map_nms_param, conf_score_key='length')
        return objs

    def convert_polygon_to_polyline(self, objs):
        for obj in objs:
            pts = obj['pts']
            category = obj['category']

            if category == 'arrow':
                self._convert_arrow(obj, pts)
                self._update_attributes(obj, category)
            elif category == 'crosswalk':
                self._convert_crosswalk(obj, pts)
                self._update_attributes(obj, category)

        return objs

    def _convert_arrow(self, obj, pts):
        assert pts.shape[0] == 5, "Arrow should have 5 points"
        start_pt = (pts[4] + pts[3]) / 2
        end_pt = (pts[1] + pts[2]) / 2
        obj['pts'] = np.stack([start_pt, end_pt])

    def _convert_crosswalk(self, obj, pts):
        rect = cv2.minAreaRect(pts.astype(np.float32))
        box_points = cv2.boxPoints(rect)
        edges = np.diff(box_points[:3], axis=0)
        edges_length = np.linalg.norm(edges, axis=1)
        short_edge_index = np.argmin(edges_length)

        pt0 = (box_points[short_edge_index] + box_points[short_edge_index + 1]) / 2
        pt1 = (box_points[short_edge_index + 2] + box_points[(short_edge_index + 3) % 4]) / 2

        obj['pts'] = np.vstack([pt0, pt1])
        obj['wide'] = np.full(2, edges_length[short_edge_index])

    def _update_attributes(self, obj, category):
        category_id = get_category_id(category, self.category_dict)
        if category_id in self.point_level_attribute_dict:
            for attribute in self.point_level_attribute_dict[category_id]:
                obj[attribute] = obj[attribute][:2]

    def merge_crosswalk(self, objs):
        area_ratio_thresh, distance_thresh = 0.3, 4.0
        non_crosswalks = [obj for obj in objs if obj['category'] != 'crosswalk']
        crosswalks = [obj for obj in objs if obj['category'] == 'crosswalk']

        if len(crosswalks) < 2:
            return objs

        category_id = get_category_id('crosswalk', self.category_dict)

        while True:
            for i, current in enumerate(crosswalks):
                current_poly = Polygon(current['pts']).buffer(0)
                for j in range(i + 1, len(crosswalks)):
                    other = crosswalks[j]
                    other_poly = Polygon(other['pts']).buffer(0)

                    if current_poly.distance(other_poly) < distance_thresh:
                        potential_merge = current_poly.union(other_poly).buffer(0)
                        merged_points = get_all_points(potential_merge).astype(np.float32)
                        merged_rect = cv2.minAreaRect(merged_points)

                        area_ratio = abs(cv2.contourArea(cv2.boxPoints(merged_rect)) - potential_merge.area) / (
                                potential_merge.area + 1e-6)

                        if area_ratio < area_ratio_thresh:
                            merged_obj = {
                                **current,
                                'pts': merged_points,
                                'wide': np.concatenate([current['wide'], other['wide']])
                            }

                            if category_id in self.point_level_attribute_dict:
                                for attribute in self.point_level_attribute_dict[category_id]:
                                    merged_obj[attribute] = np.concatenate([current[attribute], other[attribute]])

                            crosswalks[i] = merged_obj
                            crosswalks.pop(j)
                            break
                else:
                    continue
                break
            else:
                break

        return non_crosswalks + crosswalks

    def remove_side_curve(self, objs, curve_ratio_thresh, total_thresh, angle_cos_thresh, curve_segment_thresh,
                          remove_list):
        for obj in objs:
            if obj['category'] not in remove_list or len(obj['pts']) < 3:
                continue
            pts = obj['pts']
            total_length = get_length(pts)
            if total_length < total_thresh:
                continue
            curve_thresh = max(total_length * curve_ratio_thresh, curve_segment_thresh)
            turning_cos_angles, norms, _ = self.calculate_turning_cos_angles(pts, False)
            consecutive_lens = norms[:-1] + norms[1:]
            seg_lengths = norms[1:-1]
            acc_seg_lengths = np.cumsum(seg_lengths)
            start, end = 0, len(pts)
            idx = bisect.bisect_right(acc_seg_lengths, curve_thresh)
            start_cos_curve_ids = np.where(turning_cos_angles[:idx + 1] < angle_cos_thresh)[0]
            start_len_curve_ids = np.where(consecutive_lens[:idx + 1] < curve_segment_thresh)[0]
            if len(start_cos_curve_ids) > 0:
                start = start_cos_curve_ids[-1]
            if len(start_len_curve_ids) > 0:
                start = max(start, start_len_curve_ids[-1])
            inverse_seg_lengths = seg_lengths[::-1]
            inverse_turning_cos_angles = turning_cos_angles[::-1]
            inverse_consecutive_lens = consecutive_lens[::-1]
            inverse_acc_seg_lengths = np.cumsum(inverse_seg_lengths)
            idx = bisect.bisect_right(inverse_acc_seg_lengths, curve_thresh)
            end_cos_curve_ids = np.where(inverse_turning_cos_angles[:idx + 1] < angle_cos_thresh)[0]
            end_len_curve_ids = np.where(inverse_consecutive_lens[:idx + 1] < curve_segment_thresh)[0]
            if len(end_cos_curve_ids) > 0:
                end = -end_cos_curve_ids[-1]
            if len(end_len_curve_ids) > 0:
                end = min(end, -end_len_curve_ids[-1])
            if start != 0 or end != len(pts):
                obj['pts'] = pts[start: end]
                category_id = get_category_id(obj['category'], self.category_dict)
                if category_id in self.point_level_attribute_dict:
                    for attribute in self.point_level_attribute_dict[category_id]:
                        obj[attribute] = obj[attribute][start: end]
        return objs

    def assign_diversion(self, objs, dist_thresh):
        category_id = get_category_id('diversion', self.category_dict)
        diversion_objs = [obj for obj in objs if obj['category'] == 'diversion']
        if len(diversion_objs) < 1:
            return objs
        lane_objs = [obj for obj in objs if obj['category'] == 'lane' and 'solid' in obj['type']]
        if len(lane_objs) > 0:
            for lane_obj in lane_objs:
                lane_pts = lane_obj['pts']
                for diversion_obj in diversion_objs:
                    diversion_pts = diversion_obj['pts']
                    dist = dist_pt2line(lane_pts, diversion_pts[:1], diversion_pts[1:])
                    dist = dist.min(axis=-1)
                    lane_obj['func'][dist < dist_thresh] = 'diversion'
        if category_id < 0:
            objs = [obj for obj in objs if obj['category'] != 'diversion']
        return objs

    def bind_to_slot(self, objs):
        rod_objs = [obj for obj in objs if obj['category'] == 'rod']
        slot_objs = [obj for obj in objs if obj['category'] == 'slot']
        lock_objs = [obj for obj in objs if obj['category'] == 'lock']
        bind_objs = [obj for obj in objs if obj['category'] not in ['rod', 'lock']]

        if not slot_objs or (not rod_objs and not lock_objs):
            return bind_objs

        lock_polygons = [Polygon(lock_obj['pts']) for lock_obj in lock_objs]
        for slot_obj in slot_objs:
            slot_polygon = Polygon(slot_obj['pts'])
            slot_polygon_buffer = slot_polygon.buffer(0.05)
            rods_in_slot = [
                rod for rod in rod_objs
                if slot_polygon_buffer.contains(Point(rod['pts'][0])) and slot_polygon_buffer.contains(
                    Point(rod['pts'][1]))
            ]
            if len(rods_in_slot) > 0:
                slot_obj['rod'] = 'Y'
                if len(rods_in_slot) > 1:
                    rod_pts = np.concatenate([rod_obj['pts'] for rod_obj in rods_in_slot], axis=0)
                    dists = np.linalg.norm(rod_pts[:, None] - rod_pts[None], axis=-1)
                    k, l = np.unravel_index(np.argmax(dists), dists.shape)
                    pts = np.array([rod_pts[k], rod_pts[l]])
                else:
                    pts = rods_in_slot[0]['pts']
                if np.linalg.norm(pts[0] - slot_obj['pts'][0]) > np.linalg.norm(pts[1] - slot_obj['pts'][0]):
                    pts = pts[::-1]
            else:
                slot_obj['rod'] = 'N'
                pts = np.zeros((2, 2), dtype=np.float32) + np.inf
            slot_obj['rod_pt'] = pts

            for lock_obj, lock_polygon in zip(lock_objs, lock_polygons):
                if slot_polygon_buffer.contains(lock_polygon):
                    slot_obj['lock'] = 'Y'
                    pts = np.mean(lock_obj['pts'][:4], axis=0)
                    lock_open = lock_obj['type']
                    break
            else:
                slot_obj['lock'] = 'N'
                pts = np.zeros((2), dtype=np.float32) + np.inf
                lock_open = 'U'
            slot_obj['lock_pt'] = pts
            slot_obj['lock_open'] = lock_open

        return bind_objs

    def get_visibility(self, objs, extra_args):
        obstacle_objs = extra_args['obstacle_objs']
        obs_category_filter = ['Car', 'Van', 'Bus', 'Truck', 'Construction', 'Cyclist', 'BigMot', 'Tricycle',
                               'Pedestrian']
        obs_objs = []
        for obj in obstacle_objs:
            if obj["category"] not in obs_category_filter:
                continue
            obs_objs.append(obj)
        calibration = extra_args['calibration']
        frame_idx = extra_args['frame_idx']

        for camera_name in ['camera_front']:
            calib = calibration[camera_name]
            dim = calib['intrinsic'].dim()
            is_fisheye = 'fisheye' in camera_name
            if dim == 2:
                intrinsic = calib['intrinsic'].squeeze(0).detach().cpu().numpy()
                extrinsic = calib['extrinsic'].squeeze(0).detach().cpu().numpy()
                if is_fisheye:
                    distCoeffs = calib['distCoeffs'].detach().cpu().numpy()
                else:
                    distCoeffs = calib['distCoeffs'].squeeze(0).detach().cpu().numpy()
                img = extra_args['image'][camera_name]
            else:
                intrinsic = calib['intrinsic'][frame_idx].squeeze(0).detach().cpu().numpy()
                extrinsic = calib['extrinsic'][frame_idx].squeeze(0).detach().cpu().numpy()
                if is_fisheye:
                    distCoeffs = calib['distCoeffs'][frame_idx].detach().cpu().numpy()
                else:
                    distCoeffs = calib['distCoeffs'][frame_idx].squeeze(0).detach().cpu().numpy()
                img = extra_args['image'][camera_name][frame_idx].unsqueeze(0)
            img_shape = img.shape
            pv_mask = np.zeros((img_shape[2], img_shape[3]), dtype=np.uint8)

            # get obstacle mask
            for obj in obs_objs:
                X, Y, Z = obj["location"]
                H, W, L = obj["dimension"]
                yaw = obj["yaw"]
                box = Box3d(X, Y, Z, L, W, H, yaw)
                pts = box.corners
                pad = np.ones((1, pts.shape[1]), dtype=pts.dtype)
                pts = np.concatenate([pts, pad], axis=0)
                proj_pts, valid_pts = project_bev_to_image(pts, intrinsic, extrinsic, distCoeffs, img_shape[2],
                                                           img_shape[3], is_fisheye=is_fisheye, is_grid=False)
                pv_mask = self.fill_obs(pv_mask, 255, proj_pts, valid_pts)

            # set visibility=0 if map points are occluded by obstacles
            for idx, obj in enumerate(objs):
                obj['visibility'] = [1] * obj['pts'].shape[0]
                pts = obj["pts"][:, :2]
                vis_pts = np.concatenate(
                    [pts, np.zeros((pts.shape[0], 1), dtype=pts.dtype), np.ones((pts.shape[0], 1), dtype=pts.dtype)],
                    axis=-1).T
                proj_pts, valid_pts = project_bev_to_image(vis_pts, intrinsic, extrinsic, distCoeffs, img_shape[2],
                                                           img_shape[3], is_fisheye=is_fisheye, is_grid=False)
                for i, pt in enumerate(proj_pts):
                    if valid_pts[i]:
                        x = int(pt[0])
                        y = int(pt[1])
                        if pv_mask[y][x] == 255:
                            obj['visibility'][i] = 0
        return objs

    def remove_invisibility(self, objs, thre):
        new_objs = []
        occ_objs = []
        for obj in objs:
            if obj['pts'].shape[1] < 3:
                new_objs.append(obj)
            elif np.sum(obj['pts'][:, 2] == 1.0) >= thre:
                obj["visibility"] = list(np.bitwise_and(np.array(obj["visibility"]), (obj["pts"][:, 2] == 1.0)))
                obj["pts"] = obj["pts"][:, :2]
                new_objs.append(obj)
            else:
                obj["visibility"] = list(np.bitwise_and(np.array(obj["visibility"]), (obj["pts"][:, 2] == 1.0)))
                obj["pts"] = obj["pts"][:, :2]
                occ_objs.append(obj)
        return new_objs, occ_objs

    def sort_by_invisibility(self, objs):
        objs = sorted(objs, key=lambda i: np.mean(i['visibility']), reverse=True)
        return objs

    def fill_map(self, mask, idx, proj_pts, valid_pts, linewidth=1):
        for j in range(len(proj_pts) - 1):
            if valid_pts[j] and valid_pts[j + 1]:
                cv2.line(mask, (int(proj_pts[j, 0]), int(proj_pts[j, 1])),
                         (int(proj_pts[j + 1, 0]), int(proj_pts[j + 1, 1])), color=idx, thickness=linewidth)
        return mask

    def fill_obs(self, mask, idx, proj_pts, valid_pts):
        if np.sum(valid_pts) == 8:
            cv2.fillPoly(mask, pts=[np.array([proj_pts[0], proj_pts[1], proj_pts[2], proj_pts[3]], dtype=np.int32)],
                         color=idx)
            cv2.fillPoly(mask, pts=[np.array([proj_pts[4], proj_pts[5], proj_pts[6], proj_pts[7]], dtype=np.int32)],
                         color=idx)
            cv2.fillPoly(mask, pts=[np.array([proj_pts[0], proj_pts[1], proj_pts[5], proj_pts[4]], dtype=np.int32)],
                         color=idx)
            cv2.fillPoly(mask, pts=[np.array([proj_pts[3], proj_pts[2], proj_pts[6], proj_pts[7]], dtype=np.int32)],
                         color=idx)
            cv2.fillPoly(mask, pts=[np.array([proj_pts[0], proj_pts[4], proj_pts[7], proj_pts[3]], dtype=np.int32)],
                         color=idx)
            cv2.fillPoly(mask, pts=[np.array([proj_pts[1], proj_pts[5], proj_pts[6], proj_pts[2]], dtype=np.int32)],
                         color=idx)
        return mask

    def resample_pts(self, objs):
        new_objs = []
        for obj in objs:
            pts = obj["pts"]
            if obj['category'] in self.key_point_config:
                key_point_ids = self.key_point_config[obj['category']]['ids']
                category_id = get_category_id(obj['category'], self.category_dict)
                num_key_point = len(key_point_ids)
                sampled_pts = []
                nearest_idx = []
                for idx in range(num_key_point - 1):
                    num_pt = key_point_ids[idx + 1] - key_point_ids[idx] + 1
                    sub_sampled_pts, sub_nearest_idx = sample_points(pts[idx: idx + 2], num_pt)
                    if sub_sampled_pts is None:
                        continue
                    if idx == num_key_point - 2:
                        sampled_pts.append(sub_sampled_pts)
                        nearest_idx.append(sub_nearest_idx + idx)
                    else:
                        sampled_pts.append(sub_sampled_pts[:-1])
                        nearest_idx.append(sub_nearest_idx[:-1] + idx)
                sampled_pts = np.concatenate(sampled_pts, axis=0)
                nearest_idx = np.concatenate(nearest_idx, axis=0)
                if category_id in self.point_level_attribute_dict:
                    for attribute in self.point_level_attribute_dict[category_id]:
                        obj[attribute] = obj[attribute][nearest_idx]
            else:
                sampled_pts, nearest_idx = sample_points(pts, self.num_pts_per_polyline[-1])
                if sampled_pts is None:
                    continue

                category_id = get_category_id(obj['category'], self.category_dict)
                if category_id in self.point_level_attribute_dict:
                    for attribute in self.point_level_attribute_dict[category_id]:
                        obj[attribute] = obj[attribute][nearest_idx]

                if obj["category"] in ['diversion', 'noparking', 'lock']:
                    sampled_pts[-1] = sampled_pts[0]
                    if category_id in self.point_level_attribute_dict:
                        for attribute in self.point_level_attribute_dict[category_id]:
                            obj[attribute][-1] = obj[attribute][0]

            obj['pts'] = sampled_pts
            new_objs.append(obj)
        return new_objs

    def filter_front_objs(self, objs):
        new_objs = []
        res_objs = []
        for obj in objs:
            if np.all(obj["pts"][:, 0] > 0):
                new_objs.append(obj)
            else:
                res_objs.append(obj)

        return new_objs, res_objs

    def filter_by_category(self, objs, filter_dict):
        new_objs = []
        res_objs = []
        for obj in objs:
            if obj["category"] in filter_dict:
                if isinstance(obj["type"], np.ndarray):
                    values, counts = np.unique(obj["type"], return_counts=True)
                    curr_type = values[np.argmax(counts)]
                else:
                    curr_type = obj["type"]
                if filter_dict[obj["category"]]["type"] is None:
                    new_objs.append(obj)
                elif curr_type in filter_dict[obj["category"]]["type"]:
                    new_objs.append(obj)
                else:
                    res_objs.append(obj)
            else:
                res_objs.append(obj)
        return new_objs, res_objs

    def filter_horizon_lane_roadedge(self, objs, angle_thresh, nums_thresh):
        new_objs = []
        res_objs = []

        roadedge_lane_objs = []
        for obj in objs:
            if obj['category'] in ['lane', 'roadedge']:
                roadedge_lane_objs.append(obj)
            else:
                res_objs.append(obj)

        if len(roadedge_lane_objs) >= 1:
            # concat as ndarray n x 29 x 2
            vectors = []
            for obj in roadedge_lane_objs:
                pts = obj["pts"]
                vectors.append(pts[1:, :2] - pts[:-1, :2])
            vectors = np.stack(vectors, axis=0)
            # cal degree of x axis
            norm = np.linalg.norm(vectors, axis=-1)
            vy = vectors[:, :, 1]
            cos_theta = np.clip(vy / norm, -1.0, 1.0)
            theta_rad = np.arccos(cos_theta)
            theta_deg = np.degrees(theta_rad)
            theta_deg = np.minimum(theta_deg, 180 - theta_deg)
            # filter horizon objs
            valid_mask = theta_deg < angle_thresh  # n x 29
            valid_mask = valid_mask.sum(axis=-1) > nums_thresh
            horizon_indexes = np.where(valid_mask)[0].tolist()
            vertival_indexes = np.where(~valid_mask)[0].tolist()
            # front horizon roadedge and lane 
            new_objs.extend([roadedge_lane_objs[index] for index in horizon_indexes])
            vertical_objs = [roadedge_lane_objs[index] for index in vertival_indexes]
            res_objs = vertical_objs + res_objs

        return new_objs, res_objs

    def filter_by_roi(self, objs, roi_box):
        new_objs = []
        res_objs = []
        for obj in objs:
            pts = obj['pts']
            roi_mask = np.logical_and(pts[:, :2] < roi_box[0], pts[:, :2] > roi_box[1])
            if np.any(np.all(roi_mask, axis=-1)):
                new_objs.append(obj)
            else:
                res_objs.append(obj)
        return new_objs, res_objs

    def collect_by_category(self, objs, category_dict):
        for obj in objs:
            if obj['category'] in category_dict:
                category_dict[obj['category']].append(obj)

        return category_dict

    def sort_lane_by_need(self, category_dict):
        # lane objs
        lane_objs = category_dict['lane']
        # prior solid yellow lane
        solid_yellow_lane = []
        res_lane_objs = []
        for obj in lane_objs:
            mask = np.logical_and(obj['type'] == 'solid', obj['color'] == 'yellow')
            if np.any(mask):
                solid_yellow_lane.append(obj)
            else:
                res_lane_objs.append(obj)
        # sort by angle 
        objs_horizon, objs_horizon_res = self.filter_horizon_lane_roadedge(res_lane_objs, angle_thresh=50,
                                                                           nums_thresh=6)
        category_dict['lane'] = solid_yellow_lane + objs_horizon_res + objs_horizon

        return category_dict

    def split_u_shape(self, objs, split_list, dist_thresh, ushape_ratio, length_thresh, cos_thresh,
                      curve_segment_thresh):
        new_objs = []
        for obj in objs:
            if obj['category'] not in split_list:
                new_objs.append(obj)
                continue

            pts = obj['pts']
            start_end_dist = np.linalg.norm(pts[0, :2] - pts[-1, :2])
            total_length = get_length(pts)

            is_closed = start_end_dist < dist_thresh
            if (not is_closed and start_end_dist >= ushape_ratio * total_length) or total_length < length_thresh:
                new_objs.append(obj)
                continue

            curve_segments = self.get_curve_segments(pts, cos_thresh, curve_segment_thresh, is_closed)
            if len(curve_segments) < 1:
                new_objs.append(obj)
                continue

            split_objs = self.split_object(obj, pts, curve_segments, is_closed)
            new_objs.extend(split_objs if split_objs else [obj])

        return new_objs

    def merge_roadedges(self, objs, merge_list=['roadedge'], circle_thresh=0.35):

        objs_to_merge = []
        new_objs = []
        for obj in objs:
            if obj["category"] not in merge_list or is_circle(obj, circle_thresh):
                new_objs.append(obj)
            else:
                objs_to_merge.append(obj)

        crosswalk_polygons = []
        crosswalk_min_rect = []
        for obj in new_objs:
            if obj['category'] == 'crosswalk':
                rect = cv2.minAreaRect(obj['pts'])
                box_points = cv2.boxPoints(rect)
                crosswalk_polygons.append(Polygon(box_points))
                crosswalk_min_rect.append(rect)

        if len(objs_to_merge) < 2:
            return objs

        start_end_pts = np.array([[obj['pts'][0], obj['pts'][-1]] for obj in objs_to_merge])
        dists = np.linalg.norm(start_end_pts[:, None, :, None] - start_end_pts[None, :, None], axis=-1)
        warp_obj_dict = {i: WrapperObject(obj, (i, 0), (i, 1)) for i, obj in enumerate(objs_to_merge)}

        for i in range(len(objs_to_merge)):
            for j in range(i + 1, len(objs_to_merge)):
                warp_obj_i, warp_obj_j = warp_obj_dict[i], warp_obj_dict[j]
                if warp_obj_i.obj['category'] != warp_obj_j.obj['category']:
                    continue
                min_dist = np.min(dists[i, j])
                k, l = np.unravel_index(np.argmin(dists[i, j]), dists[i, j].shape)

                # if is circle continue
                if is_circle(warp_obj_i.obj, circle_thresh) or is_circle(warp_obj_j.obj, circle_thresh):
                    continue

                if min_dist >= 20:
                    continue
                start, end = None, None
                if warp_obj_i.ids[0][0] == i and warp_obj_i.ids[0][1] == k:
                    start = 0
                    vec1 = warp_obj_i.obj['pts'][1] - warp_obj_i.obj['pts'][0]
                    point1 = warp_obj_i.obj['pts'][0]
                elif warp_obj_i.ids[-1][0] == i and warp_obj_i.ids[-1][1] == k:
                    start = -1
                    vec1 = warp_obj_i.obj['pts'][-2] - warp_obj_i.obj['pts'][-1]
                    point1 = warp_obj_i.obj['pts'][-1]

                if warp_obj_j.ids[0][0] == j and warp_obj_j.ids[0][1] == l:
                    end = 0
                    vec2 = warp_obj_j.obj['pts'][0] - warp_obj_j.obj['pts'][1]
                    point2 = warp_obj_j.obj['pts'][0]
                elif warp_obj_j.ids[-1][0] == j and warp_obj_j.ids[-1][1] == l:
                    end = -1
                    vec2 = warp_obj_j.obj['pts'][-1] - warp_obj_j.obj['pts'][-2]
                    point2 = warp_obj_j.obj['pts'][-1]

                    # get extend line
                current_line = LineString([point1, point2])
                # get extend line vector
                vec3 = point1 - point2

                # get extend line length
                extend_line_length = np.linalg.norm(vec3)

                cos_value1 = np.dot(vec1, vec3) / (np.linalg.norm(vec1) * np.linalg.norm(vec3)).clip(min=1e-6)
                cos_value2 = np.dot(vec2, vec3) / (np.linalg.norm(vec2) * np.linalg.norm(vec3)).clip(min=1e-6)

                # extend line's direction is same as crosswalk
                cos_res = cos_value1 > 0.9 and cos_value2 > 0.9

                if start is None or end is None:
                    continue
                if len(crosswalk_polygons) > 0:
                    # cal intersection length
                    intersections_length = [current_line.intersection(crosswalk_polygon).length
                                            for crosswalk_polygon in crosswalk_polygons]

                    curr_inter_length = max(intersections_length)

                    # get crosswalk index
                    curr_crosswalk_index = intersections_length.index(curr_inter_length)

                    # cal same direction's crosswalk length
                    crosswalk_length, valid_cross = get_rect_same_dir_length(
                        crosswalk_min_rect[curr_crosswalk_index], point1, point2)

                    # extend_line in crosswalk 
                    if abs(curr_inter_length - extend_line_length) < 0.001 and cos_res and min_dist < 5:
                        self._merge_objects(warp_obj_i, warp_obj_j, start, end)
                        for s in warp_obj_j.ids:
                            warp_obj_dict[s[0]] = warp_obj_i


                    # cross_two_line cross crosswalk
                    # extend_line_length >= curr_inter_length
                    # cos_res: exntend line direction is same as crosswalk
                    # (extend_line_length - curr_inter_length) < 5 
                    # crosswalk_length < 13 crosswalk's length is less than 13
                    elif valid_cross and cos_res and (
                            extend_line_length - curr_inter_length) < 5 and crosswalk_length < 13:
                        self._merge_objects(warp_obj_i, warp_obj_j, start, end)
                        for s in warp_obj_j.ids:
                            warp_obj_dict[s[0]] = warp_obj_i
                    elif min_dist < 0.3:
                        self._merge_objects(warp_obj_i, warp_obj_j, start, end)
                        for s in warp_obj_j.ids:
                            warp_obj_dict[s[0]] = warp_obj_i
                elif min_dist < 0.3:
                    self._merge_objects(warp_obj_i, warp_obj_j, start, end)
                    for s in warp_obj_j.ids:
                        warp_obj_dict[s[0]] = warp_obj_i

        new_objs.extend([warp_obj.obj for warp_obj in set(warp_obj_dict.values())])
        return new_objs

    def rm_same_point(self, obj, dist_thresh):
        pts = obj['pts']
        pts_dist = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        valid_mask = pts_dist > dist_thresh
        valid_mask = np.pad(valid_mask, (1, 0), 'constant', constant_values=True)
        valid_mask[-1] = True
        obj['pts'] = pts[valid_mask]
        category_id = get_category_id(obj['category'], self.category_dict)
        if category_id in self.point_level_attribute_dict:
            for attribute in self.point_level_attribute_dict[category_id]:
                obj[attribute] = obj[attribute][valid_mask]
                assert len(obj['pts']) == len(obj[attribute])
        index_remap_list = np.where(valid_mask)[0]
        return obj, index_remap_list

    def set_obj_index(self, objs):
        for idx, obj in enumerate(objs):
            obj['index'] = idx
        return objs

    def rm_same_obj(self, objs_a, objs_b):
        objs_a_indices = {obj["index"] for obj in objs_a}
        new_objs = [obj for obj in objs_b if obj["index"] not in objs_a_indices]

        return new_objs


def segment_intersect(n_starts, n_ends, m_starts, m_ends, rigid, return_intersection=False):
    n_starts = n_starts[:, None]
    n_ends = n_ends[:, None]
    m_starts = m_starts[None]
    m_ends = m_ends[None]
    n_segments = n_ends - n_starts
    m_segments = m_ends - m_starts
    x_segments = n_starts - m_starts
    cross_products = np.cross(n_segments, m_segments)
    valid = cross_products != 0
    inverse_cross_products = np.zeros_like(cross_products)
    inverse_cross_products[valid] = 1.0 / cross_products[valid]
    ua = np.cross(m_segments, x_segments) * inverse_cross_products
    ub = np.cross(n_segments, x_segments) * inverse_cross_products
    if rigid:
        intersected = valid & (ua > 0) & (ua < 1) & (ub > 0) & (ub < 1)
    else:
        intersected = valid & (ua >= 0) & (ua <= 1) & (ub >= 0) & (ub <= 1)

    if return_intersection:
        intersection = n_starts + ua[..., None] * n_segments
        return intersected, intersection
    else:
        return intersected


def get_all_points(geom):
    if isinstance(geom, Polygon):
        return np.array(geom.exterior.coords)
    elif isinstance(geom, MultiPolygon):
        return np.concatenate([np.array(poly.exterior.coords) for poly in geom.geoms])
    else:
        raise ValueError(f"Unsupported geometry type: {type(geom)}")


def refine_occ_anchor_points(segments, anchor_points):
    """Refine anchor points within the range of closed segments.

    Args:
        segments: segments list of curbs.
        anchor_points: predetermined anchor points.

    Returns:
        origin_pts: refined anchor points.
    """

    # Initialize borders
    buffer = 0.1
    border_x_neg = -1e6
    border_x_pos = 1e6

    # Conditions to find relevant segments
    relevant_segments = segments[np.logical_and.reduce([
        segments[:, 1] * segments[:, 3] <= 0,
        np.abs(segments[:, 1] - segments[:, 3]) >= 1e-6
    ])]

    # Calculate intersection points with x-axis for each relevant segment
    x_2_minus_0 = relevant_segments[:, 2] - relevant_segments[:, 0]
    x_3_minus_1 = relevant_segments[:, 3] - relevant_segments[:, 1]
    x_intersections = relevant_segments[:, 0] - x_2_minus_0 * relevant_segments[:, 1] / x_3_minus_1

    # Update borders based on intersections
    border_x_neg = max(border_x_neg, np.max(x_intersections[x_intersections < 0], initial=border_x_neg))
    border_x_pos = min(border_x_pos, np.min(x_intersections[x_intersections >= 0], initial=border_x_pos))

    border_x_neg += buffer
    border_x_pos -= buffer
    # Filter and adjust anchor points based on borders
    anchor_points = np.array(anchor_points)
    refined_neg = anchor_points[anchor_points < 0]
    refined_pos = anchor_points[anchor_points >= 0]
    refined_pts = np.concatenate([
        refined_neg[refined_neg >= border_x_neg],
        refined_pos[refined_pos <= border_x_pos]
    ])
    # Add boundary points if needed
    if refined_neg.size and refined_neg.min() < border_x_neg:
        refined_pts = np.append(refined_pts, border_x_neg)
    if refined_pos.size and refined_pos.max() > border_x_pos:
        refined_pts = np.append(refined_pts, border_x_pos)

    # Construct origin points
    origin_pts = np.column_stack((refined_pts, np.zeros(refined_pts.shape[0])))
    return origin_pts


def disable_occlusion(occ_segments, pts, origin_pts, occ_flag, hard_flag, occ_thresh, enable_visibility):
    num_pts = pts.shape[0]
    num_origin = origin_pts.shape[0]
    # allocate space for new_pts
    new_pts = np.empty((0, 3))

    total_num_sample = 0.0
    total_num_occ = 0.0

    for i in range(num_pts - 1):
        if not enable_visibility:
            if pts[i][-1] < 1:
                new_pts = np.vstack([new_pts, pts[i]])
                continue

        start_pt, end_pt = pts[i, :2], pts[i + 1, :2]

        if occ_flag:
            segment = np.hstack([start_pt, end_pt])
            dist = np.linalg.norm(segment - occ_segments, axis=1)
            mask = dist < 0.05
        else:
            mask = None

        sample_pts = sample_segment(start_pt, end_pt, 1.0)
        sample_pts = sample_pts[:-1]
        num_sample = sample_pts.shape[0]
        total_num_sample += num_sample
        starts = np.repeat(origin_pts, num_sample, axis=0)
        ends = np.tile(sample_pts, (num_origin, 1))
        intersected = segment_intersect(starts, ends, occ_segments[:, :2], occ_segments[:, 2:], rigid=True)
        if mask is not None:
            mask = np.tile(mask[None], (num_origin * num_sample, 1))
            intersected[mask] = False
        intersected = intersected.reshape((num_origin, num_sample, -1))
        num_intersection = np.min(np.sum(intersected, axis=-1), axis=0)
        status = np.where(num_intersection < 1, 1, 0)
        changes = np.where(np.diff(status) != 0)[0] + 1
        changes = np.insert(changes, 0, 0)
        if enable_visibility and changes.shape[0] > 1:
            changes = changes[:1]
        new_pt = np.hstack([sample_pts[changes], status[changes][:, None]])
        new_pts = np.vstack([new_pts, new_pt])
        total_num_occ += np.sum(status == 0)

    if not enable_visibility:
        if np.linalg.norm(pts[-1][:2] - new_pts[-1][:2]) > 0.01:
            new_pts = np.vstack([new_pts, pts[-1]])
    else:
        new_pts = np.vstack([new_pts, np.hstack([pts[-1], new_pts[-1][-1]])])

    if hard_flag:
        if not enable_visibility:
            if total_num_occ / (total_num_sample + 1e-6) > occ_thresh:
                pts[:, -1] = 0
            else:
                pts[:, -1] = 1
            return pts
        else:
            new_pts = np.hstack([pts, np.ones((pts.shape[0], 1), pts.dtype)])
            if total_num_occ / (total_num_sample + 1e-6) > occ_thresh:
                new_pts[:, -1] = 0
            else:
                new_pts[:, -1] = 1
            return new_pts
    else:
        return new_pts


def sample_segment(start_pt, end_pt, resolution=0.05):
    # Calculate the segment vector and its length
    segment = end_pt - start_pt
    length = np.linalg.norm(segment)

    # Determine the number of samples based on the segment length and resolution
    # Ensure at least two samples (start and end points) are generated
    sample_num = max(int(np.ceil(length / resolution)), 2)

    # Generate sample points linearly spaced between start and end points
    sample_t = np.linspace(0, 1, num=sample_num, endpoint=True)

    # Calculate sample points by interpolating between start and end points
    sample_pts = start_pt + sample_t[:, None] * segment

    return sample_pts


def is_circle(obj, dist_delta):
    pts = obj['pts']
    return np.linalg.norm(pts[0, :2] - pts[-1, :2]) < dist_delta


def minimum_distance(array1, array2):
    _, num_features1 = array1.shape
    _, num_features2 = array2.shape
    assert num_features1 == num_features2

    dist1 = dist_pt2line(array1, array2[:-1], array2[1:])
    dist2 = dist_pt2line(array2, array1[:-1], array1[1:])
    av_dist1 = dist1.min()
    av_dist2 = dist2.min()
    dist = min(av_dist1, av_dist2)
    return dist


class WrapperObject:
    __slots__ = ['obj', 'ids']

    def __init__(self, obj, start_id, end_id):
        self.obj = obj
        self.ids = [start_id, end_id]


def calculate_angle_between_vectors(v1, v2, eps=1e-6, return_0_90=False):
    """
    cal two vectors' degree
    """
    dot_product = np.dot(v1, v2)
    magnitude_v1 = np.linalg.norm(v1)
    magnitude_v2 = np.linalg.norm(v2)
    cos_theta = dot_product / (magnitude_v1 * magnitude_v2 + eps)
    theta_rad = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    theta_deg = np.rad2deg(theta_rad)
    if return_0_90:
        return min(theta_deg, 180 - theta_deg)
    else:
        return theta_deg


def get_rect_same_dir_length(rect, start_pt, end_pt):
    """
    the length of the line if the line is aligned with the box
    """
    # get the points of the rectangle
    box_points = cv2.boxPoints(rect)
    next_box_points = np.roll(box_points, 1, axis=0)

    # 1 x 4
    inter_matrix = segment_intersect(np.expand_dims(start_pt, axis=0),
                                     np.expand_dims(end_pt, axis=0),
                                     box_points,
                                     next_box_points,
                                     rigid=True)
    cross_two_line = False
    cross_one_line = False
    if np.sum(inter_matrix[0]) == 1:
        cross_one_line = True
    if np.sum(inter_matrix[0][::2]) == 2:
        cross_two_line = True
    elif np.sum(inter_matrix[0][1::2]) == 2:
        cross_two_line = True

    # cal vector and box vector's angle
    target_vector = end_pt - start_pt
    side1 = box_points[1] - box_points[0]
    side2 = box_points[2] - box_points[1]

    side1_length = np.linalg.norm(side1)
    side2_length = np.linalg.norm(side2)

    side1_angle = calculate_angle_between_vectors(target_vector, side1, return_0_90=True)

    valid_cross = cross_one_line or cross_two_line

    if side1_angle < 45:
        return side1_length, valid_cross
    elif side1_angle > 45:
        return side2_length, valid_cross
    else:
        return min(side1_length, side2_length), valid_cross


def fit_circle(points):
    """cal curvature"""
    x, y = points[:, 0], points[:, 1]

    x_m, y_m = np.mean(x), np.mean(y)

    def residuals(params):
        xc, yc, R = params
        return np.sqrt((x - xc) ** 2 + (y - yc) ** 2) - R

    result = least_squares(residuals, x0=[x_m, y_m, np.mean(np.sqrt((x - x_m) ** 2 + (y - y_m) ** 2))])
    xc, yc, R = result.x
    curvature = 1 / R
    curvature_len = 0
    if len(points) > 2:
        curvature_len = np.linalg.norm(np.diff(points, axis=0), axis=-1).sum()
    return curvature, (xc, yc, R), curvature_len
