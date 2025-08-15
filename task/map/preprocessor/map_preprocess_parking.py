import cv2
import copy
import bisect
import numpy as np
from shapely.geometry import Point, Polygon, MultiPolygon
from util.nms_util import Box3d, get_length, map_nms
from task.base.util.eval_util import dist_pt2line
from task.map.preprocessor.map_preprocess_utils import crop
from task.map.preprocessor.map_preprocess_utils import dialate_mask
from task.map.preprocessor.map_preprocess_utils import get_category_id
from task.map.preprocessor.map_preprocess_utils import get_visibilty_by_vismask
from task.map.preprocessor.map_preprocess_utils import sample_points
from task.map.preprocessor.map_preprocess_utils import is_clockwise
from task.map.preprocessor.map_preprocess_utils import douglas_peucker
from task.map.preprocessor.map_preprocess_utils import ccw
from util.projection_util import project_bev_to_image


class MapPreprocessParking:
    def __init__(self, category_dict, point_level_attribute_dict, enable_visibility,
                 thres_visibility, num_pts_per_polyline, key_point_config,
                 front, back, left, right, seg_raw_range):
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
        self.seg_raw_range = seg_raw_range

    def __call__(self, objs, extra_args):
        objs = self.parse_data(objs)
        objs = self.filter_by_region(objs, length_thresh=20,
                                     filter_by_ratio={'arrow': 0.8, 'crosswalk': 0.8, 'noparking': 0.8, 'slot': 0.99,
                                                      'lock': 0.8},
                                     filter_by_length_list=['diversion'])
        objs = self.bind_to_slot(objs)
        objs = self.attribute_instance_to_point(objs)
        objs = self.assign_diversion(objs, dist_thresh=1.0)
        objs = self.merge_nearby(objs, merge_list=['roadedge', 'lane'], dist_delta=0.8, dist_max_delta=7.5,
                                 circle_thresh=0.35, curve_segment_thresh=self.curve_segment_thresh)
        objs = self.split_u_shape(objs, split_list=['roadedge', 'lane'], dist_thresh=0.35, ushape_ratio=0.4,
                                  length_thresh=20, cos_thresh=0.5, curve_segment_thresh=self.curve_segment_thresh)
        objs = self.remove_side_curve(objs, curve_ratio_thresh=0.1, total_thresh=10, angle_cos_thresh=0.5,
                                      curve_segment_thresh=self.curve_segment_thresh / 2,
                                      remove_list=['roadedge', 'lane'])
        objs = self.filter_short_curve(objs, self.filter_by_length_threshold)
        objs = self.ensure_clockwise_order(objs, ignore_list=['slot'])
        objs = self.nms(objs)
        objs = self.merge_crosswalk(objs)
        objs = self.convert_polygon_to_polyline(objs)
        objs = self.resample_pts(objs)
        if self.enable_visibility:
            objs = self.cat_slot_corner_pts(objs)
            vismask = extra_args['vismask']
            if np.all(vismask == 255):
                objs = self.get_visibility_occ(objs, extra_args)
                objs = self.filter_roadedge_occ(objs, white_list=[],
                                                hard_config={},
                                                enable_visibility=self.enable_visibility)
                objs = self.cat_slot_corner_pts(objs, reverse=True)
                objs = self.remove_invisibility_occ(objs, thre=self.thres_visibility)
                objs = self.sort_by_invisibility_occ(objs)
            else:
                objs = self.get_visibility_vismask(objs, extra_args)
                objs = self.cat_slot_corner_pts(objs, reverse=True)
                objs = self.remove_invisibility_vismask(objs, thre=self.thres_visibility)
                objs = self.sort_by_invisibility_vismask(objs)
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

            if obj['category'] == 'slot':
                if ccw(pts[0], pts[1], pts[2]):
                    pts = pts[[1, 0, 3, 2]]
                obj['slot_corner_pt'] = pts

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

    def get_curve_segments(self, pts, cos_thresh, curve_segment_thresh, is_closed):
        curve_segments = []
        start_id = -1
        non_curve_id = 0
        turning_cos_angles, norms = self.calculate_turning_cos_angles(pts, is_closed)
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

    def is_curve(self, pts, curve_segment_thresh):
        _, norms = self.calculate_turning_cos_angles(pts, False)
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
        return cos_angles, norms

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

    def create_split_objects(self, obj, pts, start, end):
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

    def filter_by_region(self, objs, length_thresh, filter_by_ratio, filter_by_length_list):
        vcs_polygon = Polygon([(self.front, self.left), (self.front, self.right),
                               (self.back, self.right), (self.back, self.left)])
        new_objs = []
        for obj in objs:
            pts = obj['pts']
            if obj['category'] in filter_by_ratio:
                obj_polygon = Polygon(pts).buffer(0)
                if obj_polygon.area > 0 and obj_polygon.intersection(
                        vcs_polygon).area / obj_polygon.area > filter_by_ratio[obj['category']]:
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

    def filter_roadedge_occ(self, objs, white_list, hard_config, enable_visibility):
        anchor_points = [-2, 2, 6]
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
            turning_cos_angles, norms = self.calculate_turning_cos_angles(pts, False)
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
                    slot_pt = slot_obj['pts']
                    rod_pts = np.stack([rod_obj['pts'] for rod_obj in rods_in_slot], axis=0)
                    middle_pts = np.mean(rod_pts, axis=1)
                    dist2bottom = dist_pt2line(middle_pts[:, None], slot_pt[2:3], slot_pt[3:4])
                    dist2bottom = np.squeeze(dist2bottom, axis=(1, 2))
                    nearest_rods = np.isclose(dist2bottom, dist2bottom.max(), atol=0.2)
                    rod_pts = rod_pts[nearest_rods].reshape(-1, 2)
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

    def get_visibility_vismask(self, objs, extra_args):
        vismask = extra_args['vismask']
        assert vismask.shape == (2048, 1600)
        crop_range = [self.left, self.front, self.right, self.back]
        crop_mask, resolution = crop(vismask, self.seg_raw_range, crop_range, return_resolution=True)
        dilated_mask = dialate_mask(crop_mask, 7, 0)
        for obj in objs:
            visibility = get_visibilty_by_vismask(obj['pts'], dilated_mask, crop_range, resolution)
            obj['visibility'] = visibility

        return objs

    def get_visibility_occ(self, objs, extra_args):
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
                obj['visibility'] = np.ones(obj['pts'].shape[0], dtype=bool)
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

    def remove_invisibility_vismask(self, objs, thre):
        new_objs = []
        for obj in objs:
            if np.sum(np.array(obj['visibility']) == 1) >= thre:
                obj["pts"] = obj["pts"][:, :2]
                new_objs.append(obj)
        return new_objs

    def sort_by_invisibility_vismask(self, objs):
        objs = sorted(objs,
                      key=lambda i: np.sum(np.array(i['visibility']) == 1) - np.sum(np.array(i['visibility']) == 0),
                      reverse=True)
        return objs

    def remove_invisibility_occ(self, objs, thre):
        new_objs = []
        for obj in objs:
            if obj['pts'].shape[1] < 3:
                new_objs.append(obj)
            elif np.sum(obj['pts'][:, 2] == 1.0) >= thre:
                obj["visibility"] = np.bitwise_and(obj['visibility'], (obj['pts'][:, 2] == 1.0))
                obj["pts"] = obj["pts"][:, :2]
                new_objs.append(obj)
        return new_objs

    def sort_by_invisibility_occ(self, objs):
        objs = sorted(objs, key=lambda i: np.mean(i['visibility']), reverse=True)
        return objs

    def cat_slot_corner_pts(self, objs, reverse=False):
        if not reverse:
            for obj in objs:
                if obj['category'] == 'slot':
                    obj['pts'] = np.concatenate([obj['pts'], obj['slot_corner_pt'][0]], axis=0)
            return objs
        else:
            for obj in objs:
                if obj['category'] == 'slot':
                    obj['pts'] = obj['pts'][:-4]
                    obj['slot_corner_visibility'] = obj['visibility'][-4:]
                    obj['visibility'] = obj['visibility'][:-4]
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
        polygon_category_list = ['diversion', 'noparking', 'lock']
        if "slot" not in self.key_point_config:
            polygon_category_list.append("slot")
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

                if obj["category"] in polygon_category_list:
                    sampled_pts[-1] = sampled_pts[0]
                    if category_id in self.point_level_attribute_dict:
                        for attribute in self.point_level_attribute_dict[category_id]:
                            obj[attribute][-1] = obj[attribute][0]

            obj['pts'] = sampled_pts
            new_objs.append(obj)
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
