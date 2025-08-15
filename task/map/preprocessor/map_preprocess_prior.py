import cv2
import numpy as np
from shapely.geometry import Polygon
from util.nms_util import get_length
from task.map.preprocessor.map_preprocess_utils import ccw, sample_points
from task.map.preprocessor.map_preprocess_utils import is_clockwise
from task.map.preprocessor.map_preprocess_utils import douglas_peucker
from task.map.preprocessor.map_preprocess_utils import get_category_id
from task.map.preprocessor.map_preprocess_driving import MapPreprocessDriving

MAX_MAP_PRIOR_OBJS = 200


class MapPreprocessPrior(MapPreprocessDriving):
    def __init__(self, category_dict,
                 point_level_attribute_dict,
                 num_pts_per_polyline,
                 front, back, left, right):
        self.category_dict = category_dict
        self.point_level_attribute_dict = point_level_attribute_dict
        self.num_pts_per_polyline = num_pts_per_polyline
        self.front, self.back, self.left, self.right = front, back, left, right
        self.curve_segment_thresh = 3.0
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
        objs = self.attribute_instance_to_point(objs)
        # merge
        objs = self.merge_nearby(objs, merge_list=['roadedge', 'lane'], dist_delta=0.8, dist_max_delta=7.5,
                                 circle_thresh=0.35, curve_segment_thresh=self.curve_segment_thresh)
        objs = self.merge_subtype(objs)

        objs = self.ensure_clockwise_order(objs, ignore_list=['slot'])
        objs = self.convert_polygon_to_polyline(objs)
        objs = self.resample_pts(objs)

        new_objs = []

        front_objs, objs_front_res = self.filter_front_objs(objs)
        objs_cateroy, objs_category_res = self.filter_by_category(front_objs, self.occ_filter_category)
        objs_horizon, objs_horizon_res = self.filter_horizon_lane_roadedge(objs_category_res, angle_thresh=50,
                                                                           nums_thresh=6)

        new_objs.extend(objs_cateroy)
        new_objs.extend(objs_horizon)
        new_objs.extend(objs_horizon_res)
        new_objs.extend(objs_front_res)

        return new_objs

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

    def convert_polygon_to_polyline(self, objs):
        for obj in objs:
            pts = obj['pts']
            category = obj['category']

            if category == 'arrow':
                self._convert_arrow(obj, pts)
            elif category == 'crosswalk':
                self._convert_crosswalk(obj, pts)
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

    def resample_pts(self, objs):
        new_objs = []
        for obj in objs:
            pts = obj["pts"]
            sampled_pts, nearest_idx = sample_points(pts, self.num_pts_per_polyline[-1])
            if sampled_pts is None:
                continue

            if obj["category"] in ['diversion', 'noparking', 'lock']:
                sampled_pts[-1] = sampled_pts[0]
            obj['pts'] = sampled_pts
            new_objs.append(obj)
        return new_objs

    def merge_subtype(self, objs):
        new_objs = []
        for obj in objs:
            category_id = get_category_id(obj['category'], self.category_dict)
            if category_id >= 0 and category_id in self.point_level_attribute_dict:
                for attribute in self.point_level_attribute_dict[category_id]:
                    if isinstance(obj[attribute], np.ndarray):
                        values, counts = np.unique(obj["type"], return_counts=True)
                        most_common_element = values[np.argmax(counts)]
                        obj["type"] = most_common_element
            new_objs.append(obj)
        return new_objs
