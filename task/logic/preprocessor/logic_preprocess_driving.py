import numpy as np
from shapely.geometry import Point, Polygon, MultiPolygon, LineString


class LogicPreprocessDriving:
    def __init__(self,num_pts_per_polyline,
                front, back,
                 left, right):

        self.num_pts_per_polyline = num_pts_per_polyline
        self.front, self.back, self.left, self.right = front, back, left, right
 
    def __call__(self, objs):
        for idx, obj_pts in enumerate(objs):
            if np.array(obj_pts['pts']).shape[-2] > self.num_pts_per_polyline[-1]:
                objs[idx]['pts'] = self.resampling(np.array(obj_pts['pts']), self.num_pts_per_polyline[-1])
            elif np.array(obj_pts['pts']).shape[1] < self.num_pts_per_polyline[-1]:
                objs[idx]['pts'] = self._interpolate(np.array(obj_pts['pts']), self.num_pts_per_polyline[-1])
        return objs
    
    def _interpolate(self, input_array, num_pts_per_polyline):

        original_pts = np.linspace(0, 1, input_array.shape[0])

        interpolation_pts = np.linspace(0, 1, num_pts_per_polyline)

        x_interpolated = np.interp(interpolation_pts, original_pts, input_array[:, 0])
        y_interpolated = np.interp(interpolation_pts, original_pts, input_array[:, 1])
        output_array = np.column_stack((x_interpolated, y_interpolated))
        return output_array

    def resampling(self, points, num_samples=32):
        assert len(points) >= 2, "At least two points are required for resampling."

        # Create a LineString from input points
        line = LineString(points)
        total_length = line.length

        # Generate evenly spaced interpolation distances
        distances = np.linspace(0, total_length, num_samples)

        # Interpolate points at specified distances
        resampled = np.array([list(line.interpolate(d).coords)[0] for d in distances])

        return resampled
