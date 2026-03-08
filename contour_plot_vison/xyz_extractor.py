import cv2
import numpy as np
from realsense_utils import get_3d_coordinate


class Box3D:
    def __init__(self, corners_3d, edge_points_3d, centroid_3d, shape_type="rectangle"):
        """
        corners_3d     : List of [X, Y, Z] for the polygon corners.
        edge_points_3d : List of [X, Y, Z] for every sampled edge point.
        centroid_3d    : [X, Y, Z] for the box centre.
        shape_type     : "circle" or "rectangle"
        """
        self.corners_3d = corners_3d
        self.edge_points_3d = edge_points_3d
        self.centroid_3d = centroid_3d
        self.shape_type = shape_type
        self.length = 0.0
        self.width = 0.0
        self.radius_cm = 0.0
        self._calculate_dimensions()

    def _calculate_dimensions(self):
        """Calculate length and width in cm based on the 3D corners."""
        if len(self.corners_3d) >= 4:
            def dist3d(p1, p2):
                return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)
            
            d1 = dist3d(self.corners_3d[0], self.corners_3d[1]) * 100.0
            d2 = dist3d(self.corners_3d[1], self.corners_3d[2]) * 100.0
            
            self.length = max(d1, d2)
            self.width = min(d1, d2)
            
            # For circles, radius = average of half-dimensions
            if self.shape_type == "circle":
                self.radius_cm = (self.length + self.width) / 4.0

    def __str__(self):
        c = self.centroid_3d
        if self.shape_type == "circle":
            return (
                f"Circle Centre: ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m\n"
                f"Radius       : {self.radius_cm:.1f} cm\n"
                f"Edge points  : {len(self.edge_points_3d)}"
            )
        return (
            f"Box Centre  : ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m\n"
            f"Dimensions  : {self.length:.1f} x {self.width:.1f} cm\n"
            f"Corners     : {len(self.corners_3d)}\n"
            f"Edge points : {len(self.edge_points_3d)}"
        )


def _median_depth_patch(depth_frame, x, y, radius=3):
    """
    Return the median depth (m) over a small patch centered at (x, y).
    Filters out zero / invalid pixels.
    Falls back to the single-pixel depth if not enough valid neighbours.
    """
    import pyrealsense2 as rs
    h = depth_frame.get_height()
    w = depth_frame.get_width()
    samples = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = int(x) + dx, int(y) + dy
            if 0 <= nx < w and 0 <= ny < h:
                d = depth_frame.get_distance(nx, ny)
                if d > 0.01:
                    samples.append(d)
    if samples:
        return float(np.median(samples))
    # Clamp before fallback to avoid out-of-range crash
    cx_clamped = max(0, min(w - 1, int(x)))
    cy_clamped = max(0, min(h - 1, int(y)))
    return depth_frame.get_distance(cx_clamped, cy_clamped)


def project_point(depth_frame, x, y, intrinsics, obj_depth=None, depth_tolerance=0.03):
    """
    Project a single 2D point to 3D with distortion correction.
    If obj_depth is provided, it clamps the sampled depth to obj_depth ± tolerance.
    """
    import pyrealsense2 as rs
    h_img = depth_frame.get_height()
    w_img = depth_frame.get_width()
    
    x = max(0, min(w_img - 1, int(round(x))))
    y = max(0, min(h_img - 1, int(round(y))))
    
    patch_d = _median_depth_patch(depth_frame, x, y, radius=3)
    if patch_d <= 0.01:
        return None
        
    if obj_depth is not None:
        if abs(patch_d - obj_depth) > depth_tolerance:
            patch_d = obj_depth
            
    pt3d = rs.rs2_deproject_pixel_to_point(intrinsics, [int(x), int(y)], patch_d)
    return pt3d if pt3d[2] > 0 else None


def project_clean(depth_frame, pts_2d, intrinsics, obj_depth, depth_tolerance=0.03):
    """
    Project a list of 2D points to 3D with distortion correction.
    """
    result = []
    for p in pts_2d:
        p3d = project_point(depth_frame, p[0], p[1], intrinsics, obj_depth, depth_tolerance)
        if p3d:
            result.append(p3d)
    return result


def extract_3d_box_data(box_result, depth_frame, intrinsics):
    """
    Projects every 2D edge point AND every corner to 3D using the depth frame.
    """
    import pyrealsense2 as rs

    if not box_result:
        return None

    # ── 1. Object median depth (stable reference) ────────────────────────────
    if box_result.centroid_2d:
        obj_depth = _median_depth_patch(depth_frame,
                                         box_result.centroid_2d[0],
                                         box_result.centroid_2d[1],
                                         radius=8)
    else:
        # Fallback: median of all edge point depths
        depths = [depth_frame.get_distance(int(x), int(y))
                  for (x, y) in box_result.edge_points_2d]
        depths = [d for d in depths if d > 0.01]
        obj_depth = float(np.median(depths)) if depths else 0.0

    if obj_depth <= 0:
        return None

    depth_tolerance = 0.03   # 3 cm

    # ── 2. Project edge points (corrected) ──────────────────────────────────
    edge_points_3d = project_clean(depth_frame, box_result.edge_points_2d, intrinsics, obj_depth, depth_tolerance)

    # ── 3. Project corners (corrected) ───────────────────────────────────────
    corners_3d = project_clean(depth_frame, box_result.corners_2d, intrinsics, obj_depth, depth_tolerance)

    if not edge_points_3d and not corners_3d:
        return None

    # ── 4. Centroid — deproject the 2D centroid with the stable object depth ─
    if box_result.centroid_2d:
        cx2, cy2 = box_result.centroid_2d
        centroid_3d = rs.rs2_deproject_pixel_to_point(
            intrinsics, [int(cx2), int(cy2)], obj_depth)
    else:
        centroid_3d = get_3d_coordinate(depth_frame, intrinsics,
                                         int(np.mean([p[0] for p in box_result.edge_points_2d])),
                                         int(np.mean([p[1] for p in box_result.edge_points_2d])))

    # Get shape type from box_result
    shape_type = getattr(box_result, 'shape_type', 'rectangle')

    return Box3D(
        corners_3d=corners_3d,
        edge_points_3d=edge_points_3d,
        centroid_3d=centroid_3d,
        shape_type=shape_type,
    )



def get_line_xyz(p1, p2, depth_frame, intrinsics, num_steps=30):
    """
    Returns a list of 3D [X, Y, Z] points sampled along the line
    between p1=(x1,y1) and p2=(x2,y2).
    Uses the patch-median depth and clamping logic for accuracy.
    """
    import pyrealsense2 as rs
    x1, y1 = p1
    x2, y2 = p2
    
    # ── 1. Calculate stable object depth (reference) ────────────────────────
    # We sample at both ends and the middle to find a representative depth.
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
    depths = [_median_depth_patch(depth_frame, x1, y1, radius=5),
              _median_depth_patch(depth_frame, x2, y2, radius=5),
              _median_depth_patch(depth_frame, mid_x, mid_y, radius=5)]
    valid_depths = [d for d in depths if d > 0.01]
    obj_depth = float(np.median(valid_depths)) if valid_depths else 0.0
    
    if obj_depth <= 0:
        return []

    depth_tolerance = 0.03 # 3cm
    line_pts_3d = []
    
    h_img = depth_frame.get_height()
    w_img = depth_frame.get_width()

    for i in range(num_steps + 1):
        t = i / num_steps
        curr_x = x1 + t * (x2 - x1)
        curr_y = y1 + t * (y2 - y1)
        
        # Clamp to frame bounds
        cx = max(0, min(w_img - 1, int(round(curr_x))))
        cy = max(0, min(h_img - 1, int(round(curr_y))))
        
        # Get clean depth
        patch_d = _median_depth_patch(depth_frame, cx, cy, radius=2)
        if abs(patch_d - obj_depth) > depth_tolerance:
            patch_d = obj_depth
            
        pt3d = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], patch_d)
        if pt3d[2] > 0:
            line_pts_3d.append(pt3d)
            
    return line_pts_3d


def draw_3d_info(image, box_3d, box_result, offset_x_cm=0.0, offset_y_cm=33.0):
    """
    Draws 3D coordinate overlays on the image:
      - Centroid XYZ at the centre
      - (X, Y, Z) label at each corner
      - Edge-point count overlay
      - Transformed to Robot Base Coordinates using offset_x_cm, offset_y_cm
    """
    if not box_3d or not box_result:
        return image

    # --- Centre dot + XYZ text -------------------------------------------
    cx = int(sum(p[0] for p in box_result.corners_2d) / len(box_result.corners_2d))
    cy = int(sum(p[1] for p in box_result.corners_2d) / len(box_result.corners_2d))

    cv2.circle(image, (cx, cy), 6, (255, 0, 0), -1)

    c = box_3d.centroid_3d
    z_cm = c[2] * 100.0
    rx_cm = c[1] * 100.0 + offset_y_cm # Swap for robot distance
    ry_cm = -(c[0] * 100.0) + offset_x_cm # Invert

    cv2.putText(image, f"Z:{z_cm:.1f}cm",
                (cx - 25, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(image, f"X:{rx_cm:.1f} Y:{ry_cm:.1f}",
                (cx - 25, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 2)

    # --- Corner labels ----------------------------------------------------
    for i, (pt2d, pt3d) in enumerate(zip(box_result.corners_2d, box_3d.corners_3d)):
        ctx_cm = pt3d[1] * 100.0 + offset_y_cm # Swap for robot distance
        cty_cm = -(pt3d[0] * 100.0) + offset_x_cm # Invert
        ctz_cm = pt3d[2] * 100.0
        text = f"{i+1}:({ctx_cm:.1f},{cty_cm:.1f},{ctz_cm:.1f})"
        
        # Dynamic text offset based on corner direction relative to center
        # to prevent overlapping text at the center
        dx = 15 if pt2d[0] >= cx else -120
        dy = 20 if pt2d[1] >= cy else -10
        
        cv2.putText(image, text, (int(pt2d[0]) + dx, int(pt2d[1]) + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # --- Edge-point count overlay ----------------------------------------
    cv2.putText(image, f"Edge pts: {len(box_3d.edge_points_3d)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

    # --- Dimension reading ------------------------------------------------
    if box_3d.length > 0:
        cv2.putText(image, f"Size: {box_3d.length:.1f} x {box_3d.width:.1f} cm",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return image

