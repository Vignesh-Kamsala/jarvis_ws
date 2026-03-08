"""
box_detector.py — Depth-Based Edge Detection.

Automatically detects elevated objects (above ground level) using the
depth camera, isolates their pixels, runs Canny for pixel-perfect edge
curves, then returns full contour data for graph plotting.

No click required — depth mask does the object isolation.
If a target_point is provided, only the contour containing that point
is returned (for single-object tracking).
"""

import cv2
import numpy as np


class BoxResult:
    def __init__(self, corners_2d, edge_points_2d, contour, area,
                 centroid_2d=None, overlay=None,
                 width_px=0.0, height_px=0.0, angle_deg=0.0, bbox=None,
                 all_contours=None, label=None):
        self.corners_2d     = corners_2d
        self.edge_points_2d = edge_points_2d
        self.contour        = contour          # primary contour
        self.area           = area
        self.centroid_2d    = centroid_2d
        self.overlay        = overlay
        self.width_px       = width_px
        self.height_px      = height_px
        self.angle_deg      = angle_deg
        self.bbox           = bbox
        self.all_contours   = all_contours or [contour]  # every detected contour
        self.label          = label            # "outer", "inner", or None
        
        # ── Shape classification ─────────────────────────────────────────────
        # Circularity: 4π·area / perimeter²  →  1.0 = perfect circle
        self.circularity = 0.0
        self.shape_type  = "rectangle"   # "circle" or "rectangle"
        self.radius_px   = 0.0           # only meaningful for circles
        self._classify_shape()
    
    def _classify_shape(self):
        """Classify contour as circle or rectangle using circularity ratio."""
        if self.contour is None or len(self.contour) < 5:
            return
        perimeter = cv2.arcLength(self.contour, True)
        if perimeter == 0:
            return
        self.circularity = 4.0 * np.pi * self.area / (perimeter * perimeter)
        if self.circularity > 0.78:
            self.shape_type = "circle"
            self.radius_px = np.sqrt(self.area / np.pi)
        else:
            self.shape_type = "rectangle"


# ── helpers ───────────────────────────────────────────────────────────────────

def _sample_contour(contour, point_spacing=5):
    """Sample a point every `point_spacing` px along the arc length."""
    pts = contour.squeeze(axis=1).astype(np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis, :]

    sampled, total_len, next_sample = [], 0.0, 0.0
    for i in range(len(pts)):
        p0 = pts[i].astype(float)
        p1 = pts[(i + 1) % len(pts)].astype(float)
        seg_len = np.linalg.norm(p1 - p0)
        while next_sample <= total_len + seg_len and seg_len > 0:
            t = (next_sample - total_len) / seg_len
            pt = p0 + t * (p1 - p0)
            sampled.append((int(round(pt[0])), int(round(pt[1]))))
            next_sample += point_spacing
        total_len += seg_len
    return sampled


def _depth_mask(depth_frame, ground_depth_threshold):
    """
    Binary mask of pixels that are ABOVE ground level:
      0 < depth < ground_depth_threshold  → foreground (255)
    """
    depth_arr = np.asanyarray(depth_frame.get_data()) * depth_frame.get_units()
    mask = np.logical_and(depth_arr > 0.01, depth_arr < ground_depth_threshold)
    return (mask * 255).astype(np.uint8)


def _canny_edges_on_mask(image, d_mask, black_threshold=40):
    """
    Run Canny edge detection restricted to the depth-masked region.
    Only pixels that are both elevated AND brighter than black_threshold
    contribute to the edge map.
    """
    # Brightness mask — ignore very dark (black) regions
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    _, _, v = cv2.split(hsv)
    bright_mask = cv2.inRange(v, black_threshold, 255)

    # Combined: elevated AND bright
    combined_mask = cv2.bitwise_and(d_mask, bright_mask)

    # Apply mask to greyscale image
    gray       = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=combined_mask)

    # Canny (tight parameters for clean edges)
    blurred = cv2.GaussianBlur(masked_gray, (3, 3), 0)
    edges   = cv2.Canny(blurred, 40, 130)

    # Also trace the boundary of the depth mask itself
    mask_boundary = cv2.Canny(combined_mask, 50, 150)
    edges = cv2.bitwise_or(edges, mask_boundary)

    # Close small gaps
    k     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
    return edges


def _build_overlay(image, all_contours, primary_contour,
                   rect, center_x, center_y, d_mask):
    """Build annotated BGR overlay."""
    overlay = image.copy()

    # Semi-transparent depth mask (blue tint for all elevated pixels)
    dm_vis = np.zeros_like(image)
    dm_vis[d_mask > 0] = (60, 30, 0)   # very subtle dark tint
    overlay = cv2.addWeighted(overlay, 0.95, dm_vis, 0.05, 0)

    # Draw ALL detected edge contours in yellow-green
    cv2.drawContours(overlay, all_contours, -1, (0, 230, 100), 2)

    # Highlight the primary contour in bright cyan
    cv2.drawContours(overlay, [primary_contour], -1, (0, 255, 220), 2)

    # Red centroid dot with white ring
    cv2.circle(overlay, (center_x, center_y), 6, (0, 0, 255), -1)
    cv2.circle(overlay, (center_x, center_y), 9, (255, 255, 255), 2)

    # Size label near the top of the primary contour
    if rect is not None:
        (_, _), (rw, rh), angle = rect
        w_px = min(rw, rh)
        h_px = max(rw, rh)
        bx, by, _, _ = cv2.boundingRect(primary_contour)
        cv2.putText(overlay,
                    f"W:{w_px:.0f}px H:{h_px:.0f}px",
                    (bx, max(by - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return overlay


# ── public API ────────────────────────────────────────────────────────────────

def detect_box(image, depth_frame, intrinsics,
               min_area=500, edge_point_spacing=8,
               black_threshold=40, ground_depth_threshold=0.70,
               roi=None, target_point=None):
    """
    Depth-based edge detection.

    Steps:
      1. Build depth mask  → elevated pixels (above ground).
      2. Run Canny on masked image → pixel-perfect edge curves.
      3. Find all valid contours (CHAIN_APPROX_NONE).
      4. If target_point set, return only the contour at that point.
         Otherwise return the largest elevated object.
      5. Return BoxResult with full contour data for graph plotting.
    """
    h, w = image.shape[:2]

    # ── 1. Depth mask ──────────────────────────────────────────────────────
    d_mask = _depth_mask(depth_frame, ground_depth_threshold)

    # ── ROI crop ───────────────────────────────────────────────────────────
    roi_x, roi_y = 0, 0
    roi_img, roi_dm = image, d_mask
    if roi is not None:
        rx, ry, rw, rh = roi
        roi_x, roi_y   = rx, ry
        roi_img = image[ry:ry+rh, rx:rx+rw]
        roi_dm  = d_mask[ry:ry+rh, rx:rx+rw]

    # ── 2. Canny edge map on elevated pixels ───────────────────────────────
    edges = _canny_edges_on_mask(roi_img, roi_dm, black_threshold)

    # ── 3. Find contours ────────────────────────────────────────────────────
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return None

    # Offset contours back to full-frame coords if ROI was used
    if roi is not None:
        offset = np.array([[[roi_x, roi_y]]])
        valid = [c + offset for c in valid]

    # ── 4. Select target contour ────────────────────────────────────────────
    if target_point is not None:
        tx, ty = float(target_point[0]), float(target_point[1])
        # Find contours that contain the click point
        hits = [c for c in valid
                if cv2.pointPolygonTest(c, (tx, ty), False) >= 0]
        if hits:
            primary = max(hits, key=cv2.contourArea)
        else:
            # Fall back to closest centroid (up to ~220 px)
            def _cdist(c):
                M = cv2.moments(c)
                if M["m00"] == 0: return float('inf')
                return (M["m10"]/M["m00"] - tx)**2 + (M["m01"]/M["m00"] - ty)**2
            best = min(valid, key=_cdist)
            if _cdist(best) < 50000:
                primary = best
            else:
                primary = max(valid, key=cv2.contourArea)
    else:
        primary = max(valid, key=cv2.contourArea)

    area = cv2.contourArea(primary)

    # ── 5. Centroid ─────────────────────────────────────────────────────────
    M = cv2.moments(primary)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = w // 2, h // 2

    # ── 6. Oriented bounding rect ────────────────────────────────────────────
    rect    = cv2.minAreaRect(primary)
    (rx, ry_r), (rw, rh), angle = rect
    if rw > rh:
        width_px, height_px, angle = rh, rw, angle + 90
    else:
        width_px, height_px = rw, rh
    while angle > 90:  angle -= 180
    while angle < -90: angle += 180

    # ── 7. Axis-aligned bbox + corners ──────────────────────────────────────
    bx, by, bw_bb, bh_bb = cv2.boundingRect(primary)
    bbox       = (bx, by, bx + bw_bb, by + bh_bb)
    box_pts    = cv2.boxPoints(rect).astype(int)
    corners_2d = [(int(p[0]), int(p[1])) for p in box_pts]

    # ── 8. Sample edge points along the primary contour ─────────────────────
    edge_points_2d = _sample_contour(primary, point_spacing=edge_point_spacing)

    # ── 9. Build overlay (all contours shown + primary highlighted) ──────────
    overlay = _build_overlay(image, valid, primary, rect, cx, cy, d_mask)

    return BoxResult(
        corners_2d=corners_2d,
        edge_points_2d=edge_points_2d,
        contour=primary,
        area=area,
        centroid_2d=(cx, cy),
        overlay=overlay,
        width_px=width_px,
        height_px=height_px,
        angle_deg=angle,
        bbox=bbox,
        all_contours=valid,
    )


def draw_box(image, box_result, draw_edge_points=True):
    """Return the pre-built overlay if available, else the raw image."""
    if not box_result:
        return image
    return box_result.overlay if box_result.overlay is not None else image
