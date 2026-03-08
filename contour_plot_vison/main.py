import argparse
import cv2
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import traceback
import matplotlib.patches as patches
import matplotlib.transforms as transforms
from realsense_utils import RealSenseCamera
from box_detector import detect_box, draw_box
from xyz_extractor import extract_3d_box_data, draw_3d_info, get_line_xyz, project_point, project_clean
from sam_detector import SAMDetector

# ── ROS2 publisher for corner coordinates ────────────────────────────────────
import threading
try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseArray, Pose
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("[WARN] rclpy not available — corners will NOT be published to ROS2")

_ros2_publisher = None  # will be set during init

class CornerPublisherNode(Node):
    """Tiny ROS2 node that publishes detected corner coordinates."""
    def __init__(self):
        super().__init__("contour_corner_publisher")
        self.pub = self.create_publisher(PoseArray, "/contour_corners", 10)
        self.get_logger().info("Publishing corners on /contour_corners")

    def publish_corners(self, corners_robot_m):
        """Publish list of (x, y, z) tuples in robot frame (metres)."""
        msg = PoseArray()
        msg.header.frame_id = "ground_link"
        msg.header.stamp = self.get_clock().now().to_msg()
        for (x, y, z) in corners_robot_m:
            p = Pose()
            p.position.x = float(x)
            p.position.y = float(y)
            p.position.z = float(z)
            msg.poses.append(p)
        self.pub.publish(msg)
        self.get_logger().info(f"Published {len(corners_robot_m)} corners to /contour_corners")

def _start_ros2_thread():
    """Initialize rclpy and spin CornerPublisherNode in a daemon thread."""
    global _ros2_publisher
    if not ROS2_AVAILABLE:
        return
    try:
        rclpy.init()
    except RuntimeError:
        pass  # already initialized
    _ros2_publisher = CornerPublisherNode()
    t = threading.Thread(target=rclpy.spin, args=(_ros2_publisher,), daemon=True)
    t.start()

# ── ROI selection state ──────────────────────────────────────────────────────
roi_state = {
    "selecting": False,
    "drawing":   False,
    "start":     None,
    "end":       None,
    "roi":       None,
}

# ── App state ────────────────────────────────────────────────────────────────
app_state = {
    "frozen":      False,
    "frozen_img":   None,
    "frozen_depth": None,
    "probe_pts":    [],    # (x, y) coordinates for measuring
    "point":        None,  # (x, y) of last user click — used to pick the object
    "request_freeze": None, # (x, y) tuple if click happened while live
    "probe_printed": False, # Flag to prevent terminal spam
    "ground_depth":  0.45,  # Default ground depth
    "last_mask":     None,  # Store SAM mask for corner mapping
}

# ── Robot coordinate state ───────────────────────────────────────────────────
# Calibrated offsets (empirically tuned for this camera setup)
# NOTE: These are NOT the same as depth_camera.xacro position!
ROBOT_OFFSET_X_CM = -13.4   # FK-calibrated from 5 top-edge points
ROBOT_OFFSET_Y_CM = 34.2    # FK-calibrated from 5 top-edge points


def draw_grid(image, step_px=50):
    """Draw a 2D pixel grid over the image to help align the camera."""
    h, w = image.shape[:2]
    grid_color = (100, 100, 100) # dark grey
    # Draw horizontal and vertical lines
    for y in range(0, h, step_px):
        cv2.line(image, (0, y), (w, y), grid_color, 1)
    for x in range(0, w, step_px):
        cv2.line(image, (x, 0), (x, h), grid_color, 1)
    
    # Highlight the exact center of the camera view
    cx, cy = w // 2, h // 2
    cv2.line(image, (cx, 0), (cx, h), (0, 200, 0), 1)
    cv2.line(image, (0, cy), (w, cy), (0, 200, 0), 1)
    
    return image


def _mouse_callback(event, x, y, flags, param):
    """Handle mouse events: left-click picks an object; 'r' mode draws an ROI."""
    s = roi_state

    # ── Auto-freeze if clicked while live ────────────────────────────────────
    if not app_state["frozen"] and event == cv2.EVENT_LBUTTONDOWN and not s["selecting"]:
        app_state["request_freeze"] = (x, y)
        print(f"[Click] Freezing frame and setting Point 1 at ({x}, {y})")
        return

    # ── Already frozen: Probing ──────────────────────────────────────────────
    if app_state["frozen"] and event == cv2.EVENT_LBUTTONDOWN:
        # 1. Clear if full
        if len(app_state["probe_pts"]) >= 2:
            app_state["probe_pts"] = []
            app_state["probe_printed"] = False
        
        # 2. Add point
        app_state["probe_pts"].append((x, y))
        app_state["probe_printed"] = False
        print(f"[Probe] Point {len(app_state['probe_pts'])} set at ({x}, {y})")
        return

    if not s["selecting"]:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        s["drawing"] = True
        s["start"]   = (x, y)
        s["end"]     = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and s["drawing"]:
        s["end"] = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and s["drawing"]:
        s["drawing"] = False
        s["end"]     = (x, y)
        x0, y0 = s["start"]
        x1, y1 = s["end"]
        rx, ry = min(x0, x1), min(y0, y1)
        rw, rh = abs(x1 - x0), abs(y1 - y0)
        if rw > 10 and rh > 10:
            s["roi"] = (rx, ry, rw, rh)
        s["selecting"] = False


def main():
    parser = argparse.ArgumentParser(description="RealSense Click-to-Segment & 3D Extraction")
    parser.add_argument("--width",        type=int,   default=640)
    parser.add_argument("--height",       type=int,   default=480)
    parser.add_argument("--fps",          type=int,   default=30)
    parser.add_argument("--min-area",     type=int,   default=500,
                        help="Minimum contour area (px²) to accept a segment")
    parser.add_argument("--edge-spacing", type=int,   default=8)
    parser.add_argument("--black-thresh", type=int,   default=40)
    parser.add_argument("--ground-depth", type=float, default=0.70)
    args = parser.parse_args()

    # ── Init window & matplotlib FIRST so Qt is ready before camera warms up ──
    win_name = "RealSense Click-Segment"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1000, 700)
    _blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    cv2.imshow(win_name, _blank)
    cv2.waitKey(1)
    cv2.setMouseCallback(win_name, _mouse_callback)

    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.canvas.manager.set_window_title("Live XY Object Position")
    plt.pause(0.01)

    # ── Now start the camera ──────────────────────────────────────────────────
    print("Initializing RealSense pipeline...")
    try:
        camera = RealSenseCamera(width=args.width, height=args.height, fps=args.fps)
    except Exception as e:
        print(f"Failed to initialize camera: {e}")
        sys.exit(1)

    print("Pipeline started.")
    print("  Click on an object → segment & track it")
    print("  'r' = draw ROI mask  |  'c' = clear all  |  'q'/ESC = quit")

    # ── Start ROS2 corner publisher in background ──────────────────────────
    _start_ros2_thread()

    last_plot_time = 0
    box_3d = None
    box_result = None
    
    # Multi-object detection state
    all_detected = []  # list of (BoxResult, Box3D_or_None) tuples
    
    # Initialize SAM (MobileSAM for low memory)
    sam = SAMDetector(model_path="mobile_sam.pt") 

    try:
        while True:
            try:
                # ── 1. Acquire frame ─────────────────────────────────────────────
                if not app_state["frozen"]:
                    try:
                        depth_frame, color_image = camera.get_frames()
                    except RuntimeError:
                        cv2.waitKey(1)
                        continue
                    if color_image is None or depth_frame is None:
                        continue
                    
                    # 1. Get potential targets from depth mask
                    from box_detector import _depth_mask
                    app_state["ground_depth"] = args.ground_depth
                    d_mask = _depth_mask(depth_frame, app_state["ground_depth"])
                    
                    # 2. Automatically detect and segment with SAM (nested detection)
                    if not app_state["frozen"] and not app_state["request_freeze"]:
                        # Slower update for auto-detection to save CPU
                        if time.time() - last_plot_time > 0.5:
                            nested_results, nested_masks = sam.detect_nested_objects(color_image, d_mask)
                            all_detected = []
                            if nested_results:
                                for i, nr in enumerate(nested_results):
                                    nr_3d = extract_3d_box_data(nr, depth_frame, camera.intrinsics)
                                    all_detected.append((nr, nr_3d))
                                
                                # Use the first outer object as primary for compatibility
                                outer_objs = [(r, r3d) for r, r3d in all_detected if r.label == "outer"]
                                if outer_objs:
                                    box_result, box_3d = outer_objs[0]
                                else:
                                    box_result, box_3d = all_detected[0]
                                
                                # Automatic 10-point mapping for the primary object
                                if box_result and len(nested_masks) > 0:
                                    _, pts_2d = sam.fit_rect_and_sample(nested_masks[0], num_points=10)
                                    app_state["probe_pts"] = pts_2d
                            else:
                                box_result = None
                                box_3d = None
                                all_detected = []

                    # 3. Check if a click requested an auto-freeze
                    if app_state["request_freeze"]:
                        app_state["frozen"] = True
                        app_state["frozen_img"] = color_image.copy()
                        app_state["frozen_depth"] = depth_frame
                        app_state["probe_pts"] = [app_state["request_freeze"]]
                        
                        # --- SAM SEGMENTATION ON CLICK ---
                        click_x, click_y = app_state["request_freeze"]
                        sam_mask = sam.segment_at_point(color_image, click_x, click_y)
                        if sam_mask is not None:
                            # 1. Create BoxResult from SAM mask for 3D extraction
                            box_result = sam.get_box_result(sam_mask, color_image)
                            if box_result:
                                # 2. Extract 3D data (centroid to edges) using SAM's shape
                                box_3d = extract_3d_box_data(box_result, depth_frame, camera.intrinsics)
                                
                                # 3. AUTOMATIC ROBOT PATH GENERATION (10-point perimeter)
                                # REMOVED: No more 10-point path logging, only 4 corners + center.
                                app_state["probe_pts"] = []
                                app_state["probe_printed"] = True  
                                
                                # Print object coordinates here instead!
                                if box_3d and box_3d.corners_3d:
                                    print(f"\n[DETECTED BOX COORDINATES] (Relative to Robot Base)")
                                    print(f"Format: [Corner] | X (dist), Y (horiz), Z (height) in cm")
                                    
                                    plot_pts_2d = []
                                    
                                    for idx, c3d in enumerate(box_3d.corners_3d):
                                        # Swap X/Y and invert if needed to match robot
                                        cx_robot = c3d[1] * 100.0 + ROBOT_OFFSET_Y_CM
                                        cy_robot = -(c3d[0] * 100.0) + ROBOT_OFFSET_X_CM  # INVERTED X 
                                        cz_robot = c3d[2] * 100.0
                                        print(f"  Corner {idx+1:2d} | {cx_robot:6.1f}, {cy_robot:6.1f}, {cz_robot:6.1f}")
                                        
                                        # Map 2D coordinate for the plot (X, Y)
                                        plot_pts_2d.append((cx_robot, cy_robot))
                                        
                                    # Also print the center
                                    px = box_3d.centroid_3d[1] * 100.0 + ROBOT_OFFSET_Y_CM
                                    py = -(box_3d.centroid_3d[0] * 100.0) + ROBOT_OFFSET_X_CM
                                    pz = box_3d.centroid_3d[2] * 100.0
                                    print(f"  Center    | {px:6.1f}, {py:6.1f}, {pz:6.1f}\n")
                                    
                                    plot_pts_2d.append((px, py)) 
                                    
                                    # Overwrite probe points for purely visualizing the 5 points in matplotlib
                                    app_state["box_corners_2d"] = plot_pts_2d

                                    # ── Publish corners to ROS2 ──────────────
                                    if _ros2_publisher is not None:
                                        corners_m = []
                                        for c3d in box_3d.corners_3d:
                                            rx = c3d[1] + ROBOT_OFFSET_Y_CM / 100.0
                                            ry = -(c3d[0]) + ROBOT_OFFSET_X_CM / 100.0
                                            rz = c3d[2]
                                            corners_m.append((rx, ry, rz))
                                        _ros2_publisher.publish_corners(corners_m)
                                    
                                print(f"[SAM] Object detected & coordinates printed.")
                        
                        app_state["request_freeze"] = None
                        print("[Auto-Freeze] Frame captured. SAM processing done.")
                else:
                    color_image = app_state["frozen_img"]
                    depth_frame = app_state["frozen_depth"]

                    # Legacy Corner-to-Corner path mapping removed (now automatic on click)
                    pass

                # Legacy detect_box removed as requested (using only SAM)

                # --- AUTO-TRACKING DISABLED as requested ---
                # if box_result and box_result.centroid_2d and not app_state["frozen"]:
                #     app_state["point"] = box_result.centroid_2d

                # ── 3. Visuals — draw ALL detected objects ──────────────────────
                display_img = color_image.copy()
                
                # Add Grid
                display_img = draw_grid(display_img, step_px=50)
                
                # Color scheme: outer=cyan, inner=orange, match=green
                OUTER_COLOR = (220, 255, 0)    # cyan in BGR
                INNER_COLOR = (0, 153, 255)    # orange in BGR
                MATCH_COLOR = (0, 255, 100)    # green in BGR
                SIZE_TOL = 1.0                 # cm tolerance for size matching
                
                if all_detected:
                    # ── Size matching: find objects with similar dimensions ──
                    matched_pairs = []  # list of (idx_a, idx_b) matched by size
                    for i in range(len(all_detected)):
                        r_i, d3_i = all_detected[i]
                        if d3_i is None:
                            continue
                        for j in range(i + 1, len(all_detected)):
                            r_j, d3_j = all_detected[j]
                            if d3_j is None:
                                continue
                            # Match by shape type + dimensions
                            if r_i.shape_type == r_j.shape_type:
                                if r_i.shape_type == "circle":
                                    if abs(d3_i.radius_cm - d3_j.radius_cm) < SIZE_TOL:
                                        matched_pairs.append((i, j))
                                else:
                                    if (abs(d3_i.length - d3_j.length) < SIZE_TOL and
                                        abs(d3_i.width - d3_j.width) < SIZE_TOL):
                                        matched_pairs.append((i, j))
                    
                    matched_indices = set()
                    for a, b in matched_pairs:
                        matched_indices.add(a)
                        matched_indices.add(b)
                    
                    for idx, (det_result, det_3d) in enumerate(all_detected):
                        is_matched = idx in matched_indices
                        color = INNER_COLOR if det_result.label == "inner" else OUTER_COLOR
                        shape_name = det_result.shape_type.upper()  # "CIRCLE" or "RECTANGLE"
                        
                        # Draw contour (thicker if matched)
                        if det_result.contour is not None:
                            thickness = 3 if is_matched else 2
                            cv2.drawContours(display_img, [det_result.contour], -1, color, thickness)
                        
                        # Draw centroid + shape label
                        if det_result.centroid_2d:
                            cx_px, cy_px = det_result.centroid_2d
                            cv2.circle(display_img, (cx_px, cy_px), 6, color, -1)
                            cv2.circle(display_img, (cx_px, cy_px), 9, (255, 255, 255), 2)
                            
                            # Shape type label
                            cv2.putText(display_img, shape_name,
                                        (cx_px + 12, cy_px - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
                            
                            # Dimension label
                            if det_3d:
                                if det_result.shape_type == "circle" and det_3d.radius_cm > 0:
                                    dim_text = f"R={det_3d.radius_cm:.1f}cm"
                                elif det_3d.length > 0:
                                    dim_text = f"{det_3d.length:.1f}x{det_3d.width:.1f}cm"
                                else:
                                    dim_text = ""
                                if dim_text:
                                    cv2.putText(display_img, dim_text,
                                                (cx_px + 12, cy_px + 15),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                            
                            # MATCH badge
                            if is_matched:
                                cv2.putText(display_img, "MATCH",
                                            (cx_px + 12, cy_px + 30),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, MATCH_COLOR, 2)
                        
                        # Draw 3D info for each
                        if det_3d:
                            display_img = draw_3d_info(display_img, det_3d, det_result, ROBOT_OFFSET_X_CM, ROBOT_OFFSET_Y_CM)
                    
                    # Draw connecting lines between matched pairs
                    for a, b in matched_pairs:
                        r_a, _ = all_detected[a]
                        r_b, _ = all_detected[b]
                        if r_a.centroid_2d and r_b.centroid_2d:
                            cv2.line(display_img, r_a.centroid_2d, r_b.centroid_2d,
                                     MATCH_COLOR, 2, cv2.LINE_AA)
                    
                    # Status bar
                    n_outer = sum(1 for r, _ in all_detected if r.label == "outer")
                    n_inner = sum(1 for r, _ in all_detected if r.label == "inner")
                    n_circ = sum(1 for r, _ in all_detected if r.shape_type == "circle")
                    n_rect = sum(1 for r, _ in all_detected if r.shape_type == "rectangle")
                    n_match = len(matched_pairs)
                    status = f"Detected: {n_outer}outer {n_inner}inner | {n_circ}circle {n_rect}rect | {n_match} match"
                    cv2.putText(display_img, status, (10, display_img.shape[0] - 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    
                    # Primary object XY readout
                    if box_3d and box_3d.centroid_3d and not app_state["frozen"]:
                        px = box_3d.centroid_3d[1] * 100 + ROBOT_OFFSET_Y_CM   # X = distance from base
                        py = -(box_3d.centroid_3d[0] * 100) + ROBOT_OFFSET_X_CM   # Y = horizontal offset (INVERTED)
                        pz = box_3d.centroid_3d[2] * 100
                        sys.stdout.write(f"\r[OBJ CENTER] x={px:.1f} cm   y={py:.1f} cm   z={pz:.1f} cm  | {n_circ}⊙ {n_rect}▭ {n_match}match  ")
                        sys.stdout.flush()
                elif box_result:
                    if hasattr(box_result, 'overlay') and box_result.overlay is not None:
                        display_img = box_result.overlay.copy()
                        display_img = draw_grid(display_img, step_px=50) # re-apply grid if overlaid
                    box_3d = extract_3d_box_data(box_result, depth_frame, camera.intrinsics)
                    if box_3d:
                        display_img = draw_3d_info(display_img, box_3d, box_result, ROBOT_OFFSET_X_CM, ROBOT_OFFSET_Y_CM)
                else:
                    box_3d = None

                # ── 4. Freeze mode overlays ──────────────────────────────────────
                if app_state["frozen"]:
                    cv2.putText(display_img, "FROZEN", 
                                (10, args.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # (Removed loop over obsolete red cross probe marks for cleaner UI)
                    
                    # ── Probing Feedback for Single Point (XYZ mapping) ─────
                    if len(app_state["probe_pts"]) > 0:
                        # Only show tooltip for the very last user click if we are in 2-point mode
                        if len(app_state["probe_pts"]) == 1 or len(app_state["probe_pts"]) == 2:
                            last_pt = app_state["probe_pts"][-1]
                            p3d = project_point(depth_frame, last_pt[0], last_pt[1], camera.intrinsics)
                            if p3d:
                                px = p3d[1]*100 + ROBOT_OFFSET_Y_CM  # Swap X and Y for robot base
                                py = p3d[0]*100 + ROBOT_OFFSET_X_CM
                                pz = p3d[2]*100
                                txt = f"Box Center: x={px:.1f}, y={py:.1f}, z={pz:.1f} cm"
                                cv2.putText(display_img, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # ── Show click/track indicator ────────────────────────────────
                tp = app_state["point"]
                if tp is not None and not box_result:
                    # Show a crosshair while segmentation is computing / lost
                    cv2.drawMarker(display_img, (int(tp[0]), int(tp[1])),
                                   (0, 200, 255), cv2.MARKER_CROSS, 16, 2)

                # ── ROI rectangle ─────────────────────────────────────────────
                roi = roi_state["roi"]
                if roi is not None:
                    rx, ry, rw, rh = roi
                    cv2.rectangle(display_img, (rx, ry), (rx+rw, ry+rh), (255, 255, 0), 2)
                    cv2.putText(display_img, "ROI active | 'c' to clear",
                                (rx, ry - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                if roi_state["selecting"] and roi_state["drawing"] and roi_state["start"] and roi_state["end"]:
                    cv2.rectangle(display_img, roi_state["start"], roi_state["end"], (0, 255, 255), 2)

                if roi_state["selecting"]:
                    cv2.putText(display_img, "Draw ROI: click & drag, release to set",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

                # ── Matplotlib — plot ALL detected objects at ~5 Hz ────────
                if time.time() - last_plot_time > 0.2:
                    ax.clear()

                    # ── Style ──────────────────────────────────────────────────
                    ax.set_facecolor('#1a1a2e')
                    fig.patch.set_facecolor('#1a1a2e')
                    ax.tick_params(colors='#aaaaaa')
                    for sp in ax.spines.values():
                        sp.set_color('#444444')
                    ax.set_title("Top-Down Nested Object Plot", fontsize=11, color='white', pad=8)
                    ax.set_xlabel("X (cm)", color='#aaaaaa')
                    ax.set_ylabel("Y (cm)", color='#aaaaaa')
                    ax.set_aspect('equal')
                    ax.grid(True, alpha=0.2, color='#555555')

                    # Color scheme for plot
                    OUTER_PLOT_COLOR = '#00e5ff'   # cyan
                    INNER_PLOT_COLOR = '#ff9800'   # orange
                    OUTER_CENT_COLOR = 'crimson'
                    INNER_CENT_COLOR = '#ff6600'

                    all_x_list = []
                    all_y_list = []
                    outer_plotted = False
                    inner_plotted = False

                    # ── 1. Plot each detected object ──────────────────────────
                    for det_result, det_3d in all_detected:
                        if det_3d is None or not det_3d.edge_points_3d:
                            continue
                        
                        is_inner = (det_result.label == "inner")
                        is_circle = (det_result.shape_type == "circle")
                        edge_color = INNER_PLOT_COLOR if is_inner else OUTER_PLOT_COLOR
                        cent_color = INNER_CENT_COLOR if is_inner else OUTER_CENT_COLOR
                        shape_tag = "⊙" if is_circle else "▭"
                        lbl_prefix = "Inner" if is_inner else "Outer"
                        
                        pts_cm = np.array(det_3d.edge_points_3d) * 100.0
                        pts_cm[:, 0] = -pts_cm[:, 0] + ROBOT_OFFSET_X_CM # INVERTED X
                        pts_cm[:, 1] += ROBOT_OFFSET_Y_CM
                        ys, xs = pts_cm[:, 0], pts_cm[:, 1] # Swap X/Y
                        all_x_list.append(xs)
                        all_y_list.append(ys)
                        
                        # Edge outline — only label the first of each type
                        if is_inner and not inner_plotted:
                            edge_label = f'{lbl_prefix} {det_result.shape_type.capitalize()}'
                            inner_plotted = True
                        elif not is_inner and not outer_plotted:
                            edge_label = f'{lbl_prefix} {det_result.shape_type.capitalize()}'
                            outer_plotted = True
                        else:
                            edge_label = None
                        
                        ax.scatter(xs, ys, c=edge_color, s=6, zorder=4, alpha=0.5)
                        ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]),
                                color=edge_color, linewidth=1.5, alpha=0.6,
                                label=edge_label)
                        
                        # For circles: draw a reference circle patch on the plot
                        if is_circle and det_3d.centroid_3d is not None and det_3d.radius_cm > 0:
                            cx_cm = det_3d.centroid_3d[0] * 100 + ROBOT_OFFSET_X_CM
                            cy_cm = det_3d.centroid_3d[1] * 100 + ROBOT_OFFSET_Y_CM
                            ref_circle = patches.Circle(
                                (cx_cm, cy_cm), det_3d.radius_cm,
                                linewidth=1.5, edgecolor=edge_color,
                                facecolor='none', linestyle='--', alpha=0.5
                            )
                            ax.add_patch(ref_circle)
                        
                        # Centroid dot
                        if det_3d.centroid_3d is not None:
                            cy_cm = -(det_3d.centroid_3d[0] * 100) + ROBOT_OFFSET_X_CM # INVERTED X
                            cx_cm = det_3d.centroid_3d[1] * 100 + ROBOT_OFFSET_Y_CM
                            marker = 'D' if is_inner else 'o'
                            ax.scatter([cx_cm], [cy_cm], c=cent_color, s=80,
                                       zorder=6, marker=marker, edgecolors='white', linewidths=0.8)
                            # Shape-specific annotation
                            if is_circle and det_3d.radius_cm > 0:
                                ann_text = f"{shape_tag} R={det_3d.radius_cm:.1f}cm"
                            elif det_3d.length > 0:
                                ann_text = f"{shape_tag} {det_3d.length:.1f}x{det_3d.width:.1f}cm"
                            else:
                                ann_text = shape_tag
                            ax.annotate(ann_text,
                                        (cx_cm, cy_cm), textcoords="offset points",
                                        xytext=(8, 8), fontsize=7, color=edge_color, alpha=0.9)
                    
                    # ── 2. Rotated Reference Box for primary outer object ─────
                    if box_3d and box_3d.centroid_3d is not None and box_result:
                        cy_ref = -(box_3d.centroid_3d[0] * 100) + ROBOT_OFFSET_X_CM # INVERTED X
                        cx_ref = box_3d.centroid_3d[1] * 100 + ROBOT_OFFSET_Y_CM
                        angle = box_result.angle_deg
                        ref_rect = patches.Rectangle(
                            (cx_ref, cy_ref), 5, 7, linewidth=1.5,
                            edgecolor='#ff00ff', facecolor='none',
                            linestyle='--', alpha=0.7, label='5x7cm Ref'
                        )
                        ts = ax.transData
                        tr = transforms.Affine2D().rotate_deg_around(cx_ref, cy_ref, angle)
                        tr_center = transforms.Affine2D().translate(-2.5, -3.5)
                        ref_rect.set_transform(tr_center + tr + ts)
                        ax.add_patch(ref_rect)

                    # ── 3. Plot EXACT 4 Corners & Center on Graph ──────────
                    if "box_corners_2d" in app_state and app_state["box_corners_2d"]:
                        pts = app_state["box_corners_2d"]
                        axs = [p[0] for p in pts]
                        ays = [p[1] for p in pts]
                        
                        all_x_list.append(axs)
                        all_y_list.append(ays)
                        
                        # Plot red dots for corners & center
                        ax.plot(axs, ays, color='red', linestyle='None',
                                marker='o', markersize=6, zorder=10, label='Corners & Center')
                        
                        # Numbers for corner 1-4, 'C' for center
                        for idx, (px, py) in enumerate(zip(axs, ays)):
                            lbl = "C" if idx == 4 else str(idx + 1)
                            ax.annotate(lbl, (px, py), textcoords="offset points", 
                                        xytext=(4, 4), fontsize=9, color='yellow', zorder=11, fontweight='bold')

                    # ── 4. Auto-zoom to fit all plotted data ──────────────────
                    if all_x_list:
                        all_x = np.concatenate(all_x_list)
                        all_y = np.concatenate(all_y_list)
                        pad = max(4.0, (all_x.max() - all_x.min()) * 0.4 + 2)
                        ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
                        ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

                    # Legend
                    handles, labels = ax.get_legend_handles_labels()
                    if labels:
                        ax.legend(loc='lower right', fontsize=8, facecolor='#1a1a2e', labelcolor='#cccccc')
                    
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                    last_plot_time = time.time()

                cv2.imshow(win_name, display_img)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord('r'):
                    roi_state["selecting"] = True
                    roi_state["drawing"]   = False
                    roi_state["start"]     = None
                    roi_state["end"]       = None
                    print("[ROI] Selection mode ON — click & drag")
                elif key == ord('c'):
                    roi_state["roi"]       = None
                    roi_state["selecting"] = False
                    app_state["point"]     = None
                    app_state["probe_pts"] = []
                    app_state["frozen"]    = False
                    app_state["last_mask"] = None
                    app_state["probe_printed"] = False
                    all_detected = []
                    box_result = None
                    box_3d = None
                    print("[Reset] Cleared all and unblocked live frame.")
                    print("[Clear] All reset")
                elif key == ord('f'):
                    app_state["frozen"] = not app_state["frozen"]
                    if app_state["frozen"]:
                        app_state["frozen_img"] = color_image.copy()
                        app_state["frozen_depth"] = depth_frame
                        print("[Freeze] Mode ON")
                    else:
                        app_state["probe_pts"] = []
                        print("[Freeze] Mode OFF")
            except Exception as e:
                print(f"Error in main loop: {e}")
                traceback.print_exc()
                cv2.waitKey(2000) # give user time to see it
                break

    finally:

        print("Stopping camera...")
        plt.ioff()
        plt.close()
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
