import cv2
import numpy as np
import torch
from ultralytics import SAM
import logging

logger = logging.getLogger(__name__)

class SAMDetector:
    def __init__(self, model_path="mobile_sam.pt"):
        """
        Initialize the SAM model.
        Uses CPU by default on low-VRAM devices (Jetson) to avoid OOM.
        """
        # Default to CPU — CUDA on Jetson causes NvMap OOM errors
        # with repeated SAM calls (especially nested detection)
        self.device = "cpu"
        if torch.cuda.is_available():
            try:
                total_mem = torch.cuda.get_device_properties(0).total_memory
                # Only use CUDA if >4 GB VRAM available
                if total_mem > 4 * 1024**3:
                    self.device = "cuda"
                else:
                    logger.info(f"Low VRAM ({total_mem/1024**3:.1f} GB) — using CPU for SAM")
            except Exception:
                pass  # stay on CPU
        
        self.model_path = model_path  # store for CPU reload
        logger.info(f"Initializing SAM ({model_path}) on {self.device}...")
        print(f"[SAM] Loading model on {self.device}...")
        try:
            self.model = SAM(model_path)
            logger.info(f"SAM model {model_path} loaded.")
        except Exception as e:
            logger.error(f"Failed to load SAM model: {e}")
            self.model = None

    def _cleanup_cuda(self):
        """Free CUDA cache to prevent NvMap OOM on Jetson."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def segment_at_point(self, image, x, y):
        """
        Segment an object at the specific pixel (x, y).
        Returns a binary mask (uint8, 255 for object) or None.
        """
        if self.model is None:
            return None

        try:
            self._cleanup_cuda()
            results = self.model.predict(image, points=[[x, y]], labels=[1], device=self.device, verbose=False)
            self._cleanup_cuda()
            
            if not results or len(results) == 0:
                return None
            
            result = results[0]
            if result.masks is None:
                return None
            
            mask = result.masks.data[0].cpu().numpy()
            mask = (mask * 255).astype(np.uint8)
            
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            return mask
        except Exception as e:
            logger.error(f"SAM predict failed: {e}")
            err_str = str(e)
            # Catch all CUDA/NvMap/NVML errors and fall back to CPU
            cuda_errors = ["CUDA", "NVML", "NvMap", "out of memory", "INTERNAL ASSERT"]
            if any(keyword in err_str for keyword in cuda_errors) and self.device == "cuda":
                logger.warning("Switching SAM to CPU due to CUDA/NvMap memory issue.")
                print("[SAM] CUDA OOM — reloading model on CPU permanently")
                self.device = "cpu"
                self._cleanup_cuda()
                # Reload the model entirely on CPU (CUDA-corrupted model is unusable)
                try:
                    self.model = SAM(self.model_path)
                    print(f"[SAM] Model reloaded on CPU successfully")
                except Exception as reload_err:
                    logger.error(f"Failed to reload SAM on CPU: {reload_err}")
                    self.model = None
                    return None
                return self.segment_at_point(image, x, y)
            return None

    def detect_upper_objects(self, image, depth_mask):
        """
        Finds objects in the depth mask and segments them using SAM.
        Returns a list of BoxResult objects.
        """
        if self.model is None:
            return [], []

        contours, _ = cv2.findContours(depth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results, masks = [], []
        for cnt in contours:
            if cv2.contourArea(cnt) < 500:
                continue
            
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            mask = self.segment_at_point(image, cx, cy)
            if mask is not None:
                res = self.get_box_result(mask, image)
                if res:
                    results.append(res)
                    masks.append(mask)
        return results, masks

    def detect_nested_objects(self, image, depth_mask, min_area=500):
        """
        Detect objects including nested ones (object inside another object).
        Uses RETR_TREE hierarchy to find parent-child contour relationships.
        
        Returns:
            all_results: list of BoxResult (each tagged with label="outer" or "inner")
            all_masks:   list of corresponding masks
        """
        if self.model is None:
            return [], []

        # 1. Find elevated contours from depth mask
        contours, _ = cv2.findContours(depth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        all_results = []
        all_masks = []
        seen_centroids = []  # avoid duplicate SAM calls
        
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Skip if we already segmented near this point
            if any(abs(cx - sx) < 30 and abs(cy - sy) < 30 for sx, sy in seen_centroids):
                continue
            seen_centroids.append((cx, cy))
            
            # 2. Get SAM mask for this contour centroid
            mask = self.segment_at_point(image, cx, cy)
            if mask is None:
                continue
            
            # 3. Use RETR_TREE to find hierarchy (parent + child contours)
            nested_results, nested_masks = self._extract_nested_from_mask(mask, image, min_area)
            all_results.extend(nested_results)
            all_masks.extend(nested_masks)
        
        # 4. If we only got outer objects, also try to find inner objects
        #    by looking for depth contours INSIDE the outer contours
        if all_results and all(r.label == "outer" for r in all_results):
            # Try segmenting at different points inside the outer object
            for outer_res in list(all_results):
                if outer_res.contour is None:
                    continue
                inner_results = self._find_inner_objects(
                    image, depth_mask, outer_res, min_area, seen_centroids
                )
                all_results.extend(inner_results)
        
        return all_results, all_masks
    
    def _extract_nested_from_mask(self, mask, image, min_area=500):
        """
        Given a single SAM mask, use RETR_TREE to extract parent and child contours.
        Returns separate BoxResult + mask for outer and inner objects.
        """
        from box_detector import BoxResult
        
        results = []
        masks_out = []
        
        # Find contours with full hierarchy
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            return results, masks_out
        
        hierarchy = hierarchy[0]  # shape: (N, 4) → [next, prev, child, parent]
        
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            
            parent_idx = hierarchy[i][3]  # parent index
            
            if parent_idx == -1:
                # Top-level contour → outer object
                label = "outer"
            else:
                # Has a parent → inner object
                label = "inner"
            
            # Create a clean mask for this specific contour
            cnt_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
            
            res = self._contour_to_box_result(cnt, image, label)
            if res:
                results.append(res)
                masks_out.append(cnt_mask)
        
        # If only one result found (no hierarchy nesting), label it outer
        if len(results) == 1:
            results[0].label = "outer"
        
        return results, masks_out

    def _find_inner_objects(self, image, depth_mask, outer_result, min_area=500, seen_centroids=None):
        """
        Look for smaller depth contours INSIDE an outer object's contour.
        This catches cases where SAM segments the outer but a separate inner
        object exists at a different depth.
        """
        if seen_centroids is None:
            seen_centroids = []
        
        inner_results = []
        
        # Create a mask of the outer contour region
        h, w = image.shape[:2]
        outer_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(outer_mask, [outer_result.contour], -1, 255, -1)
        
        # Find depth contours that are INSIDE the outer contour
        # Use the depth mask restricted to the outer region
        inner_depth = cv2.bitwise_and(depth_mask, outer_mask)
        
        contours, _ = cv2.findContours(inner_depth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            # Skip if this contour is basically the same as the outer one
            if area > outer_result.area * 0.85:
                continue
            
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Make sure centroid is truly inside the outer contour
            if cv2.pointPolygonTest(outer_result.contour, (float(cx), float(cy)), False) < 0:
                continue
            
            # Skip seen centroids
            if any(abs(cx - sx) < 30 and abs(cy - sy) < 30 for sx, sy in seen_centroids):
                continue
            seen_centroids.append((cx, cy))
            
            # Try SAM segmentation at this inner point
            inner_mask = self.segment_at_point(image, cx, cy)
            if inner_mask is not None:
                res = self.get_box_result(inner_mask, image)
                if res and res.area < outer_result.area * 0.85:
                    res.label = "inner"
                    inner_results.append(res)
        
        return inner_results

    def _contour_to_box_result(self, cnt, image, label=None):
        """Convert a single contour to a BoxResult with a label."""
        from box_detector import BoxResult
        
        area = cv2.contourArea(cnt)
        if area < 100:
            return None
        
        # Oriented bounding rectangle
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        (rx, ry), (rw, rh), angle = rect
        if rw > rh:
            width_px, height_px = rh, rw
            angle = angle + 90
        else:
            width_px, height_px = rw, rh

        M = cv2.moments(cnt)
        centroid = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])) if M["m00"] != 0 else (0, 0)
        
        x, y, w, h = cv2.boundingRect(cnt)
        bbox = (x, y, x+w, y+h)
        
        return BoxResult(
            corners_2d=box,
            edge_points_2d=cnt.squeeze(),
            contour=cnt,
            area=area,
            centroid_2d=centroid,
            width_px=width_px,
            height_px=height_px,
            angle_deg=angle,
            bbox=bbox,
            label=label,
        )

    def get_box_result(self, mask, image):
        """
        Converts a binary mask into a BoxResult object for compatibility with xyz_extractor.
        """
        from box_detector import BoxResult
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        
        # Oriented bounding rectangle
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # Calculate angle and dimensions
        (rx, ry), (rw, rh), angle = rect
        if rw > rh:
            width_px, height_px = rh, rw
            angle = angle + 90
        else:
            width_px, height_px = rw, rh

        # Centroid
        M = cv2.moments(cnt)
        centroid = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])) if M["m00"] != 0 else (0,0)
        
        # Bounding box
        x, y, w, h = cv2.boundingRect(cnt)
        bbox = (x, y, x+w, y+h)
        
        return BoxResult(
            corners_2d=box,
            edge_points_2d=cnt.squeeze(),
            contour=cnt,
            area=area,
            centroid_2d=centroid,
            width_px=width_px,
            height_px=height_px,
            angle_deg=angle,
            bbox=bbox
        )

    def sample_edge_between_corners(self, mask, click1, click2, num_points=10):
        """
        Snaps click1 and click2 to the nearest corners of the SAM rectangle 
        and samples num_points along the perimeter path (clockwise).
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, []
        
        cnt = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int0(box) # 4 corners
        
        # 1. Snap clicks to corners
        def get_closest_idx(click, corners):
            dist = [np.linalg.norm(np.array(click) - np.array(c)) for c in corners]
            return np.argmin(dist)
        
        idx1 = get_closest_idx(click1, box)
        idx2 = get_closest_idx(click2, box)
        
        if idx1 == idx2:
            # If they picked the same corner, just return that point multiple times or an error
            return box, [tuple(box[idx1])] * num_points

        # 2. Build the path sequence (clockwise)
        path_corners = []
        curr = idx1
        while curr != idx2:
            path_corners.append(box[curr])
            curr = (curr + 1) % 4
        path_corners.append(box[idx2])
        
        # 3. Calculate total path length
        path_segments = []
        total_len = 0
        for i in range(len(path_corners) - 1):
            p1, p2 = path_corners[i], path_corners[i+1]
            l = np.linalg.norm(p1 - p2)
            path_segments.append((p1, p2, l))
            total_len += l
            
        if total_len == 0:
            return box, [tuple(box[idx1])] * num_points

        # 4. Interpolate points
        sampled_pts = []
        spacing = total_len / (num_points - 1)
        
        # Add start point
        sampled_pts.append(tuple(path_corners[0].astype(int)))
        
        curr_p_idx = 0
        accum_dist = 0
        for i in range(1, num_points - 1):
            target_dist = i * spacing
            
            # Find which segment contains this distance
            while curr_p_idx < len(path_segments):
                p1, p2, l = path_segments[curr_p_idx]
                if accum_dist + l >= target_dist:
                    # Found the segment
                    t = (target_dist - accum_dist) / l
                    pt = p1 + t * (p2 - p1)
                    sampled_pts.append(tuple(pt.astype(int)))
                    break
                else:
                    accum_dist += l
                    curr_p_idx += 1
        
        # Add end point
        sampled_pts.append(tuple(path_corners[-1].astype(int)))
        
        return box, sampled_pts

    def fit_rect_and_sample(self, mask, num_points=10):
        """
        Fits a rotated rectangle, orders corners (top-left first), 
        and samples 10 points along the ENTIRE perimeter.
        Returns (rect_corners, sampled_points_2d).
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, []
        
        cnt = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.array(box, dtype=np.float32)

        # 1. Order corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left
        # Sum of coords (x+y) gives top-left (min) and bottom-right (max)
        # Difference (y-x) gives top-right (min) and bottom-left (max)
        s = box.sum(axis=1)
        ordered = np.zeros((4, 2), dtype=np.float32)
        ordered[0] = box[np.argmin(s)]     # Top-left
        ordered[2] = box[np.argmax(s)]     # Bottom-right
        
        diff = np.diff(box, axis=1)        # [y-x]
        ordered[1] = box[np.argmin(diff)]  # Top-right
        ordered[3] = box[np.argmax(diff)]  # Bottom-left
        
        # 2. Continuous path interpolation (including loop back to start)
        path_corners = np.vstack([ordered, ordered[0]])
        path_segments = []
        total_len = 0
        for i in range(4):
            p1, p2 = path_corners[i], path_corners[i+1]
            l = np.linalg.norm(p1 - p2)
            path_segments.append((p1, p2, l))
            total_len += l
            
        if total_len == 0:
            return ordered, [tuple(ordered[0].astype(int))] * num_points

        # 3. Sample num_points along perimeter
        sampled_pts = []
        spacing = total_len / num_points # Close the loop
        
        curr_p_idx = 0
        accum_dist = 0
        for i in range(num_points):
            target_dist = i * spacing
            
            # Find segment
            while curr_p_idx < len(path_segments):
                p1, p2, l = path_segments[curr_p_idx]
                if accum_dist + l >= target_dist - 1e-5: # Small epsilon
                    t = (target_dist - accum_dist) / l if l > 0 else 0
                    pt = p1 + t * (p2 - p1)
                    sampled_pts.append(tuple(pt.astype(int)))
                    break
                else:
                    accum_dist += l
                    curr_p_idx += 1
        
        return ordered, sampled_pts
