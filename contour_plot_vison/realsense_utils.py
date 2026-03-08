import pyrealsense2 as rs
import numpy as np
import cv2
import logging

class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=90):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Get device product line for setting a supporting resolution
        pipeline_wrapper = rs.pipeline_wrapper(self.pipeline)
        pipeline_profile = self.config.resolve(pipeline_wrapper)
        device = pipeline_profile.get_device()
        device_product_line = str(device.get_info(rs.camera_info.product_line))

        found_rgb = False
        for s in device.sensors:
            if s.get_info(rs.camera_info.name) == 'RGB Camera':
                found_rgb = True
                break
        if not found_rgb:
            logging.warning("The demo requires Depth camera with Color sensor")

        # Note: 90 FPS requires the USB 3.0 connection and specific resolutions (e.g. 848x480 or 640x480)
        # We use rs.format.any for color so it can fallback to YUYV on USB 2.0 without crashing
        try:
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.any, self.fps)
            # Start streaming
            self.profile = self.pipeline.start(self.config)
        except RuntimeError as e:
            logging.warning(f"Failed to start at {self.fps} FPS. Falling back to 30 FPS. Error: {e}")
            self.fps = 30
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.any, self.fps)
            self.profile = self.pipeline.start(self.config)

        # Getting the depth sensor's depth scale (see rs-align example for explanation)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        # Create an align object
        # rs.align allows us to perform alignment of depth frames to others frames
        # The "align_to" is the stream type to which we plan to align depth frames.
        align_to = rs.stream.color
        self.align = rs.align(align_to)

        # Get stream profile and camera intrinsics
        color_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.color))
        self.intrinsics = color_profile.get_intrinsics()

    def get_frames(self):
        """
        Wait for a coherent pair of frames: depth and color.
        Returns:
            aligned_depth_frame: The depth frame aligned to the color frame
            color_image: The numpy array of the color frame
        """
        # Wait for a coherent pair of frames (color + depth) with 1s timeout
        frames = self.pipeline.wait_for_frames(1000)

        # Align the depth frame to color frame
        aligned_frames = self.align.process(frames)

        # Get aligned frames
        aligned_depth_frame = aligned_frames.get_depth_frame() # aligned_depth_frame is a 640x480 depth image
        color_frame = aligned_frames.get_color_frame()

        # Validate that both frames are valid
        if not aligned_depth_frame or not color_frame:
            return None, None

        color_image = np.asanyarray(color_frame.get_data())

        # If we fallback to ANY format, we might get RGB instead of BGR. OpenCV needs BGR.
        # rs.format.rgb8 means the array is RGB. rs.format.bgr8 means the array is BGR.
        profile = color_frame.get_profile()
        if profile.format() == rs.format.rgb8:
            color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
        elif profile.format() == rs.format.yuyv:
            color_image = cv2.cvtColor(color_image, cv2.COLOR_YUV2BGR_YUYV)

        return aligned_depth_frame, color_image

    def stop(self):
        """Stop the camera pipeline."""
        self.pipeline.stop()

def get_3d_coordinate(depth_frame, intrinsics, x, y):
    """
    Given a pyrealsense2 depth frame, intrinsic parameters, and 2d pixel coords (x, y),
    returns the 3D (X, Y, Z) coordinates in meters.
    """
    # Ensure x, y are integers within bounds
    width = intrinsics.width
    height = intrinsics.height
    
    x = int(np.clip(x, 0, width - 1))
    y = int(np.clip(y, 0, height - 1))

    # Get depth at pixel (x, y) - returned in meters
    depth = depth_frame.get_distance(x, y)

    # Deproject pixel to point in 3D
    result = rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], depth)
    
    # result is [X, Y, Z] in meters
    return result
