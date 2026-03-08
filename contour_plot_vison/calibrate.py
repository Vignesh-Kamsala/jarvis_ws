import cv2
import numpy as np
import json
import os
from realsense_utils import RealSenseCamera

# Default config path
CONFIG_FILE = "config.json"

def empty_callback(val):
    pass

def setup_trackbars():
    cv2.namedWindow("Trackbars", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Trackbars", 400, 300)
    
    # Load past settings if they exist
    h_min, h_max = 0, 179
    s_min, s_max = 0, 255
    v_min, v_max = 0, 255
    
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = json.load(f)
                h_min, h_max = data.get("h_min", 0), data.get("h_max", 179)
                s_min, s_max = data.get("s_min", 0), data.get("s_max", 255)
                v_min, v_max = data.get("v_min", 0), data.get("v_max", 255)
                print(f"Loaded config: {data}")
        except Exception as e:
            print(f"Error loading config: {e}")

    cv2.createTrackbar("H Min", "Trackbars", h_min, 179, empty_callback)
    cv2.createTrackbar("H Max", "Trackbars", h_max, 179, empty_callback)
    cv2.createTrackbar("S Min", "Trackbars", s_min, 255, empty_callback)
    cv2.createTrackbar("S Max", "Trackbars", s_max, 255, empty_callback)
    cv2.createTrackbar("V Min", "Trackbars", v_min, 255, empty_callback)
    cv2.createTrackbar("V Max", "Trackbars", v_max, 255, empty_callback)

def get_trackbar_values():
    h_min = cv2.getTrackbarPos("H Min", "Trackbars")
    h_max = cv2.getTrackbarPos("H Max", "Trackbars")
    s_min = cv2.getTrackbarPos("S Min", "Trackbars")
    s_max = cv2.getTrackbarPos("S Max", "Trackbars")
    v_min = cv2.getTrackbarPos("V Min", "Trackbars")
    v_max = cv2.getTrackbarPos("V Max", "Trackbars")
    return (h_min, s_min, v_min), (h_max, s_max, v_max)

def save_config(lower, upper):
    data = {
        "h_min": lower[0],
        "s_min": lower[1],
        "v_min": lower[2],
        "h_max": upper[0],
        "s_max": upper[1],
        "v_max": upper[2]
    }
    with open(CONFIG_FILE, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Saved config to {CONFIG_FILE}")

def main():
    print("Starting calibration. Press 's' to save config, 'q' or ESC to quit.")
    camera = RealSenseCamera(width=640, height=480, fps=30)
    setup_trackbars()

    try:
        while True:
            _, color_image = camera.get_frames()
            if color_image is None:
                continue

            # Convert to HSV
            hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
            
            # Get current trackbar positions
            lower, upper = get_trackbar_values()
            
            # Apply color mask
            mask = cv2.inRange(hsv, lower, upper)
            
            # Bitwise-AND mask and original image
            res = cv2.bitwise_and(color_image, color_image, mask=mask)
            
            cv2.imshow("Original", color_image)
            cv2.imshow("Mask", mask)
            cv2.imshow("Result", res)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                save_config(lower, upper)
            elif key == ord('q') or key == 27:
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
