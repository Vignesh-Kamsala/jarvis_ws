import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/smal/Pictures/robotic-hand/jarvis_ws/install/robotic_arm_drivers'
