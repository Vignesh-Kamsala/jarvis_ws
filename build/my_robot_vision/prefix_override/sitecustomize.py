import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/smal/Pictures/robotic-hand/jarvis_ws/install/my_robot_vision'
