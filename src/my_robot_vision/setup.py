from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'my_robot_vision'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch files
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='smal',
    maintainer_email='vigneshchinna191@gmail.com',
    description='YOLO vision + pick-and-place for robotic arm with RealSense D435',
    license='MIT',
    tests_require=['pytest'],
    scripts=['scripts/calibrate_and_pick.py'],
    entry_points={
        'console_scripts': [
            'color_detector = my_robot_vision.color_detector:main',
            'yolo_pick_node = my_robot_vision.yolo_pick_node:main',
            'contour_trace_node = my_robot_vision.contour_trace_node:main',
            'depth_to_pointcloud = my_robot_vision.depth_to_pointcloud:main',
            'surface_sweep_node = my_robot_vision.surface_sweep_node:main',
            'record_kinematics = scripts.record_kinematics:main',
        ],
    },
)
