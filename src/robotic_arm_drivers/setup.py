from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'robotic_arm_drivers'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Install launch files
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py'))),
        # Install config files
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='smal',
    maintainer_email='smal@todo.todo',
    description='PCA9685 servo driver for controlling a physical robotic arm via ROS2',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pca9685_hardware_node = robotic_arm_drivers.pca9685_hardware_node:main',
            'joint_calibration_node = robotic_arm_drivers.joint_calibration_node:main',
            'vision_pick_node = robotic_arm_drivers.vision_pick_node:main',
            'joint_feedback_controller = robotic_arm_drivers.joint_feedback_controller:main',
        ],
    },
)
