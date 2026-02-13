cmake_minimum_required(VERSION 3.8)
project(my_robot_description)

# Compiler warnings
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies
find_package(ament_cmake REQUIRED)

##################################################
# Install folders (VERY IMPORTANT FOR ROS2)
##################################################

# Launch files
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

# URDF files
install(
  DIRECTORY urdf
  DESTINATION share/${PROJECT_NAME}
)

# Mesh files
install(
  DIRECTORY meshes
  DESTINATION share/${PROJECT_NAME}
)

# Config files (controllers.yaml etc)
install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# World files
install(
  DIRECTORY worlds
  DESTINATION share/${PROJECT_NAME}
)

# Model files (AWS RoboMaker models, etc.)
install(
  DIRECTORY models
  DESTINATION share/${PROJECT_NAME}
)

##################################################
# Testing (Optional)
##################################################

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)

  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)

  ament_lint_auto_find_test_dependencies()
endif()

##################################################
# Finalize Package
##################################################

ament_package()

