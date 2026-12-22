cmake_minimum_required(VERSION 3.8)
project(skateboard_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
# Gazebo Harmonic through the ROS 2 Jazzy vendor packages (installed with ros_gz)
find_package(gz_sim_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)
find_package(gz_transport_vendor REQUIRED)
find_package(gz-transport REQUIRED)
find_package(gz_msgs_vendor REQUIRED)
find_package(gz-msgs REQUIRED)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# PopFlick: Gazebo world system for pop + front-foot flick attempts (see src/pop_flick_system.cpp)
add_library(PopFlick SHARED src/pop_flick_system.cpp)
target_link_libraries(PopFlick
  gz-sim::gz-sim gz-plugin::register gz-transport::gz-transport gz-msgs::gz-msgs
  ament_index_cpp::ament_index_cpp)
# link only the libraries the plugin really uses (Ubuntu does this by default; conda/other toolchains may not)
target_link_options(PopFlick PRIVATE "LINKER:--as-needed")
install(TARGETS PopFlick LIBRARY DESTINATION lib)

# the weight controller's landing predictor in C (flip_control.py loads it with ctypes; numpy fallback)
add_library(flip_predictor SHARED src/flip_predictor.c)
target_compile_options(flip_predictor PRIVATE -O3)
target_link_libraries(flip_predictor m)
install(TARGETS flip_predictor LIBRARY DESTINATION lib/${PROJECT_NAME})

# checks the C++ deck surface against points exported from the Python model
add_executable(deck_surface_check test/deck_surface_check.cpp)
install(TARGETS deck_surface_check DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY urdf meshes config worlds launch rviz doc
  DESTINATION share/${PROJECT_NAME})

install(PROGRAMS scripts/flick.py scripts/move_weights.py scripts/run_attempt.py
  scripts/flip_controller.py scripts/flip_control.py scripts/record_camera.py
  scripts/trick_analysis.py scripts/trick_analyzer.py scripts/trick_report.py
  DESTINATION lib/${PROJECT_NAME})

# lets Gazebo find libPopFlick.so when this workspace is sourced
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

ament_package()
