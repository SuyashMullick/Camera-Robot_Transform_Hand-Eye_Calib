cmake_minimum_required(VERSION 3.10)
project(HandEyeSolver)

set(CMAKE_CXX_STANDARD 14)

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(handeye_solver handeye_solver.cpp)
target_link_libraries(handeye_solver ${OpenCV_LIBS})
