# require CMake 2.8 or greater
cmake_minimum_required(VERSION 2.8)

# declare project
project(video-viewer LANGUAGES CXX)

# import jetson-inference and jetson-utils packages.
# note that if you didn't do "sudo make install"
# while building jetson-inference, this will error.
find_package(jetson-utils)
find_package(jetson-inference)

# CUDA is required
find_package(CUDA)

# add directory for libnvbuf-utils to program
link_directories(/usr/lib/aarch64-linux-gnu/tegra)

# compile the program
cuda_add_executable(video_viewer video_viewer.cu)

# link to jetson-inference library
target_link_libraries(video_viewer jetson-inference jetson-utils)