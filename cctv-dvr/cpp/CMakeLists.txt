cmake_minimum_required(VERSION 3.20)
project(cctv-dvr-cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)

# Find required packages
find_package(CUDA REQUIRED)
find_package(OpenCV REQUIRED)
find_package(TensorRT REQUIRED)

# ONNX Runtime
find_package(ONNXRuntime REQUIRED)

# Include directories
include_directories(
    ${CUDA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${TensorRT_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Source files
set(VISION_SOURCES
    src/vision_pipeline.cpp
    src/face_detector.cpp
    src/face_recognizer.cpp
    src/plate_detector.cpp
    src/pose_estimator.cpp
    src/activity_classifier.cpp
    src/anomaly_detector.cpp
    src/model_loader.cpp
)

set(AUDIO_SOURCES
    src/audio_processor.cpp
)

# Vision library
add_library(vision_pipeline SHARED ${VISION_SOURCES})
target_link_libraries(vision_pipeline
    ${CUDA_LIBRARIES}
    ${OpenCV_LIBS}
    ${TensorRT_LIBRARIES}
    ${ONNXRUNTIME_LIBRARIES}
    cudnn
)

# Audio library
add_library(audio_processor SHARED ${AUDIO_SOURCES})
target_link_libraries(audio_processor
    ${OpenCV_LIBS}
)

# Installation
install(TARGETS vision_pipeline audio_processor
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
