#include "../include/vision_pipeline.hpp"
#include <iostream>
#include <filesystem>

namespace cctv::vision {

// Model validation and caching utilities
namespace model_utils {

bool validate_model_file(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        std::cerr << "Model file not found: " << path << std::endl;
        return false;
    }
    if (!std::filesystem::is_regular_file(path)) {
        std::cerr << "Not a regular file: " << path << std::endl;
        return false;
    }
    return true;
}

std::string get_cached_model_path(const std::string& model_name) {
    std::string cache_dir = "./cache/tensorrt";
    std::filesystem::create_directories(cache_dir);
    return cache_dir + "/" + model_name + ".trt";
}

}  // namespace model_utils

}  // namespace cctv::vision
