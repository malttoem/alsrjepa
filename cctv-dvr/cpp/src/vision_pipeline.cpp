#include "../include/vision_pipeline.hpp"
#include <iostream>
#include <fstream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace cctv::vision {

VisionPipeline::VisionPipeline(const std::string& config_path)
    : config_path_(config_path), device_("cuda"), enable_fp16_(true) {}

VisionPipeline::~VisionPipeline() = default;

bool VisionPipeline::initialize() {
    std::cout << "[VisionPipeline] Initializing..." << std::endl;

    // Load configuration
    std::ifstream config_file(config_path_);
    if (!config_file.is_open()) {
        std::cerr << "Failed to open config: " << config_path_ << std::endl;
        return false;
    }

    json config;
    try {
        config_file >> config;
    } catch (const json::exception& e) {
        std::cerr << "JSON parse error: " << e.what() << std::endl;
        return false;
    }

    // Extract device and FP16 settings
    device_ = config.value("device", "cuda");
    enable_fp16_ = config.value("enable_fp16", true);

    // Initialize detectors if enabled
    if (config["models"]["face_detection"]["enabled"]) {
        face_detector_ = std::make_unique<FaceDetector>(device_);
        if (!face_detector_->load_model(
                config["models"]["face_detection"]["model_path"])) {
            std::cerr << "Failed to load face detection model" << std::endl;
            return false;
        }
        face_detector_->enable_fp16(enable_fp16_);
    }

    if (config["models"]["license_plate_detection"]["enabled"]) {
        plate_detector_ = std::make_unique<PlateDetector>(device_);
        if (!plate_detector_->load_model(
                config["models"]["license_plate_detection"]["model_path"])) {
            std::cerr << "Failed to load plate detection model" << std::endl;
            return false;
        }
    }

    std::cout << "[VisionPipeline] Ready" << std::endl;
    return true;
}

void VisionPipeline::process_frame(const cv::Mat& frame) {
    if (frame.empty()) {
        std::cerr << "Empty frame received" << std::endl;
        return;
    }

    // Run detections in parallel (ideally with threading)
    if (face_detector_) {
        last_faces_ = face_detector_->detect(frame);
    }

    if (plate_detector_) {
        last_plates_ = plate_detector_->detect(frame);
    }

    // TODO: Pose, activity, anomaly detection
}

void VisionPipeline::process_frame_batch(const std::vector<cv::Mat>& frames) {
    for (const auto& frame : frames) {
        process_frame(frame);
    }
}

}  // namespace cctv::vision
