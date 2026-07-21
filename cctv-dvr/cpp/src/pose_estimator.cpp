#include "../include/vision_pipeline.hpp"
#include <iostream>

namespace cctv::vision {

PoseEstimator::PoseEstimator(const std::string& device)
    : session_(nullptr), confidence_threshold_(0.3f) {}

PoseEstimator::~PoseEstimator() {
    if (session_) delete session_;
}

bool PoseEstimator::load_model(const std::string& model_path) {
    try {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);

        std::string model_full_path = model_path + "/hrnet_pose.onnx";
        session_ = new Ort::Session(nullptr, model_full_path.c_str(),
                                     session_options);

        std::cout << "[PoseEstimator] Model loaded successfully" << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[PoseEstimator] ONNX Runtime error: " << e.what()
                  << std::endl;
        return false;
    }
}

void PoseEstimator::set_confidence_threshold(float threshold) {
    confidence_threshold_ = threshold;
}

void PoseEstimator::enable_fp16(bool enable) {
    // FP16 configuration
}

std::vector<PoseEstimation> PoseEstimator::estimate(const cv::Mat& frame) {
    std::vector<PoseEstimation> estimations;

    if (!session_ || frame.empty()) {
        return estimations;
    }

    try {
        // TODO: Implement pose estimation
        // Returns 17 COCO keypoints per person detected
    } catch (const Ort::Exception& e) {
        std::cerr << "[PoseEstimator] Inference error: " << e.what()
                  << std::endl;
    }

    return estimations;
}

}  // namespace cctv::vision
