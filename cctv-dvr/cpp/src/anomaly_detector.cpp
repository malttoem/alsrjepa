#include "../include/vision_pipeline.hpp"
#include <iostream>

namespace cctv::vision {

AnomalyDetector::AnomalyDetector(const std::string& device)
    : session_(nullptr), anomaly_threshold_(0.7f) {}

AnomalyDetector::~AnomalyDetector() {
    if (session_) delete session_;
}

bool AnomalyDetector::load_model(const std::string& model_path) {
    try {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);

        std::string model_full_path = model_path + "/anomaly_detection.onnx";
        session_ = new Ort::Session(nullptr, model_full_path.c_str(),
                                     session_options);

        std::cout << "[AnomalyDetector] Model loaded successfully" << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[AnomalyDetector] ONNX Runtime error: " << e.what()
                  << std::endl;
        return false;
    }
}

void AnomalyDetector::set_confidence_threshold(float threshold) {
    anomaly_threshold_ = threshold;
}

void AnomalyDetector::enable_fp16(bool enable) {
    // FP16 configuration
}

AnomalyDetection AnomalyDetector::detect(
    const std::vector<cv::Mat>& frame_sequence) {
    AnomalyDetection detection;
    detection.anomaly_type = "none";
    detection.confidence = 0.0f;

    if (!session_ || frame_sequence.empty()) {
        return detection;
    }

    try {
        // TODO: Implement 3D-CNN anomaly detection
        // Detects: fighting, intrusion, abandoned_item, loitering, falling
    } catch (const Ort::Exception& e) {
        std::cerr << "[AnomalyDetector] Inference error: " << e.what()
                  << std::endl;
    }

    return detection;
}

}  // namespace cctv::vision
