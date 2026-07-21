#include "../include/vision_pipeline.hpp"
#include <iostream>

namespace cctv::vision {

ActivityClassifier::ActivityClassifier(const std::string& device)
    : session_(nullptr), sequence_length_(16) {}

ActivityClassifier::~ActivityClassifier() {
    if (session_) delete session_;
}

bool ActivityClassifier::load_model(const std::string& model_path) {
    try {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);

        std::string model_full_path = model_path + "/activity_classifier.onnx";
        session_ = new Ort::Session(nullptr, model_full_path.c_str(),
                                     session_options);

        std::cout << "[ActivityClassifier] Model loaded successfully"
                  << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[ActivityClassifier] ONNX Runtime error: " << e.what()
                  << std::endl;
        return false;
    }
}

void ActivityClassifier::set_confidence_threshold(float threshold) {
    // Configuration
}

void ActivityClassifier::enable_fp16(bool enable) {
    // FP16 configuration
}

ActivityPrediction ActivityClassifier::classify(
    const std::vector<PoseEstimation>& pose_sequence) {
    ActivityPrediction prediction;
    prediction.activity_type = "unknown";
    prediction.confidence = 0.0f;

    if (!session_ || pose_sequence.size() < sequence_length_) {
        return prediction;
    }

    try {
        // TODO: Implement activity classification from pose sequence
        // Extracts keypoint sequence and feeds to 3D-CNN
    } catch (const Ort::Exception& e) {
        std::cerr << "[ActivityClassifier] Inference error: " << e.what()
                  << std::endl;
    }

    return prediction;
}

}  // namespace cctv::vision
