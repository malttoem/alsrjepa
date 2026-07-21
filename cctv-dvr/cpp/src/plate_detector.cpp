#include "../include/vision_pipeline.hpp"
#include <iostream>

namespace cctv::vision {

PlateDetector::PlateDetector(const std::string& device)
    : session_detection_(nullptr),
      session_ocr_(nullptr),
      confidence_threshold_(0.6f) {}

PlateDetector::~PlateDetector() {
    if (session_detection_) delete session_detection_;
    if (session_ocr_) delete session_ocr_;
}

bool PlateDetector::load_model(const std::string& model_path) {
    try {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);

        // Load plate detection model
        std::string detection_model_path = model_path + "/plate_detection.onnx";
        session_detection_ = new Ort::Session(
            nullptr, detection_model_path.c_str(), session_options);

        // Load OCR model
        std::string ocr_model_path = model_path + "/plate_ocr.onnx";
        session_ocr_ = new Ort::Session(
            nullptr, ocr_model_path.c_str(), session_options);

        std::cout << "[PlateDetector] Models loaded successfully" << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[PlateDetector] ONNX Runtime error: " << e.what()
                  << std::endl;
        return false;
    }
}

void PlateDetector::set_confidence_threshold(float threshold) {
    confidence_threshold_ = threshold;
}

void PlateDetector::enable_fp16(bool enable) {
    // FP16 configuration
}

std::vector<PlateDetection> PlateDetector::detect(const cv::Mat& frame) {
    std::vector<PlateDetection> detections;

    if (!session_detection_ || frame.empty()) {
        return detections;
    }

    try {
        // Preprocess
        cv::Mat blob = cv::dnn::blobFromImage(
            frame,
            1.0 / 255.0,  // scale
            cv::Size(640, 640),  // size
            cv::Scalar(),  // mean
            true  // swapRB
        );

        // TODO: Detection and OCR inference
        // For each detected plate:
        //   - Extract plate region
        //   - Run OCR model
        //   - Create PlateDetection object

    } catch (const Ort::Exception& e) {
        std::cerr << "[PlateDetector] Inference error: " << e.what()
                  << std::endl;
    }

    return detections;
}

std::string PlateDetector::ocr_plate(const cv::Mat& plate_region) {
    // TODO: Implement OCR using session_ocr_
    return "";
}

}  // namespace cctv::vision
