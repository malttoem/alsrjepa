#include "../include/vision_pipeline.hpp"
#include <iostream>
#include <uuid/uuid.h>

namespace cctv::vision {

FaceDetector::FaceDetector(const std::string& device)
    : session_detection_(nullptr),
      session_recognition_(nullptr),
      env_(ORT_LOGGING_LEVEL_WARNING, "FaceDetector"),
      confidence_threshold_(0.5f),
      use_fp16_(false) {}

FaceDetector::~FaceDetector() {
    if (session_detection_) delete session_detection_;
    if (session_recognition_) delete session_recognition_;
}

bool FaceDetector::load_model(const std::string& model_path) {
    try {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        // For CUDA provider
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);

        // Load detection model (YOLOv8)
        std::string detection_model_path = model_path + "/face_detection.onnx";
        session_detection_ = new Ort::Session(
            env_, detection_model_path.c_str(), session_options);

        // Load recognition model (ArcFace)
        std::string recognition_model_path = model_path + "/arcface.onnx";
        session_recognition_ = new Ort::Session(
            env_, recognition_model_path.c_str(), session_options);

        std::cout << "[FaceDetector] Models loaded successfully" << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[FaceDetector] ONNX Runtime error: " << e.what()
                  << std::endl;
        return false;
    }
}

void FaceDetector::set_confidence_threshold(float threshold) {
    confidence_threshold_ = threshold;
}

void FaceDetector::enable_fp16(bool enable) { use_fp16_ = enable; }

std::vector<FaceDetection> FaceDetector::detect(const cv::Mat& frame) {
    std::vector<FaceDetection> detections;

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

        // Prepare input
        Ort::MemoryInfo memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<int64_t> input_shape = {1, 3, 640, 640};
        std::vector<float> input_data(blob.begin<float>(), blob.end<float>());

        const char* input_names[] = {"images"};
        const char* output_names[] = {"output0"};

        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(Ort::Value::CreateTensor<float>(
            memory_info, input_data.data(), input_data.size(),
            input_shape.data(), input_shape.size()));

        // Run inference
        auto output_tensors = session_detection_->Run(
            Ort::RunOptions{nullptr}, input_names, input_tensors.data(), 1,
            output_names, 1);

        // Extract results (YOLOv8 format)
        float* raw_output =
            output_tensors.front().GetTensorMutableData<float>();

        // TODO: Implement NMS and bbox extraction
        // For each detection above threshold:
        //   - Extract embedding using face_recognition model
        //   - Generate unique face_id (UUID)
        //   - Create FaceDetection object

    } catch (const Ort::Exception& e) {
        std::cerr << "[FaceDetector] Inference error: " << e.what()
                  << std::endl;
    }

    return detections;
}

std::vector<float> FaceDetector::extract_embedding(const cv::Mat& face_crop) {
    std::vector<float> embedding;

    if (!session_recognition_ || face_crop.empty()) {
        return embedding;
    }

    try {
        // Preprocess face crop
        cv::Mat face_resized;
        cv::resize(face_crop, face_resized, cv::Size(112, 112));

        cv::Mat blob = cv::dnn::blobFromImage(
            face_resized,
            1.0 / 255.0,  // scale
            cv::Size(112, 112),
            cv::Scalar(),
            true  // swapRB
        );

        // Prepare input
        Ort::MemoryInfo memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<int64_t> input_shape = {1, 3, 112, 112};
        std::vector<float> input_data(blob.begin<float>(), blob.end<float>());

        const char* input_names[] = {"data"};
        const char* output_names[] = {"fc1"};

        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(Ort::Value::CreateTensor<float>(
            memory_info, input_data.data(), input_data.size(),
            input_shape.data(), input_shape.size()));

        // Run inference
        auto output_tensors = session_recognition_->Run(
            Ort::RunOptions{nullptr}, input_names, input_tensors.data(), 1,
            output_names, 1);

        // Extract 512-D embedding
        float* embedding_data =
            output_tensors.front().GetTensorMutableData<float>();
        embedding.assign(embedding_data, embedding_data + 512);

    } catch (const Ort::Exception& e) {
        std::cerr << "[FaceDetector] Embedding extraction error: " << e.what()
                  << std::endl;
    }

    return embedding;
}

void FaceDetector::preprocess(const cv::Mat& frame) {
    // TODO: Implement preprocessing
}

std::vector<FaceDetection> FaceDetector::postprocess(const cv::Mat& frame) {
    // TODO: Implement postprocessing with NMS
    return std::vector<FaceDetection>();
}

}  // namespace cctv::vision
