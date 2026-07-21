#pragma once

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <NvInfer.h>
#include <memory>
#include <vector>
#include <string>
#include <chrono>

namespace cctv::vision {

// Detection result structures
struct BoundingBox {
    float x1, y1, x2, y2;
    float confidence;
};

struct FaceDetection {
    BoundingBox bbox;
    std::vector<float> embedding;  // 512-D ArcFace
    std::string face_id;
    std::chrono::system_clock::time_point timestamp;
};

struct PlateDetection {
    BoundingBox bbox;
    std::string plate_text;
    float ocr_confidence;
    std::string vehicle_class;
};

struct Keypoint {
    float x, y;
    float confidence;
};

struct PoseEstimation {
    std::vector<Keypoint> keypoints;  // 17 COCO keypoints
    std::string skeleton_id;
    float confidence;
};

struct ActivityPrediction {
    std::string activity_type;  // walking, running, falling, etc.
    float confidence;
    int duration_ms;
};

struct AnomalyDetection {
    std::string anomaly_type;  // fighting, intrusion, abandoned_item
    float confidence;
    std::string description;
};

// Base detector class
class Detector {
public:
    virtual ~Detector() = default;
    virtual bool load_model(const std::string& model_path) = 0;
    virtual void set_confidence_threshold(float threshold) = 0;
    virtual void enable_fp16(bool enable) = 0;
};

// Face Detection & Recognition Pipeline
class FaceDetector : public Detector {
public:
    explicit FaceDetector(const std::string& device = "cuda");
    ~FaceDetector() override;

    bool load_model(const std::string& model_path) override;
    void set_confidence_threshold(float threshold) override;
    void enable_fp16(bool enable) override;

    std::vector<FaceDetection> detect(const cv::Mat& frame);
    std::vector<float> extract_embedding(const cv::Mat& face_crop);

private:
    void preprocess(const cv::Mat& frame);
    std::vector<FaceDetection> postprocess(const cv::Mat& frame);

    Ort::Session* session_detection_;
    Ort::Session* session_recognition_;
    Ort::Env env_;
    float confidence_threshold_;
    bool use_fp16_;
};

// License Plate Detection & OCR
class PlateDetector : public Detector {
public:
    explicit PlateDetector(const std::string& device = "cuda");
    ~PlateDetector() override;

    bool load_model(const std::string& model_path) override;
    void set_confidence_threshold(float threshold) override;
    void enable_fp16(bool enable) override;

    std::vector<PlateDetection> detect(const cv::Mat& frame);

private:
    std::string ocr_plate(const cv::Mat& plate_region);

    Ort::Session* session_detection_;
    Ort::Session* session_ocr_;
    float confidence_threshold_;
};

// Pose Estimation (HRNet)
class PoseEstimator : public Detector {
public:
    explicit PoseEstimator(const std::string& device = "cuda");
    ~PoseEstimator() override;

    bool load_model(const std::string& model_path) override;
    void set_confidence_threshold(float threshold) override;
    void enable_fp16(bool enable) override;

    std::vector<PoseEstimation> estimate(const cv::Mat& frame);

private:
    Ort::Session* session_;
    float confidence_threshold_;
};

// Activity Classification from Pose Sequences
class ActivityClassifier : public Detector {
public:
    explicit ActivityClassifier(const std::string& device = "cuda");
    ~ActivityClassifier() override;

    bool load_model(const std::string& model_path) override;
    void set_confidence_threshold(float threshold) override;
    void enable_fp16(bool enable) override;

    ActivityPrediction classify(const std::vector<PoseEstimation>& pose_sequence);

private:
    Ort::Session* session_;
    int sequence_length_;  // Number of frames to accumulate
};

// Anomaly Detection (3D CNN on optical flow)
class AnomalyDetector : public Detector {
public:
    explicit AnomalyDetector(const std::string& device = "cuda");
    ~AnomalyDetector() override;

    bool load_model(const std::string& model_path) override;
    void set_confidence_threshold(float threshold) override;
    void enable_fp16(bool enable) override;

    AnomalyDetection detect(const std::vector<cv::Mat>& frame_sequence);

private:
    Ort::Session* session_;
    float anomaly_threshold_;
};

// Main Vision Pipeline Orchestrator
class VisionPipeline {
public:
    explicit VisionPipeline(const std::string& config_path);
    ~VisionPipeline();

    bool initialize();
    void process_frame(const cv::Mat& frame);
    void process_frame_batch(const std::vector<cv::Mat>& frames);

    // Getters for results
    std::vector<FaceDetection> get_last_faces() const { return last_faces_; }
    std::vector<PlateDetection> get_last_plates() const { return last_plates_; }
    std::vector<PoseEstimation> get_last_poses() const { return last_poses_; }
    ActivityPrediction get_last_activity() const { return last_activity_; }
    AnomalyDetection get_last_anomaly() const { return last_anomaly_; }

private:
    std::unique_ptr<FaceDetector> face_detector_;
    std::unique_ptr<PlateDetector> plate_detector_;
    std::unique_ptr<PoseEstimator> pose_estimator_;
    std::unique_ptr<ActivityClassifier> activity_classifier_;
    std::unique_ptr<AnomalyDetector> anomaly_detector_;

    // Last detection results
    std::vector<FaceDetection> last_faces_;
    std::vector<PlateDetection> last_plates_;
    std::vector<PoseEstimation> last_poses_;
    ActivityPrediction last_activity_;
    AnomalyDetection last_anomaly_;

    // Configuration
    std::string config_path_;
    std::string device_;  // "cuda" or "cpu"
    bool enable_fp16_;
};

}  // namespace cctv::vision
