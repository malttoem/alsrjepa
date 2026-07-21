#include <iostream>
#include <vector>
#include <cstring>

namespace cctv::audio {

class AudioProcessor {
public:
    AudioProcessor() : sample_rate_(16000), channels_(1) {}

    bool initialize(int sample_rate = 16000, int channels = 1) {
        sample_rate_ = sample_rate;
        channels_ = channels;
        std::cout << "[AudioProcessor] Initialized at " << sample_rate_
                  << "Hz, " << channels_ << " channels" << std::endl;
        return true;
    }

    // Extract audio from video stream
    std::vector<float> extract_audio_chunk(const void* frame_data,
                                           size_t frame_size) {
        std::vector<float> audio_data;
        // TODO: Extract PCM audio from frame
        return audio_data;
    }

    // Preprocess for Whisper
    std::vector<float> preprocess_for_whisper(
        const std::vector<float>& raw_audio) {
        // Normalize to [-1.0, 1.0]
        std::vector<float> normalized;
        float max_val = 0.0f;
        for (const auto& val : raw_audio) {
            max_val = std::max(max_val, std::abs(val));
        }
        if (max_val > 0) {
            for (const auto& val : raw_audio) {
                normalized.push_back(val / max_val);
            }
        }
        return normalized;
    }

private:
    int sample_rate_;
    int channels_;
};

}  // namespace cctv::audio
