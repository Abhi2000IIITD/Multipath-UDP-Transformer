#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <set>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <errno.h>
#include <queue>
#include <condition_variable>
#include <functional>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include "ezpwd/rs"

// === Configuration ===
const std::vector<int> SERVER_PORTS = {5500, 5501};
const int BUFFER_SIZE = 8192;
const int SOCKET_BUFFER_SIZE = 2097152;  // 2MB
constexpr size_t RS_SYMBOLS = 255;
constexpr size_t RS_PAYLOAD = 223;

const int PATCH_SIZE = 16;
const int PATCHES_PER_ROW = 14;
const int PATCHES_PER_COL = 14;
const int IMAGE_WIDTH = PATCH_SIZE * PATCHES_PER_ROW;
const int IMAGE_HEIGHT = PATCH_SIZE * PATCHES_PER_COL;
const double INFERENCE_THRESHOLD = 0.60; // 75% threshold

// Output directory configuration
const std::string OUTPUT_DIR = "/tmp/reconstructed_images";

std::atomic<bool> server_running{true};

// Helper functions for LaMa
int ceil_modulo(int x, int mod) {
    if (x % mod == 0) return x;
    return (x / mod + 1) * mod;
}

cv::Mat pad_img_to_modulo(const cv::Mat& img, int mod) {
    int out_height = ceil_modulo(img.rows, mod);
    int out_width = ceil_modulo(img.cols, mod);
    
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, 0, out_height - img.rows, 0, out_width - img.cols, cv::BORDER_REFLECT);
    return padded;
}

std::vector<float> get_image_data(const cv::Mat& img) {
    // Convert to float32 and normalize to [0, 1]
    cv::Mat float_img;
    img.convertTo(float_img, CV_32F, 1.0/255.0);
    
    // Convert from HWC to CHW format
    std::vector<cv::Mat> channels;
    cv::split(float_img, channels);
    
    std::vector<float> result;
    for (int c = 0; c < channels.size(); c++) {
        for (int h = 0; h < channels[c].rows; h++) {
            for (int w = 0; w < channels[c].cols; w++) {
                result.push_back(channels[c].at<float>(h, w));
            }
        }
    }
    
    return result;
}

// LaMa Model Configuration
class LaMaInference {
private:
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory_info;
    
public:
    LaMaInference(const std::string& model_path) 
        : env(ORT_LOGGING_LEVEL_WARNING, "LaMaInference"),
          memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);
    }
    
    cv::Mat inpaint(const cv::Mat& image, const cv::Mat& mask) {
        // Convert BGR to RGB for processing
        cv::Mat rgb_image;
        cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGB);
        
        // Resize to 512x512 (model requirement)
        cv::Mat resized_image, resized_mask;
        cv::resize(rgb_image, resized_image, cv::Size(512, 512));
        cv::resize(mask, resized_mask, cv::Size(512, 512));
        
        // Apply modulo padding (pad_out_to_modulo=8)
        cv::Mat padded_image = pad_img_to_modulo(resized_image, 8);
        cv::Mat padded_mask = pad_img_to_modulo(resized_mask, 8);
        
        int padded_h = padded_image.rows;
        int padded_w = padded_image.cols;
        
        // Prepare image data
        std::vector<float> image_data = get_image_data(padded_image);
        
        // Prepare mask data
        std::vector<float> mask_data;
        for (int h = 0; h < padded_h; h++) {
            for (int w = 0; w < padded_w; w++) {
                float val = padded_mask.at<uint8_t>(h, w) / 255.0f;
                mask_data.push_back(val > 0 ? 1.0f : 0.0f);  // Binary mask
            }
        }
        
        // Create input tensors
        std::vector<int64_t> image_shape = {1, 3, padded_h, padded_w};
        std::vector<int64_t> mask_shape = {1, 1, padded_h, padded_w};
        
        Ort::Value image_tensor = Ort::Value::CreateTensor<float>(
            memory_info, image_data.data(), image_data.size(), 
            image_shape.data(), image_shape.size());
        
        Ort::Value mask_tensor = Ort::Value::CreateTensor<float>(
            memory_info, mask_data.data(), mask_data.size(),
            mask_shape.data(), mask_shape.size());
        
        // Run inference
        std::vector<const char*> input_names = {"image", "mask"};
        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(std::move(image_tensor));
        input_tensors.push_back(std::move(mask_tensor));
        
        std::vector<const char*> output_names = {"output"};
        auto outputs = session->Run(Ort::RunOptions{nullptr}, 
                                   input_names.data(), input_tensors.data(), 
                                   input_tensors.size(), output_names.data(), 
                                   output_names.size());
        
        // Process output
        float* output_data = outputs[0].GetTensorMutableData<float>();
        auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        
        int output_h = output_shape[2];
        int output_w = output_shape[3];
        
        // Crop back to 512x512 (remove padding)
        int crop_h = std::min(output_h, 512);
        int crop_w = std::min(output_w, 512);
        
        // Postprocess output: CHW to HWC and convert to uint8
        cv::Mat output_image(crop_h, crop_w, CV_8UC3);
        for (int h = 0; h < crop_h; h++) {
            for (int w = 0; w < crop_w; w++) {
                for (int c = 0; c < 3; c++) {
                    float val = output_data[c * output_h * output_w + h * output_w + w];
                    // Clamp values to [0, 255] range
                    val = std::max(0.0f, std::min(255.0f, val));
                    output_image.at<cv::Vec3b>(h, w)[2-c] = static_cast<uint8_t>(val); // RGB to BGR
                }
            }
        }
        
        // Resize back to original dimensions (224x224)
        cv::Mat final_result;
        cv::resize(output_image, final_result, cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT));
        
        return final_result;
    }
};

// Global LaMa instance
std::unique_ptr<LaMaInference> lama_model;

double getCurrentTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

std::vector<std::string> split(const std::string &str, char delimiter) {
    std::vector<std::string> tokens;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

struct PatchBuffer {
    std::map<int, std::vector<uint8_t>> encoded_patches;
    std::map<int, cv::Mat> decoded_patches;  // Store decoded patches
    std::set<int> received_patch_ids;
    double first_timestamp = 0.0;
    double last_timestamp = 0.0;
    int total_patches = 0;
    bool inference_started = false;
    std::mutex buffer_mutex;
};

std::unordered_map<std::string, std::shared_ptr<PatchBuffer>> patch_map;
std::mutex patch_map_mutex;

// Thread pool for inference processing
class ThreadPool {
private:
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    std::mutex queue_mutex;
    std::condition_variable condition;
    bool stop = false;

public:
    ThreadPool(size_t threads) {
        for (size_t i = 0; i < threads; ++i) {
            workers.emplace_back([this] {
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(queue_mutex);
                        condition.wait(lock, [this] { return stop || !tasks.empty(); });
                        if (stop && tasks.empty()) return;
                        task = std::move(tasks.front());
                        tasks.pop();
                    }
                    task();
                }
            });
        }
    }

    template<class F>
    void enqueue(F&& f) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            if (stop) return;
            tasks.emplace(std::forward<F>(f));
        }
        condition.notify_one();
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            stop = true;
        }
        condition.notify_all();.-
        for (std::thread &worker : workers) {
            worker.join();
        }
    }
};

ThreadPool inference_pool(1); // Single inference thread to avoid queuing

cv::Mat decodePatch(const std::vector<uint8_t>& encoded_patch) {
    ezpwd::RS<RS_SYMBOLS, RS_PAYLOAD> rs;
    std::vector<uint8_t> decoded_patch;
    
    for (size_t pos = 0; pos < encoded_patch.size(); pos += RS_SYMBOLS) {
        if (encoded_patch.size() - pos < RS_SYMBOLS) break;
        std::vector<uint8_t> block(encoded_patch.begin() + pos, 
                                  encoded_patch.begin() + pos + RS_SYMBOLS);
        std::vector<int> erasures;
        int corrected = rs.decode(block, erasures);
        if (corrected < 0) continue;
        decoded_patch.insert(decoded_patch.end(), block.begin(), 
                           block.begin() + RS_PAYLOAD);
    }
    
    cv::Mat patch_img(PATCH_SIZE, PATCH_SIZE, CV_8UC3);
    for (int i = 0; i < PATCH_SIZE; ++i) {
        for (int j = 0; j < PATCH_SIZE; ++j) {
            int idx = (i * PATCH_SIZE + j) * 3;
            if (idx + 2 < decoded_patch.size()) {
                cv::Vec3b pixel(decoded_patch[idx], decoded_patch[idx + 1], decoded_patch[idx + 2]);
                patch_img.at<cv::Vec3b>(i, j) = pixel;
            }
        }
    }
    
    return patch_img;
}

// void processImageWithInference(const std::string& image_id, 
//                               std::shared_ptr<PatchBuffer> buffer,
//                               double net_time) {
//     auto decode_start = getCurrentTime();
    
//     // Decode available patches
//     {
//         std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
//         for (const auto& [patch_id, encoded_patch] : buffer->encoded_patches) {
//             if (buffer->decoded_patches.find(patch_id) == buffer->decoded_patches.end()) {
//                 buffer->decoded_patches[patch_id] = decodePatch(encoded_patch);
//             }
//         }
//     }
    
//     auto decode_end = getCurrentTime();
//     auto inference_start = getCurrentTime();
    
//     // Create partial image and mask
//     cv::Mat partial_image = cv::Mat::zeros(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC3);
//     cv::Mat mask = cv::Mat::zeros(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC1);
    
//     // Fill available patches
//     {
//         std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
//         for (const auto& [patch_id, patch_img] : buffer->decoded_patches) {
//             int row = patch_id / PATCHES_PER_ROW;
//             int col = patch_id % PATCHES_PER_ROW;
            
//             cv::Rect roi(col * PATCH_SIZE, row * PATCH_SIZE, PATCH_SIZE, PATCH_SIZE);
//             patch_img.copyTo(partial_image(roi));
//         }
        
//         // Create mask for missing patches
//         for (int patch_id = 0; patch_id < buffer->total_patches; ++patch_id) {
//             if (buffer->decoded_patches.find(patch_id) == buffer->decoded_patches.end()) {
//                 int row = patch_id / PATCHES_PER_ROW;
//                 int col = patch_id % PATCHES_PER_ROW;
//                 cv::Rect roi(col * PATCH_SIZE, row * PATCH_SIZE, PATCH_SIZE, PATCH_SIZE);
//                 mask(roi).setTo(255); // Mark missing areas
//             }
//         }
//     }
    
//     // ALWAYS run LaMa inference (regardless of missing patches)
//     cv::Mat final_image = lama_model->inpaint(partial_image, mask);
    
//     auto inference_end = getCurrentTime();
    
//     // Wait for remaining patches if needed
//     bool wait_for_completion = true;
//     while (wait_for_completion) {
//         {
//             std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
//             if (buffer->received_patch_ids.size() == buffer->total_patches) {
//                 wait_for_completion = false;
//                 // Update final timestamp
//                 buffer->last_timestamp = getCurrentTime();
//                 net_time = buffer->last_timestamp - buffer->first_timestamp;
//             }
//         }
//         if (wait_for_completion) {
//             std::this_thread::sleep_for(std::chrono::milliseconds(1));
//         }
//     }
    
//     // Save the reconstructed image
//     try {
//         // Create output directory if it doesn't exist
//         std::filesystem::create_directories(OUTPUT_DIR);
        
//         // Generate timestamp for unique naming
//         auto now = std::chrono::system_clock::now();
//         auto time_t = std::chrono::system_clock::to_time_t(now);
//         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
//             now.time_since_epoch()) % 1000;
        
//         std::stringstream ss;
//         ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");
//         ss << "_" << std::setfill('0') << std::setw(3) << ms.count();
        
//         std::string output_filename = image_id + "_reconstructed_" + ss.str() + ".jpg";
//         std::string output_path = OUTPUT_DIR + "/" + output_filename;
        
//         // Save the image with high quality
//         std::vector<int> compression_params;
//         compression_params.push_back(cv::IMWRITE_JPEG_QUALITY);
//         compression_params.push_back(95); // High quality
        
//         bool saved = cv::imwrite(output_path, final_image, compression_params);
        
//         if (saved) {
//             std::cout << "[Saved] " << output_path << std::endl;
//         } else {
//             std::cerr << "[Error] Failed to save image: " << output_path << std::endl;
//         }
        
//     } catch (const std::exception& e) {
//         std::cerr << "[Error] Exception while saving image " << image_id 
//                   << ": " << e.what() << std::endl;
//     }
    
//     double decode_time = decode_end - decode_start;
//     double lama_time = inference_end - inference_start;
//     double total_time = net_time + decode_time + lama_time;
    
//     std::cout << std::fixed << std::setprecision(6)
//               << "[Processed] " << image_id
//               << " | Network: " << net_time << "s"
//               << " | Decode: " << decode_time << "s"
//               << " | LaMa: " << lama_time << "s"
//               << " | Total: " << total_time << "s"
//               << std::endl;
    
//     // Cleanup
//     {
//         std::lock_guard<std::mutex> lock(patch_map_mutex);
//         patch_map.erase(image_id);
//     }
// }
void processImageWithInference(const std::string& image_id, 
                              std::shared_ptr<PatchBuffer> buffer) {  // Removed net_time parameter
    auto decode_start = getCurrentTime();
    
    // Decode available patches
    {
        std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
        for (const auto& [patch_id, encoded_patch] : buffer->encoded_patches) {
            if (buffer->decoded_patches.find(patch_id) == buffer->decoded_patches.end()) {
                buffer->decoded_patches[patch_id] = decodePatch(encoded_patch);
            }
        }
    }
    
    auto decode_end = getCurrentTime();
    auto inference_start = getCurrentTime();
    
    // Create partial image and mask
    cv::Mat partial_image = cv::Mat::zeros(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC3);
    cv::Mat mask = cv::Mat::zeros(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC1);
    
    // Fill available patches
    {
        std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
        for (const auto& [patch_id, patch_img] : buffer->decoded_patches) {
            int row = patch_id / PATCHES_PER_ROW;
            int col = patch_id % PATCHES_PER_ROW;
            
            cv::Rect roi(col * PATCH_SIZE, row * PATCH_SIZE, PATCH_SIZE, PATCH_SIZE);
            patch_img.copyTo(partial_image(roi));
        }
        
        // Create mask for missing patches
        for (int patch_id = 0; patch_id < buffer->total_patches; ++patch_id) {
            if (buffer->decoded_patches.find(patch_id) == buffer->decoded_patches.end()) {
                int row = patch_id / PATCHES_PER_ROW;
                int col = patch_id % PATCHES_PER_ROW;
                cv::Rect roi(col * PATCH_SIZE, row * PATCH_SIZE, PATCH_SIZE, PATCH_SIZE);
                mask(roi).setTo(255); // Mark missing areas
            }
        }
    }
    
    // ALWAYS run LaMa inference (regardless of missing patches)
    cv::Mat final_image = lama_model->inpaint(partial_image, mask);
    
    auto inference_end = getCurrentTime();
    
    // Wait for remaining patches if needed
    bool wait_for_completion = true;
    double net_time = 0.0;  // Initialize here
    while (wait_for_completion) {
        {
            std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
            if (buffer->received_patch_ids.size() == buffer->total_patches) {
                wait_for_completion = false;
                // Calculate net_time as the span between first and last patch for THIS image only
                net_time = buffer->last_timestamp - buffer->first_timestamp;  // This gives individual image time
            }
        }
        if (wait_for_completion) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    
    // Save the reconstructed image
    try {
        // Create output directory if it doesn't exist
        std::filesystem::create_directories(OUTPUT_DIR);
        
        // Generate timestamp for unique naming
        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()) % 1000;
        
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");
        ss << "_" << std::setfill('0') << std::setw(3) << ms.count();
        
        std::string output_filename = image_id + "_reconstructed_" + ss.str() + ".jpg";
        std::string output_path = OUTPUT_DIR + "/" + output_filename;
        
        // Save the image with high quality
        std::vector<int> compression_params;
        compression_params.push_back(cv::IMWRITE_JPEG_QUALITY);
        compression_params.push_back(95); // High quality
        
        bool saved = cv::imwrite(output_path, final_image, compression_params);
        
        if (saved) {
            std::cout << "[Saved] " << output_path << std::endl;
        } else {
            std::cerr << "[Error] Failed to save image: " << output_path << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "[Error] Exception while saving image " << image_id 
                  << ": " << e.what() << std::endl;
    }
    
    double decode_time = decode_end - decode_start;
    double lama_time = inference_end - inference_start;
    double total_time = net_time + decode_time + lama_time;
    
    std::cout << std::fixed << std::setprecision(6)
              << "[Processed] " << image_id
              << " | Network: " << net_time << "s"
              << " | Decode: " << decode_time << "s"
              << " | LaMa: " << lama_time << "s"
              << " | Total: " << total_time << "s"
              << std::endl;
    
    // Cleanup
    {
        std::lock_guard<std::mutex> lock(patch_map_mutex);
        patch_map.erase(image_id);
    }
}
void handlePacket(const std::vector<uint8_t> &data) {
    std::string delimiter = "|||";
    auto it = std::search(data.begin(), data.end(), delimiter.begin(), delimiter.end());
    if (it == data.end()) return;

    std::string header(data.begin(), it);
    std::vector<uint8_t> payload(it + delimiter.size(), data.end());

    auto parts = split(header, '|');
    if (parts.size() < 10) return;

    std::string image_id = parts[0];
    int patch_id = std::stoi(parts[1]);
    int total_patches = std::stoi(parts[4]);
    double timestamp = getCurrentTime();

    std::shared_ptr<PatchBuffer> buffer;
    bool should_start_inference = false;
    
    {
        std::lock_guard<std::mutex> lock(patch_map_mutex);
        if (patch_map.find(image_id) == patch_map.end()) {
            patch_map[image_id] = std::make_shared<PatchBuffer>();
        }
        buffer = patch_map[image_id];
    }
    
    {
        std::lock_guard<std::mutex> lock(buffer->buffer_mutex);
        
        if (buffer->received_patch_ids.empty()) {
            buffer->first_timestamp = timestamp;
        }
        
        buffer->last_timestamp = timestamp;
        
        // Skip if already received
        if (buffer->received_patch_ids.find(patch_id) != buffer->received_patch_ids.end()) {
            return;
        }
        
        buffer->encoded_patches[patch_id] = payload;
        buffer->received_patch_ids.insert(patch_id);
        buffer->total_patches = total_patches;
        
        // Check if we should start inference (75% threshold)
        double completion_ratio = static_cast<double>(buffer->received_patch_ids.size()) / total_patches;
        if (!buffer->inference_started && completion_ratio >= INFERENCE_THRESHOLD) {
            buffer->inference_started = true;
            should_start_inference = true;
        }
    }
    
    if (should_start_inference) {
        double net_time = timestamp - buffer->first_timestamp;
        inference_pool.enqueue([image_id, buffer, net_time]() {
            processImageWithInference(image_id, buffer);
        });
    }
}

void runServer(int port) {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "Socket creation failed for port " << port << std::endl;
        return;
    }

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    if (bind(sock, (struct sockaddr *) &addr, sizeof(addr)) < 0) {
        std::cerr << "Bind failed on port " << port << std::endl;
        close(sock);
        return;
    }

    std::vector<uint8_t> buffer(BUFFER_SIZE);
    std::cout << "[Server] Listening on port " << port << std::endl;

    while (server_running.load()) {
        struct sockaddr_in client_addr {};
        socklen_t addr_len = sizeof(client_addr);
        ssize_t bytes = recvfrom(sock, buffer.data(), BUFFER_SIZE, 0,
                                 (struct sockaddr *) &client_addr, &addr_len);

        if (bytes > 0) {
            std::vector<uint8_t> data(buffer.begin(), buffer.begin() + bytes);
            std::thread(handlePacket, std::move(data)).detach();
        }
    }

    close(sock);
}

int main() {
    std::cout << "[Server] Starting LaMa-integrated multipath UDP server..." << std::endl;
    
    // Initialize LaMa model
    try {
        std::string model_path = "/home/iiit-delhi/Desktop/Multipath UDP/Transformer/LaMa/Codes/lama_fp32.onnx";
        lama_model = std::make_unique<LaMaInference>(model_path);
        std::cout << "[LaMa] Model loaded successfully" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[LaMa] Failed to load model: " << e.what() << std::endl;
        return -1;
    }

    // Create output directory at startup
    try {
        std::filesystem::create_directories(OUTPUT_DIR);
        std::cout << "[Server] Output directory: " << OUTPUT_DIR << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[Warning] Could not create output directory: " << e.what() << std::endl;
    }

    std::vector<std::thread> server_threads;
    for (int port : SERVER_PORTS) {
        server_threads.emplace_back(runServer, port);
    }

    for (auto &t : server_threads) {
        t.join();
    }

    return 0;
}


