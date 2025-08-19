#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <chrono>
#include <random>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include "ezpwd/rs"
#include <opencv2/opencv.hpp>

// === Client Configuration ===
const std::string SERVER_IP = "192.168.0.149";
const int SERVER_PORT_1 = 5500;
const int SERVER_PORT_2 = 5501;
const std::vector<std::string> INTERFACES = {"192.168.0.204", "192.168.0.251"};
const std::string IMAGES_PATH = "/home/abhishek-singh/Desktop/Multipath/Images1000";
const int MAX_PACKET_SIZE = 1400;  // Single packet per patch (within MTU limit)

// === DINOv2 Configuration ===
const int PATCH_SIZE = 16;  // 16x16 patches for DINOv2 compatibility
const int TARGET_IMAGE_SIZE = 224;  // Standard ViT input size

// Rate limiting configuration
const int IMAGES_PER_BATCH = 7;
const int SLEEP_DURATION = 1; // seconds

// Packet pacing configuration
const int PACKET_PACING_MS = 2; 
const int MAX_SOCKET_REUSE = 100; 

// === Reed-Solomon Configuration ===
constexpr size_t RS_SYMBOLS = 255;
constexpr size_t RS_PAYLOAD = 223;
constexpr size_t RS_PARITY = RS_SYMBOLS - RS_PAYLOAD;

// === Patch Information Structure ===
struct PatchInfo {
    int patch_id;
    int patch_row;
    int patch_col;
    int total_patches;
    int patches_per_row;
    int patches_per_col;
    std::vector<uint8_t> raw_data;
};

double getCurrentTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

// DINOv2-compatible patch extractor
class DINOv2PatchExtractor {
private:
    cv::Mat image;
    int patch_size;
    int patches_per_row;
    int patches_per_col;
    int total_patches;
    
public:
    DINOv2PatchExtractor(const std::string& image_path, int patch_size = PATCH_SIZE) 
        : patch_size(patch_size) {
        
        image = cv::imread(image_path, cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("Failed to read image: " + image_path);
        }
        
        // Resize to standard ViT input size (224x224) for consistency
        cv::resize(image, image, cv::Size(TARGET_IMAGE_SIZE, TARGET_IMAGE_SIZE));
        
        // Convert BGR to RGB for DINOv2 compatibility
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        
        // Calculate patch grid
        patches_per_row = TARGET_IMAGE_SIZE / patch_size;
        patches_per_col = TARGET_IMAGE_SIZE / patch_size;
        total_patches = patches_per_row * patches_per_col;
        
        std::cout << "[PatchExtractor] Image resized to " << TARGET_IMAGE_SIZE << "x" << TARGET_IMAGE_SIZE 
                  << ", Grid: " << patches_per_row << "x" << patches_per_col 
                  << " (" << total_patches << " total patches)" << std::endl;
    }
    
    std::vector<PatchInfo> getAllPatches() {
        std::vector<PatchInfo> patches;
        patches.reserve(total_patches);
        
        for (int row = 0; row < patches_per_col; ++row) {
            for (int col = 0; col < patches_per_row; ++col) {
                PatchInfo patch_info;
                patch_info.patch_id = row * patches_per_row + col;
                patch_info.patch_row = row;
                patch_info.patch_col = col;
                patch_info.total_patches = total_patches;
                patch_info.patches_per_row = patches_per_row;
                patch_info.patches_per_col = patches_per_col;
                
                // Extract patch from image
                int y = row * patch_size;
                int x = col * patch_size;
                cv::Mat patch = image(cv::Rect(x, y, patch_size, patch_size));
                
                // Convert to raw RGB bytes
                patch_info.raw_data.reserve(patch_size * patch_size * 3);
                for (int i = 0; i < patch.rows; ++i) {
                    for (int j = 0; j < patch.cols; ++j) {
                        cv::Vec3b pixel = patch.at<cv::Vec3b>(i, j);
                        patch_info.raw_data.push_back(pixel[0]); // R
                        patch_info.raw_data.push_back(pixel[1]); // G
                        patch_info.raw_data.push_back(pixel[2]); // B
                    }
                }
                
                patches.push_back(std::move(patch_info));
            }
        }
        
        return patches;
    }
    
    int getTotalPatches() const { return total_patches; }
    int getPatchesPerRow() const { return patches_per_row; }
    int getPatchesPerCol() const { return patches_per_col; }
};

// Encode single patch with Reed-Solomon
std::vector<uint8_t> encodePatchWithRS(const std::vector<uint8_t>& patch_data) {
    ezpwd::RS<RS_SYMBOLS, RS_PAYLOAD> rs;
    
    size_t total_blocks = (patch_data.size() + RS_PAYLOAD - 1) / RS_PAYLOAD;
    std::vector<uint8_t> encoded_data;
    encoded_data.reserve(total_blocks * RS_SYMBOLS);
    
    for (size_t block_idx = 0; block_idx < total_blocks; ++block_idx) {
        std::vector<uint8_t> block(RS_PAYLOAD, 0);
        
        size_t start_pos = block_idx * RS_PAYLOAD;
        size_t copy_size = std::min(RS_PAYLOAD, patch_data.size() - start_pos);
        
        std::copy(patch_data.begin() + start_pos, 
                  patch_data.begin() + start_pos + copy_size, 
                  block.begin());
        
        std::vector<uint8_t> encoded = block;
        int result = rs.encode(encoded);
        
        if (result < 0) {
            throw std::runtime_error("Reed-Solomon encoding failed for patch");
        }
        
        encoded_data.insert(encoded_data.end(), encoded.begin(), encoded.end());
    }
    
    return encoded_data;
}

int createSocket(const std::string& bind_ip) {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "Failed to create socket" << std::endl;
        return -1;
    }
    
    int buffer_size = 262144; // 256KB
    setsockopt(sock, SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size));
    
    struct sockaddr_in bind_addr;
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port = 0;
    if (inet_pton(AF_INET, bind_ip.c_str(), &bind_addr.sin_addr) <= 0) {
        std::cerr << "Invalid bind IP address: " << bind_ip << std::endl;
        close(sock);
        return -1;
    }
    
    if (bind(sock, (struct sockaddr*)&bind_addr, sizeof(bind_addr)) < 0) {
        std::cerr << "Failed to bind to interface: " << bind_ip << std::endl;
        close(sock);
        return -1;
    }
    
    return sock;
}

void sendPatch(int sock, const std::string& image_id, const PatchInfo& patch_info,
               const std::vector<uint8_t>& encoded_patch_data, int destination_port) {
    
    struct sockaddr_in server_addr;
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(destination_port);
    if (inet_pton(AF_INET, SERVER_IP.c_str(), &server_addr.sin_addr) <= 0) {
        std::cerr << "Invalid server IP address" << std::endl;
        return;
    }
    
    double timestamp = getCurrentTime();
    
    // Simplified header for single-packet patches:
    // image_id|patch_id|patch_row|patch_col|total_patches|patches_per_row|patches_per_col|patch_size|ecc_bytes|timestamp|||patch_data
    std::stringstream metadata;
    metadata << image_id << "|"
             << patch_info.patch_id << "|"
             << patch_info.patch_row << "|" 
             << patch_info.patch_col << "|"
             << patch_info.total_patches << "|"
             << patch_info.patches_per_row << "|"
             << patch_info.patches_per_col << "|"
             << PATCH_SIZE << "|"
             << RS_PARITY << "|"
             << std::fixed << std::setprecision(6) << timestamp << "|||";
    
    std::string metadata_str = metadata.str();
    
    // Check if patch fits in single packet
    if (metadata_str.size() + encoded_patch_data.size() > MAX_PACKET_SIZE) {
        std::cerr << "[Warning] Patch too large for single packet: " 
                  << (metadata_str.size() + encoded_patch_data.size()) << " bytes" << std::endl;
        return;
    }
    
    std::vector<uint8_t> packet;
    packet.reserve(metadata_str.size() + encoded_patch_data.size());
    packet.insert(packet.end(), metadata_str.begin(), metadata_str.end());
    packet.insert(packet.end(), encoded_patch_data.begin(), encoded_patch_data.end());
    
    ssize_t bytes_sent = sendto(sock, packet.data(), packet.size(), 0,
                               (struct sockaddr*)&server_addr, sizeof(server_addr));
    
    if (bytes_sent > 0) {
        std::cout << "[Client] Sent patch (" << patch_info.patch_row << "," << patch_info.patch_col 
                  << ") in single packet to port " << destination_port 
                  << " (" << bytes_sent << " bytes)" << std::endl;
    } else {
        std::cerr << "Failed to send patch packet" << std::endl;
    }
}

void sendPatchUsingInterface(const std::string& image_id, const PatchInfo& patch_info,
                            const std::vector<uint8_t>& encoded_patch_data,
                            const std::string& interface_ip, int destination_port) {
    
    int sock = createSocket(interface_ip);
    if (sock < 0) {
        std::cerr << "Failed to create socket for interface: " << interface_ip << std::endl;
        return;
    }
    
    // Send entire patch in single packet
    sendPatch(sock, image_id, patch_info, encoded_patch_data, destination_port);
    
    close(sock);
}

void processSinglePatchOnPort(const std::string& image_id, const PatchInfo& patch_info, 
                             const std::string& interface_ip, int destination_port) {
    try {
        // Encode this single patch with Reed-Solomon
        std::vector<uint8_t> encoded_patch_data = encodePatchWithRS(patch_info.raw_data);
        
        std::cout << "[Client] Patch (" << patch_info.patch_row << "," << patch_info.patch_col 
                  << ") encoded: " << patch_info.raw_data.size() << " → " 
                  << encoded_patch_data.size() << " bytes → port " << destination_port << std::endl;
        
        // Check if patch fits in single packet
        if (encoded_patch_data.size() > MAX_PACKET_SIZE - 200) { // Reserve 200 bytes for headers
            std::cerr << "[Error] Patch too large: " << encoded_patch_data.size() << " bytes" << std::endl;
            return;
        }
        
        // Send patch on specified interface and port
        sendPatchUsingInterface(image_id, patch_info, encoded_patch_data, interface_ip, destination_port);
        
        std::cout << "[Client] Completed patch (" << patch_info.patch_row << "," 
                  << patch_info.patch_col << ") on port " << destination_port << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "[Client] Error processing patch (" << patch_info.patch_row << "," 
                  << patch_info.patch_col << "): " << e.what() << std::endl;
    }
}

void processSingleImage(const std::string& image_path, int idx) {
    std::cout << "[Client] Processing image " << (idx + 1) << ": " 
              << std::filesystem::path(image_path).filename().string() << std::endl;
    
    try {
        // Extract all patches from image
        DINOv2PatchExtractor extractor(image_path, PATCH_SIZE);
        std::vector<PatchInfo> patches = extractor.getAllPatches();
        
        std::string image_id = "img_" + std::to_string(idx + 1);
        
        std::cout << "[Client] Extracted " << patches.size() << " patches (" 
                  << extractor.getPatchesPerRow() << "x" << extractor.getPatchesPerCol() 
                  << " grid) - ONE PACKET PER PATCH" << std::endl;
        
        // Split patches into two halves for parallel transmission
        std::cout << "[Client] Splitting patches: First half to port " << SERVER_PORT_1 
                  << ", Second half to port " << SERVER_PORT_2 << std::endl;
        
        size_t half_point = patches.size() / 2;
        std::vector<PatchInfo> first_half(patches.begin(), patches.begin() + half_point);
        std::vector<PatchInfo> second_half(patches.begin() + half_point, patches.end());
        
        // Shuffle each half independently for random transmission
        std::random_device rd;
        std::mt19937 g1(rd()), g2(rd());
        std::shuffle(first_half.begin(), first_half.end(), g1);
        std::shuffle(second_half.begin(), second_half.end(), g2);
        
        std::cout << "[Client] First half: " << first_half.size() << " patches to port " << SERVER_PORT_1 << std::endl;
        std::cout << "[Client] Second half: " << second_half.size() << " patches to port " << SERVER_PORT_2 << std::endl;
        
        // Send both halves in parallel
        std::thread t1([&]() {
            for (const auto& patch_info : first_half) {
                processSinglePatchOnPort(image_id, patch_info, INTERFACES[0], SERVER_PORT_1);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
            }
        });
        
        std::thread t2([&]() {
            for (const auto& patch_info : second_half) {
                processSinglePatchOnPort(image_id, patch_info, INTERFACES[1], SERVER_PORT_2);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
            }
        });
        
        t1.join();
        t2.join();
        
        std::cout << "[Client] Completed sending all patches for image " << image_id << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "[Client] Error processing image " << image_path << ": " << e.what() << std::endl;
    }
}

void sendImagesFromDirectory(const std::string& image_dir) {
    std::vector<std::string> image_files;
    
    try {
        for (const auto& entry : std::filesystem::directory_iterator(image_dir)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
                    image_files.push_back(entry.path().string());
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error reading directory: " << e.what() << std::endl;
        return;
    }
    
    int total_images = image_files.size();
    std::cout << "[Client] Found " << total_images << " images to process" << std::endl;
    std::cout << "[Client] Each image = " << (TARGET_IMAGE_SIZE/PATCH_SIZE) << "x" 
              << (TARGET_IMAGE_SIZE/PATCH_SIZE) << " = " << ((TARGET_IMAGE_SIZE/PATCH_SIZE) * (TARGET_IMAGE_SIZE/PATCH_SIZE)) 
              << " patches = " << ((TARGET_IMAGE_SIZE/PATCH_SIZE) * (TARGET_IMAGE_SIZE/PATCH_SIZE)) 
              << " packets total (1 packet per patch)" << std::endl;
    
    std::sort(image_files.begin(), image_files.end());
    
    for (int idx = 0; idx < total_images; ++idx) {
        std::cout << "\n[Client] ========== Processing image " << (idx + 1) << "/" << total_images 
                  << " ==========" << std::endl;
        
        processSingleImage(image_files[idx], idx);
        
        if ((idx + 1) % IMAGES_PER_BATCH == 0 && (idx + 1) < total_images) {
            std::cout << "[Client] Processed " << (idx + 1) 
                      << " images. Sleeping for " << SLEEP_DURATION 
                      << " second(s) for rate limiting..." << std::endl;
            std::this_thread::sleep_for(std::chrono::seconds(SLEEP_DURATION));
        }
    }
    
    std::cout << "\n[Client] All images have been sent successfully." << std::endl;
}

int main() {
    std::cout << "=== DINOv2-Compatible Patch-Level Multipath Client ===" << std::endl;
    std::cout << "DINOv2 Configuration:" << std::endl;
    std::cout << "  - Patch Size: " << PATCH_SIZE << "x" << PATCH_SIZE << std::endl;
    std::cout << "  - Target Image Size: " << TARGET_IMAGE_SIZE << "x" << TARGET_IMAGE_SIZE << std::endl;
    std::cout << "  - Patches per Image: " << ((TARGET_IMAGE_SIZE/PATCH_SIZE) * (TARGET_IMAGE_SIZE/PATCH_SIZE)) << std::endl;
    std::cout << "Reed-Solomon: RS(" << RS_SYMBOLS << "," << RS_PAYLOAD << ") with " << RS_PARITY << " parity symbols" << std::endl;
    std::cout << "Server IP: " << SERVER_IP << std::endl;
    std::cout << "Server Ports: " << SERVER_PORT_1 << ", " << SERVER_PORT_2 << std::endl;
    std::cout << "Interfaces: " << INTERFACES[0] << ", " << INTERFACES[1] << std::endl;
    std::cout << "Images Path: " << IMAGES_PATH << std::endl;
    std::cout << "Features:" << std::endl;
    std::cout << "  - ONE PACKET PER PATCH (no fragmentation)" << std::endl;
    std::cout << "  - Individual patch encoding (not batch)" << std::endl;
    std::cout << "  - SPLIT TRANSMISSION: First half → port " << SERVER_PORT_1 << ", Second half → port " << SERVER_PORT_2 << std::endl;
    std::cout << "  - Parallel transmission on both interfaces" << std::endl;
    std::cout << "  - Random order within each half" << std::endl;
    std::cout << "  - Total packets per image: " << ((TARGET_IMAGE_SIZE/PATCH_SIZE) * (TARGET_IMAGE_SIZE/PATCH_SIZE)) << std::endl;
    
    auto start_time = getCurrentTime();
    
    try {
        sendImagesFromDirectory(IMAGES_PATH);
    } catch (const std::exception& e) {
        std::cerr << "Client error: " << e.what() << std::endl;
        return 1;
    }
    
    auto end_time = getCurrentTime();
    std::cout << "[Client] Total execution time: " << std::fixed << std::setprecision(2) 
              << (end_time - start_time) << " seconds" << std::endl;
    
    return 0;
}

// Compile with:
// g++ Multipath_Client.cpp -o Multipath_Client -I"../ezpwd-reed-solomon/c++" `pkg-config --cflags --libs opencv4` -std=c++17 -lstdc++fs