#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include "ezpwd/rs"
#include <bits/stl_numeric.h>

// === Client Configuration ===
const std::string SERVER_IP = "192.168.0.104";
const int SERVER_PORT = 5500;
const std::string SINGLE_INTERFACE = "192.168.0.107";
const std::string IMAGES_PATH = "/home/abhishek-singh/Desktop/Multipath/Images1000";
const int FRAGMENT_SIZE = 512;

const int IMAGES_PER_BATCH = 6;        // Same as multipath
const int SLEEP_DURATION = 1.2;        

const int PACKET_PACING_MS = 2;      
const int MAX_SOCKET_REUSE = 100;       

// === Reed-Solomon Configuration ===
constexpr size_t RS_SYMBOLS = 255;
constexpr size_t RS_PAYLOAD = 223;
constexpr size_t RS_PARITY = RS_SYMBOLS - RS_PAYLOAD;

double getCurrentTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

bool readFile(const std::string& filename, std::vector<uint8_t>& data) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return false;
    }
    
    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    
    data.resize(fileSize);
    file.read(reinterpret_cast<char*>(data.data()), fileSize);
    return true;
}

std::vector<std::vector<uint8_t>> encodeImageWithRS(const std::vector<uint8_t>& imageData) {
    ezpwd::RS<RS_SYMBOLS, RS_PAYLOAD> rs;
    
    // Calculate number of blocks needed
    size_t totalBlocks = (imageData.size() + RS_PAYLOAD - 1) / RS_PAYLOAD;
    std::vector<std::vector<uint8_t>> encodedBlocks;
    encodedBlocks.reserve(totalBlocks);
    
    for (size_t blockIdx = 0; blockIdx < totalBlocks; ++blockIdx) {
        // Create data block
        std::vector<uint8_t> block(RS_PAYLOAD, 0);
        
        // Copy image data to block
        size_t startPos = blockIdx * RS_PAYLOAD;
        size_t copySize = std::min(RS_PAYLOAD, imageData.size() - startPos);
        for (size_t i = 0; i < copySize; ++i) {
            block[i] = imageData[startPos + i];
        }
        
        // Encode block
        std::vector<uint8_t> encoded = block;
        int result = rs.encode(encoded);
        if (result < 0) {
            std::cerr << "Error encoding block " << blockIdx << std::endl;
            return {};
        }
        
        encodedBlocks.push_back(encoded);
    }
    
    return encodedBlocks;
}

int createSocket(const std::string& bind_ip) {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "Failed to create socket" << std::endl;
        return -1;
    }
    
    // Set socket buffer size - SAME AS MULTIPATH
    int buffer_size = 262144; // 256KB
    setsockopt(sock, SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size));
    
    // Bind to specific interface
    struct sockaddr_in bind_addr;
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port = 0; // Let system choose port
    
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

void sendFragment(int sock, const std::string& message_id, int fragment_id, int total_fragments,
                  const std::vector<uint8_t>& fragment) {
    // Create destination address
    struct sockaddr_in server_addr;
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(SERVER_PORT);
    
    if (inet_pton(AF_INET, SERVER_IP.c_str(), &server_addr.sin_addr) <= 0) {
        std::cerr << "Invalid server IP address" << std::endl;
        return;
    }
    
    // Create packet with metadata - SAME FORMAT AS MULTIPATH
    double timestamp = getCurrentTime();
    std::stringstream metadata;
    metadata << message_id << "|" << fragment_id << "|" << total_fragments
             << "|" << RS_PARITY << "|" << std::fixed << std::setprecision(6) << timestamp << "|||";
    
    std::string metadata_str = metadata.str();
    std::vector<uint8_t> packet;
    packet.insert(packet.end(), metadata_str.begin(), metadata_str.end());
    packet.insert(packet.end(), fragment.begin(), fragment.end());
    
    // Send packet
    ssize_t bytes_sent = sendto(sock, packet.data(), packet.size(), 0,
                               (struct sockaddr*)&server_addr, sizeof(server_addr));
    
    if (bytes_sent > 0) {
        std::cout << "[Client] Sent: " << message_id << " - Fragment " << fragment_id
                  << "/" << total_fragments << " (" << bytes_sent << " bytes)" << std::endl;
    } else {
        std::cerr << "Failed to send fragment " << fragment_id << std::endl;
    }
}

// Fixed function that matches multipath pattern
void sendImageUsingInterface(const std::string& message_id, 
                           const std::vector<std::vector<uint8_t>>& fragments,
                           int total_fragments, const std::string& interface_ip,
                           const std::vector<int>& fragment_ids) {
    
    int sock = createSocket(interface_ip);
    if (sock < 0) {
        std::cerr << "Failed to create socket for interface: " << interface_ip << std::endl;
        return;
    }
    
    int counter = 0;
    for (int fragment_id : fragment_ids) {
        if (fragment_id >= 0 && fragment_id < static_cast<int>(fragments.size())) {
            sendFragment(sock, message_id, fragment_id + 1, total_fragments, fragments[fragment_id]);
            
            // Reuse socket for MAX_SOCKET_REUSE fragments then recreate - SAME AS MULTIPATH
            if (++counter >= MAX_SOCKET_REUSE) {
                close(sock);
                sock = createSocket(interface_ip);
                counter = 0;
                if (sock < 0) {
                    std::cerr << "Failed to recreate socket" << std::endl;
                    return;
                }
            }
            
            // Pacing between packets - SAME AS MULTIPATH (2ms)
            std::this_thread::sleep_for(std::chrono::milliseconds(PACKET_PACING_MS));
        }
    }
    
    close(sock);
    std::cout << "[Client] Completed sending fragments using " << interface_ip << std::endl;
}

void processSingleImage(const std::string& image_path, int idx) {
    // Read image
    std::vector<uint8_t> imageData;
    if (!readFile(image_path, imageData)) {
        return;
    }
    
    // Encode with Reed-Solomon
    auto encodedBlocks = encodeImageWithRS(imageData);
    if (encodedBlocks.empty()) {
        std::cerr << "Failed to encode image: " << image_path << std::endl;
        return;
    }
    
    // Create encoded data stream
    std::vector<uint8_t> encodedData;
    for (const auto& block : encodedBlocks) {
        encodedData.insert(encodedData.end(), block.begin(), block.end());
    }
    
    // Fragment the encoded data
    std::vector<std::vector<uint8_t>> fragments;
    for (size_t i = 0; i < encodedData.size(); i += FRAGMENT_SIZE) {
        size_t fragmentSize = std::min(static_cast<size_t>(FRAGMENT_SIZE), encodedData.size() - i);
        std::vector<uint8_t> fragment(encodedData.begin() + i, encodedData.begin() + i + fragmentSize);
        fragments.push_back(fragment);
    }
    
    int total_fragments = fragments.size();
    std::string message_id = "img_" + std::to_string(idx + 1);
    
    std::cout << "[Client] Processing image " << (idx + 1) << ": "
              << std::filesystem::path(image_path).filename().string()
              << " (" << imageData.size() << " bytes -> " << total_fragments << " fragments)" << std::endl;
    
    // Create sequential fragment IDs for single path transmission
    std::vector<int> fragment_ids(total_fragments);
    std::iota(fragment_ids.begin(), fragment_ids.end(), 0);
    
    // Send all fragments using single interface (following multipath pattern)
    sendImageUsingInterface(message_id, fragments, total_fragments, SINGLE_INTERFACE, fragment_ids);
    
    std::cout << "[Client] Completed sending image " << message_id << std::endl;
}

void sendImagesFromDirectory(const std::string& image_dir) {
    std::vector<std::string> image_files;
    
    // Get all image files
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
    std::cout << "[Client] Rate limiting: Sleep " << SLEEP_DURATION
              << "s after every " << IMAGES_PER_BATCH << " images" << std::endl;
    
    // Sort files for consistent processing order
    std::sort(image_files.begin(), image_files.end());
    
    for (int idx = 0; idx < total_images; ++idx) {
        std::cout << "[Client] Processing image " << (idx + 1) << "/" << total_images
                  << ": " << std::filesystem::path(image_files[idx]).filename().string() << std::endl;
        
        // Process the image
        processSingleImage(image_files[idx], idx);
        
        // Rate limiting: Sleep after every IMAGES_PER_BATCH images - SAME AS MULTIPATH
        if ((idx + 1) % IMAGES_PER_BATCH == 0 && (idx + 1) < total_images) {
            std::cout << "[Client] Processed " << (idx + 1)
                      << " images. Sleeping for " << SLEEP_DURATION
                      << " second(s) for rate limiting..." << std::endl;
            std::this_thread::sleep_for(std::chrono::seconds(SLEEP_DURATION));
            std::cout << "[Client] Resuming after rate limiting sleep..." << std::endl;
        }
    }
    
    std::cout << "[Client] All images have been sent successfully." << std::endl;
}

int main() {
    std::cout << "=== Fair Single-Path Image Client ===" << std::endl;
    std::cout << "Reed-Solomon: RS(" << RS_SYMBOLS << "," << RS_PAYLOAD << ") with " << RS_PARITY << " parity symbols" << std::endl;
    std::cout << "Server IP: " << SERVER_IP << std::endl;
    std::cout << "Server Port: " << SERVER_PORT << std::endl;
    std::cout << "Interface: " << SINGLE_INTERFACE << std::endl;
    std::cout << "Images Path: " << IMAGES_PATH << std::endl;
    std::cout << "Packet Pacing: " << PACKET_PACING_MS << "ms between fragments" << std::endl;
    std::cout << "Socket Reuse: " << MAX_SOCKET_REUSE << " fragments per socket" << std::endl;
    std::cout << "Rate Limiting: " << IMAGES_PER_BATCH << " images per batch, " << SLEEP_DURATION << "s sleep" << std::endl;
    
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
// g++ SinglePath_Client.cpp -o SinglePath_Client -I"../ezpwd-reed-solomon/c++" -std=c++17 -lstdc++fss