#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <thread>
#include <chrono>
#include <map>
#include <unordered_map>
#include <mutex>
#include <algorithm>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>
#include "ezpwd/rs"

// === Server Configuration ===
const std::string SERVER_IP = "0.0.0.0";  
const int SERVER_PORT = 5500;
const size_t MAX_PACKET_SIZE = 4096;
const int SOCKET_BUFFER_SIZE = 2097152;  // 2MB


// === Reed-Solomon Configuration ===
constexpr size_t RS_SYMBOLS = 255;
constexpr size_t RS_PAYLOAD = 239;
constexpr size_t RS_PARITY = RS_SYMBOLS - RS_PAYLOAD;

// === Global State ===
std::unordered_map<std::string, std::map<int, std::vector<uint8_t>>> fragment_buffer;
std::unordered_map<std::string, double> first_packet_timestamp;
std::unordered_map<std::string, double> last_packet_timestamp;
std::mutex buffer_mutex;

volatile sig_atomic_t server_running = 1;

double getCurrentTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

void processCompleteMessage(const std::string& message_id, 
                            const std::map<int, std::vector<uint8_t>>& fragments,
                            int ecc_bytes, double first_ts, double last_ts) {
    try {
        // Combine fragments in order
        std::vector<uint8_t> combined;
        for (const auto& pair : fragments) {
            const auto& fragment = pair.second;
            combined.insert(combined.end(), fragment.begin(), fragment.end());
        }
        
        auto start_decode = getCurrentTime();
        ezpwd::RS<RS_SYMBOLS, RS_PAYLOAD> rs;
        
        std::vector<uint8_t> decoded_data;
        size_t pos = 0;
        int block_count = 0;
        
        while (pos < combined.size()) {
            size_t remaining = combined.size() - pos;
            
            if (remaining >= RS_SYMBOLS) {
                std::vector<uint8_t> block(combined.begin() + pos, combined.begin() + pos + RS_SYMBOLS);
                int result = rs.decode(block);
                if (result < 0) {
                    // Decoding error, silently return (no print)
                    return;
                }
                decoded_data.insert(decoded_data.end(), block.begin(), block.begin() + RS_PAYLOAD);
                pos += RS_SYMBOLS;
            } else {
                std::vector<uint8_t> padded_block(RS_SYMBOLS, 0);
                std::copy(combined.begin() + pos, combined.end(), padded_block.begin());
                int result = rs.decode(padded_block);
                if (result < 0) {
                    return;
                }
                size_t payload_bytes_to_add = remaining > RS_PARITY ? remaining - RS_PARITY : 0;
                if (payload_bytes_to_add > RS_PAYLOAD) {
                    payload_bytes_to_add = RS_PAYLOAD;
                }
                decoded_data.insert(decoded_data.end(), padded_block.begin(), padded_block.begin() + payload_bytes_to_add);
                break;
            }
            block_count++;
        }
        
        auto decode_time = getCurrentTime() - start_decode;
        double network_latency = last_ts - first_ts;
        double total_latency = network_latency + decode_time;
        
        // Only concise print as requested
        std::cout << "[Processed] " << message_id << " | "
                  << "Network: " << std::fixed << std::setprecision(4) << network_latency << "s | "
                  << "Decode: " << std::fixed << std::setprecision(4) << decode_time << "s | "
                  << "Total: " << std::fixed << std::setprecision(4) << total_latency << "s" << std::endl;
        
    } catch (...) {
        // Silent catch - no print
    }
}

void handlePacket(const std::vector<uint8_t>& data) {
    try {
        const std::string separator = "|||";
        auto separator_pos = std::search(data.begin(), data.end(), separator.begin(), separator.end());
        if (separator_pos == data.end()) return; // No separator, ignore silently
        
        std::string header(data.begin(), separator_pos);
        std::vector<uint8_t> payload(separator_pos + separator.length(), data.end());
        
        std::istringstream ss(header);
        std::string token;
        std::vector<std::string> parts;
        while (std::getline(ss, token, '|')) parts.push_back(token);
        if (parts.size() != 5) return; // Invalid header silently
        
        std::string msg_id = parts[0];
        int frag_id = std::stoi(parts[1]);
        int total_frags = std::stoi(parts[2]);
        int ecc_bytes = std::stoi(parts[3]);
        double client_ts = std::stod(parts[4]);
        
        std::lock_guard<std::mutex> lock(buffer_mutex);
        if (first_packet_timestamp.find(msg_id) == first_packet_timestamp.end()) {
            first_packet_timestamp[msg_id] = client_ts;
            last_packet_timestamp[msg_id] = getCurrentTime();
        } else {
            last_packet_timestamp[msg_id] = getCurrentTime();
        }
        
        fragment_buffer[msg_id][frag_id] = payload;
        
        if (static_cast<int>(fragment_buffer[msg_id].size()) == total_frags) {
            auto fragments = fragment_buffer[msg_id];
            double first_ts = first_packet_timestamp[msg_id];
            double last_ts = last_packet_timestamp[msg_id];
            
            fragment_buffer.erase(msg_id);
            first_packet_timestamp.erase(msg_id);
            last_packet_timestamp.erase(msg_id);
            
            std::thread(processCompleteMessage, msg_id, fragments, ecc_bytes, first_ts, last_ts).detach();
        }
    } catch (...) {
        // Silent catch
    }
}

void signalHandler(int signal) {
    if (signal == SIGINT) {
        server_running = 0;
    }
}

void cleanupOldMessages() {
    while (server_running) {
        std::this_thread::sleep_for(std::chrono::seconds(30));  // Cleanup every 30 seconds
        
        if (!server_running) break; // Check again after sleep
        
        std::vector<std::string> messages_to_remove;
        
        // FIRST PASS: Only read operations under lock
        {
            std::lock_guard<std::mutex> lock(buffer_mutex);
            auto now = getCurrentTime();
            
            // Only iterate and collect - no modifications
            for (const auto& entry : last_packet_timestamp) {
                const std::string& msg_id = entry.first;
                double last_timestamp = entry.second;
                
                // If the message is older than threshold (60 seconds), mark for cleanup
                if (now - last_timestamp > 60.0) {
                    // Verify the message still exists in fragment_buffer
                    if (fragment_buffer.find(msg_id) != fragment_buffer.end()) {
                        messages_to_remove.push_back(msg_id);
                    }
                }
            }
        }
        
        // SECOND PASS: Remove collected messages under lock
        if (!messages_to_remove.empty()) {
            std::lock_guard<std::mutex> lock(buffer_mutex);
            
            for (const std::string& msg_id : messages_to_remove) {
                // Double-check existence before removal (defensive programming)
                if (fragment_buffer.find(msg_id) != fragment_buffer.end()) {
                    std::cout << "[Cleanup] Removing old message: " << msg_id << std::endl;
                    fragment_buffer.erase(msg_id);
                }
                if (first_packet_timestamp.find(msg_id) != first_packet_timestamp.end()) {
                    first_packet_timestamp.erase(msg_id);
                }
                if (last_packet_timestamp.find(msg_id) != last_packet_timestamp.end()) {
                    last_packet_timestamp.erase(msg_id);
                }
            }
        }
    }
}

void runServer() {
    int server_socket = socket(AF_INET, SOCK_DGRAM, 0);
    if (server_socket < 0) {
        std::cerr << "Failed to create socket" << std::endl;
        return;
    }
    
    int reuse = 1;
    setsockopt(server_socket, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    int buffer_size = SOCKET_BUFFER_SIZE;
    setsockopt(server_socket, SOL_SOCKET, SO_RCVBUF, &buffer_size, sizeof(buffer_size));
    
    struct sockaddr_in server_addr{};
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(SERVER_PORT);
    if (SERVER_IP == "0.0.0.0") {
        server_addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        if (inet_pton(AF_INET, SERVER_IP.c_str(), &server_addr.sin_addr) <= 0) {
            std::cerr << "Invalid server IP address" << std::endl;
            close(server_socket);
            return;
        }
    }
    
    if (bind(server_socket, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
        std::cerr << "Failed to bind socket to " << SERVER_IP << ":" << SERVER_PORT << std::endl;
        close(server_socket);
        return;
    }
    
    std::cout << "Server running on " << SERVER_IP << ":" << SERVER_PORT << std::endl;
    std::cout << "Reed-Solomon: RS(" << RS_SYMBOLS << "," << RS_PAYLOAD << ") with " << RS_PARITY << " parity symbols" << std::endl;
    std::cout << "Press Ctrl+C to stop the server" << std::endl;
    
    std::vector<uint8_t> buffer(MAX_PACKET_SIZE);
    struct sockaddr_in client_addr{};
    socklen_t client_addr_len = sizeof(client_addr);
    
    while (server_running) {
        ssize_t bytes_received = recvfrom(server_socket, buffer.data(), buffer.size(), 0,
                                          (struct sockaddr*)&client_addr, &client_addr_len);
        if (bytes_received > 0) {
            std::vector<uint8_t> packet_data(buffer.begin(), buffer.begin() + bytes_received);
            std::thread(handlePacket, packet_data).detach();
        } else if (bytes_received < 0 && server_running) {
            std::cerr << "Error receiving data" << std::endl;
        }
    }
    
    close(server_socket);
    std::cout << "Server shutdown complete" << std::endl;
}

int main() {
    std::cout << "=== Single-Path UDP Image Server ===" << std::endl;
    
    signal(SIGINT, signalHandler);
    signal(SIGTERM, SIG_IGN);  // Ignore SIGTERM or handle as needed
    
    std::thread cleanup_thread(cleanupOldMessages);  // Start cleanup thread
    
    try {
        runServer();
    } catch (const std::exception& e) {
        std::cerr << "Server error: " << e.what() << std::endl;
        server_running = 0;  // Signal cleanup thread to stop
    }
    
    if (cleanup_thread.joinable()) {
        cleanup_thread.join();  // Wait for cleanup thread to finish
    }
    
    return 0;
}


// g++ Singlepath_Server.cpp -o SinglePath_Server -I"../ezpwd-reed-solomon/c++" -std=c++17 -lstdc++fs -pthread