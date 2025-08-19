#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <sstream>
#include <algorithm>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <errno.h>
#include <queue>
#include <condition_variable>
#include <functional>
#include "ezpwd/rs"
#include <signal.h>

// === Server Configuration ===
const std::string SERVER_IP = "0.0.0.0";
const std::vector<int> SERVER_PORTS = {5500, 5501};
const int BUFFER_SIZE = 8192;
const int SOCKET_BUFFER_SIZE = 2097152;  // 2MB

// === Reed-Solomon Configuration ===
constexpr size_t RS_SYMBOLS = 255;
constexpr size_t RS_PAYLOAD = 239;
constexpr size_t RS_PARITY = RS_SYMBOLS - RS_PAYLOAD;

// === Sharding Configuration ===
constexpr int NUM_SHARDS = 32;
constexpr int WORKER_THREADS = 16;

// === Message Tracking ===
struct MessageInfo {
    std::map<int, std::vector<uint8_t>> fragments;
    std::set<int> received_fragment_ids;
    double first_timestamp;
    double last_timestamp;
    double server_start_time;
    int total_fragments;
    int received_fragments;
    int ecc_bytes;
    size_t total_bytes_received;
    std::chrono::steady_clock::time_point last_activity;
};

// === Sharded Global State ===
std::vector<std::unordered_map<std::string, MessageInfo>> sharded_fragment_buffer{NUM_SHARDS};
std::vector<std::mutex> shard_mutexes{NUM_SHARDS};
std::atomic<bool> server_running{true};

// === Thread Pool ===
std::queue<std::function<void()>> task_queue;
std::mutex queue_mutex;
std::condition_variable queue_condition;
std::vector<std::thread> worker_threads;

// === Statistics ===
std::atomic<size_t> total_packets_received{0};
std::atomic<size_t> total_packets_processed{0};
std::atomic<size_t> total_duplicate_packets{0};

double getCurrentTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

std::vector<std::string> split(const std::string& str, char delimiter) {
    std::vector<std::string> tokens;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

void processCompleteMessage(const std::string& message_id, 
                            std::map<int, std::vector<uint8_t>> fragments,
                            int total_blocks, double first_ts, double last_ts,
                            double server_start_time, size_t total_bytes_received) {
    
    auto decode_start_time = getCurrentTime();
    
    // Verify we have all fragments
    for (int i = 1; i <= total_blocks; ++i) {
        if (fragments.find(i) == fragments.end()) {
            std::lock_guard<std::mutex> output_lock(queue_mutex);
            std::cout << "[Error] Missing fragment " << i << " for " << message_id << std::endl;
            return;
        }
    }
    
    // Reconstruct encoded data
    std::vector<uint8_t> encodedData;
    encodedData.reserve(total_bytes_received);
    
    for (int i = 1; i <= total_blocks; ++i) {
        auto& fragment = fragments[i];
        encodedData.insert(encodedData.end(), fragment.begin(), fragment.end());
    }
    
    // Decode using Reed-Solomon
    ezpwd::RS<RS_SYMBOLS, RS_PAYLOAD> rs;
    std::vector<uint8_t> decodedData;
    bool decodingSuccess = true;
    int blocks_processed = 0;
    int blocks_corrected = 0;
    
    for (size_t pos = 0; pos < encodedData.size(); pos += RS_SYMBOLS) {
        if (encodedData.size() - pos < RS_SYMBOLS) {
            std::vector<uint8_t> paddedBlock(RS_SYMBOLS, 0);
            size_t remaining = encodedData.size() - pos;
            std::copy(encodedData.begin() + pos, encodedData.end(), paddedBlock.begin());
            
            std::vector<int> erasures;
            int corrected = rs.decode(paddedBlock, erasures);
            if (corrected < 0) {
                decodingSuccess = false;
                break;
            }
            
            if (corrected > 0) blocks_corrected++;
            
            size_t payload_bytes = std::min(remaining, static_cast<size_t>(RS_PAYLOAD));
            if (remaining > RS_PARITY) {
                payload_bytes = remaining - RS_PARITY;
            }
            decodedData.insert(decodedData.end(), paddedBlock.begin(), 
                             paddedBlock.begin() + payload_bytes);
            break;
        }
        
        std::vector<uint8_t> block(encodedData.begin() + pos, encodedData.begin() + pos + RS_SYMBOLS);
        std::vector<int> erasures;
        int corrected = rs.decode(block, erasures);
        
        if (corrected < 0) {
            decodingSuccess = false;
            break;
        }
        
        if (corrected > 0) blocks_corrected++;
        blocks_processed++;
        
        decodedData.insert(decodedData.end(), block.begin(), block.begin() + RS_PAYLOAD);
    }
    
    auto decode_end_time = getCurrentTime();
    
    double network_latency = last_ts - first_ts;
    double decode_time = decode_end_time - decode_start_time;
    double total_latency = network_latency + decode_time;
    
    {
        std::lock_guard<std::mutex> output_lock(queue_mutex);
        if (decodingSuccess) {
            total_packets_processed++;
            std::cout << "[Processed] " << message_id << " | "
                      << "Network: " << std::fixed << std::setprecision(4) << network_latency << "s | "
                      << "Decode: " << decode_time << "s | "
                      << "Total: " << total_latency << "s";
            if (blocks_corrected > 0) {
                std::cout << " | Corrected: " << blocks_corrected << "/" << blocks_processed;
            }
            std::cout << std::endl;
        } else {
            std::cout << "[Failed] " << message_id << " - Reed-Solomon decoding failed" << std::endl;
        }
    }
}

void handlePacket(std::vector<uint8_t> data, double server_start_time, int port) {
    total_packets_received++;
    
    std::string delimiter = "|||";
    auto it = std::search(data.begin(), data.end(), delimiter.begin(), delimiter.end());
    if (it == data.end()) {
        return;
    }
    
    std::string header(data.begin(), it);
    std::vector<uint8_t> payload(it + delimiter.size(), data.end());
    
    auto parts = split(header, '|');
    if (parts.size() != 5) {
        return;
    }
    
    try {
        std::string msg_id = parts[0];
        int frag_id = std::stoi(parts[1]);
        int total_frags = std::stoi(parts[2]);
        int ecc_bytes = std::stoi(parts[3]);
        double client_ts = std::stod(parts[4]);
        
        double current_time = getCurrentTime();
        
        // Shard selection
        size_t shard_index = std::hash<std::string>{}(msg_id) % NUM_SHARDS;
        std::unique_lock<std::mutex> lock(shard_mutexes[shard_index]);
        
        auto& message_map = sharded_fragment_buffer[shard_index];
        auto msg_it = message_map.find(msg_id);
        
        if (msg_it == message_map.end()) {
            MessageInfo new_info;
            new_info.first_timestamp = client_ts;
            new_info.server_start_time = server_start_time;
            new_info.total_fragments = total_frags;
            new_info.received_fragments = 0;
            new_info.ecc_bytes = ecc_bytes;
            new_info.total_bytes_received = 0;
            new_info.last_activity = std::chrono::steady_clock::now();
            message_map[msg_id] = std::move(new_info);
            msg_it = message_map.find(msg_id);
        }
        
        auto& info = msg_it->second;
        info.last_timestamp = current_time;
        info.last_activity = std::chrono::steady_clock::now();
        
        // Check for duplicate
        if (info.received_fragment_ids.find(frag_id) != info.received_fragment_ids.end()) {
            total_duplicate_packets++;
            return;
        }
        
        // Store fragment with move semantics
        info.fragments[frag_id] = std::move(payload);
        info.received_fragment_ids.insert(frag_id);
        info.received_fragments++;
        info.total_bytes_received += info.fragments[frag_id].size();
        
        // Check if message is complete
        if (info.received_fragments == total_frags) {
            MessageInfo complete_info = std::move(info);
            message_map.erase(msg_it);
            lock.unlock();
            
            // Submit to thread pool
            {
                std::lock_guard<std::mutex> queue_lock(queue_mutex);
                task_queue.push([complete_info, msg_id, total_frags]() {
                    processCompleteMessage(msg_id, complete_info.fragments,
                                          total_frags, complete_info.first_timestamp,
                                          complete_info.last_timestamp,
                                          complete_info.server_start_time,
                                          complete_info.total_bytes_received);
                });
            }
            queue_condition.notify_one();
        }
        
    } catch (const std::exception& e) {
        // Ignore invalid packets
    }
}

void runServerOnPort(int port) {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "Failed to create socket for port " << port << std::endl;
        return;
    }
    
    // Set socket options
    int opt = 1;
    if (setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        std::cerr << "Failed to set SO_REUSEADDR for port " << port << std::endl;
    }
    
    int buffer_size = SOCKET_BUFFER_SIZE;
    if (setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &buffer_size, sizeof(buffer_size)) < 0) {
        std::cerr << "Failed to set receive buffer size for port " << port << ": " 
                  << strerror(errno) << std::endl;
    }
    
    // Set receive timeout
    struct timeval timeout;
    timeout.tv_sec = 1;
    timeout.tv_usec = 0;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    
    if (bind(sock, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "Failed to bind to port " << port << ": " << strerror(errno) << std::endl;
        close(sock);
        return;
    }
    
    {
        std::lock_guard<std::mutex> output_lock(queue_mutex);
        std::cout << "[Server] Listening on port: " << port << " with buffer: " 
                  << SOCKET_BUFFER_SIZE << " bytes" << std::endl;
    }
    
    double server_start_time = getCurrentTime();
    std::vector<uint8_t> buffer(BUFFER_SIZE);
    
    while (server_running.load()) {
        struct sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        
        ssize_t bytes_received = recvfrom(sock, buffer.data(), BUFFER_SIZE, 0,
                                          (struct sockaddr*)&client_addr, &client_len);
        
        if (bytes_received > 0) {
            std::vector<uint8_t> packet_data(buffer.begin(), buffer.begin() + bytes_received);
            
            // Submit to thread pool
            {
                std::lock_guard<std::mutex> queue_lock(queue_mutex);
                task_queue.push([packet_data, server_start_time, port]() mutable {
                    handlePacket(std::move(packet_data), server_start_time, port);
                });
            }
            queue_condition.notify_one();
        } else if (bytes_received < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            } else {
                std::cerr << "Error receiving data on port " << port << ": " << strerror(errno) << std::endl;
                break;
            }
        }
    }
    
    close(sock);
    
    {
        std::lock_guard<std::mutex> output_lock(queue_mutex);
        std::cout << "[Server] Stopped listening on port: " << port << std::endl;
    }
}

void workerThread() {
    while (server_running.load()) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            queue_condition.wait(lock, [] {
                return !task_queue.empty() || !server_running.load();
            });
            
            if (!server_running.load() && task_queue.empty()) {
                return;
            }
            
            task = std::move(task_queue.front());
            task_queue.pop();
        }
        task();
    }
}

void printStatistics() {
    while (server_running.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        
        size_t pending_messages = 0;
        for (int i = 0; i < NUM_SHARDS; ++i) {
            std::lock_guard<std::mutex> lock(shard_mutexes[i]);
            pending_messages += sharded_fragment_buffer[i].size();
        }
        
        std::lock_guard<std::mutex> output_lock(queue_mutex);
    
    }
}

void cleanupOldMessages() {
    while (server_running.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(3));  // Cleanup interval
        auto now = std::chrono::steady_clock::now();
        auto timeout = std::chrono::seconds(15);  // Expiry timeout
        
        for (int i = 0; i < NUM_SHARDS; ++i) {
            std::unique_lock<std::mutex> lock(shard_mutexes[i]);
            auto& message_map = sharded_fragment_buffer[i];
            
            // Iterate through the stored messages and remove expired ones
            for (auto it = message_map.begin(); it != message_map.end();) {
                if (now - it->second.last_activity > timeout) {
                    std::lock_guard<std::mutex> output_lock(queue_mutex);
                    it = message_map.erase(it);  // Remove expired message
                } else {
                    ++it;
                }
            }
        }
    }
}

void signalHandler(int signal) {
    std::cout << "\n[Server] Shutting down gracefully..." << std::endl;
    server_running.store(false);
    queue_condition.notify_all();
}

int main() {
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);
    
    std::cout << "[Server] Starting UDP server with Reed-Solomon error correction..." << std::endl;
    std::cout << "[Config] Reed-Solomon: " << RS_SYMBOLS << " symbols, " 
              << RS_PAYLOAD << " payload, " << RS_PARITY << " parity" << std::endl;
    std::cout << "[Config] Shards: " << NUM_SHARDS << " | Worker Threads: " << WORKER_THREADS << std::endl;
    
    // Initialize worker threads
    for (int i = 0; i < WORKER_THREADS; ++i) {
        worker_threads.emplace_back(workerThread);
    }
    
    // Start server threads
    std::vector<std::thread> server_threads;
    for (int port : SERVER_PORTS) {
        server_threads.emplace_back(runServerOnPort, port);
    }
    
    // Start helper threads
    std::thread cleanup_thread(cleanupOldMessages);
    std::thread stats_thread(printStatistics);
    
    // Wait for server threads
    for (auto& thread : server_threads) {
        thread.join();
    }
    
    // Stop workers
    queue_condition.notify_all();
    for (auto& thread : worker_threads) {
        thread.join();
    }
    
    cleanup_thread.join();
    stats_thread.join();
    
    std::cout << "[Server] All threads stopped. Final statistics:" << std::endl;
    std::cout << "  Total packets received: " << total_packets_received.load() << std::endl;
    std::cout << "  Total packets processed: " << total_packets_processed.load() << std::endl;
    std::cout << "  Total duplicate packets: " << total_duplicate_packets.load() << std::endl;
    
    return 0;
}

// g++ Multipath_Server.cpp -o Multipath_Server -I"../ezpwd-reed-solomon/c++" -std=c++17 -lstdc++fs -pthread

