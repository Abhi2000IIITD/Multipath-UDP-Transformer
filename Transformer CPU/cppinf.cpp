// #include <opencv2/opencv.hpp>
// #include <onnxruntime_cxx_api.h>
// #include <iostream>
// #include <vector>
// #include <cmath>

// using namespace cv;
// using namespace std;

// vector<float> get_image(Mat& img) {
//     cout << "Input image shape: " << img.rows << "x" << img.cols << "x" << img.channels() << endl;
    
//     // Convert to float32 and normalize to [0, 1]
//     Mat float_img;
//     img.convertTo(float_img, CV_32F, 1.0/255.0);
    
//     // Convert from HWC to CHW format
//     vector<Mat> channels;
//     split(float_img, channels);
    
//     vector<float> result;
//     for (int c = 0; c < channels.size(); c++) {
//         for (int h = 0; h < channels[c].rows; h++) {
//             for (int w = 0; w < channels[c].cols; w++) {
//                 result.push_back(channels[c].at<float>(h, w));
//             }
//         }
//     }
    
//     cout << "Converted image data size: " << result.size() << endl;
//     return result;
// }

// int ceil_modulo(int x, int mod) {
//     if (x % mod == 0) return x;
//     return (x / mod + 1) * mod;
// }

// Mat pad_img_to_modulo(Mat& img, int mod) {
//     int out_height = ceil_modulo(img.rows, mod);
//     int out_width = ceil_modulo(img.cols, mod);
    
//     cout << "Padding from " << img.rows << "x" << img.cols << " to " << out_height << "x" << out_width << endl;
    
//     Mat padded;
//     copyMakeBorder(img, padded, 0, out_height - img.rows, 0, out_width - img.cols, BORDER_REFLECT);
//     return padded;
// }

// int main() {
//     try {
//         cout << "Starting LaMa inference..." << endl;
        
//         // Initialize ONNX Runtime
//         Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LaMaInference");
//         Ort::SessionOptions session_options;
        
//         // Load the model
//         string model_path = "/home/iiit-delhi/Desktop/Multipath UDP/Transformer/LaMa/Codes/lama_fp32.onnx";
//         cout << "Loading model from: " << model_path << endl;
//         Ort::Session session(env, model_path.c_str(), session_options);
        
//         // Load and resize image to 512x512
//         string image_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/bear_1_1.jpg";
//         cout << "Loading image from: " << image_path << endl;
//         Mat image = imread(image_path, IMREAD_COLOR);
//         if (image.empty()) {
//             cout << "Error: Could not load image!" << endl;
//             return -1;
//         }
//         cvtColor(image, image, COLOR_BGR2RGB);  // Convert BGR to RGB
//         resize(image, image, Size(512, 512));
        
//         // Load and resize mask to 512x512, convert to grayscale
//         string mask_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/bear_1_1_mask_10percent.png";
//         cout << "Loading mask from: " << mask_path << endl;
//         Mat mask = imread(mask_path, IMREAD_GRAYSCALE);
//         if (mask.empty()) {
//             cout << "Error: Could not load mask!" << endl;
//             return -1;
//         }
//         resize(mask, mask, Size(512, 512));
        
//         // Apply modulo padding (pad_out_to_modulo=8)
//         image = pad_img_to_modulo(image, 8);
//         mask = pad_img_to_modulo(mask, 8);
        
//         int padded_h = image.rows;
//         int padded_w = image.cols;
//         cout << "Final padded size: " << padded_h << "x" << padded_w << endl;
        
//         // Prepare image data
//         vector<float> image_data = get_image(image);
        
//         // Prepare mask data
//         vector<float> mask_data;
//         for (int h = 0; h < padded_h; h++) {
//             for (int w = 0; w < padded_w; w++) {
//                 float val = mask.at<uint8_t>(h, w) / 255.0f;
//                 mask_data.push_back(val > 0 ? 1.0f : 0.0f);  // Binary mask
//             }
//         }
//         cout << "Mask data size: " << mask_data.size() << endl;
        
//         // Create input tensors
//         auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
//         // Image tensor (1, 3, H, W)
//         vector<int64_t> image_shape = {1, 3, padded_h, padded_w};
//         Ort::Value image_tensor = Ort::Value::CreateTensor<float>(memory_info, image_data.data(), image_data.size(), image_shape.data(), image_shape.size());
        
//         // Mask tensor (1, 1, H, W)  
//         vector<int64_t> mask_shape = {1, 1, padded_h, padded_w};
//         Ort::Value mask_tensor = Ort::Value::CreateTensor<float>(memory_info, mask_data.data(), mask_data.size(), mask_shape.data(), mask_shape.size());
        
//         // Input names
//         vector<const char*> input_names = {"image", "mask"};
//         vector<Ort::Value> input_tensors;
//         input_tensors.push_back(move(image_tensor));
//         input_tensors.push_back(move(mask_tensor));
        
//         // Output names
//         vector<const char*> output_names = {"output"};
        
//         cout << "Running inference..." << endl;
//         // Run inference
//         auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(), output_names.data(), output_names.size());
        
//         // Get output tensor
//         float* output_data = outputs[0].GetTensorMutableData<float>();
//         auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        
//         cout << "Output shape: ";
//         for (auto dim : output_shape) {
//             cout << dim << " ";
//         }
//         cout << endl;
        
//         // Extract the first batch (output[0][0] equivalent)
//         int output_h = output_shape[2];
//         int output_w = output_shape[3];
//         int output_c = output_shape[1];
        
//         cout << "Processing output: " << output_c << "x" << output_h << "x" << output_w << endl;
        
//         // Crop back to original size (512x512) if padding was applied
//         int crop_h = min(output_h, 512);
//         int crop_w = min(output_w, 512);
        
//         // Postprocess output: CHW to HWC and convert to uint8
//         Mat output_image(crop_h, crop_w, CV_8UC3);
//         for (int h = 0; h < crop_h; h++) {
//             for (int w = 0; w < crop_w; w++) {
//                 for (int c = 0; c < 3; c++) {
//                     float val = output_data[c * output_h * output_w + h * output_w + w];
//                     // Clamp values to [0, 255] range
//                     val = max(0.0f, min(255.0f, val));
//                     output_image.at<Vec3b>(h, w)[2-c] = static_cast<uint8_t>(val); // RGB to BGR
//                 }
//             }
//         }
        
//         // Save result
//         string output_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/bear_1_1_inpainted_cpp.jpg";
//         cout << "Saving result to: " << output_path << endl;
//         imwrite(output_path, output_image);
//         cout << "Inpainting completed! Result saved." << endl;
        
//     } catch (const exception& e) {
//         cout << "Error: " << e.what() << endl;
//         return -1;
//     }
    
//     return 0;
// }


#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

using namespace cv;
using namespace std;

vector<float> get_image(Mat& img) {
    cout << "Input image shape: " << img.rows << "x" << img.cols << "x" << img.channels() << endl;
    
    // Convert to float32 and normalize to [0, 1]
    Mat float_img;
    img.convertTo(float_img, CV_32F, 1.0/255.0);
    
    // Convert from HWC to CHW format
    vector<Mat> channels;
    split(float_img, channels);
    
    vector<float> result;
    for (int c = 0; c < channels.size(); c++) {
        for (int h = 0; h < channels[c].rows; h++) {
            for (int w = 0; w < channels[c].cols; w++) {
                result.push_back(channels[c].at<float>(h, w));
            }
        }
    }
    
    cout << "Converted image data size: " << result.size() << endl;
    return result;
}

int ceil_modulo(int x, int mod) {
    if (x % mod == 0) return x;
    return (x / mod + 1) * mod;
}

Mat pad_img_to_modulo(Mat& img, int mod) {
    int out_height = ceil_modulo(img.rows, mod);
    int out_width = ceil_modulo(img.cols, mod);
    
    cout << "Padding from " << img.rows << "x" << img.cols << " to " << out_height << "x" << out_width << endl;
    
    Mat padded;
    copyMakeBorder(img, padded, 0, out_height - img.rows, 0, out_width - img.cols, BORDER_REFLECT);
    return padded;
}

int main() {
    try {
        cout << "Starting LaMa inference..." << endl;
        
        // Initialize ONNX Runtime
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LaMaInference");
        Ort::SessionOptions session_options;
        
        // Load the model
        string model_path = "/home/iiit-delhi/Desktop/Multipath UDP/Transformer/LaMa/Codes/lama_fp32.onnx";
        cout << "Loading model from: " << model_path << endl;
        Ort::Session session(env, model_path.c_str(), session_options);
        
        // Load and resize image to 512x512
        string image_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/traffic.jpeg";
        cout << "Loading image from: " << image_path << endl;
        Mat image = imread(image_path, IMREAD_COLOR);
        if (image.empty()) {
            cout << "Error: Could not load image!" << endl;
            return -1;
        }
        cvtColor(image, image, COLOR_BGR2RGB);  // Convert BGR to RGB
        resize(image, image, Size(512, 512));
        
        // Load and resize mask to 512x512, convert to grayscale
        string mask_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/bear_1_1_mask_10percent.png";
        cout << "Loading mask from: " << mask_path << endl;
        Mat mask = imread(mask_path, IMREAD_GRAYSCALE);
        if (mask.empty()) {
            cout << "Error: Could not load mask!" << endl;
            return -1;
        }
        resize(mask, mask, Size(512, 512));
        
        // Apply modulo padding (pad_out_to_modulo=8)
        image = pad_img_to_modulo(image, 8);
        mask = pad_img_to_modulo(mask, 8);
        
        int padded_h = image.rows;
        int padded_w = image.cols;
        cout << "Final padded size: " << padded_h << "x" << padded_w << endl;
        
        // Prepare image data
        vector<float> image_data = get_image(image);
        
        // Prepare mask data
        vector<float> mask_data;
        for (int h = 0; h < padded_h; h++) {
            for (int w = 0; w < padded_w; w++) {
                float val = mask.at<uint8_t>(h, w) / 255.0f;
                mask_data.push_back(val > 0 ? 1.0f : 0.0f);  // Binary mask
            }
        }
        cout << "Mask data size: " << mask_data.size() << endl;
        
        // Create input tensors
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        // Image tensor (1, 3, H, W)
        vector<int64_t> image_shape = {1, 3, padded_h, padded_w};
        Ort::Value image_tensor = Ort::Value::CreateTensor<float>(memory_info, image_data.data(), image_data.size(), image_shape.data(), image_shape.size());
        
        // Mask tensor (1, 1, H, W)  
        vector<int64_t> mask_shape = {1, 1, padded_h, padded_w};
        Ort::Value mask_tensor = Ort::Value::CreateTensor<float>(memory_info, mask_data.data(), mask_data.size(), mask_shape.data(), mask_shape.size());
        
        // Input names
        vector<const char*> input_names = {"image", "mask"};
        vector<Ort::Value> input_tensors;
        input_tensors.push_back(move(image_tensor));
        input_tensors.push_back(move(mask_tensor));
        
        // Output names
        vector<const char*> output_names = {"output"};
        
        cout << "Running inference..." << endl;
        
        // Start timing inference
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // Run inference
        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(), output_names.data(), output_names.size());
        
        // End timing inference
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
        cout << "Inference time: " << duration.count() << " ms" << endl;
        
        // Get output tensor
        float* output_data = outputs[0].GetTensorMutableData<float>();
        auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        
        cout << "Output shape: ";
        for (auto dim : output_shape) {
            cout << dim << " ";
        }
        cout << endl;
        
        // Extract the first batch (output[0][0] equivalent)
        int output_h = output_shape[2];
        int output_w = output_shape[3];
        int output_c = output_shape[1];
        
        cout << "Processing output: " << output_c << "x" << output_h << "x" << output_w << endl;
        
        // Crop back to original size (512x512) if padding was applied
        int crop_h = min(output_h, 512);
        int crop_w = min(output_w, 512);
        
        // Postprocess output: CHW to HWC and convert to uint8
        Mat output_image(crop_h, crop_w, CV_8UC3);
        for (int h = 0; h < crop_h; h++) {
            for (int w = 0; w < crop_w; w++) {
                for (int c = 0; c < 3; c++) {
                    float val = output_data[c * output_h * output_w + h * output_w + w];
                    // Clamp values to [0, 255] range
                    val = max(0.0f, min(255.0f, val));
                    output_image.at<Vec3b>(h, w)[2-c] = static_cast<uint8_t>(val); // RGB to BGR
                }
            }
        }
        
        // Save result
        string output_path = "/home/iiit-delhi/Desktop/Multipath UDP/Images10/bear_1_1_inpainted20_cpp.jpg";
        cout << "Saving result to: " << output_path << endl;
        imwrite(output_path, output_image);
        cout << "Inpainting completed! Result saved." << endl;
        
    } catch (const exception& e) {
        cout << "Error: " << e.what() << endl;
        return -1;
    }
    
    return 0;
}


//g++ -std=c++17 -o cppinf cppinf.cpp     `pkg-config --cflags --libs opencv4