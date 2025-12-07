/*
 * ESP32-CAM Human Detection System v6.0 (WITH TFLITE + MOTION DETECTION)
 * 
 * Flow: Motion Detection → TFLite On-Device Check → Server Cross-Verification
 * - Stage 1: Motion detection using frame differencing
 * - Stage 2: TFLite Micro on-device human detection
 * - Stage 3: YOLO server verification (only if TFLite confirms human)
 * 
 * Camera settings UNCHANGED (VGA JPEG) - critical for YOLO model accuracy
 */

#include "esp_camera.h"
#include "esp_timer.h"
#include "img_converters.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include "driver/rtc_io.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "esp_heap_caps.h"

// TensorFlow Lite Micro
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
//#include "tensorflow/lite/version.h"
#include "person_detect_model_data.h"

// ==================== CONFIGURATION ====================

// WiFi
const char* WIFI_SSID = "Galaxy A50s1EE9";
const char* WIFI_PASS = "kphn6124";

// Server
const char* INFERENCE_SERVER_IP = "10.227.132.117";
const int INFERENCE_SERVER_PORT = 5000;
const char* INFERENCE_ENDPOINT = "/infer";

// Camera - UNCHANGED (Critical for YOLO model accuracy)
#define FRAME_SIZE FRAMESIZE_VGA        // 640x480 - optimal for YOLO
#define JPEG_QUALITY 12                 // Better quality, fewer artifacts
#define PIXEL_FORMAT PIXFORMAT_JPEG

// Motion Detection
#define MOTION_BLOCK_SIZE 16
#define MOTION_BLOCKS_THRESHOLD 8
#define MOTION_BLOCK_DIFF_THRESHOLD 20
#define MOTION_FRAMES_REQUIRED 2
#define MOTION_WINDOW_MS 5000
#define MOTION_CHECK_INTERVAL_MS 200

// TFLite Model Configuration
// Espressif / TensorFlow person detection model expects 96x96x1 grayscale int8
#define TFLITE_INPUT_WIDTH 96
#define TFLITE_INPUT_HEIGHT 96
#define TFLITE_INPUT_CHANNELS 1         // Grayscale
#define TFLITE_CONFIDENCE_THRESHOLD 0.5 // Threshold for on-device person detection
//#define TFLITE_TENSOR_ARENA_SIZE (73 * 1024)  // ~73KB tensor arena for model
#define TFLITE_TENSOR_ARENA_SIZE (120 * 1024)  // 120 KB arena in PSRAM

// Detection Thresholds
#define SERVER_CONFIDENCE_THRESHOLD 0.3

// Cooldown Settings
#define SERVER_CHECK_COOLDOWN_MS 30000UL
#define ALERT_COOLDOWN_MS 300000UL  // 5 minutes

// Upload Settings
#define UPLOAD_TIMEOUT_MS 270000
#define UPLOAD_RETRY_COUNT 1

// Hardware
#define LED_PIN 33
#define FLASH_LED_PIN 4

// Camera Pins (AI Thinker ESP32-CAM)
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ==================== STATE MACHINE ====================

enum SystemState {
  STATE_IDLE,
  STATE_MOTION_DETECTED,
  STATE_TFLITE_CHECKING,        // NEW: On-device TFLite verification
  STATE_SERVER_CHECKING,
  STATE_INTRUDER_CONFIRMED,
  STATE_SERVER_COOLDOWN,
  STATE_ALERT_COOLDOWN
};

SystemState current_state = STATE_IDLE;
unsigned long state_change_time = 0;
unsigned long last_server_check = 0;
unsigned long last_alert_time = 0;
unsigned long last_motion_check = 0;
int motion_frame_count = 0;

// For cooldown progress logging
unsigned long last_alert_status_log = 0;
unsigned long last_server_status_log = 0;

// ==================== GLOBALS ====================

String inference_url;
bool server_available = true;

// Motion Detection
uint8_t* prev_luminance = NULL;
uint8_t* curr_luminance = NULL;
int motion_blocks_x = 0;
int motion_blocks_y = 0;
int total_motion_blocks = 0;
bool motion_initialized = false;

// TFLite Micro
namespace {
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  constexpr int kTensorArenaSize = TFLITE_TENSOR_ARENA_SIZE;
  static uint8_t* tensor_arena = nullptr;  // allocated in PSRAM

  bool tflite_available = false;
}

// Statistics
int total_motion_events = 0;
int tflite_checks = 0;
int tflite_detections = 0;
int tflite_false_negatives = 0;
int server_requests = 0;
int confirmed_detections = 0;
int false_alarms = 0;
int connection_failures = 0;
int timeout_errors = 0;

// ==================== HELPERS ====================

String repeatChar(char c, int n) {
  String s = "";
  s.reserve(n);
  for (int i = 0; i < n; i++) s += c;
  return s;
}

void blinkLED(int times, int duration_ms) {
  for (int i = 0; i < times; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(duration_ms);
    digitalWrite(LED_PIN, LOW);
    if (i < times - 1) delay(duration_ms);
  }
}

// Camera flash helpers (use FLASH_LED_PIN)

void flashOnce(int duration_ms = 100) {
  digitalWrite(FLASH_LED_PIN, HIGH);
  delay(duration_ms);
  digitalWrite(FLASH_LED_PIN, LOW);
}

void flashFlash(int times, int duration_ms = 120, int gap_ms = 80) {
  for (int i = 0; i < times; i++) {
    digitalWrite(FLASH_LED_PIN, HIGH);
    delay(duration_ms);
    digitalWrite(FLASH_LED_PIN, LOW);
    if (i < times - 1) delay(gap_ms);
  }
}

void printStats() {
  Serial.println();
  Serial.println(repeatChar('=', 70));
  Serial.println("SYSTEM STATISTICS");
  Serial.println(repeatChar('=', 70));
  Serial.printf("Motion Events: %d\n", total_motion_events);
  Serial.printf("TFLite Checks: %d\n", tflite_checks);
  Serial.printf("TFLite Detections: %d\n", tflite_detections);
  if (tflite_checks > 0) {
    Serial.printf("TFLite Detection Rate: %.1f%%\n", 
                  (tflite_detections * 100.0) / tflite_checks);
  }
  Serial.printf("Server Requests: %d\n", server_requests);
  Serial.printf("Confirmed Detections: %d\n", confirmed_detections);
  Serial.printf("False Alarms: %d\n", false_alarms);
  Serial.printf("Connection Failures: %d\n", connection_failures);
  Serial.printf("Timeout Errors: %d\n", timeout_errors);
  if (server_requests > 0) {
    Serial.printf("Server Success Rate: %.1f%%\n", 
                  ((server_requests - connection_failures) * 100.0) / server_requests);
  }
  Serial.printf("WiFi RSSI: %d dBm\n", WiFi.RSSI());
  Serial.printf("Free Heap: %d bytes\n", ESP.getFreeHeap());
  Serial.println(repeatChar('=', 70));
  Serial.println();
}

// ==================== CAMERA CONFIGURATION ====================

bool initCamera() {
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXEL_FORMAT;
  config.frame_size   = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count     = 1;

  Serial.println("[CAMERA] Initializing (VGA JPEG - UNCHANGED)...");
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAMERA] Init failed: 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (!s) {
    Serial.println("[CAMERA] ✗ Failed to get sensor");
    return false;
  }

  // Apply sensor optimizations (UNCHANGED)
  s->set_brightness(s, 1);
  s->set_contrast(s, 1);
  s->set_saturation(s, 0);
  s->set_whitebal(s, 1);
  s->set_awb_gain(s, 1);
  s->set_gain_ctrl(s, 1);
  s->set_exposure_ctrl(s, 1);
  s->set_aec2(s, 1);
  s->set_lenc(s, 1);
  s->set_wpc(s, 1);
  s->set_raw_gma(s, 1);
  s->set_hmirror(s, 0);
  s->set_vflip(s, 0);
  s->set_dcw(s, 0);

  // Warmup camera
  Serial.println("[CAMERA] Warming up...");
  for (int i = 0; i < 5; i++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      Serial.printf("[CAMERA] Warmup %d/5: %dx%d, %u bytes\n", 
                    i+1, fb->width, fb->height, fb->len);
      esp_camera_fb_return(fb);
      delay(200);
    }
  }

  Serial.println("[CAMERA] ✓ Initialized");
  return true;
}

// ==================== TFLITE MICRO SETUP ====================

bool initTFLite() {
  Serial.println("[TFLITE] Initializing TensorFlow Lite Micro...");

  // Determine model size from compiled-in person detection data
  size_t model_tflite_len = sizeof(g_person_detect_model_data);
  if (model_tflite_len == 0) {
    Serial.println("[TFLITE] ✗ No model data found!");
    Serial.println("[TFLITE] System will skip TFLite stage and go directly to server.");
    tflite_available = false;
    return false;
  }

  Serial.printf("[TFLITE] Model size: %d bytes (%.2f KB)\n",
                (int)model_tflite_len, model_tflite_len / 1024.0);

  if (model_tflite_len > 1024 * 1024) {
    Serial.println("[TFLITE] ✗ ERROR: Model exceeds 1MB limit!");
    tflite_available = false;
    return false;
  }

  // Load the model from g_person_detect_model_data (Espressif person detection)
  model = tflite::GetModel(g_person_detect_model_data);

#ifdef TFLITE_SCHEMA_VERSION
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[TFLITE] ✗ Model schema version %d not supported (expected %d)\n",
                  model->version(), TFLITE_SCHEMA_VERSION);
    tflite_available = false;
    return false;
  }
  Serial.println("[TFLITE] ✓ Model loaded (schema OK)");
#else
  Serial.printf("[TFLITE] Model version: %d (no compile-time schema to compare)\n",
                model->version());
  Serial.println("[TFLITE] ✓ Model loaded");
#endif

  // Ops resolver
  static tflite::MicroMutableOpResolver<10> micro_op_resolver;
  micro_op_resolver.AddConv2D();
  micro_op_resolver.AddDepthwiseConv2D();
  micro_op_resolver.AddFullyConnected();
  micro_op_resolver.AddSoftmax();
  micro_op_resolver.AddReshape();
  micro_op_resolver.AddAveragePool2D();
  micro_op_resolver.AddMaxPool2D();
  micro_op_resolver.AddQuantize();
  micro_op_resolver.AddDequantize();
  micro_op_resolver.AddRelu();

  // Allocate tensor_arena in PSRAM (external RAM)
  if (!tensor_arena) {
    size_t psram_total = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    size_t psram_free  = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    Serial.printf("[TFLITE] PSRAM total: %u bytes, free: %u bytes\n",
                  (unsigned)psram_total, (unsigned)psram_free);

    tensor_arena = (uint8_t*)heap_caps_malloc(
        kTensorArenaSize,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);

    if (!tensor_arena) {
      Serial.printf("[TFLITE] ✗ tensor_arena alloc failed (%d bytes)\n",
                    kTensorArenaSize);
      tflite_available = false;
      return false;
    }

    Serial.printf("[TFLITE] ✓ tensor_arena allocated in PSRAM (%d bytes)\n",
                  kTensorArenaSize);
  }

  // Build interpreter with PSRAM arena
  static tflite::MicroInterpreter static_interpreter(
      model, micro_op_resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("[TFLITE] ✗ AllocateTensors() failed");
    tflite_available = false;
    return false;
  }

  // Get tensors
  input  = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("[TFLITE] Input tensor info:");
  Serial.printf("  Dimensions: %d\n", input->dims->size);
  Serial.printf("  Shape: [%d, %d, %d, %d]\n",
                input->dims->data[0], input->dims->data[1],
                input->dims->data[2], input->dims->data[3]);
  Serial.printf("  Type: %d, Bytes: %d\n", input->type, input->bytes);

  Serial.println("[TFLITE] Output tensor info:");
  Serial.printf("  Dimensions: %d\n", output->dims->size);
  Serial.printf("  Type: %d\n", output->type);

  Serial.printf("[TFLITE] ✓ Initialized (Arena: %d KB)\n", kTensorArenaSize / 1024);
  Serial.printf("[TFLITE] Expected input: %dx%dx%d\n",
                TFLITE_INPUT_WIDTH, TFLITE_INPUT_HEIGHT, TFLITE_INPUT_CHANNELS);
  Serial.printf("[TFLITE] Confidence threshold: %.2f\n", TFLITE_CONFIDENCE_THRESHOLD);

  tflite_available = true;
  return true;
}

// ==================== IMAGE PREPROCESSING FOR TFLITE ====================

bool preprocessImageForTFLite(camera_fb_t* fb, int8_t* input_buffer) {
  if (!fb || !input_buffer) return false;

  // Original dimensions
  int orig_width = fb->width;
  int orig_height = fb->height;

  // Calculate RGB buffer size
  size_t rgb_len = orig_width * orig_height * 3;
  uint8_t* rgb_buf = (uint8_t*)malloc(rgb_len);
  
  if (!rgb_buf) {
    Serial.println("[TFLITE] ✗ Failed to allocate RGB buffer");
    return false;
  }

  // Decode JPEG to RGB888
  bool success = fmt2rgb888(fb->buf, fb->len, fb->format, rgb_buf);
  
  if (!success) {
    Serial.println("[TFLITE] ✗ JPEG decode failed");
    free(rgb_buf);
    return false;
  }

  // Simple nearest-neighbor downsampling + grayscale conversion
  float x_ratio = (float)orig_width / TFLITE_INPUT_WIDTH;
  float y_ratio = (float)orig_height / TFLITE_INPUT_HEIGHT;

  for (int y = 0; y < TFLITE_INPUT_HEIGHT; y++) {
    for (int x = 0; x < TFLITE_INPUT_WIDTH; x++) {
      int src_x = (int)(x * x_ratio);
      int src_y = (int)(y * y_ratio);
      if (src_x >= orig_width) src_x = orig_width - 1;
      if (src_y >= orig_height) src_y = orig_height - 1;

      int src_idx = (src_y * orig_width + src_x) * 3;

      uint8_t r = rgb_buf[src_idx + 0];
      uint8_t g = rgb_buf[src_idx + 1];
      uint8_t b = rgb_buf[src_idx + 2];

      // Standard luminance approximation: Y = 0.299R + 0.587G + 0.114B
      uint8_t gray = (uint8_t)((r * 77 + g * 150 + b * 29) >> 8);

      int dst_idx = (y * TFLITE_INPUT_WIDTH + x);
      // Center to [-128,127] for int8 models
      input_buffer[dst_idx] = (int8_t)(gray - 128);
    }
  }

  free(rgb_buf);
  return true;
}

// ==================== TFLITE INFERENCE ====================

bool runTFLiteInference(camera_fb_t* fb, bool* human_detected, float* confidence) {
  if (!fb || !human_detected || !confidence) {
    Serial.println("[TFLITE] ✗ Invalid parameters");
    return false;
  }

  // Check if TFLite is available
  if (!tflite_available) {
    Serial.println("[TFLITE] ✗ TFLite not available (no model loaded)");
    return false;
  }

  *human_detected = false;
  *confidence = 0.0f;

  Serial.println();
  Serial.println(repeatChar('-', 60));
  Serial.println("[TFLITE] RUNNING ON-DEVICE INFERENCE");
  Serial.println(repeatChar('-', 60));

  unsigned long start_time = millis();

  // Preprocess image
  Serial.println("[TFLITE] Preprocessing image...");
  unsigned long preprocess_start = millis();
  
  bool preprocess_ok = preprocessImageForTFLite(fb, input->data.int8);
  
  unsigned long preprocess_time = millis() - preprocess_start;
  
  if (!preprocess_ok) {
    Serial.println("[TFLITE] ✗ Preprocessing failed");
    return false;
  }
  Serial.printf("[TFLITE] Preprocessing: %lu ms\n", preprocess_time);

  // Run inference
  Serial.println("[TFLITE] Running inference...");
  unsigned long inference_start = millis();
  
  TfLiteStatus invoke_status = interpreter->Invoke();
  
  unsigned long inference_time = millis() - inference_start;
  
  if (invoke_status != kTfLiteOk) {
    Serial.println("[TFLITE] ✗ Invoke failed");
    return false;
  }

  // Get output
  // Espressif person detection model outputs 2 classes: [no_person, person]
  float person_score = 0.0f;
  float no_person_score = 0.0f;
  
  if (output->type == kTfLiteFloat32) {
    // Float output
    no_person_score = output->data.f[0];
    person_score = output->data.f[1];
  } else if (output->type == kTfLiteInt8) {
    // Quantized output - dequantize
    int8_t no_person_val = output->data.int8[0];
    int8_t person_val = output->data.int8[1];
    no_person_score = (no_person_val - output->params.zero_point) * output->params.scale;
    person_score = (person_val - output->params.zero_point) * output->params.scale;
  } else if (output->type == kTfLiteUInt8) {
    // Uint8 output - dequantize
    uint8_t no_person_val = output->data.uint8[0];
    uint8_t person_val = output->data.uint8[1];
    no_person_score = (no_person_val - output->params.zero_point) * output->params.scale;
    person_score = (person_val - output->params.zero_point) * output->params.scale;
  }

  *confidence = person_score;
  *human_detected = (person_score >= TFLITE_CONFIDENCE_THRESHOLD);

  unsigned long total_time = millis() - start_time;

  Serial.printf("[TFLITE] Inference: %lu ms\n", inference_time);
  Serial.printf("[TFLITE] Total: %lu ms\n", total_time);
  Serial.printf("[TFLITE] Result: Human=%s, Confidence=%.3f\n",
                *human_detected ? "YES" : "NO", *confidence);
  Serial.println(repeatChar('-', 60));
  Serial.println();

  return true;
}

// ==================== MOTION DETECTION ====================

bool extractLuminance(camera_fb_t* fb, uint8_t* luminance_buffer) {
  if (!fb || !luminance_buffer) return false;

  int block_idx = 0;
  
  for (int y = 0; y < 480; y += MOTION_BLOCK_SIZE) {
    for (int x = 0; x < 640; x += MOTION_BLOCK_SIZE) {
      int sample_pos = (y * 640 + x) * fb->len / (640 * 480);
      if (sample_pos >= fb->len) sample_pos = fb->len - 1;
      luminance_buffer[block_idx++] = fb->buf[sample_pos];
    }
  }

  return true;
}

bool initMotionDetection() {
  motion_blocks_x = 640 / MOTION_BLOCK_SIZE;
  motion_blocks_y = 480 / MOTION_BLOCK_SIZE;
  total_motion_blocks = motion_blocks_x * motion_blocks_y;

  prev_luminance = (uint8_t*)malloc(total_motion_blocks);
  curr_luminance = (uint8_t*)malloc(total_motion_blocks);

  if (!prev_luminance || !curr_luminance) {
    Serial.println("[MOTION] ✗ Failed to allocate luminance buffers");
    return false;
  }

  memset(prev_luminance, 0, total_motion_blocks);
  memset(curr_luminance, 0, total_motion_blocks);

  motion_initialized = true;
  Serial.printf("[MOTION] ✓ Initialized (%dx%d blocks, total=%d)\n", 
                motion_blocks_x, motion_blocks_y, total_motion_blocks);
  return true;
}

bool detectMotion() {
  if (!motion_initialized) return false;

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[MOTION] ✗ Failed to capture frame");
    return false;
  }

  bool ok = extractLuminance(fb, curr_luminance);
  esp_camera_fb_return(fb);

  if (!ok) {
    Serial.println("[MOTION] ✗ Luminance extraction failed");
    return false;
  }

  int changed_blocks = 0;

  for (int i = 0; i < total_motion_blocks; i++) {
    int diff = abs((int)curr_luminance[i] - (int)prev_luminance[i]);
    if (diff > MOTION_BLOCK_DIFF_THRESHOLD) {
      changed_blocks++;
    }
  }

  memcpy(prev_luminance, curr_luminance, total_motion_blocks);

  float changed_ratio = (changed_blocks * 100.0) / total_motion_blocks;

  Serial.printf("[MOTION] Blocks changed: %d/%d (%.1f%%)\n",
                changed_blocks, total_motion_blocks, changed_ratio);

  return (changed_blocks >= MOTION_BLOCKS_THRESHOLD);
}

// ==================== WIFI & SERVER HELPERS ====================

bool initWiFi() {
  Serial.println();
  Serial.println("[WIFI] Connecting...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (millis() - start > 20000) {
      Serial.println();
      Serial.println("[WIFI] ✗ Connection timeout");
      return false;
    }
  }

  Serial.println();
  Serial.println("[WIFI] ✓ Connected");
  Serial.print("[WIFI] IP: ");
  Serial.println(WiFi.localIP());
  Serial.printf("[WIFI] RSSI: %d dBm\n", WiFi.RSSI());
  return true;
}

bool checkWiFiConnection() {
  if (WiFi.status() == WL_CONNECTED) return true;

  Serial.println("[WIFI] ✗ Disconnected - attempting reconnect...");
  WiFi.disconnect();
  delay(500);
  return initWiFi();
}

bool testServerConnection() {
  Serial.println("\n[SERVER] Testing connection...");

  HTTPClient http;
  WiFiClient client;

  String test_url = "http://" + String(INFERENCE_SERVER_IP) + ":" + 
                    String(INFERENCE_SERVER_PORT) + "/health";

  if (!http.begin(client, test_url)) {
    Serial.println("[SERVER] ✗ Failed to begin connection");
    return false;
  }

  http.setTimeout(5000);
  int httpCode = http.GET();

  if (httpCode == 200) {
    Serial.println("[SERVER] ✓ Server is reachable");
    http.end();
    return true;
  }

  Serial.println("[SERVER] ✗ Server not responding");
  http.end();
  return false;
}

bool sendFrameToServer(camera_fb_t* fb, bool* human_detected, float* confidence) {
  if (!fb || !human_detected || !confidence) {
    Serial.println("[SERVER] ✗ Invalid parameters");
    return false;
  }

  *human_detected = false;
  *confidence = 0.0f;

  Serial.println();
  Serial.println(repeatChar('-', 60));
  Serial.println("[SERVER] UPLOAD STARTING");
  Serial.println(repeatChar('-', 60));
  Serial.printf("[SERVER] Frame: %u bytes (%dx%d)\n", fb->len, fb->width, fb->height);

  if (!checkWiFiConnection()) {
    Serial.println("[SERVER] ✗ WiFi not connected");
    connection_failures++;
    return false;
  }

  WiFiClient client;
  HTTPClient http;
  
  client.setTimeout(UPLOAD_TIMEOUT_MS / 1000);
  client.setNoDelay(true);
  
  if (!http.begin(client, inference_url)) {
    Serial.println("[SERVER] ✗ http.begin() failed");
    connection_failures++;
    return false;
  }

  http.setTimeout(UPLOAD_TIMEOUT_MS);
  http.setConnectTimeout(UPLOAD_TIMEOUT_MS);
  http.setReuse(false);
  
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Id", "esp32-cam-01");
  http.addHeader("Connection", "close");

  unsigned long upload_start = millis();
  int httpCode = http.POST((uint8_t*)fb->buf, fb->len);
  unsigned long upload_time = millis() - upload_start;
  
  Serial.printf("[SERVER] Response: code=%d, time=%lu ms\n", httpCode, upload_time);

  bool success = false;

  if (httpCode <= 0) {
    String error = http.errorToString(httpCode);
    Serial.printf("[SERVER] ✗ Error: %s\n", error.c_str());
    if (error.indexOf("timeout") >= 0) {
      timeout_errors++;
    } else {
      connection_failures++;
    }
  } else if (httpCode != 200) {
    Serial.printf("[SERVER] ✗ HTTP %d\n", httpCode);
    connection_failures++;
  } else {
    String payload = http.getString();
    Serial.printf("[SERVER] ✓ Response: %s\n", payload.c_str());

    StaticJsonDocument<512> doc;
    DeserializationError err = deserializeJson(doc, payload);

    if (!err) {
      *human_detected = doc["human"] | false;
      *confidence = doc["confidence"] | 0.0f;
      Serial.printf("[SERVER] ✓ Human=%s, Confidence=%.3f\n",
                    *human_detected ? "YES" : "NO", *confidence);
      success = true;
    } else {
      Serial.printf("[SERVER] ✗ JSON parse error: %s\n", err.c_str());
      connection_failures++;
    }
  }

  http.end();
  Serial.println(repeatChar('-', 60));
  Serial.println();

  return success;
}

// ==================== SETUP ====================

void setup() {
  Serial.begin(115200);
  delay(100);

  Serial.println();
  Serial.println(repeatChar('=', 70));
  Serial.println("ESP32-CAM Human Detection v6.1 - WITH TFLITE PERSON DETECTION");
  Serial.println(repeatChar('=', 70));

  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  pinMode(LED_PIN, OUTPUT);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  digitalWrite(FLASH_LED_PIN, LOW);
  blinkLED(2, 200);

  // Initialize Camera (UNCHANGED - Critical for YOLO)
  if (!initCamera()) {
    Serial.println("[CAMERA] ✗ FATAL: Init failed!");
    while (1) {
      blinkLED(5, 100);
      delay(1000);
    }
  }

  // Initialize Motion Detection
  if (!initMotionDetection()) {
    Serial.println("[MOTION] ✗ FATAL: Motion detection init failed!");
    while (1) {
      blinkLED(4, 100);
      delay(1000);
    }
  }

  // Initialize TFLite Micro (Optional - system works without it)
  bool tflite_init_success = initTFLite();
  if (!tflite_init_success) {
    Serial.println("[TFLITE] ✗ TFLite init failed or no model");
    Serial.println("[TFLITE] System will work in 2-stage mode:");
    Serial.println("[TFLITE]   Stage 1: Motion Detection");
    Serial.println("[TFLITE]   Stage 2: Server Verification (skipping TFLite)");
    Serial.println();
  }

  // Initialize WiFi
  if (!initWiFi()) {
    Serial.println("[WIFI] ✗ FATAL: Cannot continue without WiFi");
    while (1) {
      blinkLED(3, 200);
      delay(2000);
    }
  }

  inference_url = "http://" + String(INFERENCE_SERVER_IP) + ":" +
                  String(INFERENCE_SERVER_PORT) + String(INFERENCE_ENDPOINT);

  server_available = testServerConnection();
  if (!server_available) {
    Serial.println("\n[WARNING] Server not responding - uploads may fail");
  }

  Serial.println();
  Serial.println(repeatChar('=', 70));
  Serial.println("[SYSTEM] ✓ READY - DETECTION ACTIVE");
  Serial.println();
  Serial.println("Detection Pipeline:");
  Serial.println("  Stage 1: Motion Detection (Frame Differencing)");
  if (tflite_init_success && tflite_available) {
    Serial.println("  Stage 2: TFLite On-Device Human Detection");
    Serial.println("  Stage 3: YOLO Server Cross-Verification");
  } else {
    Serial.println("  Stage 2: YOLO Server Verification (TFLite disabled)");
  }
  Serial.println();
  Serial.println("Camera Settings (UNCHANGED - Critical for YOLO):");
  Serial.println("  Resolution: 640x480 JPEG");
  Serial.printf("  Quality: %d\n", JPEG_QUALITY);
  Serial.println(repeatChar('=', 70));
  Serial.println();

  blinkLED(3, 150);
}

// ==================== MAIN LOOP ====================

void loop() {
  unsigned long now = millis();

  if (!checkWiFiConnection()) {
    delay(1000);
    return;
  }

  switch (current_state) {

    case STATE_IDLE: {
      if (now - last_motion_check >= MOTION_CHECK_INTERVAL_MS) {
        last_motion_check = now;
        
        if (detectMotion()) {
          Serial.println();
          Serial.println(repeatChar('>', 60));
          Serial.println("[STAGE 1] MOTION DETECTED!");
          Serial.println(repeatChar('>', 60));
          
          total_motion_events++;
          motion_frame_count = 1;
          current_state = STATE_MOTION_DETECTED;
          state_change_time = now;
          
          digitalWrite(LED_PIN, HIGH);
          delay(50);
          digitalWrite(LED_PIN, LOW);
        }
      }
      delay(50);
      break;
    }

    case STATE_MOTION_DETECTED: {
      if (now - last_motion_check >= MOTION_CHECK_INTERVAL_MS) {
        last_motion_check = now;
        
        if (detectMotion()) {
          motion_frame_count++;
          Serial.printf("[MOTION] Frame %d/%d confirmed\n", 
                        motion_frame_count, MOTION_FRAMES_REQUIRED);
          state_change_time = now;
        }
      }

      if (motion_frame_count >= MOTION_FRAMES_REQUIRED) {
        Serial.println("[MOTION] ✓ Confirmed over multiple frames");
        Serial.println("[STATE] → Switching to TFLite verification...");
        current_state = STATE_TFLITE_CHECKING;
      } 
      else if ((now - state_change_time) > MOTION_WINDOW_MS) {
        Serial.println("[MOTION] ✗ Timeout (motion not sustained)");
        current_state = STATE_IDLE;
        motion_frame_count = 0;
      }

      delay(50);
      break;
    }

    case STATE_TFLITE_CHECKING: {
      Serial.println();
      Serial.println(repeatChar('*', 60));
      Serial.println("[STAGE 2] TFLITE ON-DEVICE VERIFICATION");
      Serial.println(repeatChar('*', 60));

      // If TFLite is not available, skip directly to server
      if (!tflite_available) {
        Serial.println("[TFLITE] ✗ Not available - skipping to server verification");
        current_state = STATE_SERVER_CHECKING;
        break;
      }

      digitalWrite(LED_PIN, HIGH);

      // Flash camera once before snapshot
      flashOnce(80);

      camera_fb_t* fb = esp_camera_fb_get();

      if (!fb) {
        Serial.println("[CAMERA] ✗ Failed to capture frame");
        digitalWrite(LED_PIN, LOW);
        current_state = STATE_IDLE;
        break;
      }

      bool human_detected = false;
      float confidence = 0.0f;
      tflite_checks++;

      bool tflite_ok = runTFLiteInference(fb, &human_detected, &confidence);

      if (!tflite_ok) {
        Serial.println("[TFLITE] ✗ Inference failed - skipping to server");
        esp_camera_fb_return(fb);
        digitalWrite(LED_PIN, LOW);
        current_state = STATE_SERVER_CHECKING;
        break;
      }

      if (human_detected) {
        Serial.println();
        Serial.println("[TFLITE] ✓ HUMAN DETECTED - Proceeding to server verification");
        Serial.println();
        tflite_detections++;
        
        // We release this frame; server stage will capture its own fresh frame.
        esp_camera_fb_return(fb);
        digitalWrite(LED_PIN, LOW);
        current_state = STATE_SERVER_CHECKING;
      } else {
        Serial.println();
        Serial.println("[TFLITE] ✗ No human detected");
        Serial.println();
        
        esp_camera_fb_return(fb);
        digitalWrite(LED_PIN, LOW);
        false_alarms++;

        // Start 30s cooldown even though we didn't hit the server
        last_server_check = now;
        last_server_status_log = now;
        current_state = STATE_SERVER_COOLDOWN;
      }

      motion_frame_count = 0;
      break;
    }

    case STATE_SERVER_CHECKING: {
      Serial.println();
      Serial.println(repeatChar('*', 60));
      Serial.println("[STAGE 3] YOLO SERVER CROSS-VERIFICATION");
      Serial.println(repeatChar('*', 60));

      // Check cooldown
      unsigned long time_since_last_check = now - last_server_check;
      if (time_since_last_check < SERVER_CHECK_COOLDOWN_MS) {
        unsigned long remaining = (SERVER_CHECK_COOLDOWN_MS - time_since_last_check) / 1000;
        Serial.println();
        Serial.println(repeatChar('!', 60));
        Serial.printf("[COOLDOWN] Must wait %lu more seconds\n", remaining);
        Serial.println(repeatChar('!', 60));
        Serial.println();
        last_server_status_log = now;
        current_state = STATE_SERVER_COOLDOWN;
        break;
      }

      // Flash camera once before server snapshot
      flashOnce(80);

      camera_fb_t* fb = esp_camera_fb_get();
      if (!fb) {
        Serial.println("[CAMERA] ✗ Failed to capture frame for server");
        current_state = STATE_IDLE;
        break;
      }

      bool human_detected = false;
      float confidence = 0.0f;
      server_requests++;

      bool server_ok = sendFrameToServer(fb, &human_detected, &confidence);
      esp_camera_fb_return(fb);

      last_server_check = now;

      if (!server_ok) {
        Serial.println("[SERVER] ✗ Verification failed");
        last_server_status_log = now;
        current_state = STATE_SERVER_COOLDOWN;
        break;
      }

      if (human_detected && confidence >= SERVER_CONFIDENCE_THRESHOLD) {
        Serial.println();
        Serial.println(repeatChar('#', 60));
        Serial.println("[ALERT] INTRUDER CONFIRMED BY SERVER!");
        Serial.printf("[ALERT] Confidence: %.3f\n", confidence);
        Serial.println(repeatChar('#', 60));
        Serial.println();

        confirmed_detections++;
        last_alert_time = now;
        last_alert_status_log = now;

        // Flash camera multiple times on confirmed intruder
        flashFlash(5, 120, 80);

        current_state = STATE_ALERT_COOLDOWN;

        // Also blink status LED if you like
        blinkLED(5, 150);
      } else {
        Serial.println();
        Serial.println("[SERVER] No human detected or low confidence");
        Serial.println();
        false_alarms++;
        last_server_status_log = now;
        current_state = STATE_SERVER_COOLDOWN;
      }

      break;
    }

    case STATE_ALERT_COOLDOWN: {
      unsigned long elapsed = now - last_alert_time;

      if (elapsed > ALERT_COOLDOWN_MS) {
        Serial.println("[ALERT] Cooldown finished - system re-armed");
        current_state = STATE_IDLE;
      } else {
        // Log every minute how much time is left
        if (now - last_alert_status_log >= 60000UL) {
          last_alert_status_log = now;
          unsigned long remaining_ms = (elapsed >= ALERT_COOLDOWN_MS) ? 0 : (ALERT_COOLDOWN_MS - elapsed);
          unsigned long remaining_min = remaining_ms / 60000UL;
          Serial.println();
          Serial.println(repeatChar('~', 60));
          Serial.printf("[ALERT] Cooldown in progress - %lu min remaining\n", remaining_min);
          Serial.println(repeatChar('~', 60));
          Serial.println();
        }
      }
      delay(200);
      break;
    }

    case STATE_SERVER_COOLDOWN: {
      unsigned long elapsed = now - last_server_check;

      if (elapsed > SERVER_CHECK_COOLDOWN_MS) {
        Serial.println("[COOLDOWN] Server cooldown complete → IDLE");
        current_state = STATE_IDLE;
      } else {
        // Log every 5 seconds how much time is left
        if (now - last_server_status_log >= 5000UL) {
          last_server_status_log = now;
          unsigned long remaining_ms = (elapsed >= SERVER_CHECK_COOLDOWN_MS) ? 0 : (SERVER_CHECK_COOLDOWN_MS - elapsed);
          unsigned long remaining_sec = remaining_ms / 1000UL;
          Serial.println();
          Serial.println(repeatChar('!', 60));
          Serial.printf("[COOLDOWN] Server cooldown - %lu s remaining\n", remaining_sec);
          Serial.println(repeatChar('!', 60));
          Serial.println();
        }
      }
      delay(200);
      break;
    }

    default:
      current_state = STATE_IDLE;
      break;
  }

  if (now % 60000 < 100) { // Print stats roughly every minute
    printStats();
  }
}
