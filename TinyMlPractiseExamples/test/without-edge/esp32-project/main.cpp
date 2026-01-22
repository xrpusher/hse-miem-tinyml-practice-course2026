#include <Arduino.h>
#include "esp_camera.h"

#include "model_data.h"

// TFLite Micro
#include "TensorFlowLite.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

// ======= МЕТКИ (порядок как в artifacts/labels.txt) =======
static const char* kLabels[] = {"bottle", "mug", "unknown"};
static constexpr int kNumLabels = sizeof(kLabels) / sizeof(kLabels[0]);

// AI Thinker pins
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

static bool init_camera_gray_qvga() {
    camera_config_t c;
    c.ledc_channel = LEDC_CHANNEL_0;
    c.ledc_timer   = LEDC_TIMER_0;
    c.pin_d0       = Y2_GPIO_NUM;
    c.pin_d1       = Y3_GPIO_NUM;
    c.pin_d2       = Y4_GPIO_NUM;
    c.pin_d3       = Y5_GPIO_NUM;
    c.pin_d4       = Y6_GPIO_NUM;
    c.pin_d5       = Y7_GPIO_NUM;
    c.pin_d6       = Y8_GPIO_NUM;
    c.pin_d7       = Y9_GPIO_NUM;
    c.pin_xclk     = XCLK_GPIO_NUM;
    c.pin_pclk     = PCLK_GPIO_NUM;
    c.pin_vsync    = VSYNC_GPIO_NUM;
    c.pin_href     = HREF_GPIO_NUM;
    c.pin_sscb_sda = SIOD_GPIO_NUM;
    c.pin_sscb_scl = SIOC_GPIO_NUM;
    c.pin_pwdn     = PWDN_GPIO_NUM;
    c.pin_reset    = RESET_GPIO_NUM;
    c.xclk_freq_hz = 20000000;

    // Берём сразу GRAYSCALE 320x240
    c.pixel_format = PIXFORMAT_GRAYSCALE;
    c.frame_size   = FRAMESIZE_QVGA; // 320x240
    c.fb_count     = 1;
    c.fb_location  = CAMERA_FB_IN_PSRAM;
    c.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

    esp_err_t err = esp_camera_init(&c);
    if (err != ESP_OK) {
        Serial.printf("esp_camera_init failed: 0x%x\n", err);
        return false;
    }
    return true;
}

// center-crop (240x240 из 320x240) и resize до 96x96 (nearest)
static void crop_resize_96(const uint8_t* src, int src_w, int src_h, uint8_t* dst) {
    int crop = (src_w < src_h) ? src_w : src_h;  // 240
    int x0 = (src_w - crop) / 2;                 // 40
    int y0 = (src_h - crop) / 2;                 // 0

    for (int y = 0; y < 96; y++) {
        int sy = y0 + (y * crop) / 96;
        for (int x = 0; x < 96; x++) {
            int sx = x0 + (x * crop) / 96;
            dst[y * 96 + x] = src[sy * src_w + sx];
        }
    }
}

static uint8_t g_img96[96 * 96];

// Tensor arena (если AllocateTensors упадёт — увеличь)
static constexpr int kArena = 600 * 1024;
static uint8_t* g_arena = nullptr;

static const tflite::Model* g_model_ptr = nullptr;
static tflite::MicroInterpreter* g_interp = nullptr;
static TfLiteTensor* g_in = nullptr;

static float deq_i8(int8_t q, float scale, int zero) {
    return (float)(q - zero) * scale;
}

void setup() {
    Serial.begin(115200);
    delay(300);

    Serial.println();
    Serial.println("ESP32-CAM TFLite Micro infer");

    if (!init_camera_gray_qvga()) {
        Serial.println("Camera init failed");
        while (true) delay(1000);
    }

    g_arena = (uint8_t*)ps_malloc(kArena);
    if (!g_arena) g_arena = (uint8_t*)malloc(kArena);
    if (!g_arena) {
        Serial.println("Arena alloc failed");
        while (true) delay(1000);
    }

    g_model_ptr = tflite::GetModel(g_model);
    if (g_model_ptr->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Schema mismatch");
        while (true) delay(1000);
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interp(g_model_ptr, resolver, g_arena, kArena);
    g_interp = &static_interp;

    if (g_interp->AllocateTensors() != kTfLiteOk) {
        Serial.println("AllocateTensors failed (increase kArena)");
        while (true) delay(1000);
    }

    g_in = g_interp->input(0);

    Serial.print("Input type: "); Serial.println(g_in->type);
    Serial.print("Input scale: "); Serial.println(g_in->params.scale, 8);
    Serial.print("Input zero: "); Serial.println(g_in->params.zero_point);

    Serial.println("Start...");
}

void loop() {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("fb_get failed");
        delay(200);
        return;
    }

    if (fb->format != PIXFORMAT_GRAYSCALE || fb->width != 320 || fb->height != 240) {
        Serial.println("Unexpected frame");
        esp_camera_fb_return(fb);
        delay(200);
        return;
    }

    crop_resize_96(fb->buf, fb->width, fb->height, g_img96);
    esp_camera_fb_return(fb);

    // quantize: мы обучали на float32 0..1, значит тут делаем gray/255.0
    float in_scale = g_in->params.scale;
    int in_zero = g_in->params.zero_point;

    int8_t* in = g_in->data.int8;
    for (int i = 0; i < 96 * 96; i++) {
        float v = (float)g_img96[i] / 255.0f;
        int q = (int)lrintf(v / in_scale) + in_zero;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        in[i] = (int8_t)q;
    }

    uint32_t t0 = millis();
    if (g_interp->Invoke() != kTfLiteOk) {
        Serial.println("Invoke failed");
        delay(300);
        return;
    }
    uint32_t t1 = millis();

    TfLiteTensor* out = g_interp->output(0);
    float out_scale = out->params.scale;
    int out_zero = out->params.zero_point;

    int best_i = 0;
    float best_p = -1e9f;

    Serial.print("Infer ms: "); Serial.println(t1 - t0);

    for (int i = 0; i < kNumLabels; i++) {
        float p = deq_i8(out->data.int8[i], out_scale, out_zero);
        Serial.print("  "); Serial.print(kLabels[i]); Serial.print(": ");
        Serial.println(p, 4);
        if (p > best_p) { best_p = p; best_i = i; }
    }

    Serial.print("BEST: "); Serial.print(kLabels[best_i]);
    Serial.print(" "); Serial.println(best_p, 4);

    delay(500);
}