#include <Arduino.h>

/*
  Edge Impulse: заголовок с моей моделью и функцией run_classifier()
  (у нас он называется xrpusher-project-1_inferencing.h)
*/
#include <xrpusher-project-1_inferencing.h>

/*
  Функции обработки изображений от Edge Impulse (crop/resize для RGB888)
*/
#include "edge-impulse-sdk/dsp/image/image.hpp"

/*
  Драйвер камеры ESP32 (esp32-camera)
*/
#include "esp_camera.h"

/*
  ВНИМАНИЕ:
  В Edge Impulse ставили Color depth = Grayscale.
  Значит модель ожидает на вход массив яркостей (W*H), а не упакованный RGB.
  Поэтому в этом коде:
    - мы всё равно декодируем JPEG -> RGB888 (так удобнее)
    - затем crop+resize до размеров модели (RGB)
    - затем конвертируем RGB -> GRAYSCALE в snapshot_buf
    - и в ei_camera_get_data отдаём по 1 байту яркости на пиксель
*/

// Выбираем модель камеры (для ESP32-CAM OV2640 обычно AI_THINKER)
//#define CAMERA_MODEL_ESP_EYE   // Has PSRAM
#define CAMERA_MODEL_AI_THINKER // Has PSRAM

#if defined(CAMERA_MODEL_ESP_EYE)
/* Распиновка ESP-EYE (не ваш случай) */
#define PWDN_GPIO_NUM    -1
#define RESET_GPIO_NUM   -1
#define XCLK_GPIO_NUM     4
#define SIOD_GPIO_NUM    18
#define SIOC_GPIO_NUM    23
#define Y9_GPIO_NUM      36
#define Y8_GPIO_NUM      37
#define Y7_GPIO_NUM      38
#define Y6_GPIO_NUM      39
#define Y5_GPIO_NUM      35
#define Y4_GPIO_NUM      14
#define Y3_GPIO_NUM      13
#define Y2_GPIO_NUM      34
#define VSYNC_GPIO_NUM    5
#define HREF_GPIO_NUM    27
#define PCLK_GPIO_NUM    25

#elif defined(CAMERA_MODEL_AI_THINKER)
/* Распиновка AI Thinker ESP32-CAM (OV2640) */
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
#else
#error "Camera model not selected"
#endif

/* Размер “сырого” кадра после декодирования (QVGA) */
#define EI_CAMERA_RAW_FRAME_BUFFER_COLS   320
#define EI_CAMERA_RAW_FRAME_BUFFER_ROWS   240

/* -------------------- Глобальные переменные -------------------- */

// Печатать ли дополнительные отладочные данные для NN (обычно false)
static bool debug_nn = false;

// Инициализирована ли камера
static bool is_initialised = false;

// Итоговый буфер для модели: GRAYSCALE размером (W*H)
static uint8_t *snapshot_buf = nullptr;

// Большой RGB888 буфер для декодирования JPEG: 320*240*3
static uint8_t *rgb888_buf = nullptr;

// RGB888 буфер после crop+resize до входного размера модели: W*H*3
static uint8_t *rgb_resized_buf = nullptr;

/*
  Конфигурация камеры:
  - PIXFORMAT_JPEG: камера отдаёт JPEG, это экономит RAM/PSRAM на framebuffer
  - FRAMESIZE_QVGA: 320x240 (стабильный баланс качества/скорости)
  - fb_location = PSRAM: framebuffer хранить в PSRAM
*/
static camera_config_t camera_config = {
    .pin_pwdn = PWDN_GPIO_NUM,
    .pin_reset = RESET_GPIO_NUM,
    .pin_xclk = XCLK_GPIO_NUM,
    .pin_sscb_sda = SIOD_GPIO_NUM,
    .pin_sscb_scl = SIOC_GPIO_NUM,

    .pin_d7 = Y9_GPIO_NUM,
    .pin_d6 = Y8_GPIO_NUM,
    .pin_d5 = Y7_GPIO_NUM,
    .pin_d4 = Y6_GPIO_NUM,
    .pin_d3 = Y5_GPIO_NUM,
    .pin_d2 = Y4_GPIO_NUM,
    .pin_d1 = Y3_GPIO_NUM,
    .pin_d0 = Y2_GPIO_NUM,
    .pin_vsync = VSYNC_GPIO_NUM,
    .pin_href = HREF_GPIO_NUM,
    .pin_pclk = PCLK_GPIO_NUM,

    // Тактирование камеры (OV2640 обычно ок на 20MHz)
    .xclk_freq_hz = 20000000,
    .ledc_timer = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,

    .pixel_format = PIXFORMAT_JPEG,
    .frame_size = FRAMESIZE_QVGA,

    // JPEG quality: меньше число => выше качество (но больше размер/время)
    .jpeg_quality = 12,

    // Кол-во буферов кадра (1 достаточно)
    .fb_count = 1,
    .fb_location = CAMERA_FB_IN_PSRAM,
    .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
};

/* -------------------- Прототипы функций -------------------- */
bool ei_camera_init(void);
void ei_camera_deinit(void);
bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_gray_buf);
static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr);

/* -------------------- Arduino setup -------------------- */
void setup() {
    Serial.begin(115200);
    delay(200);

    Serial.println("Edge Impulse Inferencing Demo (Grayscale)");

    // Инициализируем камеру
    if (!ei_camera_init()) {
        ei_printf("Failed to initialize Camera!\r\n");
        while (1) delay(1000);
    }
    ei_printf("Camera initialized\r\n");

    // 1) Большой RGB888 буфер под декодирование JPEG (320x240x3)
    rgb888_buf = (uint8_t*)ps_malloc(EI_CAMERA_RAW_FRAME_BUFFER_COLS * EI_CAMERA_RAW_FRAME_BUFFER_ROWS * 3);
    if (!rgb888_buf) rgb888_buf = (uint8_t*)malloc(EI_CAMERA_RAW_FRAME_BUFFER_COLS * EI_CAMERA_RAW_FRAME_BUFFER_ROWS * 3);
    if (!rgb888_buf) {
        ei_printf("ERR: Failed to allocate rgb888_buf!\n");
        while (1) delay(1000);
    }

    // 2) RGB буфер после crop+resize до входа модели (W*H*3)
    rgb_resized_buf = (uint8_t*)ps_malloc(EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT * 3);
    if (!rgb_resized_buf) rgb_resized_buf = (uint8_t*)malloc(EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT * 3);
    if (!rgb_resized_buf) {
        ei_printf("ERR: Failed to allocate rgb_resized_buf!\n");
        while (1) delay(1000);
    }

    // 3) Итоговый GRAYSCALE буфер для модели (W*H)
    snapshot_buf = (uint8_t*)ps_malloc(EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT);
    if (!snapshot_buf) snapshot_buf = (uint8_t*)malloc(EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT);
    if (!snapshot_buf) {
        ei_printf("ERR: Failed to allocate snapshot_buf (grayscale)!\n");
        while (1) delay(1000);
    }

    ei_printf("Model input: %lux%lu (grayscale)\n",
              (unsigned long)EI_CLASSIFIER_INPUT_WIDTH,
              (unsigned long)EI_CLASSIFIER_INPUT_HEIGHT);

    ei_printf("\nStarting continuous inference in 2 seconds...\n");
    ei_sleep(2000);
}

/* -------------------- Arduino loop -------------------- */
void loop() {
    // Небольшая пауза (и возможность прерывать через EI)
    if (ei_sleep(5) != EI_IMPULSE_OK) {
        return;
    }

    // Снимаем и готовим grayscale-кадр под размеры входа модели
    if (!ei_camera_capture((uint32_t)EI_CLASSIFIER_INPUT_WIDTH,
                           (uint32_t)EI_CLASSIFIER_INPUT_HEIGHT,
                           snapshot_buf)) {
        ei_printf("Failed to capture/prepare image\r\n");
        return;
    }

    // Описываем “сигнал” для EI: модель будет читать данные через callback
    ei::signal_t signal;
    signal.total_length = (size_t)EI_CLASSIFIER_INPUT_WIDTH * (size_t)EI_CLASSIFIER_INPUT_HEIGHT;
    signal.get_data = &ei_camera_get_data;

    // Запуск классификатора
    ei_impulse_result_t result = { 0 };
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, debug_nn);
    if (err != EI_IMPULSE_OK) {
        ei_printf("ERR: Failed to run classifier (%d)\n", err);
        return;
    }

    // Печатаем тайминги
    ei_printf("Timing (ms): dsp=%d, classify=%d, anomaly=%d\n",
              result.timing.dsp,
              result.timing.classification,
              result.timing.anomaly);

    // Печатаем вероятности классов (image classification)
#if EI_CLASSIFIER_OBJECT_DETECTION == 1
    ei_printf("Object detection bounding boxes:\r\n");
    for (uint32_t i = 0; i < result.bounding_boxes_count; i++) {
        ei_impulse_result_bounding_box_t bb = result.bounding_boxes[i];
        if (bb.value == 0) continue;
        ei_printf("  %s (%.3f) [x:%u y:%u w:%u h:%u]\r\n",
                  bb.label, bb.value, bb.x, bb.y, bb.width, bb.height);
    }
#else
    ei_printf("Predictions:\r\n");
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("  %s: %.5f\r\n",
                  ei_classifier_inferencing_categories[i],
                  result.classification[i].value);
    }
#endif

#if EI_CLASSIFIER_HAS_ANOMALY
    ei_printf("Anomaly prediction: %.3f\r\n", result.anomaly);
#endif

    ei_printf("----\n");
}

/* -------------------- Camera init/deinit -------------------- */

bool ei_camera_init(void) {
    if (is_initialised) return true;

    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        Serial.printf("Camera init failed with error 0x%x\n", err);
        return false;
    }

    // Можно чуть подкрутить настройки сенсора при необходимости
    sensor_t *s = esp_camera_sensor_get();

    // Для некоторых сенсоров (не OV2640) нужны спец-настройки
    if (s->id.PID == OV3660_PID) {
        s->set_vflip(s, 1);
        s->set_brightness(s, 1);
        s->set_saturation(s, 0);
    }

    is_initialised = true;
    return true;
}

void ei_camera_deinit(void) {
    esp_err_t err = esp_camera_deinit();
    if (err != ESP_OK) {
        ei_printf("Camera deinit failed\n");
        return;
    }
    is_initialised = false;
}

/* -------------------- Capture + preprocess -------------------- */
/*
  Делает:
    1) берёт JPEG кадр с камеры (QVGA 320x240)
    2) декодирует JPEG -> RGB888 в rgb888_buf
    3) crop+resize до размеров входа модели -> rgb_resized_buf (RGB888)
    4) конвертирует RGB -> GRAYSCALE -> out_gray_buf (snapshot_buf)
*/
bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_gray_buf) {
    if (!is_initialised) {
        ei_printf("ERR: Camera is not initialized\r\n");
        return false;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ei_printf("Camera capture failed\n");
        return false;
    }

    // JPEG -> RGB888 (в большой буфер)
    bool converted = fmt2rgb888(fb->buf, fb->len, fb->format, rgb888_buf);
    esp_camera_fb_return(fb);

    if (!converted) {
        ei_printf("Conversion failed\n");
        return false;
    }

    // Crop+resize: 320x240 RGB -> (img_width x img_height) RGB
    ei::image::processing::crop_and_interpolate_rgb888(
        rgb888_buf,
        EI_CAMERA_RAW_FRAME_BUFFER_COLS,
        EI_CAMERA_RAW_FRAME_BUFFER_ROWS,
        rgb_resized_buf,
        img_width,
        img_height
    );

    // RGB -> GRAYSCALE
    const uint32_t total = img_width * img_height;
    for (uint32_t i = 0; i < total; i++) {
        uint8_t r = rgb_resized_buf[i * 3 + 0];
        uint8_t g = rgb_resized_buf[i * 3 + 1];
        uint8_t b = rgb_resized_buf[i * 3 + 2];

        // Яркость ~0.30R + 0.59G + 0.11B
        out_gray_buf[i] = (uint8_t)((30u * r + 59u * g + 11u * b) / 100u);
    }

    return true;
}

/* -------------------- EI data callback -------------------- */
/*
  EI будет вызывать эту функцию, чтобы получить данные “сигнала”.
  Для grayscale:
    - один элемент = один пиксель (0..255)
    - offset/length считаются в пикселях
*/
static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr) {
    for (size_t i = 0; i < length; i++) {
        out_ptr[i] = (float)snapshot_buf[offset + i];
    }
    return 0;
}

/* Проверка: модель должна быть для камеры */
#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_CAMERA
#error "Invalid model for current sensor"
#endif