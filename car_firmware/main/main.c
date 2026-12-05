// Car firmware - step 2: drive over Wi-Fi + stream the LiDAR.
//  * receives speed commands (UDP) from the PC
//  * PI speed control on each wheel using the encoders
//  * sends encoder + IMU telemetry back to the PC at 50 Hz
//  * forwards raw LD19 packets (CRC checked) to the PC
//  * stops the motors if no command arrives for CMD_TIMEOUT_MS
// Settings: car_config.h
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <sys/param.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "driver/pulse_cnt.h"
#include "driver/i2c_master.h"
#include "driver/uart.h"
#include "car_config.h"

static const char *TAG = "car";

// ---------------- UDP packets (little-endian; must match pc/*.py) ----------------
typedef struct __attribute__((packed)) {
    char     magic[2];      // 'C','M'
    uint8_t  mode;          // 0 = velocity: a = v (m/s), b = w (rad/s)
                            // 1 = raw PWM : a = left %, b = right %   (for testing)
    uint8_t  pad;
    uint32_t seq;
    float    a, b;
} cmd_pkt_t;

typedef struct __attribute__((packed)) {
    char     magic[2];      // 'T','M'
    uint8_t  mode;
    uint8_t  flags;         // bit0 = failsafe stop active, bit1 = IMU OK, bit2 = LiDAR data OK
    uint16_t pad;
    uint32_t t_ms;          // ESP32 time
    int32_t  ticks_l, ticks_r;          // total encoder counts
    float    v_l, v_r;                  // measured wheel speed (m/s)
    float    vt_l, vt_r;                // target wheel speed (m/s)
    float    pwm_l, pwm_r;              // motor output (%)
    float    ticks_per_m, wheel_base;   // so the PC uses the same numbers
    uint32_t last_seq;
    float    ax, ay, az;               // IMU accel, car frame (x front, y left, z up), m/s^2
    float    gx, gy, gz;               // IMU gyro, car frame, rad/s (bias removed)
} tm_pkt_t;

_Static_assert(sizeof(cmd_pkt_t) == 16, "cmd packet size");
_Static_assert(sizeof(tm_pkt_t) == 78, "telemetry packet size");

// LiDAR packet: 'L','D', count, pad, then count x 47-byte raw LD19 packets
#define LD_PKT_LEN 47

// shared between the control task (which learns the PC address) and the LiDAR task
static int g_sock = -1;
static struct sockaddr_in g_peer;
static volatile bool g_have_peer = false;
static volatile int64_t g_lidar_last_us = -10000000;
static volatile uint32_t g_lidar_pkts = 0;

// ---------------- Wi-Fi ----------------
static char ip_str[16] = "-";

// known networks: tried in turn, 2 attempts each (see car_config.h)
static const char *wifi_ssid[] = { WIFI_SSID,
#ifdef WIFI_SSID2
                                   WIFI_SSID2,
#endif
};
static const char *wifi_pass[] = { WIFI_PASS,
#ifdef WIFI_SSID2
                                   WIFI_PASS2,
#endif
};
#define N_WIFI ((int)(sizeof(wifi_ssid) / sizeof(wifi_ssid[0])))
static int wifi_idx = 0, wifi_fails = 0;

static void wifi_use(int i)
{
    wifi_config_t wc = { 0 };
    memcpy(wc.sta.ssid, wifi_ssid[i], MIN(strlen(wifi_ssid[i]), sizeof(wc.sta.ssid)));
    memcpy(wc.sta.password, wifi_pass[i], MIN(strlen(wifi_pass[i]), sizeof(wc.sta.password)));
    wc.sta.threshold.authmode = WIFI_AUTH_OPEN;          // accept open, WPA2 and WPA3 networks
    esp_wifi_set_config(WIFI_IF_STA, &wc);
    ESP_LOGI(TAG, "connecting to Wi-Fi \"%s\" ...", wifi_ssid[i]);
}

static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        strcpy(ip_str, "-");
        if (N_WIFI > 1 && ++wifi_fails >= 2) {           // this network is not here -> try the next one
            wifi_fails = 0;
            wifi_idx = (wifi_idx + 1) % N_WIFI;
            wifi_use(wifi_idx);
        } else {
            ESP_LOGW(TAG, "Wi-Fi \"%s\" disconnected, retrying...", wifi_ssid[wifi_idx]);
        }
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
        wifi_fails = 0;
        snprintf(ip_str, sizeof(ip_str), IPSTR, IP2STR(&e->ip_info.ip));
        ESP_LOGI(TAG, "==== Wi-Fi \"%s\"  car IP: %s   (UDP port %d) ====", wifi_ssid[wifi_idx], ip_str, CMD_PORT);
    }
}

static void wifi_init(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi, NULL, NULL));

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    wifi_use(0);
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);                       // no power saving -> low latency
}

// ---------------- encoders (PCNT, x4 quadrature, overflow-safe) ----------------
static pcnt_unit_handle_t enc_l, enc_r;

static pcnt_unit_handle_t make_encoder(int pin_a, int pin_b)
{
    pcnt_unit_config_t uc = { .high_limit = 10000, .low_limit = -10000, .flags.accum_count = true };
    pcnt_unit_handle_t u;
    ESP_ERROR_CHECK(pcnt_new_unit(&uc, &u));
    pcnt_glitch_filter_config_t f = { .max_glitch_ns = 1000 };
    ESP_ERROR_CHECK(pcnt_unit_set_glitch_filter(u, &f));
    pcnt_chan_config_t ca = { .edge_gpio_num = pin_a, .level_gpio_num = pin_b };
    pcnt_chan_config_t cb = { .edge_gpio_num = pin_b, .level_gpio_num = pin_a };
    pcnt_channel_handle_t cha, chb;
    ESP_ERROR_CHECK(pcnt_new_channel(u, &ca, &cha));
    ESP_ERROR_CHECK(pcnt_new_channel(u, &cb, &chb));
    pcnt_channel_set_edge_action(cha, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
    pcnt_channel_set_level_action(cha, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
    pcnt_channel_set_edge_action(chb, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
    pcnt_channel_set_level_action(chb, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
    ESP_ERROR_CHECK(pcnt_unit_add_watch_point(u, uc.high_limit));   // needed for accum_count
    ESP_ERROR_CHECK(pcnt_unit_add_watch_point(u, uc.low_limit));
    ESP_ERROR_CHECK(pcnt_unit_enable(u));
    ESP_ERROR_CHECK(pcnt_unit_clear_count(u));
    ESP_ERROR_CHECK(pcnt_unit_start(u));
    return u;
}

static int32_t enc_read(pcnt_unit_handle_t u, int invert)
{
    int c = 0;
    pcnt_unit_get_count(u, &c);
    return invert ? -c : c;
}

// ---------------- IMU (MPU6050) ----------------
static i2c_master_bus_handle_t i2c_bus = NULL;     // shared by the IMU and the SGP40
static i2c_master_dev_handle_t imu_dev;
static bool imu_ok = false;
static float gyro_bias[3];

static bool imu_read_raw(int16_t a[3], int16_t g[3])
{
    uint8_t reg = 0x3B, r[14];              // accel x,y,z, temp, gyro x,y,z
    if (i2c_master_transmit_receive(imu_dev, &reg, 1, r, 14, 20) != ESP_OK) return false;
    for (int i = 0; i < 3; i++) {
        a[i] = (int16_t)((r[2 * i] << 8) | r[2 * i + 1]);
        g[i] = (int16_t)((r[8 + 2 * i] << 8) | r[9 + 2 * i]);
    }
    return true;
}

static void imu_init(void)
{
    i2c_master_bus_config_t bc = { .i2c_port = I2C_NUM_0, .sda_io_num = PIN_SDA, .scl_io_num = PIN_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7, .flags.enable_internal_pullup = true };
    i2c_master_bus_handle_t bus;
    if (i2c_new_master_bus(&bc, &bus) != ESP_OK) { ESP_LOGE(TAG, "I2C bus init failed"); return; }
    i2c_bus = bus;
    i2c_device_config_t dc = { .dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = IMU_ADDR,
                               .scl_speed_hz = 400000 };
    if (i2c_master_bus_add_device(bus, &dc, &imu_dev) != ESP_OK) return;
    const uint8_t setup[4][2] = {
        { 0x6B, 0x01 },     // wake up, clock from gyro PLL
        { 0x1A, 0x03 },     // low-pass filter ~44 Hz (less motor vibration noise)
        { 0x1B, 0x00 },     // gyro  +-250 deg/s  -> 131 counts per deg/s
        { 0x1C, 0x00 },     // accel +-2 g        -> 16384 counts per g
    };
    for (int i = 0; i < 4; i++) {
        if (i2c_master_transmit(imu_dev, setup[i], 2, 50) != ESP_OK) {
            ESP_LOGE(TAG, "IMU not answering at 0x%02X (check VCC, GND, SDA=%d, SCL=%d)", IMU_ADDR, PIN_SDA, PIN_SCL);
            return;
        }
    }
    vTaskDelay(pdMS_TO_TICKS(100));
    // gyro bias = average of 1 s of readings -> KEEP THE CAR STILL WHILE IT BOOTS
    float sum[3] = { 0 };
    int n = 0;
    for (int i = 0; i < 200; i++) {
        int16_t a[3], g[3];
        if (imu_read_raw(a, g)) { for (int k = 0; k < 3; k++) sum[k] += g[k]; n++; }
        vTaskDelay(pdMS_TO_TICKS(5));
    }
    if (n < 100) { ESP_LOGE(TAG, "IMU reads keep failing"); return; }
    for (int k = 0; k < 3; k++) gyro_bias[k] = sum[k] / n;
    imu_ok = true;
    ESP_LOGI(TAG, "IMU OK, gyro bias (raw) = %.0f %.0f %.0f", gyro_bias[0], gyro_bias[1], gyro_bias[2]);
}

// car-frame values (x front, y left, z up): accel in m/s^2, gyro in rad/s
static bool imu_read(float acc[3], float gyr[3])
{
    int16_t a[3], g[3];
    if (!imu_ok || !imu_read_raw(a, g)) return false;
    const int axis[3] = { IMU_FWD_AXIS, IMU_LEFT_AXIS, IMU_UP_AXIS };
    const float sign[3] = { IMU_FWD_SIGN, IMU_LEFT_SIGN, IMU_UP_SIGN };
    for (int k = 0; k < 3; k++) {
        acc[k] = sign[k] * a[axis[k]] * (9.80665f / 16384.0f);
        gyr[k] = sign[k] * (g[axis[k]] - gyro_bias[axis[k]]) * ((float)M_PI / 180.0f / 131.0f);
    }
    return true;
}

// ---------------- VOC sensor (SGP40, I2C 0x59, same bus as the IMU) ----------------
// The car only reads the raw value SRAW_VOC once a second (the rate Sensirion's VOC index algorithm expects)
// and sends it to the PC in a 'VC' packet; the PC turns it into the 0..500 VOC index and puts it on the map.
typedef struct __attribute__((packed)) {
    char     magic[2];      // 'V','C'
    uint8_t  flags;         // bit0 = this reading is valid
    uint8_t  pad;
    uint32_t t_ms;          // ESP32 time
    uint16_t sraw;          // SGP40 raw VOC signal (ticks; higher = cleaner air, it drops when VOCs rise)
    uint16_t pad2;
} voc_pkt_t;
_Static_assert(sizeof(voc_pkt_t) == 12, "voc packet size");

static i2c_master_dev_handle_t sgp_dev;
static bool sgp_ok = false;
static volatile uint16_t g_voc_raw = 0;
static volatile bool g_voc_valid = false;

static uint8_t sgp_crc(const uint8_t *d, int n)      // Sensirion CRC-8: poly 0x31, init 0xFF
{
    uint8_t c = 0xFF;
    for (int i = 0; i < n; i++) {
        c ^= d[i];
        for (int b = 0; b < 8; b++) c = (c & 0x80) ? (uint8_t)((c << 1) ^ 0x31) : (uint8_t)(c << 1);
    }
    return c;
}

// send a command, wait for the measurement, read one 16-bit word (+ its CRC)
static bool sgp_cmd_read(const uint8_t *cmd, int len, int wait_ms, uint16_t *out)
{
    uint8_t r[3];
    if (i2c_master_transmit(sgp_dev, cmd, len, 50) != ESP_OK) return false;
    vTaskDelay(pdMS_TO_TICKS(wait_ms));
    if (i2c_master_receive(sgp_dev, r, 3, 50) != ESP_OK) return false;
    if (sgp_crc(r, 2) != r[2]) return false;
    *out = (uint16_t)((r[0] << 8) | r[1]);
    return true;
}

static void sgp_init(void)
{
    if (!i2c_bus) return;
    if (i2c_master_probe(i2c_bus, SGP40_ADDR, 50) != ESP_OK) {
        ESP_LOGW(TAG, "SGP40 not found at 0x%02x -> VOC off (check VIN 3.3V / SDA %d / SCL %d)",
                 SGP40_ADDR, PIN_SDA, PIN_SCL);
        return;
    }
    i2c_device_config_t dc = { .dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = SGP40_ADDR,
                               .scl_speed_hz = 400000 };
    if (i2c_master_bus_add_device(i2c_bus, &dc, &sgp_dev) != ESP_OK) return;
    const uint8_t self_test[2] = { 0x28, 0x0E };          // takes 320 ms; 0xD400 = all tests passed
    uint16_t res = 0;
    if (!sgp_cmd_read(self_test, 2, 320, &res)) { ESP_LOGW(TAG, "SGP40 self-test: no answer -> VOC off"); return; }
    sgp_ok = true;
    ESP_LOGI(TAG, "SGP40 OK (self-test 0x%04x %s)", res, res == 0xD400 ? "pass" : "FAIL");
}

static void voc_task(void *arg)
{
    // "measure raw" without humidity/temperature compensation: default 50 %RH (0x8000, CRC 0xA2)
    // and 25 C (0x6666, CRC 0x93). The heater stays on between readings.
    const uint8_t meas[8] = { 0x26, 0x0F, 0x80, 0x00, 0xA2, 0x66, 0x66, 0x93 };
    TickType_t wake = xTaskGetTickCount();
    while (1) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000));
        uint16_t raw = 0;
        bool ok = sgp_cmd_read(meas, sizeof(meas), 30, &raw);
        g_voc_valid = ok;
        if (ok) g_voc_raw = raw;
        if (g_have_peer && g_sock >= 0) {
            voc_pkt_t p = { .magic = { 'V', 'C' }, .flags = ok ? 1 : 0,
                            .t_ms = (uint32_t)(esp_timer_get_time() / 1000), .sraw = raw };
            struct sockaddr_in to = g_peer;
            sendto(g_sock, &p, sizeof(p), 0, (struct sockaddr *)&to, sizeof(to));
        }
    }
}

// ---------------- motors (TB6612) ----------------
static void gpio_out(int pin)
{
    gpio_config_t c = { .pin_bit_mask = 1ULL << pin, .mode = GPIO_MODE_OUTPUT };
    gpio_config(&c);
    gpio_set_level(pin, 0);
}

static void motors_init(void)
{
    gpio_out(PIN_AIN1); gpio_out(PIN_AIN2); gpio_out(PIN_BIN1); gpio_out(PIN_BIN2);
    ledc_timer_config_t t = { .speed_mode = LEDC_LOW_SPEED_MODE, .timer_num = LEDC_TIMER_0,
        .duty_resolution = LEDC_TIMER_10_BIT, .freq_hz = 20000, .clk_cfg = LEDC_AUTO_CLK };
    ESP_ERROR_CHECK(ledc_timer_config(&t));
    ledc_channel_config_t a = { .gpio_num = PIN_PWMA, .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0, .timer_sel = LEDC_TIMER_0, .duty = 0 };
    ESP_ERROR_CHECK(ledc_channel_config(&a));
    ledc_channel_config_t b = { .gpio_num = PIN_PWMB, .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_1, .timer_sel = LEDC_TIMER_0, .duty = 0 };
    ESP_ERROR_CHECK(ledc_channel_config(&b));
}

// side 0 = left (TB6612 channel A), 1 = right (channel B); pct = -100..100
static void motor_set(int side, float pct)
{
    if ((side == 0 && LEFT_MOTOR_INVERT) || (side == 1 && RIGHT_MOTOR_INVERT)) pct = -pct;
    if (pct >  MAX_PWM) pct =  MAX_PWM;
    if (pct < -MAX_PWM) pct = -MAX_PWM;
    int in1 = side == 0 ? PIN_AIN1 : PIN_BIN1;
    int in2 = side == 0 ? PIN_AIN2 : PIN_BIN2;
    ledc_channel_t ch = side == 0 ? LEDC_CHANNEL_0 : LEDC_CHANNEL_1;
    gpio_set_level(in1, pct > 0);          // both low when pct == 0 -> coast
    gpio_set_level(in2, pct < 0);
    ledc_set_duty(LEDC_LOW_SPEED_MODE, ch, (uint32_t)(fabsf(pct) * 1023.0f / 100.0f));
    ledc_update_duty(LEDC_LOW_SPEED_MODE, ch);
}

// ---------------- wheel speed controller: feed-forward + PI ----------------
// The PI correction is only recalculated PI_HZ times a second (calmer); the output is then
// feed-forward + that correction, and the PWM may change at most PWM_SLEW %/s.
typedef struct { float integ, corr, out; } pi_t;

static void pi_update(pi_t *s, float target, float meas, float dt)
{
    if (fabsf(target) < 0.005f) { s->integ = 0; s->corr = 0; return; }
    float e = target - meas;
    s->integ += e * dt;
    const float imax = KI > 0 ? 0.3f * MAX_PWM / KI : 0.0f;   // the I term may add at most 30 % power
    if (s->integ >  imax) s->integ =  imax;
    if (s->integ < -imax) s->integ = -imax;
    s->corr = KP * e + KI * s->integ;
}

static float wheel_cmd(const pi_t *s, float target)
{
    if (fabsf(target) < 0.005f) return 0.0f;
    float u = (100.0f / MAX_WHEEL_SPEED) * target + s->corr;
    // too fast: just coast. Never push backwards while the target is forwards (or vice versa),
    // otherwise MIN_PWM makes the output jump +18% <-> -18% and the car shakes.
    if (u * target <= 0) return 0.0f;
    float mag = fminf(fabsf(u), 100.0f);
    mag = MIN_PWM + mag * (100.0f - MIN_PWM) / 100.0f;   // friction compensation
    return u >= 0 ? mag : -mag;
}

static float slew(float cur, float want, float max_step)
{
    float d = want - cur;
    if (d >  max_step) d =  max_step;
    if (d < -max_step) d = -max_step;
    return cur + d;
}

// ---------------- LiDAR (LD19) ----------------
// Each LD19 packet: 0x54 0x2C, speed, start angle, 12 x (distance mm, intensity), end angle,
// timestamp, CRC8. The car only checks the CRC and forwards packets; the PC builds the scan.
static uint8_t crc_table[256];

static void crc_init(void)
{
    for (int i = 0; i < 256; i++) {
        uint8_t b = (uint8_t)i;
        for (int j = 0; j < 8; j++) b = (b & 0x80) ? (uint8_t)((b << 1) ^ 0x4D) : (uint8_t)(b << 1);
        crc_table[i] = b;
    }
}

static uint8_t crc8(const uint8_t *p, int len)
{
    uint8_t c = 0;
    for (int i = 0; i < len; i++) c = crc_table[(c ^ p[i]) & 0xff];
    return c;
}

static void lidar_init(void)
{
    crc_init();
    uart_config_t cfg = {
        .baud_rate = LIDAR_BAUD, .data_bits = UART_DATA_8_BITS, .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1, .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_1, 4096, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_NUM_1, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(UART_NUM_1, UART_PIN_NO_CHANGE, PIN_LIDAR_RX,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
}

static void lidar_task(void *arg)
{
    static uint8_t out[4 + LIDAR_BATCH * LD_PKT_LEN] = { 'L', 'D' };
    uint8_t chunk[256], pkt[LD_PKT_LEN];
    int state = 0, n = 0, count = 0;            // state: 0 = find 0x54, 1 = find 0x2C, 2 = body
    while (1) {
        int got = uart_read_bytes(UART_NUM_1, chunk, sizeof(chunk), pdMS_TO_TICKS(20));
        for (int i = 0; i < got; i++) {
            uint8_t b = chunk[i];
            if (state == 0) {
                if (b == 0x54) { pkt[0] = b; state = 1; }
            } else if (state == 1) {
                if (b == 0x2C) { pkt[1] = b; n = 2; state = 2; }
                else if (b != 0x54) state = 0;
            } else {
                pkt[n++] = b;
                if (n < LD_PKT_LEN) continue;
                state = 0;
                if (crc8(pkt, LD_PKT_LEN - 1) != pkt[LD_PKT_LEN - 1]) continue;
                g_lidar_last_us = esp_timer_get_time();
                g_lidar_pkts++;
                memcpy(out + 4 + count * LD_PKT_LEN, pkt, LD_PKT_LEN);
                if (++count == LIDAR_BATCH) {
                    out[2] = (uint8_t)count;
                    if (g_have_peer && g_sock >= 0) {
                        struct sockaddr_in to = g_peer;
                        sendto(g_sock, out, 4 + count * LD_PKT_LEN, 0, (struct sockaddr *)&to, sizeof(to));
                    }
                    count = 0;
                }
            }
        }
    }
}

// ---------------- main loop: commands in -> PI control -> telemetry out ----------------
static void control_task(void *arg)
{
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    struct sockaddr_in me = { .sin_family = AF_INET, .sin_port = htons(CMD_PORT),
                              .sin_addr.s_addr = htonl(INADDR_ANY) };
    if (bind(sock, (struct sockaddr *)&me, sizeof(me)) < 0) ESP_LOGE(TAG, "UDP bind failed");
    g_sock = sock;

    struct sockaddr_in peer = { 0 };
    bool have_peer = false;
#if USE_RELAY
    // relay mode: talk to the EC2 relay from boot (opens the NAT on this side); commands only from it
    struct sockaddr_in relay = { .sin_family = AF_INET, .sin_port = htons(RELAY_PORT) };
    if (inet_pton(AF_INET, RELAY_IP, &relay.sin_addr) != 1) ESP_LOGE(TAG, "bad RELAY_IP %s", RELAY_IP);
    peer = relay;
    have_peer = true;
    g_peer = relay;
    g_have_peer = true;
    ESP_LOGI(TAG, "relay mode: telemetry + LiDAR -> %s:%d", RELAY_IP, RELAY_PORT);
#endif
    cmd_pkt_t cmd = { .mode = 0 };
    int64_t last_cmd_us = -10000000;
    pi_t pi_l = { 0 }, pi_r = { 0 };
    float vl = 0, vr = 0;
    float v_ref = 0, w_ref = 0;                 // ramped speed / turn rate actually used
    const float ticks_per_m = TICKS_PER_REV / ((float)M_PI * WHEEL_DIAMETER_M);
    const float dt = 1.0f / CONTROL_HZ;
    // wheel speed = ticks over the last N loops (smoother than one loop); PI runs every N loops
    enum { N = CONTROL_HZ / PI_HZ };
    int32_t hist_l[N], hist_r[N];
    int hi = 0, pi_div = 0;
    for (int i = 0; i < N; i++) {
        hist_l[i] = enc_read(enc_l, LEFT_ENC_INVERT);
        hist_r[i] = enc_read(enc_r, RIGHT_ENC_INVERT);
    }
    TickType_t wake = xTaskGetTickCount();
    int log_div = 0;

    while (1) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000 / CONTROL_HZ));

        // 1. read every command that arrived since the last loop (keep the newest)
        uint8_t buf[64];
        struct sockaddr_in src;
        socklen_t sl = sizeof(src);
        int n;
        while ((n = recvfrom(sock, buf, sizeof(buf), MSG_DONTWAIT, (struct sockaddr *)&src, &sl)) > 0) {
            if (n == sizeof(cmd_pkt_t) && buf[0] == 'C' && buf[1] == 'M') {
#if USE_RELAY
                if (src.sin_addr.s_addr != relay.sin_addr.s_addr || src.sin_port != relay.sin_port) {
                    sl = sizeof(src);                     // relay mode: ignore commands from anyone else
                    continue;
                }
#endif
                memcpy(&cmd, buf, sizeof(cmd));
                last_cmd_us = esp_timer_get_time();
                peer = src;
                have_peer = true;
                if (!g_have_peer || g_peer.sin_addr.s_addr != src.sin_addr.s_addr ||
                    g_peer.sin_port != src.sin_port) {
                    g_peer = src;
                    g_have_peer = true;
                }
            }
            sl = sizeof(src);
        }

        // 2. measure wheel speeds
        int32_t tl = enc_read(enc_l, LEFT_ENC_INVERT);
        int32_t tr = enc_read(enc_r, RIGHT_ENC_INVERT);
        vl = (float)(tl - hist_l[hi]) / ticks_per_m / (N * dt);
        vr = (float)(tr - hist_r[hi]) / ticks_per_m / (N * dt);
        hist_l[hi] = tl;
        hist_r[hi] = tr;
        hi = (hi + 1) % N;

        // 3. decide motor outputs
        bool failsafe = (esp_timer_get_time() - last_cmd_us) > (int64_t)CMD_TIMEOUT_MS * 1000;
        float vt_l = 0, vt_r = 0, pl = 0, pr = 0;
        if (failsafe) {                                   // stop at once, no ramp
            pi_l = (pi_t){ 0 };
            pi_r = (pi_t){ 0 };
            v_ref = w_ref = 0;
        } else if (cmd.mode == 1) {                       // raw PWM test mode, ramped
            pi_l.integ = pi_r.integ = pi_l.corr = pi_r.corr = 0;
            v_ref = w_ref = 0;
            pi_l.out = pl = slew(pi_l.out, cmd.a, RAW_PWM_RATE * dt);
            pi_r.out = pr = slew(pi_r.out, cmd.b, RAW_PWM_RATE * dt);
        } else {                                          // velocity mode
            // stop command (v and w both ~0): stop at once. Ramping down kept at least MIN_PWM on the wheels
            // until the ramp reached 0, and then the PWM slewed down too, so the car kept turning ~25 deg
            // (measured with rotation_test.py) after "stop"
            if (fabsf(cmd.a) < 0.005f && fabsf(cmd.b) < 0.01f) v_ref = w_ref = 0;
            // ramp towards the command so the car starts gently (no wheelie)
            float dv = cmd.a - v_ref, dw = cmd.b - w_ref;
            float sv = MAX_ACCEL * dt, sw = MAX_ANG_ACCEL * dt;
            v_ref += fmaxf(-sv, fminf(sv, dv));
            w_ref += fmaxf(-sw, fminf(sw, dw));
            vt_l = v_ref - w_ref * WHEEL_BASE_M / 2.0f;
            vt_r = v_ref + w_ref * WHEEL_BASE_M / 2.0f;
            vt_l = fmaxf(-MAX_WHEEL_SPEED, fminf(MAX_WHEEL_SPEED, vt_l));
            vt_r = fmaxf(-MAX_WHEEL_SPEED, fminf(MAX_WHEEL_SPEED, vt_r));
            if (++pi_div >= N) {                          // recalculate the correction PI_HZ times/s
                pi_div = 0;
                pi_update(&pi_l, vt_l, vl, N * dt);
                pi_update(&pi_r, vt_r, vr, N * dt);
            }
            // PWM changes are smoothed (PWM_SLEW), except to 0: a wheel that should stand still stops at once
            float want_l = wheel_cmd(&pi_l, vt_l), want_r = wheel_cmd(&pi_r, vt_r);
            pi_l.out = pl = (want_l == 0.0f) ? 0.0f : slew(pi_l.out, want_l, PWM_SLEW * dt);
            pi_r.out = pr = (want_r == 0.0f) ? 0.0f : slew(pi_r.out, want_r, PWM_SLEW * dt);
        }
        motor_set(0, pl);
        motor_set(1, pr);

        // 4. IMU + telemetry back to the PC
        float acc[3] = { 0 }, gyr[3] = { 0 };
        bool imu_now = imu_read(acc, gyr);
        bool lidar_now = (esp_timer_get_time() - g_lidar_last_us) < 500000;
        if (have_peer) {
            tm_pkt_t t = {
                .magic = { 'T', 'M' }, .mode = cmd.mode,
                .flags = (uint8_t)((failsafe ? 1 : 0) | (imu_now ? 2 : 0) | (lidar_now ? 4 : 0)),
                .ax = acc[0], .ay = acc[1], .az = acc[2], .gx = gyr[0], .gy = gyr[1], .gz = gyr[2],
                .t_ms = (uint32_t)(esp_timer_get_time() / 1000),
                .ticks_l = tl, .ticks_r = tr, .v_l = vl, .v_r = vr,
                .vt_l = vt_l, .vt_r = vt_r, .pwm_l = pl, .pwm_r = pr,
                .ticks_per_m = ticks_per_m, .wheel_base = WHEEL_BASE_M, .last_seq = cmd.seq,
            };
            sendto(sock, &t, sizeof(t), 0, (struct sockaddr *)&peer, sizeof(peer));
        }

        // 5. once a second on the serial monitor
        if (++log_div >= CONTROL_HZ) {
            log_div = 0;
            static uint32_t prev_pkts = 0;
            uint32_t pkts = g_lidar_pkts;
            ESP_LOGI(TAG, "ip=%s %s  ticks L=%ld R=%ld  speed L=%+.2f R=%+.2f m/s  pwm L=%+.0f R=%+.0f  "
                     "imu %s acc z=%+.1f gyro z=%+.1f dps  lidar %lu pkt/s  voc %s%u",
                     ip_str, failsafe ? "STOP" : "RUN ", (long)tl, (long)tr, vl, vr, pl, pr,
                     imu_now ? "OK" : "--", acc[2], gyr[2] * 180.0f / (float)M_PI,
                     (unsigned long)(pkts - prev_pkts),
                     !sgp_ok ? "off " : (g_voc_valid ? "" : "ERR "), (unsigned)g_voc_raw);
            prev_pkts = pkts;
        }
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "car firmware - step 2 (drive over Wi-Fi + LiDAR)");
    motors_init();
    motor_set(0, 0);
    motor_set(1, 0);
    enc_l = make_encoder(PIN_ENCL_A, PIN_ENCL_B);
    enc_r = make_encoder(PIN_ENCR_A, PIN_ENCR_B);
    imu_init();                 // takes ~1 s; keep the car still
    sgp_init();                 // VOC sensor on the same I2C bus (optional)
    wifi_init();
    lidar_init();
    xTaskCreatePinnedToCore(control_task, "control", 6144, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(lidar_task, "lidar", 4096, NULL, 6, NULL, 0);
    if (sgp_ok) xTaskCreatePinnedToCore(voc_task, "voc", 3072, NULL, 4, NULL, 0);
}
