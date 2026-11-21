#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "esp_rom_crc.h"
#include "soc/soc_caps.h"
#include "lwip/sockets.h"
#include "adc_ring.h"
#include "led_task.h"
#include "wifi_link.h"

static const char *TAG = "wifi_link";

#define WIFI_CONNECTED_BIT     BIT0
#define CLIENT_IDLE_TIMEOUT_S  10
#define FREEZE_TIMEOUT_S       60

static EventGroupHandle_t s_wifi_events;
static esp_ip4_addr_t s_ip;

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) { // Physical layer Wifi radio and MAC layer
        // Retry forever: on battery the device should rejoin whenever the AP comes back.
        wifi_event_sta_disconnected_t *ev = (wifi_event_sta_disconnected_t *)data;
        ESP_LOGW(TAG, "disconnected (reason %d), retrying", ev->reason);
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        vTaskDelay(pdMS_TO_TICKS(1000));
        esp_wifi_connect(); 
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) { // TCP/IP stack state changes
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        s_ip = ev->ip_info.ip;
        ESP_LOGI(TAG, "got ip " IPSTR, IP2STR(&s_ip));
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

static void wifi_connect_blocking(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    s_wifi_events = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                                        &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                                        &wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_cfg = {
        .sta = {
            .ssid = CONFIG_LINK_WIFI_SSID,
            .password = CONFIG_LINK_WIFI_PASSWORD,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());

    // Modem sleep saves battery between dumps. It only adds ~100 ms latency to the first
    // incoming packet; the radio stays awake during a bulk transfer.
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_MIN_MODEM));

    ESP_LOGI(TAG, "connecting to \"%s\"...", CONFIG_LINK_WIFI_SSID);
    xEventGroupWaitBits(s_wifi_events, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
}


// Answers a laptop's "rse?" query with "hello" so it can find this device's IP. Sends nothing
// unless asked, so the radio stays quiet while recording.
static void discovery_task(void *arg)
{
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "UDP socket() failed: errno %d", errno);
        vTaskDelete(NULL);
        return;
    }
    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port = htons(CONFIG_LINK_UDP_PORT),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (bind(sock, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        ESP_LOGE(TAG, "UDP bind() failed: errno %d", errno);
        close(sock);
        vTaskDelete(NULL);
        return;
    }

    char rx[16];
    char tx[96];
    while (1) {
        struct sockaddr_in from;
        socklen_t from_len = sizeof(from);
        int n = recvfrom(sock, rx, sizeof(rx), 0, (struct sockaddr *)&from, &from_len);
        if (n < 4 || memcmp(rx, "rse?", 4) != 0) {
            continue;
        }
        // Reply straight to the asker, not as a broadcast.
        int len = snprintf(tx, sizeof(tx), "hello rse ip=" IPSTR " tcp=%d",
                           IP2STR(&s_ip), CONFIG_LINK_TCP_PORT);
        sendto(sock, tx, len, 0, (struct sockaddr *)&from, from_len);
    }
}

// Sends all of buf (send() may accept less than asked) and folds it into the running CRC.
static bool send_all(int sock, const void *buf, size_t len, uint32_t *crc)
{
    const uint8_t *p = buf;
    *crc = esp_rom_crc32_le(*crc, p, len);
    while (len > 0) {
        int n = send(sock, p, len, 0);
        if (n <= 0) {
            ESP_LOGW(TAG, "send failed: errno %d", errno);
            return false;
        }
        p += n;
        len -= n;
    }
    return true;
}

// Dump wire format, version 2 (little-endian), all covered by the trailing CRC32 (zlib-compatible):
//   dump_header_t
//   adc_ring_block_t  x n_blocks
//   uint16_t raw      x n_samples
//   uint16_t mV       x 4096       (raw -> mV calibration table)
//   est_record_t      x n_results  (estimator results, oldest first)
//   uint32_t crc32
// Version 1 had the same layout without n_results, fft_n and the records.
typedef struct __attribute__((packed)) {
    char magic[4];          // "RSE1"
    uint16_t version;
    uint16_t header_bytes;
    uint32_t sample_hz;
    uint32_t first_sample;  // absolute stream index of the first sample
    uint32_t n_samples;
    uint32_t n_blocks;
    uint32_t overflows;
    uint32_t invalid;
    uint32_t flags;         // bit 0: calibration table valid
    int64_t t_us_request;
    uint32_t payload_bytes; // bytes after the header, excluding the CRC
    uint32_t n_results;     // version 2
    uint32_t fft_n;         // version 2: FFT window length, so the laptop can find window centres
} dump_header_t;

#define CAL_TABLE_ENTRIES (1 << SOC_ADC_DIGI_MAX_BITWIDTH)

static bool send_dump(int sock)
{
    const adc_ring_snapshot_t *s = adc_ring_freeze();
    uint32_t n_samples = s->n_samples[0] + s->n_samples[1];
    uint32_t n_blocks = s->n_blocks[0] + s->n_blocks[1];
    uint32_t n_results = s->n_results[0] + s->n_results[1];

    dump_header_t hdr = {
        .magic = { 'R', 'S', 'E', '1' },
        .version = 2,
        .header_bytes = sizeof(dump_header_t),
        .sample_hz = s->sample_hz,
        .first_sample = s->first_sample,
        .n_samples = n_samples,
        .n_blocks = n_blocks,
        .overflows = s->overflows,
        .invalid = s->invalid,
        .flags = s->cal_valid ? 1 : 0,
        .t_us_request = s->frozen_at_us,
        .payload_bytes = n_blocks * sizeof(adc_ring_block_t) + n_samples * sizeof(uint16_t) +
                         CAL_TABLE_ENTRIES * sizeof(uint16_t) + n_results * sizeof(est_record_t),
        .n_results = n_results,
        .fft_n = CONFIG_EST_FFT_N,
    };

    int64_t start = esp_timer_get_time();
    uint32_t crc = 0;
    bool ok = send_all(sock, &hdr, sizeof(hdr), &crc);
    for (int i = 0; i < 2 && ok; i++) {
        ok = send_all(sock, s->blocks[i], s->n_blocks[i] * sizeof(adc_ring_block_t), &crc);
    }
    for (int i = 0; i < 2 && ok; i++) {
        ok = send_all(sock, s->samples[i], s->n_samples[i] * sizeof(uint16_t), &crc);
    }
    ok = ok && send_all(sock, s->raw_to_mv, CAL_TABLE_ENTRIES * sizeof(uint16_t), &crc);
    for (int i = 0; i < 2 && ok; i++) {
        ok = send_all(sock, s->results[i], s->n_results[i] * sizeof(est_record_t), &crc);
    }
    uint32_t crc_out = crc;
    ok = ok && send_all(sock, &crc_out, sizeof(crc_out), &crc);

    if (ok) {
        ESP_LOGI(TAG, "dump sent: %lu samples, %lu results, %lu bytes in %lld ms, waiting for ACK",
                 (unsigned long)n_samples, (unsigned long)n_results,
                 (unsigned long)(sizeof(hdr) + hdr.payload_bytes + 4),
                 (esp_timer_get_time() - start) / 1000);
    }
    return ok;
}

// Reads one '\n'-terminated line (without the newline). Returns false on close/timeout.
static bool recv_line(int sock, char *buf, size_t len)
{
    size_t n = 0;
    while (n < len - 1) {
        char c;
        if (recv(sock, &c, 1, 0) <= 0) {
            return false;
        }
        if (c == '\n') {
            break;
        }
        if (c != '\r') {
            buf[n++] = c;
        }
    }
    buf[n] = '\0';
    return true;
}

static void handle_client(int sock)
{
    // Drop idle clients so the freeze timeout in the accept loop keeps running.
    struct timeval tv = { .tv_sec = CLIENT_IDLE_TIMEOUT_S, .tv_usec = 0 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    char line[32];
    char reply[768];
    while (recv_line(sock, line, sizeof(line))) {
        if (strcmp(line, "STATUS") == 0) {
            // One line: the ring's counters, then the LED task's, then a newline.
            adc_ring_status(reply, sizeof(reply));
            size_t n = strcspn(reply, "\n");
            reply[n++] = ' ';
            led_task_status(reply + n, sizeof(reply) - n - 1);
            strcat(reply, "\n");
            uint32_t ignored = 0;
            if (!send_all(sock, reply, strlen(reply), &ignored)) {
                break;
            }
        } else if (strcmp(line, "DUMP") == 0) {
            if (!send_dump(sock)) {
                break;
            }
        } else if (strcmp(line, "ACK") == 0) {
            adc_ring_reset_and_resume();
        } else {
            ESP_LOGW(TAG, "unknown command \"%s\"", line);
        }
    }
}

static void tcp_server_task(void *arg)
{
    int listener = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in local = {
        .sin_family = AF_INET,
        .sin_port = htons(CONFIG_LINK_TCP_PORT),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (bind(listener, (struct sockaddr *)&local, sizeof(local)) < 0 || listen(listener, 1) < 0) {
        ESP_LOGE(TAG, "TCP bind/listen failed: errno %d", errno);
        close(listener);
        vTaskDelete(NULL);
        return;
    }
    ESP_LOGI(TAG, "TCP dump server listening on port %d", CONFIG_LINK_TCP_PORT);

    while (1) {
        // Wake at least once a second to enforce the freeze timeout.
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(listener, &fds);
        struct timeval tv = { .tv_sec = 1, .tv_usec = 0 };
        if (select(listener + 1, &fds, NULL, NULL, &tv) > 0) {
            int client = accept(listener, NULL, NULL);
            if (client >= 0) {
                handle_client(client);
                shutdown(client, SHUT_RDWR);
                close(client);
            }
        }

        // A dump that is never ACKed would otherwise stop recording forever. Its data is
        // discarded rather than resumed, so later dumps never contain a hidden gap.
        int64_t frozen_at;
        if (adc_ring_is_frozen(&frozen_at) &&
            esp_timer_get_time() - frozen_at > FREEZE_TIMEOUT_S * 1000000LL) {
            ESP_LOGW(TAG, "no ACK within %d s, discarding snapshot", FREEZE_TIMEOUT_S);
            adc_ring_reset_and_resume();
        }
    }
}

void wifi_link_start(void)
{
    wifi_connect_blocking();
    xTaskCreate(discovery_task, "discovery", 3072, NULL, 4, NULL);
    xTaskCreate(tcp_server_task, "tcp_server", 4096, NULL, 5, NULL);
}
