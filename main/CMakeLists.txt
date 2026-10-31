idf_component_register(SRCS "adc_ring.c" "led_task.cpp" "main.c" "wifi_link.c"
                       PRIV_REQUIRES esp_adc esp_driver_gpio esp_driver_ledc esp_wifi esp_netif esp_event esp_timer nvs_flash
                       INCLUDE_DIRS ".")
