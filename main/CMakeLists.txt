idf_component_register(SRCS "adc_ring.c" "clock_map.c" "edge_estimator.c" "fft_task.cpp" "led_output.cpp"
                            "led_task.cpp" "main.c" "wifi_link.c"
                       PRIV_REQUIRES esp_adc esp_driver_gpio esp_driver_ledc esp_driver_rmt esp_hw_support esp_wifi
                                     esp_netif esp_event esp_timer nvs_flash
                       INCLUDE_DIRS ".")
