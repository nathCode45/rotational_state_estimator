#pragma once

// Connects to Wi-Fi (blocking until an IP is obtained), then starts:
//  - a UDP "hello" broadcast every second so the laptop can discover this device, and
//  - a TCP server accepting STATUS / DUMP / ACK commands to download the ADC ring buffer.
void wifi_link_start(void);
