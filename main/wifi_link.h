#pragma once

// Connects to Wi-Fi (blocking until an IP is obtained), then starts:
//  - a UDP listener that answers a laptop's "rse?" query so it can discover this device, and
//  - a TCP server accepting STATUS / DUMP / ACK commands to download the ADC ring buffer.
void wifi_link_start(void);
