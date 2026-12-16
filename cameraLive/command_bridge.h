// command_bridge.h (v3)  --  ESP32-CAM: laptop (Wi-Fi UDP) <-> Arduino Nano (UART)
//
// This is an ADD-ON. It does NOT touch your camera/streaming code.
// It runs as its own background task, so the blocking video-stream loop cannot delay commands.
//
// HOW TO ADD IT TO YOUR WORKING SKETCH (2 small edits):
//   1. Put this file in the same folder as your .ino (Arduino IDE: it shows up as a new tab),
//      and add near the top of your sketch:      #include "command_bridge.h"
//   2. In setup(), AFTER WiFi is connected (after the "while (WiFi.status() != WL_CONNECTED)" loop), add:
//                                                  startBridge();
//
// WIRING (use GPIO13/14 so the USB programming pins stay free):
//   ESP32-CAM GPIO13 (TX)  ->  Nano D10 (RX)
//   ESP32-CAM GPIO14 (RX)  <-  Nano A0 (TX)   THROUGH A VOLTAGE DIVIDER: Nano A0 -> 1k -> (GPIO14) -> 2k -> GND
//                                            (Nano outputs 5 V, the ESP32 pin tolerates 3.3 V.)
//                                            If you have no resistors: leave this wire OUT. Driving still works,
//                                            you just lose the ultrasonic readings on the laptop.
//   GND (ESP32-CAM) <-> GND (Nano)  REQUIRED.   Remove any SD card (GPIO13/14 are SD pins).
//
// Protocol:  laptop -> ESP32 (UDP port 4210):  "CMD,S\n"  or  "CMD,M,<left>,<right>\n"  (wheel speeds -255..255)
//            (the older "CMD,F" / "CMD,L" / "CMD,R" are still forwarded unchanged)
//            Nano -> ESP32 -> laptop (UDP reply to the last sender): "S,<leftcm>,<rightcm>,<blocked>\n"

#pragma once
#include <WiFi.h>
#include <WiFiUdp.h>

#define BRIDGE_UDP_PORT 4210
#define BRIDGE_RX_PIN   14      // ESP32 receives from Nano (via divider)
#define BRIDGE_TX_PIN   13      // ESP32 sends to Nano D10
#define BRIDGE_BAUD     9600

static WiFiUDP   bridgeUdp;
static IPAddress bridgePeer;
static uint16_t  bridgePort = 0;

static void bridgeTask(void *param) {
  bridgeUdp.begin(BRIDGE_UDP_PORT);
  Serial1.begin(BRIDGE_BAUD, SERIAL_8N1, BRIDGE_RX_PIN, BRIDGE_TX_PIN);

  char pkt[32];
  char line[48];
  size_t lineLen = 0;

  for (;;) {
    // ---- laptop -> Nano ----
    int size = bridgeUdp.parsePacket();
    if (size > 0) {
      int n = bridgeUdp.read(pkt, sizeof(pkt) - 1);
      bridgeUdp.flush();                                   // drop anything that did not fit
      if (n > 0) {
        pkt[n] = 0;
        while (n > 0 && (pkt[n - 1] == '\n' || pkt[n - 1] == '\r' || pkt[n - 1] == ' ')) pkt[--n] = 0;
        if (n >= 5 && n <= 20 && strncmp(pkt, "CMD,", 4) == 0) {      // longest: CMD,M,-255,-255 = 15 chars
          Serial1.print(pkt);
          Serial1.print('\n');
          bridgePeer = bridgeUdp.remoteIP();               // remember who to send telemetry to
          bridgePort = bridgeUdp.remotePort();
        }
      }
    }

    // ---- Nano -> laptop ----
    while (Serial1.available()) {
      char ch = (char)Serial1.read();
      if (ch == '\n') {
        line[lineLen] = 0;
        if (lineLen > 0 && bridgePort != 0 && line[0] == 'S' && line[1] == ',') {
          bridgeUdp.beginPacket(bridgePeer, bridgePort);
          bridgeUdp.print(line);
          bridgeUdp.print('\n');
          bridgeUdp.endPacket();
        }
        lineLen = 0;
      } else if (ch != '\r') {
        if (lineLen < sizeof(line) - 1) line[lineLen++] = ch;
        else lineLen = 0;                                  // too long -> garbage, restart
      }
    }

    vTaskDelay(pdMS_TO_TICKS(2));
  }
}

static void startBridge() {
  xTaskCreatePinnedToCore(bridgeTask, "bridge", 6144, NULL, 1, NULL, 0);
  Serial.println("Command bridge started (UDP 4210 <-> UART GPIO13/14)");
}
