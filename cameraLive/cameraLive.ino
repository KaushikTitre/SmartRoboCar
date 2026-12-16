#include "esp_camera.h"
#include "img_converters.h"
#include <WiFi.h>
#include <WebServer.h>
#include "command_bridge.h"   // ADDED: Wi-Fi (UDP) -> UART bridge to the Arduino Nano

const char *ssid = "Samsung";
const char *password = "kaushikt93";

WebServer server(80);

void handleStream() {
  WiFiClient client = server.client();
  client.print("HTTP/1.1 200 OK\r\n"
               "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n");

  while (client.connected()) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) break;

    uint8_t *jpg = NULL;
    size_t len = 0;
    bool ok = frame2jpg(fb, 60, &jpg, &len);
    esp_camera_fb_return(fb);
    if (!ok) break;

    client.printf("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", (unsigned)len);
    client.write(jpg, len);
    client.print("\r\n");
    free(jpg);
    delay(1);
  }
}

void setup() {
  Serial.begin(115200);

  camera_config_t c = {};
  c.pin_pwdn = 32;   c.pin_reset = -1;  c.pin_xclk = 0;
  c.pin_sccb_sda = 26;  c.pin_sccb_scl = 27;
  c.pin_d7 = 35; c.pin_d6 = 34; c.pin_d5 = 39; c.pin_d4 = 36;
  c.pin_d3 = 21; c.pin_d2 = 19; c.pin_d1 = 18; c.pin_d0 = 5;
  c.pin_vsync = 25;  c.pin_href = 23;   c.pin_pclk = 22;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;

  bool psram = psramFound();
  c.frame_size = psram ? FRAMESIZE_QVGA : FRAMESIZE_QQVGA;
  c.fb_location = psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.fb_count = psram ? 2 : 1;
  c.grab_mode = psram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;

  if (esp_camera_init(&c) != ESP_OK) {
    Serial.println("Camera init failed");
    return;
  }
  Serial.printf("PSRAM: %s\n", psram ? "yes" : "no");

  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  WiFi.setSleep(false);   // ADDED: no Wi-Fi power-save sleep -> steadier command latency
  // WiFi.setTxPower(WIFI_POWER_11dBm);   // optional: uncomment only if the board still resets when streaming
  startBridge();          // ADDED: starts the command bridge (UDP 4210 <-> UART GPIO13/14) in its own task

  server.on("/", handleStream);
  server.begin();
  Serial.print("\nOpen: http://");
  Serial.println(WiFi.localIP());
}

void loop() {
  server.handleClient();
}