// nano_robot.ino (v3)  --  Arduino Nano firmware for the Smart RoboCar
//
// What it does
//   * Drives 4 DC motors through an L298N (left pair on channel A, right pair on channel B).
//   * Reads 2 HC-SR04 ultrasonic sensors.
//   * Accepts text commands (one per line) from the ESP32-CAM bridge (SoftwareSerial D10/A0)
//     and from the USB Serial Monitor (9600 baud, "Newline") for bench testing:
//        CMD,S                  stop
//        CMD,M,<left>,<right>   wheel speeds -255..255  (+ = forward)   <- used by Python
//        CMD,F[,pwm]  CMD,L[,pwm]  CMD,R[,pwm]   simple forward / pivot-left / pivot-right (bench tests)
//     USB-only motor direction self-test (ignored if it comes from the ESP32):
//        TEST,L   spin ONLY the left  side forward for 1 s
//        TEST,R   spin ONLY the right side forward for 1 s
//   * SAFETY (highest priority first):
//        1. No valid command for CMD_TIMEOUT_MS  -> motors STOP.
//        2. Obstacle closer than STOP_CM         -> forward motion is blocked (pivot turns still allowed).
//        3. Unknown / corrupted command          -> ignored.
//        4. Speeds are clamped to +-MAX_PWM; a non-zero speed below MIN_PWM is raised to MIN_PWM.
//   * Sends status lines "S,<left_cm>,<right_cm>,<blocked>" to the ESP32 every 200 ms.
//     999 means "no echo" (nothing in range, or sensor not connected!).
//
// Sketch folder name must be the same as this file name (nano_robot/nano_robot.ino).

#include <SoftwareSerial.h>
#include <string.h>
#include <stdlib.h>

// ======================= PINS (unchanged from your working wiring) =======================
const uint8_t ENA = 5, IN1 = 7, IN2 = 8;      // LEFT  side motors (channel A)
const uint8_t ENB = 6, IN3 = 9, IN4 = 11;     // RIGHT side motors (channel B)
const uint8_t TRIG_L = 2, ECHO_L = 3;         // left  ultrasonic
const uint8_t TRIG_R = 4, ECHO_R = 12;        // right ultrasonic
const uint8_t ESP_RX_PIN = 10;                // Nano RECEIVES  <- ESP32 GPIO13 (TX)
const uint8_t ESP_TX_PIN = A0;                // Nano TRANSMITS -> voltage divider -> ESP32 GPIO14 (RX)

// ============================ TUNING (adjust on the day) ===========================
// DIRECTION (measured on this car): IN1 high = left forward, IN2 high = left backward (normal),
//                                   IN3 high = right BACKWARD, IN4 high = right FORWARD (reversed)
// so the RIGHT side must be inverted. Re-check with TEST,L and TEST,R (wheels lifted) after any rewiring.
const bool INVERT_LEFT  = false;
const bool INVERT_RIGHT = true;

const int  DEFAULT_PWM = 170;                 // speed for the simple CMD,F / CMD,L / CMD,R bench commands
const int  MIN_PWM = 90;                      // below this the TT motors only hum
const int  MAX_PWM = 255;
const int  TEST_PWM = 150;                    // speed used by TEST,L / TEST,R
const int  STOP_CM = 18;                      // block forward motion closer than this
const unsigned long CMD_TIMEOUT_MS  = 5000;    // stop if no valid command for this long
const unsigned long TEST_MS         = 1000;
const unsigned long SENSE_PERIOD_MS = 60;
const unsigned long TELE_PERIOD_MS  = 200;
const unsigned long DEBUG_PERIOD_MS = 500;
const int  NO_ECHO = 999;

SoftwareSerial esp(ESP_RX_PIN, ESP_TX_PIN);

int  wantL = 0, wantR = 0;                    // last requested wheel speeds
unsigned long lastCmdMs = 0;
int  testSide = 0;                            // 0 none, 1 left, 2 right
unsigned long testUntil = 0;
int  distL = NO_ECHO, distR = NO_ECHO, prevL = NO_ECHO, prevR = NO_ECHO;
bool blocked = false;
unsigned long lastSense = 0, lastTele = 0, lastDebug = 0;

struct LineBuf { char buf[28]; uint8_t len; };
LineBuf usbLine = {{0}, 0};
LineBuf espLine = {{0}, 0};

// ----------------------------------- motors -----------------------------------
// Low-level: left/right in -255..255, positive = forward. Applies MIN_PWM and the invert flags.
void drive(int left, int right) {
  if (left  != 0 && abs(left)  < MIN_PWM) left  = (left  > 0) ? MIN_PWM : -MIN_PWM;
  if (right != 0 && abs(right) < MIN_PWM) right = (right > 0) ? MIN_PWM : -MIN_PWM;
  left  = constrain(left,  -MAX_PWM, MAX_PWM);
  right = constrain(right, -MAX_PWM, MAX_PWM);
  if (INVERT_LEFT)  left  = -left;
  if (INVERT_RIGHT) right = -right;
  digitalWrite(IN1, left  > 0);  digitalWrite(IN2, left  < 0);
  digitalWrite(IN3, right > 0);  digitalWrite(IN4, right < 0);
  analogWrite(ENA, abs(left));
  analogWrite(ENB, abs(right));
}

void stopMotors() { drive(0, 0); }

// ---------------------------------- ultrasonic ----------------------------------
int readCm(uint8_t trig, uint8_t echo) {
  digitalWrite(trig, LOW);  delayMicroseconds(3);
  digitalWrite(trig, HIGH); delayMicroseconds(10);
  digitalWrite(trig, LOW);
  unsigned long t = pulseIn(echo, HIGH, 25000UL);   // 25 ms ~ 4 m
  if (t == 0) return NO_ECHO;
  int cm = (int)(t / 58UL);
  if (cm < 1) cm = 1;
  return cm;
}

void sense() {
  prevL = distL;  prevR = distR;
  distL = readCm(TRIG_L, ECHO_L);
  delay(15);                                   // let the first echo die out
  distR = readCm(TRIG_R, ECHO_R);
  // "blocked" if EITHER of the last 2 readings of EITHER sensor was too close
  int m = min(min(distL, prevL), min(distR, prevR));
  blocked = (m < STOP_CM);
}

// ----------------------------------- commands -----------------------------------
void setWant(int l, int r) {
  wantL = constrain(l, -MAX_PWM, MAX_PWM);
  wantR = constrain(r, -MAX_PWM, MAX_PWM);
  lastCmdMs = millis();
}

// Accepts only well-formed lines. Anything else is ignored (never moves the motors).
void handleLine(const char *s, bool fromUsb) {
  if (fromUsb && strncmp(s, "TEST,", 5) == 0 && s[6] == 0) {      // motor direction self-test (USB only)
    if (s[5] == 'L') { testSide = 1; testUntil = millis() + TEST_MS; }
    if (s[5] == 'R') { testSide = 2; testUntil = millis() + TEST_MS; }
    return;
  }
  if (strncmp(s, "CMD,", 4) != 0) return;
  const char *p = s + 4;
  char c = p[0];
  if (c == 'S' && p[1] == 0) { setWant(0, 0); return; }
  if (c == 'M' && p[1] == ',') {                                   // CMD,M,<left>,<right>
    const char *a = p + 2;
    const char *comma = strchr(a, ',');
    if (comma == NULL) return;
    setWant(atoi(a), atoi(comma + 1));
    return;
  }
  if (c == 'F' || c == 'L' || c == 'R') {                          // CMD,F[,pwm]
    int pwm = DEFAULT_PWM;
    if (p[1] == ',') pwm = constrain(atoi(p + 2), 0, MAX_PWM);
    else if (p[1] != 0) return;
    if (c == 'F') setWant(pwm, pwm);
    if (c == 'L') setWant(-pwm, pwm);
    if (c == 'R') setWant(pwm, -pwm);
  }
}

void feed(LineBuf &lb, char ch, bool fromUsb) {
  if (ch == '\n' || ch == '\r') {
    if (lb.len) { lb.buf[lb.len] = 0; handleLine(lb.buf, fromUsb); }
    lb.len = 0;
  } else if (lb.len < sizeof(lb.buf) - 1) {
    lb.buf[lb.len++] = ch;
  } else {
    lb.len = 0;                                // overflow -> discard garbage
  }
}

void applyMotion() {
  if (testSide != 0) {                         // bench self-test has priority for TEST_MS
    if (millis() < testUntil) {
      drive(testSide == 1 ? TEST_PWM : 0, testSide == 2 ? TEST_PWM : 0);
      return;
    }
    testSide = 0;
    stopMotors();
  }
  bool fresh = (millis() - lastCmdMs) < CMD_TIMEOUT_MS;
  if (!fresh) { stopMotors(); return; }        // watchdog
  // Net-forward motion is blocked by the ultrasonic sensors. Pivot turns (left + right <= 0) stay allowed.
  if (blocked && (wantL + wantR) > 0) { stopMotors(); return; }
  drive(wantL, wantR);
}

// ------------------------------------ setup/loop ------------------------------------
void setup() {
  uint8_t outs[] = {ENA, IN1, IN2, ENB, IN3, IN4, TRIG_L, TRIG_R};
  for (uint8_t i = 0; i < sizeof(outs); i++) pinMode(outs[i], OUTPUT);
  pinMode(ECHO_L, INPUT);
  pinMode(ECHO_R, INPUT);
  stopMotors();
  Serial.begin(9600);
  esp.begin(9600);
  lastCmdMs = millis();
  Serial.println(F("nano_robot v3 ready. Bench: CMD,M,150,150  CMD,S  TEST,L  TEST,R  (Newline)."));
}

void loop() {
  while (Serial.available()) feed(usbLine, (char)Serial.read(), true);
  while (esp.available())    feed(espLine, (char)esp.read(), false);

  unsigned long now = millis();
  if (now - lastSense >= SENSE_PERIOD_MS) { lastSense = now; sense(); }

  applyMotion();

  now = millis();
  if (now - lastTele >= TELE_PERIOD_MS) {
    lastTele = now;
    esp.print("S,"); esp.print(distL); esp.print(','); esp.print(distR);
    esp.print(','); esp.print(blocked ? 1 : 0); esp.print('\n');
  }
  if (now - lastDebug >= DEBUG_PERIOD_MS) {
    lastDebug = now;
    Serial.print("want L="); Serial.print(wantL);
    Serial.print(" R="); Serial.print(wantR);
    Serial.print(" | sonar L="); Serial.print(distL);
    Serial.print(" R="); Serial.print(distR);
    Serial.print(" blocked="); Serial.println(blocked ? 1 : 0);
  }
}
