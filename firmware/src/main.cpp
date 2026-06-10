// =============================================================================
// Mobile Environmental Sensor Node — field firmware
//
// Hardware:
//   FireBeetle ESP32-E (DFR0654)
//   Bosch BME680 environmental sensor (I2C @ 0x76 or 0x77)
//   u-blox NEO-M9N GNSS receiver (I2C @ 0x42, SparkFun Qwiic breakout)
//   microSD card breakout on SPI (CS = GPIO 26)
//   2400 mAh single-cell LiPo on PH2.0 socket (when available)
//
// Architecture:
//   • Single I2C bus shared by both sensors (SDA = GPIO 21, SCL = GPIO 22)
//   • GPS-paced 1 Hz sampling loop, with millis()-based fallback when GNSS
//     has no fix yet (indoors / no antenna).
//   • SensorRecord struct is the single source of truth — every output
//     channel (Serial CSV, debug print, SD log, AWS publish) reads from it.
//   • WiFi geolocation via Google Geolocation API as positioning fallback
//     when GNSS fix unavailable.
//
// This firmware implements the field prototype used in the thesis: sensor
// sampling, GNSS geotagging, local CSV logging, WiFi geolocation fallback,
// and MQTT/TLS telemetry publishing to AWS IoT Core.
// =============================================================================

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <math.h>

#include <SparkFun_u-blox_GNSS_v3.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME680.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include <PubSubClient.h>

#include <FS.h>
#include <SD.h>
#include <SPI.h>

// WiFiClientSecure.h is already included for the geolocation API — same client
// type works for MQTT-over-TLS, just a different port and protocol.

#include "secrets.h"

// MQTT client uses its own TLS client instance (independent from the geo
// API's, since we want the persistent connection to stay open across
// sample cycles rather than being torn down per request).
WiFiClientSecure g_awsClient;
PubSubClient     g_mqttClient(g_awsClient);

uint32_t g_lastMqttReconnectAttemptMs = 0;
constexpr uint32_t MQTT_RECONNECT_INTERVAL_MS = 5000;

constexpr const char* GEO_HOST =
    "https://www.googleapis.com/geolocation/v1/geolocate?key=";

// ===================== PIN ASSIGNMENTS =====================
// I2C bus: shared by BME680 and NEO-M9N (no address conflict; BME680 at
// 0x76/0x77, u-blox at 0x42).
constexpr uint8_t PIN_I2C_SDA   = 21;
constexpr uint8_t PIN_I2C_SCL   = 22;

// SPI bus for SD card module.
constexpr uint8_t PIN_SD_CS     = 26;   // moved from GPIO 5 (not broken out
                                        // on FireBeetle ESP32-E)
constexpr uint8_t PIN_SD_SCK    = 18;
constexpr uint8_t PIN_SD_MISO   = 19;
constexpr uint8_t PIN_SD_MOSI   = 23;

// Battery voltage divider input. Verify against your specific FireBeetle
// silkscreen — DFRobot has used different ADC pins across board revisions.
// On most V1.0 boards the divider is on GPIO 35 (input-only, ADC1_CH7).
constexpr uint8_t PIN_VBAT_ADC  = 35;

// ===================== TIMING / CONFIG =====================
constexpr uint32_t LOG_INTERVAL_MS         = 1000;   // 1 Hz target rate
constexpr uint32_t WIFI_GEO_REFRESH_MS     = 30000;  // refresh every 30 s
constexpr uint32_t GNSS_TIMEOUT_MS         = 50;     // getPVT poll window
constexpr int      I2C_CLOCK_HZ            = 400000; // 400 kHz fast mode
constexpr float    VBAT_DIVIDER_RATIO      = 2.0f;   // 100k/100k voltage divider

// ===================== SD CONFIG =====================
// Robust mode: do not keep the SD file open for the whole survey.
// Each sample opens, appends one complete row, flushes, and closes.
constexpr uint32_t SD_LOG_OPEN_TIMEOUT_MS = 120000;   // open after 2 min if no GNSS
constexpr uint32_t SD_STATUS_INTERVAL_MS  = 30000;    // status print every 30 s
constexpr uint32_t SD_SPI_FREQ_HZ         = 1000000;  // conservative; was 4 MHz

bool      g_sdReady       = false;
bool      g_logFileOpen   = false;   // means "log path created", not "file handle open"
String    g_logPath       = "";

uint32_t  g_sdRowsWritten = 0;
uint32_t  g_sdWriteOk     = 0;
uint32_t  g_sdWriteFail   = 0;
uint32_t  g_lastSdStatusMs = 0;

// ===================== SENSOR RECORD =====================
// Single source of truth for one sample. NAN signals "no valid reading"
// for floats; -1 signals "no valid reading" for integer fields. This makes
// the distinction between "zero" and "missing" unambiguous downstream.
struct SensorRecord {
  // ── Time ──
  uint32_t timestampMs;       // ESP32 millis() — monotonic since boot
  String   timestampUTC;      // ISO-8601 from GNSS (e.g. "2026-05-09T03:42:17Z")

  // ── GNSS ──
  bool   gnssFixValid;        // true if 3D fix
  uint8_t gnssFixType;        // 0=none, 2=2D, 3=3D, 4=GNSS+DR, 5=time-only
  double gnssLat;             // decimal degrees
  double gnssLon;             // decimal degrees
  float  gnssAltitudeM;       // metres above ellipsoid
  uint8_t gnssSatellites;     // satellites in view used in solution
  float  gnssHdop;            // horizontal dilution of precision
  float  gnssSpeedMps;        // ground speed, m/s
  float  gnssHeadingDeg;      // course over ground, degrees

  // ── WiFi geolocation fallback ──
  bool   wifiGeoValid;
  double wifiGeoLat;
  double wifiGeoLon;
  float  wifiGeoAccuracyM;
  uint32_t wifiGeoAgeS;       // seconds since this fix was obtained

  // ── BME680 ──
  bool  bmeValid;
  float bmeTempC;
  float bmeHumidityPct;
  float bmePressureHpa;
  float bmeGasOhm;

  // ── ESP32 housekeeping ──
  int   wifiRssiDbm;          // -127 = not connected
  float vbatV;                // measured battery voltage (NAN if not measurable)
};

// ===================== GLOBALS =====================
SFE_UBLOX_GNSS  gnss;
Adafruit_BME680 bme;

uint8_t  g_bmeAddress = 0x77;       // resolved at startup by I2C scan
bool     g_bmeReady   = false;
bool     g_gnssReady  = false;

uint32_t g_lastLogMs        = 0;
uint32_t g_lastWifiGeoMs    = 0;

struct WifiFixCache {
  bool   valid = false;
  double lat   = NAN;
  double lon   = NAN;
  float  accuracyM = NAN;
  uint32_t obtainedMs = 0;
} g_wifiFix;

// CSV header — column names match the schema agreed in Task 4.
const char* CSV_HEADER =
  "timestamp_utc,timestamp_ms,fix_type,latitude,longitude,altitude_m,"
  "satellites,hdop,speed_mps,heading_deg,"
  "temperature_c,humidity_pct,pressure_hpa,gas_ohm,"
  "wifi_geo_valid,wifi_geo_lat,wifi_geo_lon,wifi_geo_accuracy_m,wifi_geo_age_s,"
  "wifi_rssi_dbm,vbat_v";

// ===================== HELPERS =====================

// Convert float to CSV-safe string. NAN becomes empty so downstream
// pandas/numpy parsers see the cell as missing rather than the literal "nan".
String floatStr(float v, unsigned int decimals = 2) {
  if (isnan(v)) return "";
  return String(v, decimals);
}

String doubleStr(double v, unsigned int decimals = 6) {
  if (isnan(v)) return "";
  return String(v, decimals);
}
String intStr(int v) {
  if (v < 0) return "";
  return String(v);
}

// ===================== I2C BUS SCAN =====================
// Diagnostic: prints every I2C address that responds. Run at startup so
// the user sees a definitive list of what's actually on the bus before
// any drivers are loaded. Resolves BME680 address ambiguity (0x76 vs 0x77).
void scanI2CBus() {
  Serial.println(F("[I2C] Scanning bus 0x03..0x77 ..."));
  uint8_t found = 0;
  for (uint8_t addr = 0x03; addr <= 0x77; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("[I2C]   found device at 0x%02X", addr);
      if (addr == 0x42)             Serial.print("  (likely u-blox GNSS)");
      else if (addr == 0x76)        Serial.print("  (likely BME680, SDO=GND)");
      else if (addr == 0x77)        Serial.print("  (likely BME680, SDO=VCC)");
      Serial.println();
      // Latch BME680 address based on what we see.
      if (addr == 0x76 || addr == 0x77) g_bmeAddress = addr;
      found++;
    }
  }
  if (found == 0) {
    Serial.println(F("[I2C] !! No devices found. Check SDA/SCL/3V3/GND wiring."));
  } else {
    Serial.printf("[I2C] Scan complete — %u device(s) responding.\n", found);
  }
}

// ===================== BME680 SETUP =====================
void setupBME680() {
  Serial.printf("[BME] initialising at 0x%02X...\n", g_bmeAddress);
  if (!bme.begin(g_bmeAddress)) {
    Serial.println(F("[BME] !! begin() failed. Sensor will be marked invalid."));
    g_bmeReady = false;
    return;
  }
  // Configuration values from Task 4. See thesis Ch.3 sampling subsection
  // for justification.
  bme.setTemperatureOversampling(BME680_OS_8X);
  bme.setHumidityOversampling(BME680_OS_2X);
  bme.setPressureOversampling(BME680_OS_4X);
  bme.setIIRFilterSize(BME680_FILTER_SIZE_3);
  bme.setGasHeater(320, 150);   // 320 °C for 150 ms
  g_bmeReady = true;
  Serial.println(F("[BME] ready."));
}

// ===================== GNSS SETUP =====================
void setupGNSS() {
  Serial.println(F("[GNSS] initialising u-blox at 0x42..."));
  if (!gnss.begin(Wire)) {
    Serial.println(F("[GNSS] !! begin() failed. Receiver will be marked invalid."));
    g_gnssReady = false;
    return;
  }
  // Disable NMEA, use UBX exclusively. Saves bus time and is easier to parse.
  gnss.setI2COutput(COM_TYPE_UBX);
  gnss.setNavigationFrequency(1);            // 1 Hz, per Task 4
  gnss.setDynamicModel(DYN_MODEL_PORTABLE);  // pedestrian/handheld profile
  gnss.setAutoPVT(true);                     // automatic PVT updates
  gnss.saveConfiguration();                  // persist across power cycles
  g_gnssReady = true;
  Serial.println(F("[GNSS] ready (1 Hz, portable dynamic model)."));
}

// Open a per-run log file with a timestamp-based name. Called from loop()
// once the first GNSS fix arrives (preferred) or after a 2-minute timeout
// (fallback for indoor/no-antenna runs).
//
// File naming:
//   /log_20260524_103015.csv  if GNSS has time
//   /log_boot_NNNNNNN.csv     if no GNSS lock by timeout (NNNNNNN = millis())
void openLogFile() {
  if (g_logFileOpen || !g_sdReady) return;

  char filename[40];

  if (gnss.getTimeValid() && gnss.getDateValid()) {
    snprintf(filename, sizeof(filename),
             "/log_%04u%02u%02u_%02u%02u%02u.csv",
             gnss.getYear(), gnss.getMonth(),  gnss.getDay(),
             gnss.getHour(), gnss.getMinute(), gnss.getSecond());
  } else {
    snprintf(filename, sizeof(filename),
             "/log_boot_%07lu.csv", (unsigned long)millis());
  }

  g_logPath = String(filename);

  Serial.printf("[SD] creating log file: %s\n", g_logPath.c_str());

  File f = SD.open(g_logPath.c_str(), FILE_WRITE);
  if (!f) {
    Serial.printf("[SD] !! failed to create %s\n", g_logPath.c_str());
    g_sdReady = false;
    return;
  }

  size_t expected = strlen(CSV_HEADER) + 1;
  size_t written = 0;
  written += f.write((const uint8_t*)CSV_HEADER, strlen(CSV_HEADER));
  written += f.write((uint8_t)'\n');
  f.flush();
  uint32_t sizeAfterHeader = f.size();
  f.close();

  if (written != expected) {
    Serial.printf("[SD] !! header write incomplete: wrote %u/%u bytes\n",
                  (unsigned)written, (unsigned)expected);
    g_sdReady = false;
    return;
  }

  g_logFileOpen = true;
  g_sdRowsWritten = 0;
  g_sdWriteOk = 0;
  g_sdWriteFail = 0;
  g_lastSdStatusMs = millis();

  Serial.printf("[SD] log file ready: %s, size=%lu bytes\n",
                g_logPath.c_str(), (unsigned long)sizeAfterHeader);
}

void setupSD() {
  Serial.println(F("[SD] initialising..."));

  // Explicit SPI pin mapping for FireBeetle ESP32-E.
  SPI.begin(PIN_SD_SCK, PIN_SD_MISO, PIN_SD_MOSI, PIN_SD_CS);

  g_sdReady = false;

  for (uint8_t attempt = 1; attempt <= 3; attempt++) {
    Serial.printf("[SD] mount attempt %u/3...\n", attempt);

    if (SD.begin(PIN_SD_CS, SPI, SD_SPI_FREQ_HZ)) {
      g_sdReady = true;
      break;
    }

    delay(300);
  }

  if (!g_sdReady) {
    Serial.println(F("[SD] !! mount failed after retries."));
    Serial.println(F("[SD]    Check card insertion, FAT32 format, wiring, and power."));
    return;
  }

  uint8_t cardType = SD.cardType();
  if (cardType == CARD_NONE) {
    Serial.println(F("[SD] !! card type = NONE — wiring/card detect fault."));
    g_sdReady = false;
    return;
  }

  const char* typeStr =
      cardType == CARD_MMC  ? "MMC"  :
      cardType == CARD_SD   ? "SDSC" :
      cardType == CARD_SDHC ? "SDHC" : "UNKNOWN";

  uint64_t sizeMB = SD.cardSize() / (1024ULL * 1024ULL);
  Serial.printf("[SD] card type=%s, size=%llu MB\n", typeStr, sizeMB);

  Serial.println(F("[SD] ready; log file will be created on first GNSS time or timeout."));
}

void setupMQTT() {
  Serial.println(F("[MQTT] configuring TLS credentials..."));

  Serial.print(F("[MQTT] endpoint = "));
  Serial.println(AWS_IOT_ENDPOINT);

  Serial.print(F("[MQTT] client_id = "));
  Serial.println(AWS_IOT_CLIENT_ID);

  Serial.print(F("[MQTT] topic = "));
  Serial.println(AWS_IOT_TOPIC);

  g_awsClient.setCACert(AWS_CERT_CA);
  g_awsClient.setCertificate(AWS_CERT_CRT);
  g_awsClient.setPrivateKey(AWS_CERT_PRIVATE);

  g_mqttClient.setServer(AWS_IOT_ENDPOINT, 8883);
  g_mqttClient.setBufferSize(512);

  Serial.println(F("[MQTT] client configured, will connect on first publish."));
}

// Non-blocking reconnect attempt. Called from publishMQTT() when the connection
// is down. Respects MQTT_RECONNECT_INTERVAL_MS so we don't hammer AWS during
// outages. Returns true if connected after this call.
bool ensureMqttConnected() {
  if (g_mqttClient.connected()) return true;

  if (millis() - g_lastMqttReconnectAttemptMs < MQTT_RECONNECT_INTERVAL_MS) {
    return false;  // rate-limited; try again later
  }
  g_lastMqttReconnectAttemptMs = millis();

  Serial.print(F("[MQTT] connecting to AWS IoT Core..."));
  if (g_mqttClient.connect(AWS_IOT_CLIENT_ID)) {
    Serial.println(F(" connected."));
    return true;
  }
  Serial.printf(" failed, state=%d (see PubSubClient state codes).\n",
                g_mqttClient.state());
  return false;
}

// ===================== WIFI SETUP =====================
void setupWiFi() {
  Serial.printf("[WIFI] connecting to %s...\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t startMs = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startMs < 15000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WIFI] connected, RSSI=%d dBm, IP=%s\n",
                  WiFi.RSSI(), WiFi.localIP().toString().c_str());
  } else {
    Serial.println(F("[WIFI] !! connection failed. Geolocation fallback will not work."));
  }
}

// ===================== READ HELPERS =====================

// Read battery voltage. The FireBeetle has a 100k/100k divider on a known
// ADC pin. Returns NAN if the reading looks implausible (board variant
// with no divider, or USB-only operation).
float readBatteryVoltage() {
  int raw = analogRead(PIN_VBAT_ADC);
  if (raw < 100 || raw > 4095) return NAN;
  // 3.3 V reference, 12-bit ADC, divider doubles the input.
  float v = ((float)raw / 4095.0f) * 3.3f * VBAT_DIVIDER_RATIO;
  // Sanity bracket: a healthy single-cell LiPo reads 3.0–4.25 V.
  if (v < 2.5f || v > 4.5f) return NAN;
  return v;
}

// Build an ISO-8601 UTC timestamp string from the GNSS time fields.
// Returns empty string when the receiver hasn't yet locked time.
String formatGnssTimestamp() {
  if (!gnss.getDateValid() || !gnss.getTimeValid()) return "";
  char buf[24];
  snprintf(buf, sizeof(buf), "%04u-%02u-%02uT%02u:%02u:%02uZ",
           gnss.getYear(), gnss.getMonth(),  gnss.getDay(),
           gnss.getHour(), gnss.getMinute(), gnss.getSecond());
  return String(buf);
}

// Refresh the WiFi geolocation cache via the Google Geolocation API.
// Builds the wifiAccessPoints JSON body from a fresh WiFi scan, POSTs it
// over HTTPS (TLS cert validation skipped via setInsecure() for now), and
// parses the response with ArduinoJson. Rate-limited via WIFI_GEO_REFRESH_MS.
void updateWifiGeolocation(bool gnssFixValid) {
  static bool firstCall = true;

  if (gnssFixValid)                  return;
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println(F("[GEO] skip: WiFi not connected."));
    return;
  }
  if (!firstCall && (millis() - g_lastWifiGeoMs < WIFI_GEO_REFRESH_MS)) {
    return;
  }
  firstCall = false;
  g_lastWifiGeoMs = millis();

  const char* key = GOOGLE_GEO_API_KEY;
  if (strlen(key) < 20 || strstr(key, "YOUR_") != nullptr) {
    Serial.println(F("[GEO] !! API key looks like a placeholder. "
                     "Check include/secrets.h."));
    return;
  }

  // ── Build wifiAccessPoints JSON body from a fresh scan ──
  int networkCount = WiFi.scanNetworks();
  Serial.printf("[GEO] %d WiFi networks visible\n", networkCount);
  if (networkCount < 2) {
    Serial.println(F("[GEO] skip: need >=2 APs for triangulation."));
    return;
  }

  JsonDocument reqDoc;
  reqDoc["considerIp"] = false;
  JsonArray aps = reqDoc["wifiAccessPoints"].to<JsonArray>();
  for (int i = 0; i < networkCount; i++) {
    String bssid = WiFi.BSSIDstr(i);
    if (bssid.length() == 0) continue;
    JsonObject ap = aps.add<JsonObject>();
    ap["macAddress"]     = bssid;
    ap["signalStrength"] = WiFi.RSSI(i);
    ap["channel"]        = WiFi.channel(i);
  }
  String requestBody;
  serializeJson(reqDoc, requestBody);

  // ── HTTPS POST ──
  String url = String(GEO_HOST) + key;
  WiFiClientSecure client;
  client.setInsecure();        // skip cert validation for WiFi geolocation request

  HTTPClient https;
  if (!https.begin(client, url)) {
    Serial.println(F("[GEO] !! https.begin() failed."));
    return;
  }
  https.addHeader("Content-Type", "application/json");

  Serial.println(F("[GEO] querying Google Geolocation API..."));
  uint32_t t0 = millis();
  int httpCode = https.POST(requestBody);
  uint32_t dt = millis() - t0;
  Serial.printf("[GEO]   HTTP %d, %lu ms\n", httpCode, (unsigned long)dt);

  if (httpCode <= 0) {
    Serial.printf("[GEO] !! POST failed: %s\n",
                  https.errorToString(httpCode).c_str());
    https.end();
    return;
  }

  String response = https.getString();
  https.end();

  // ── Parse response ──
  JsonDocument resDoc;
  DeserializationError err = deserializeJson(resDoc, response);
  if (err) {
    Serial.printf("[GEO] !! JSON parse failed: %s\n", err.c_str());
    Serial.printf("[GEO]   raw: %s\n", response.c_str());
    return;
  }

  if (!resDoc["location"].is<JsonObject>()) {
    Serial.println(F("[GEO] !! response has no 'location' object."));
    Serial.printf("[GEO]   raw: %s\n", response.c_str());
    return;
  }

  g_wifiFix.valid      = true;
  g_wifiFix.lat        = resDoc["location"]["lat"] | 0.0;
  g_wifiFix.lon        = resDoc["location"]["lng"] | 0.0;
  g_wifiFix.accuracyM  = resDoc["accuracy"] | 0.0f;
  g_wifiFix.obtainedMs = millis();
  Serial.printf("[GEO] fix: %.6f,%.6f  (accuracy %.0f m)\n",
                g_wifiFix.lat, g_wifiFix.lon, g_wifiFix.accuracyM);
}

// ===================== RECORD CONSTRUCTION =====================
// Single point of truth — every output channel reads from this struct.
SensorRecord buildRecord() {
  SensorRecord r{};

  // Time
  r.timestampMs  = millis();
  r.timestampUTC = formatGnssTimestamp();

  // GNSS
  if (g_gnssReady) {
    r.gnssFixType    = gnss.getFixType();
    r.gnssFixValid   = (r.gnssFixType >= 3);
    r.gnssLat        = r.gnssFixValid ? gnss.getLatitude()  / 1e7 : NAN;
    r.gnssLon        = r.gnssFixValid ? gnss.getLongitude() / 1e7 : NAN;
    r.gnssAltitudeM  = r.gnssFixValid ? gnss.getAltitude()  / 1000.0f : NAN;
    r.gnssSatellites = gnss.getSIV();
    r.gnssHdop       = gnss.getHorizontalDOP() / 100.0f;
    r.gnssSpeedMps   = r.gnssFixValid ? gnss.getGroundSpeed() / 1000.0f : NAN;
    r.gnssHeadingDeg = r.gnssFixValid ? gnss.getHeading()     / 1e5    : NAN;
  } else {
    r.gnssFixValid = false;
    r.gnssFixType  = 0;
    r.gnssLat = r.gnssLon = NAN;
    r.gnssAltitudeM = r.gnssHdop = r.gnssSpeedMps = r.gnssHeadingDeg = NAN;
    r.gnssSatellites = 0;
  }

  // WiFi geolocation cache
  r.wifiGeoValid     = g_wifiFix.valid;
  r.wifiGeoLat       = g_wifiFix.valid ? g_wifiFix.lat       : NAN;
  r.wifiGeoLon       = g_wifiFix.valid ? g_wifiFix.lon       : NAN;
  r.wifiGeoAccuracyM = g_wifiFix.valid ? g_wifiFix.accuracyM : NAN;
  r.wifiGeoAgeS      = g_wifiFix.valid
                          ? (millis() - g_wifiFix.obtainedMs) / 1000U
                          : 0;

  // BME680 — performReading() blocks ~200 ms for the full T/RH/P/gas cycle.
  r.bmeValid = false;
  r.bmeTempC = r.bmeHumidityPct = r.bmePressureHpa = r.bmeGasOhm = NAN;
  if (g_bmeReady && bme.performReading()) {
    r.bmeTempC       = bme.temperature;
    r.bmeHumidityPct = bme.humidity;
    r.bmePressureHpa = bme.pressure / 100.0f;
    r.bmeGasOhm      = bme.gas_resistance;
    r.bmeValid       = true;
  }

  // Housekeeping
  r.wifiRssiDbm = (WiFi.status() == WL_CONNECTED) ? WiFi.RSSI() : -127;
  r.vbatV       = readBatteryVoltage();

  return r;
}

// ===================== OUTPUT =====================

String formatCSV(const SensorRecord& r) {
  String line;
  line.reserve(256);
  line += r.timestampUTC; line += ',';
  line += String(r.timestampMs); line += ',';
  line += String(r.gnssFixType); line += ',';
  line += doubleStr(r.gnssLat); line += ',';
  line += doubleStr(r.gnssLon); line += ',';
  line += floatStr(r.gnssAltitudeM, 1); line += ',';
  line += intStr(r.gnssSatellites); line += ',';
  line += floatStr(r.gnssHdop, 2); line += ',';
  line += floatStr(r.gnssSpeedMps, 2); line += ',';
  line += floatStr(r.gnssHeadingDeg, 1); line += ',';
  line += floatStr(r.bmeTempC, 2); line += ',';
  line += floatStr(r.bmeHumidityPct, 2); line += ',';
  line += floatStr(r.bmePressureHpa, 2); line += ',';
  line += floatStr(r.bmeGasOhm, 0); line += ',';
  line += (r.wifiGeoValid ? '1' : '0'); line += ',';
  line += doubleStr(r.wifiGeoLat); line += ',';
  line += doubleStr(r.wifiGeoLon); line += ',';
  line += floatStr(r.wifiGeoAccuracyM, 0); line += ',';
  line += String(r.wifiGeoAgeS); line += ',';
  line += String(r.wifiRssiDbm); line += ',';
  line += floatStr(r.vbatV, 3);
  return line;
}

void printDebug(const SensorRecord& r) {
  Serial.println(F("--------------------------------------"));
  Serial.printf("  t_ms = %lu", (unsigned long)r.timestampMs);
  if (r.timestampUTC.length()) Serial.printf("   utc = %s", r.timestampUTC.c_str());
  Serial.println();

  if (r.gnssFixValid) {
    Serial.printf("  GNSS  3D fix  sats=%u  hdop=%.2f\n",
                  r.gnssSatellites, r.gnssHdop);
    Serial.printf("        lat=%.6f  lon=%.6f  alt=%.1f m\n",
                  r.gnssLat, r.gnssLon, r.gnssAltitudeM);
    Serial.printf("        speed=%.2f m/s  heading=%.1f deg\n",
                  r.gnssSpeedMps, r.gnssHeadingDeg);
  } else {
    Serial.printf("  GNSS  no fix (type=%u, sats=%u)\n",
                  r.gnssFixType, r.gnssSatellites);
  }

  if (r.wifiGeoValid) {
    Serial.printf("  GEO   wifi: lat=%.6f  lon=%.6f  ±%.0f m  (%lu s old)\n",
                  r.wifiGeoLat, r.wifiGeoLon, r.wifiGeoAccuracyM,
                  (unsigned long)r.wifiGeoAgeS);
  }

  if (r.bmeValid) {
    Serial.printf("  BME   T=%.2f C  RH=%.2f %%  P=%.2f hPa  gas=%.0f ohm\n",
                  r.bmeTempC, r.bmeHumidityPct, r.bmePressureHpa, r.bmeGasOhm);
  } else {
    Serial.println(F("  BME   read failed"));
  }

  Serial.printf("  HK    rssi=%d dBm   vbat=", r.wifiRssiDbm);
  if (isnan(r.vbatV)) Serial.println(F("n/a (USB-powered or no divider)"));
  else                Serial.printf("%.3f V\n", r.vbatV);
}
 
// ===== Output adapters: SD logging and AWS MQTT publish =====
void logToSD(const SensorRecord& r) {
  if (!g_sdReady) return;

  // Defer-open the log file: prefer GNSS timestamped filename.
  if (!g_logFileOpen) {
    bool gnssReady = gnss.getTimeValid() && gnss.getDateValid();
    bool timeoutHit = (millis() > SD_LOG_OPEN_TIMEOUT_MS);

    if (gnssReady || timeoutHit) {
      openLogFile();
    }

    if (!g_logFileOpen) return;
  }

  String line = formatCSV(r);

  File f = SD.open(g_logPath.c_str(), FILE_APPEND);
  if (!f) {
    g_sdWriteFail++;
    Serial.printf("[SD] !! append open failed: %s  fail=%lu\n",
                  g_logPath.c_str(), (unsigned long)g_sdWriteFail);
    return;
  }

  const size_t expected = line.length() + 1;  // line + '\n'
  size_t written = 0;

  written += f.write((const uint8_t*)line.c_str(), line.length());
  written += f.write((uint8_t)'\n');

  f.flush();
  uint32_t fileSize = f.size();
  f.close();

  if (written != expected) {
    g_sdWriteFail++;
    Serial.printf("[SD] !! partial write: wrote %u/%u bytes  fail=%lu\n",
                  (unsigned)written, (unsigned)expected,
                  (unsigned long)g_sdWriteFail);
    return;
  }

  g_sdRowsWritten++;
  g_sdWriteOk++;

  if (millis() - g_lastSdStatusMs >= SD_STATUS_INTERVAL_MS) {
    g_lastSdStatusMs = millis();

    Serial.printf("[SD] status: rows=%lu ok=%lu fail=%lu size=%lu path=%s\n",
                  (unsigned long)g_sdRowsWritten,
                  (unsigned long)g_sdWriteOk,
                  (unsigned long)g_sdWriteFail,
                  (unsigned long)fileSize,
                  g_logPath.c_str());
  }
}

void publishMQTT(const SensorRecord& r) {
  if (WiFi.status() != WL_CONNECTED) return;
  if (!ensureMqttConnected())        return;

  // Build the JSON payload. Field names match the schema agreed in Task 5;
  // we omit fields that are NaN to keep the payload small.
  JsonDocument doc;
  doc["device_id"] = AWS_IOT_CLIENT_ID;
  if (r.timestampUTC.length()) doc["ts"] = r.timestampUTC;
  doc["ts_ms"] = r.timestampMs;

  // GNSS block — only populate if fix is valid.
  if (r.gnssFixValid) {
    doc["lat"]      = r.gnssLat;
    doc["lon"]      = r.gnssLon;
    doc["alt_m"]    = r.gnssAltitudeM;
    doc["fix"]      = r.gnssFixType;
    doc["sats"]     = r.gnssSatellites;
    doc["hdop"]     = r.gnssHdop;
  }

  // WiFi geolocation fallback.
  if (r.wifiGeoValid) {
    doc["wifi_lat"]  = r.wifiGeoLat;
    doc["wifi_lon"]  = r.wifiGeoLon;
    doc["wifi_acc"]  = r.wifiGeoAccuracyM;
    doc["wifi_age"]  = r.wifiGeoAgeS;
  }

  // BME680.
  if (r.bmeValid) {
    doc["t_c"]      = r.bmeTempC;
    doc["rh_pct"]   = r.bmeHumidityPct;
    doc["p_hpa"]    = r.bmePressureHpa;
    doc["gas_ohm"]  = r.bmeGasOhm;
  }

  // Housekeeping.
  doc["rssi_dbm"] = r.wifiRssiDbm;
  if (!isnan(r.vbatV)) doc["vbat_v"] = r.vbatV;

char payload[512];
size_t n = serializeJson(doc, payload, sizeof(payload));

if (n == 0 || n >= sizeof(payload)) {
  Serial.printf("[MQTT] payload serialization failed or too large: %u bytes\n",
                (unsigned)n);
  return;
}

bool ok = g_mqttClient.publish(
  AWS_IOT_TOPIC,
  reinterpret_cast<const uint8_t*>(payload),
  static_cast<unsigned int>(n),
  false
);

Serial.printf("[MQTT] publish to '%s' (%u bytes): %s\n",
              AWS_IOT_TOPIC, (unsigned)n, ok ? "OK" : "FAIL");

g_mqttClient.loop();
delay(100);
g_mqttClient.loop();

Serial.printf("[MQTT] connected after publish = %s, state=%d\n",
              g_mqttClient.connected() ? "YES" : "NO",
              g_mqttClient.state());
}

// ===================== ORCHESTRATION =====================

void emitOneSample() {
  SensorRecord r = buildRecord();

  // Primary serial output plus the two field data sinks: SD and MQTT.
  Serial.println(formatCSV(r));

  // Human-readable dump. Useful during development; comment out the call
  // (not the function) in production to save Serial bandwidth.
  printDebug(r);

  logToSD(r);
  publishMQTT(r);

  // Refresh WiFi geolocation if we don't have a GNSS fix.
  updateWifiGeolocation(r.gnssFixValid);
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println();
  Serial.println(F("================================================"));
  Serial.println(F("  Mobile Environmental Sensor Node — Field Firmware"));
  Serial.println(F("================================================"));

  // I2C first, before any sensor drivers.
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(I2C_CLOCK_HZ);
  scanI2CBus();

  setupBME680();
  setupGNSS();
  setupWiFi();
  setupSD();
  setupMQTT();

  Serial.println();
  Serial.println(CSV_HEADER);
}

void loop() {
  g_mqttClient.loop();
  // GPS-paced master clock per Task 4. getPVT() returns true when a new
  // navigation solution has just arrived. When it does, we use that as
  // the 1 Hz tick. When the receiver has no antenna or no fix yet, fall
  // back to a millis() timer so the rest of the pipeline still runs and
  // we can still bench-test indoors.
  bool gnssTick = false;
  if (g_gnssReady) {
    gnssTick = gnss.getPVT(GNSS_TIMEOUT_MS);
  }

  bool timerTick = (millis() - g_lastLogMs >= LOG_INTERVAL_MS);

  if (gnssTick || timerTick) {
    g_lastLogMs = millis();
    emitOneSample();
  }
}
