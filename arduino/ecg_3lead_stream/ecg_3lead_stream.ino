// Smart & Portable 3-Lead ECG Streamer
// Board: Arduino Duemilanove / Diecimila (or Uno/Nano)
// Streams CSV: timestamp_ms,lead1,lead2,lead3 at 250 Hz over Serial (COM3)

const int PIN_LEAD1 = A0;  // Lead I
const int PIN_LEAD2 = A1;  // Lead II (primary for beat classification)
const int PIN_LEAD3 = A2;  // Lead III

const unsigned long SAMPLE_INTERVAL_US = 4000; // 250 Hz -> 4000 us per sample
const int MA_WINDOW = 4;                       // Lightweight moving-average smoothing

int buf1[MA_WINDOW] = {0}, buf2[MA_WINDOW] = {0}, buf3[MA_WINDOW] = {0};
int idx = 0;
long sum1 = 0, sum2 = 0, sum3 = 0;
unsigned long lastSampleMicros = 0;

void setup() {
  Serial.begin(115200);
  // Pre-fill buffers to avoid startup spike
  for (int i = 0; i < MA_WINDOW; i++) {
    buf1[i] = analogRead(PIN_LEAD1);
    buf2[i] = analogRead(PIN_LEAD2);
    buf3[i] = analogRead(PIN_LEAD3);
    sum1 += buf1[i];
    sum2 += buf2[i];
    sum3 += buf3[i];
  }
  lastSampleMicros = micros();
}

void loop() {
  unsigned long now = micros();
  if (now - lastSampleMicros >= SAMPLE_INTERVAL_US) {
    lastSampleMicros += SAMPLE_INTERVAL_US;

    int raw1 = analogRead(PIN_LEAD1);
    int raw2 = analogRead(PIN_LEAD2);
    int raw3 = analogRead(PIN_LEAD3);

    // Lightweight moving-average filter
    sum1 = sum1 - buf1[idx] + raw1;
    sum2 = sum2 - buf2[idx] + raw2;
    sum3 = sum3 - buf3[idx] + raw3;

    buf1[idx] = raw1;
    buf2[idx] = raw2;
    buf3[idx] = raw3;
    idx = (idx + 1) % MA_WINDOW;

    int filt1 = sum1 / MA_WINDOW;
    int filt2 = sum2 / MA_WINDOW;
    int filt3 = sum3 / MA_WINDOW;

    // Stream CSV over USB Serial (COM3)
    Serial.print(millis());
    Serial.print(",");
    Serial.print(filt1);
    Serial.print(",");
    Serial.print(filt2);
    Serial.print(",");
    Serial.println(filt3);
  }
}