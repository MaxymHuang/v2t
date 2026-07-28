---
type: "query"
date: "2026-07-28T05:29:12.859520+00:00"
question: "How does the bit shift actually affect the audio (based on code, not blog.md)?"
contributor: "graphify"
outcome: "corrected"
correction: "README/blog claim that the 11-bit shift 'improves audio quality' is UNSUPPORTED by the firmware. The code shows only a fixed 1/2^N gain plus a truncating (wraparound, non-saturating) int16 cast; 11 is a trial-and-error #define (see esp32.cpp L36-37 'Other values to try'), not a derived optimum. The blog's byte-extraction convert_i2s_to_pcm (i2s_data[i+3]/[i+2]) does not even match the shift-based conversion actually shipped in esp32.cpp."
source_nodes: ["11-bit Shift I2S to PCM Conversion", "convert_i2s_to_pcm Function", "I2S Audio Processing Pipeline", "esp32.cpp", "16kHz Premium Sampling Rate", "APLL Clock Source"]
---

# Q: How does the bit shift actually affect the audio (based on code, not blog.md)?

## Answer

From esp32.cpp alone: I2S is read as signed int32 (32-bit, ONLY_LEFT, STAND_MSB, setupI2S L107-114); the entire conversion is one line, pcmData[i]=(int16_t)(samples[i]>>BIT_SHIFT_AMOUNT) at L369 with N=11. (1) Arithmetic right shift = fixed divide by 2^N = static gain of -6.02 dB per bit (>>11 = attenuate ~66 dB). (2) The (int16_t) cast TRUNCATES to low 16 bits with NO clamp/saturation, so loud samples reaching above bit 26 wrap modulo 2^16 -> hard wraparound distortion, not soft clipping. (3) Bits 8-10 (real LSBs of the 24-bit sample) are shifted off the bottom and discarded -> quantization loss for quiet sounds. Net: N is a single static scalar trading headroom-against-overflow vs quiet-signal resolution, with no per-sample adaptivity. Output 16-bit window = original bits [11..26].

## Outcome

- Signal: corrected
- Correction: README/blog claim that the 11-bit shift 'improves audio quality' is UNSUPPORTED by the firmware. The code shows only a fixed 1/2^N gain plus a truncating (wraparound, non-saturating) int16 cast; 11 is a trial-and-error #define (see esp32.cpp L36-37 'Other values to try'), not a derived optimum. The blog's byte-extraction convert_i2s_to_pcm (i2s_data[i+3]/[i+2]) does not even match the shift-based conversion actually shipped in esp32.cpp.

## Source Nodes

- 11-bit Shift I2S to PCM Conversion
- convert_i2s_to_pcm Function
- I2S Audio Processing Pipeline
- esp32.cpp
- 16kHz Premium Sampling Rate
- APLL Clock Source