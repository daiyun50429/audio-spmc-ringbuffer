# audio-spmc-ringbuffer
Lock-free SPMC ring buffer pipeline in C++ decoupling 10ms delay-and-sum beamforming from 64ms SRP-PHAT acoustic localization via std::atomic.

# Lock-Free SPMC Audio Processing & SRP-PHAT Localization Pipeline

A low-latency, multi-threaded C++ real-time audio processing pipeline designed for a 4-channel linear microphone array (ReSpeaker model, 16 kHz). It decouples deterministic **10 ms voice beamforming** from computationally intensive **64 ms frequency-domain sound source localization (SRP-PHAT)** using a custom lock-free Single-Producer Multi-Consumer (SPMC) ring buffer.

---

## 1. System Architecture

Voice streaming requires strict 10 ms frame deadlines, whereas spectral localization requires 1024-sample (64 ms) windows for sufficient frequency resolution. Running both sequentially risks blocking real-time audio output during FFT and spatial grid searches.

```mermaid
graph LR
    P["<b>Producer Thread</b><br/>16 kHz, 4-Ch Capture<br/>(160 frames / 10 ms)"]
    RB[("<b>Lock-Free SPMC Ring Buffer</b><br/>16,384 frames (2^14)<br/>Bitwise Mask: idx & 0x3FFF")]
    V["<b>Voice Consumer (10 ms)</b><br/>Delay-and-Sum Beamforming<br/>-> UAC Output"]
    L["<b>Localization Consumer (64 ms)</b><br/>FFTW3 + SRP-PHAT (300-3400 Hz)<br/>-> std::atomic&lt;int&gt; latest_aoa"]

    P -- "write_idx<br/>store(release)" --> RB
    RB -- "read_voice_idx<br/>load(acquire)" --> V
    RB -- "read_loc_idx<br/>load(acquire)" --> L
