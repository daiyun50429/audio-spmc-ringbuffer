#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <atomic>
#include <pthread.h>
#include <unistd.h>
#include <fftw3.h>
#include <chrono>

// Respeaker Parameters//
constexpr int SAMPLE_RATE = 16000; //160 times 10
constexpr int NUM_CHANNELS = 4;
constexpr int BUFFER_FRAMES = 16384;
constexpr int BUFFER_MASK = BUFFER_FRAMES-1;
constexpr double MIC_SPACING = 0.04;

// DSP Parameters //
constexpr int VOICE_CHUNK_FRAMES = 160; // per 10 ms
constexpr int LOC_CHUNK_FRAMES = 1024; // per 64 ms
constexpr double PI = 3.14159265358979323846;
constexpr double SOUND_SPEED = 343.0;

// AOA Parameters //
double aoa = 30;
double aoa_rad = 30 * PI / 180;
double step_tau = MIC_SPACING * std::sin(aoa_rad) / SOUND_SPEED;
double f_sig = 1000.0;
const std::complex<double> j(0.0,1.0);


// RingBuffer (SPMC) //
struct AudioRingBuffer{
    std::complex<double> data[BUFFER_FRAMES * NUM_CHANNELS];
    std::atomic<uint64_t> write_idx{0};
    std::atomic<uint64_t> read_voice_idx{0};
    std::atomic<uint64_t> read_loc_idx{0};
};

AudioRingBuffer buffer;
std::atomic<bool> running{true};
std::atomic<double> latest_rms{0.0};
std::atomic<int>    latest_aoa{0};

// Thread 1, Producer //
void* producer_thread(void* arg){
    uint64_t sample_clock = 0;

    while(running.load(std::memory_order_relaxed)){
        uint64_t w_idx = buffer.write_idx.load(std::memory_order_relaxed);
        
        for(int i=0;i<VOICE_CHUNK_FRAMES;++i){ //160 frames
            uint64_t slot = (w_idx + i) & BUFFER_MASK;
            double t = static_cast<double>(sample_clock + i) / SAMPLE_RATE;

            // generate 4 channels signal //
            std::complex<double> ch0 = std::exp(j * 2.0 * PI * f_sig * (t - 0.0 * step_tau));
            std::complex<double> ch1 = std::exp(j * 2.0 * PI * f_sig * (t - 1.0 * step_tau));
            std::complex<double> ch2 = std::exp(j * 2.0 * PI * f_sig * (t - 2.0 * step_tau));
            std::complex<double> ch3 = std::exp(j * 2.0 * PI * f_sig * (t - 3.0 * step_tau));

            // write in RingBuffer //
            buffer.data[slot * NUM_CHANNELS + 0] = ch0;
            buffer.data[slot * NUM_CHANNELS + 1] = ch1;
            buffer.data[slot * NUM_CHANNELS + 2] = ch2;
            buffer.data[slot * NUM_CHANNELS + 3] = ch3;
        }
        // Release //
        buffer.write_idx.store(w_idx + VOICE_CHUNK_FRAMES,std::memory_order_release);
        sample_clock += VOICE_CHUNK_FRAMES;
        // Sleep 10 ms // mu_sec
        usleep(10000);
    }
    return nullptr;
}

// Thread 2, Comsumer_Voice //
void* voice_thread(void* arg
){
    int packet_count = 0;
    //auto last_print_time = std::chrono::steady_clock::now();
    while(running.load(std::memory_order_relaxed)){
        uint64_t w_idx = buffer.write_idx.load(std::memory_order_acquire);
        uint64_t r_idx = buffer.read_voice_idx.load(std::memory_order_relaxed);
        if(w_idx - r_idx > BUFFER_FRAMES){
            std::cerr<<"Warning(Voice): Buffer Overrun\n";
            r_idx = w_idx - BUFFER_FRAMES;
        }
        // when 10 ms = 160 frames data are ready //
        if(w_idx - r_idx >= VOICE_CHUNK_FRAMES){
            double beamformed_energy = 0.0;
            for(int i=0;i<VOICE_CHUNK_FRAMES;++i){
                uint64_t slot = (r_idx + i) & BUFFER_MASK;
                // Delay and Sum //
                std::complex<double> sum = 0.0;
                for(int ch=0;ch<NUM_CHANNELS;++ch){
                    sum += buffer.data[slot * NUM_CHANNELS + ch];
                }
                std::complex<double> mono_out = sum / static_cast<double>(NUM_CHANNELS);
                beamformed_energy += std::norm(mono_out);
            }

            buffer.read_voice_idx.store(r_idx + VOICE_CHUNK_FRAMES,std::memory_order_relaxed);
            packet_count++;
            double rms = std::sqrt(beamformed_energy / static_cast<double>(VOICE_CHUNK_FRAMES));
            latest_rms.store(rms,std::memory_order_release);
        }
        else{
            usleep(1000);
        }
    }
    return nullptr;
}

// Thread 3, Comsumer_Localization //
void* localization_thread(void* arg){
    std::vector<std::complex<double>> ch0_buf(LOC_CHUNK_FRAMES);
    std::vector<std::complex<double>> ch1_buf(LOC_CHUNK_FRAMES);
    std::vector<std::complex<double>> ch2_buf(LOC_CHUNK_FRAMES);
    std::vector<std::complex<double>> ch3_buf(LOC_CHUNK_FRAMES);
    // =============================================//
    // 1. 建立 FFTW 原地複數轉換計畫（直接把 chX_buf 從時域轉成頻域）
    fftw_plan plan = fftw_plan_dft_1d(
        LOC_CHUNK_FRAMES,
        reinterpret_cast<fftw_complex*>(ch0_buf.data()),
        reinterpret_cast<fftw_complex*>(ch0_buf.data()),
        FFTW_FORWARD,
        FFTW_ESTIMATE
    );

    // 2. 設定語音有效頻段 (300 Hz ~ 3400 Hz) 與 4 通道 ULA 的 6 對麥克風指標
    const int k_min = static_cast<int>(std::ceil(300.0 * LOC_CHUNK_FRAMES / SAMPLE_RATE));
    const int k_max = static_cast<int>(std::floor(3400.0 * LOC_CHUNK_FRAMES / SAMPLE_RATE));
    std::vector<std::complex<double>>* ch_ptrs[4] = { &ch0_buf, &ch1_buf, &ch2_buf, &ch3_buf };

    struct MicPair { int i; int j; double dist; };
    const MicPair pairs[6] = {
        {0, 1, 1.0 * MIC_SPACING}, {0, 2, 2.0 * MIC_SPACING}, {0, 3, 3.0 * MIC_SPACING},
        {1, 2, 1.0 * MIC_SPACING}, {1, 3, 2.0 * MIC_SPACING}, {2, 3, 1.0 * MIC_SPACING}
    };

    // 3. 預計算 -90° ~ +90° 的導向相位表（避免迴圈內重複算 exp）
    const int num_angles = 181;
    const std::complex<double> j(0.0, 1.0);
    std::vector<std::vector<std::vector<std::complex<double>>>> steer_table(
        num_angles, std::vector<std::vector<std::complex<double>>>(
            6, std::vector<std::complex<double>>(k_max + 1)
        )
    );
    for (int a = 0; a < num_angles; ++a) {
        double sin_theta = std::sin((-90 + a) * PI / 180.0);
        for (int p = 0; p < 6; ++p) {
            double tau = (pairs[p].dist * sin_theta) / SOUND_SPEED;
            for (int k = k_min; k <= k_max; ++k) {
                double freq = static_cast<double>(k) * SAMPLE_RATE / LOC_CHUNK_FRAMES;
                steer_table[a][p][k] = std::exp(-j * 2.0 * PI * freq * tau);
            }
        }
    }

    std::vector<std::vector<std::complex<double>>> psi(
        6, std::vector<std::complex<double>>(k_max + 1)
    );
    // =============================================//
     while(running.load(std::memory_order_relaxed)){
        uint64_t w_idx = buffer.write_idx.load(std::memory_order_acquire);
        uint64_t r_idx = buffer.read_loc_idx.load(std::memory_order_relaxed);
        // if delayed too much //
        if(w_idx - r_idx > BUFFER_FRAMES){
            r_idx = w_idx - LOC_CHUNK_FRAMES;
        }

        // when 64 ms = 1024 frames data are ready //
        if (w_idx - r_idx >= LOC_CHUNK_FRAMES){
            for(int i=0;i<LOC_CHUNK_FRAMES;++i){
                uint64_t slot = (r_idx + i) & BUFFER_MASK;
                ch0_buf[i] = buffer.data[slot * NUM_CHANNELS + 0];
                ch1_buf[i] = buffer.data[slot * NUM_CHANNELS + 1];
                ch2_buf[i] = buffer.data[slot * NUM_CHANNELS + 2];
                ch3_buf[i] = buffer.data[slot * NUM_CHANNELS + 3];
            }
            buffer.read_loc_idx.store(r_idx + LOC_CHUNK_FRAMES,std::memory_order_relaxed);
            // 1. 執行 4 通道原地 FFT（轉換完 ch0_buf ~ ch3_buf 直接變成頻域頻譜）
            for (int m = 0; m < 4; ++m) {
                fftw_execute_dft(
                    plan,
                    reinterpret_cast<fftw_complex*>(ch_ptrs[m]->data()),
                    reinterpret_cast<fftw_complex*>(ch_ptrs[m]->data())
                );
            }
            // 2. 計算 6 對麥克風的 PHAT 正規化交叉頻譜
            for (int p = 0; p < 6; ++p) {
                auto& Xi = *ch_ptrs[pairs[p].i];
                auto& Xj = *ch_ptrs[pairs[p].j];
                for (int k = k_min; k <= k_max; ++k) {
                    std::complex<double> cross = Xi[k] * std::conj(Xj[k]);
                    double mag = std::abs(cross);
                    psi[p][k] = (mag > 1e-12) ? (cross / mag) : std::complex<double>(0.0, 0.0);
                }
            }
            // 3. SRP 空間網格掃描 (-90° ~ +90°)
            double max_power = -1e18;
            int best_deg = 0;
            for (int a = 0; a < num_angles; ++a) {
                double power = 0.0;
                for (int p = 0; p < 6; ++p) {
                    for (int k = k_min; k <= k_max; ++k) {
                        power += (psi[p][k] * steer_table[a][p][k]).real();
                    }
                }
                if (power > max_power) {
                    max_power = power;
                    best_deg = -90 + a;
                }
            }
            //std::cout << "[Localization Pipeline] Estimated AOA = " << best_deg 
          //<< " deg (SRP Power = " << max_power << ")\n";
          latest_aoa.store(best_deg,std::memory_order_release);
        }
        else{
            usleep(5000);
        }
     }
    fftw_destroy_plan(plan);
    return nullptr;
}

// ============================== //
//    Main thrad                  //
int main(){
    pthread_t t_producer, t_voice, t_loc;
    // 呼叫 Linux OS POSIX API 建立三個平行運作的執行緒
    pthread_create(&t_producer, nullptr, producer_thread, nullptr);
    pthread_create(&t_voice, nullptr, voice_thread, nullptr);
    pthread_create(&t_loc, nullptr, localization_thread, nullptr);

    // 主執行緒等待 5 秒讓模擬跑完
    //sleep(5);
    for (int i = 0; i < 50; ++i) {
        usleep(100000); //100ms
        uint64_t w = buffer.write_idx.load(std::memory_order_relaxed);
        uint64_t v = buffer.read_voice_idx.load(std::memory_order_relaxed);
        uint64_t l = buffer.read_loc_idx.load(std::memory_order_relaxed);

        printf("[Monitor] Prod:%6lu | Voice:%6lu (Lag:%3lu, RMS:%.3f) | Loc:%6lu (Lag:%4lu) | AOA:%3d deg\033[K \n",
           w,
           v, (w - v), latest_rms.load(std::memory_order_relaxed),
            l, (w - l),
               latest_aoa.load(std::memory_order_acquire));
        //fflush(stdout);
    }
    running.store(false);

    // 等待所有子執行緒安全退出並回收資源
    pthread_join(t_producer, nullptr);
    pthread_join(t_voice, nullptr);
    pthread_join(t_loc, nullptr);

    std::cout << "\n=== All threads stopped safely ===\n";
    return 0;
}
// g++ main.cpp -lfftw3 -lpthread && ./a.out
