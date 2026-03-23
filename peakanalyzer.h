
class PeakDistAnalyzer {
    static const int MAX_DIST = 30;
public:
    PeakDistAnalyzer() {
        peak_idx = idx = 0;
        reset();
    }
    
#ifdef DEBUG_PEAKS
    inline void reset() {
        for (int i = 0; i < MAX_DIST; i++) {
            peaks[i].peak = 0.0;
            peaks[i].sum_sq = 0.0;
            peaks[i].count = 0;
            peaks[i].name[0] = '\0';
        }
        peak_idx = idx = 0;
    }
    inline void print(bool quiet = false) {
        if (quiet) return;
        
        for (int i = 0; i < peak_idx; i++)
        {
            double rms = (peaks[i].count > 0)
            ? F_SQRT(peaks[i].sum_sq / peaks[i].count)
            : 0.0;
            double peak_db = (peaks[i].peak > 1e-10) ? 20.0 * F_LOG10(peaks[i].peak) : -120.0;
            double rms_db = (rms > 1e-10) ? 20.0 * F_LOG10(rms) : -120.0;
            double crest = (rms > 1e-10) ? peaks[i].peak / rms : 0.0;
            
            fprintf(stderr, "[%2d] %8s : peak=%7.4f (%+6.1fdB)  rms=%7.4f (%+6.1fdB)  crest=%5.2f\n",
                    i + 1, peaks[i].name,
                    (float)peaks[i].peak, peak_db,
                    (float)rms, rms_db,
                    crest);
        }
        fprintf(stderr, "\n");
    }
    
    template <typename T>
    inline void calcGain(T *out, int count, const char *str)
    {
        if (!str || !out || count <= 0) return;
        
        double peak = 0.0;
        double sum_sq = 0.0;
        int64_t samples = 0;
        
        if (!peaks[0].name[0] || !(strncasecmp(str, peaks[0].name, 255)))
            idx = 0;
        
        if (idx >= MAX_DIST) return;  // Safety check
        
        const T* ptr = out;
        int n = count;
        
        while (n--) {
            T s = *ptr++;
            if constexpr (std::is_arithmetic_v<T>) {
                // Scalar type
                double val = (double)s;
                peak = F_MAX(F_ABS(val), peak);
                sum_sq += val * val;
                samples++;
            } else {
                // SIMD type
                T abs_s = F_ABS(s);
                T sq = s * s;
                
                // Use reduce operations for SIMD
                peak = F_MAX((double)simd_reduce_max(abs_s), peak);
                sum_sq += (double)simd_reduce_add(sq);
                
                // Count lanes
                constexpr int lanes = sizeof(T) / sizeof(float);
                samples += lanes;
            }
        }
        
        peak_idx = F_MAX(peak_idx, idx + 1);
        peaks[idx].peak = F_MAX(peaks[idx].peak, peak);
        peaks[idx].sum_sq += sum_sq;
        peaks[idx].count += samples;
        strncpy(peaks[idx].name, str, 255);
        peaks[idx].name[255] = '\0';
        
        idx++;
    }
#else
    template <typename T>
    inline void calcGain(T *out, int count, const char *str) {}
    inline void print(bool quiet = false) {}
    inline void reset() {}
#endif
    
protected:
    int idx, peak_idx;
    struct {
        double peak;
        double sum_sq;
        int64_t count;
        char name[256];
    } peaks[MAX_DIST];
};
