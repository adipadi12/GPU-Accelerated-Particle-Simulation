#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#ifdef FLUX_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace flux::measurement {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline double percentile(std::vector<double> values, double p) {
    std::ranges::sort(values);
    const double index = (values.size() - 1) * p;
    const auto low = static_cast<std::size_t>(index);
    const auto high = static_cast<std::size_t>(std::ceil(index));
    return std::lerp(values[low], values[high], index - low);
}

class Range {
public:
    explicit Range([[maybe_unused]] const char* name) {
#ifdef FLUX_NVTX
        nvtxRangePushA(name);
#endif
    }
    ~Range() {
#ifdef FLUX_NVTX
        nvtxRangePop();
#endif
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

} // namespace flux::measurement
