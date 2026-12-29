// Bounded decoder for the Occipital shift stream written by ScanNet ScannerApp.
// Each record is independently coded, MSB first. Conversion to mm uses the
// ScannerApp depth2pgm table supplied by the caller.
#include <cstdint>
#include <cstddef>

extern "C" int unpack_shifts(const unsigned char *bytes, size_t length,
                             uint16_t *dst, size_t count,
                             const uint16_t *mm, size_t entries) {
    size_t offset = 0, used = 0;
    uint32_t bits = 0;
    int have = 0;
    auto read = [&](int n) -> int {
        while (have < n) {
            if (offset == length) return -1;
            bits = (bits << 8) | bytes[offset++];
            have += 8;
        }
        have -= n;
        return (bits >> have) & ((1u << n) - 1);
    };
    int shift = 0;
    while (used < count) {
        int prefix = read(2), run = 1;
        if (prefix < 0) return -1;
        if (prefix == 2) --shift;
        if (prefix == 3) ++shift;
        if (prefix == 1) {
            int bit = read(1);
            if (bit < 0) return -1;
            if (!bit) {
                int n = read(5);
                if (n < 0) return -1;
                run = 5 + n;
            } else {
                int reset = read(1);
                if (reset < 0) return -1;
                if (reset) {
                    shift = read(11);
                    if (shift < 0) return -1;
                } else {
                    int sign = read(1);
                    if (sign < 0) return -1;
                    shift += sign ? 2 : -2;
                }
            }
        }
        if (shift < 0 || shift > 2047 || used + run > count) return -2;
        uint16_t z = size_t(shift) < entries-1 ? mm[shift] : 0;
        for (int j = 0; j < run; ++j) dst[used++] = z;
    }
    return offset == length ? 0 : -3;
}

