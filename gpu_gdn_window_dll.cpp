#include "basalt/kernels/gdn_window.hpp"

extern "C" __declspec(dllexport) void run_gdn(const basalt::kernels::DecRecArgs* a, int rows, void* stream, bool split) {
    if (split) {
        basalt::kernels::dec_gdn_rec_split(*a, rows, stream);
        basalt::kernels::dec_gdn_rec_norm(*a, rows, stream);
    } else {
        basalt::kernels::dec_gdn_rec(*a, rows, stream);
    }
}
