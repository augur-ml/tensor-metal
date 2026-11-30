#include "march_ffi.h"

static march_value unavailable(void) {
    static const uint8_t message[] = "Metal Performance Shaders is unavailable";
    return march_err(march_str_new(message, sizeof(message) - 1));
}

int64_t march_tensor_metal_available(void) {
    return 0;
}

march_value march_tensor_metal_matmul(march_value a, march_value b,
                                      int64_t m, int64_t k, int64_t n, int64_t transposed) {
    (void)a; (void)b; (void)m; (void)k; (void)n; (void)transposed;
    return unavailable();
}

march_value march_tensor_metal_upload(march_value values, int64_t rows, int64_t cols) {
    (void)values; (void)rows; (void)cols;
    return unavailable();
}

march_value march_tensor_metal_download(march_value value) {
    (void)value;
    return unavailable();
}

march_value march_tensor_metal_resident_matmul(march_value left, march_value right, int64_t transposed) {
    (void)left; (void)right; (void)transposed;
    return unavailable();
}

march_value march_tensor_metal_resident_project_many(march_value left, march_value right) {
    (void)left; (void)right;
    return unavailable();
}
