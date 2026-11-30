#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "march_ffi.h"
#include <limits.h>
#include <string.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int32_t matrix_type;

static void release_matrix(void *ptr) {
    @autoreleasepool {
        [(MPSMatrix *)ptr release];
    }
}

/* Register while the executable is loading, before March workers can run. */
__attribute__((constructor))
static void register_matrix_type(void) {
    matrix_type = march_resource_type("TensorMetal.Matrix", release_matrix);
}

static void initialize_metal(void) {
    static dispatch_once_t initialized;
    dispatch_once(&initialized, ^{
        device = MTLCreateSystemDefaultDevice();
        if (device && MPSSupportsMTLDevice(device)) queue = [device newCommandQueue];
    });
}

static march_value fail(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static march_value zero_matrix(int64_t length) {
    float *dst;
    march_value result = march_f32_arr_alloc(length, &dst);
    if (!result) return fail("Metal matrix output is too large");
    if (length != 0) memset(dst, 0, (size_t)length * sizeof(*dst));
    return march_ok(result);
}

int64_t march_tensor_metal_available(void) {
    @autoreleasepool {
        initialize_metal();
        return queue != nil;
    }
}

static MPSMatrix *matrix(NSUInteger rows, NSUInteger cols, const float *source) {
    size_t row_bytes = [MPSMatrixDescriptor rowBytesForColumns:cols dataType:MPSDataTypeFloat32];
    if (row_bytes == 0 || rows > device.maxBufferLength / row_bytes) return nil;
    id<MTLBuffer> buffer = [device newBufferWithLength:rows * row_bytes
                                             options:MTLResourceStorageModeShared];
    if (!buffer) return nil;

    if (source) {
        uint8_t *contents = buffer.contents;
        for (NSUInteger row = 0; row < rows; ++row) {
            memcpy(contents + row * row_bytes, source + row * cols, cols * sizeof(*source));
        }
    }

    MPSMatrixDescriptor *descriptor =
        [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:row_bytes
                                            dataType:MPSDataTypeFloat32];
    MPSMatrix *result = [[[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor] autorelease];
    [buffer release];
    return result;
}

static march_value own_matrix(MPSMatrix *value) {
    return march_resource_new(matrix_type, (void *)[value retain]);
}

static march_value download_matrix(MPSMatrix *value) {
    NSUInteger rows = value.rows, cols = value.columns;
    float *dst;
    march_value result = march_f32_arr_alloc((int64_t)(rows * cols), &dst);
    if (!result) return fail("Metal matrix output is too large");
    const uint8_t *contents = value.data.contents;
    for (NSUInteger row = 0; row < rows; ++row) {
        memcpy(dst + row * cols, contents + row * value.rowBytes, cols * sizeof(*dst));
    }
    return march_ok(result);
}

static MPSMatrix *encode_multiply(id<MTLCommandBuffer> command, MPSMatrix *lhs,
                                  MPSMatrix *rhs, BOOL transposed, const char **error) {
    NSUInteger rows = lhs.rows, inner = lhs.columns;
    NSUInteger cols = transposed ? rhs.rows : rhs.columns;
    if (inner != (transposed ? rhs.columns : rhs.rows)) {
        *error = "Metal matrix inner dimensions must match";
        return nil;
    }

    MPSMatrix *out = matrix(rows, cols, NULL);
    if (!out) {
        *error = "could not allocate Metal matrix buffers";
        return nil;
    }
    MPSMatrixMultiplication *kernel = [[[MPSMatrixMultiplication alloc]
        initWithDevice:device transposeLeft:NO transposeRight:transposed
        resultRows:rows resultColumns:cols interiorColumns:inner alpha:1.0 beta:0.0] autorelease];
    if (!kernel) {
        *error = "could not create the Metal multiplication kernel";
        return nil;
    }
    [kernel encodeToCommandBuffer:command leftMatrix:lhs rightMatrix:rhs resultMatrix:out];
    return out;
}

static BOOL run_commands(id<MTLCommandBuffer> command, const char **error) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        const char *message = command.error.localizedDescription.UTF8String;
        *error = message ? message : "Metal matrix command failed";
        return NO;
    }
    return YES;
}

static MPSMatrix *multiply(MPSMatrix *lhs, MPSMatrix *rhs, BOOL transposed,
                           const char **error) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    if (!command) {
        *error = "could not create the Metal matrix command";
        return nil;
    }
    MPSMatrix *out = encode_multiply(command, lhs, rhs, transposed, error);
    return out && run_commands(command, error) ? out : nil;
}

march_value march_tensor_metal_upload(march_value values, int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0 || rows > INT_MAX || cols > INT_MAX) {
        return fail("resident Metal matrix dimensions must be positive C integers");
    }
    march_f32_slice data = march_f32_arr_borrow(values);
    if (data.len != rows * cols) return fail("Metal matrix dimensions do not match the input length");

    @autoreleasepool {
        initialize_metal();
        if (!queue) return fail("Metal Performance Shaders is unavailable");
        MPSMatrix *value = matrix((NSUInteger)rows, (NSUInteger)cols, data.ptr);
        return value ? march_ok(own_matrix(value)) : fail("could not allocate Metal matrix buffers");
    }
}

march_value march_tensor_metal_download(march_value value) {
    @autoreleasepool {
        return download_matrix((MPSMatrix *)march_resource_get(value, matrix_type));
    }
}

march_value march_tensor_metal_resident_matmul(march_value a, march_value b, int64_t transposed) {
    if (transposed != 0 && transposed != 1) return fail("invalid Metal matrix layout");
    @autoreleasepool {
        MPSMatrix *lhs = (MPSMatrix *)march_resource_get(a, matrix_type);
        MPSMatrix *rhs = (MPSMatrix *)march_resource_get(b, matrix_type);
        const char *error;
        MPSMatrix *out = multiply(lhs, rhs, transposed != 0, &error);
        return out ? march_ok(own_matrix(out)) : fail(error);
    }
}

march_value march_tensor_metal_resident_project_many(march_value a, march_value weights) {
    if (march_variant_tag(weights) != 1) return march_ok(march_list_nil());
    @autoreleasepool {
        MPSMatrix *lhs = (MPSMatrix *)march_resource_get(a, matrix_type);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) return fail("could not create the Metal matrix command");
        NSMutableArray<MPSMatrix *> *outputs = [NSMutableArray array];
        const char *error;
        while (march_variant_tag(weights) == 1) {
            march_value handle = march_variant_field(weights, 0);
            MPSMatrix *rhs = (MPSMatrix *)march_resource_get(handle, matrix_type);
            MPSMatrix *out = encode_multiply(command, lhs, rhs, YES, &error);
            if (!out) return fail(error);
            [outputs addObject:out];
            weights = march_variant_field(weights, 1);
        }
        if (!run_commands(command, &error)) return fail(error);

        march_value result = march_list_nil();
        for (MPSMatrix *out in outputs.reverseObjectEnumerator) {
            result = march_list_cons(own_matrix(out), result);
        }
        return march_ok(result);
    }
}

march_value march_tensor_metal_matmul(march_value a, march_value b,
                                      int64_t m, int64_t k, int64_t n, int64_t transposed) {
    if (m < 0 || k < 0 || n < 0 || m > INT_MAX || k > INT_MAX || n > INT_MAX ||
        (transposed != 0 && transposed != 1)) {
        return fail("Metal matrix dimensions or layout are invalid");
    }
    march_f32_slice left = march_f32_arr_borrow(a);
    march_f32_slice right = march_f32_arr_borrow(b);
    if (left.len != m * k || right.len != k * n) {
        return fail("Metal matrix dimensions do not match the input lengths");
    }

    if (m == 0 || n == 0) return zero_matrix(0);

    @autoreleasepool {
        initialize_metal();
        if (!queue) return fail("Metal Performance Shaders is unavailable");

        if (k == 0) {
            if ((uint64_t)(m * n) > device.maxBufferLength / sizeof(float)) {
                return fail("Metal matrix output is too large");
            }
            return zero_matrix(m * n);
        }

        NSUInteger rows = (NSUInteger)m, cols = (NSUInteger)n, inner = (NSUInteger)k;
        MPSMatrix *lhs = matrix(rows, inner, left.ptr);
        MPSMatrix *rhs = transposed ? matrix(cols, inner, right.ptr) : matrix(inner, cols, right.ptr);
        if (!lhs || !rhs) return fail("could not allocate Metal matrix buffers");
        const char *error;
        MPSMatrix *out = multiply(lhs, rhs, transposed != 0, &error);
        return out ? download_matrix(out) : fail(error);
    }
}
