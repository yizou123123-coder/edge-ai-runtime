#include <edge_ai/cuda_preprocess.hpp>
#include <cuda_runtime.h>

namespace edge_ai
{

__global__ void fused_letterbox(const unsigned char *src, float *dst, int sw, int sh, int rw,
                                int rh, int px, int py)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 640 || y >= 640)
        return;

    const int pos = y * 640 + x;
    const int dx = x - px;
    const int dy = y - py;

    if (dx < 0 || dy < 0 || dx >= rw || dy >= rh)
    {
        const float gray = 114.0f / 255.0f;
        dst[pos] = gray;
        dst[640 * 640 + pos] = gray;
        dst[2 * 640 * 640 + pos] = gray;
        return;
    }

    // OpenCV half-pixel coordinate convention.
    const float sx = (dx + 0.5f) * ((float)sw / rw) - 0.5f;
    const float sy = (dy + 0.5f) * ((float)sh / rh) - 0.5f;

    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    float fx = sx - x0;
    float fy = sy - y0;

    if (x0 < 0)
    {
        x0 = 0;
        fx = 0.f;
    }
    if (y0 < 0)
    {
        y0 = 0;
        fy = 0.f;
    }
    if (x0 >= sw - 1)
    {
        x0 = sw - 1;
        fx = 0.f;
    }
    if (y0 >= sh - 1)
    {
        y0 = sh - 1;
        fy = 0.f;
    }

    const int x1 = min(x0 + 1, sw - 1);
    const int y1 = min(y0 + 1, sh - 1);

    // OpenCV CV_8U resize uses quantized interpolation coefficients.
    constexpr int SCALE = 2048;
    const int ax1 = __float2int_rn(fx * SCALE);
    const int ay1 = __float2int_rn(fy * SCALE);
    const int ax0 = SCALE - ax1;
    const int ay0 = SCALE - ay1;

    const int i00 = (y0 * sw + x0) * 3;
    const int i01 = (y0 * sw + x1) * 3;
    const int i10 = (y1 * sw + x0) * 3;
    const int i11 = (y1 * sw + x1) * 3;

    // Source BGR; destination planar RGB.
    for (int c = 0; c < 3; ++c)
    {
        const int channel = 2 - c;
        const int v =
            (src[i00 + channel] * ax0 * ay0 + src[i01 + channel] * ax1 * ay0 +
             src[i10 + channel] * ax0 * ay1 + src[i11 + channel] * ax1 * ay1 + (1 << 21)) >>
            22;
        dst[c * 640 * 640 + pos] = v * (1.0f / 255.0f);
    }
}

void cuda_preprocess_launch(const std::uint8_t *src, float *dst, int sw, int sh, int rw, int rh,
                            int px, int py, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid(40, 40);
    fused_letterbox<<<grid, block, 0, stream>>>(src, dst, sw, sh, rw, rh, px, py);
}

} // namespace edge_ai
