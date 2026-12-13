#pragma once

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;
constexpr int MAX_COLS = 8;

inline std::size_t smem_bytes(int ncols, int n_in) {
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int nch = n_in / 16;
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
            const half* d = dpl + std::size_t(row) * nb;
            for (int c = lane; c < nch; c += TPR) {
                const int4 wv = __ldg(w + c);
                const float dw = __half2float(__ldg(d + (c >> 1)));
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    int s = LITOR_DP4A(wv.x, xv.x, 0);
                    s = LITOR_DP4A(wv.y, xv.y, s);
                    s = LITOR_DP4A(wv.z, xv.z, s);
                    s = LITOR_DP4A(wv.w, xv.w, s);
                    acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline int sm_count() {
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 48; }
    if (sms[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            (void) cudaGetLastError();
            n = 48;
        }
        sms[dev] = n;
    }
    return sms[dev];
}

inline int blocks_per_sm() {
    static const int env = [] {
        const char* e = std::getenv("LITOR_Q8_SM60_BPS");
        return e ? std::atoi(e) : 0;
    }();
    return env > 0 ? env : (sm_count() >= 48 ? 8 : 4);
}

template<int NCOLS, int TPR>
void launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem_bytes(NCOLS, n_in), s>>>(qs, d, x, y, n_in, n_out);
}

__launch_bounds__(128, 6)
__global__ void warp1_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                             const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;
    const int lane = int(threadIdx.x);
    const int nb = n_in / 32;
    const int nch = n_in / 16;
    const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
    const half* d = dpl + std::size_t(row) * nb;
    float acc = 0.0f;
    for (int c = lane; c < nch; c += 32) {
        const int4 wv = __ldcs(w + c);
        const Q81Block* xb = x + (c >> 1);
        const int* xp = reinterpret_cast<const int*>(xb->qs) + ((c & 1) << 2);
        int s = LITOR_DP4A(wv.x, __ldg(xp + 0), 0);
        s = LITOR_DP4A(wv.y, __ldg(xp + 1), s);
        s = LITOR_DP4A(wv.z, __ldg(xp + 2), s);
        s = LITOR_DP4A(wv.w, __ldg(xp + 3), s);
        acc += __half2float(__ldcs(d + (c >> 1))) * __low2float(__ldg(&xb->ds)) * float(s);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

template<int NCOLS>
__launch_bounds__(128, 4)
__global__ void warp_cols_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                 const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8w_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8w_smem);
    const int nb = n_in / 32;
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int q_ints = NCOLS * (n_in / 4);
    int* dst_q = reinterpret_cast<int*>(sx);
    for (int i = tid; i < q_ints; i += 128)
        dst_q[i] = reinterpret_cast<const int*>(x[i >> 3].qs)[i & 7];
    for (int b = tid; b < NCOLS * nb; b += 128)
        sd[b] = __low2float(x[b].ds);
    __syncthreads();

    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;
    const int lane = int(threadIdx.x);
    const int nch = n_in / 16;
    const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
    const half* d = dpl + std::size_t(row) * nb;
    float acc[NCOLS] = {};
    for (int c = lane; c < nch; c += 32) {
        const int4 wv = __ldcs(w + c);
        const float dw = __half2float(__ldcs(d + (c >> 1)));
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
            int s = LITOR_DP4A(wv.x, xv.x, 0);
            s = LITOR_DP4A(wv.y, xv.y, s);
            s = LITOR_DP4A(wv.z, xv.z, s);
            s = LITOR_DP4A(wv.w, xv.w, s);
            acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}

template<int NCOLS>
void launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (NCOLS == 1) {
        if (n_in >= 1024 && n_out >= 128) {
            const unsigned blocks = unsigned((n_out + 3) / 4);
            warp1_kernel<<<blocks, dim3(32, 4), 0, s>>>(qs, d, x, y, n_in, n_out);
            return;
        }
    } else {
        const std::size_t sm = smem_bytes(NCOLS, n_in);
        if (n_in >= 1024 && n_out >= 128 && sm <= MAX_SMEM) {
            const unsigned blocks = unsigned((n_out + 3) / 4);
            warp_cols_kernel<NCOLS><<<blocks, dim3(32, 4), sm, s>>>(qs, d, x, y, n_in, n_out);
            return;
        }
    }
    if (n_in >= 2048) launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > MAX_COLS || smem_bytes(ncols, n_in) > MAX_SMEM) return false;
    switch (ncols) {
        case 1: launch_cols<1>(qs, d, x, y, n_in, n_out, s); break;
        case 2: launch_cols<2>(qs, d, x, y, n_in, n_out, s); break;
        case 3: launch_cols<3>(qs, d, x, y, n_in, n_out, s); break;
        case 4: launch_cols<4>(qs, d, x, y, n_in, n_out, s); break;
        case 5: launch_cols<5>(qs, d, x, y, n_in, n_out, s); break;
        case 6: launch_cols<6>(qs, d, x, y, n_in, n_out, s); break;
        case 7: launch_cols<7>(qs, d, x, y, n_in, n_out, s); break;
        default: launch_cols<8>(qs, d, x, y, n_in, n_out, s); break;
    }
    return true;
}

__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

}
