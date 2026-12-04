#include "conditional.cuh"

// PufferNet model API + architecture
// Writing custom nets in 4.0+ requires a fair bit of code because you are
// responsible for defining your own activation and gradient buffers.
// You usually only ever need a custom Encoder.
typedef void (*init_weights_fn)(void* weights, ulong* seed, cudaStream_t stream);
typedef void (*reg_params_fn)(void* weights, Allocator* alloc);
typedef void (*reg_train_fn)(void* weights, void* buf, Allocator* acts, Allocator* grads, int B_TT);
typedef void (*reg_rollout_fn)(void* weights, void* buf, Allocator* alloc, int B);
typedef void* (*create_weights_fn)(void* self);
typedef Prec (*forward_fn)(void* weights, void* activations, Prec input, cudaStream_t stream);
typedef void (*encoder_backward_fn)(void* weights, void* activations,
    Prec grad, cudaStream_t stream);
typedef Prec (*decoder_backward_fn)(void* weights, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream);
typedef Prec (*param_block_fn)(void* weights);
typedef Prec (*network_forward_fn)(void* weights, Prec x,
    Prec state, void* activations, cudaStream_t stream);
typedef Prec (*network_forward_train_fn)(void* weights, Prec x,
    Prec state, Prec terminals, void* activations, int agent_off,
    cudaStream_t stream);
typedef Prec (*network_backward_fn)(void* weights,
    Prec grad, void* activations, cudaStream_t stream);

struct Encoder {
    forward_fn forward;
    encoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int in_dim, out_dim;
    size_t activation_size;  // sizeof(EncoderActivations) or custom override
};

struct EncoderWeights {
    Prec weight;
    int in_dim, out_dim;
};

struct EncoderActivations {
    Prec out, saved_input, wgrad_scratch;
};

struct Decoder {
    forward_fn forward;
    decoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden_dim, output_dim;
    int base_output_dim, cond_cols;
    int value_cols;  // 1 for a scalar value, else the value bin count
    bool continuous;
    size_t activation_size;
    // Optional: the parameters a save of the linear decoder lacks. Loading such
    // a save zero-fills them, so zero must leave the outputs unchanged.
    param_block_fn plain_gap;
};

struct DecoderWeights {
    Prec weight, logstd;
    int hidden_dim, output_dim, base_output_dim, cond_cols, value_cols;
    bool continuous;
};

struct DecoderActivations {
    Prec out, grad_out, saved_input, grad_input, wgrad_scratch, logstd_scratch;
};

struct Network {
    network_forward_fn forward;
    network_forward_train_fn forward_train;
    network_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden, num_layers, horizon;
    bool layer_norm;
};

// Side-stream dW (mm_tn) overlaps dX (mm_nn) on main during linear bwd.
thread_local cudaEvent_t g_main_ready = NULL;
thread_local cudaStream_t g_dw_stream = NULL;
thread_local cudaEvent_t g_dw_done = NULL;

// Concurrent streams need separate scratch buffers.
struct CublasStream {
    cudaStream_t stream;
    cublasHandle_t handle;
    void* workspace;
};
constexpr int CUBLAS_MAX_STREAMS = 8;
thread_local CublasStream g_cublas_streams[CUBLAS_MAX_STREAMS];
thread_local int g_num_cublas_streams = 0;

// Initialize on the calling thread before capturing any GEMMs on this stream.
void cublas_init_stream(cudaStream_t stream) {
    assert(g_num_cublas_streams < CUBLAS_MAX_STREAMS);
    const size_t ws_bytes = 4 * 1024 * 1024;
    CublasStream* cs = &g_cublas_streams[g_num_cublas_streams++];
    cs->stream = stream;
    cublasCreate(&cs->handle);
    cudaMalloc(&cs->workspace, ws_bytes);
    // Set the stream first: cublasSetStream resets the workspace.
    cublasSetStream(cs->handle, stream);
    cublasSetWorkspace(cs->handle, cs->workspace, ws_bytes);
    cublasSetMathMode(cs->handle, CUBLAS_DEFAULT_MATH);
}

static cublasHandle_t cublas_handle(cudaStream_t stream) {
    int i = 0;
    while (i < g_num_cublas_streams && g_cublas_streams[i].stream != stream) i++;
    assert(i < g_num_cublas_streams);
    return g_cublas_streams[i].handle;
}

void cublas_init_handle() {
    // Evaluation creates another trainer on this thread with new streams.
    g_num_cublas_streams = 0;
    cublas_init_stream(0);
    cudaStreamCreateWithFlags(&g_dw_stream, cudaStreamNonBlocking);
    cublas_init_stream(g_dw_stream);
    cudaEventCreateWithFlags(&g_dw_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming);
}

// Dense row-major GEMM: C = alpha * op_a(A) @ op_b(B) + beta * C
static void cublasGemmExDense(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasGemmEx(cublas_handle(stream), op_b, op_a, N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, A, CUBLAS_PRECISION, lda, &beta,
        C, CUBLAS_PRECISION, N, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// out(...,N) = alpha * a(...,K) @ b(N,K)^T + beta * out: leading dims folded into M
void puf_mm(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-2];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(M,N) = alpha * a(...,M)^T @ b(...,N) + beta * out: leading dims folded into K
void puf_mm_tn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = a->shape[ndim(a->shape)-1];
    int K = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(...,N) = alpha * a(...,K) @ b(K,N) + beta * out: leading dims folded into M
void puf_mm_nn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// Queue dW (mm_tn) on side stream once inputs are ready on main. Per-layer
// wgrad buffers are disjoint so multiple dWs can queue; puf_dw_join before muon.
void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}

void puf_dw_join(cudaStream_t consumer) {
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}

// Weight init (needs cast, grid_size, numel/ndim from pufferl substrate).
__global__ void uniform_scale_kernel(float* data, float bound, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f * bound - bound;
    }
}

// Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
void puf_kaiming_init(Prec* dst,
        float gain, ulong seed, cudaStream_t stream) {
    assert(ndim(dst->shape) == 2);
    long rows = dst->shape[0], cols = dst->shape[1];
    assert(rows > 0 && cols > 0);
    long n = rows * cols;
    float bound = gain / sqrtf((float)cols);
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateUniform(gen, buf, n);
    curandDestroyGenerator(gen);
    uniform_scale_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(buf, bound, n);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

__device__ __forceinline__ float sigmoid(float x) {
    float z = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

__device__ __forceinline__ float lerp(float a, float b, float w) {
    float diff = b - a;
    return (fabsf(w) < 0.5f) ? a + w * diff : b - diff * (1.0f - w);
}

// Rollout MinGRU step: h = (1-z)*h + z*h_tilde, highway out = s*h + (1-s)*x.
__global__ void mingru_gate(precision_t* out, precision_t* next_state,
        const precision_t* combined, const precision_t* state_in,
        const precision_t* x_in, int H, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = B * H;
    if (idx >= N) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int combined_base = b * 3 * H;
    float hidden = to_float(combined[combined_base + h]);
    float gate = to_float(combined[combined_base + H + h]);
    float proj = to_float(combined[combined_base + 2*H + h]);
    float state = to_float(state_in[idx]);
    float x = to_float(x_in[idx]);

    float z = sigmoid(gate);
    float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
    float h_out = lerp(state, h_tilde, z);
    next_state[idx] = from_float(h_out);

    float s = sigmoid(proj);
    out[idx] = from_float(s * h_out + (1.0f - s) * x);
}

// Train scan buffers. Cache post-reset h inputs; recompute outputs in bwd.
struct PrefixScan {
    precision_t* combined_ptr = NULL;
    precision_t* state_ptr = NULL;
    precision_t* input_ptr = NULL;  // (B, T, H) pre-projection input (highway)
    precision_t* terminals_ptr = NULL;  // (B, T), reset before step t if terminal[t]
    int B = 0, T = 0, H = 0;
    Prec scan_h;  // (B, T, H), recurrent input to each step
    Prec out, next_state;
    Prec grad_combined, grad_state;
    Prec grad_input;
};

// Train scan: match rollout's precision_t recurrent state between steps.
__global__ void mingru_scan_forward(PrefixScan scan) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    precision_t* __restrict__ out = scan.out.data;
    precision_t* __restrict__ next_state = scan.next_state.data;
    precision_t* __restrict__ scan_h = scan.scan_h.data;
    const precision_t* __restrict__ combined = scan.combined_ptr;
    const precision_t* __restrict__ state = scan.state_ptr;
    const precision_t* __restrict__ input = scan.input_ptr;
    const precision_t* __restrict__ terminals = scan.terminals_ptr;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int bH = b * H;
    int H3 = 3 * H;
    int H2 = 2 * H;
    int bHT = bH * T_seq;
    const int out_base = bHT + h;
    int cbase = 3 * bHT;

    // h_0
    float h_t = to_float(state[bH + h]);
    int h_base = b * T_seq * H + h;

    const precision_t* __restrict__ combined_h_base = &combined[cbase + h];
    const precision_t* __restrict__ combined_g_base = &combined[cbase + H + h];
    const precision_t* __restrict__ combined_p_base = &combined[cbase + H2 + h];

    int out_curr = out_base;
    int t_offset = 0;

    for (int t = 0; t < T_seq; t++) {
        // terminal[t] and observation[t] are emitted together after the prior step.
        if (terminals != NULL && to_float(terminals[b * T_seq + t]) != 0.0f) {
            h_t = 0.0f;
        }
        scan_h[h_base + t * H] = from_float(h_t);

        float hidden_val = to_float(__ldg(&combined_h_base[t_offset]));
        float gate_val = to_float(__ldg(&combined_g_base[t_offset]));
        float proj_val = to_float(__ldg(&combined_p_base[t_offset]));
        float x_val = to_float(__ldg(&input[out_base + t * H]));

        // h = (1-z)*h + z*h_tilde  (exact sigmoid; matches prior train log-space)
        float z = sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : sigmoid(hidden_val);
        h_t = lerp(h_t, h_tilde, z);

        float proj_sigmoid = sigmoid(proj_val);
        out[out_curr] = from_float(proj_sigmoid * h_t + (1.0f - proj_sigmoid) * x_val);
        h_t = to_float(from_float(h_t));

        out_curr += H;
        t_offset += H3;
    }

    next_state[bH + h] = from_float(h_t);
}

// Linear reverse scan. Cache is bf16 h only; a,z,h_tilde recomputed from gates in f32.
__global__ void mingru_scan_backward(PrefixScan scan,
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ grad_next_state) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    precision_t* __restrict__ grad_combined = scan.grad_combined.data;
    precision_t* __restrict__ grad_state = scan.grad_state.data;
    precision_t* __restrict__ grad_input = scan.grad_input.data;
    const precision_t* __restrict__ combined = scan.combined_ptr;
    const precision_t* __restrict__ input = scan.input_ptr;
    const precision_t* __restrict__ terminals = scan.terminals_ptr;
    const precision_t* __restrict__ scan_h = scan.scan_h.data;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int bHT = b * H * T_seq;
    int cbase = 3 * bHT;
    int H3 = 3 * H;
    int H2 = 2 * H;
    const int state_idx = b * H + h;
    const int out_base = bHT + h;
    const int h_base = b * T_seq * H + h;

    const precision_t* __restrict__ combined_h_base = &combined[cbase + h];
    const precision_t* __restrict__ combined_g_base = &combined[cbase + H + h];
    const precision_t* __restrict__ combined_p_base = &combined[cbase + H2 + h];

    precision_t* __restrict__ grad_combined_h_base = &grad_combined[cbase + h];
    precision_t* __restrict__ grad_combined_g_base = &grad_combined[cbase + H + h];
    precision_t* __restrict__ grad_combined_p_base = &grad_combined[cbase + H2 + h];

    // dh flowing into h_t from the future (and grad_next at t=T).
    float dh = to_float(grad_next_state[state_idx]);

    for (int t = T_seq; t >= 1; --t) {
        int t0 = t - 1;  // 0-based step
        int t_offset = t0 * H3;
        int input_idx = out_base + t0 * H;

        float h_prev = to_float(__ldg(&scan_h[h_base + (t - 1) * H]));

        float hidden_val = to_float(__ldg(&combined_h_base[t_offset]));
        float gate_val = to_float(__ldg(&combined_g_base[t_offset]));
        float proj_val = to_float(__ldg(&combined_p_base[t_offset]));
        float x_val = to_float(__ldg(&input[input_idx]));
        float grad_out_val = to_float(__ldg(&grad_out[input_idx]));

        float z = sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : sigmoid(hidden_val);
        float h_t = lerp(h_prev, h_tilde, z);
        float proj_sigmoid = sigmoid(proj_val);

        // highway: out = s*h + (1-s)*x
        float dh_from_out = grad_out_val * proj_sigmoid;
        float grad_proj = grad_out_val * (h_t - x_val) * proj_sigmoid * (1.0f - proj_sigmoid);
        grad_input[input_idx] = from_float(grad_out_val * (1.0f - proj_sigmoid));
        grad_combined_p_base[t_offset] = from_float(grad_proj);

        float dh_total = dh + dh_from_out;

        // h = (1-z)*h_prev + z*h_tilde
        float d_h_prev = dh_total * (1.0f - z);
        float d_h_tilde = dh_total * z;
        float d_z = dh_total * (h_tilde - h_prev);

        // z = sigmoid(gate)
        float d_gate = d_z * z * (1.0f - z);
        // h_tilde = hidden+0.5  or  sigmoid(hidden)
        float d_hidden = (hidden_val >= 0.0f)
            ? d_h_tilde
            : d_h_tilde * h_tilde * (1.0f - h_tilde);

        grad_combined_h_base[t_offset] = from_float(d_hidden);
        grad_combined_g_base[t_offset] = from_float(d_gate);

        // terminal before this step zeroed h_prev contribution into this step;
        // after bwd through the step, cut gradient flow into pre-reset state.
        dh = d_h_prev;
        if (terminals != NULL &&
                to_float(terminals[b * T_seq + t0]) != 0.0f) {
            dh = 0.0f;
        }
    }

    grad_state[state_idx] = from_float(dh);
}

// Coalesced T-tile load + sequential apply. 32 h-threads apply after the load.
// Use when T is long and seq occupancy B*H is not already huge.
#define MINGRU_TILE 32

__global__ void mingru_scan_forward_row(PrefixScan scan) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y * MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H, bHT = b * H * T_seq, cbase = 3 * bHT;
    float h_t = h_ok ? to_float(scan.state_ptr[b * H + h]) : 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = 0; c < (T_seq + MINGRU_TILE - 1) / MINGRU_TILE; c++) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            float hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            int nloc = min(MINGRU_TILE, T_seq - c * MINGRU_TILE);
            for (int i = 0; i < nloc; i++) {
                if (sm_term[i][hx] != 0.0f) {
                    h_t = 0.0f;
                }
                int tt = c * MINGRU_TILE + i;
                scan.scan_h.data[bHT + tt * H + h] = from_float(h_t);
                h_t = lerp(h_t, sm_ht[i][hx], sm_z[i][hx]);
                float sv = sm_s[i][hx];
                scan.out.data[bHT + tt * H + h] =
                    from_float(sv * h_t + (1.0f - sv) * sm_x[i][hx]);
                h_t = to_float(from_float(h_t));
            }
        }
        __syncthreads();
    }
    if (t_local == 0 && h_ok) {
        scan.next_state.data[b * H + h] = from_float(h_t);
    }
}

__global__ void mingru_scan_backward_row(PrefixScan scan,
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ grad_next_state) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y * MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H, bHT = b * H * T_seq, cbase = 3 * bHT;
    float dh = h_ok ? to_float(grad_next_state[b * H + h]) : 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hp[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_go[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hid[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = (T_seq + MINGRU_TILE - 1) / MINGRU_TILE - 1; c >= 0; c--) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f;
        float h_prev = 0.0f, gout = 0.0f, hidden = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            h_prev = to_float(scan.scan_h.data[bHT + t * H + h]);
            gout = to_float(grad_out[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_hp[t_local][hx] = h_prev;
        sm_go[t_local][hx] = gout;
        sm_hid[t_local][hx] = hidden;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            for (int i = min(MINGRU_TILE, T_seq - c * MINGRU_TILE) - 1; i >= 0; i--) {
                int tt = c * MINGRU_TILE + i;
                z = sm_z[i][hx];
                s = sm_s[i][hx];
                gout = sm_go[i][hx];
                h_tilde = sm_ht[i][hx];
                h_prev = sm_hp[i][hx];
                float h_t = lerp(h_prev, h_tilde, z);
                float dh_total = dh + gout * s;
                float d_h_tilde = dh_total * z;
                int off = tt * H3 + h;
                scan.grad_input.data[bHT + tt * H + h] =
                    from_float(gout * (1.0f - s));
                scan.grad_combined.data[cbase + off] = from_float(
                    sm_hid[i][hx] >= 0.0f ? d_h_tilde
                    : d_h_tilde * h_tilde * (1.0f - h_tilde));
                scan.grad_combined.data[cbase + H + off] =
                    from_float(dh_total * (h_tilde - h_prev) * z * (1.0f - z));
                scan.grad_combined.data[cbase + 2 * H + off] =
                    from_float(gout * (h_t - sm_x[i][hx]) * s * (1.0f - s));
                dh = sm_term[i][hx] != 0.0f ? 0.0f : dh_total * (1.0f - z);
            }
        }
        __syncthreads();
    }
    if (t_local == 0 && h_ok) {
        scan.grad_state.data[b * H + h] = from_float(dh);
    }
}

__global__ void sum_rows_to_precision_kernel(precision_t* __restrict__ dst,
        const float* __restrict__ src, int R, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) {
        return;
    }
    float sum = 0.0f;
    for (int r = 0; r < R; r++) {
        sum += src[r * C + col];
    }
    dst[col] = from_float(sum);
}

// Decoder rows are [logits (od), value (vc)]; vc is 1 or the value bin count.
__global__ void assemble_decoder_grad(
        precision_t* __restrict__ dst, const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value, int B_TT, int od, int vc) {
    int cols = od + vc;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B_TT * cols) {
        return;
    }
    int row = idx / cols, col = idx % cols;
    dst[idx] = from_float((col < od)
        ? grad_logits[row * od + col] : grad_value[row * vc + col - od]);
}

constexpr int LAYER_NORM_THREADS = 256;
constexpr float LAYER_NORM_EPS = 1e-5f;

// Sum v across the block. Every thread receives the total.
__device__ __forceinline__ float layer_norm_block_sum(float v, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (int s = LAYER_NORM_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float total = smem[0];
    __syncthreads();
    return total;
}

// Parameter-free LayerNorm, one block per row: out = (x - mean) * rstd.
// rstd is stored for the backward pass when non-null.
__global__ void layer_norm_forward(precision_t* __restrict__ out,
        float* __restrict__ rstd, const precision_t* __restrict__ x, int H) {
    __shared__ float smem[LAYER_NORM_THREADS];
    const precision_t* row = x + (long)blockIdx.x * H;
    precision_t* dst = out + (long)blockIdx.x * H;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += LAYER_NORM_THREADS) {
        sum += to_float(row[i]);
    }
    float mean = layer_norm_block_sum(sum, smem) / H;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += LAYER_NORM_THREADS) {
        float d = to_float(row[i]) - mean;
        sq += d * d;
    }
    float r = rsqrtf(layer_norm_block_sum(sq, smem) / H + LAYER_NORM_EPS);
    for (int i = threadIdx.x; i < H; i += LAYER_NORM_THREADS) {
        dst[i] = from_float((to_float(row[i]) - mean) * r);
    }
    if (rstd != NULL && threadIdx.x == 0) {
        rstd[blockIdx.x] = r;
    }
}

// In-place LayerNorm backward from the normalized output y:
// dx = rstd * (g - mean(g) - y * mean(g * y)).
__global__ void layer_norm_backward(precision_t* __restrict__ grad,
        const precision_t* __restrict__ y, const float* __restrict__ rstd, int H) {
    __shared__ float smem[LAYER_NORM_THREADS];
    precision_t* g = grad + (long)blockIdx.x * H;
    const precision_t* yr = y + (long)blockIdx.x * H;
    float sum_g = 0.0f, sum_gy = 0.0f;
    for (int i = threadIdx.x; i < H; i += LAYER_NORM_THREADS) {
        float gi = to_float(g[i]);
        sum_g += gi;
        sum_gy += gi * to_float(yr[i]);
    }
    float mean_g = layer_norm_block_sum(sum_g, smem) / H;
    float mean_gy = layer_norm_block_sum(sum_gy, smem) / H;
    float r = rstd[blockIdx.x];
    for (int i = threadIdx.x; i < H; i += LAYER_NORM_THREADS) {
        g[i] = from_float(r * (to_float(g[i]) - mean_g - to_float(yr[i]) * mean_gy));
    }
}

static void layer_norm(Prec* out, float* rstd, Prec* x, cudaStream_t stream) {
    int H = x->shape[ndim(x->shape) - 1];
    int rows = numel(x->shape) / H;
    layer_norm_forward<<<rows, LAYER_NORM_THREADS, 0, stream>>>(out->data, rstd, x->data, H);
}

static void layer_norm_grad(Prec* grad, Prec* y, float* rstd, cudaStream_t stream) {
    int H = y->shape[ndim(y->shape) - 1];
    int rows = numel(y->shape) / H;
    layer_norm_backward<<<rows, LAYER_NORM_THREADS, 0, stream>>>(grad->data, y->data, rstd, H);
}

Prec encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    // Train acts register saved_input; rollout acts leave it null.
    if (a->saved_input.data) {
        puf_copy(&a->saved_input, &input, stream);
    }
    puf_mm(&input, &ew->weight, &a->out, stream);
    return a->out;
}

void encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    EncoderActivations* a = (EncoderActivations*)activations;
    // Last layer before join: nothing left on main to overlap, so sync dW.
    puf_mm_tn(&grad, &a->saved_input, &a->wgrad_scratch, stream);
}

void encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    Prec wt = {
        .data = ew->weight.data,
        .shape = {ew->out_dim, ew->in_dim},
    };
    puf_kaiming_init(&wt, sqrtf(2.0f), (*seed)++, stream);
}

void encoder_reg_params(void* w, Allocator* alloc) {
    EncoderWeights* ew = (EncoderWeights*)w;
    ew->weight = {.shape = {ew->out_dim, ew->in_dim}};
    alloc_register(alloc, &ew->weight);
}

void encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    *a = (EncoderActivations){
        .out =              {.shape = {B_TT, ew->out_dim}},
        .saved_input =      {.shape = {B_TT, ew->in_dim}},
        .wgrad_scratch =    {.shape = {ew->out_dim, ew->in_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->saved_input);
    alloc_register(grads, &a->wgrad_scratch);
}

void encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    a->out = {.shape = {B, ew->out_dim}};
    alloc_register(alloc, &a->out);
}

void* encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    EncoderWeights* ew = (EncoderWeights*)calloc(1, sizeof(EncoderWeights));
    ew->in_dim = e->in_dim; ew->out_dim = e->out_dim;
    return ew;
}

Prec decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    if (a->saved_input.data) {
        puf_copy(&a->saved_input, &input, stream);
    }
    puf_mm(&input, &dw->weight, &a->out, stream);
    return a->out;
}

void decoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    Prec wt = {
        .data = dw->weight.data,
        .shape = {dw->output_dim + dw->value_cols, dw->hidden_dim},
    };
    puf_kaiming_init(&wt, 1.0f, (*seed)++, stream);
    if (dw->cond_cols > 0) {
        cudaMemsetAsync(
            dw->weight.data + (long)dw->base_output_dim * dw->hidden_dim,
            0, (size_t)dw->cond_cols * dw->hidden_dim * sizeof(precision_t), stream);
    }
}

Prec decoder_plain_gap(void* w) {
    DecoderWeights* dw = (DecoderWeights*)w;
    if (dw->cond_cols <= 0) {
        return Prec{};
    }
    return {
        .data = dw->weight.data + (long)dw->base_output_dim * dw->hidden_dim,
        .shape = {dw->cond_cols, dw->hidden_dim},
    };
}

void decoder_reg_params(void* w, Allocator* alloc) {
    DecoderWeights* dw = (DecoderWeights*)w;
    dw->weight = {.shape = {dw->output_dim + dw->value_cols, dw->hidden_dim}};
    alloc_register(alloc, &dw->weight);
    if (dw->continuous) {
        dw->logstd = {.shape = {1, dw->output_dim}};
        alloc_register(alloc,&dw->logstd);
    }
}

void decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int cols = dw->output_dim + dw->value_cols;
    *a = (DecoderActivations){
        .out =              {.shape = {B_TT, cols}},
        .grad_out =         {.shape = {B_TT, cols}},
        .saved_input =      {.shape = {B_TT, dw->hidden_dim}},
        .grad_input =       {.shape = {B_TT, dw->hidden_dim}},
        .wgrad_scratch =    {.shape = {cols, dw->hidden_dim}},
        .logstd_scratch =   {.shape = {1, dw->output_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->saved_input);
    alloc_register(acts, &a->grad_out);
    alloc_register(acts, &a->grad_input);
    alloc_register(grads, &a->wgrad_scratch);
    if (dw->continuous) {
        alloc_register(grads, &a->logstd_scratch);
    }
}

void decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    a->out = {.shape = {B, dw->output_dim + dw->value_cols}};
    alloc_register(alloc, &a->out);
}

void* decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    DecoderWeights* dw = (DecoderWeights*)calloc(1, sizeof(DecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->base_output_dim = d->base_output_dim > 0 ? d->base_output_dim : d->output_dim;
    dw->cond_cols = d->cond_cols;
    dw->value_cols = d->value_cols;
    dw->continuous = d->continuous;
    return dw;
}

Prec decoder_backward(void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int B_TT = a->saved_input.shape[0];
    int od = dw->output_dim, vc = dw->value_cols;
    assemble_decoder_grad<<<grid_size(B_TT * (od + vc)), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B_TT, od, vc);
    // dW // dX: weight grad on side stream, dX on main (needed for residual chain).
    puf_mm_tn_async_after(&a->grad_out, &a->saved_input, &a->wgrad_scratch, stream);
    if (dw->continuous && grad_logstd.data != NULL) {
        sum_rows_to_precision_kernel<<<grid_size(dw->output_dim), BLOCK_SIZE, 0, stream>>>(
            a->logstd_scratch.data, grad_logstd.data, B_TT, dw->output_dim);
    }
    puf_mm_nn(&a->grad_out, &dw->weight, &a->grad_input, stream);
    return a->grad_input;
}

// With layer_norm, each layer projects LayerNorm(x) while its highway keeps
// the raw x, and the trunk output is normalized before the decoder.
struct MinGRUActivations {
    // Rollout
    Prec* combined;       // (B rollout, 3*H)[num_layers]
    Prec out;             // (B rollout, H)
    Prec next_state;      // (B rollout, H)
    Prec normed;          // (B rollout, H) projection input scratch
    // Training
    Prec* saved_inputs;   // (B, TT, H)[num_layers]
    Prec* normed_inputs;  // (B, TT, H)[num_layers]
    Float* input_rstd;    // (B, TT)[num_layers]
    PrefixScan* scan_bufs;           // [num_layers]
    Prec* combined_bufs;  // (B*TT, 3*H)[num_layers]
    Prec* wgrad_scratch;  // (3*H, H)[num_layers]
    Prec grad_input_buf;  // (B*TT, H)
    Prec grad_next_state; // (B, 1, H)
    // Both: normalized trunk output (B rollout, H) or (B, TT, H)
    Prec out_norm;
    Float out_rstd;       // (B, TT)
};

struct MinGRUWeights {
    int hidden, num_layers, horizon;
    bool layer_norm;
    Prec* weights;  // [num_layers]
};

// Zero recurrent layers select a stateless ReLU between encoder and decoder.
__global__ void stateless_relu(const precision_t* input, precision_t* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = from_float(fmaxf(to_float(input[i]), 0.0f));
}

__global__ void stateless_relu_backward(const precision_t* output,
        const precision_t* gradient, precision_t* result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = to_float(output[i]) > 0 ? gradient[i] : from_float(0);
}

Prec mingru_state_layer(Prec& state, int layer, int agent_off, int B) {
    long A = state.shape[1], H = state.shape[2];
    return {
        .data = state.data + ((long)layer * A + agent_off) * H,
        .shape = {B, H},
    };
}

void mingru_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        Prec w2d = {
            .data = m->weights[i].data,
            .shape = {3 * m->hidden, m->hidden},
        };
        puf_kaiming_init(&w2d, 1.0f, (*seed)++, stream);
    }
}

void mingru_reg_params(void* w, Allocator* alloc) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        m->weights[i] = {.shape = {3 * m->hidden, m->hidden}};
        alloc_register(alloc, &m->weights[i]);
    }
}

void mingru_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = m->hidden, TT = m->horizon, B = B_TT / TT;
    a->saved_inputs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->normed_inputs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->input_rstd = (Float*)calloc(m->num_layers, sizeof(Float));
    a->scan_bufs = (PrefixScan*)calloc(m->num_layers, sizeof(PrefixScan));
    a->combined_bufs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->wgrad_scratch = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->grad_input_buf = {.shape = {B_TT, H}};
    a->grad_next_state = {.shape = {B, 1, H}};
    alloc_register(acts, &a->grad_input_buf);
    alloc_register(acts, &a->grad_next_state);
    if (m->num_layers == 0) {
        a->out = {.shape = {B, TT, H}};
        alloc_register(acts, &a->out);
    }
    for (int i = 0; i < m->num_layers; i++) {
        a->scan_bufs[i] = {
            .B = B, .T = TT, .H = H,
            .scan_h =           {.shape = {B, TT, H}},
            .out =              {.shape = {B, TT, H}},
            .next_state =       {.shape = {B, 1, H}},
            .grad_combined =    {.shape = {B, TT, 3 * H}},
            .grad_state =       {.shape = {B, 1, H}},
            .grad_input =       {.shape = {B, TT, H}},
        };
        a->saved_inputs[i]  = {.shape = {B, TT, H}};
        a->combined_bufs[i] = {.shape = {B_TT, 3 * H}};
        a->wgrad_scratch[i] = {.shape = {3 * H, H}};
        alloc_register(acts, &a->saved_inputs[i]);
        alloc_register(acts, &a->combined_bufs[i]);
        alloc_register(acts, &a->scan_bufs[i].out);
        alloc_register(acts, &a->scan_bufs[i].next_state);
        alloc_register(acts, &a->scan_bufs[i].scan_h);
        alloc_register(acts, &a->scan_bufs[i].grad_combined);
        alloc_register(acts, &a->scan_bufs[i].grad_state);
        alloc_register(acts, &a->scan_bufs[i].grad_input);
        alloc_register(grads, &a->wgrad_scratch[i]);
        if (m->layer_norm) {
            a->normed_inputs[i] = {.shape = {B, TT, H}};
            a->input_rstd[i] = {.shape = {B, TT}};
            alloc_register(acts, &a->normed_inputs[i]);
            alloc_register(acts, &a->input_rstd[i]);
        }
    }
    if (m->layer_norm) {
        a->out_norm = {.shape = {B, TT, H}};
        a->out_rstd = {.shape = {B, TT}};
        alloc_register(acts, &a->out_norm);
        alloc_register(acts, &a->out_rstd);
    }
}

void mingru_reg_rollout(void* weights, void* activations,
        Allocator* alloc, int B_inf) {
    MinGRUWeights* w = (MinGRUWeights*)weights;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = w->hidden;
    a->combined = (Prec*)calloc(w->num_layers, sizeof(Prec));
    for (int i = 0; i < w->num_layers; i++) {
        a->combined[i] = {.shape = {B_inf, 3 * H}};
        alloc_register(alloc, &a->combined[i]);
    }
    a->out = {.shape = {B_inf, H}};
    a->next_state = {.shape = {B_inf, H}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->next_state);
    if (w->layer_norm) {
        a->normed = {.shape = {B_inf, H}};
        a->out_norm = {.shape = {B_inf, H}};
        alloc_register(alloc, &a->normed);
        alloc_register(alloc, &a->out_norm);
    }
}

void* mingru_create_weights(void* self) {
    Network* n = (Network*)self;
    MinGRUWeights* mw = (MinGRUWeights*)calloc(1, sizeof(MinGRUWeights));
    mw->hidden = n->hidden;
    mw->num_layers = n->num_layers;
    mw->horizon = n->horizon;
    mw->layer_norm = n->layer_norm;
    mw->weights = (Prec*)calloc(n->num_layers, sizeof(Prec));
    return mw;
}

Prec mingru_forward(void* w, Prec x, Prec state,
        void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = state.shape[1];
    int H = state.shape[2];
    if (m->num_layers == 0) {
        stateless_relu<<<grid_size(B * H), BLOCK_SIZE, 0, stream>>>(
            x.data, a->out.data, B * H);
        return a->out;
    }
    for (int i = 0; i < m->num_layers; i++) {
        Prec state_i = mingru_state_layer(state, i, 0, B);
        Prec projected = x;
        if (m->layer_norm) {
            layer_norm(&a->normed, NULL, &x, stream);
            projected = a->normed;
        }
        puf_mm(&projected, &m->weights[i], &a->combined[i], stream);
        mingru_gate<<<grid_size(B*H), BLOCK_SIZE, 0, stream>>>(
            a->out.data, a->next_state.data,
            a->combined[i].data, state_i.data, x.data, H, B);
        puf_copy(&state_i, &a->next_state, stream);
        x = a->out;
    }
    if (m->layer_norm) {
        layer_norm(&a->out_norm, NULL, &x, stream);
        return a->out_norm;
    }
    return x;
}

Prec mingru_forward_train(void* w, Prec x, Prec state, Prec terminals,
        void* activations, int agent_off, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = (int)x.shape[0];
    if (m->num_layers == 0) {
        int n = numel(x.shape);
        stateless_relu<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(x.data, a->out.data, n);
        return a->out;
    }
    for (int i = 0; i < m->num_layers; i++) {
        puf_copy(&a->saved_inputs[i], &x, stream);
        Prec state_i = mingru_state_layer(state, i, agent_off, B);
        Prec projected = x;
        if (m->layer_norm) {
            layer_norm(&a->normed_inputs[i], a->input_rstd[i].data, &x, stream);
            projected = a->normed_inputs[i];
        }
        puf_mm(&projected, &m->weights[i], &a->combined_bufs[i], stream);
        PrefixScan& scan = a->scan_bufs[i];
        scan.combined_ptr = a->combined_bufs[i].data;
        scan.state_ptr = state_i.data;
        scan.input_ptr = a->saved_inputs[i].data;
        scan.terminals_ptr = terminals.data;
        if (scan.T >= 256 && scan.B * scan.H <= 32768
                || scan.T >= 128 && scan.H <= 32) {
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_forward_row<<<grid, block, 0, stream>>>(scan);
        } else {
            mingru_scan_forward<<<grid_size(scan.B * scan.H), BLOCK_SIZE, 0, stream>>>(scan);
        }
        x = scan.out;
    }
    if (m->layer_norm) {
        layer_norm(&a->out_norm, a->out_rstd.data, &x, stream);
        return a->out_norm;
    }
    return x;
}

__global__ void add_kernel(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, int n) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n;
            idx += blockDim.x * gridDim.x) {
        dst[idx] = from_float(to_float(dst[idx]) + to_float(src[idx]));
    }
}

Prec mingru_backward(void* w, Prec grad, void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    if (m->num_layers == 0) {
        int n = numel(grad.shape);
        stateless_relu_backward<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
            a->out.data, grad.data, a->grad_input_buf.data, n);
        return a->grad_input_buf;
    }
    if (m->layer_norm) {
        layer_norm_grad(&grad, &a->out_norm, a->out_rstd.data, stream);
    }
    for (int i = m->num_layers - 1; i >= 0; i--) {
        PrefixScan& scan = a->scan_bufs[i];
        if (scan.T >= 256 && scan.B * scan.H <= 32768
                || scan.T >= 128 && scan.H <= 32) {
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_backward_row<<<grid, block, 0, stream>>>(
                scan, grad.data, a->grad_next_state.data);
        } else {
            mingru_scan_backward<<<grid_size(scan.B * scan.H), BLOCK_SIZE, 0,
                stream>>>(scan, grad.data, a->grad_next_state.data);
        }
        // dW on side stream (per-layer scratch); dX on main continues the bwd chain.
        Prec* projected = m->layer_norm ? &a->normed_inputs[i] : &a->saved_inputs[i];
        puf_mm_tn_async_after(&scan.grad_combined, projected,
            &a->wgrad_scratch[i], stream);
        puf_mm_nn(&scan.grad_combined, &m->weights[i], &a->grad_input_buf, stream);
        if (m->layer_norm) {
            layer_norm_grad(&a->grad_input_buf, projected, a->input_rstd[i].data, stream);
        }
        int n = numel(scan.grad_input.shape);
        add_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
            a->grad_input_buf.data, scan.grad_input.data, n);
        grad = a->grad_input_buf;
    }
    return grad;
}

struct Arch {
    Encoder encoder;
    Decoder decoder;
    Network network;
};

struct Activations {
    void* encoder;
    void* decoder;
    void* network;
};

struct Weights {
    void* encoder;
    void* decoder;
    void* network;
};

// ArchTrainLength narrows views inside the preallocated training capacity.
// It changes no parameter, pointer or rollout activation; graph nodes retain
// their own shape arguments. Call only between completed learner operations.
void ArchTrainLength(Weights& weights, Activations& activations, int batch, int time) {
    auto* encoder = (EncoderActivations*)activations.encoder;
    encoder->out.shape[0] = encoder->saved_input.shape[0] = batch * time;
    auto* decoder = (DecoderActivations*)activations.decoder;
    Prec* rows[] = {&decoder->out, &decoder->grad_out, &decoder->saved_input, &decoder->grad_input};
    for (Prec* tensor : rows) {
        tensor->shape[0] = batch * time;
    }
    auto* network = (MinGRUActivations*)activations.network;
    auto* recurrent = (MinGRUWeights*)weights.network;
    network->grad_input_buf.shape[0] = batch * time;
    if (recurrent->num_layers == 0) network->out.shape[1] = time;
    if (recurrent->layer_norm) {
        network->out_norm.shape[1] = network->out_rstd.shape[1] = time;
    }
    for (int layer = 0; layer < recurrent->num_layers; ++layer) {
        network->saved_inputs[layer].shape[1] = time;
        if (recurrent->layer_norm) {
            network->normed_inputs[layer].shape[1] = network->input_rstd[layer].shape[1] = time;
        }
        network->combined_bufs[layer].shape[0] = batch * time;
        PrefixScan& scan = network->scan_bufs[layer];
        scan.T = time;
        Prec* sequences[] = {&scan.scan_h, &scan.out, &scan.grad_combined, &scan.grad_input};
        for (Prec* tensor : sequences) {
            tensor->shape[1] = time;
        }
    }
}

Prec arch_forward(Arch* p, Weights& w, Activations& activations,
        Prec obs, Prec state, cudaStream_t stream) {
    Prec enc_out = p->encoder.forward(
        w.encoder, activations.encoder, obs, stream);
    Prec h = p->network.forward(
        w.network, enc_out, state, activations.network, stream);
    return p->decoder.forward(w.decoder, activations.decoder, h, stream);
}

void arch_backward(Arch* p, Weights& w,
        Activations& activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    int B = grad_logits.shape[0], TT = grad_logits.shape[1];
    Prec grad_h = p->decoder.backward(w.decoder,
        activations.decoder, *puf_squeeze(&grad_logits, 0),
        grad_logstd, *puf_squeeze(&grad_value, 0), stream);
    grad_h = p->network.backward(w.network,
        *puf_unsqueeze(&grad_h, 0, B, TT), activations.network, stream);
    p->encoder.backward(w.encoder, activations.encoder, grad_h, stream);
    puf_dw_join(stream); // sycn dW GEMMs before muon reads weight grads.
}

Activations arch_reg_train(Arch* p, Weights& w,
        Allocator* acts, Allocator* grads, int B_TT) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_train(w.encoder, a.encoder, acts, grads, B_TT);
    p->decoder.reg_train(w.decoder, a.decoder, acts, grads, B_TT);
    p->network.reg_train(w.network, a.network, acts, grads, B_TT);
    return a;
}

Activations arch_reg_rollout(Arch* p, Weights& w,
        Allocator* acts, int B_inf) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_rollout(w.encoder, a.encoder, acts, B_inf);
    p->decoder.reg_rollout(w.decoder, a.decoder, acts, B_inf);
    p->network.reg_rollout(w.network, a.network, acts, B_inf);
    return a;
}

void weights_init(Arch* p, Weights& w,
        uint64_t* seed, cudaStream_t stream) {
    p->encoder.init_weights(w.encoder, seed, stream);
    p->decoder.init_weights(w.decoder, seed, stream);
    p->network.init_weights(w.network, seed, stream);
}

Weights weights_create(Arch* p, Allocator* params) {
    Weights w;
    w.encoder = p->encoder.create_weights(&p->encoder);
    w.decoder = p->decoder.create_weights(&p->decoder);
    w.network = p->network.create_weights(&p->network);
    p->encoder.reg_params(w.encoder, params);
    p->decoder.reg_params(w.decoder, params);
    p->network.reg_params(w.network, params);
    return w;
}

// Custom architectures for specific envs. Not yet
// happy with the API, but we can't narrow it yet
// because fast, general encoder arch is an
// unsolved research problem.
#include "ocean.cu"

// Shape of one policy network. value_cols is 1 for a scalar value head or
// the bin count of a categorical value head.
struct ArchConfig {
    int input_size, hidden_size, num_layers, output_size, value_cols, horizon;
    bool continuous, layer_norm;
    int cond_cols;
};

// Build an Arch (ops + dims) for this env. Encoder/decoder algorithms are
// fixed at compile time; the config parameterizes shape.
// Arch has no heap state so this returns by value; callers store it wherever.
Arch build_arch(ArchConfig config) {
    Encoder encoder = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = config.input_size, .out_dim = config.hidden_size,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&encoder);
    Decoder decoder = {
        .forward = decoder_forward,
        .backward = decoder_backward,
        .init_weights = decoder_init_weights,
        .reg_params = decoder_reg_params,
        .reg_train = decoder_reg_train,
        .reg_rollout = decoder_reg_rollout,
        .create_weights = decoder_create_weights,
        .hidden_dim = config.hidden_size,
        .output_dim = config.output_size,
        .base_output_dim = config.output_size - config.cond_cols,
        .cond_cols = config.cond_cols,
        .value_cols = config.value_cols,
        .continuous = config.continuous,
        .activation_size = sizeof(DecoderActivations),
        .plain_gap = config.cond_cols > 0 ? decoder_plain_gap : NULL,
    };
    create_custom_decoder(&decoder);
    Network network = {
        .forward = mingru_forward,
        .forward_train = mingru_forward_train,
        .backward = mingru_backward,
        .init_weights = mingru_init_weights,
        .reg_params = mingru_reg_params,
        .reg_train = mingru_reg_train,
        .reg_rollout = mingru_reg_rollout,
        .create_weights = mingru_create_weights,
        .hidden = config.hidden_size,
        .num_layers = config.num_layers,
        .horizon = config.horizon,
        .layer_norm = config.layer_norm,
    };
    return Arch{
        .encoder = encoder, .decoder = decoder, .network = network,
    };
}

__global__ void muon_sum_sq_partials(float* __restrict__ partials,
        const precision_t* __restrict__ src, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        float v = to_float(src[i]);
        sum += v * v;
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, &partials[blockIdx.x], tid, blockDim.x, 1);
}

__global__ void muon_sum_sq_reduce(float* __restrict__ out,
        const float* __restrict__ partials, int num_blocks) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = (tid < num_blocks) ? partials[tid] : 0.0f;
    block_reduce_sum(sdata, out, tid, blockDim.x, 1);
}

// Global grad clip by L2, then Nesterov into f32 momentum buffer.
__global__ void muon_clip_nesterov(float* __restrict__ mb,
        precision_t* __restrict__ gc, const float* __restrict__ sum_sq_ptr,
        float max_norm, float eps, float mu, int n) {
    float clip_coef = fminf(max_norm / (sqrtf(*sum_sq_ptr) + eps), 1.0f);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]) * clip_coef;
        float m = mu * mb[idx] + g;
        mb[idx] = m;
        gc[idx] = from_float(g + mu * m);
    }
}

// x *= 1 / max(margin * sqrt(sum_sq), eps)  — NS input normalize
__global__ void muon_l2_normalize(precision_t* __restrict__ dst,
        const float* __restrict__ sum_sq_ptr, float margin, float eps, int n) {
    float inv_norm = 1.0f / fmaxf(margin * sqrtf(*sum_sq_ptr), eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(to_float(dst[idx]) * inv_norm);
    }
}

// dst = scale * src  (write NS result + aspect scale into flat grad buffer)
__global__ void muon_store_update(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(scale * to_float(src[idx]));
    }
}

// wb = wb * (1 - lr*wd) - lr * update  (update already scaled; one call for all params)
__global__ void muon_weight_update(float* __restrict__ wb,
        const precision_t* __restrict__ update,
        const float* __restrict__ lr_ptr, float wd, int n) {
    float lr = *lr_ptr;
    float wd_scale = 1.0f - lr * wd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        wb[idx] = wb[idx] * wd_scale - lr * to_float(update[idx]);
    }
}

// ANVIL (modded-nanogpt record 360). Both velocity rails are decayed sums of the
// clipped gradient: mb is the fast rail (beta = momentum), slow the long one.
__global__ void anvil_clip_rails(float* __restrict__ mb, float* __restrict__ slow,
        precision_t* __restrict__ gc, const float* __restrict__ sum_sq_ptr,
        float max_norm, float eps, float mu, float slow_beta, int n) {
    float clip_coef = fminf(max_norm / (sqrtf(*sum_sq_ptr) + eps), 1.0f);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]) * clip_coef;
        mb[idx] = mu * mb[idx] + g;
        slow[idx] = slow_beta * slow[idx] + g;
        gc[idx] = from_float(g);
    }
}

// Nesterov lookahead. A matrix looks ahead from the gradient toward the blend of
// both rails, each rescaled to a moving average; a vector keeps the fast rail.
__global__ void anvil_lookahead(precision_t* __restrict__ gc,
        const float* __restrict__ mb, const float* __restrict__ slow,
        float mu, float slow_beta, float fast_weight, bool matrix, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]);
        if (!matrix) {
            gc[idx] = from_float(g + mu * mb[idx]);
            return;
        }
        float blend = fast_weight * (1.0f - mu) * mb[idx]
            + (1.0f - fast_weight) * (1.0f - slow_beta) * slow[idx];
        gc[idx] = from_float(g + mu * (blend - g));
    }
}

// Lanes run along the longer matrix dimension. Each lane keeps an average of its
// mean squared update; gain is its inverse root, power its summed squares.
__global__ void anvil_lane_gain(float* __restrict__ energy, float* __restrict__ gain,
        float* __restrict__ power, const precision_t* __restrict__ x,
        float lane_beta, int R, int C) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int lanes = max(R, C);
    if (lane >= lanes) {
        return;
    }
    bool tall = R >= C;
    int length = tall ? C : R;
    float sum = 0.0f;
    for (int j = 0; j < length; ++j) {
        float v = to_float(x[tall ? (long)lane * C + j : (long)j * C + lane]);
        sum += v * v;
    }
    energy[lane] += (1.0f - lane_beta) * (sum / length - energy[lane]);
    gain[lane] = rsqrtf(fmaxf(energy[lane], 1e-10f));
    power[lane] = sum;
}

// sums = {sum power, sum power * gain^2}: the matrix norm squared before and after.
__global__ void anvil_lane_sums(float* __restrict__ sums,
        const float* __restrict__ gain, const float* __restrict__ power, int lanes) {
    __shared__ float sdata[512];
    int tid = threadIdx.x;
    float before = 0.0f, after = 0.0f;
    for (int i = tid; i < lanes; i += blockDim.x) {
        before += power[i];
        after += power[i] * gain[i] * gain[i];
    }
    sdata[tid] = before;
    sdata[blockDim.x + tid] = after;
    block_reduce_sum(sdata, sums, tid, blockDim.x, 2);
}

// dst = scale * lane gain * (norm before / norm after) * src
__global__ void anvil_lane_apply(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, const float* __restrict__ gain,
        const float* __restrict__ sums, float scale, int R, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < R * C) {
        int lane = R >= C ? idx / C : idx % C;
        float ratio = sqrtf(sums[0]) / fmaxf(sqrtf(sums[1]), 1e-10f);
        dst[idx] = from_float(scale * ratio * gain[lane] * to_float(src[idx]));
    }
}

// Norm control (modded-nanogpt records 29 and 46). Per matrix: an update that
// moves the weight outward has its radial component halved, an update smaller
// than the floor fraction of the weight norm is lifted to it, and after the step
// the weight is rescaled to the radius the radial move alone intended.
constexpr float kNormControlBrake = 0.5f;

// stats = {u.w, w.w, u.u} of one matrix; one block.
__global__ void norm_control_stats(float* __restrict__ stats,
        const precision_t* __restrict__ u, const float* __restrict__ w, int n) {
    __shared__ float sdata[3 * 256];
    int tid = threadIdx.x;
    float uw = 0.0f, ww = 0.0f, uu = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float a = to_float(u[i]), b = w[i];
        uw += a * b;
        ww += b * b;
        uu += a * a;
    }
    sdata[tid] = uw;
    sdata[blockDim.x + tid] = ww;
    sdata[2 * blockDim.x + tid] = uu;
    block_reduce_sum(sdata, stats, tid, blockDim.x, 3);
}

// plan = {shift, scale, radius}: the update becomes scale * (u + shift * w), and
// the pinned weight norm is radius. The brake and floor norms follow from stats
// in closed form because the brake only rescales u along w.
__global__ void norm_control_plan(float* __restrict__ plan,
        const float* __restrict__ stats, const float* __restrict__ lr_ptr, float floor) {
    float uw = stats[0], ww = fmaxf(stats[1], 1e-12f), uu = stats[2];
    float w_norm = fmaxf(sqrtf(ww), 1e-8f);
    float shift = 0.0f, along = uw, power = uu;
    if (uw < 0.0f) {
        shift = (kNormControlBrake - 1.0f) * uw / ww;
        along = kNormControlBrake * uw;
        power = uu + (kNormControlBrake * kNormControlBrake - 1.0f) * uw * uw / ww;
    }
    float u_norm = fmaxf(sqrtf(fmaxf(power, 0.0f)), 1e-8f);
    float scale = u_norm < floor * w_norm ? floor * w_norm / u_norm : 1.0f;
    plan[0] = shift;
    plan[1] = scale;
    plan[2] = fmaxf(w_norm - *lr_ptr * scale * along / w_norm, 1e-8f);
}

__global__ void norm_control_apply(precision_t* __restrict__ u,
        const float* __restrict__ w, const float* __restrict__ plan, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        u[idx] = from_float(plan[1] * (to_float(u[idx]) + plan[0] * w[idx]));
    }
}

// *out = sum of squares; one block.
__global__ void sum_sq_f32(float* __restrict__ out, const float* __restrict__ src, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        sum += src[i] * src[i];
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, out, tid, blockDim.x, 1);
}

__global__ void norm_control_pin(float* __restrict__ w, const float* __restrict__ sum_sq,
        const float* __restrict__ plan, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        w[idx] *= plan[2] / fmaxf(sqrtf(*sum_sq), 1e-8f);
    }
}

// Cautious weight decay: shrink only the weights the step is already shrinking,
// that is where the gate agrees in sign with the weight.
__device__ __forceinline__ float cautious_factor(float w, float gate, float lr, float wd) {
    return gate * w >= 0.0f ? 1.0f - lr * wd : 1.0f;
}

__global__ void cautious_decay_rail(float* __restrict__ w, const float* __restrict__ gate,
        const float* __restrict__ lr_ptr, float wd, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        w[idx] *= cautious_factor(w[idx], gate[idx], *lr_ptr, wd);
    }
}

__global__ void cautious_decay_update(float* __restrict__ w,
        const precision_t* __restrict__ gate, const float* __restrict__ lr_ptr,
        float wd, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        w[idx] *= cautious_factor(w[idx], to_float(gate[idx]), *lr_ptr, wd);
    }
}

// SOAP-Muon. Before Muon whitens a matrix update U, precondition it the way SOAP
// does: rotate into the eigenbasis of the row and column covariances of U, scale
// each rotated entry by its running second moment, and rotate back. The bases
// follow the covariances by one orthogonal-iteration step per optimizer step, the
// polar factor of covariance times basis from Newton-Schulz.
constexpr float kSoapCovarianceBeta = 0.95f;
constexpr float kSoapMomentBeta = 0.95f;
constexpr float kSoapEpsilon = 1e-8f;
constexpr int kSoapPolarSteps = 12;

__global__ void soap_identity(precision_t* __restrict__ q, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        q[idx] = from_float(idx / n == idx % n ? 1.0f : 0.0f);
    }
}

// x = 1.5 x - 0.5 t: one Newton-Schulz step toward the polar factor.
__global__ void soap_polar_step(precision_t* __restrict__ x,
        const precision_t* __restrict__ t, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = from_float(1.5f * to_float(x[idx]) - 0.5f * to_float(t[idx]));
    }
}

// u /= sqrt(v) after v tracks the second moment of u, with Adam's bias correction.
__global__ void soap_scale(precision_t* __restrict__ u, precision_t* __restrict__ v,
        const long* __restrict__ step, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = to_float(u[idx]);
        float moment = kSoapMomentBeta * to_float(v[idx]) + (1.0f - kSoapMomentBeta) * x * x;
        v[idx] = from_float(moment);
        float correction = 1.0f - powf(kSoapMomentBeta, (float)(*step + 1));
        u[idx] = from_float(x / (sqrtf(moment / correction) + kSoapEpsilon));
    }
}

// Snoo (Sparse Nesterov Outer Optimizer). Every interval steps the weights walk
// back to the last outer weights and Nesterov SGD moves those along the
// displacement the inner steps made.
__global__ void snoo_seed(float* __restrict__ outer, const float* __restrict__ w,
        const long* __restrict__ step, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && *step == 0) {
        outer[idx] = w[idx];
    }
}

__global__ void snoo_sync(float* __restrict__ w, float* __restrict__ outer,
        float* __restrict__ velocity, const long* __restrict__ step,
        int interval, float lr, float mu, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && (*step + 1) % interval == 0) {
        float delta = outer[idx] - w[idx];
        velocity[idx] = mu * velocity[idx] + delta;
        w[idx] = outer[idx] - lr * (delta + mu * velocity[idx]);
        outer[idx] = w[idx];
    }
}

// Tail EMA of the weights over about horizon steps, seeded by the first step.
__global__ void tail_ema_update(float* __restrict__ ema, const float* __restrict__ w,
        const long* __restrict__ step, float rate, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ema[idx] = *step == 0 ? w[idx] : ema[idx] + rate * (w[idx] - ema[idx]);
    }
}

__global__ void advance_step(long* __restrict__ step) {
    ++*step;
}

constexpr double ns_coeffs[5][3] = {
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
};

// Whitening cascade of ANVIL, re-derived for its record rather than taken from
// the Polar Express reference. Six maps against Muon's five.
constexpr double anvil_maps[6][3] = {
    {3.923798038567, -6.095026865488, 3.905234618423},
    {3.278126713798, -3.328923386476, 0.989127286973},
    {3.505298394150, -5.137358782410, 1.968325560615},
    {2.815058591845, -3.685181239622, 1.417196497642},
    {2.245503932403, -2.443826979899, 0.963091710461},
    {2.256537145403, -2.166840097229, 0.929501253245},
};
constexpr float anvil_slow_beta = 0.98f;
constexpr float anvil_fast_weight = 0.4385f;
constexpr float anvil_lane_beta = 0.9f;
constexpr float anvil_margin = 1.05f;

// Optimizer features beyond plain Muon; each is off at its zero value.
struct MuonOptions {
    double momentum;
    bool anvil;          // ANVIL rails, whitening cascade and lane equalizer
    bool norm_control;   // radial brake and radius pin per matrix
    float norm_floor;    // with norm control, least update norm as a fraction of the weight norm; 0 disables
    float weight_decay;  // cautious, per unit learning rate, matrices only
    int snoo_interval;   // inner steps per Snoo outer step
    float snoo_lr;
    float snoo_momentum;
    int tail_steps;      // horizon of the tail EMA that saves blend in
    bool soap;           // eigenbasis second-moment preconditioning ahead of Muon
};

// Fraction of the way a save moves from the last iterate to the tail EMA.
constexpr float kTailBlend = 0.65f;

// Muon optimizer. Our benchmarks show this is a major
// upgrade over Adam (weight decay not needed in RL).
struct Muon {
    MuonOptions options;
    // Scalars / scratch: raw device ptrs. Tensors: allocator.
    float* lr;
    long* step;            // optimizer steps taken; the device owns every schedule
    float* grad_norm;
    float* ns_norm;
    float* norm_partials;  // 256
    Float mb;              // flat momentum buffer (param-sized); ANVIL's fast rail
    Float slow;            // ANVIL's slow rail (param-sized)
    Float lane_energy;     // ANVIL's per-lane update energy, matrices in order
    float* lane_gain;      // ANVIL scratch, one per lane of the widest matrix
    float* lane_power;
    float* lane_sums;      // 2
    float* norm_stats;     // norm control scratch, 3
    float* norm_plan;      // norm control plan of every matrix, 3 each
    float* pin_sum_sq;     // 1
    Float outer;           // Snoo outer weights (param-sized when enabled)
    Float outer_velocity;  // Snoo outer momentum
    Float tail;            // tail EMA of the weights
    Prec soap;             // per matrix: row and column covariance and basis, second moment
    Prec soap_a, soap_b, soap_c, soap_d;  // SOAP scratch
    Prec gram, gram_buf, x_buf;
    Allocator* param_alloc;
};

// Offset in elements of a param in the flat weight and gradient buffers, which
// share one aligned layout including padding.
static long muon_param_offset(const Muon* m, const AllocEntry& e) {
    return ((char*)*e.data_ptr - (char*)m->param_alloc->mem) / sizeof(precision_t);
}

void muon_init(Muon* m, Allocator* param_alloc, const MuonOptions& options,
        Allocator* alloc) {
    m->options = options;
    m->param_alloc = param_alloc;
    cudaMalloc((void**)&m->lr, sizeof(float));
    cudaMalloc((void**)&m->step, sizeof(long));
    cudaMalloc((void**)&m->grad_norm, sizeof(float));
    cudaMalloc((void**)&m->ns_norm, sizeof(float));
    cudaMalloc((void**)&m->norm_partials, 256 * sizeof(float));
    long params = param_alloc->total_bytes / (long)sizeof(precision_t);
    m->mb = {.shape = {params}};
    alloc_register(alloc, &m->mb);
    m->slow = {.shape = {params}};
    alloc_register(alloc, &m->slow);
    long max_M = 0, max_N = 0, lanes = 0, matrices = 0, soap_total = 0;
    for (int _i = 0; _i < param_alloc->num_regs; _i++) {
        AllocEntry& e = param_alloc->regs[_i];
        if (ndim(e.shape) >= 2) {
            long R = e.shape[0], C = numel(e.shape) / R;
            max_M = max(max_M, min(R, C));
            max_N = max(max_N, max(R, C));
            lanes += max(R, C);
            soap_total += 2 * R * R + 2 * C * C + R * C;
            ++matrices;
        }
    }
    m->lane_energy = {.shape = {lanes}};
    alloc_register(alloc, &m->lane_energy);
    cudaMalloc((void**)&m->lane_gain, max_N * sizeof(float));
    cudaMalloc((void**)&m->lane_power, max_N * sizeof(float));
    cudaMalloc((void**)&m->lane_sums, 2 * sizeof(float));
    cudaMalloc((void**)&m->norm_stats, 3 * sizeof(float));
    cudaMalloc((void**)&m->norm_plan, 3 * matrices * sizeof(float));
    cudaMalloc((void**)&m->pin_sum_sq, sizeof(float));
    m->outer = {.shape = {options.snoo_interval > 0 ? params : 1}};
    alloc_register(alloc, &m->outer);
    m->outer_velocity = {.shape = {options.snoo_interval > 0 ? params : 1}};
    alloc_register(alloc, &m->outer_velocity);
    m->tail = {.shape = {options.tail_steps > 0 ? params : 1}};
    alloc_register(alloc, &m->tail);
    long soap_n = options.soap ? 1 : 0;
    m->soap = {.shape = {options.soap ? soap_total : 1}};
    m->soap_a = {.shape = {soap_n ? max_N : 1, soap_n ? max_N : 1}};
    m->soap_b = m->soap_a;
    m->soap_c = m->soap_a;
    m->soap_d = {.shape = {soap_n ? max_M : 1, soap_n ? max_N : 1}};
    for (Prec* buffer : {&m->soap, &m->soap_a, &m->soap_b, &m->soap_c, &m->soap_d}) {
        alloc_register(alloc, buffer);
    }
    m->gram =     {.shape = {max_M, max_M}};
    m->gram_buf = {.shape = {max_M, max_M}};
    m->x_buf =    {.shape = {max_M, max_N}};
    alloc_register(alloc, &m->gram);
    alloc_register(alloc, &m->gram_buf);
    alloc_register(alloc, &m->x_buf);
}

// Starts a fresh run of the optimizer: empty momentum and the given learning rate.
// The Snoo outer weights and the tail EMA seed themselves from step zero.
void muon_reset(Muon* m, float lr) {
    cudaMemcpy(m->lr, &lr, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(m->step, 0, sizeof(long));
    for (Float* state : {&m->mb, &m->slow, &m->lane_energy, &m->outer_velocity}) {
        cudaMemset(state->data, 0, numel(state->shape) * sizeof(float));
    }
    if (m->options.soap) {
        cudaMemset(m->soap.data, 0, numel(m->soap.shape) * sizeof(precision_t));
        long offset = 0;
        for (int _i = 0; _i < m->param_alloc->num_regs; _i++) {
            AllocEntry& e = m->param_alloc->regs[_i];
            if (ndim(e.shape) < 2) {
                continue;
            }
            long R = e.shape[0], C = numel(e.shape) / R;
            precision_t* rows = m->soap.data + offset + R * R + C * C;
            soap_identity<<<grid_size(R * R), BLOCK_SIZE>>>(rows, (int)R);
            soap_identity<<<grid_size(C * C), BLOCK_SIZE>>>(rows + R * R, (int)C);
            offset += 2 * R * R + 2 * C * C + R * C;
        }
    }
}

// Copies the weights a save publishes into out: the last iterate blended toward
// the tail EMA, each matrix rescaled to the norm it trained at. Averaging shrinks
// norms, and the network learned at the unaveraged scale.
void muon_ship_weights(Muon* m, Float weights, float* out) {
    long n = numel(weights.shape);
    cudaMemcpy(out, weights.data, n * sizeof(float), cudaMemcpyDeviceToHost);
    long steps = 0;
    cudaMemcpy(&steps, m->step, sizeof(long), cudaMemcpyDeviceToHost);
    if (m->options.tail_steps <= 0 || steps == 0) {
        return;
    }
    std::vector<float> ema(n);
    cudaMemcpy(ema.data(), m->tail.data, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int _i = 0; _i < m->param_alloc->num_regs; _i++) {
        AllocEntry& e = m->param_alloc->regs[_i];
        long offset = muon_param_offset(m, e);
        long ne = numel(e.shape);
        double before = 0.0, after = 0.0;
        for (long i = offset; i < offset + ne; ++i) {
            float shipped = out[i] + kTailBlend * (ema[i] - out[i]);
            before += (double)out[i] * out[i];
            after += (double)shipped * shipped;
            out[i] = shipped;
        }
        if (ndim(e.shape) >= 2 && after > 0.0) {
            float ratio = (float)sqrt(before / after);
            for (long i = offset; i < offset + ne; ++i) {
                out[i] *= ratio;
            }
        }
    }
}

// Replaces the R x C update u with its SOAP-preconditioned form. The state of
// this matrix starts at soap_offset of m->soap.
static void soap_precondition(Muon* m, Prec& u, long R, long C, long soap_offset,
        cudaStream_t stream) {
    precision_t* base = m->soap.data + soap_offset;
    Prec rows = {.data = base, .shape = {R, R}};
    Prec cols = {.data = base + R * R, .shape = {C, C}};
    Prec rows_basis = {.data = base + R * R + C * C, .shape = {R, R}};
    Prec cols_basis = {.data = base + 2 * R * R + C * C, .shape = {C, C}};
    Prec moment = {.data = base + 2 * R * R + 2 * C * C, .shape = {R, C}};
    puf_mm(&u, &u, &rows, stream, 1.0f - kSoapCovarianceBeta, kSoapCovarianceBeta);
    puf_mm_tn(&u, &u, &cols, stream, 1.0f - kSoapCovarianceBeta, kSoapCovarianceBeta);

    // One orthogonal-iteration step per basis: the polar factor of covariance times basis.
    auto follow = [&](Prec* covariance, Prec* basis, long n) {
        Prec x = {.data = m->soap_a.data, .shape = {n, n}};
        Prec gram = {.data = m->soap_b.data, .shape = {n, n}};
        Prec product = {.data = m->soap_c.data, .shape = {n, n}};
        int count = (int)(n * n);
        puf_mm_nn(covariance, basis, &x, stream);
        int blocks = min((int)grid_size(count), 256);
        muon_sum_sq_partials<<<blocks, 256, 0, stream>>>(m->norm_partials, x.data, count);
        muon_sum_sq_reduce<<<1, 256, 0, stream>>>(m->ns_norm, m->norm_partials, blocks);
        muon_l2_normalize<<<grid_size(count), BLOCK_SIZE, 0, stream>>>(
            x.data, m->ns_norm, 1.0f, 1e-7f, count);
        for (int i = 0; i < kSoapPolarSteps; ++i) {
            puf_mm_tn(&x, &x, &gram, stream);
            puf_mm_nn(&x, &gram, &product, stream);
            soap_polar_step<<<grid_size(count), BLOCK_SIZE, 0, stream>>>(
                x.data, product.data, count);
        }
        puf_copy(basis, &x, stream);
    };
    follow(&rows, &rows_basis, R);
    follow(&cols, &cols_basis, C);

    // Rotate in, scale by the second moment, rotate back.
    Prec rotated = {.data = m->soap_d.data, .shape = {R, C}};
    Prec mixed = {.data = m->soap_c.data, .shape = {R, C}};
    puf_mm_tn(&rows_basis, &u, &mixed, stream);
    puf_mm_nn(&mixed, &cols_basis, &rotated, stream);
    int count = (int)(R * C);
    soap_scale<<<grid_size(count), BLOCK_SIZE, 0, stream>>>(
        rotated.data, moment.data, m->step, count);
    puf_mm(&rotated, &cols_basis, &mixed, stream);
    puf_mm_nn(&rows_basis, &mixed, &u, stream);
}

void muon_step(Muon* m, Float weights, Prec grads,
        float max_grad_norm, cudaStream_t stream = 0) {
    const MuonOptions& o = m->options;
    int n_grad = (int)numel(grads.shape);
    int sum_blocks = min((int)grid_size(n_grad), 256);
    muon_sum_sq_partials<<<sum_blocks, 256, 0, stream>>>(
        m->norm_partials, grads.data, n_grad);
    muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
        m->grad_norm, m->norm_partials, sum_blocks);
    if (o.anvil) {
        anvil_clip_rails<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
            m->mb.data, m->slow.data, grads.data, m->grad_norm,
            max_grad_norm, 1e-6f, (float)o.momentum, anvil_slow_beta, n_grad);
    } else {
        muon_clip_nesterov<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
            m->mb.data, grads.data, m->grad_norm,
            max_grad_norm, 1e-6f, (float)o.momentum, n_grad);
    }
    if (o.snoo_interval > 0) {
        snoo_seed<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
            m->outer.data, weights.data, m->step, n_grad);
    }
    const double (*maps)[3] = o.anvil ? anvil_maps : ns_coeffs;
    int num_maps = o.anvil ? 6 : 5;
    float margin = o.anvil ? anvil_margin : 1.0f;
    long lane_offset = 0;
    long soap_offset = 0;
    long matrix = 0;

    // Per-param NS into workspace; write scaled update back into flat grads.
    // 1D params already hold their update in-place (scale 1).
    for (int _i = 0; _i < m->param_alloc->num_regs; _i++) {
        AllocEntry& e = m->param_alloc->regs[_i];
        long offset = muon_param_offset(m, e);
        precision_t* gc_ptr = grads.data + offset;
        long ne = numel(e.shape);
        if (o.anvil) {
            anvil_lookahead<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                gc_ptr, m->mb.data + offset, m->slow.data + offset,
                (float)o.momentum, anvil_slow_beta, anvil_fast_weight,
                ndim(e.shape) >= 2, (int)ne);
        }
        if (ndim(e.shape) < 2) {
            continue;
        }

        long R = e.shape[0], C = ne / R;
        long M = min(R, C);
        bool tall = R > C;
        Prec x = {.data = gc_ptr, .shape = {R, C}};
        Prec x_buf = {.data = m->x_buf.data, .shape = {R, C}};
        Prec gram = {.data = m->gram.data, .shape = {M, M}};
        Prec gram_buf = {.data = m->gram_buf.data, .shape = {M, M}};

        if (o.soap) {
            soap_precondition(m, x, R, C, soap_offset, stream);
            soap_offset += 2 * R * R + 2 * C * C + R * C;
        }

        int nblk = min((int)grid_size(ne), 256);
        muon_sum_sq_partials<<<nblk, 256, 0, stream>>>(
            m->norm_partials, x.data, (int)ne);
        muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
            m->ns_norm, m->norm_partials, nblk);
        muon_l2_normalize<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
            x.data, m->ns_norm, margin, 1e-7f, (int)ne);

        // Muon's 5 steps land in x_buf. 4 = you break it.
        for (int i = 0; i < num_maps; ++i) {
            Prec& src = (i % 2 == 0) ? x : x_buf;
            Prec& dst = (i % 2 == 0) ? x_buf : x;
            if (tall) {
                puf_mm_tn(&src, &src, &gram, stream);
            } else {
                puf_mm(&src, &src, &gram, stream);
            }
            puf_copy(&gram_buf, &gram, stream);
            puf_mm_nn(&gram, &gram, &gram_buf, stream,
                (float)maps[i][2], (float)maps[i][1]);
            puf_copy(&dst, &src, stream);
            if (tall) {
                puf_mm_nn(&src, &gram_buf, &dst,
                    stream, 1.0f, (float)maps[i][0]);
            } else {
                puf_mm_nn(&gram_buf, &src, &dst,
                    stream, 1.0f, (float)maps[i][0]);
            }
        }
        Prec& result = (num_maps % 2 == 0) ? x : x_buf;
        float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
        if (o.anvil) {
            long lanes = max(R, C);
            anvil_lane_gain<<<grid_size(lanes), BLOCK_SIZE, 0, stream>>>(
                m->lane_energy.data + lane_offset, m->lane_gain, m->lane_power,
                result.data, anvil_lane_beta, (int)R, (int)C);
            anvil_lane_sums<<<1, 256, 0, stream>>>(
                m->lane_sums, m->lane_gain, m->lane_power, (int)lanes);
            anvil_lane_apply<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                gc_ptr, result.data, m->lane_gain, m->lane_sums, scale, (int)R, (int)C);
            lane_offset += lanes;
        } else {
            muon_store_update<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                gc_ptr, result.data, scale, (int)ne);
        }
        if (o.norm_control) {
            float* plan = m->norm_plan + 3 * matrix;
            norm_control_stats<<<1, 256, 0, stream>>>(
                m->norm_stats, gc_ptr, weights.data + offset, (int)ne);
            norm_control_plan<<<1, 1, 0, stream>>>(
                plan, m->norm_stats, m->lr, o.norm_floor);
            norm_control_apply<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                gc_ptr, weights.data + offset, plan, (int)ne);
        }
        ++matrix;
    }
    muon_weight_update<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        weights.data, grads.data, m->lr, 0.0f, n_grad);

    // Matrices settle after the step: pin the radius, then decay what is aligned.
    matrix = 0;
    for (int _i = 0; _i < m->param_alloc->num_regs; _i++) {
        AllocEntry& e = m->param_alloc->regs[_i];
        if (ndim(e.shape) < 2) {
            continue;
        }
        long offset = muon_param_offset(m, e);
        int ne = (int)numel(e.shape);
        float* w = weights.data + offset;
        if (o.norm_control) {
            sum_sq_f32<<<1, 256, 0, stream>>>(m->pin_sum_sq, w, ne);
            norm_control_pin<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                w, m->pin_sum_sq, m->norm_plan + 3 * matrix, ne);
        }
        if (o.weight_decay > 0 && o.anvil) {
            cautious_decay_rail<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                w, m->slow.data + offset, m->lr, o.weight_decay, ne);
        } else if (o.weight_decay > 0) {
            cautious_decay_update<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
                w, grads.data + offset, m->lr, o.weight_decay, ne);
        }
        ++matrix;
    }
    if (o.snoo_interval > 0) {
        snoo_sync<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
            weights.data, m->outer.data, m->outer_velocity.data, m->step,
            o.snoo_interval, o.snoo_lr, o.snoo_momentum, n_grad);
    }
    if (o.tail_steps > 0) {
        tail_ema_update<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
            m->tail.data, weights.data, m->step, 2.0f / (o.tail_steps + 1), n_grad);
    }
    advance_step<<<1, 1, 0, stream>>>(m->step);
}

// Train layout is (B, T). Views are sliced each mb; scratch is allocated.
struct TrainGraph {
    const float* mb_importance; // Optional replay correction, one weight per trajectory.
    Prec mb_state;       // view into train_state (L, A, H); read with agent_off
    Prec mb_obs;         // view (B, T, input_size)
    Float mb_actions;    // view (B, T, num_atns)
    Prec mb_logprobs;    // view (B, T)
    Prec mb_terminals;   // view (B, T)
    Prec mb_rewards;     // view (B, T)
    Prec mb_advantages;  // scratch
    Prec mb_values;      // view: frozen rollout V (vf-clip)
    Prec mb_returns;     // view: aliases mb_gae_v after GAE (V+A)
    Prec mb_action_mask; // view (B, T, mask_size)
    Prec mb_expert;      // view (B, T) imitation weight; NaN for free rows
    Prec mb_group_adv;   // view (B, T) RLOO group advantage; NaN for non-group rows
    Float mb_teacher;    // view (B, T, num_atns) teacher's action; null without a teacher
    Prec mb_imp;         // scratch
    Prec mb_gae_v;       // scratch: live V in, overwritten with returns
};

void register_train_buffers(TrainGraph& bufs, Allocator* alloc, int B, int T) {
    bufs = (TrainGraph){
        .mb_advantages =    {.shape = {B, T}},
        .mb_imp =           {.shape = {B, T}},
        .mb_gae_v =         {.shape = {B, T}},
    };
    alloc_register(alloc, &bufs.mb_advantages);
    alloc_register(alloc, &bufs.mb_imp);
    alloc_register(alloc, &bufs.mb_gae_v);
}

// TODO: test whether these finite/clamp guards improve continuous-control stability
// or just hide bad logits/actions.
__device__ __forceinline__ float finite_or_clamp(float x, float lo, float hi) {
    if (isnan(x)) {
        return 0.0f;
    }
    if (isinf(x)) {
        return x > 0.0f ? hi : lo;
    }
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float safe_continuous_mean(const precision_t* logits, int idx) {
    return finite_or_clamp(to_float(logits[idx]), -1.0e6f, 1.0e6f);
}

__device__ __forceinline__ float safe_continuous_logstd(const precision_t* logstd, int idx) {
    return finite_or_clamp(to_float(logstd[idx]), -20.0f, 2.0f);
}

// Value head decoding. bins == 0 reads one scalar column. Otherwise the
// columns are logits over bins evenly spaced on [min, max], trained with the
// HL-Gauss cross-entropy (Farebrother et al. 2024) and read as their mean.
struct ValueHead {
    int bins;
    float min, max;
};

__host__ __device__ __forceinline__ int value_cols(ValueHead head) {
    return head.bins > 0 ? head.bins : 1;
}

__device__ __forceinline__ float value_bin_center(ValueHead head, int i) {
    return head.min + (i + 0.5f) * (head.max - head.min) / head.bins;
}

// Softmax of the value logits into probs (sized bins); returns the mean value.
__device__ __forceinline__ float value_bin_probs(const precision_t* __restrict__ logits,
        ValueHead head, float* probs) {
    float max_logit = -INFINITY;
    for (int i = 0; i < head.bins; ++i) {
        max_logit = fmaxf(max_logit, to_float(logits[i]));
    }
    float sum = 0.0f;
    for (int i = 0; i < head.bins; ++i) {
        probs[i] = __expf(to_float(logits[i]) - max_logit);
        sum += probs[i];
    }
    float mean = 0.0f;
    for (int i = 0; i < head.bins; ++i) {
        probs[i] /= sum;
        mean += probs[i] * value_bin_center(head, i);
    }
    return mean;
}

constexpr int VALUE_MAX_BINS = 128;

__device__ __forceinline__ float value_estimate(const precision_t* __restrict__ logits,
        ValueHead head) {
    if (head.bins == 0) {
        return to_float(logits[0]);
    }
    float probs[VALUE_MAX_BINS];
    return value_bin_probs(logits, head, probs);
}

enum LossIdx {
    LOSS_PG = 0, LOSS_VF = 1, LOSS_ENT = 2, LOSS_TOTAL = 3,
    LOSS_OLD_APPROX_KL = 4, LOSS_APPROX_KL = 5, LOSS_CLIPFRAC = 6,
    LOSS_IMP = 7, LOSS_IMITATION = 8, LOSS_TEACHER = 9, LOSS_EXPERT = 10,
    LOSS_N = 11, NUM_LOSSES = 12,
};

constexpr int PPO_THREADS = 256;

// Per-env from ENV_HEADER (ocean/<env>/<env>.h).
#ifndef NUM_ATNS
#error "ENV_HEADER must #define NUM_ATNS (number of action heads)"
#endif
#ifndef ACT_SIZES
#error "ENV_HEADER must #define ACT_SIZES { ... } (classes per head)"
#endif
// Exact max head width for this env build — discrete logit cache size.
constexpr int ppo_max_head_classes() {
    constexpr int s[] = ACT_SIZES;
    int m = 0;
    for (int i = 0; i < NUM_ATNS; i++) {
        if (s[i] > m) {
            m = s[i];
        }
    }
    return m > 0 ? m : 1;
}
constexpr int PPO_MAX_HEAD_A = ppo_max_head_classes();

// Fused loss function. PPO clipped loss + value + entropy
// buffers + args are quite complex. We do the entire
// forward + backwards pass for the full loss function in one kernel
struct PPOGraphArgs {
    precision_t* imp;
    const float* actions;
    const precision_t* old_logprobs;
    const precision_t* advantages;
    const precision_t* values;
    const precision_t* returns;
    const float* importance;
    const precision_t* expert;
    const float* teacher;
};

struct PPOKernelArgs {
    float* grad_logits;
    float* grad_logstd; // For continuous actions
    float* grad_values_pred; // (N, T, value_cols)
    const float* new_logprobs;
    const precision_t* logits;
    const precision_t* logstd; // Continuous only
    const precision_t* values_pred;
    const int* act_sizes;
    const precision_t* action_mask; // (N, T, A_total); always present
    int num_atns;
    float clip_coef, vf_clip_coef, vf_coef;
    const float* ent_coef;  // device ptr — host by-value bakes into CUDA graphs
    const float* teacher_coef;
    // adv_stats holds the minibatch's free-row advantage (mean, 1 / (std + 1e-8)),
    // or is NULL to train on raw advantages.
    const float* adv_stats;
    int T_seq, A_total, N;
    ValueHead value_head;
    bool is_continuous;
    bool spo;
    bool dealias_time;
    bool aim_on_combat;
};

// Channels of the per-block advantage partials: free-row count, sum, sum of squares.
constexpr int ADV_STATS_N = 3;

struct PPOBufs {
    Float grad_logits, grad_values, grad_logstd;
    Float new_logprobs;  // (N, T) written by cache_imp_and_v
    Float ppo_partials;
    float* ent_coef;     // device scalar (graphs cannot bake host by-value)
    float* teacher_coef; // device scalar
    Float adv_partials;  // (ppo_grid, 3) free-row count, sum and sum of squares
    float* adv_stats;    // device (mean, inv_std) for train.norm_adv
};

void register_ppo_buffers(PPOBufs& bufs, Allocator* alloc, int N, int T, int A_total,
        int value_columns, bool is_continuous) {
    long total = (long)N * T;
    int ppo_grid = ((int)total + PPO_THREADS - 1) / PPO_THREADS;
    bufs = (PPOBufs){
        .grad_logits = {.shape = {N, T, A_total}},
        .grad_values = {.shape = {N, T, value_columns}},
        .grad_logstd = {.shape = {N, T, A_total}},
        .new_logprobs = {.shape = {N, T}},
        .ppo_partials = {.shape = {ppo_grid * LOSS_N}},
        .ent_coef = NULL,
        .teacher_coef = NULL,
        .adv_partials = {.shape = {ppo_grid * ADV_STATS_N}},
        .adv_stats = NULL,
    };
    alloc_register(alloc, &bufs.grad_logits);
    alloc_register(alloc, &bufs.grad_values);
    alloc_register(alloc, &bufs.new_logprobs);
    if (is_continuous) {
        alloc_register(alloc, &bufs.grad_logstd);
    }
    alloc_register(alloc, &bufs.ppo_partials);
    alloc_register(alloc, &bufs.adv_partials);
    cudaMalloc((void**)&bufs.ent_coef, sizeof(float));
    cudaMalloc((void**)&bufs.teacher_coef, sizeof(float));
    cudaMemset(bufs.teacher_coef, 0, sizeof(float));
    cudaMalloc((void**)&bufs.adv_stats, 2 * sizeof(float));
}

// Discrete only. mask is always present (env mask or synthetic all-ones).
__device__ __forceinline__ float load_logit_masked(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int a,
        const precision_t* __restrict__ mask, int mask_base) {
    float l = to_float(logits[logits_base + logits_offset + a]);
    float m = to_float(mask[mask_base + logits_offset + a]);
    if (m == 0.0f) {
        l = -1e4f;
    }
    return l;
}

// Shared by sample_logits + ppo_loss. Fills cache[0..A) (sized PPO_MAX_HEAD_A).
__device__ __forceinline__ float ppo_discrete_logsumexp(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int A,
        const precision_t* __restrict__ mask, int mask_base,
        float* __restrict__ cache) {
    float max_logit = -INFINITY;
    float sum = 0.0f;
    for (int a = 0; a < A; ++a) {
        float l = load_logit_masked(
            logits, logits_base, logits_offset, a, mask, mask_base);
        cache[a] = l;
        if (l > max_logit) {
            sum *= __expf(max_logit - l);
            max_logit = l;
        }
        sum += __expf(l - max_logit);
    }
    return max_logit + __logf(sum);
}

__device__ __forceinline__ void ppo_continuous_head(
        float mean, float log_std, float action,
        float* out_logp, float* out_entropy) {
    constexpr float HALF_LOG_2PI = 0.9189385332046727f;
    constexpr float HALF_1_PLUS_LOG_2PI = 1.4189385332046727f;
    float std = __expf(log_std);
    float normalized = (action - mean) / std;
    *out_logp = -0.5f * normalized * normalized - HALF_LOG_2PI - log_std;
    *out_entropy = HALF_1_PLUS_LOG_2PI + log_std;
}

// After decoder GEMM, before GAE. One logit walk: live V, ρ, logp=logit-lse.
// logp is written into grad_logits (overwritten with grads after GAE).
__global__ void cache_imp_and_v(
        Prec dec_out,
        const float* __restrict__ actions,
        const precision_t* __restrict__ old_logprobs,
        const precision_t* __restrict__ action_mask,
        const precision_t* __restrict__ expert,
        Prec logstd,
        const int* __restrict__ act_sizes,
        precision_t* __restrict__ imp_out,
        precision_t* __restrict__ value_out,
        float* __restrict__ logps,
        float* __restrict__ new_lp_out,
        ValueHead value_head,
        bool dealias_time = false,
        bool aim_on_combat = false) {
    int NT = (int)dec_out.shape[0] * (int)dec_out.shape[1];
    int fused_cols = (int)dec_out.shape[2];
    int A_total = fused_cols - value_cols(value_head);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    int logits_base = idx * fused_cols;
    int at_base = idx * A_total;
    precision_t* logits = dec_out.data;
    value_out[idx] = from_float(value_estimate(logits + logits_base + A_total, value_head));

    float new_lp = 0.0f;
    if (logstd.data) {
        for (int h = 0; h < NUM_ATNS; ++h) {
            float lp, ent;
            ppo_continuous_head(
                safe_continuous_mean(logits, logits_base + h),
                safe_continuous_logstd(logstd.data, h),
                actions[idx * NUM_ATNS + h], &lp, &ent);
            new_lp += lp;
        }
    } else {
#ifdef PUF_CONDITIONAL_GROUPS
        new_lp = ConditionalLogProb(logits + logits_base,
            actions + idx * NUM_ATNS, logps + at_base, dealias_time, aim_on_combat);
#else
#ifdef PUFFER_NETHACK
        int verb = (int)actions[idx * NUM_ATNS];
#endif
        int logits_offset = 0;
        for (int h = 0; h < NUM_ATNS; ++h) {
            int A = act_sizes[h];
            float cache[PPO_MAX_HEAD_A];
            float lse = ppo_discrete_logsumexp(
                logits, logits_base, logits_offset, A,
                action_mask, at_base, cache);
            for (int a = 0; a < A; ++a) {
                logps[at_base + logits_offset + a] = cache[a] - lse;
            }
#ifdef PUFFER_NETHACK
            int used = nethack_head_used(verb, h);
            if (used) {
                int act = (int)actions[idx * NUM_ATNS + h];
                if (h == 0) {
                    float mix = 1.0f;
                    new_lp += nethack_verb_train_logp(
                        action_mask + at_base + logits_offset, A,
                        cache[act] - lse, &mix);
                } else {
                    new_lp += cache[act] - lse;
                }
            }
#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif
            logits_offset += A;
        }
#endif
    }
    new_lp_out[idx] = new_lp;
    imp_out[idx] = from_float(isnan(to_float(expert[idx]))
        ? __expf(new_lp - to_float(old_logprobs[idx])) : 1.0f);
}

Prec arch_forward_train(Arch* p, Weights& w,
        Activations& activations, Prec x,
        Prec state, Prec terminals, int agent_off,
        TrainGraph& g, Prec logstd, int* act_sizes,
        float* logps, float* new_lp, ValueHead value_head,
        bool dealias_time, bool aim_on_combat, cudaStream_t stream) {
    int B = x.shape[0], TT = x.shape[1];
    Prec h = p->encoder.forward(w.encoder,
        activations.encoder, *puf_squeeze(&x, 0), stream);
    h = p->network.forward_train(w.network, *puf_unsqueeze(&h, 0, B, TT),
        state, terminals, activations.network, agent_off, stream);
    Prec dec_out = p->decoder.forward(
        w.decoder, activations.decoder, *puf_squeeze(&h, 0), stream);
    Prec dec = *puf_unsqueeze(&dec_out, 0, B, TT);
    cache_imp_and_v<<<grid_size(B * TT), BLOCK_SIZE, 0, stream>>>(
        dec, g.mb_actions.data, g.mb_logprobs.data, g.mb_action_mask.data,
        g.mb_expert.data, logstd, act_sizes, g.mb_imp.data, g.mb_gae_v.data,
        logps, new_lp, value_head, dealias_time, aim_on_combat);
    return dec;
}

// Clipped scalar value loss 0.5 * max((v-r)^2, (v_clip-r)^2); writes scale * dL/dv.
// When the clipped term wins, v_clip is constant in v, so the gradient is 0.
__device__ __forceinline__ float value_clipped_loss(float pred, float old, float ret,
        float clip, float scale, float* grad) {
    float clipped = old + fmaxf(-clip, fminf(clip, pred - old));
    float unclipped_loss = (pred - ret) * (pred - ret);
    float clipped_loss = (clipped - ret) * (clipped - ret);
    *grad = scale * ((clipped_loss > unclipped_loss) ? 0.0f : (pred - ret));
    return 0.5f * fmaxf(unclipped_loss, clipped_loss);
}

// HL-Gauss cross-entropy against a Gaussian of width 0.75 bins centered on
// the clamped return, integrated over each bin; writes scale * (probs - target).
__device__ __forceinline__ float value_hl_gauss_loss(const precision_t* __restrict__ logits,
        ValueHead head, float ret, float scale, float* grad) {
    float width = (head.max - head.min) / head.bins;
    float inv = 1.0f / (0.75f * width * 1.41421356f);
    float target = fminf(head.max, fmaxf(head.min, ret));
    float lo = erff((head.min - target) * inv);
    float norm = erff((head.max - target) * inv) - lo;
    float probs[VALUE_MAX_BINS];
    value_bin_probs(logits, head, probs);
    float loss = 0.0f;
    for (int i = 0; i < head.bins; ++i) {
        float hi = erff((head.min + (i + 1) * width - target) * inv);
        float p = (hi - lo) / norm;
        lo = hi;
        loss -= p * __logf(fmaxf(probs[i], 1e-30f));
        grad[i] = scale * (probs[i] - p);
    }
    return loss;
}

__global__ void ppo_loss_compute(
        float* __restrict__ ppo_partials,
        PPOKernelArgs a, PPOGraphArgs g) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int total_elements = a.N * a.T_seq;
    float inv_NT = 1.0f / float(total_elements);

    __shared__ float block_losses[LOSS_N][PPO_THREADS];
    for (int c = 0; c < LOSS_N; c++) {
        block_losses[c][tid] = 0.0f;
    }

    if (idx < total_elements) {
        int nt = idx;
        int vc = value_cols(a.value_head);
        int logits_base = nt * (a.A_total + vc);
        int at_base = nt * a.A_total;  // logits-grad + mask base (A_total cols)

        // An expert row trains only the imitation term: its action came from
        // the expert, so it carries no policy-gradient, value or entropy term.
        float expert_weight = to_float(g.expert[nt]);
        bool expert = !isnan(expert_weight);
        float free = expert ? 0.0f : 1.0f;
        float adv_for_pg = to_float(g.advantages[nt]);
        if (a.adv_stats) {
            adv_for_pg = (adv_for_pg - a.adv_stats[0]) * a.adv_stats[1];
        }
        float ret = to_float(g.returns[nt]);
        float ent_coef = *a.ent_coef;
        float d_entropy_term = inv_NT * (-ent_coef) * free;
        float logratio = expert ? 0.0f : a.new_logprobs[nt] - to_float(g.old_logprobs[nt]);
        float ratio = __expf(logratio);

        float v_loss = free * (a.value_head.bins > 0
            ? value_hl_gauss_loss(a.values_pred + logits_base, a.value_head, ret,
                free * inv_NT * a.vf_coef, a.grad_values_pred + nt * vc)
            : value_clipped_loss(to_float(a.values_pred[logits_base]),
                to_float(g.values[nt]), ret, a.vf_clip_coef,
                free * inv_NT * a.vf_coef, a.grad_values_pred + nt));
        float weight = g.importance ? g.importance[nt / a.T_seq] : 1.0f;
        float wa = -weight * adv_for_pg * free;
        float pg_loss, d_new_logp;
        if (a.spo) {
            // Simple Policy Optimization (Xie et al., ICML 2025): quadratic TV
            // trust-region penalty around ratio = 1, clamped at r <= 10 for
            // stability on near-zero old-policy logits.
            float r_spo = fminf(ratio, 10.0f);
            float diff = r_spo - 1.0f;
            float abs_wa = fabsf(wa);
            pg_loss = wa * r_spo + (abs_wa / (2.0f * a.clip_coef)) * diff * diff;
            float d_ratio = (wa + (abs_wa / a.clip_coef) * diff) * inv_NT;
            d_new_logp = expert ? -expert_weight * weight * inv_NT : d_ratio * r_spo;
        } else {
            float clip_lo = 1.0f - a.clip_coef;
            float clip_hi = 1.0f + a.clip_coef;
            float ratio_clipped = fmaxf(clip_lo, fminf(clip_hi, ratio));
            float pg_loss1 = wa * ratio;
            float pg_loss2 = wa * ratio_clipped;
            pg_loss = fmaxf(pg_loss1, pg_loss2);
            float d_ratio = wa * inv_NT;
            if (pg_loss2 > pg_loss1 && (ratio <= clip_lo || ratio >= clip_hi)) {
                d_ratio = 0.0f;
            }
            d_new_logp = expert ? -expert_weight * weight * inv_NT : d_ratio * ratio;
        }
        float imitation = expert ? -expert_weight * a.new_logprobs[nt] : 0.0f;

        // Free rows also imitate the teacher's sampled action, an unbiased
        // estimate of the cross-entropy to its distribution.
        const float* teacher = g.teacher && !expert ? g.teacher + nt * a.num_atns : NULL;
        float teacher_coef = teacher ? *a.teacher_coef : 0.0f;
        float d_teacher = -teacher_coef * weight * inv_NT;
        float teacher_nll = 0.0f;
        float total_entropy = 0.0f;

        if (a.is_continuous) {
            for (int h = 0; h < a.num_atns; ++h) {
                float mean = safe_continuous_mean(a.logits, logits_base + h);
                float c_logstd = safe_continuous_logstd(a.logstd, h);
                float c_action = finite_or_clamp(
                    g.actions[nt * a.num_atns + h], -1.0e6f, 1.0e6f);
                float lp, ent;
                ppo_continuous_head(mean, c_logstd, c_action, &lp, &ent);
                total_entropy += ent;
                float std = __expf(c_logstd);
                float var = std * std;
                float diff = c_action - mean;
                a.grad_logits[at_base + h] = d_new_logp * diff / var;
                a.grad_logstd[nt * a.num_atns + h] =
                    d_new_logp * (diff * diff / var - 1.0f) + d_entropy_term;
            }
        } else {
#ifdef PUF_CONDITIONAL_GROUPS
            if (teacher) {
                teacher_nll = -ConditionalScore(a.grad_logits + at_base, teacher,
                    a.dealias_time, a.aim_on_combat);
            }
            total_entropy = ConditionalGradient(a.grad_logits + at_base,
                g.actions + nt * a.num_atns, d_new_logp, teacher, d_teacher, d_entropy_term,
                a.dealias_time, a.aim_on_combat);
#else
#ifdef PUFFER_NETHACK
            int verb = (int)g.actions[nt * a.num_atns];
            float verb_mix_scale = 1.0f;
#endif
            int logits_offset = 0;
            for (int h = 0; h < a.num_atns; ++h) {
                int A = a.act_sizes[h];
#ifdef PUFFER_NETHACK
                if (!nethack_head_used(verb, h)) {
                    for (int j = 0; j < A; ++j) {
                        a.grad_logits[at_base + logits_offset + j] = 0.0f;
                    }
                    logits_offset += A;
                    continue;
                }
#endif
                int act = (int)g.actions[nt * a.num_atns + h];
                int teacher_act = teacher ? (int)teacher[h] : -1;
                if (teacher) {
                    teacher_nll -= a.grad_logits[at_base + logits_offset + teacher_act];
                }
                float ent = 0.0f;
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    ent -= __expf(logp) * logp;
                }
                total_entropy += ent;
#ifdef PUFFER_NETHACK
                float d_logp = d_new_logp;
                if (h == 0) {
                    nethack_verb_train_logp(
                        a.action_mask + at_base + logits_offset, A,
                        a.grad_logits[at_base + act],
                        &verb_mix_scale);
                    d_logp *= verb_mix_scale;
                }
#else
                float d_logp = d_new_logp;
#endif
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    float p = __expf(logp);
                    a.grad_logits[at_base + logits_offset + j] =
                        ((j == act ? 1.0f : 0.0f) - p) * d_logp
                        + ((j == teacher_act ? 1.0f : 0.0f) - p) * d_teacher
                        + d_entropy_term * p * (-ent - logp);
                }
                logits_offset += A;
            }
#endif
        }

        float thread_loss = (pg_loss + a.vf_coef * v_loss - free * ent_coef * total_entropy
            + weight * (imitation + teacher_coef * teacher_nll)) * inv_NT;

        block_losses[LOSS_PG][tid] = pg_loss * inv_NT;
        block_losses[LOSS_VF][tid] = v_loss * inv_NT;
        block_losses[LOSS_ENT][tid] = total_entropy * inv_NT;
        block_losses[LOSS_TOTAL][tid] = thread_loss;
        block_losses[LOSS_OLD_APPROX_KL][tid] = (-logratio) * inv_NT;
        block_losses[LOSS_APPROX_KL][tid] = ((ratio - 1.0f) - logratio) * inv_NT;
        block_losses[LOSS_CLIPFRAC][tid] =
            (fabsf(ratio - 1.0f) > a.clip_coef ? 1.0f : 0.0f) * inv_NT;
        block_losses[LOSS_IMP][tid] = ratio * inv_NT;
        block_losses[LOSS_IMITATION][tid] = imitation * inv_NT;
        block_losses[LOSS_TEACHER][tid] = teacher_nll * inv_NT;
        block_losses[LOSS_EXPERT][tid] = (1.0f - free) * inv_NT;
    }

    block_reduce_sum(&block_losses[0][0], &ppo_partials[blockIdx.x * LOSS_N],
        tid, PPO_THREADS, LOSS_N);
}

// Deterministic reduction of per-block PPO loss partials + count increment
__global__ void ppo_loss_reduce(
        float* __restrict__ losses_acc,
        const float* __restrict__ partials,
        int num_blocks) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        sum += partials[b * LOSS_N + tid];
    }
    losses_acc[tid] += sum;
    if (tid == 0) {
        losses_acc[LOSS_N] += 1.0f;
    }
}

// Sums each block's free-row advantages into partials[block * ADV_STATS_N].
// Expert rows (non-NaN expert weight) are excluded.
__global__ void ppo_adv_partials(
        float* __restrict__ partials,
        const precision_t* __restrict__ advantages,
        const precision_t* __restrict__ expert, int total) {
    __shared__ float block_stats[ADV_STATS_N][PPO_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    bool free = idx < total && isnan(to_float(expert[idx]));
    float adv = free ? to_float(advantages[idx]) : 0.0f;
    block_stats[0][tid] = free ? 1.0f : 0.0f;
    block_stats[1][tid] = adv;
    block_stats[2][tid] = adv * adv;
    block_reduce_sum(&block_stats[0][0], &partials[blockIdx.x * ADV_STATS_N],
        tid, PPO_THREADS, ADV_STATS_N);
}

// Folds the block partials in a fixed order into stats = (mean, 1 / (std + 1e-8)),
// with std the sample standard deviation. Fewer than two free rows keep unit
// scale, so a lone free row trains on zero advantage and none yields no NaN.
__global__ void ppo_adv_stats(
        float* __restrict__ stats,
        const float* __restrict__ partials, int num_blocks) {
    __shared__ float block_stats[ADV_STATS_N][PPO_THREADS];
    int tid = threadIdx.x;
    float sums[ADV_STATS_N] = {0.0f, 0.0f, 0.0f};
    for (int b = tid; b < num_blocks; b += PPO_THREADS) {
        for (int c = 0; c < ADV_STATS_N; c++) {
            sums[c] += partials[b * ADV_STATS_N + c];
        }
    }
    for (int c = 0; c < ADV_STATS_N; c++) {
        block_stats[c][tid] = sums[c];
    }
    float totals[ADV_STATS_N];
    block_reduce_sum(&block_stats[0][0], totals, tid, PPO_THREADS, ADV_STATS_N);
    if (tid != 0) {
        return;
    }

    float count = totals[0];
    float mean = count > 0.0f ? totals[1] / count : 0.0f;
    float inv_std = 1.0f;
    if (count > 1.0f) {
        float var = fmaxf(0.0f, (totals[2] - totals[1] * mean) / (count - 1.0f));
        inv_std = 1.0f / (sqrtf(var) + 1e-8f);
    }
    stats[0] = mean;
    stats[1] = inv_std;
}

void ppo_loss_fwd_bwd(
        Prec& dec_out,    // (N, T, fused_cols) - fused logits+value from decoder
        Prec& logstd,     // continuous logstd or empty
        TrainGraph& graph,
        int* act_sizes, float* losses_acc,
        float clip_coef, float vf_clip_coef, float vf_coef, const float* ent_coef,
        const float* teacher_coef, PPOBufs& bufs, ValueHead value_head, bool is_continuous,
        bool norm_adv, cudaStream_t stream, bool spo = false, bool dealias_time = false,
        bool aim_on_combat = false) {
    int N = dec_out.shape[0], T = dec_out.shape[1], fused_cols = dec_out.shape[2];
    int A_total = fused_cols - value_cols(value_head);  // value columns follow the logits
    int total = N * T;
    int ppo_grid = (total + PPO_THREADS - 1) / PPO_THREADS;

    // Free-row advantage statistics stay on device, so the step needs no host
    // sync and replays inside a graph.
    if (norm_adv) {
        ppo_adv_partials<<<ppo_grid, PPO_THREADS, 0, stream>>>(
            bufs.adv_partials.data, graph.mb_advantages.data, graph.mb_expert.data, total);
        ppo_adv_stats<<<1, PPO_THREADS, 0, stream>>>(
            bufs.adv_stats, bufs.adv_partials.data, ppo_grid);
    }

    PPOGraphArgs graph_args = {
        .imp = graph.mb_imp.data,
        .actions = graph.mb_actions.data,
        .old_logprobs = graph.mb_logprobs.data,
        .advantages = graph.mb_advantages.data,
        .values = graph.mb_values.data,
        .returns = graph.mb_returns.data,
        .importance = graph.mb_importance,
        .expert = graph.mb_expert.data,
        .teacher = graph.mb_teacher.data,
    };

    PPOKernelArgs args = {
        .grad_logits = bufs.grad_logits.data,
        .grad_logstd = is_continuous ? bufs.grad_logstd.data : NULL,
        .grad_values_pred = bufs.grad_values.data,
        .new_logprobs = bufs.new_logprobs.data,
        .logits = dec_out.data,
        .logstd = is_continuous ? logstd.data : NULL,
        .values_pred = dec_out.data + A_total,
        .act_sizes = act_sizes,
        .action_mask = graph.mb_action_mask.data,
        .num_atns = NUM_ATNS,
        .clip_coef = clip_coef, .vf_clip_coef = vf_clip_coef,
        .vf_coef = vf_coef,
        .ent_coef = ent_coef,
        .teacher_coef = teacher_coef,
        .adv_stats = norm_adv ? bufs.adv_stats : NULL,
        .T_seq = T, .A_total = A_total, .N = N,
        .value_head = value_head,
        .is_continuous = is_continuous,
        .spo = spo,
        .dealias_time = dealias_time,
        .aim_on_combat = aim_on_combat,
    };
    ppo_loss_compute<<<ppo_grid, PPO_THREADS, 0, stream>>>(
            bufs.ppo_partials.data, args, graph_args);
    ppo_loss_reduce<<<1, LOSS_N, 0, stream>>>(
        losses_acc, bufs.ppo_partials.data, ppo_grid);
}

// Puffer advantage (GAE + V-trace ρ/c clips). One thread per row.
// 16B segment I/O (H % ADV_VEC_WIDTH == 0). Bench: tests/bench_puff_advantage.cu
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);

// Wide load/store of one ADV_VEC_WIDTH segment into float regs.
__device__ __forceinline__ void adv_ld(const precision_t* p, float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        float4 v = *(const float4*)p;
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    } else {
        uint4 u = *(const uint4*)p;
        auto* b = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int i = 0; i < 8; i++) o[i] = __bfloat162float(b[i]);
    }
}
__device__ __forceinline__ void adv_st(precision_t* p, const float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        *(float4*)p = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        __nv_bfloat16 b[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(o[i]);
        *(uint4*)p = *(const uint4*)b;
    }
}

// Open-addressed hash table slot for bank-group RLOO returns within one rollout.
struct GrpoSlot {
    int key;
    int count;
    float sum;
};
static constexpr int GRPO_HT_SIZE = 4096;

__device__ __forceinline__ int grpo_hash(int key) {
    unsigned int h = (unsigned int)key * 2654435761u;
    return (int)(h & (GRPO_HT_SIZE - 1));
}

// Pass 1: accumulate completed bank-group branch returns into ht.
// A branch is a contiguous run of free steps (isnan(expert)) with the same
// positive group_id starting cleanly after a burn-in or terminal and ending at
// terminals[t + 1] > 0.5 (same R_{t+1}, D_{t+1} indexing as puff_advantage).
__global__ void grpo_collect_kernel(const float* group_ids,
        const precision_t* rewards, const precision_t* terminals,
        const precision_t* expert, GrpoSlot* ht,
        float gamma, int num_rows, int horizon, const float* current_gamma = NULL) {
    if (current_gamma) {
        gamma = *current_gamma;
    }
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    int off = row * horizon;
    int t = 0;
    while (t < horizon - 1) {
        int gid = (int)group_ids[off + t];
        if (gid <= 0 || !isnan(to_float(expert[off + t]))) {
            t++;
            continue;
        }
        bool clean_start = (t > 0) && (!isnan(to_float(expert[off + t - 1]))
            || to_float(terminals[off + t]) > 0.5f);
        float ret = 0.0f;
        float disc = 1.0f;
        bool completed = false;
        while (t < horizon - 1 && (int)group_ids[off + t] == gid
                && isnan(to_float(expert[off + t]))) {
            ret += disc * to_float(rewards[off + t + 1]);
            disc *= gamma;
            bool done = to_float(terminals[off + t + 1]) > 0.5f;
            t++;
            if (done) {
                completed = true;
                break;
            }
        }
        if (clean_start && completed) {
            int slot = grpo_hash(gid);
            for (int p = 0; p < GRPO_HT_SIZE; ++p) {
                int prev = atomicCAS(&ht[slot].key, 0, gid);
                if (prev == 0 || prev == gid) {
                    atomicAdd(&ht[slot].count, 1);
                    atomicAdd(&ht[slot].sum, ret);
                    break;
                }
                slot = (slot + 1) & (GRPO_HT_SIZE - 1);
            }
        }
    }
}

// Pass 2: assign unbiased leave-one-out (RLOO) advantages to every free step of
// each completed branch whose group has at least 2 completed branches.
__global__ void grpo_assign_kernel(const float* group_ids,
        const precision_t* rewards, const precision_t* terminals,
        const precision_t* expert, const GrpoSlot* ht,
        precision_t* group_adv, float gamma, int num_rows, int horizon,
        const float* current_gamma = NULL) {
    if (current_gamma) {
        gamma = *current_gamma;
    }
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    int off = row * horizon;
    precision_t nan_val = from_float(NAN);
    for (int i = 0; i < horizon; ++i) {
        group_adv[off + i] = nan_val;
    }
    int t = 0;
    while (t < horizon - 1) {
        int gid = (int)group_ids[off + t];
        if (gid <= 0 || !isnan(to_float(expert[off + t]))) {
            t++;
            continue;
        }
        int start_t = t;
        bool clean_start = (t > 0) && (!isnan(to_float(expert[off + t - 1]))
            || to_float(terminals[off + t]) > 0.5f);
        float ret = 0.0f;
        float disc = 1.0f;
        bool completed = false;
        while (t < horizon - 1 && (int)group_ids[off + t] == gid
                && isnan(to_float(expert[off + t]))) {
            ret += disc * to_float(rewards[off + t + 1]);
            disc *= gamma;
            bool done = to_float(terminals[off + t + 1]) > 0.5f;
            t++;
            if (done) {
                completed = true;
                break;
            }
        }
        if (clean_start && completed) {
            int slot = grpo_hash(gid);
            for (int p = 0; p < GRPO_HT_SIZE; ++p) {
                int k = ht[slot].key;
                if (k == 0) break;
                if (k == gid) {
                    int count = ht[slot].count;
                    if (count >= 2) {
                        float rloo = ((float)count * ret - ht[slot].sum) / (float)(count - 1);
                        precision_t adv_val = from_float(rloo);
                        for (int s = start_t; s < t; ++s) {
                            group_adv[off + s] = adv_val;
                        }
                    }
                    break;
                }
                slot = (slot + 1) & (GRPO_HT_SIZE - 1);
            }
        }
    }
}

// GAE / full truncated IS (V-trace ρ/c): ρ̄ on δ, c̄ on λ product.
// Same R_{t+1},D_{t+1} indexing as classic puffer_advantage.
// When group_adv is non-NULL, finite entries replace adv (critic-free RLOO)
// while returns keep the GAE/V-trace target so the critic stays calibrated.
__global__ void puff_advantage(const precision_t* values,
        const precision_t* rewards, const precision_t* dones,
        const precision_t* importance, precision_t* advantages,
        precision_t* returns,
        float gamma, float lambda, float rho_clip, float c_clip,
        int num_steps, int horizon, const float* current_gamma = NULL,
        const precision_t* group_adv = NULL) {
    if (current_gamma) {
        gamma = *current_gamma;
    }
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_steps) return;
    int off = row * horizon;
    float lastlam = 0.f;
    float next_v = to_float(values[off + horizon - 1]);
    float next_d = to_float(dones[off + horizon - 1]);
    float next_r = to_float(rewards[off + horizon - 1]);

    for (int seg = horizon / ADV_VEC_WIDTH - 1; seg >= 0; seg--) {
        int base = off + seg * ADV_VEC_WIDTH;
        float v[ADV_VEC_WIDTH], r[ADV_VEC_WIDTH], d[ADV_VEC_WIDTH], imp[ADV_VEC_WIDTH];
        float adv[ADV_VEC_WIDTH] = {};
        float ret[ADV_VEC_WIDTH];
        adv_ld(values + base, v);
        adv_ld(rewards + base, r);
        adv_ld(dones + base, d);
        if (importance) {
            adv_ld(importance + base, imp);
        } else {
            #pragma unroll
            for (int i = 0; i < ADV_VEC_WIDTH; i++) {
                imp[i] = 1.f;
            }
        }
        // Last index H-1 left 0. First seg starts at width-2.
        int i0 = (seg + 1 == horizon / ADV_VEC_WIDTH) ? ADV_VEC_WIDTH - 2 : ADV_VEC_WIDTH - 1;
        #pragma unroll
        for (int i = i0; i >= 0; i--) {
            float nnt = 1.f - next_d;
            float rho_t = fminf(imp[i], rho_clip);
            float c_t = fminf(imp[i], c_clip);
            float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
            lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
            adv[i] = lastlam;
            next_v = v[i]; next_d = d[i]; next_r = r[i];
        }
        #pragma unroll
        for (int i = 0; i < ADV_VEC_WIDTH; i++) {
            ret[i] = v[i] + adv[i];
        }
        if (group_adv) {
            float ga[ADV_VEC_WIDTH];
            adv_ld(group_adv + base, ga);
            #pragma unroll
            for (int i = 0; i < ADV_VEC_WIDTH; i++) {
                if (!isnan(ga[i])) adv[i] = ga[i];
            }
        }
        adv_st(advantages + base, adv);
        adv_st(returns + base, ret);
    }
}
