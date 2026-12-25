// CUDA
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_profiler_api.h>
#include <cublas_v2.h>
#include <curand.h>
#include <curand_kernel.h>
#include <nccl.h>
#include <nvml.h>
#include <nvtx3/nvToolsExt.h>

// C standard
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// POSIX / threading
#include <dirent.h>
#include <fcntl.h>
#include <omp.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vector>

// Project
#include "ini.h"

#ifdef PRECISION_FLOAT
typedef float precision_t;
constexpr bool USE_BF16 = false;
constexpr cudaDataType_t CUBLAS_PRECISION = CUDA_R_32F;
constexpr cublasComputeType_t CUBLAS_COMPUTE = CUBLAS_COMPUTE_32F;
#define NCCL_PRECISION ncclFloat
#define to_float(x) (x)
#define from_float(x) (x)
#else
typedef __nv_bfloat16 precision_t;
constexpr bool USE_BF16 = true;
constexpr cudaDataType_t CUBLAS_PRECISION = CUDA_R_16BF;
constexpr cublasComputeType_t CUBLAS_COMPUTE = CUBLAS_COMPUTE_32F;
#define NCCL_PRECISION ncclBfloat16
#define to_float(x) __bfloat162float(x)
#define from_float(x) __float2bfloat16(x)
#endif

#define PUF_MAX_DIMS 8
#define BLOCK_SIZE 256
int grid_size(int N) {
    return (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Compile vs a single env: -DENV_HEADER=ocean/<env>/<env>.h or .cu (--cu)
#include ENV_HEADER

typedef struct {
    float* data;
    int64_t shape[PUF_MAX_DIMS];
} Float;

typedef struct {
    unsigned char* data;
    int64_t shape[PUF_MAX_DIMS];
} Byte;

typedef struct {
    long* data;
    int64_t shape[PUF_MAX_DIMS];
} Long;

typedef struct {
    int* data;
    int64_t shape[PUF_MAX_DIMS];
} Int;

typedef struct {
    precision_t* data;
    int64_t shape[PUF_MAX_DIMS];
} Prec;

__host__ __device__ int ndim(int64_t* shape) {
    int n = 0;
    while (n < PUF_MAX_DIMS && shape[n] != 0) {
        n++;
    }
    return n;
}

__host__ __device__ int64_t numel(int64_t* shape) {
    int64_t n = 1;
    for (int i = 0; i < PUF_MAX_DIMS && shape[i] != 0; i++) {
        n *= shape[i];
    }
    return n;
}

int64_t batch_size(int64_t* shape) {
    int n = ndim(shape);
    int64_t b = 1;
    for (int i = 0; i < n - 2; i++) {
        b *= shape[i];
    }
    return b;
}

void squeeze_shape(int64_t* shape, int dim) {
    int n = ndim(shape);
    shape[dim] *= shape[dim + 1];
    for (int i = dim + 1; i < n - 1; i++) {
        shape[i] = shape[i + 1];
    }
    shape[n - 1] = 0;
}

Prec* puf_squeeze(Prec* t, int dim) {
    squeeze_shape(t->shape, dim);
    return t;
}

Float* puf_squeeze(Float* t, int dim) {
    squeeze_shape(t->shape, dim);
    return t;
}

Prec* puf_unsqueeze(Prec* t, int dim, int64_t d0, int64_t d1) {
    int n = ndim(t->shape);
    assert(n + 1 <= PUF_MAX_DIMS);
    assert(t->shape[dim] == d0 * d1);
    for (int i = n; i > dim; i--) {
        t->shape[i] = t->shape[i - 1];
    }
    t->shape[dim] = d0;
    t->shape[dim + 1] = d1;
    return t;
}

void puf_copy(Prec* dst, Prec* src, cudaStream_t stream) {
    assert(numel(dst->shape) == numel(src->shape) && "puf_copy: size mismatch");
    cudaMemcpyAsync(dst->data, src->data,
        numel(dst->shape) * sizeof(precision_t),
        cudaMemcpyDeviceToDevice, stream);
}

__global__ void cast(precision_t* dst,
        float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(src[idx]);
    }
}

#ifdef PRECISION_FLOAT
// GPU envs fix obs as bf16; float train needs an explicit widen.
__global__ void cast(precision_t* dst,
        __nv_bfloat16* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}
#else
// Identity overload so obs→rollout cast arm typechecks when obs_t is bf16.
__global__ void cast(precision_t* dst,
        precision_t* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

__global__ void cast(float* dst,
        precision_t* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = to_float(src[idx]);
    }
}
#endif

__global__ void cast(precision_t* dst,
        unsigned char* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float((float)src[idx]);
    }
}

__global__ void cast(unsigned char* dst,
        precision_t* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = to_float(src[idx]);
    }
}

// Fused rew+term cast
__global__ void cast_rew_term(
        precision_t* __restrict__ rew_dst, const float* __restrict__ rew_src,
        precision_t* __restrict__ term_dst, const float* __restrict__ term_src,
        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        rew_dst[idx] = from_float(rew_src[idx]);
        term_dst[idx] = from_float(term_src[idx]);
    }
}

// Allocates large buffers (params/acts/grads) in contiguous memory.
struct AllocEntry {
    void** data_ptr;
    long* shape;
    int elem_size;
};

struct Allocator {
    AllocEntry* regs;
    int num_regs;
    void* mem;
    long total_elems;
    long total_bytes;
};

void _alloc_register(Allocator* alloc,
        void** data_ptr, long* shape, int elem_size) {
    alloc->regs = (AllocEntry*)realloc(alloc->regs,
        (alloc->num_regs + 1) * sizeof(AllocEntry));
    alloc->regs[alloc->num_regs++] = {data_ptr, shape, elem_size};
    long n = numel(shape);
    alloc->total_elems += n;
    alloc->total_bytes = (alloc->total_bytes + 15) & ~15;
    alloc->total_bytes += n * elem_size;
}
void alloc_register(Allocator* a, Prec* t) {
    _alloc_register(a, (void**)&t->data, t->shape, sizeof(precision_t));
}
void alloc_register(Allocator* a, Float* t) {
    _alloc_register(a, (void**)&t->data, t->shape, sizeof(float));
}
void alloc_register(Allocator* a, Long* t) {
    _alloc_register(a, (void**)&t->data, t->shape, sizeof(long));
}
void alloc_register(Allocator* a, Int* t) {
    _alloc_register(a, (void**)&t->data, t->shape, sizeof(int));
}

void alloc_create(Allocator* alloc) {
    assert(cudaMalloc(&alloc->mem, alloc->total_bytes) == cudaSuccess
        && "alloc_create: cudaMalloc failed");
    cudaMemset(alloc->mem, 0, alloc->total_bytes);
    long offset = 0;
    for (int i = 0; i < alloc->num_regs; i++) {
        offset = (offset + 15) & ~15;
        *alloc->regs[i].data_ptr = (char*)alloc->mem + offset;
        offset += numel(alloc->regs[i].shape) * alloc->regs[i].elem_size;
    }
}

// Deterministic block tree-reduce. smem layout: smem[c * nthreads + tid].
// Caller fills smem; tid 0 writes nchan results to out[0..nchan).
#ifndef PUF_BLOCK_REDUCE_SUM
#define PUF_BLOCK_REDUCE_SUM
__device__ __forceinline__ void block_reduce_sum(
        float* smem, float* out, int tid, int nthreads, int nchan) {
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int c = 0; c < nchan; c++) {
                smem[c * nthreads + tid] += smem[c * nthreads + tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int c = 0; c < nchan; c++) {
            out[c] = smem[c * nthreads];
        }
    }
}
#endif

// Algo + sweeps only depend on basic tensor types and utilities
#include "algo.cu"
#include "klpo.cu"
#include "protein.cu"

typedef struct {
    bool klpo;
    float klpo_beta;
    int klpo_collect_steps;
    bool klpo_whole_match;
    int horizon;
    int total_agents;
    int num_buffers;
    int hidden_size;
    int num_layers;
    bool layer_norm;
    ValueHead value_head;
    float lr;
    float min_lr_ratio;
    bool anneal_lr;
    float lr_cooldown;
    MuonOptions muon;
    int minibatch_size;
    float replay_ratio;
    bool prioritized_replay;
    float prio_alpha;
    float prio_beta0;
    long total_timesteps;
    float max_grad_norm;
    float clip_coef;
    float vf_clip_coef;
    float vf_coef;
    float ent_coef;
    float min_ent_coef_ratio;
    bool anneal_ent_coef;
    bool norm_adv;
    bool spo;
    bool dealias_time;
    bool grpo;
    bool aim_on_combat;
    float teacher_weight;
    long teacher_steps;
    float gamma;
    float gamma_end;
    long gamma_episodes;
    float reward_scale;
    float reward_clip;
    float gae_lambda;
    bool vtrace;
    float vtrace_rho_clip;
    float vtrace_c_clip;
    bool async;
    bool reset_every_horizon;
    bool cudagraphs;
    bool profile;
    int rank;
    int world_size;
    int gpu_id;
    int num_threads;
    int seed;
} Hypers;

// Rank / device context for one process in a multi-GPU train job.
typedef struct {
    int rank;
    int world_size;
    int gpu_id;
    int artifact_owner;
    ncclUniqueId* nccl_id;
} TrainContext;

typedef struct ObsTensor {
    obs_t* data;
    int64_t shape[8];
} ObsTensor;

// Each rollout buffer manages a constant subset of environments
// Simulation + inference overlap across buffers
// Note: experimental async path adds an extra slot dimension.
struct RolloutBuf {
    Prec observations;  // (horizon, agents, input_size)
    Prec initial_states;
    Float actions;      // (horizon, agents, num_atns) float32: large discrete IDs
    Prec values;        // (horizon, agents)
    Prec logprobs;      // ...
    Prec rewards;
    Prec terminals;
    Prec expert;        // (horizon, agents) imitation weight; NaN for free rows
    Float group_ids;    // (horizon, agents) bank-group ID; 0 for normal rows
    Prec group_adv;     // (agents, horizon) RLOO group advantage; NaN for non-group rows
    Float teacher;      // (horizon, agents, num_atns) teacher's sampled action
    Float behavior;     // KLPO historical normalized conditional tables, fp32
    Float targets;      // KLPO complete-episode feedback; NaN for incomplete edges
    Prec action_mask;   // (horizon, agents, mask_size)
};

// Buffers are initialized as raw structs with only shape information.
// alloc_register stores the shape and data pointer.
// Memory is only allocated after all buffers are registered.
void register_rollout_buffers(RolloutBuf* bufs, Allocator* alloc,
        int T, int B, int input_size, int num_atns, int mask_size, bool klpo, bool teacher,
        bool grpo = false) {
    memset(bufs, 0, sizeof(*bufs));
    bufs->observations = {.shape = {T, B, input_size}};
    bufs->actions      = {.shape = {T, B, num_atns}};
    bufs->values       = {.shape = {T, B}};
    bufs->logprobs     = {.shape = {T, B}};
    bufs->rewards      = {.shape = {T, B}};
    bufs->terminals    = {.shape = {T, B}};
    bufs->expert       = {.shape = {T, B}};
    bufs->action_mask  = {.shape = {T, B, mask_size}};
    Prec* prec_fields[] = {
        &bufs->observations, &bufs->values, &bufs->logprobs,
        &bufs->rewards, &bufs->terminals, &bufs->expert, &bufs->action_mask,
    };
    for (int i = 0; i < (int)(sizeof(prec_fields) / sizeof(prec_fields[0])); i++) {
        alloc_register(alloc, prec_fields[i]);
    }
    alloc_register(alloc, &bufs->actions);
    if (teacher) {
        bufs->teacher = {.shape = {T, B, num_atns}};
        alloc_register(alloc, &bufs->teacher);
    }
    if (grpo) {
        bufs->group_ids = {.shape = {T, B}};
        bufs->group_adv = {.shape = {T, B}};
        alloc_register(alloc, &bufs->group_ids);
        alloc_register(alloc, &bufs->group_adv);
    }
    if (klpo) {
        bufs->behavior = {.shape = {T, B, mask_size}};
        bufs->targets = {.shape = {T, B}};
        alloc_register(alloc, &bufs->behavior);
        alloc_register(alloc, &bufs->targets);
    }
}

#include "replay.cuh"

// Rank-2 or rank-3 time-major tensor. F==0 means rank-2 (zero-terminated shape);
// stride still multiplies by max(F, 1).
Prec puf_time_view(Prec p, int start_t, int T) {
    long B = p.shape[1];
    long F = p.shape[2];
    long stride_f = F > 1 ? F : 1;
    return {
        .data = p.data + (long)start_t * B * stride_f,
        .shape = {T, B, F},
    };
}

Float puf_time_view(Float p, int start_t, int T) {
    long B = p.shape[1];
    long F = p.shape[2];
    long stride_f = F > 1 ? F : 1;
    return {
        .data = p.data + (long)start_t * B * stride_f,
        .shape = {T, B, F},
    };
}

RolloutBuf rollout_time_view(RolloutBuf* base, int start_t, int T) {
    RolloutBuf view = *base;
    view.observations = puf_time_view(base->observations, start_t, T);
    view.actions      = puf_time_view(base->actions,      start_t, T);
    view.values       = puf_time_view(base->values,       start_t, T);
    view.logprobs     = puf_time_view(base->logprobs,     start_t, T);
    view.rewards      = puf_time_view(base->rewards,      start_t, T);
    view.terminals    = puf_time_view(base->terminals,    start_t, T);
    view.expert       = puf_time_view(base->expert,       start_t, T);
    view.action_mask  = puf_time_view(base->action_mask,  start_t, T);
    if (base->teacher.data) {
        view.teacher = puf_time_view(base->teacher, start_t, T);
    }
    if (base->group_ids.data) {
        view.group_ids = puf_time_view(base->group_ids, start_t, T);
    }
    if (base->behavior.data) {
        view.behavior = puf_time_view(base->behavior, start_t, T);
        view.targets = puf_time_view(base->targets, start_t, T);
    }
    return view;
}

// RolloutTrainLength keeps learner rows contiguous while narrowing time views.
void RolloutTrainLength(RolloutBuf* data, int time) {
    Prec* fields[] = {&data->observations, &data->values, &data->logprobs,
        &data->rewards, &data->terminals, &data->expert, &data->action_mask};
    for (Prec* field : fields) {
        field->shape[1] = time;
    }
    data->actions.shape[1] = data->teacher.shape[1] = time;
    data->behavior.shape[1] = data->targets.shape[1] = time;
    data->group_ids.shape[1] = data->group_adv.shape[1] = time;
}

// Env batch. Device IO is always PuffeRL.env (EnvBuf).
// CPU: host pins + workers. GPU: single-buffer device envs (no host pins).
struct VecEnv {
    Env* envs;  // CPU: host array. GPU: device base (batch).
    int size;
    int total_agents;
    int buffers;
    int agents_per_buf;
    int mask_size;
    int num_policies;
    int* policy_layout;
    // CPU pins / workers (unused on GPU)
    int* env_starts;
    int* env_counts;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    float* expert_weights;
    float* expert_actions;
    float* group_ids;
    int* worker_state;
    int shutdown;
    pthread_t* threads;
    float* accum;
    int num_workers;
    // GPU log reduce scratch (unused on CPU)
    float* log_scratch;
};

struct EnvBuf {
    ObsTensor obs;    // (total_agents, obs_size)
    Float actions;    // (total_agents, num_atns)
    Float rewards;    // (total_agents,)
    Float terminals;  // (total_agents,)
    Byte action_mask; // (total_agents, mask_size); always allocated
    Float expert_weights; // (total_agents,) NaN for free rows
    Float expert_actions; // (total_agents, num_atns)
    Float group_ids;      // (total_agents,) 0 for normal rows
};

// Owned runnable policy instance. policies[0] is trainable; policies[i>0] are
// frozen opponents (selfplay/match). Frozen policies are rollout-only (no train
// acts/grads/muon) and may use a different arch via vec.hist_policy_*.
// Primary registers rollout acts into PuffeRL.activ_alloc (shared with train);
// frozen policies use their own activ_alloc.
typedef struct {
    bool frozen;
    Arch arch;
    ValueHead value_head;  // decodes this policy's value columns
    Weights weights;
    Allocator params_alloc;
    Allocator activ_alloc;
    Prec param;
    Float master_weights;
    Prec* buffer_states;    // [num_buffers]
    Activations* buf_acts;  // [num_buffers]
} Policy;

// PROF_* accum; MODEL_*/H2D_* worker+GPU rollout events; TE_* train_impl events.
enum {
    PROF_ROLLOUT,
    PROF_MODEL,
    PROF_ENV,
    PROF_COPY,
    PROF_TRAIN_MISC,
    PROF_TRAIN_MODEL,
    NUM_PROF,
    MODEL_START = 0,
    MODEL_END,
    COPY_END,
    ENV_END = COPY_END,
    H2D_START,
    H2D_END,
    NUM_EV,
    EV_T = ENV_END + 1,
    TE_S = 0,
    TE_MID,
    TE_E,
    NUM_TE,
};

// Index must match PROF_* order above (first NUM_PROF names).
const char* PROF_NAMES[] = {
    "rollout",
    "eval_model",
    "eval_env",
    "eval_copy",
    "train_misc",
    "train_model",
};

// Index must match LossIdx 0..LOSS_N-1 in algo.cu (not LOSS_N counter).
const char* LOSS_NAMES[] = {
    "loss/policy",
    "loss/value",
    "loss/entropy",
    "loss/total",
    "loss/old_kl",
    "loss/kl",
    "loss/clipfrac",
    "importance",
    "loss/imitation",
    "loss/teacher",
    "expert_share",
};

typedef struct {
    unsigned long long* stamps;  // device [2 * NUM_TE]; globaltimer ns
    cudaEvent_t* rollout_ev;  // GPU [EV_T * horizon]; null on CPU
    float accum[NUM_PROF];
    int skip_rollout_time;
} Profile;

typedef struct PuffeRL {
    Policy* policies;        // [num_policies]; policies[0] trainable, rest frozen
    int num_policies;
    // Frozen network run on the learner's rows when train.teacher names a
    // save; the learner imitates its sampled actions on free rows.
    bool teaching;
    Policy teacher;
    Prec teacher_scratch;    // (2, learner rows per buffer) discarded logprobs, values
    Weights actor_weights; // async rollout snapshot of policies[0]; unused when async=0
    Activations train_activs;
    Allocator weight_alloc;      // async actor weights
    Allocator grads_alloc;
    Allocator activ_alloc;       // train + primary rollout (shared)
    VecEnv* vec;
    Muon muon;
    ncclComm_t nccl_comm;  // NCCL communicator for multi-GPU
    Hypers hypers;
    bool is_continuous;  // True if all action dimensions are continuous (size==1)
    RolloutBuf rollouts;
    Replay replay;
    float* current_gamma;
    float* klpo_counts;
    GrpoSlot* grpo_ht;
    long klpo_episodes, klpo_decisions;
    int* klpo_ends[2];  // Pinned physical-row endpoints, owned by the rollout slot.
    int* klpo_device_ends;
    long klpo_slot_steps[2];
    bool klpo_pending;
    cudaGraphExec_t klpo_graphs[2][32];
    long completed_episodes;
    RolloutBuf train_rollouts;  // Pre-allocated transposed copy for train_impl
    EnvBuf env;
    TrainGraph train_buf;
    Prec train_state;  // (L, A, H) carry in env order; graph reads with dest_off
    cudaGraphExec_t* rollout_graphs;  // CPU: [slots][horizon][num_buffers]
    cudaGraphExec_t gpu_rollout_graph[2];  // GPU: full net+env horizon per slot
    cudaGraphExec_t train_cudagraph[2];  // per async slot; src pointers differ
    cudaStream_t* streams;  // per-buffer raw CUDA streams
    cudaStream_t default_stream;  // main-thread stream (captured once at init)
    cudaStream_t train_stream;    // dedicated learner stream (always non-default)
    int* act_sizes;        // device ACT_SIZES (NUM_ATNS ints)
    float* losses;         // device loss accumulator (NUM_LOSSES)
    PPOBufs ppo_bufs; // Pre-allocated buffers for ppo_loss_fwd_bwd
    Prec actor_param;      // async flat actor params
    Prec grad;
    long* rng_offset;      // device counters (num_buffers+1)
    Profile profile;
    nvmlDevice_t nvml_device;
    long epoch;
    long global_step;
    long collected_steps;
    double start_time;
    double last_log_time;
    long last_log_step;
    int write_slot;
    int async_ready_slot;
    int async_write_slot;
    int async_num_slots;  // 2 when async (Cleanba), else 1
    bool async_boot;
    ulong seed;
    curandStatePhilox4_32_10_t** rng_states;  // per-buffer persistent RNG states [num_buffers]
    char env_name[64];  // For policy arch rebuild at create.
} PuffeRL;

// Infer path: sample + forward, then vec workers.
static void profile_begin(const char* tag, bool enable) {
    if (enable) {
        nvtxRangePushA(tag);
    }
}

static void profile_end(bool enable) {
    if (enable) {
        nvtxRangePop();
    }
}

__global__ void rng_init(curandStatePhilox4_32_10_t* states, uint64_t seed, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

// Action logits and value share one row: [logits..., value columns]. logstd empty ⇒ discrete.
// Discrete: always-cache logsumexp + inverse-CDF; mask always present (all-ones if env has none).
// Continuous: ignores mask.
__global__ void sample_logits(
        Prec dec_out,              // (B, logits_dim + value columns)
        Prec logstd,               // (1, od) continuous only; .data null if discrete
        int* act_sizes,            // (NUM_ATNS,)
        float* actions,            // (B, num_atns) float32 rollout store
        float* env_actions,        // (B, num_atns) env dispatch
        precision_t* logprobs,     // (B,)
        precision_t* value_out,    // (B,)
        curandStatePhilox4_32_10_t* rng_states,
        precision_t* action_mask,  // (B, A_total); always allocated
        int mask_stride,
        ValueHead value_head,
        bool dealias_time = false,
        bool aim_on_combat = false) {
    int B = dec_out.shape[0];
    int fused_cols = dec_out.shape[1];
    int num_atns = NUM_ATNS;
    precision_t* logits = dec_out.data;
    bool is_continuous = logstd.data != NULL && numel(logstd.shape) > 0;
    precision_t* logstd_data = logstd.data;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) {
        return;
    }

    curandStatePhilox4_32_10_t state = rng_states[idx];
    int logits_base = idx * fused_cols;
    float total_log_prob = 0.0f;

    if (is_continuous) {
        for (int h = 0; h < num_atns; h++) {
            float mean = safe_continuous_mean(logits, logits_base + h);
            float log_std = safe_continuous_logstd(logstd_data, h);
            float std = expf(log_std);
            float action = finite_or_clamp(
                mean + std * curand_normal(&state), -1.0e6f, 1.0e6f);
            // Preserve reduced-precision continuous semantics for logprob.
            precision_t stored_p = from_float(action);
            float stored = to_float(stored_p);
            float lp, ent;
            ppo_continuous_head(mean, log_std, stored, &lp, &ent);
            total_log_prob += lp;
            int aidx = idx * num_atns + h;
            actions[aidx] = stored;
            env_actions[aidx] = stored;
        }
    } else {
#ifdef PUF_CONDITIONAL_GROUPS
        total_log_prob = ConditionalSample(logits + logits_base,
            actions + idx * num_atns, &state, dealias_time, aim_on_combat);
        for (int h = 0; h < num_atns; ++h) {
            env_actions[idx * num_atns + h] = actions[idx * num_atns + h];
        }
#else
        int logits_offset = 0;
        int mask_base = idx * mask_stride;
        for (int h = 0; h < num_atns; h++) {
            int A = act_sizes[h];
            float cache[PPO_MAX_HEAD_A];
            float logsumexp = ppo_discrete_logsumexp(
                logits, logits_base, logits_offset, A, action_mask, mask_base, cache);
#ifdef PUFFER_NETHACK
            float inv_K = 0.0f;
            float eps = h == 0 ? nethack_verb_eps_load(
                action_mask + mask_base + logits_offset, A, &inv_K) : 0.0f;
#endif
            float rand_val = curand_uniform(&state);
            float cumsum = 0.0f;
            int sampled = A - 1;
            for (int a = 0; a < A; a++) {
#ifdef PUFFER_NETHACK
                if (eps > 0.0f) {
                    cumsum += nethack_verb_eps_mix(expf(cache[a] - logsumexp),
                        action_mask[mask_base + logits_offset + a], eps, inv_K);
                } else
#endif
                {
                    cumsum += expf(cache[a] - logsumexp);
                }
                if (rand_val < cumsum) {
                    sampled = a;
                    break;
                }
            }
            // CDF fall-through (float rounding) lands on A - 1, which may be
            // masked; snap to the last legal action. A legitimate A - 1 pick
            // is always legal, so the snap is an exact no-op for it.
            if (sampled == A - 1) {
                for (int a = A - 1; a >= 0; a--) {
                    if (to_float(action_mask[mask_base + logits_offset + a]) != 0.0f) {
                        sampled = a;
                        break;
                    }
                }
            }
            // Float32 preserves large categorical IDs that BF16 cannot represent.
            int aidx = idx * num_atns + h;
            float action = (float)sampled;
            actions[aidx] = action;
            env_actions[aidx] = action;
#ifdef PUFFER_NETHACK
            int verb = (int)actions[idx * num_atns];
            int used = nethack_head_used(verb, h);
            if (used) {
                if (eps > 0.0f) {
                    total_log_prob += logf((1.0f - eps)
                        * expf(cache[sampled] - logsumexp) + eps * inv_K);
                } else {
                    total_log_prob += cache[sampled] - logsumexp;
                }
            }
#else
            total_log_prob += cache[sampled] - logsumexp;
#endif
            logits_offset += A;
        }
#endif
    }

    logprobs[idx] = from_float(total_log_prob);
    value_out[idx] = from_float(value_estimate(
        logits + logits_base + fused_cols - value_cols(value_head), value_head));
    rng_states[idx] = state;
}

// Index into (L, agents, H): element-parallel over L*count*H.
// state_row is agent index within the state tensor's agent dim.
static __device__ long state_elem_idx(
        int layer, int agents_stride, int state_row, int h, int H) {
    return ((long)layer * agents_stride + state_row) * H + h;
}

// Copy buffer RNN state into rollout initial_states at t=0 (carry path).
// Trainable policy only; src agents are 0..count, dst at dst_start.
__global__ void snapshot_state(Prec dst, Prec src,
        int dst_start, int count) {
    int L = src.shape[0];
    int H = src.shape[2];
    int total = L * count * H;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int h = idx % H;
    int rel = (idx / H) % count;
    int layer = idx / (count * H);
    long src_i = state_elem_idx(layer, (int)src.shape[1], rel, h, H);
    long dst_i = state_elem_idx(layer, (int)dst.shape[1], dst_start + rel, h, H);
    dst.data[dst_i] = src.data[src_i];
}

// View slot of full (slots, L, A, H) as (L, A, H).
static Prec init_slot(Prec full, int slot) {
    int L = (int)full.shape[1];
    int A = (int)full.shape[2];
    int H = (int)full.shape[3];
    long stride = (long)L * A * H;
    return {.data = full.data + (long)slot * stride, .shape = {L, A, H}};
}

// Zero RNN state for terminated agents. One warp per agent so non-terminal
// warps exit after one terminal load with zero divergence.
__global__ void zero_term_state(Prec state, Float terminals,
        int state_start, int terminal_start, int count) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x;
    int agent = tid / 32;
    if (agent >= count || terminals.data[terminal_start + agent] == 0.0f) {
        return;
    }
    int lane = threadIdx.x % 32;
    int L = state.shape[0], A = state.shape[1], H = state.shape[2];
    for (int layer = 0; layer < L; layer++) {
        long base = state_elem_idx(layer, A, state_start + agent, 0, H);
        for (int h = lane; h < H; h += 32) {
            state.data[base + h] = from_float(0.0f);
        }
    }
}

// Select time t, then agents [start, start+count). Rank-2 has F==0 (zero-term shape);
// stride uses max(F, 1). Out shape {count, F} keeps ndim 1 when F==0.
Prec puf_slice(Prec p, int t, int start, int count) {
    long B = p.shape[1];
    long F = p.shape[2];
    long stride_f = F > 1 ? F : 1;
    return {
        .data = p.data + (long)(t * B + start) * stride_f,
        .shape = {count, F},
    };
}

Float puf_slice(Float p, int t, int start, int count) {
    long B = p.shape[1];
    long F = p.shape[2];
    long stride_f = F > 1 ? F : 1;
    return {
        .data = p.data + (long)(t * B + start) * stride_f,
        .shape = {count, F},
    };
}

// Records each row's imitation weight and, on expert rows, replaces the sampled
// action in the rollout and the env dispatch with the expert's.
__global__ void apply_expert(precision_t* expert, float* actions, float* env_actions,
        const float* weights, const float* expert_actions, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    float weight = weights[row];
    expert[row] = from_float(weight);
    if (isnan(weight)) {
        return;
    }
    for (int h = 0; h < NUM_ATNS; ++h) {
        actions[row * NUM_ATNS + h] = expert_actions[row * NUM_ATNS + h];
        env_actions[row * NUM_ATNS + h] = expert_actions[row * NUM_ATNS + h];
    }
}

// Runs the teacher on the learner's n rows at sub and stores its sampled
// action as the row's imitation target.
static void teacher_sample(PuffeRL* pufferl, int buf, int t, int sub, int n,
        RolloutBuf rollouts, cudaStream_t stream) {
    Policy* teacher = &pufferl->teacher;
    Prec* state = &teacher->buffer_states[buf];
    if (teacher->arch.network.num_layers > 0) {
        int state_n = (int)state->shape[0] * n * (int)state->shape[2];
        zero_term_state<<<grid_size(state_n), BLOCK_SIZE, 0, stream>>>(
            *state, pufferl->env.terminals, 0, sub, n);
    }
    Prec obs = puf_slice(rollouts.observations, t, sub, n);
    Prec dec = arch_forward(&teacher->arch, teacher->weights, teacher->buf_acts[buf],
        obs, *state, stream);

    // The teacher's sample fills both action outputs; its log probability and
    // value land in scratch.
    Float actions = puf_slice(rollouts.teacher, t, sub, n);
    Prec mask = puf_slice(rollouts.action_mask, t, sub, n);
    precision_t* scratch = pufferl->teacher_scratch.data;
    sample_logits<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
        dec, Prec{}, pufferl->act_sizes, actions.data, actions.data,
        scratch, scratch + n, pufferl->rng_states[buf],
        mask.data, (int)rollouts.action_mask.shape[2], teacher->value_head,
        pufferl->hypers.dealias_time, pufferl->hypers.aim_on_combat);
}

static void pufferl_forward_step(PuffeRL* pufferl, int buf, int t,
        cudaStream_t stream, bool warm_stateless = false) {
    Hypers* hypers = &pufferl->hypers;
    int graph_slot = hypers->async ? pufferl->write_slot : 0;
    RolloutBuf rollouts = pufferl->rollouts;
    if (hypers->async) {
        rollouts = rollout_time_view(&pufferl->rollouts,
            pufferl->write_slot * hypers->horizon, hypers->horizon);
    }
    EnvBuf* env = &pufferl->env;
    VecEnv* vec = pufferl->vec;
    int block_size = hypers->total_agents / hypers->num_buffers;
    int start = buf * block_size;
    int* layout = vec->policy_layout;

    // Copy observations, rewards, terminals from GPU env buffers to rollout buffer
    ObsTensor* obs_env = &env->obs;
    int n = block_size * obs_env->shape[1];
    Prec obs_dst = puf_slice(rollouts.observations, t, start, block_size);
    // Env obs -> rollout: D2D if same type, else cast (float/uchar → precision_t).
    if (sizeof(obs_t) == sizeof(precision_t)) {
        cudaMemcpyAsync(obs_dst.data,
            obs_env->data + (long)start * obs_env->shape[1],
            n * sizeof(precision_t), cudaMemcpyDeviceToDevice, stream);
    } else {
        cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
            obs_dst.data, obs_env->data + (long)start * obs_env->shape[1], n);
    }

    Prec rew_dst = puf_slice(rollouts.rewards, t, start, block_size);
    Prec term_dst = puf_slice(rollouts.terminals, t, start, block_size);
    cast_rew_term<<<grid_size(block_size), BLOCK_SIZE, 0, stream>>>(
        rew_dst.data, env->rewards.data + start,
        term_dst.data, env->terminals.data + start, block_size);
    if (hypers->grpo) {
        Float gid_dst = puf_slice(rollouts.group_ids, t, start, block_size);
        cudaMemcpyAsync(gid_dst.data, env->group_ids.data + start,
            block_size * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    // Mask always allocated (env-written or synthetic all-ones). Continuous ignores it in sample.
    int mask_size = rollouts.action_mask.shape[2];
    int mask_stride = mask_size;
    Prec mask_slice = puf_slice(rollouts.action_mask, t, start, block_size);
    cast<<<grid_size(block_size * mask_size), BLOCK_SIZE, 0, stream>>>(
        mask_slice.data,
        env->action_mask.data + (long)start * mask_size,
        block_size * mask_size);

    // Per-policy forward: layout[b]..layout[b+1) within each buffer chunk.
    long act_cols = env->actions.shape[1];
    for (int b = 0; b < pufferl->num_policies; b++) {
        int off = layout[b];
        int n = layout[b + 1] - off;
        if (n == 0) {
            continue;
        }

        Policy* pol = &pufferl->policies[b];
        if (warm_stateless && pol->arch.network.num_layers != 0) continue;
        Weights* w = (!pol->frozen && hypers->async)
            ? &pufferl->actor_weights : &pol->weights;
        Activations* acts = &pol->buf_acts[buf];
        Prec* st = &pol->buffer_states[buf];

        int sub = start + off;
        Prec obs_b  = puf_slice(rollouts.observations, t, sub, n);
        Float act_b = puf_slice(rollouts.actions,      t, sub, n);
        Prec lp_b   = puf_slice(rollouts.logprobs,     t, sub, n);
        Prec val_b  = puf_slice(rollouts.values,       t, sub, n);
        Prec mask_b = puf_slice(rollouts.action_mask,  t, sub, n);

        if (pol->arch.network.num_layers > 0) {
            // Per-policy state is compact (n agents); local index 0..n-1.
            zero_term_state<<<grid_size(n * 32), BLOCK_SIZE, 0, stream>>>(
                *st, env->terminals, 0, sub, n);

            // Carry path: snapshot trainable policy state into per-slot initial_states.
            if (!pol->frozen && t == 0 && rollouts.initial_states.data != NULL) {
                int state_n = (int)st->shape[0] * n * (int)st->shape[2];
                Prec slot_st = init_slot(rollouts.initial_states, graph_slot);
                snapshot_state<<<grid_size(state_n), BLOCK_SIZE, 0, stream>>>(
                    slot_st, *st, buf * layout[1], n);
            }
        }

        Prec dec = arch_forward(&pol->arch, *w, *acts, obs_b, *st, stream);
        if (warm_stateless) continue;

        Prec p_logstd = {};
        DecoderWeights* dw = (DecoderWeights*)w->decoder;
        if (dw->continuous) {
            p_logstd = dw->logstd;
        }

        // Offset RNG by off so policies don't collide on per-buffer rng slots.
        sample_logits<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
            dec, p_logstd, pufferl->act_sizes,
            act_b.data, env->actions.data + (long)sub * act_cols,
            lp_b.data, val_b.data,
            pufferl->rng_states[buf] + off,
            mask_b.data, mask_stride, pol->value_head,
            hypers->dealias_time, hypers->aim_on_combat);
        if (!pol->frozen) {
            Prec expert_b = puf_slice(rollouts.expert, t, sub, n);
            apply_expert<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(expert_b.data,
                act_b.data, env->actions.data + (long)sub * act_cols,
                env->expert_weights.data + sub, env->expert_actions.data + (long)sub * NUM_ATNS,
                n);
        }
        if (!pol->frozen && pufferl->teaching) {
            teacher_sample(pufferl, buf, t, sub, n, rollouts, stream);
        }
#ifdef PUF_CONDITIONAL_GROUPS
        if (hypers->klpo && !pol->frozen) {
            Float behavior = puf_slice(rollouts.behavior, t, sub, n);
            KlpoRecord<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dec, act_b.data, behavior.data);
        }
#endif
    }
}

void pufferl_forward(PuffeRL* pufferl, int buf, int t, cudaStream_t stream) {
    Hypers* hypers = &pufferl->hypers;
    // GPU rollout graphs the whole horizon; CPU still graphs one net step.
    bool step_graph = hypers->cudagraphs && pufferl->rollout_graphs != NULL;
    int graph_slot = hypers->async ? pufferl->write_slot : 0;
    int graph = (graph_slot * hypers->horizon + t) * hypers->num_buffers + buf;
    profile_begin("fused_rollout", hypers->profile);

    if (step_graph && pufferl->rollout_graphs[graph] != NULL) {
        assert(cudaGraphLaunch(
            pufferl->rollout_graphs[graph], stream) == cudaSuccess
            && "cudaGraphLaunch failed");
        profile_end(hypers->profile);
        return;
    }

    if (step_graph) {
        assert(cudaStreamBeginCapture(
            stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess
            && "cudaStreamBeginCapture failed");
    }
    pufferl_forward_step(pufferl, buf, t, stream);
    if (step_graph) {
        cudaGraph_t _graph;
        assert(cudaStreamEndCapture(stream, &_graph) == cudaSuccess
                && "cudaStreamEndCapture failed");
        assert(cudaGraphInstantiate(&pufferl->rollout_graphs[graph], _graph, 0)
                == cudaSuccess && "cudaGraphInstantiate failed");
        cudaGraphDestroy(_graph);
        assert(cudaGraphLaunch(pufferl->rollout_graphs[graph], stream) == cudaSuccess
                && "cudaGraphLaunch failed");
    }
    profile_end(hypers->profile);
}

double wall_clock() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Log is a flat float struct (host + device).
constexpr int LOG_NF = (int)(sizeof(Log) / sizeof(float));

// Shared host/device: fold Log into float acc; optionally clear the source.
__host__ __device__ static inline void log_accum(float* acc, Log* log, int clear) {
    if (log->n != 0.0f) {
        const float* el = (const float*)log;
        for (int j = 0; j < LOG_NF; j++) {
            acc[j] += el[j];
        }
    }
    if (clear) {
        float* el = (float*)log;
        for (int j = 0; j < LOG_NF; j++) {
            el[j] = 0.0f;
        }
    }
}

__global__ void log_reduce(Env* envs,
        float* out, int total_agents, int clear) {
    extern __shared__ float sh[];
    int tid = threadIdx.x;
    float local[LOG_NF] = {};
    for (int i = tid; i < total_agents / envs->num_agents; i += blockDim.x) {
        log_accum(local, &envs[i].log, clear);
    }
    for (int j = 0; j < LOG_NF; j++) {
        sh[j * blockDim.x + tid] = local[j];
    }
    block_reduce_sum(sh, out, tid, blockDim.x, LOG_NF);
}

static void env_log_sum(VecEnv* vec, Log* out, int clear) {
    if (PUF_BACKEND == PUF_GPU) {
        log_reduce<<<1, 256, LOG_NF * 256 * sizeof(float)>>>(
            vec->envs, vec->log_scratch, vec->total_agents, clear);
        cudaMemcpy(out, vec->log_scratch, sizeof(Log), cudaMemcpyDeviceToHost);
        return;
    }
    float* acc = (float*)out;
    for (int i = 0; i < vec->size; i++) {
        log_accum(acc, &vec->envs[i].log, clear);
    }
}

#if PUF_BACKEND != PUF_GPU
static void puf_bind_stream(cudaStream_t) {}
static Env* puf_vec_create(int, Dict*, obs_t*, float*, float*, float*) {
    return NULL;
}
#endif

static void env_setup(PuffeRL* p, VecEnv* vec, Dict* vk, Dict* ek) {
    if (PUF_BACKEND == PUF_GPU) {
        assert(vec->buffers == 1 && "GPU env: num_buffers must be 1");
        vec->envs = puf_vec_create(vec->total_agents, ek,
            p->env.obs.data, p->env.actions.data,
            p->env.rewards.data, p->env.terminals.data);
        cudaMalloc((void**)&vec->log_scratch, sizeof(Log));
        cudaMemset(vec->log_scratch, 0, sizeof(Log));
        vec->policy_layout[0] = 0;
        vec->policy_layout[1] = vec->agents_per_buf;
        return;
    }
    int total_agents = vec->total_agents;
    int num_buffers = vec->buffers;
    int apb = vec->agents_per_buf;
    vec->num_workers = dict_get(vk, "num_threads") / num_buffers;
    if (vec->num_workers < 1) {
        vec->num_workers = 1;
    }
    vec->env_starts = (int*)calloc(1, num_buffers * sizeof(int));
    vec->env_counts = (int*)calloc(1, num_buffers * sizeof(int));
    int num_envs = 0;
#ifdef MY_VEC_INIT
    vec->envs = my_vec_init(&num_envs, vec->env_starts,
        vec->env_counts, vk, ek);
#else
    Env* envs = (Env*)calloc(total_agents, sizeof(Env));
    int agents_created = 0;
    while (agents_created < total_agents) {
        envs[num_envs].rng = num_envs;
        puf_init(&envs[num_envs], ek);
        if (envs[num_envs].num_agents <= 0
                || envs[num_envs].num_agents > total_agents - agents_created) {
            fprintf(stderr, "environment agent count does not fit vec.total_agents\n");
            exit(1);
        }
        agents_created += envs[num_envs].num_agents;
        num_envs++;
    }
    envs = (Env*)realloc(envs, num_envs * sizeof(Env));
    int buf = 0, buf_agents = 0;
    for (int i = 0; i < num_envs; i++) {
        buf_agents += envs[i].num_agents;
        if (buf_agents > apb) {
            fprintf(stderr, "environment crosses vector buffer boundary\n");
            exit(1);
        }
        vec->env_counts[buf]++;
        if (buf_agents >= apb && buf < num_buffers - 1) {
            buf++;
            vec->env_starts[buf] = i + 1;
            buf_agents = 0;
        }
    }
    vec->envs = envs;
#endif
    vec->size = num_envs;

    size_t obs_bytes = total_agents * OBS_SIZE * sizeof(obs_t);
    size_t mask_bytes = total_agents * vec->mask_size * sizeof(unsigned char);
    cudaHostAlloc((void**)&vec->observations, obs_bytes, cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->actions, total_agents * NUM_ATNS * sizeof(float),
        cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->rewards, total_agents * sizeof(float),
        cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->terminals, total_agents * sizeof(float),
        cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->action_mask, mask_bytes, cudaHostAllocPortable);
    memset(vec->action_mask, 1, mask_bytes);
    // All-ones bytes are NaN floats: every row starts free.
    cudaHostAlloc((void**)&vec->expert_weights, total_agents * sizeof(float),
        cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->expert_actions, total_agents * NUM_ATNS * sizeof(float),
        cudaHostAllocPortable);
    cudaHostAlloc((void**)&vec->group_ids, total_agents * sizeof(float),
        cudaHostAllocPortable);
    memset(vec->expert_weights, 0xff, total_agents * sizeof(float));
    memset(vec->expert_actions, 0, total_agents * NUM_ATNS * sizeof(float));
    memset(vec->group_ids, 0, total_agents * sizeof(float));

    float frozen_pct = dict_get(vk, "hist_policy_percent");
    for (int buf = 0; buf < num_buffers; buf++) {
        int buf_start = buf * apb;
        int env_start = vec->env_starts[buf];
        int env_count = vec->env_counts[buf];
        int frozen_start = env_count;
        if (vec->num_policies > 1 && frozen_pct > 0.0f) {
            frozen_start = env_count - (int)(frozen_pct * env_count);
        }
        int* counts = (int*)calloc(vec->num_policies, sizeof(int));
        for (int e = 0; e < env_count; e++) {
            Env* eptr = &vec->envs[env_start + e];
            for (int s = 0; s < eptr->num_agents; s++) {
                int policy = e < frozen_start ? 0 : eptr->agents[s].policy;
                assert(policy >= 0 && policy < vec->num_policies);
                counts[policy]++;
            }
        }
        int offset = 0;
        for (int b = 0; b <= vec->num_policies; b++) {
            if (buf == 0) {
                vec->policy_layout[b] = offset;
            } else {
                assert(vec->policy_layout[b] == offset);
            }
            if (b < vec->num_policies) {
                offset += counts[b];
            }
        }
        assert(offset == apb);
        int* cursors = (int*)calloc(vec->num_policies, sizeof(int));
        for (int b = 0; b < vec->num_policies; b++) {
            cursors[b] = buf_start + vec->policy_layout[b];
        }
        for (int e = 0; e < env_count; e++) {
            Env* eptr = &vec->envs[env_start + e];
            int tag = 0;
            for (int s = 0; s < eptr->num_agents; s++) {
                int policy = e < frozen_start ? 0 : eptr->agents[s].policy;
                if (policy > tag) {
                    tag = policy;
                }
                int phys = cursors[policy]++;
                Agent* a = &eptr->agents[s];
                a->observations = vec->observations + (size_t)phys * OBS_SIZE;
                a->actions = vec->actions + (size_t)phys * NUM_ATNS;
                a->rewards = vec->rewards + phys;
                a->terminals = vec->terminals + phys;
                a->action_mask = vec->action_mask + (size_t)phys * vec->mask_size;
                a->expert_weight = vec->expert_weights + phys;
                a->expert_actions = vec->expert_actions + (size_t)phys * NUM_ATNS;
                a->group_id = vec->group_ids + phys;
            }
            eptr->tag = tag;
            eptr->boundary_reached = 0;
        }
        free(cursors);
        free(counts);
    }
}

static void cpu_upload(PuffeRL* p, int start, int n, cudaStream_t stream) {
    VecEnv* v = p->vec;
    EnvBuf* e = &p->env;
    long mask = v->mask_size;
    cudaMemcpyAsync(e->obs.data + (size_t)start * OBS_SIZE,
        v->observations + (size_t)start * OBS_SIZE,
        n * OBS_SIZE * sizeof(obs_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(e->rewards.data + start, v->rewards + start,
        n * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(e->terminals.data + start, v->terminals + start,
        n * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(e->action_mask.data + (size_t)start * mask,
        v->action_mask + (size_t)start * mask,
        n * mask * sizeof(unsigned char), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(e->expert_weights.data + start, v->expert_weights + start,
        n * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(e->expert_actions.data + (size_t)start * NUM_ATNS,
        v->expert_actions + (size_t)start * NUM_ATNS,
        n * NUM_ATNS * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (p->hypers.grpo) {
        cudaMemcpyAsync(e->group_ids.data + start, v->group_ids + start,
            n * sizeof(float), cudaMemcpyHostToDevice, stream);
    }
}

// CPU worker handshake. Atomic on worker_state[]; calloc leaves BUF_STARTING.
enum {
    BUF_STARTING,
    BUF_WAITING,
    BUF_RUNNING,
};

typedef struct {
    PuffeRL* pufferl;
    int buf;
} VecThreadArg;

static void* vec_thread_main(void* arg) {
    VecThreadArg* a = (VecThreadArg*)arg;
    PuffeRL* pufferl = a->pufferl;
    VecEnv* vec = pufferl->vec;
    int buf = a->buf;
    int* state = &vec->worker_state[buf];
    int horizon = pufferl->hypers.horizon;
    cudaSetDevice(pufferl->hypers.gpu_id);
    int apb = vec->agents_per_buf;
    int agent_start = buf * apb;
    int env_start = vec->env_starts[buf];
    int env_count = vec->env_counts[buf];
    Env* envs = vec->envs;
    cudaStream_t stream = pufferl->streams[buf];
    cublas_init_stream(stream);
    cudaEvent_t ev[NUM_EV];
    for (int i = 0; i < NUM_EV; i++) {
        cudaEventCreate(&ev[i]);
    }
    // All workers finish lazy BLAS initialization before any can capture a
    // graph. Stateless warmup consumes no samples and advances no history.
    if (pufferl->hypers.num_layers == 0) {
        pufferl_forward_step(pufferl, buf, 0, stream, true);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    __atomic_store_n(state, BUF_WAITING, __ATOMIC_SEQ_CST);
    float* my_accum = &vec->accum[buf * NUM_PROF];
    struct timespec t0, t1;
    float ms = 0.0f;
    // Per-step GPU timing inserts queue barriers; collect it only on request.
    bool time_gpu = pufferl->hypers.profile;
    while (true) {
        while (__atomic_load_n(state, __ATOMIC_SEQ_CST) != BUF_RUNNING) {
            if (__atomic_load_n(&vec->shutdown, __ATOMIC_SEQ_CST)) {
                for (int i = 0; i < NUM_EV; i++) {
                    cudaEventDestroy(ev[i]);
                }
                return NULL;
            }
        }
        if (__atomic_load_n(&vec->shutdown, __ATOMIC_SEQ_CST)) {
            for (int i = 0; i < NUM_EV; i++) {
                cudaEventDestroy(ev[i]);
            }
            return NULL;
        }
        std::vector<int> closed(env_count, 0);
        bool klpo = pufferl->hypers.klpo;
        int last_step = 0;
        int h2d_pending = 0;
        for (int t = 0; t < horizon - (klpo ? 1 : 0); t++) {
            if (time_gpu) cudaEventRecord(ev[MODEL_START], stream);
            pufferl_forward(pufferl, buf, t, stream);
            if (time_gpu) cudaEventRecord(ev[MODEL_END], stream);
            cudaMemcpyAsync(
                &vec->actions[agent_start * NUM_ATNS],
                &pufferl->env.actions.data[agent_start * NUM_ATNS],
                apb * NUM_ATNS * sizeof(float),
                cudaMemcpyDeviceToHost, stream);
            if (time_gpu) cudaEventRecord(ev[COPY_END], stream);
            cudaStreamSynchronize(stream);
            if (time_gpu) {
                cudaEventElapsedTime(&ms, ev[MODEL_START], ev[MODEL_END]);
                my_accum[PROF_MODEL] += ms;
                cudaEventElapsedTime(&ms, ev[MODEL_END], ev[COPY_END]);
                my_accum[PROF_COPY] += ms;
            }
            if (h2d_pending) {
                cudaEventElapsedTime(&ms, ev[H2D_START], ev[H2D_END]);
                my_accum[PROF_COPY] += ms;
                h2d_pending = 0;
            }
            memset(&vec->rewards[agent_start], 0, apb * sizeof(float));
            memset(&vec->terminals[agent_start], 0, apb * sizeof(float));
            clock_gettime(CLOCK_MONOTONIC, &t0);
            #pragma omp parallel for schedule(static) num_threads(vec->num_workers)
            for (int i = env_start; i < env_start + env_count; i++) {
                if (klpo && closed[i - env_start]) {
                    continue;
                }
                puf_step(&envs[i]);
                if (klpo && t + 1 >= pufferl->hypers.klpo_collect_steps
                        && *envs[i].agents[0].terminals != 0) {
                    closed[i - env_start] = 1;
                    for (int seat = 0; seat < envs[i].num_agents; ++seat) {
                        int physical = envs[i].agents[seat].terminals - vec->terminals;
                        pufferl->klpo_ends[pufferl->write_slot][physical] = t + 1;
                    }
                }
            }
            last_step = t + 1;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            my_accum[PROF_ENV] += (t1.tv_sec - t0.tv_sec) * 1000.0f
                + (t1.tv_nsec - t0.tv_nsec) / 1e6f;
            if (time_gpu) cudaEventRecord(ev[H2D_START], stream);
            cpu_upload(pufferl, agent_start, apb, stream);
            if (time_gpu) cudaEventRecord(ev[H2D_END], stream);
            h2d_pending = time_gpu;
            if (klpo) {
                bool complete = true;
                for (int done : closed) {
                    complete = complete && done;
                }
                if (complete) {
                    break;
                }
            }
        }
        if (klpo) {
            for (int done : closed) {
                if (!done) {
                    fprintf(stderr, "KLPO match exceeded train.horizon capacity; "
                        "increase capacity or reduce klpo_collect_steps\n");
                    exit(1);
                }
            }
            // The final action's outcome must be retained without sampling or
            // executing an extra action from the automatically reset match.
            RolloutBuf output = rollout_time_view(&pufferl->rollouts,
                pufferl->write_slot * horizon, horizon);
            Prec rewards = puf_slice(output.rewards, last_step, agent_start, apb);
            Prec terminals = puf_slice(output.terminals, last_step, agent_start, apb);
            cast_rew_term<<<grid_size(apb), BLOCK_SIZE, 0, stream>>>(
                rewards.data, pufferl->env.rewards.data + agent_start,
                terminals.data, pufferl->env.terminals.data + agent_start, apb);
        }
        cudaStreamSynchronize(stream);
        if (h2d_pending) {
            cudaEventElapsedTime(&ms, ev[H2D_START], ev[H2D_END]);
            my_accum[PROF_COPY] += ms;
        }
        __atomic_store_n(state, BUF_WAITING, __ATOMIC_SEQ_CST);
    }
}

// Fresh episodes + zero RNN carry. Workers sit in BUF_WAITING between rollouts.
static void env_restart(PuffeRL* p) {
    VecEnv* vec = p->vec;
    if (PUF_BACKEND == PUF_GPU) {
        puf_reset(vec->envs);
    } else {
        #pragma omp parallel for schedule(static) num_threads(vec->num_workers)
        for (int i = 0; i < vec->size; i++) {
            puf_reset(&vec->envs[i]);
        }
        cpu_upload(p, 0, vec->total_agents, p->default_stream);
    }
    for (int b = 0; b < p->num_policies; b++) {
        for (int i = 0; i < vec->buffers; i++) {
            Prec* st = &p->policies[b].buffer_states[i];
            cudaMemset(st->data, 0, numel(st->shape) * sizeof(precision_t));
        }
    }
    cudaDeviceSynchronize();
}

static void env_start(PuffeRL* p) {
    VecEnv* vec = p->vec;
    if (PUF_BACKEND == PUF_GPU) {
        env_restart(p);
        return;
    }
    vec->worker_state = (int*)calloc(1, vec->buffers * sizeof(int));
    vec->threads = (pthread_t*)calloc(1, vec->buffers * sizeof(pthread_t));
    VecThreadArg* args = (VecThreadArg*)calloc(1,
        vec->buffers * sizeof(VecThreadArg));
    vec->accum = (float*)calloc(1, vec->buffers * NUM_PROF * sizeof(float));
    env_restart(p);
    for (int i = 0; i < vec->buffers; i++) {
        args[i].pufferl = p;
        args[i].buf = i;
        pthread_create(&vec->threads[i], NULL, vec_thread_main, &args[i]);
    }
    for (int i = 0; i < vec->buffers; i++) {
        int* state = &vec->worker_state[i];
        while (__atomic_load_n(state, __ATOMIC_SEQ_CST) != BUF_WAITING) {}
    }
}

// A historical policy update starts a new match for every environment using
// that policy. Workers are waiting between rollouts while this runs.
static void pufferl_reset_policy_envs(PuffeRL* p, int policy_idx) {
    assert(PUF_BACKEND == PUF_CPU);
    VecEnv* vec = p->vec;
    int apb = vec->agents_per_buf;

    for (int i = 0; i < vec->size; i++) {
        Env* env = &vec->envs[i];
        if (env->tag != policy_idx) {
            continue;
        }

        puf_reset(env);
        env->boundary_reached = 0;
        for (int a = 0; a < env->num_agents; a++) {
            Agent* agent = &env->agents[a];
            int physical = (int)(agent->rewards - vec->rewards);
            int buf = physical / apb;
            int in_buf = physical % apb;
            int agent_policy = 0;
            while (agent_policy + 1 < vec->num_policies
                    && in_buf >= vec->policy_layout[agent_policy + 1]) {
                agent_policy++;
            }

            Policy* policy = &p->policies[agent_policy];
            Prec* state = &policy->buffer_states[buf];
            int policy_agents = (int)state->shape[1];
            int hidden_size = (int)state->shape[2];
            int local = in_buf - vec->policy_layout[agent_policy];
            for (int layer = 0; layer < state->shape[0]; layer++) {
                precision_t* state_agent = state->data
                    + ((long)layer * policy_agents + local) * hidden_size;
                cudaMemsetAsync(state_agent, 0,
                    hidden_size * sizeof(precision_t), p->default_stream);
            }

            *agent->rewards = 0.0f;
            *agent->terminals = 1.0f;
        }
    }

    for (int buf = 0; buf < vec->buffers; buf++) {
        cpu_upload(p, buf * apb, apb, p->default_stream);
    }
    cudaDeviceSynchronize();
}

static void rollout_start(PuffeRL* p) {
    if (PUF_BACKEND == PUF_GPU) {
        cudaStream_t stream = p->streams[0];
        puf_bind_stream(stream);
        cudaEvent_t* ev = p->profile.rollout_ev;
        int slot = p->write_slot;
        bool first = p->hypers.cudagraphs && p->gpu_rollout_graph[slot] == NULL;
        p->profile.skip_rollout_time = first;
        if (p->hypers.cudagraphs && !first) {
            cudaEventRecord(ev[0], stream);
            cudaGraphLaunch(p->gpu_rollout_graph[slot], stream);
            cudaEventRecord(ev[1], stream);
            return;
        }
        double t_cap = 0;
        if (first) {
            t_cap = wall_clock();
            assert(cudaStreamBeginCapture(
                stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess
                && "cudaStreamBeginCapture failed");
        }
        int H = p->hypers.horizon;
        for (int t = 0; t < H; t++) {
            int base = t * EV_T;
            cudaEventRecord(ev[base + MODEL_START], stream);
            pufferl_forward_step(p, 0, t, stream);
            cudaEventRecord(ev[base + MODEL_END], stream);
            puf_step(p->vec->envs);
            cudaEventRecord(ev[base + ENV_END], stream);
        }
        if (first) {
            cudaGraph_t graph;
            assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess
                && "cudaStreamEndCapture failed");
            assert(cudaGraphInstantiate(
                &p->gpu_rollout_graph[slot], graph, 0)
                == cudaSuccess && "cudaGraphInstantiate failed");
            cudaGraphDestroy(graph);
            double dt = wall_clock() - t_cap;
            p->start_time += dt;
            p->last_log_time += dt;
            cudaGraphLaunch(p->gpu_rollout_graph[slot], stream);
        }
        return;
    }
    for (int buf = 0; buf < p->vec->buffers; buf++) {
        int* state = &p->vec->worker_state[buf];
        __atomic_store_n(state, BUF_RUNNING, __ATOMIC_SEQ_CST);
    }
}

void rollout_finish(PuffeRL* p, double t0) {
    if (!p->hypers.klpo) {
        p->collected_steps += (long)p->hypers.horizon
            * p->vec->policy_layout[1] * p->vec->buffers;
    }
    if (PUF_BACKEND == PUF_GPU) {
        cudaStreamSynchronize(p->streams[0]);
        float model_ms = 0.0f, env_ms = 0.0f, ms;
        cudaEvent_t* ev = p->profile.rollout_ev;
        if (p->profile.skip_rollout_time) {
            p->profile.skip_rollout_time = 0;
            return;
        }
        if (p->hypers.cudagraphs && p->gpu_rollout_graph[p->write_slot] != NULL) {
            cudaEventElapsedTime(&ms, ev[0], ev[1]);
            p->profile.accum[PROF_ROLLOUT] += ms;
            return;
        }
        int H = p->hypers.horizon;
        for (int t = 0; t < H; t++) {
            int base = t * EV_T;
            cudaEventElapsedTime(&ms, ev[base + MODEL_START], ev[base + MODEL_END]);
            model_ms += ms;
            cudaEventElapsedTime(&ms, ev[base + MODEL_END], ev[base + ENV_END]);
            env_ms += ms;
        }
        p->profile.accum[PROF_MODEL] += model_ms;
        p->profile.accum[PROF_ENV] += env_ms;
        p->profile.accum[PROF_ROLLOUT] += model_ms + env_ms;
        return;
    }
    for (int buf = 0; buf < p->vec->buffers; buf++) {
        int* state = &p->vec->worker_state[buf];
        while (__atomic_load_n(state, __ATOMIC_SEQ_CST) != BUF_WAITING) {}
    }
    if (p->hypers.klpo) {
        long decisions = 0;
        int learners = p->vec->policy_layout[1];
        for (int buf = 0; buf < p->vec->buffers; ++buf) {
            for (int row = 0; row < learners; ++row) {
                decisions += p->klpo_ends[p->write_slot][buf * p->vec->agents_per_buf + row];
            }
        }
        p->klpo_slot_steps[p->write_slot] = decisions;
        p->collected_steps += decisions;
    }
    float sec = (float)(wall_clock() - t0);
    p->profile.accum[PROF_ROLLOUT] += sec * 1000.0f;
    float eval_prof[NUM_PROF] = {0};
    for (int buf = 0; buf < p->vec->buffers; buf++) {
        float* src = &p->vec->accum[buf * NUM_PROF];
        for (int i = 0; i < NUM_PROF; i++) {
            eval_prof[i] += src[i];
        }
        memset(src, 0, NUM_PROF * sizeof(float));
    }
    p->profile.accum[PROF_MODEL] += eval_prof[PROF_MODEL] / p->vec->buffers;
    p->profile.accum[PROF_ENV] += eval_prof[PROF_ENV] / p->vec->buffers;
    p->profile.accum[PROF_COPY] += eval_prof[PROF_COPY] / p->vec->buffers;
}

static void env_close(VecEnv* vec) {
    if (PUF_BACKEND == PUF_GPU) {
        puf_close(vec->envs);
        cudaFree(vec->log_scratch);
        return;
    }
    __atomic_store_n(&vec->shutdown, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < vec->buffers; i++) {
        pthread_join(vec->threads[i], NULL);
    }
    for (int i = 0; i < vec->size; i++) {
        puf_close(&vec->envs[i]);
    }
#ifdef MY_VEC_CLOSE
    my_vec_close(vec->envs);
#endif
}

void vec_log(VecEnv* vec, Dict* out, int clear) {
    Log aggregate = {0};
    float* acc = (float*)&aggregate;
    env_log_sum(vec, &aggregate, clear);

    float n = aggregate.n;
    Dict env_out = {0};
    if (n > 0.0f) {
        for (int j = 0; j < LOG_NF; j++) {
            acc[j] /= n;
        }
        puf_log(&aggregate, &env_out);
    }
    dict_set(&env_out, "n", n);
    for (int i = 0; i < env_out.size; i++) {
        char key[256];
        snprintf(key, sizeof(key), "env/%s", env_out.items[i].key);
        dict_set(out, key, env_out.items[i].value);
    }
    dict_clear(&env_out);
}

static Prec slice_rows(Prec p, int off, int n) {
    int row = 1;
    for (int i = 1; i < PUF_MAX_DIMS && p.shape[i]; i++) {
        row *= (int)p.shape[i];
    }
    Prec out = p;
    out.data = p.data + (int64_t)off * row;
    out.shape[0] = n;
    return out;
}

static Float slice_rows(Float p, int off, int n) {
    int row = 1;
    for (int i = 1; i < PUF_MAX_DIMS && p.shape[i]; i++) {
        row *= (int)p.shape[i];
    }
    Float out = p;
    out.data = p.data + (int64_t)off * row;
    out.shape[0] = n;
    return out;
}

// Transpose (A, B, C) → (B, A, C). Sequential, coalesced on dest rows.
// Two types: actions are float32 (large discrete IDs); everything else is Prec.
__global__ void transpose_102(precision_t* dst, const precision_t* src,
        int A, int B, int C, int buffer_rows, int learner_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int learners = B / buffer_rows * learner_rows;
    int total = A * learners * C;
    if (idx >= total) {
        return;
    }
    int a = idx / (learners * C);
    int rem = idx % (learners * C);
    int b = rem / C;
    int c = rem % C;
    int physical = b / learner_rows * buffer_rows + b % learner_rows;
    dst[b * A * C + a * C + c] = src[(a * B + physical) * C + c];
}

#if !defined(PRECISION_FLOAT)
__global__ void transpose_102(float* dst, const float* src, int A, int B, int C, int buffer_rows, int learner_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int learners = B / buffer_rows * learner_rows;
    int total = A * learners * C;
    if (idx >= total) {
        return;
    }
    int a = idx / (learners * C);
    int rem = idx % (learners * C);
    int b = rem / C;
    int c = rem % C;
    int physical = b / learner_rows * buffer_rows + b % learner_rows;
    dst[b * A * C + a * C + c] = src[(a * B + physical) * C + c];
}
#endif

// Cosine decay base → min over t in [0, T). Double for t/T (float loses
// precision past 2^24). Caller passes epoch and total train epochs.
float cosine_annealing(float base, float min_v, long t, long T) {
    double u = (double)t / (double)T;
    return min_v + 0.5f * (base - min_v) * (1.0f + (float)cos(M_PI * u));
}

// Flat at base, then linear down to min_v over the last cooldown fraction of
// [0, T).
float linear_cooldown(float base, float min_v, float cooldown, long t, long T) {
    double u = ((double)t / (double)T - (1.0 - cooldown)) / cooldown;
    u = fmin(fmax(u, 0.0), 1.0);
    return base + (float)u * (min_v - base);
}

// Scales learner rewards, then clips them when clip is positive.
__global__ void transform_rewards_kernel(precision_t* dst, float scale, float clip, int n) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n;
            idx += blockDim.x * gridDim.x) {
        float v = scale * to_float(dst[idx]);
        dst[idx] = from_float(clip > 0 ? fminf(fmaxf(v, -clip), clip) : v);
    }
}

// 1-thread graph node. cudaEventElapsedTime does not timestamp in-graph events.
__global__ void puf_stamp(unsigned long long* dst) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = t;
}

static void prepare_rollout(PuffeRL* pufferl, RolloutBuf src, int slot,
        cudaStream_t stream) {
    Hypers* hypers = &pufferl->hypers;
    RolloutBuf* rollouts = &pufferl->train_rollouts;
    unsigned long long* st = pufferl->profile.stamps + slot * NUM_TE;
    puf_stamp<<<1, 1, 0, stream>>>(st + TE_S);

    int T = src.observations.shape[0];
    int B = src.observations.shape[1];
    int obs_size = (int)src.observations.shape[2];
    int num_atns = (int)src.actions.shape[2];
    int mask_c = src.action_mask.shape[2];
    int buffer_rows = pufferl->vec->agents_per_buf;
    int learner_rows = pufferl->vec->policy_layout[1];
    transpose_102<<<grid_size(T * B * obs_size), BLOCK_SIZE, 0, stream>>>(
        rollouts->observations.data, src.observations.data, T, B, obs_size, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B * num_atns), BLOCK_SIZE, 0, stream>>>(
        rollouts->actions.data, src.actions.data, T, B, num_atns, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
        rollouts->logprobs.data, src.logprobs.data, T, B, 1, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
        rollouts->rewards.data, src.rewards.data, T, B, 1, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
        rollouts->terminals.data, src.terminals.data, T, B, 1, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
        rollouts->values.data, src.values.data, T, B, 1, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B * mask_c), BLOCK_SIZE, 0, stream>>>(
        rollouts->action_mask.data, src.action_mask.data, T, B, mask_c, buffer_rows, learner_rows);
    transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
        rollouts->expert.data, src.expert.data, T, B, 1, buffer_rows, learner_rows);
    if (pufferl->teaching) {
        transpose_102<<<grid_size(T * B * num_atns), BLOCK_SIZE, 0, stream>>>(
            rollouts->teacher.data, src.teacher.data, T, B, num_atns, buffer_rows, learner_rows);
    }

    if (hypers->klpo) {
        transpose_102<<<grid_size(T * B * mask_c), BLOCK_SIZE, 0, stream>>>(
            rollouts->behavior.data, src.behavior.data, T, B, mask_c, buffer_rows, learner_rows);
    }
    if (hypers->grpo) {
        transpose_102<<<grid_size(T * B), BLOCK_SIZE, 0, stream>>>(
            rollouts->group_ids.data, src.group_ids.data, T, B, 1, buffer_rows, learner_rows);
    }

    if (hypers->reward_scale != 1 || hypers->reward_clip > 0) {
        transform_rewards_kernel<<<grid_size(
            numel(rollouts->rewards.shape)), BLOCK_SIZE, 0, stream>>>(
            rollouts->rewards.data, hypers->reward_scale, hypers->reward_clip,
            numel(rollouts->rewards.shape));
    }

    if (hypers->grpo) {
        int n_rows = (int)rollouts->observations.shape[0];
        cudaMemsetAsync(pufferl->grpo_ht, 0, GRPO_HT_SIZE * sizeof(GrpoSlot), stream);
        grpo_collect_kernel<<<grid_size(n_rows), BLOCK_SIZE, 0, stream>>>(
            rollouts->group_ids.data, rollouts->rewards.data,
            rollouts->terminals.data, rollouts->expert.data,
            pufferl->grpo_ht, hypers->gamma, n_rows, T, pufferl->current_gamma);
        grpo_assign_kernel<<<grid_size(n_rows), BLOCK_SIZE, 0, stream>>>(
            rollouts->group_ids.data, rollouts->rewards.data,
            rollouts->terminals.data, rollouts->expert.data,
            pufferl->grpo_ht, rollouts->group_adv.data,
            hypers->gamma, n_rows, T, pufferl->current_gamma);
    }

    if (hypers->reset_every_horizon || src.initial_states.data == NULL) {
        cudaMemsetAsync(pufferl->train_state.data, 0,
            numel(pufferl->train_state.shape) * sizeof(precision_t), stream);
    } else {
        Prec slot_st = init_slot(src.initial_states, slot);
        cudaMemcpyAsync(pufferl->train_state.data, slot_st.data,
            numel(pufferl->train_state.shape) * sizeof(precision_t),
            cudaMemcpyDeviceToDevice, stream);
    }
    puf_stamp<<<1, 1, 0, stream>>>(st + TE_MID);

}

static void train_epoch_gpu(PuffeRL* pufferl, RolloutBuf src, int slot,
        cudaStream_t stream) {
    Hypers* hypers = &pufferl->hypers;
    RolloutBuf* rollouts = &pufferl->train_rollouts;
    unsigned long long* st = pufferl->profile.stamps + slot * NUM_TE;
    if (!hypers->klpo) {
        prepare_rollout(pufferl, src, slot, stream);
    }
    int T = rollouts->observations.shape[1];
    int batch_size = pufferl->vec->policy_layout[1] * hypers->num_buffers * hypers->horizon;
    int mb_segs = hypers->minibatch_size / hypers->horizon;
    int total_minibatches = hypers->replay_ratio * batch_size / hypers->minibatch_size;
    int n_rows = (int)rollouts->observations.shape[0];
    int Nmb = (int)pufferl->train_buf.mb_advantages.shape[0];
    int Tmb = (int)pufferl->train_buf.mb_advantages.shape[1];
    constexpr int ADV_THREADS = 64;
    int adv_grid = (Nmb + ADV_THREADS - 1) / ADV_THREADS;
    Policy* primary = &pufferl->policies[0];
    Replay* replay = &pufferl->replay;
    if (hypers->prioritized_replay && !hypers->klpo) {
        puff_advantage<<<grid_size(n_rows), BLOCK_SIZE, 0, stream>>>(
            rollouts->values.data, rollouts->rewards.data, rollouts->terminals.data,
            NULL, replay->advantages.data, replay->returns.data,
            hypers->gamma, hypers->gae_lambda, 1, 1, n_rows, T, pufferl->current_gamma,
            hypers->grpo ? rollouts->group_adv.data : NULL);
        ReplayWeights<<<grid_size(n_rows), BLOCK_SIZE, 0, stream>>>(
            replay->advantages.data, replay->probabilities.data, n_rows, T, hypers->prio_alpha);
        ReplayCDF<<<1, 1, 0, stream>>>(replay->probabilities.data, replay->cdf.data, n_rows);
    }
    for (int mb = 0; mb < total_minibatches; ++mb) {
        int dest_off = (mb * mb_segs) % n_rows;
        RolloutBuf selected = *rollouts;
        Prec state = pufferl->train_state;
        TrainGraph graph = pufferl->train_buf;
        if (hypers->prioritized_replay) {
            long* rng_offset = pufferl->rng_offset + hypers->num_buffers;
            ReplaySample<<<grid_size(Nmb), BLOCK_SIZE, 0, stream>>>(
                replay->indices, replay->importance.data, replay->cdf.data,
                replay->probabilities.data, n_rows, Nmb, replay->beta,
                pufferl->seed, rng_offset);
            ReplayAdvance<<<1, 1, 0, stream>>>(rng_offset, Nmb);
            GatherReplay(replay, *rollouts, state, stream);
            selected = replay->batch;
            state = replay->state;
            dest_off = 0;
            graph.mb_importance = replay->importance.data;
        }
        graph.mb_obs = slice_rows(selected.observations, dest_off, Nmb);
        graph.mb_actions = slice_rows(selected.actions, dest_off, Nmb);
        graph.mb_logprobs = slice_rows(selected.logprobs, dest_off, Nmb);
        graph.mb_terminals = slice_rows(selected.terminals, dest_off, Nmb);
        graph.mb_rewards = slice_rows(selected.rewards, dest_off, Nmb);
        graph.mb_values = slice_rows(selected.values, dest_off, Nmb);
        graph.mb_action_mask = slice_rows(selected.action_mask, dest_off, Nmb);
        graph.mb_expert = slice_rows(selected.expert, dest_off, Nmb);
        if (hypers->grpo) {
            graph.mb_group_adv = slice_rows(selected.group_adv, dest_off, Nmb);
        }
        if (pufferl->teaching) {
            graph.mb_teacher = slice_rows(selected.teacher, dest_off, Nmb);
        }
        graph.mb_state = state;
        DecoderWeights* dw_train = (DecoderWeights*)primary->weights.decoder;
        Prec p_logstd = {};
        if (dw_train->continuous) {
            p_logstd = dw_train->logstd;
        }
        Prec dec = arch_forward_train(&primary->arch, primary->weights,
            pufferl->train_activs, graph.mb_obs, graph.mb_state,
            graph.mb_terminals, dest_off, graph, p_logstd,
            pufferl->act_sizes, pufferl->ppo_bufs.grad_logits.data,
            pufferl->ppo_bufs.new_logprobs.data, hypers->value_head,
            hypers->dealias_time, hypers->aim_on_combat, stream);
        if (hypers->klpo) {
#ifdef PUF_CONDITIONAL_GROUPS
            int blocks = grid_size(Nmb * Tmb);
            KlpoLoss<<<blocks, PPO_THREADS, 0, stream>>>(dec,
                selected.behavior.data, selected.targets.data, graph.mb_actions.data,
                graph.mb_importance, pufferl->klpo_counts, n_rows, hypers->klpo_beta,
                pufferl->ppo_bufs.grad_logits.data, pufferl->ppo_bufs.grad_values.data,
                pufferl->ppo_bufs.ppo_partials.data);
            ppo_loss_reduce<<<1, LOSS_N, 0, stream>>>(pufferl->losses,
                pufferl->ppo_bufs.ppo_partials.data, blocks);
#endif
        } else {
            puff_advantage<<<adv_grid, ADV_THREADS, 0, stream>>>(
                graph.mb_gae_v.data, graph.mb_rewards.data,
                graph.mb_terminals.data,
                hypers->vtrace ? graph.mb_imp.data : NULL,
                graph.mb_advantages.data, graph.mb_gae_v.data,
                hypers->gamma, hypers->gae_lambda,
                hypers->vtrace_rho_clip, hypers->vtrace_c_clip, Nmb, Tmb, pufferl->current_gamma,
                hypers->grpo ? graph.mb_group_adv.data : NULL);
            graph.mb_returns = graph.mb_gae_v;

            ppo_loss_fwd_bwd(dec, p_logstd, graph,
                pufferl->act_sizes, pufferl->losses,
                hypers->clip_coef, hypers->vf_clip_coef, hypers->vf_coef,
                pufferl->ppo_bufs.ent_coef, pufferl->ppo_bufs.teacher_coef,
                pufferl->ppo_bufs, hypers->value_head, pufferl->is_continuous,
                hypers->norm_adv, stream, hypers->spo, hypers->dealias_time,
                hypers->aim_on_combat);
        }

        Float grad_logits = pufferl->ppo_bufs.grad_logits;
        Float grad_logstd = pufferl->is_continuous
            ? pufferl->ppo_bufs.grad_logstd : Float();
        Float grad_values = pufferl->ppo_bufs.grad_values;
        arch_backward(&primary->arch, primary->weights, pufferl->train_activs,
            grad_logits, grad_logstd, grad_values, stream);

        if (pufferl->nccl_comm != NULL && hypers->world_size > 1) {
            ncclAllReduce(pufferl->grad.data, pufferl->grad.data,
                numel(pufferl->grad.shape), NCCL_PRECISION, ncclAvg,
                pufferl->nccl_comm, stream);
        }
        muon_step(&pufferl->muon, primary->master_weights,
            USE_BF16 ? primary->param.data : NULL,
            pufferl->grad, hypers->max_grad_norm, stream);
    }
    puf_stamp<<<1, 1, 0, stream>>>(st + TE_E);
}

// The discount in use: gamma, moving geometrically in 1 - gamma toward
// gamma_end over gamma_episodes completed episodes.
float puf_current_gamma(const PuffeRL* pufferl) {
    const Hypers* hypers = &pufferl->hypers;
    if (hypers->gamma_episodes <= 0) return hypers->gamma;
    double fraction = fmin(1.0, (double)pufferl->completed_episodes / hypers->gamma_episodes);
    return 1.0 - (1.0 - hypers->gamma)
        * pow((1.0 - hypers->gamma_end) / (1.0 - hypers->gamma), fraction);
}

// The teacher's imitation weight: teacher_weight falling linearly to zero at
// teacher_steps, or held constant without a positive teacher_steps. Zero
// without a teacher.
float puf_teacher_coef(const PuffeRL* pufferl) {
    const Hypers* hypers = &pufferl->hypers;
    if (!pufferl->teaching) {
        return 0.0f;
    }
    if (hypers->teacher_steps <= 0) {
        return hypers->teacher_weight;
    }
    return hypers->teacher_weight * (float)fmax(0.0,
        1.0 - (double)pufferl->global_step / hypers->teacher_steps);
}

void train_impl(PuffeRL* pufferl, RolloutBuf* src_arg) {
    Hypers* hypers = &pufferl->hypers;
    RolloutBuf src = src_arg ? *src_arg : pufferl->rollouts;
    cudaStream_t train_stream = pufferl->train_stream;

    int batch_size = pufferl->vec->policy_layout[1] * hypers->num_buffers * hypers->horizon;
    bool anneal_lr = hypers->anneal_lr;
    long current_epoch = hypers->klpo ? pufferl->global_step : pufferl->epoch;
    Muon* muon = &pufferl->muon;

    // Schedule over this rank's train epochs (same as outer loop), not global
    // total_timesteps/batch — multi-GPU would otherwise only traverse 1/W of the
    // cosine and never reach min_lr / min_ent.
    long total_epochs = hypers->klpo ? hypers->total_timesteps
        : hypers->total_timesteps / hypers->world_size / batch_size;
    if (hypers->lr_cooldown > 0) {
        float lr = linear_cooldown(hypers->lr, hypers->min_lr_ratio * hypers->lr,
            hypers->lr_cooldown, current_epoch, total_epochs);
        cudaMemcpy(muon->lr, &lr, sizeof(float), cudaMemcpyHostToDevice);
    } else if (anneal_lr) {
        float lr_min = hypers->min_lr_ratio * hypers->lr;
        float lr = cosine_annealing(hypers->lr, lr_min, current_epoch, total_epochs);
        cudaMemcpyAsync(muon->lr, &lr, sizeof(float),
            cudaMemcpyHostToDevice, train_stream);
    }

    // Annealed entropy coefficient — same cosine shape as lr. With PG signal
    // alive, the entropy bonus that kept early-training exploratory becomes
    // load-bearing dead weight late in training; cosine-decay frees the policy
    // to commit harder on what it has already learned.
    float current_ent_coef = hypers->ent_coef;
    if (hypers->anneal_ent_coef) {
        float ent_min = hypers->min_ent_coef_ratio * hypers->ent_coef;
        current_ent_coef = cosine_annealing(
            hypers->ent_coef, ent_min, current_epoch, total_epochs);
    }
    // Host write + H2D stay outside the graph; device ptr is what kernels read.
    cudaMemcpyAsync(pufferl->ppo_bufs.ent_coef, &current_ent_coef,
        sizeof(float), cudaMemcpyHostToDevice, train_stream);
    float teacher_coef = puf_teacher_coef(pufferl);
    cudaMemcpyAsync(pufferl->ppo_bufs.teacher_coef, &teacher_coef,
        sizeof(float), cudaMemcpyHostToDevice, train_stream);

    if (hypers->prioritized_replay) {
        float fraction = fminf(1.0f, (float)current_epoch / total_epochs);
        float beta = hypers->klpo ? 1.0f
            : hypers->prio_beta0 + (1.0f - hypers->prio_beta0) * fraction;
        cudaMemcpyAsync(pufferl->replay.beta, &beta,
            sizeof(float), cudaMemcpyHostToDevice, train_stream);
    }
    float gamma = puf_current_gamma(pufferl);
    cudaMemcpyAsync(pufferl->current_gamma, &gamma,
        sizeof(float), cudaMemcpyHostToDevice, train_stream);

    int slot = hypers->async ? pufferl->async_ready_slot : 0;
    int total_minibatches = hypers->replay_ratio * batch_size / hypers->minibatch_size;
    int bucket = 0;
    if (hypers->klpo) {
#ifdef PUF_CONDITIONAL_GROUPS
        int longest = 0;
        for (int row = 0; row < pufferl->vec->total_agents; ++row) {
            longest = std::max(longest, pufferl->klpo_ends[slot][row]);
        }
        int time = 1;
        while (time <= longest) {
            time *= 2;
            ++bucket;
        }
        time = std::min(time, hypers->horizon);
        src.observations.shape[0] = time;
        RolloutTrainLength(&pufferl->train_rollouts, time);
        RolloutTrainLength(&pufferl->replay.batch, time);
        TrainGraph* graph = &pufferl->train_buf;
        graph->mb_advantages.shape[1] = graph->mb_imp.shape[1] = graph->mb_gae_v.shape[1] = time;
        PPOBufs* ppo = &pufferl->ppo_bufs;
        ppo->grad_logits.shape[1] = ppo->grad_values.shape[1] = ppo->new_logprobs.shape[1] = time;
        int samples = graph->mb_advantages.shape[0];
        ArchTrainLength(pufferl->policies[0].weights, pufferl->train_activs, samples, time);
        prepare_rollout(pufferl, src, slot, train_stream);
        RolloutBuf* data = &pufferl->train_rollouts;
        int rows = data->observations.shape[0];
        cudaMemcpyAsync(pufferl->klpo_device_ends, pufferl->klpo_ends[slot],
            pufferl->vec->total_agents * sizeof(int), cudaMemcpyHostToDevice, train_stream);
        cudaMemsetAsync(pufferl->klpo_counts, 0, 2 * sizeof(float), train_stream);
        KlpoPrepare<<<grid_size(rows), BLOCK_SIZE, 0, train_stream>>>(
            data->rewards.data, data->terminals.data, data->targets.data,
            pufferl->replay.probabilities.data, pufferl->klpo_counts, rows, time,
            pufferl->klpo_device_ends, pufferl->vec->agents_per_buf, pufferl->vec->policy_layout[1],
            pufferl->current_gamma, hypers->klpo_whole_match, hypers->prio_alpha);
        float counts[2];
        cudaMemcpyAsync(counts, pufferl->klpo_counts, sizeof(counts),
            cudaMemcpyDeviceToHost, train_stream);
        cudaStreamSynchronize(train_stream);
        if (counts[0] <= 0 || (long)counts[1] != pufferl->klpo_slot_steps[slot]) {
            fprintf(stderr, "KLPO complete-match accounting mismatch: %.0f targets for %ld actions\n",
                counts[1], pufferl->klpo_slot_steps[slot]);
            exit(1);
        }
        pufferl->klpo_episodes += (long)counts[0];
        pufferl->klpo_decisions += (long)counts[1];
        ReplayCDF<<<1, 1, 0, train_stream>>>(pufferl->replay.probabilities.data,
            pufferl->replay.cdf.data, rows);
#endif
    }
    cudaGraphExec_t* train_graph = hypers->klpo ? &pufferl->klpo_graphs[slot][bucket]
        : &pufferl->train_cudagraph[slot];
    bool first = hypers->cudagraphs && *train_graph == NULL;
    profile_begin("train_forward_backward", hypers->profile);
    if (first) {
        double t_cap = wall_clock();
        assert(cudaStreamBeginCapture(
            train_stream, cudaStreamCaptureModeThreadLocal)
            == cudaSuccess && "cudaStreamBeginCapture failed");
        train_epoch_gpu(pufferl, src, slot, train_stream);
        cudaGraph_t graph;
        assert(cudaStreamEndCapture(train_stream, &graph)
            == cudaSuccess && "cudaStreamEndCapture failed");
        assert(cudaGraphInstantiate(
            train_graph, graph, 0)
            == cudaSuccess && "cudaGraphInstantiate failed");
        cudaGraphDestroy(graph);
        double dt = wall_clock() - t_cap;
        pufferl->start_time += dt;
        pufferl->last_log_time += dt;
    }
    if (hypers->cudagraphs) {
        cudaGraphLaunch(*train_graph, train_stream);
    } else {
        train_epoch_gpu(pufferl, src, slot, train_stream);
    }
    profile_end(hypers->profile);

    cudaStreamSynchronize(train_stream);

    if (total_minibatches > 0) {
        unsigned long long h[NUM_TE];
        cudaMemcpy(h, pufferl->profile.stamps + slot * NUM_TE,
            sizeof(h), cudaMemcpyDeviceToHost);
        pufferl->profile.accum[PROF_TRAIN_MISC] +=
            (float)(h[TE_MID] - h[TE_S]) * 1e-6f;
        pufferl->profile.accum[PROF_TRAIN_MODEL] +=
            (float)(h[TE_E] - h[TE_MID]) * 1e-6f;
    }
    pufferl->epoch += 1;
}

// Load policy weights (flat fp32 checkpoint). Safe between rollouts —
// graphs hold the pointer, not a copy of the data.
// Checkpoint I/O (load/save weights).
void mkdir_p(const char* path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            assert((mkdir(tmp, 0777) == 0 || errno == EEXIST)
                && "failed to create directory");
            *p = '/';
        }
    }
    assert((mkdir(tmp, 0777) == 0 || errno == EEXIST)
        && "failed to create directory");
}

void puf_find_latest_checkpoint(const char* dir,
        char* out, size_t out_size, time_t* best_time) {
    DIR* dp = opendir(dir);
    if (!dp) {
        return;
    }

    struct dirent* ent = NULL;
    while ((ent = readdir(dp))) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }

        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);

        struct stat st;
        if (stat(path, &st) != 0) {
            continue;
        }

        if (S_ISDIR(st.st_mode)) {
            puf_find_latest_checkpoint(path, out, out_size, best_time);
        } else if (S_ISREG(st.st_mode)) {
            size_t plen = strlen(path);
            if (plen < 4 || strcmp(path + plen - 4, ".bin") != 0) continue;
            if (st.st_ctime < *best_time) continue;
            *best_time = st.st_ctime;
            snprintf(out, out_size, "%s", path);
        }
    }

    closedir(dp);
}

const char* puf_checkpoint_path_key(Ini* ini, const char* key,
        char* out, size_t out_size) {
    const char* load_path = puf_ini_get_str(ini, "base", key);
    if (!load_path || strcmp(load_path, "None") == 0) {
        return NULL;
    }

    if (strcmp(load_path, "latest") != 0) {
        return load_path;
    }

    char root[2048];
    snprintf(root, sizeof(root), "%s/%s",
        puf_ini_get_str(ini, "base", "checkpoint_dir"),
        puf_ini_get_str(ini, "base", "env_name"));

    out[0] = 0;
    time_t best_time = 0;
    puf_find_latest_checkpoint(root, out, out_size, &best_time);
    assert(out[0] && "no .bin checkpoints found");
    return out;
}

void puf_save_weights(PuffeRL* p, const char* path) {
    Float mw = p->policies[0].master_weights;
    int64_t nbytes = numel(mw.shape) * sizeof(float);
    float* buf = (float*)malloc(nbytes);
    muon_ship_weights(&p->muon, mw, buf);
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, getpid());
    FILE* fp = fopen(tmp, "wb");
    assert(fp && "failed to open weights for writing");
    assert(fwrite(buf, 1, nbytes, fp) == (size_t)nbytes
        && "failed to write weights");
    fclose(fp);
    assert(rename(tmp, path) == 0 && "failed to publish weights");
    const Hypers* hypers = &p->hypers;
    PufLearnerSave save = {
        .weights = buf,
        .count = numel(mw.shape),
        .hidden_size = hypers->hidden_size,
        .num_layers = hypers->num_layers,
        .layer_norm = hypers->layer_norm,
        .value_bins = hypers->value_head.bins,
        .value_min = hypers->value_head.min,
        .value_max = hypers->value_head.max,
        .reward_scale = hypers->reward_scale,
        .gamma = puf_current_gamma(p),
    };
    puf_learner_saved(&save);
    free(buf);
}

// Load a save into fp32 master weights and cast them to params. Up to two
// non-overlapping optional parameter blocks (gap1 before gap2, e.g. conditional
// aim deltas and env action parts) may be absent from the save and zero-filled,
// and a narrower encoder (src_cols < enc_cols) is zero-padded per row.
void puf_load_weights_into(Float dst, Prec params, Prec gap1, Prec gap2,
        int enc_rows, int enc_cols, cudaStream_t stream, const char* path) {
    int64_t count = numel(dst.shape);
    FILE* fp = fopen(path, "rb");
    assert(fp && "failed to open weights for reading");
    fseek(fp, 0, SEEK_END);
    int64_t floats = ftell(fp) / (int64_t)sizeof(float);
    rewind(fp);
    int64_t g1_count = gap1.data ? numel(gap1.shape) : 0;
    int64_t g1_start = gap1.data ? gap1.data - params.data : count;
    int64_t g2_count = gap2.data ? numel(gap2.shape) : 0;
    int64_t g2_start = gap2.data ? gap2.data - params.data : count;
    bool skip1 = false, skip2 = false, matched = false;
    int src_cols = enc_cols;
    // Prefer exact input width first across all gap combinations, then narrower encoder.
    for (int pass = 0; pass < 2 && !matched; ++pass) {
        for (int m = 0; m < 4 && !matched; ++m) {
            bool s1 = (m & 1) != 0, s2 = (m & 2) != 0;
            if ((s1 && g1_count == 0) || (s2 && g2_count == 0)) continue;
            if (s1 && s2 && g1_start + g1_count > g2_start) continue;
            int64_t gap_total = (s1 ? g1_count : 0) + (s2 ? g2_count : 0);
            int64_t diff = (count - gap_total) - floats;
            if (pass == 0 && diff == 0) {
                skip1 = s1; skip2 = s2; src_cols = enc_cols; matched = true;
            } else if (pass == 1 && enc_rows > 0 && diff > 0
                    && diff % enc_rows == 0 && diff / enc_rows < enc_cols) {
                skip1 = s1; skip2 = s2;
                src_cols = enc_cols - (int)(diff / enc_rows);
                matched = true;
            }
        }
    }
    if (!matched) {
        fprintf(stderr, "puf_load_weights_into: %s has %lld floats, policy expects %lld "
            "(gap1=%lld, gap2=%lld, enc=%dx%d)\n", path, (long long)floats, (long long)count,
            (long long)g1_count, (long long)g2_count, enc_rows, enc_cols);
        assert(false && "weights file does not match the policy shape");
    }
    float* buf = (float*)calloc(count, sizeof(float));
    int64_t pos = 0, nread = 0;
    if (src_cols < enc_cols) {
        for (int r = 0; r < enc_rows; ++r) {
            nread += fread(buf + (int64_t)r * enc_cols, sizeof(float), src_cols, fp);
        }
        pos = (int64_t)enc_rows * enc_cols;
    }
    if (skip1) {
        nread += fread(buf + pos, sizeof(float), g1_start - pos, fp);
        pos = g1_start + g1_count;
    }
    if (skip2) {
        nread += fread(buf + pos, sizeof(float), g2_start - pos, fp);
        pos = g2_start + g2_count;
    }
    nread += fread(buf + pos, sizeof(float), count - pos, fp);
    bool exact = nread == floats && fgetc(fp) == EOF;
    fclose(fp);
    assert(exact && "weights file does not match the policy shape");
    cudaMemcpy(dst.data, buf, count * sizeof(float), cudaMemcpyHostToDevice);
    free(buf);
    if (USE_BF16) {
        int n = numel(params.shape);
        cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(params.data, dst.data, n);
    }
}

// The conditional aim-delta block a plain save lacks, or an empty view.
static Prec policy_cond_gap(Policy* pol) {
    return decoder_plain_gap(pol->weights.decoder);
}

// The custom decoder parameters (e.g. env action parts) a plain save lacks.
static Prec policy_plain_gap(Policy* pol) {
    Decoder* decoder = &pol->arch.decoder;
    if (!decoder->plain_gap || decoder->plain_gap == decoder_plain_gap) {
        return Prec{};
    }
    return decoder->plain_gap(pol->weights.decoder);
}

// Load weights into policies[i] (full index; 0 = trainable, i>0 = frozen).
void pufferl_load_policy(PuffeRL* pufferl, int i, const char* path) {
    assert(i >= 0 && i < pufferl->num_policies);
    Policy* pol = &pufferl->policies[i];
    puf_load_weights_into(pol->master_weights, pol->param,
        policy_cond_gap(pol), policy_plain_gap(pol),
        pol->arch.network.hidden, OBS_SIZE,
        pufferl->default_stream, path);
    for (int buffer = 0; buffer < pufferl->vec->buffers; ++buffer) {
        Prec* state = &pol->buffer_states[buffer];
        cudaMemset(state->data, 0, numel(state->shape) * sizeof(precision_t));
    }
    if (i == 0 && pufferl->hypers.async) {
        puf_copy(&pufferl->actor_param, &pol->param, pufferl->default_stream);
    }
    cudaDeviceSynchronize();
}

// fp32 master weights: alias param buffer in float mode; separate fp32 copy in bf16.
// cast_now: copy param→master now (primary after init). Frozen policies load later.
static void master_weights_setup(Float* mw, Prec* param,
        bool cast_now, cudaStream_t stream) {
    long n = numel(param->shape);
    if (USE_BF16) {
        *mw = (Float){.shape = {n}};
        cudaMalloc((void**)&mw->data, n * sizeof(float));
        if (cast_now) {
            cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(mw->data, param->data, n);
        }
    } else {
        *mw = (Float){.data = (float*)param->data, .shape = {n}};
    }
}

// Builds a policy and registers its weights, and per-buffer rollout
// activations and recurrent state for rows agents, into activ_alloc.
static void policy_register(Policy* pol, ArchConfig config, Allocator* activ_alloc,
        int num_buffers, int rows) {
    pol->arch = build_arch(config);
    pol->weights = weights_create(&pol->arch, &pol->params_alloc);
    pol->buf_acts = (Activations*)calloc(1, num_buffers * sizeof(Activations));
    pol->buffer_states = (Prec*)calloc(1, num_buffers * sizeof(Prec));
    for (int i = 0; i < num_buffers; i++) {
        pol->buf_acts[i] = arch_reg_rollout(&pol->arch, pol->weights, activ_alloc, rows);
        // Stateless policies leave this shared-API scratch state unused.
        pol->buffer_states[i] = {
            .shape = {std::max(config.num_layers, 1), rows, config.hidden_size}};
        alloc_register(activ_alloc, &pol->buffer_states[i]);
    }
}

// vec.hist_policy_layer_norm or vec.hist_policy_value_bins; configs saved
// before these options existed inherit the learner's.
static int hist_policy_opt(Dict* vec, const char* key) {
    return dict_find(vec, key) ? (int)dict_get(vec, key) : -1;
}

// Resolves the layer_norm and value head of frozen opponents and the teacher
// from the learner's. -1 inherits; value_min and value_max always follow the
// learner. Returns false for an unsupported option.
static bool hist_policy_head(bool layer_norm, ValueHead value_head,
        int layer_norm_opt, int value_bins_opt,
        bool* hist_layer_norm, ValueHead* hist_value_head) {
    if (layer_norm_opt < -1 || layer_norm_opt > 1 || value_bins_opt < -1
            || value_bins_opt == 1 || value_bins_opt > VALUE_MAX_BINS) {
        return false;
    }
    *hist_layer_norm = layer_norm_opt >= 0 ? layer_norm_opt != 0 : layer_norm;
    *hist_value_head = value_head;
    if (value_bins_opt >= 0) {
        hist_value_head->bins = value_bins_opt;
    }
    return hist_value_head->bins == 0 || hist_value_head->min < hist_value_head->max;
}

PuffeRL* create_pufferl(Ini* ini, TrainContext* ctx) {
    // Older paired PPO states predate the learner selector. Their saved config
    // remains authoritative; only the newly introduced options need defaults.
    Dict* train = puf_ini_section(ini, "train", 0);
    if (!dict_find(train, "learner")) {
        dict_set_str(train, "learner", "ppo");
    }
    if (!dict_find(train, "klpo_returns")) {
        dict_set_str(train, "klpo_returns", "whole_match");
    }
    if (!dict_find(train, "klpo_collect_steps")) {
        dict_set(train, "klpo_collect_steps", 2048);
    }
    if (!dict_find(train, "klpo_beta")) {
        dict_set(train, "klpo_beta", 0.1);
    }
    if (!dict_find(train, "teacher")) {
        dict_set_str(train, "teacher", "None");
        dict_set(train, "teacher_weight", 0);
        dict_set(train, "teacher_steps", 0);
    }
    if (!dict_find(train, "norm_adv")) {
        dict_set(train, "norm_adv", 0);
    }
    const char* learner = dict_get_str(train, "learner");
    const char* returns = dict_get_str(train, "klpo_returns");
    if (strcmp(learner, "ppo") != 0 && strcmp(learner, "klpo") != 0) {
        fprintf(stderr, "train.learner must be ppo or klpo\n");
        exit(1);
    }
    Hypers hypers = {
        .klpo = strcmp(learner, "klpo") == 0,
        .klpo_beta = puf_ini_get(ini, "train", "klpo_beta"),
        .klpo_collect_steps = puf_ini_get(ini, "train", "klpo_collect_steps"),
        .klpo_whole_match = strcmp(returns, "whole_match") == 0,
        .horizon = puf_ini_get(ini, "train", "horizon"),
        .total_agents = puf_ini_get(ini, "vec", "total_agents"),
        .num_buffers = puf_ini_get(ini, "vec", "num_buffers"),
        .hidden_size = puf_ini_get(ini, "policy", "hidden_size"),
        .num_layers = puf_ini_get(ini, "policy", "num_layers"),
        .layer_norm = puf_ini_get(ini, "policy", "layer_norm") != 0,
        .value_head = {
            .bins = (int)puf_ini_get(ini, "policy", "value_bins"),
            .min = (float)puf_ini_get(ini, "policy", "value_min"),
            .max = (float)puf_ini_get(ini, "policy", "value_max"),
        },
        .lr = puf_ini_get(ini, "train", "learning_rate"),
        .min_lr_ratio = puf_ini_get(ini, "train", "min_lr_ratio"),
        .anneal_lr = puf_ini_get(ini, "train", "anneal_lr") != 0,
        .lr_cooldown = puf_ini_get(ini, "train", "lr_cooldown"),
        .muon = {
            .momentum = puf_ini_get(ini, "train", "momentum"),
            .anvil = puf_ini_get(ini, "train", "anvil") != 0,
            .norm_control = puf_ini_get(ini, "train", "norm_control") != 0,
            .norm_floor = (float)puf_ini_get(ini, "train", "norm_floor"),
            .weight_decay = (float)puf_ini_get(ini, "train", "weight_decay"),
            .snoo_interval = (int)puf_ini_get(ini, "train", "snoo_interval"),
            .snoo_lr = (float)puf_ini_get(ini, "train", "snoo_lr"),
            .snoo_momentum = (float)puf_ini_get(ini, "train", "snoo_momentum"),
            .tail_steps = (int)puf_ini_get(ini, "train", "tail_steps"),
            .soap = puf_ini_get(ini, "train", "soap") != 0,
        },
        .minibatch_size = puf_ini_get(ini, "train", "minibatch_size"),
        .replay_ratio = puf_ini_get(ini, "train", "replay_ratio"),
        .prioritized_replay = puf_ini_get(ini, "train", "prioritized_replay") != 0,
        .prio_alpha = puf_ini_get(ini, "train", "prio_alpha"),
        .prio_beta0 = puf_ini_get(ini, "train", "prio_beta0"),
        .total_timesteps = puf_ini_get(ini, "train", "total_timesteps"),
        .max_grad_norm = puf_ini_get(ini, "train", "max_grad_norm"),
        .clip_coef = puf_ini_get(ini, "train", "clip_coef"),
        .vf_clip_coef = puf_ini_get(ini, "train", "vf_clip_coef"),
        .vf_coef = puf_ini_get(ini, "train", "vf_coef"),
        .ent_coef = puf_ini_get(ini, "train", "ent_coef"),
        .min_ent_coef_ratio = puf_ini_get(ini, "train", "min_ent_coef_ratio"),
        .anneal_ent_coef = puf_ini_get(ini, "train", "anneal_ent_coef") != 0,
        .norm_adv = puf_ini_get(ini, "train", "norm_adv") != 0,
        .spo = puf_ini_get(ini, "train", "spo") != 0,
        .dealias_time = puf_ini_get(ini, "train", "dealias_time") != 0,
        .grpo = puf_ini_get(ini, "train", "grpo") != 0,
        .aim_on_combat = puf_ini_get(ini, "policy", "aim_on_combat") != 0,
        .teacher_weight = (float)puf_ini_get(ini, "train", "teacher_weight"),
        .teacher_steps = (long)puf_ini_get(ini, "train", "teacher_steps"),
        .gamma = puf_ini_get(ini, "train", "gamma"),
        .gamma_end = puf_ini_get(ini, "train", "gamma_end"),
        .gamma_episodes = (long)puf_ini_get(ini, "train", "gamma_episodes"),
        .reward_scale = puf_ini_get(ini, "train", "reward_scale"),
        .reward_clip = puf_ini_get(ini, "train", "reward_clip"),
        .gae_lambda = puf_ini_get(ini, "train", "gae_lambda"),
        .vtrace = puf_ini_get(ini, "train", "vtrace") != 0,
        .vtrace_rho_clip = puf_ini_get(ini, "train", "vtrace_rho_clip"),
        .vtrace_c_clip = puf_ini_get(ini, "train", "vtrace_c_clip"),
        .async = puf_ini_get(ini, "base", "async") != 0,
        .reset_every_horizon = puf_ini_get(ini, "base", "reset_every_horizon") != 0,
        .cudagraphs = puf_ini_get(ini, "base", "cudagraphs") >= 0,
        .profile = puf_ini_get(ini, "base", "profile") != 0,
        .rank = ctx->rank,
        .world_size = ctx->world_size,
        .gpu_id = ctx->gpu_id,
        .num_threads = puf_ini_get(ini, "vec", "num_threads"),
        .seed = puf_ini_get(ini, "base", "seed"),
    };
    if (!isfinite(hypers.reward_scale) || hypers.reward_scale <= 0
            || !isfinite(hypers.reward_clip) || hypers.reward_clip < 0
            || !isfinite(hypers.prio_alpha) || hypers.prio_alpha < 0
            || !isfinite(hypers.prio_beta0) || hypers.prio_beta0 < 0 || hypers.prio_beta0 > 1
            || hypers.gamma_episodes < 0
            || (hypers.gamma_episodes > 0 && (!(hypers.gamma >= 0 && hypers.gamma < 1)
                || !(hypers.gamma_end >= 0 && hypers.gamma_end < 1)))) {
        fprintf(stderr, "invalid reward scale or clipping, replay priority or discount schedule\n");
        exit(1);
    }
    ValueHead value_head = hypers.value_head;
    if ((hypers.layer_norm && hypers.num_layers == 0)
            || (value_head.bins != 0 && (hypers.klpo || value_head.bins < 2
                || value_head.bins > VALUE_MAX_BINS || !(value_head.min < value_head.max)))) {
        fprintf(stderr, "layer_norm requires recurrent layers; value_bins must be 0 or 2..%d "
            "with value_min < value_max, and PPO\n", VALUE_MAX_BINS);
        exit(1);
    }
    if (hypers.klpo) {
#ifndef PUF_CONDITIONAL_GROUPS
        fprintf(stderr, "KLPO currently requires conditional discrete controls\n");
        exit(1);
#endif
        if (PUF_BACKEND == PUF_GPU || !hypers.prioritized_replay || hypers.reset_every_horizon || ctx->world_size != 1
                || hypers.klpo_collect_steps < 1 || hypers.klpo_collect_steps >= hypers.horizon
                || hypers.replay_ratio <= 0 || !isfinite(hypers.klpo_beta) || hypers.klpo_beta <= 0
                || (strcmp(returns, "whole_match") && strcmp(returns, "discounted"))) {
            fprintf(stderr, "KLPO requires a CPU environment, collection target below horizon capacity, "
                "prioritized replay, recurrent carry, one GPU, "
                "positive replay_ratio/beta, and whole_match or discounted returns\n");
            exit(1);
        }
    }
    Dict vec_kwargs = {0};
    dict_copy(&vec_kwargs, puf_ini_section(ini, "vec", 0));
    Dict* env_kwargs = puf_ini_section(ini, "env", 0);
    ncclUniqueId* nccl_id = ctx->nccl_id;

    PuffeRL* pufferl = (PuffeRL*)calloc(1, sizeof(PuffeRL));
    pufferl->hypers = hypers;
    snprintf(pufferl->env_name, sizeof(pufferl->env_name), "%s", PUFFER_ENV_NAME);

    cudaSetDevice(hypers.gpu_id);
    cublas_init_handle();

    if (hypers.world_size > 1) {
        ncclCommInitRank(&pufferl->nccl_comm, hypers.world_size, *nccl_id, hypers.rank);
        printf("Rank %d/%d: NCCL initialized\n", hypers.rank, hypers.world_size);
    }

    pufferl->seed = (ulong)hypers.seed + hypers.rank;

    // GPU tensors allocated into pufferl->env; vec aliases them.
    int total_agents = dict_get(&vec_kwargs, "total_agents");
    int num_buffers = dict_get(&vec_kwargs, "num_buffers");
    VecEnv* vec = (VecEnv*)calloc(1, sizeof(VecEnv));
    vec->total_agents = total_agents;
    vec->buffers = num_buffers;
    vec->agents_per_buf = total_agents / num_buffers;
    // Total policies including trainable policies[0]. Default 1 = train only.
    int num_policies = dict_get(&vec_kwargs, "num_policies");
    if (num_policies < 1) {
        num_policies = 1;
    }
    // GPU envs have no per-env tags / frozen layout — selfplay and match stay CPU-only.
    assert(!(PUF_BACKEND == PUF_GPU
            && (num_policies > 1 || puf_ini_get(ini, "selfplay", "enabled")))
        && "GPU env backend does not support selfplay or multi-policy (match)");

    // Discrete action layout. Continuous dims are size 1. Mask width is act_n.
    int num_action_heads = NUM_ATNS;
    int act_sizes[] = ACT_SIZES;
    int act_n = 0;
    int n_cont = 0;
    int n_disc = 0;
    for (int i = 0; i < num_action_heads; i++) {
        if (act_sizes[i] == 1) {
            n_cont++;
        } else {
            n_disc++;
        }
        act_n += act_sizes[i];
    }
#ifdef PUF_CONDITIONAL_GROUPS
    if (hypers.aim_on_combat) {
        assert(!hypers.klpo && "policy.aim_on_combat is not supported with klpo");
    }
    act_n = ConditionalWidth(hypers.aim_on_combat);
#endif
    assert(!(n_cont > 0 && n_disc > 0)
        && "mixed continuous/discrete action spaces not supported");
    bool is_continuous = n_cont > 0;
    pufferl->is_continuous = is_continuous;
    vec->num_policies = num_policies;
    vec->policy_layout = (int*)calloc(1, (vec->num_policies + 1) * sizeof(int));
    vec->mask_size = act_n;

    // Device env IO (EnvBuf).
    pufferl->env = {
        .obs =         {.shape = {total_agents, OBS_SIZE}},
        .actions =     {.shape = {total_agents, NUM_ATNS}},
        .rewards =     {.shape = {total_agents}},
        .terminals =   {.shape = {total_agents}},
        .action_mask = {.shape = {total_agents, act_n}},
        .expert_weights = {.shape = {total_agents}},
        .expert_actions = {.shape = {total_agents, NUM_ATNS}},
        .group_ids = {.shape = {total_agents}},
    };
    EnvBuf* env = &pufferl->env;
    size_t mask_bytes = total_agents * act_n * sizeof(unsigned char);
    cudaMalloc((void**)&env->obs.data, total_agents * OBS_SIZE * sizeof(obs_t));
    cudaMalloc((void**)&env->actions.data, total_agents * NUM_ATNS * sizeof(float));
    cudaMalloc((void**)&env->rewards.data, total_agents * sizeof(float));
    cudaMalloc((void**)&env->terminals.data, total_agents * sizeof(float));
    cudaMalloc((void**)&env->action_mask.data, mask_bytes);
    cudaMemset(env->obs.data, 0, total_agents * OBS_SIZE * sizeof(obs_t));
    cudaMemset(env->actions.data, 0, total_agents * NUM_ATNS * sizeof(float));
    cudaMemset(env->rewards.data, 0, total_agents * sizeof(float));
    cudaMemset(env->terminals.data, 0, total_agents * sizeof(float));
    cudaMemset(env->action_mask.data, 1, mask_bytes);
    // GPU envs write no expert rows; all-ones bytes leave every row free.
    cudaMalloc((void**)&env->expert_weights.data, total_agents * sizeof(float));
    cudaMalloc((void**)&env->expert_actions.data, total_agents * NUM_ATNS * sizeof(float));
    cudaMalloc((void**)&env->group_ids.data, total_agents * sizeof(float));
    cudaMemset(env->expert_weights.data, 0xff, total_agents * sizeof(float));
    cudaMemset(env->expert_actions.data, 0, total_agents * NUM_ATNS * sizeof(float));
    cudaMemset(env->group_ids.data, 0, total_agents * sizeof(float));

    env_setup(pufferl, vec, &vec_kwargs, env_kwargs);
    pufferl->vec = vec;

    cudaMalloc((void**)&pufferl->profile.stamps,
        2 * NUM_TE * sizeof(unsigned long long));
    if (PUF_BACKEND == PUF_GPU) {
        int H = hypers.horizon;
        pufferl->profile.rollout_ev = (cudaEvent_t*)calloc(
            1, EV_T * H * sizeof(cudaEvent_t));
        for (int i = 0; i < EV_T * H; i++) {
            assert(cudaEventCreate(&pufferl->profile.rollout_ev[i]) == cudaSuccess);
        }
    }
    nvmlInit();
    nvmlDeviceGetHandleByIndex(hypers.gpu_id, &pufferl->nvml_device);

    int input_size = OBS_SIZE;
    int hidden_size = hypers.hidden_size;
    int num_layers = hypers.num_layers;
    int decoder_output_size = is_continuous ? num_action_heads : act_n;
    int minibatch_segments = hypers.minibatch_size / hypers.horizon;
    int B_TT = minibatch_segments * hypers.horizon;
    int horizon = hypers.horizon;
    int agents_per_buf = total_agents / num_buffers;

    // Dedicated learner stream (always non-default; nonblocking when async).
    if (hypers.async) {
        assert(cudaStreamCreateWithFlags(
            &pufferl->train_stream, cudaStreamNonBlocking) == cudaSuccess);
    } else {
        assert(cudaStreamCreate(&pufferl->train_stream) == cudaSuccess);
    }
    cublas_init_stream(pufferl->train_stream);

    Allocator* acts = &pufferl->activ_alloc;
    Allocator* grads = &pufferl->grads_alloc;

    // All policies: policies[0] trainable, rest historical/frozen (rollout-only).
    int hist_hidden = dict_get(&vec_kwargs, "hist_policy_hidden_size");
    int hist_layers = dict_get(&vec_kwargs, "hist_policy_num_layers");
    bool hist_layer_norm;
    ValueHead hist_value_head;
    if (!hist_policy_head(hypers.layer_norm, hypers.value_head,
            hist_policy_opt(&vec_kwargs, "hist_policy_layer_norm"),
            hist_policy_opt(&vec_kwargs, "hist_policy_value_bins"),
            &hist_layer_norm, &hist_value_head)) {
        fprintf(stderr, "vec.hist_policy_layer_norm must be -1, 0 or 1; "
            "vec.hist_policy_value_bins must be -1, 0 or 2..%d with value_min < value_max\n",
            VALUE_MAX_BINS);
        exit(1);
    }
    pufferl->num_policies = vec->num_policies;
    assert(!(pufferl->num_policies > 1 && (hist_hidden <= 0 || hist_layers <= 0))
        && "num_policies > 1 requires hist_policy_hidden_size and hist_policy_num_layers > 0");
    pufferl->policies = (Policy*)calloc(1, pufferl->num_policies * sizeof(Policy));

    // The last vec.guest_policies opponents take the vec.guest_policy shape,
    // where -1 inherits the learner's option. Slot 1 always plays the learner's
    // newest save, so at least one opponent keeps the learner's shape.
    int guest_policies = std::max(hist_policy_opt(&vec_kwargs, "guest_policies"), 0);
    int guest_hidden = hist_policy_opt(&vec_kwargs, "guest_policy_hidden_size");
    bool guest_layer_norm;
    ValueHead guest_value_head;
    if (!hist_policy_head(hypers.layer_norm, hypers.value_head,
            hist_policy_opt(&vec_kwargs, "guest_policy_layer_norm"),
            hist_policy_opt(&vec_kwargs, "guest_policy_value_bins"),
            &guest_layer_norm, &guest_value_head)
            || (guest_policies > 0 && guest_policies > pufferl->num_policies - 2)) {
        fprintf(stderr, "vec.guest_policies must leave an opponent of the learner's shape; "
            "vec.guest_policy_layer_norm and vec.guest_policy_value_bins take the "
            "vec.hist_policy values\n");
        exit(1);
    }

    int cond_cols = 0;
#ifdef PUF_CONDITIONAL_GROUPS
    if (hypers.aim_on_combat) {
        cond_cols = ConditionalAimDeltaWidth();
    }
#endif
    ArchConfig arch_config = {
        .input_size = input_size, .output_size = decoder_output_size,
        .value_cols = value_cols(hypers.value_head), .horizon = hypers.horizon,
        .continuous = is_continuous, .layer_norm = hypers.layer_norm,
        .cond_cols = cond_cols,
    };
    for (int b = 0; b < pufferl->num_policies; b++) {
        Policy* pol = &pufferl->policies[b];
        pol->frozen = (b > 0);
        ArchConfig config = arch_config;
        config.hidden_size = pol->frozen ? hist_hidden : hidden_size;
        config.num_layers = pol->frozen ? hist_layers : num_layers;
        pol->value_head = hypers.value_head;
        if (pol->frozen) {
            bool guest = b >= pufferl->num_policies - guest_policies;
            if (guest && guest_hidden > 0) config.hidden_size = guest_hidden;
            config.layer_norm = guest ? guest_layer_norm : hist_layer_norm;
            pol->value_head = guest ? guest_value_head : hist_value_head;
            config.value_cols = value_cols(pol->value_head);
        }
        int slice = vec->policy_layout[b + 1] - vec->policy_layout[b];
        assert(slice > 0 && "policy has no agents");
        policy_register(pol, config, pol->frozen ? &pol->activ_alloc : acts,
            num_buffers, slice);
    }

    // The teacher shares the frozen opponents' shape, or the learner's without them.
    const char* teacher_path = puf_ini_get_str(ini, "train", "teacher");
    pufferl->teaching = strcmp(teacher_path, "None") != 0;
    if (pufferl->teaching) {
        if (is_continuous || hypers.klpo || !(hypers.teacher_weight > 0)
                || hypers.teacher_steps < 0) {
            fprintf(stderr, "train.teacher requires discrete PPO, a positive teacher_weight "
                "and nonnegative teacher_steps\n");
            exit(1);
        }
        Policy* teacher = &pufferl->teacher;
        teacher->frozen = true;
        ArchConfig config = arch_config;
        config.hidden_size = hist_hidden > 0 ? hist_hidden : hidden_size;
        config.num_layers = hist_hidden > 0 ? hist_layers : num_layers;
        config.layer_norm = hist_layer_norm;
        config.value_cols = value_cols(hist_value_head);
        teacher->value_head = hist_value_head;
        if (config.layer_norm && config.num_layers == 0) {
            fprintf(stderr, "vec.hist_policy_layer_norm requires recurrent teacher layers\n");
            exit(1);
        }
        int rows = vec->policy_layout[1];
        policy_register(teacher, config, &teacher->activ_alloc, num_buffers, rows);
        pufferl->teacher_scratch = {.shape = {2, rows}};
        alloc_register(&teacher->activ_alloc, &pufferl->teacher_scratch);
    }

    // Train-only extras on policies[0] (trainable).
    Policy* primary = &pufferl->policies[0];
    if (hypers.async) {
        pufferl->actor_weights = weights_create(
            &primary->arch, &pufferl->weight_alloc);
    }
    pufferl->train_activs = arch_reg_train(
        &primary->arch, primary->weights, acts, grads, B_TT);

    // Async is Cleanba 2-slot only (lag 1). Sync uses a single slot.
    int async_slots = hypers.async ? 2 : 1;
    pufferl->async_num_slots = async_slots;
    int rollout_horizon = async_slots * horizon;
    int learner_agents = vec->policy_layout[1] * num_buffers;
    int state_layers = std::max(num_layers, 1);
    if (learner_agents % minibatch_segments != 0) {
        fprintf(stderr, "learner rows must be divisible by minibatch rows\n");
        exit(1);
    }
    register_rollout_buffers(&pufferl->rollouts, acts, rollout_horizon, total_agents,
        input_size, num_action_heads, act_n, hypers.klpo, pufferl->teaching, hypers.grpo);
    // Carry path: per-slot initial RNN states. reset_every_horizon zeros train_state.
    if (!hypers.reset_every_horizon) {
        pufferl->rollouts.initial_states = {
            .shape = {async_slots, state_layers, learner_agents, hidden_size}};
        alloc_register(acts, &pufferl->rollouts.initial_states);
    }
    register_train_buffers(pufferl->train_buf, acts, minibatch_segments, horizon);
    register_rollout_buffers(&pufferl->train_rollouts, acts, learner_agents, horizon,
        input_size, num_action_heads, act_n, hypers.klpo, pufferl->teaching, hypers.grpo);
    register_ppo_buffers(pufferl->ppo_bufs, acts, minibatch_segments,
        hypers.horizon, decoder_output_size, value_cols(hypers.value_head), is_continuous);
    pufferl->train_state = {.shape = {state_layers, learner_agents, hidden_size}};
    alloc_register(acts, &pufferl->train_state);
    if (hypers.prioritized_replay) {
        RegisterReplay(&pufferl->replay, acts, learner_agents, minibatch_segments,
            horizon, input_size, num_action_heads, act_n, state_layers, hidden_size, hypers.klpo,
            pufferl->teaching, hypers.grpo);
    }

    cudaMalloc((void**)&pufferl->rng_offset, (num_buffers + 1) * sizeof(long));
    cudaMemset(pufferl->rng_offset, 0, (num_buffers + 1) * sizeof(long));
    cudaMalloc((void**)&pufferl->act_sizes, num_action_heads * sizeof(int));
    cudaMalloc((void**)&pufferl->losses, NUM_LOSSES * sizeof(float));
    cudaMalloc((void**)&pufferl->current_gamma, sizeof(float));
    if (hypers.grpo) {
        cudaMalloc((void**)&pufferl->grpo_ht, GRPO_HT_SIZE * sizeof(GrpoSlot));
    }
    if (hypers.klpo) {
        cudaMalloc((void**)&pufferl->klpo_counts, 2 * sizeof(float));
        cudaMalloc((void**)&pufferl->klpo_device_ends, total_agents * sizeof(int));
        for (int slot = 0; slot < async_slots; ++slot) {
            cudaHostAlloc((void**)&pufferl->klpo_ends[slot], total_agents * sizeof(int), cudaHostAllocPortable);
        }
    }

    muon_init(&pufferl->muon, &primary->params_alloc, hypers.muon, acts);

    // Allocate all policy param/activ pools, then train grads + shared acts.
    for (int b = 0; b < pufferl->num_policies; b++) {
        Policy* pol = &pufferl->policies[b];
        alloc_create(&pol->params_alloc);
        if (pol->frozen) {
            alloc_create(&pol->activ_alloc);
        }
        pol->param = {
            .data = (precision_t*)pol->params_alloc.mem,
            .shape = {pol->params_alloc.total_bytes / (long)sizeof(precision_t)},
        };
    }
    if (pufferl->teaching) {
        Policy* teacher = &pufferl->teacher;
        alloc_create(&teacher->params_alloc);
        alloc_create(&teacher->activ_alloc);
        teacher->param = {
            .data = (precision_t*)teacher->params_alloc.mem,
            .shape = {teacher->params_alloc.total_bytes / (long)sizeof(precision_t)},
        };
    }
    if (hypers.async) {
        alloc_create(&pufferl->weight_alloc);
    }
    alloc_create(grads);
    alloc_create(acts);

    pufferl->grad = {
        .data = (precision_t*)grads->mem,
        .shape = {grads->total_bytes / (long)sizeof(precision_t)},
    };
    if (hypers.async) {
        pufferl->actor_param = {
            .data = (precision_t*)pufferl->weight_alloc.mem,
            .shape = {pufferl->weight_alloc.total_bytes / (long)sizeof(precision_t)},
        };
    }

    ulong init_seed = hypers.seed;
    weights_init(&primary->arch,
        primary->weights, &init_seed, pufferl->default_stream);
    // Primary: cast param→master now. Frozen: load later via pufferl_load_policy.
    for (int b = 0; b < pufferl->num_policies; b++) {
        Policy* pol = &pufferl->policies[b];
        master_weights_setup(&pol->master_weights, &pol->param,
            !pol->frozen, pufferl->default_stream);
    }
    if (pufferl->teaching) {
        Policy* teacher = &pufferl->teacher;
        master_weights_setup(&teacher->master_weights, &teacher->param,
            false, pufferl->default_stream);
        puf_load_weights_into(teacher->master_weights, teacher->param,
            policy_cond_gap(teacher), policy_plain_gap(teacher),
            teacher->arch.network.hidden, OBS_SIZE,
            pufferl->default_stream, teacher_path);
        for (int i = 0; i < num_buffers; i++) {
            Prec* state = &teacher->buffer_states[i];
            cudaMemset(state->data, 0, numel(state->shape) * sizeof(precision_t));
        }
    }
    if (hypers.async) {
        puf_copy(&pufferl->actor_param, &primary->param, pufferl->default_stream);
        cudaStreamSynchronize(pufferl->default_stream);
    }

    // Per-buffer persistent RNG states
    pufferl->rng_states = (curandStatePhilox4_32_10_t**)calloc(
        1, num_buffers * sizeof(curandStatePhilox4_32_10_t*));
    for (int i = 0; i < num_buffers; i++) {
        cudaMalloc((void**)&pufferl->rng_states[i],
            agents_per_buf * sizeof(curandStatePhilox4_32_10_t));
        cudaMemset(pufferl->rng_states[i], 0,
            agents_per_buf * sizeof(curandStatePhilox4_32_10_t));
        rng_init<<<grid_size(agents_per_buf), BLOCK_SIZE>>>(
            pufferl->rng_states[i], pufferl->seed + i, agents_per_buf);
    }

    // Post-create initialization
    cudaMemcpy(pufferl->act_sizes, act_sizes,
        num_action_heads*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(pufferl->losses, 0, NUM_LOSSES * sizeof(float));
    muon_reset(&pufferl->muon, hypers.lr);

#ifdef PUFFER_NETHACK
    nethack_policy_init(ini);
#endif

    // CPU: per-step net graphs. GPU: full-horizon. Both captured on first use.
    if (hypers.cudagraphs && PUF_BACKEND != PUF_GPU) {
        int rollout_graph_slots = pufferl->async_num_slots;
        pufferl->rollout_graphs = (cudaGraphExec_t*)calloc(1,
            rollout_graph_slots*horizon*num_buffers*sizeof(cudaGraphExec_t));
    }
    pufferl->streams = (cudaStream_t*)calloc(1, num_buffers * sizeof(cudaStream_t));
    int prio = 0;
    if (hypers.async && PUF_BACKEND == PUF_CPU) {
        cudaDeviceGetStreamPriorityRange(NULL, &prio);
    }
    unsigned flags = hypers.async ? cudaStreamNonBlocking : cudaStreamDefault;
    for (int i = 0; i < num_buffers; i++) {
        assert(cudaStreamCreateWithPriority(
            &pufferl->streams[i], flags, prio) == cudaSuccess);
    }
    // CPU rollout workers register their streams in vec_thread_main.
    if (PUF_BACKEND == PUF_GPU) {
        cublas_init_stream(pufferl->streams[0]);
    }

    env_start(pufferl);

    if (hypers.profile) {
        cudaDeviceSynchronize();
        cudaProfilerStart();
    }

    double now = wall_clock();
    pufferl->start_time = now;
    pufferl->last_log_time = now;
    pufferl->last_log_step = 0;

    dict_clear(&vec_kwargs);
    return pufferl;
}

// OS reclaims memory/CUDA context on exit. This is the intended design.
// All memory is allocated up front and static across training.
// Skip cudaDeviceSynchronize/ncclCommDestroy: captured NCCL graphs deadlock DP.
void close_pufferl(PuffeRL* p) {
    if (p->hypers.profile) {
        cudaProfilerStop();
    }
    nvmlShutdown();
    env_close(p->vec);
}

// Dashboard
static int puf_dashboard_tty = 0;
static int puf_dashboard_last_rows = 0;
static int puf_dashboard_last_cols = 0;
static int puf_dashboard_frame = 0;

#define PUF_DASH_W 80
#define PUF_DASH_BASE_ROWS 12
#define PUF_DASH_MAX_USER_ROWS 15

// Colors no-op when not a TTY.
#define PUF_A  (puf_dashboard_tty ? "\033[96m" : "")
#define PUF_W  (puf_dashboard_tty ? "\033[97m" : "")
#define PUF_G  (puf_dashboard_tty ? "\033[90m" : "")
#define PUF_R  (puf_dashboard_tty ? "\033[0m" : "")

static void dash_eol(void) {
    if (puf_dashboard_tty) {
        printf("\033[K");
    }
    putchar('\n');
}

static void dash_end(void) {
    if (puf_dashboard_tty) {
        printf("\033[J\033[?2026l");
    }
    fflush(stdout);
}

// Right-align into w cols (truncate if long). Gray unit letters
static void dash_cell(const char* s, int w) {
    int n = (int)strlen(s);
    if (n > w) {
        n = w;
    }
    int numeric = 0;
    for (int i = 0; i < n; i++) {
        numeric |= (s[i] >= '0' && s[i] <= '9');
    }
    printf("%s%*s", PUF_W, w - n, "");
    for (int i = 0; i < n; i++) {
        int unit = numeric && strchr("%KMBTGdhms", s[i]);
        printf("%s%c", unit ? PUF_G : PUF_W, s[i]);
    }
    printf("%s", PUF_R);
}

static void dash_rule(const char* left, const char* right) {
    printf("%s%s", PUF_W, left);
    for (int i = 0; i < PUF_DASH_W - 2; i++) printf("─");
    printf("%s%s", right, PUF_R);
    dash_eol();
}

static void dash_blank(void) {
    printf("%s│%*s│%s", PUF_W, PUF_DASH_W - 2, "", PUF_R);
    dash_eol();
}

static void dash_abbrev(char* out, size_t n, double val) {
    const char* suf[] = {"", "K", "M", "B", "T"};
    int i = 0;
    while (val >= 1000.0 && i < 4) {
        val /= 1000.0;
        i++;
    }
    snprintf(out, n, "%.1f%s", val, suf[i]);
}

// <1s = ms; sub-hour keeps ms; longer → d/h/m/s.
static void dash_duration(char* out, size_t n, double sec) {
    if (sec < 0) {
        sec = 0;
    }
    long ms = (long)(sec * 1000.0 + 0.5);
    if (ms < 1000) {
        snprintf(out, n, "%ldms", ms);
    } else if (ms < 60000) {
        snprintf(out, n, "%lds %03ldms", ms / 1000, ms % 1000);
    } else if (ms < 3600000) {
        snprintf(out, n, "%ldm %02lds %03ldms",
            ms / 60000, (ms / 1000) % 60, ms % 1000);
    } else {
        long s = ms / 1000;
        snprintf(out, n, "%ldd %ldh %ldm %lds",
            s / 86400, (s / 3600) % 24, (s / 60) % 60, s % 60);
    }
}

// Missing keys keep last train values when merged into last_log.
static double dash_num(Dict* log, const char* key, double fallback) {
    DictItem* it = dict_find(log, key);
    return it ? it->value : fallback;
}

void puf_dashboard_print(Ini* ini, PuffeRL* p, Dict* log, int epoch) {
    puf_dashboard_tty = isatty(STDOUT_FILENO);
    int term_rows = 1000, term_cols = PUF_DASH_W;
    if (puf_dashboard_tty) {
        struct winsize ws;
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) {
            if (ws.ws_row > 0) term_rows = ws.ws_row;
            if (ws.ws_col > 0) term_cols = ws.ws_col;
        }
    }

    const char* env_name = puf_ini_get_str(ini, "base", "env_name");
    double steps = dash_num(log, "agent_steps",
        (double)p->global_step * p->hypers.world_size);
    double sps = dash_num(log, "SPS", 0);
    long configured = puf_ini_get(ini, "train", "total_timesteps");
    long local_batch = (long)p->hypers.total_agents * p->hypers.horizon;
    long local_steps = configured / p->hypers.world_size;
    double target = (double)((local_steps / local_batch) * local_batch * p->hypers.world_size);
    double remain_sec = sps > 0 && target > steps ? (target - steps) / sps : 0;
    double rollout = dash_num(log, "perf/rollout", 0);
    double train_time = dash_num(log, "perf/train", 0);
    double perf_total = rollout + train_time;

    char params[32], steps_s[32], sps_s[32], uptime[64], remaining[64], epoch_s[32];
    dash_abbrev(params, sizeof(params), (double)numel(p->policies[0].master_weights.shape));
    dash_abbrev(steps_s, sizeof(steps_s), steps);
    dash_abbrev(sps_s, sizeof(sps_s), sps);
    double up = dash_num(log, "uptime", wall_clock() - p->start_time);
    dash_duration(uptime, sizeof(uptime), up);
    dash_duration(remaining, sizeof(remaining), remain_sec);
    snprintf(epoch_s, sizeof(epoch_s), "%d", epoch);

    if (puf_dashboard_tty) {
        printf("\033[?2026h");
        if (term_rows != puf_dashboard_last_rows || term_cols != puf_dashboard_last_cols) {
            printf("\033[H\033[J");
        } else {
            printf("\033[H");
        }
        puf_dashboard_last_rows = term_rows;
        puf_dashboard_last_cols = term_cols;
    }
    // Tiny terminal: one-line compact summary.
    if (puf_dashboard_tty && (term_cols < PUF_DASH_W || term_rows <= PUF_DASH_BASE_ROWS)) {
        char compact[512];
        snprintf(compact, sizeof(compact),
            "PufferLib 5.0  env=%s  steps=%s  SPS=%s  score=%.3f  epoch=%s  to_go=%s",
            env_name, steps_s, sps_s, dash_num(log, "env/score", 0), epoch_s, remaining);
        printf("%.*s", term_cols > 1 ? term_cols - 1 : term_cols, compact);
        if (term_rows > 1) {
            dash_eol();
        } else if (puf_dashboard_tty) {
            printf("\033[K");
        }
        dash_end();
        return;
    }

    char gpu[16], vram[32], ram[16];
    DictItem* utilization = dict_find(log, "util/gpu_percent");
    if (utilization) {
        snprintf(gpu, sizeof(gpu), "%3.0f%%", utilization->value);
    } else {
        snprintf(gpu, sizeof(gpu), "n/a");
    }
    snprintf(vram, sizeof(vram), "%.1f/%.0fG",
        dict_get(log, "util/vram_used_gb"),
        dict_get(log, "util/vram_total_gb"));
    snprintf(ram, sizeof(ram), "%.1fG", dict_get(log, "util/cpu_mem_gb"));

    int fish_span = 18;
    int fish_pos = (fish_span - 3) - (puf_dashboard_frame++ % (fish_span - 2));

    dash_rule("╭", "╮");
    printf("%s│%s %sPufferLib %s5.0%s%*s%s🐡%s%*s%sGPU%s:%s ",
        PUF_W, PUF_R, PUF_A, PUF_W, PUF_R, fish_pos, "", PUF_A, PUF_R,
        fish_span - 2 - fish_pos, "", PUF_A, PUF_G, PUF_R);
    dash_cell(gpu, 4);
    printf("   %sVRAM%s:%s", PUF_A, PUF_G, PUF_R);
    dash_cell(vram, 10);
    printf("    %sRAM%s:%s", PUF_A, PUF_G, PUF_R);
    dash_cell(ram, 6);
    printf("     %s│%s", PUF_W, PUF_R);
    dash_eol();
    dash_blank();

    // Stats | Perf | Losses — fixed widths sum to 80 with borders/spacing.
    struct {
        const char* a;
        const char* av;
        const char* b;
        const char* perf_key;  // null → use perf_sec
        double perf_sec;
        const char* c;
        const char* loss_key;
    } rows[] = {
        {"Env", env_name, "Evaluate", NULL, rollout, "Losses", "loss/total"},
        {"Params", params, "  Model", "perf/eval_model", 0, "policy", "loss/policy"},
        {"Steps", steps_s, "  Env", "perf/eval_env", 0, "value", "loss/value"},
        {"SPS", sps_s, "  Copy", "perf/eval_copy", 0, "entropy", "loss/entropy"},
        {"Epoch", epoch_s, "Train", NULL, train_time, "old_kl", "loss/old_kl"},
        {"Uptime", uptime, "  Model", "perf/train_model", 0, "kl", "loss/kl"},
        {"To go", remaining, "  Misc", "perf/train_misc", 0, "clipfrac", "loss/clipfrac"},
    };
    for (int i = 0; i < (int)(sizeof(rows) / sizeof(rows[0])); i++) {
        char bt[64], bp[16], cv[32];
        DictItem* timing = rows[i].perf_key ? dict_find(log, rows[i].perf_key) : NULL;
        if (!rows[i].perf_key || timing) {
            double sec = timing ? timing->value : rows[i].perf_sec;
            dash_duration(bt, sizeof(bt), sec);
            snprintf(bp, sizeof(bp), "%d%%",
                perf_total > 0 ? (int)(100.0 * sec / perf_total) : 0);
        } else {
            snprintf(bt, sizeof(bt), "off");
            bp[0] = 0;
        }
        DictItem* lit = dict_find(log, rows[i].loss_key);
        if (lit) {
            snprintf(cv, sizeof(cv), "%.3f", lit->value);
        } else {
            cv[0] = 0;
        }
        printf("%s│%s %s%-9.9s%s ", PUF_W, PUF_R, PUF_A, rows[i].a, PUF_R);
        dash_cell(rows[i].av, 13);
        printf("    %s%-12.12s%s ", PUF_A, rows[i].b, PUF_R);
        dash_cell(bt, 6);
        putchar(' ');
        dash_cell(bp, 4);
        printf("    %s%-10.10s%s ", PUF_A, rows[i].c, PUF_R);
        dash_cell(cv, 7);
        printf("    %s│%s", PUF_W, PUF_R);
        dash_eol();
    }
    dash_blank();

    int user_rows = PUF_DASH_MAX_USER_ROWS;
    if (puf_dashboard_tty) {
        user_rows = term_rows - PUF_DASH_BASE_ROWS - 1;
        if (user_rows < 0) user_rows = 0;
        if (user_rows > PUF_DASH_MAX_USER_ROWS) user_rows = PUF_DASH_MAX_USER_ROWS;
    }

    char pending_key[128];
    double pending_val = 0;
    int pending = 0, n = 0, max_items = 2 * user_rows;
    for (int i = 0; i < log->size && n < max_items; i++) {
        const char* key = log->items[i].key;
        if (strncmp(key, "env/", 4) != 0 || strcmp(key, "env/n") == 0) continue;
        const char* sk = key + 4;
        if (!pending) {
            snprintf(pending_key, sizeof(pending_key), "%s", sk);
            pending_val = log->items[i].value;
            pending = 1;
        } else {
            char ls[32], rs[32];
            snprintf(ls, sizeof(ls), "%.3f", pending_val);
            snprintf(rs, sizeof(rs), "%.3f", log->items[i].value);
            printf("%s│%s %s%-25.25s%s %s%9.9s%s   %s%-25.25s%s %s%9.9s%s    %s│%s",
                PUF_W, PUF_R, PUF_A, pending_key, PUF_R, PUF_W, ls, PUF_R,
                PUF_A, sk, PUF_R, PUF_W, rs, PUF_R, PUF_W, PUF_R);
            dash_eol();
            pending = 0;
        }
        n++;
    }
    if (pending) {
        char ls[32];
        snprintf(ls, sizeof(ls), "%.3f", pending_val);
        printf("%s│%s %s%-25.25s%s %s%9.9s%s   %-25.25s %9.9s    %s│%s",
            PUF_W, PUF_R, PUF_A, pending_key,
            PUF_R, PUF_W, ls, PUF_R, "", "", PUF_W, PUF_R);
        dash_eol();
    }
    dash_rule("╰", "╯");
    dash_end();
}

void log_util(PuffeRL* p, Dict* out) {
    nvmlUtilization_t util;
    nvmlDeviceGetUtilizationRates(p->nvml_device, &util);
    dict_set(out, "util/gpu_percent", (double)util.gpu);

    size_t cuda_free;
    size_t cuda_total;
    cudaMemGetInfo(&cuda_free, &cuda_total);
    dict_set(out, "util/vram_used_gb",
        (double)(cuda_total - cuda_free) / (1024.0 * 1024.0 * 1024.0));
    dict_set(out, "util/vram_total_gb",
        (double)cuda_total / (1024.0 * 1024.0 * 1024.0));

    long rss_kb = 0;
    FILE* status = fopen("/proc/self/status", "r");
    if (status) {
        char line[256];
        while (fgets(line, sizeof(line), status)) {
            if (sscanf(line, "VmRSS: %ld", &rss_kb) == 1) {
                break;
            }
        }
        fclose(status);
    }
    dict_set(out, "util/cpu_mem_gb", (double)rss_kb / (1024.0 * 1024.0));
}

void trainer_eval_log(PuffeRL* p, Dict* out) {
    p->last_log_time = wall_clock();
    p->last_log_step = p->global_step;
    log_util(p, out);
    vec_log(p->vec, out, 0);
}

// One dict copy per train log (+ optional final snapshot). Capacity fixed at
// train start: ≤ train_epochs + 1 final append.
typedef struct {
    Dict* items;
    int size;
    int capacity;
} PufLogHistory;

static void puf_log_history_init(PufLogHistory* h, int capacity) {
    h->size = 0;
    h->capacity = capacity;
    h->items = (Dict*)calloc(capacity, sizeof(Dict));
}

static void puf_log_history_add(PufLogHistory* h, Dict* log) {
    assert(h->size < h->capacity);
    dict_copy(&h->items[h->size], log);
    h->size++;
}

// Bin-mean of history[key] over agent_steps into out[0..points-1]. Dense keys.
// points==1 → last value only. Last bin forced to final sample.
static void log_history_bin_mean(PufLogHistory* h, const char* key,
        int points, double* out) {
    assert(h->size > 0 && points >= 1);
    if (points == 1) {
        out[0] = dict_get(&h->items[h->size - 1], key);
        return;
    }
    double final_steps = dict_get(&h->items[h->size - 1], "agent_steps");
    int out_idx = 0;
    int bin_n = 0;
    double bin_sum = 0;
    double fallback = dict_get(&h->items[0], key);
    double next_bin = final_steps / (points - 1);
    for (int i = 0; i < h->size; i++) {
        Dict* log = &h->items[i];
        bin_sum += dict_get(log, key);
        bin_n++;
        double steps = dict_get(log, "agent_steps");
        if (steps < next_bin || out_idx >= points - 1) {
            continue;
        }
        fallback = bin_n ? bin_sum / bin_n : fallback;
        out[out_idx++] = fallback;
        bin_n = 0;
        bin_sum = 0;
        next_bin += final_steps / (points - 1);
    }
    out[points - 1] = dict_get(&h->items[h->size - 1], key);
    while (out_idx < points - 1) {
        out[out_idx++] = fallback;
    }
}

double rollout_start(PuffeRL* p, int slot) {
#ifdef PUFFER_NETHACK
    nethack_policy_on_rollout(p->global_step, p->hypers.total_timesteps);
#endif
    p->write_slot = slot;
    if (p->hypers.async) {
        Prec* param = &p->policies[0].param;
        int64_t n = numel(param->shape);
        cudaMemcpyAsync(p->actor_param.data, param->data,
            n * sizeof(precision_t), cudaMemcpyDeviceToDevice, p->default_stream);
        cudaStreamSynchronize(p->default_stream);
    }
    if (p->hypers.klpo) {
        RolloutBuf data = rollout_time_view(&p->rollouts, slot * p->hypers.horizon,
            p->hypers.horizon);
        Prec* fields[] = {&data.observations, &data.values, &data.logprobs,
            &data.rewards, &data.terminals, &data.action_mask};
        for (Prec* field : fields) {
            cudaMemsetAsync(field->data, 0, numel(field->shape) * sizeof(precision_t),
                p->default_stream);
        }
        cudaMemsetAsync(data.actions.data, 0, numel(data.actions.shape) * sizeof(float), p->default_stream);
        cudaMemsetAsync(data.behavior.data, 0, numel(data.behavior.shape) * sizeof(float), p->default_stream);
        memset(p->klpo_ends[slot], 0, p->vec->total_agents * sizeof(int));
    }
    if (p->hypers.reset_every_horizon || p->hypers.klpo) {
        for (int b = 0; b < p->num_policies; b++) {
            for (int i = 0; i < p->hypers.num_buffers; i++) {
                Prec* st = &p->policies[b].buffer_states[i];
                cudaMemsetAsync(st->data, 0, numel(st->shape) * sizeof(precision_t),
                    p->default_stream);
            }
        }
        cudaStreamSynchronize(p->default_stream);
    }

    double t0 = wall_clock();
    rollout_start(p);
    return t0;
}
void rollouts(PuffeRL* p) {
    double t0 = rollout_start(p, 0);
    rollout_finish(p, t0);
    p->global_step += p->hypers.klpo ? p->klpo_slot_steps[0]
        : (long)p->hypers.horizon * p->vec->policy_layout[1] * p->vec->buffers;
}

typedef struct {
    float score;
    float perf;
    float draw;
    int games;
} EvalResult;

#define TRAIN_RESULT_MAX_POINTS 64
typedef struct {
    float score;
    float cost;
    float steps;
    int points;
    float scores[TRAIN_RESULT_MAX_POINTS];
    float costs[TRAIN_RESULT_MAX_POINTS];
    float step_points[TRAIN_RESULT_MAX_POINTS];
} TrainResult;

#define EVAL_RENDER 0
#define EVAL_SCORE 1
#define EVAL_MATCH 2

#define SELFPLAY_MAX_LADDER 16
#define LEAGUE_MAX_SLOTS 8
#define LEAGUE_PATH_MAX 4096
// Win counts halve over this many learner decisions, so a member that has not
// played for a while drifts back toward the prior and is drawn again.
#define LEAGUE_HALF_LIFE 10e6
// Shortfall draw weight every member keeps, so no member goes undrawn.
#define LEAGUE_SHORTFALL_FLOOR 0.01

// One opponent the learner can meet. elo is the member's fixed rating, the
// learner's estimate when the save joined, or NAN; wins and games are the
// learner's decayed results against it.
typedef struct {
    char path[LEAGUE_PATH_MAX];
    double elo;
    double wins;
    double games;
    double weight;
    // A guest has the guest slots' shape and plays only there.
    bool guest;
} LeagueMember;

// The self-play league. Opponent slot s plays policies[s + 1]. Slot 0 holds
// the learner's newest save, and the other slots redraw members every
// redraw_steps by prioritized fictitious self-play, by rating shortfall when
// shortfall is set, toward even matches when even is set, or by a blend of
// the two when pfsp_mix is positive. The env may
// report each slot's matches and wins as slot_<s + 1>_matches and
// slot_<s + 1>_wins; they credit the member loaded in that slot. Without
// reports, draws are uniform. The last guest_slots slots take the
// vec.guest_policy shape and draw only guests, which join from
// selfplay.guests; the other slots never draw one.
typedef struct {
    LeagueMember* members;
    int size;
    int max_size;
    int num_slots;
    int guest_slots;
    bool shortfall;
    bool even;
    bool nash;
    // pfsp_mix in (0, 1] blends the (1 - p)^2 and p(1 - p) weights; 0 disables.
    double pfsp_mix;
    // slot_member[s] indexes members, or is -1 before the first load.
    int slot_member[LEAGUE_MAX_SLOTS];
    long slot_step[LEAGUE_MAX_SLOTS];
    long redraw_steps;
    long credit_step;
    unsigned int rng;
} League;

// Learner win rate against member, starting from one half.
static double league_win_rate(const LeagueMember* member) {
    return (member->wins + 0.5) / (member->games + 1);
}

static bool league_guest_slot(const League* league, int slot) {
    return slot >= league->num_slots - league->guest_slots;
}

static bool league_loaded(const League* league, int index) {
    for (int s = 0; s < league->num_slots; s++) {
        if (league->slot_member[s] == index) return true;
    }
    return false;
}

// Adds a save unless present and returns its index. One file can join once as a
// guest and once as a regular member, because each kind plays only its own
// slots. A full league first evicts the unloaded member the learner beats most,
// the oldest among ties. Every slot keeps its own member loaded, so an eviction
// never empties a kind of slot.
static int league_join(League* league, const char* path, double elo, bool guest) {
    for (int i = 0; i < league->size; i++) {
        LeagueMember* member = &league->members[i];
        if (member->guest == guest && strcmp(member->path, path) == 0) return i;
    }
    if (league->size == league->max_size) {
        int evict = -1;
        for (int i = 0; i < league->size; i++) {
            if (!league_loaded(league, i) && (evict < 0 || league_win_rate(&league->members[i])
                    > league_win_rate(&league->members[evict]))) {
                evict = i;
            }
        }
        memmove(league->members + evict, league->members + evict + 1,
            (league->size - evict - 1) * sizeof(LeagueMember));
        league->size--;
        for (int s = 0; s < league->num_slots; s++) {
            if (league->slot_member[s] > evict) league->slot_member[s]--;
        }
    }

    LeagueMember* member = &league->members[league->size];
    *member = (LeagueMember){.elo = elo, .weight = 1.0, .guest = guest};
    snprintf(member->path, sizeof(member->path), "%s", path);
    return league->size++;
}

// Reads "elo path" lines, one fixed-rated member each.
static void league_read_anchors(League* league, const char* file, bool guest) {
    FILE* fp = fopen(file, "r");
    assert(fp && "selfplay.anchors and selfplay.guests must name readable files");
    double elo;
    char path[LEAGUE_PATH_MAX];
    while (fscanf(fp, "%lf %4095s", &elo, path) == 2) {
        league_join(league, path, elo, guest);
    }
    fclose(fp);
}

// Returns member's draw weight. By default it is (1 - p)^2, where p is the
// learner's win rate. With even it is p(1 - p), which peaks at one half, so
// the learner mostly meets members it beats about half the time. With
// shortfall it is how far p falls below the score the ratings predict against
// the learner's rating, plus LEAGUE_SHORTFALL_FLOOR, so a member that beats
// the learner more often than its rating says is drawn until the learner meets
// that score. A member without a rating then weighs the floor. With pfsp_mix
// m it is m(1 - p)^2 + (1 - m)p(1 - p), so hard members keep a share of draws
// that even alone would starve.
static double league_weight(const League* league, int index, double rating) {
    const LeagueMember* member = &league->members[index];
    if (league->nash) {
        return member->weight > 0 ? member->weight : 1.0;
    }
    double p = league_win_rate(member);
    if (league->pfsp_mix > 0) {
        return league->pfsp_mix * (1 - p) * (1 - p) + (1 - league->pfsp_mix) * p * (1 - p);
    }
    if (league->even) return p * (1 - p);
    if (!league->shortfall) return (1 - p) * (1 - p);
    if (!isfinite(member->elo) || !isfinite(rating)) return LEAGUE_SHORTFALL_FLOOR;
    double expected = 1 / (1 + pow(10, (member->elo - rating) / 400));
    return fmax(0, expected - p) + LEAGUE_SHORTFALL_FLOOR;
}

// Draws a member of slot's kind by league_weight at the learner's rating.
static int league_draw(League* league, int slot, double rating) {
    bool guest = league_guest_slot(league, slot);
    double total = 0;
    int last = -1;
    for (int i = 0; i < league->size; i++) {
        if (league->members[i].guest != guest) continue;
        total += league_weight(league, i, rating);
        last = i;
    }
    assert(last >= 0 && "a league slot has no member of its shape");
    double target = total * rand_r(&league->rng) / ((double)RAND_MAX + 1);
    for (int i = 0; i < last; i++) {
        if (league->members[i].guest != guest) continue;
        target -= league_weight(league, i, rating);
        if (target < 0) return i;
    }
    return last;
}

// Decays every member's counts to step, then credits each slot's matches
// since the previous log to the member loaded there.
static void league_credit(League* league, Dict* log, long step) {
    double decay = exp2(-(step - league->credit_step) / LEAGUE_HALF_LIFE);
    league->credit_step = step;
    for (int i = 0; i < league->size; i++) {
        league->members[i].wins *= decay;
        league->members[i].games *= decay;
    }

    // vec_log reports each count divided by env/n.
    double n = dict_get(log, "env/n");
    for (int s = 0; s < league->num_slots; s++) {
        char key[64];
        snprintf(key, sizeof(key), "env/slot_%d_matches", s + 1);
        DictItem* matches = dict_find(log, key);
        snprintf(key, sizeof(key), "env/slot_%d_wins", s + 1);
        DictItem* wins = dict_find(log, key);
        if (!matches || !wins || league->slot_member[s] < 0) continue;
        LeagueMember* member = &league->members[league->slot_member[s]];
        member->games += matches->value * n;
        member->wins += wins->value * n;
    }
    if (league->nash && league->size > 0) {
        double total = 0;
        for (int i = 0; i < league->size; i++) {
            double p = league_win_rate(&league->members[i]);
            double w = league->members[i].weight > 0 ? league->members[i].weight : 1.0;
            w *= exp(0.25 * (1.0 - 2.0 * p));
            league->members[i].weight = w;
            total += w;
        }
        if (total > 0) {
            for (int i = 0; i < league->size; i++) {
                double norm = league->members[i].weight * league->size / total;
                league->members[i].weight = 0.95 * norm + 0.05;
            }
        }
    }
}

// Learner rating by maximum likelihood against the rated members it has
// played, each with the win-rate prior; NAN, with error NAN, before any.
static double league_rating(const League* league, double* error) {
    const double scale = 400 / log(10.0);
    double rating = 0, games = 0;
    for (int i = 0; i < league->size; i++) {
        const LeagueMember* member = &league->members[i];
        if (isfinite(member->elo) && member->games > 0) {
            rating += member->elo * member->games;
            games += member->games;
        }
    }
    *error = NAN;
    if (games == 0) return NAN;

    // Newton steps on the log-likelihood in natural log-odds units.
    rating /= games;
    double information = 0;
    for (int iteration = 0; iteration < 50; iteration++) {
        double gradient = 0;
        information = 0;
        for (int i = 0; i < league->size; i++) {
            const LeagueMember* member = &league->members[i];
            if (!isfinite(member->elo) || member->games == 0) continue;
            double expected = 1 / (1 + exp((member->elo - rating) / scale));
            gradient += member->wins + 0.5 - (member->games + 1) * expected;
            information += (member->games + 1) * expected * (1 - expected);
        }
        double step = scale * gradient / information;
        rating += fmax(-400.0, fmin(400.0, step));
        if (fabs(step) < 1e-6) break;
    }
    *error = scale / sqrt(information);
    return rating;
}

// Loads member into slot and starts fresh matches in the slot's envs.
static void league_play(League* league, PuffeRL* pufferl, int slot, int index, long step) {
    league->slot_member[slot] = index;
    league->slot_step[slot] = step;
    const LeagueMember* member = &league->members[index];
    pufferl_load_policy(pufferl, slot + 1, member->path);
    pufferl_reset_policy_envs(pufferl, slot + 1);
    printf("league: slot %d plays %s (win rate %.2f over %.0f, elo %.0f)\n", slot + 1,
        member->path, league_win_rate(member), member->games, member->elo);
}

#include "checkpoint.cuh"

typedef struct {
    char section[64];
    char key[64];
} SweepParam;

extern char** environ;

typedef struct {
    int run;
    int random;
    int gp_obs;
    int pareto;
    int fd;
    pid_t pid;
    float* sample;
    TrainResult result;
} SweepJob;

void run_sweep(Ini* ini, const char* exe_path) {
    // Build SweepSpace + param map from [sweep.<section>.<key>] sections.
    const char* goal = puf_ini_get_str(ini, "sweep", "goal");
    assert((strcmp(goal, "maximize") == 0 || strcmp(goal, "minimize") == 0)
        && "sweep.goal must be maximize or minimize");
    int direction = strcmp(goal, "minimize") == 0 ? -1 : 1;

    SweepParam* params = (SweepParam*)calloc(ini->num_sections, sizeof(SweepParam));
    SweepSpace* space = (SweepSpace*)calloc(1, sizeof(SweepSpace));
    space->spaces = (Space*)calloc((size_t)ini->num_sections, sizeof(Space));
    space->cost_idx = -1;
    space->optimize_direction = direction;
    int n_params = 0;
    for (int i = 0; i < ini->num_sections; i++) {
        Dict* dict = &ini->sections[i];
        if (strncmp(dict->name, "sweep.", 6) != 0) {
            continue;
        }
        const char* path = dict->name + 6;
        const char* dot = strrchr(path, '.');
        assert(dot && dot != path && dot[1]
            && "expected section [sweep.<section>.<key>]");
        snprintf(params[n_params].section, sizeof(params[n_params].section),
            "%.*s", (int)(dot - path), path);
        snprintf(params[n_params].key, sizeof(params[n_params].key), "%s", dot + 1);

        const char* dist = dict_get_str(dict, "distribution");
        SpaceType type = SPACE_LINEAR;
        int is_integer = 0;
        if (strcmp(dist, "uniform") == 0) {
            type = SPACE_LINEAR;
        } else if (strcmp(dist, "int_uniform") == 0) {
            type = SPACE_LINEAR;
            is_integer = 1;
        } else if (strcmp(dist, "uniform_pow2") == 0) {
            type = SPACE_POW2;
            is_integer = 1;
        } else if (strcmp(dist, "log_normal") == 0) {
            type = SPACE_LOG;
        } else if (strcmp(dist, "logit_normal") == 0) {
            type = SPACE_LOGIT;
        } else {
            assert(0 && "invalid sweep distribution (use uniform/int_uniform/"
                "uniform_pow2/log_normal/logit_normal)");
        }

        float min_v = dict_get(dict, "min");
        float max_v = dict_get(dict, "max");
        const char* scale_s = dict_get_str(dict, "scale");
        float scale;
        if (strcmp(scale_s, "auto") == 0) {
            scale = 0.5f;
        } else if (strcmp(scale_s, "time") == 0) {
            assert(min_v > 0 && max_v > 0
                && "scale=time requires positive min/max");
            scale = 1.0f / (log2f(max_v) - log2f(min_v));
        } else {
            scale = dict_get(dict, "scale");
        }

        space->spaces[n_params] = (Space){
            .type = type, .min = min_v, .max = max_v, .scale = scale, .is_integer = is_integer};
        if (strcmp(dict->name, "sweep.train.total_timesteps") == 0) {
            space->cost_idx = n_params;
        }
        n_params++;
    }
    space->num = n_params;

    int max_runs = puf_ini_get(ini, "sweep", "max_runs");
    int downsample = puf_ini_get(ini, "sweep", "downsample");
    int prune_pareto = puf_ini_get(ini, "sweep", "prune_pareto");
    const char* metric_dist = puf_ini_get_str(ini, "sweep", "metric_distribution");
    assert((strcmp(metric_dist, "linear") == 0 || strcmp(metric_dist, "logit") == 0)
        && "sweep.metric_distribution must be linear or logit");
    int use_logit = strcmp(metric_dist, "logit") == 0;
    float max_cost = puf_ini_get(ini, "sweep", "max_suggestion_cost");
    float early_stop_quantile = puf_ini_get(ini, "sweep", "early_stop_quantile");
    assert(max_runs >= 1 && "sweep.max_runs must be >= 1");
    assert(downsample >= 1 && downsample <= TRAIN_RESULT_MAX_POINTS
        && "sweep.downsample must be in [1, TRAIN_RESULT_MAX_POINTS]");
    int success_cap = (int)fmaxf((float)(max_runs * downsample * 2), 8192.0f);

    // GPU packing: each trial is a full train (launch_train) that may itself
    // use train.gpus for NCCL DP. Concurrent trials = sweep_gpus / train_gpus
    // on disjoint blocks [0,W), [W,2W), ...  e.g. 8 GPUs, train.gpus=2 → 4 trials.
    int total_gpus = 0;
    assert(cudaGetDeviceCount(&total_gpus) == cudaSuccess && total_gpus >= 1);
    int train_gpus = puf_ini_get(ini, "train", "gpus");
    int sweep_gpus = puf_ini_get(ini, "sweep", "gpus");
    if (sweep_gpus == -1) {
        sweep_gpus = total_gpus;
    }
    assert(train_gpus >= 1 && (float)sweep_gpus == fminf(
        fmaxf((float)sweep_gpus, (float)train_gpus), (float)total_gpus));

    ProteinSweep* protein = protein_sweep_create((ProteinSweep){
        .space = space,
        .num_random_samples = 10,
        .suggestions_per_pareto = 256,
        .gp_training_iter = 50,
        .gp_learning_rate = 0.001f,
        .optimizer_reset_frequency = 50,
        .gp_max_obs = 750,
        .infer_batch_size = 4096,
        .use_success_prob = downsample == 1,
        .prune_pareto = prune_pareto,
        .use_logit = use_logit,
        .global_search_scale = 1.0f,
        .max_suggestion_cost = max_cost,
        .expansion_rate = 0.1f,
        .cost_random_suggestion = -0.8f,
        .early_stop_quantile = early_stop_quantile,
        .success_cap = success_cap,
        .failure_cap = 1024,
        .top_k = 5,
        .rng_seed = 73ULL,
    });

    int parallel = sweep_gpus / train_gpus;
    // Row 0 = staging for suggest; rows 1..parallel = per-slot copies for observe.
    float* samples = (float*)calloc((parallel + 1) * space->num, sizeof(float));
    SweepJob* jobs = (SweepJob*)calloc(parallel, sizeof(SweepJob));
    int failed_workers = 0;
    int next_run_id = 0;
    int completed = 0;
    int active = 0;
    // Free-list: slot i owns GPUs [i*train_gpus, (i+1)*train_gpus). Refill as
    // soon as any trial exits (waitpid -1), so finished GPUs are never idle
    // while more runs remain.
    while (completed < max_runs || active > 0) {
        for (int i = 0; i < parallel; i++) {
            if (jobs[i].pid || completed + active >= max_runs) {
                continue;
            }

            ProteinSweepInfo info = {0};
            if (!next_run_id) {
                for (int j = 0; j < space->num; j++) {
                    float val = puf_ini_get(ini, params[j].section, params[j].key);
                    float norm = space_normalize(&space->spaces[j], val);
                    if (!(isfinite(norm) && norm >= -1.0f && norm <= 1.0f)) {
                        fprintf(stderr,
                            "default sweep value outside its sweep range: %s.%s\n",
                            params[j].section, params[j].key);
                        exit(1);
                    }
                    samples[j] = norm;
                }
            } else {
                // Invalid jobs die and produce "fail" obs
                info = protein_sweep_suggest(protein, samples, NAN);
            }

            SweepJob job = {
                .run = next_run_id++,
                .random = info.is_random,
                .gp_obs = info.n_gp_obs,
                .pareto = info.n_pareto,
                .sample = samples + (size_t)(i + 1) * space->num,
            };
            memcpy(job.sample, samples, space->num * sizeof(float));

            for (int p = 0; p < space->num; p++) {
                float val = space_unnormalize(&space->spaces[p], samples[p]);
                char buf[64];
                snprintf(buf, sizeof(buf), "%.9g", val);
                char key[256];
                snprintf(key, sizeof(key), "%s.%s",
                    params[p].section, params[p].key);
                puf_ini_put(ini, key, buf);
            }
            char run_id[128];
            snprintf(run_id, sizeof(run_id), "sweep_%ld_%04d",
                (long)(1000.0 * wall_clock()), job.run);
            puf_ini_put(ini, "base.run_id", run_id);

            // Spawn train: result pipe + full ini as section.key=value argv.
            // Child may NCCL-fork again if train.gpus > 1.
            int pipefd[2];
            assert(pipe(pipefd) == 0);
            char buf[64];
            snprintf(buf, sizeof(buf), "%d", i * train_gpus);
            puf_ini_put(ini, "base.gpu_offset", buf);
            snprintf(buf, sizeof(buf), "%d", pipefd[1]);
            puf_ini_put(ini, "base.result_fd", buf);

            int nkeys = 0;
            for (int s = 0; s < ini->num_sections; s++) {
                nkeys += ini->sections[s].size;
            }
            char** argv = (char**)calloc(nkeys + 3, sizeof(char*));
            argv[0] = (char*)exe_path;
            argv[1] = (char*)"train";
            int argc = 2;
            char full_key[PUF_DICT_MAX_KEY * 2];
            char val[128];
            for (int s = 0; s < ini->num_sections; s++) {
                Dict* dict = &ini->sections[s];
                for (int k = 0; k < dict->size; k++) {
                    DictItem* item = &dict->items[k];
                    const char* src = item->str;
                    if (!src) {
                        snprintf(val, sizeof(val), "%.17g", item->value);
                        src = val;
                    }
                    snprintf(full_key, sizeof(full_key), "%s.%s",
                        dict->name, item->key);
                    size_t n = strlen(full_key) + strlen(src) + 4;
                    argv[argc] = (char*)malloc(n);
                    snprintf(argv[argc], n, "--%s=%s", full_key, src);
                    argc++;
                }
            }
            argv[argc] = NULL;

            posix_spawn_file_actions_t actions;
            posix_spawn_file_actions_init(&actions);
            posix_spawn_file_actions_addclose(&actions, pipefd[0]);
            posix_spawn_file_actions_addopen(
                &actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
            assert(posix_spawnp(&job.pid, exe_path, &actions, NULL, argv, environ) == 0
                && "posix_spawn train failed");
            posix_spawn_file_actions_destroy(&actions);
            for (int a = 2; a < argc; a++) {
                free(argv[a]);
            }
            free(argv);
            close(pipefd[1]);
            job.fd = pipefd[0];
            jobs[i] = job;
            active++;
        }
        if (!active) {
            break;
        }

        // Reap one finished worker and feed protein (curve points or a fail obs).
        int status = 0;
        pid_t done = waitpid(-1, &status, 0);
        assert(done > 0 && "sweep waitpid failed");
        SweepJob* job = NULL;
        for (int j = 0; j < parallel; j++) {
            if (jobs[j].pid == done) {
                job = &jobs[j];
                break;
            }
        }
        assert(job && "waitpid reaped unknown child");
        int nread = (int)read(job->fd, &job->result, sizeof(job->result));
        close(job->fd);
        job->pid = 0;
        active--;

        if (nread != (int)sizeof(job->result)
                || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "sweep worker run=%d failed; marking sample bad\n",
                job->run);
            protein_sweep_observe(protein, job->sample, NAN, max_cost, 1);
            assert(++failed_workers <= 1000 && "too many failed sweep workers");
            continue;
        }
        // points[]: learning-curve downsample, or 1 final score (e.g. selfplay).
        for (int pi = 0; pi < job->result.points; pi++) {
            protein_sweep_observe(protein, job->sample,
                job->result.scores[pi], job->result.costs[pi], 0);
        }
        printf("sweep run=%d score=%.4f cost=%.2f steps=%.0f random=%d gp_obs=%d pareto=%d\n",
            job->run, job->result.score, job->result.cost, job->result.steps,
            job->random, job->gp_obs, job->pareto);
        completed++;
    }
}

// Sweep objective: bare names → env/<name>; keys with '/' used as-is.
static void sweep_metric_key(Ini* ini, char* buf, size_t n) {
    const char* metric = puf_ini_get_str(ini, "sweep", "metric");
    snprintf(buf, n, "%s%s", strchr(metric, '/') ? "" : "env/", metric);
}

// board!=NULL: merge env/* into train last_log (uptime + util/* stay frozen).
static EvalResult eval_loop(Ini* ini, PuffeRL* p, int mode, int verbose,
        int render, long eval_episodes, Dict* board, int epoch) {
    int match = mode == EVAL_MATCH;
    char metric_key[128];
    sweep_metric_key(ini, metric_key, sizeof(metric_key));
    EvalResult result = {0};
    if (!render) {
        Dict wipe = {0};
        vec_log(p->vec, &wipe, 1);
        dict_clear(&wipe);
    }
    double last_dash = 0;
    while (true) {
        if (render) {
            puf_render(p->vec->envs);
            if (WindowShouldClose()) {
                return result;
            }
        }
        rollouts(p);
        Dict el = {0};
        trainer_eval_log(p, &el);
        if (board) {
            for (int i = 0; i < el.size; i++) {
                const char* k = el.items[i].key;
                if (strncmp(k, "util/", 5) == 0) {
                    continue;
                }
                dict_set(board, k, el.items[i].value);
            }
        }
        Dict* show = board ? board : &el;
        double now = wall_clock();
        if (!render && verbose && now - last_dash >= 0.6) {
            puf_dashboard_print(ini, p, show, board ? epoch : 0);
            last_dash = now;
        }
        if (render) {
            dict_clear(&el);
            continue;
        }
        long n = dict_get(&el, "env/n");
        if (n < eval_episodes) {
            dict_clear(&el);
            continue;
        }
        if (verbose) {
            puf_dashboard_print(ini, p, show, board ? epoch : 0);
        }
        DictItem* m = dict_find(&el, metric_key);
        result.score = match ? dict_get(&el, "env/policy_0_score")
            : (m ? m->value : dict_get(&el, "env/score"));
        result.perf = dict_get(&el, "env/perf");
        if (match) {
            result.draw = dict_get(&el, "env/draw_rate");
        }
        result.games = (int)n;
        const char* output = puf_ini_get_str(ini, "base", "eval_result_path");
        if (strcmp(output, "None") != 0) {
            DictItem* length = dict_find(&el, "env/episode_length");
            dict_set(&el, "evaluation_decisions", length ? length->value * n : p->collected_steps);
            dict_set(&el, "policy_evaluations", p->collected_steps);
            dict_set(&el, "time", time(NULL));
            checkpoint::WriteMetrics(output, &el);
        }
        dict_clear(&el);
        return result;
    }
}

static PuffeRL* eval_make(Ini* ini, TrainContext* ctx, int mode, int render) {
    int match = mode == EVAL_MATCH;
    long eval_agents = puf_ini_get(ini, "base", "eval_agents");
    if (render) {
        // One env on screen. Some envs (drone num_drones, boids num_boids) do
        // not use env.num_agents; default.ini's 1 then under-sizes the buffer
        // and env_setup's offset==apb assert fires.
        Env probe = {0};
        puf_init(&probe, puf_ini_section(ini, "env", 0));
        int n = probe.num_agents;
        puf_close(&probe);
        assert(n > 0 && "render eval: env reported 0 agents");
        char nb[32];
        snprintf(nb, sizeof(nb), "%d", n);
        puf_ini_put(ini, "vec.total_agents", nb);
        puf_ini_put(ini, "vec.num_buffers", "1");
        puf_ini_put(ini, "vec.num_threads", "1");
        puf_ini_put(ini, "train.verb_eps", "1");
    } else if (eval_agents != -1) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%ld", eval_agents);
        puf_ini_put(ini, "vec.total_agents", buf);
        puf_ini_put(ini, "train.verb_eps", "0");
    }
    if (match) {
        // The enemy shares the actor's shape unless vec.hist_policy_hidden_size
        // and vec.hist_policy_num_layers name its own.
        if (puf_ini_get(ini, "vec", "hist_policy_hidden_size") <= 0
                || puf_ini_get(ini, "vec", "hist_policy_num_layers") <= 0) {
            char hb[32], lb[32];
            snprintf(hb, sizeof(hb), "%d", (int)puf_ini_get(ini, "policy", "hidden_size"));
            snprintf(lb, sizeof(lb), "%d", (int)puf_ini_get(ini, "policy", "num_layers"));
            puf_ini_put(ini, "vec.hist_policy_hidden_size", hb);
            puf_ini_put(ini, "vec.hist_policy_num_layers", lb);
        }
        puf_ini_put(ini, "vec.num_policies", "2");
        puf_ini_put(ini, "vec.hist_policy_percent", "1");
        puf_ini_put(ini, "selfplay.enabled", "0");
    }
    puf_ini_put(ini, "base.reset_every_horizon", "0");
    puf_ini_put(ini, "train.learner", "ppo");
    // Eval seats no guests, and never trains; a teacher would take the enemy's
    // vec.hist_policy_* head.
    puf_ini_put(ini, "vec.guest_policies", "0");
    puf_ini_put(ini, "train.teacher", "None");
    if (render) {
        puf_ini_put(ini, "train.horizon", "1");
    }
    PuffeRL* p = create_pufferl(ini, ctx);
    if (match) {
        char a_buf[4096], b_buf[4096];
        const char* a = puf_checkpoint_path_key(ini, "load_model_path", a_buf, sizeof(a_buf));
        const char* b = puf_checkpoint_path_key(ini,
            "load_enemy_model_path", b_buf, sizeof(b_buf));
        assert(a && b && "match requires load_model_path and load_enemy_model_path");
        pufferl_load_policy(p, 0, a);
        pufferl_load_policy(p, 1, b);
    } else {
        char buf[4096];
        const char* path = puf_checkpoint_path_key(ini, "load_model_path", buf, sizeof(buf));
        if (path) {
            pufferl_load_policy(p, 0, path);
        }
    }
    return p;
}

EvalResult run_eval(Ini* ini, TrainContext* ctx, int mode, int verbose,
        int render) {
    long n = puf_ini_get(ini, "base", "eval_episodes");
    assert((render || n > 0) && "eval requires positive base.eval_episodes");
    PuffeRL* p = eval_make(ini, ctx, mode, render);
    EvalResult r = eval_loop(ini, p, mode, verbose, render, n, NULL, 0);
    if (!render) {
        long nparams = 0;
        if (p && p->policies) {
            nparams = numel(p->policies[0].master_weights.shape);
        }
        printf("CUDA_EVAL env=%s score=%.6f perf=%.6f games=%d params=%ld\n",
            puf_ini_get_str(ini, "base", "env_name"),
            r.score, r.perf, r.games, nparams);
        fflush(stdout);
    }
    close_pufferl(p);
    return r;
}

// Signals request a save at the next completed update, outside the handler.
static volatile sig_atomic_t train_stop_requested = 0;
static void RequestTrainStop(int) {
    train_stop_requested = 1;
}

// A hung GPU call never returns to the loop's deadline and signal checks, so
// a watchdog thread ends the process with TRAIN_STALL_EXIT when no update
// completes within stall_seconds. The launcher can then resume from the last
// full-state save. A wake well past its deadline means the process was
// stopped, as a capture pauses training, so it grants a fresh interval.
#define TRAIN_STALL_EXIT 75
static std::atomic<double> train_heartbeat{0};

static void* WatchTrainStall(void* arg) {
    double seconds = *(double*)arg;
    double deadline = train_heartbeat.load() + seconds;
    for (;;) {
        double wait = fmax(deadline - wall_clock(), 0);
        struct timespec pause = {(time_t)wait, (long)((wait - floor(wait)) * 1e9)};
        nanosleep(&pause, NULL);
        double now = wall_clock();
        double next = train_heartbeat.load() + seconds;
        if (next > now) {
            deadline = next;
        } else if (now > deadline + 1) {
            deadline = now + seconds;
        } else {
            fprintf(stderr, "no update completed in %.0f s; exiting\n", seconds);
            _exit(TRAIN_STALL_EXIT);
        }
    }
    return NULL;
}

TrainResult run_train(Ini* ini, TrainContext* ctx) {
    double checkpoint_seconds = puf_ini_get(ini, "base", "checkpoint_seconds");
    double first_checkpoint_seconds = puf_ini_get(ini, "base", "first_checkpoint_seconds");
    double stop_at = puf_ini_get(ini, "base", "stop_at_unix");
    double stall_seconds = puf_ini_get(ini, "base", "stall_seconds");
    bool save_state = puf_ini_get(ini, "base", "save_training_state");
    checkpoint::Require(isfinite(checkpoint_seconds) && checkpoint_seconds >= 0
        && isfinite(first_checkpoint_seconds) && first_checkpoint_seconds >= 0
        && isfinite(stop_at) && stop_at >= 0 && isfinite(stall_seconds) && stall_seconds >= 0,
        "invalid checkpoint interval, deadline or stall limit");
    checkpoint::Require(ctx->world_size == 1
        || (!save_state && checkpoint_seconds == 0 && stop_at == 0),
        "full-state checkpoints and timed stops require one GPU");
    int use_selfplay = puf_ini_get(ini, "selfplay", "enabled");
    if (!use_selfplay) {
        puf_ini_put(ini, "vec.num_policies", "1");
        puf_ini_put(ini, "vec.guest_policies", "0");
        puf_ini_put(ini, "vec.hist_policy_percent", "0");
    } else {
        int npol = puf_ini_get(ini, "vec", "num_policies");
        assert(npol >= 2 && npol <= LEAGUE_MAX_SLOTS + 1
            && "selfplay requires vec.num_policies in 2..LEAGUE_MAX_SLOTS+1");
        assert(puf_ini_get(ini, "vec", "hist_policy_percent") > 0
            && "selfplay requires vec.hist_policy_percent > 0");
        // League members share the learner's architecture.
        char hb[32], lb[32];
        snprintf(hb, sizeof(hb), "%d",
            (int)puf_ini_get(ini, "policy", "hidden_size"));
        snprintf(lb, sizeof(lb), "%d",
            (int)puf_ini_get(ini, "policy", "num_layers"));
        puf_ini_put(ini, "vec.hist_policy_hidden_size", hb);
        puf_ini_put(ini, "vec.hist_policy_num_layers", lb);
        // Learner saves fill the league, so its layer_norm and value head must
        // be the learner's; the teacher follows the same options.
        Dict* vec = puf_ini_section(ini, "vec", 0);
        int ln_opt = hist_policy_opt(vec, "hist_policy_layer_norm");
        int vb_opt = hist_policy_opt(vec, "hist_policy_value_bins");
        if ((ln_opt >= 0 && (ln_opt != 0) != (puf_ini_get(ini, "policy", "layer_norm") != 0))
                || (vb_opt >= 0 && vb_opt != (int)puf_ini_get(ini, "policy", "value_bins"))) {
            fprintf(stderr, "selfplay requires vec.hist_policy_layer_norm and "
                "vec.hist_policy_value_bins to resolve to the learner's (use -1)\n");
            exit(1);
        }
        double ladder[SELFPLAY_MAX_LADDER];
        assert((puf_ini_get(ini, "selfplay", "eval_bot_games") <= 0
            || puf_ini_get_list(ini, "selfplay", "eval_bots", ladder,
                SELFPLAY_MAX_LADDER) > 0)
            && "selfplay.eval_bot_games requires selfplay.eval_bots");
    }

    char run_id[64];
    snprintf(run_id, sizeof(run_id), "%s", puf_ini_get_str(ini, "base", "run_id"));

    char checkpoint_dir[2048];
    char log_dir[2048];
    snprintf(checkpoint_dir, sizeof(checkpoint_dir), "%s/%s/%s",
        puf_ini_get_str(ini, "base", "checkpoint_dir"),
        puf_ini_get_str(ini, "base", "env_name"), run_id);
    snprintf(log_dir, sizeof(log_dir), "%s/%s",
        puf_ini_get_str(ini, "base", "log_dir"),
        puf_ini_get_str(ini, "base", "env_name"));
    if (ctx->artifact_owner) {
        mkdir_p(checkpoint_dir);
        mkdir_p(log_dir);
        checkpoint::WriteIni(std::filesystem::path(checkpoint_dir) / "config.ini", ini);
    }

    PuffeRL* pufferl = create_pufferl(ini, ctx);
    const char* resume = puf_ini_get_str(ini, "base", "resume_training_state");
    bool resuming = strcmp(resume, "None") != 0;
    if (!resuming) {
        char resolved_model[4096];
        const char* model = puf_checkpoint_path_key(ini, "load_model_path", resolved_model, sizeof(resolved_model));
        if (model) {
            pufferl_load_policy(pufferl, 0, model);
        }
    }

    League league = {0};
    if (use_selfplay) {
        char initial_checkpoint[4096];
        snprintf(initial_checkpoint, sizeof(initial_checkpoint),
            "%s/%016ld.bin", checkpoint_dir, pufferl->global_step);
        if (!resuming) {
            puf_save_weights(pufferl, initial_checkpoint);
        }
        league.num_slots = pufferl->num_policies - 1;
        league.guest_slots = hist_policy_opt(puf_ini_section(ini, "vec", 0), "guest_policies");
        league.guest_slots = std::max(league.guest_slots, 0);
        league.max_size = puf_ini_get(ini, "selfplay", "max_size");
        assert(league.max_size > league.num_slots
            && "selfplay.max_size must exceed the opponent slots");
        league.members = (LeagueMember*)calloc(league.max_size, sizeof(LeagueMember));
        league.redraw_steps = puf_ini_get(ini, "selfplay", "opp_timeout_steps");
        league.shortfall = puf_ini_get(ini, "selfplay", "shortfall") != 0;
        league.even = puf_ini_get(ini, "selfplay", "even") != 0;
        league.nash = puf_ini_get(ini, "selfplay", "nash") != 0;
        league.pfsp_mix = puf_ini_get(ini, "selfplay", "pfsp_mix");
        assert(!(league.shortfall && league.even)
            && "selfplay.shortfall and selfplay.even are exclusive");
        assert(league.pfsp_mix >= 0 && league.pfsp_mix <= 1
            && "selfplay.pfsp_mix must lie in [0, 1]");
        assert(!(league.pfsp_mix > 0 && !league.nash && (league.shortfall || league.even))
            && "selfplay.pfsp_mix excludes selfplay.shortfall and selfplay.even");
        league.rng = puf_ini_get(ini, "selfplay", "seed") + pufferl->hypers.rank;
        league.credit_step = pufferl->global_step * pufferl->hypers.world_size;
        for (int s = 0; s < league.num_slots; s++) {
            league.slot_member[s] = -1;
        }

        // The learner's starting weights are its first save; anchors join before it.
        if (!resuming) {
            const char* anchors = puf_ini_get_str(ini, "selfplay", "anchors");
            if (strcmp(anchors, "None") != 0) {
                league_read_anchors(&league, anchors, false);
            }
            if (league.guest_slots > 0) {
                league_read_anchors(&league, puf_ini_get_str(ini, "selfplay", "guests"), true);
            }
            league_play(&league, pufferl, 0,
                league_join(&league, initial_checkpoint, NAN, false), league.credit_step);
            for (int s = 1; s < league.num_slots; s++) {
                league_play(&league, pufferl, s, league_draw(&league, s, NAN), league.credit_step);
            }
        }
    }

    if (resuming) {
        checkpoint::Load(resume, pufferl, &league);
    }
    train_stop_requested = 0;
    auto previous_int = ctx->world_size == 1 ? signal(SIGINT, RequestTrainStop) : SIG_DFL;
    auto previous_term = ctx->world_size == 1 ? signal(SIGTERM, RequestTrainStop) : SIG_DFL;
    train_heartbeat = wall_clock();
    pthread_t stall_watch;
    if (stall_seconds > 0) {
        pthread_create(&stall_watch, NULL, WatchTrainStall, &stall_seconds);
    }
    double next_checkpoint = wall_clock() + (first_checkpoint_seconds > 0
        ? first_checkpoint_seconds : checkpoint_seconds);
    bool stopped = false;
    if (ctx->artifact_owner && save_state) {
        char initial[4096];
        snprintf(initial, sizeof(initial), "%s/%016ld.bin", checkpoint_dir, pufferl->global_step);
        puf_save_weights(pufferl, initial);
        checkpoint::Save(initial, ini, pufferl, &league);
    }
    long total_timesteps = puf_ini_get(ini, "train", "total_timesteps");
    long batch_size = (long)pufferl->vec->policy_layout[1]
        * pufferl->vec->buffers * pufferl->hypers.horizon;
    long local_timesteps = total_timesteps / ctx->world_size;
    long minimum_batch = pufferl->hypers.klpo
        ? (long)pufferl->vec->policy_layout[1] * pufferl->vec->buffers * pufferl->hypers.klpo_collect_steps
        : batch_size;
    long train_epochs = (local_timesteps + minimum_batch - 1) / minimum_batch + 1;
    long checkpoint_interval = puf_ini_get(ini, "base", "checkpoint_interval");
    char target_key[128];
    sweep_metric_key(ini, target_key, sizeof(target_key));
    Dict last_log = {0};
    // At most one history entry per train epoch (+1 final snapshot for log dump).
    PufLogHistory log_history;
    puf_log_history_init(&log_history, (int)train_epochs + 1);
    TrainResult result = {0};
    char final_checkpoint[4096] = {0};

    for (long epoch = pufferl->epoch;
            pufferl->hypers.klpo ? (pufferl->global_step < local_timesteps || pufferl->klpo_pending)
                : epoch < local_timesteps / batch_size; ++epoch) {
        if (pufferl->hypers.async) {
            // Cleanba 2-slot: warmup fills slot 0; then collect into write
            // while training the other slot (exactly one epoch old).
            int prefetch_next = epoch + 1 < local_timesteps / batch_size;
            if (!pufferl->async_boot) {
                double t0 = rollout_start(pufferl, 0);
                rollout_finish(pufferl, t0);
                pufferl->async_ready_slot = 0;
                pufferl->async_write_slot = 1;
                pufferl->async_boot = true;
            }

            int ready_slot = pufferl->async_ready_slot;
            int write_slot = pufferl->async_write_slot;
            if (pufferl->hypers.klpo) {
                bool save_due = (checkpoint_seconds > 0 && wall_clock() >= next_checkpoint)
                    || (checkpoint_interval > 0 && (epoch + 1) % checkpoint_interval == 0);
                prefetch_next = pufferl->global_step + pufferl->klpo_slot_steps[ready_slot] < local_timesteps
                    && !train_stop_requested && !(stop_at > 0 && time(NULL) >= stop_at) && !save_due;
                pufferl->klpo_pending = prefetch_next;
            }
            double t0 = 0.0;
            if (prefetch_next) {
                t0 = rollout_start(pufferl, write_slot);
            }

            pufferl->global_step += pufferl->hypers.klpo
                ? pufferl->klpo_slot_steps[ready_slot] : batch_size;
            RolloutBuf train_src = rollout_time_view(&pufferl->rollouts,
                ready_slot * pufferl->hypers.horizon, pufferl->hypers.horizon);
            train_impl(pufferl, &train_src);

            if (prefetch_next) {
                rollout_finish(pufferl, t0);
                pufferl->async_ready_slot = 1 - ready_slot;
                pufferl->async_write_slot = 1 - write_slot;
            } else if (pufferl->hypers.klpo) {
                pufferl->async_boot = false;
            }
        } else {
            rollouts(pufferl);
            train_impl(pufferl, NULL);
        }

        train_heartbeat = wall_clock();

        bool finished = pufferl->hypers.klpo ? pufferl->global_step >= local_timesteps
            : epoch + 1 >= local_timesteps / batch_size;
        bool drained = !pufferl->hypers.klpo || !pufferl->klpo_pending;
        stopped = drained && (train_stop_requested || (stop_at > 0 && time(NULL) >= stop_at));
        char saved_checkpoint[4096] = {0};
        if (drained && (stopped || finished
                || (checkpoint_seconds > 0 && wall_clock() >= next_checkpoint)
                || (checkpoint_interval > 0
                && (epoch + 1) % checkpoint_interval == 0))) {
            next_checkpoint = wall_clock() + checkpoint_seconds;
            snprintf(saved_checkpoint, sizeof(saved_checkpoint),
                "%s/%016ld.bin", checkpoint_dir, pufferl->global_step);
            if (ctx->artifact_owner || use_selfplay) {
                puf_save_weights(pufferl, saved_checkpoint);
            }
            if (ctx->artifact_owner) {
                snprintf(final_checkpoint, sizeof(final_checkpoint),
                    "%s", saved_checkpoint);
            }
        }
        if (last_log.size && wall_clock()
                < pufferl->last_log_time + 0.6 && !finished
                && !saved_checkpoint[0]) {
            continue;
        }

        Dict new_log = {0};
        long global_step = pufferl->global_step;
        double now = wall_clock();
        double dt = now - pufferl->last_log_time;
        double sps = dt > 0 ? (double)(global_step -
            pufferl->last_log_step) / dt * pufferl->hypers.world_size : 0;
        pufferl->last_log_time = now;
        pufferl->last_log_step = global_step;

        dict_set(&new_log, "SPS", sps);
        dict_set(&new_log, "agent_steps", (double)global_step * pufferl->hypers.world_size);
        dict_set(&new_log, "uptime", now - pufferl->start_time);
        dict_set(&new_log, "epoch", (double)pufferl->epoch);
        dict_set(&new_log, "fresh_decisions", pufferl->collected_steps);
        dict_set(&new_log, "stopped", stopped);
        dict_set(&new_log, "pid", getpid());
        float current_gamma;
        cudaMemcpy(&current_gamma, pufferl->current_gamma, sizeof(float), cudaMemcpyDeviceToHost);
        dict_set(&new_log, "gamma", current_gamma);
        if (pufferl->hypers.klpo) {
            dict_set(&new_log, "klpo/complete_episodes", pufferl->klpo_episodes);
            dict_set(&new_log, "klpo/used_decisions", pufferl->klpo_decisions);
            dict_set(&new_log, "klpo/used_fraction", (double)pufferl->klpo_decisions / global_step);
            dict_set(&new_log, "klpo/pending_decisions", pufferl->collected_steps - global_step);
            dict_set(&new_log, "klpo/train_length", pufferl->train_rollouts.observations.shape[1]);
        }
        dict_set(&new_log, "learner_rows", pufferl->vec->policy_layout[1] * pufferl->vec->buffers);
        dict_set(&new_log, "policy_rows", pufferl->vec->total_agents);

        vec_log(pufferl->vec, &new_log, 1);
        DictItem* matches = dict_find(&new_log, "env/matches");
        double completed = dict_get(&new_log, "env/n");
        pufferl->completed_episodes += llround(matches ? matches->value * completed : completed);
        dict_set(&new_log, "episodes", pufferl->completed_episodes);

        // League results since the last log belong to the members loaded now,
        // so credit them before a new save or a redraw changes a slot.
        if (use_selfplay) {
            long step = global_step * pufferl->hypers.world_size;
            league_credit(&league, &new_log, step);
            double error;
            double elo = league_rating(&league, &error);
            if (saved_checkpoint[0]) {
                league_play(&league, pufferl, 0,
                    league_join(&league, saved_checkpoint, elo, false), step);
            }
            for (int s = 1; s < league.num_slots; s++) {
                if (league.redraw_steps > 0 && step - league.slot_step[s] >= league.redraw_steps) {
                    league_play(&league, pufferl, s, league_draw(&league, s, elo), step);
                }
            }
            dict_set(&new_log, "league/size", league.size);
            dict_set(&new_log, "league/elo", elo);
            dict_set(&new_log, "league/elo_se", error);
            for (int s = 0; s < league.num_slots; s++) {
                char key[64];
                snprintf(key, sizeof(key), "league/slot_%d_win_rate", s + 1);
                dict_set(&new_log, key, league_win_rate(&league.members[league.slot_member[s]]));
            }
        }
        if (saved_checkpoint[0] && save_state) {
            checkpoint::Save(saved_checkpoint, ini, pufferl, &league);
        }

        float losses_host[NUM_LOSSES];
        cudaMemcpy(losses_host, pufferl->losses, sizeof(losses_host),
            cudaMemcpyDeviceToHost);
        float inv_n = losses_host[LOSS_N] > 0 ? 1.0f / losses_host[LOSS_N] : 0.0f;
        for (int i = 0; i < LOSS_N; i++) {
            dict_set(&new_log, LOSS_NAMES[i], losses_host[i] * inv_n);
        }
        cudaMemset(pufferl->losses, 0, NUM_LOSSES * sizeof(float));

        log_util(pufferl, &new_log);

        float train_total = 0;
        for (int i = 0; i < NUM_PROF; i++) {
            if (PUF_BACKEND != PUF_GPU && !pufferl->hypers.profile
                    && (i == PROF_MODEL || i == PROF_COPY)) continue;
            float sec = pufferl->profile.accum[i] / 1000.0f;
            char key[256];
            snprintf(key, sizeof(key), "perf/%s", PROF_NAMES[i]);
            dict_set(&new_log, key, sec);
            if (i >= PROF_TRAIN_MISC) {
                train_total += sec;
            }
        }
        dict_set(&new_log, "perf/train", train_total);
        memset(pufferl->profile.accum, 0, sizeof(pufferl->profile.accum));

        // n=0 logs omit env/*; keep last complete-episode snapshot.
        int episodes = dict_get(&new_log, "env/n") > 0;
        if (ctx->artifact_owner) {
            puf_dashboard_print(ini, pufferl, &new_log, (int)pufferl->epoch);
            checkpoint::WriteMetrics(std::filesystem::path(checkpoint_dir) / "progress.ini", &new_log);
        }
        result.cost = dict_get(&new_log, "uptime");
        result.steps = dict_get(&new_log, "agent_steps");
        if (episodes || !last_log.size) {
            dict_clear(&last_log);
            dict_copy(&last_log, &new_log);
        } else {
            dict_set(&last_log, "uptime", result.cost);
            dict_set(&last_log, "agent_steps", result.steps);
        }
        // Wait until the objective appears; do not treat negative values as missing.
        if (episodes && dict_find(&new_log, target_key)) {
            puf_log_history_add(&log_history, &last_log);
        }
        dict_clear(&new_log);
        if (stopped) {
            break;
        }
    }
    if (stall_seconds > 0) {
        pthread_cancel(stall_watch);
        pthread_join(stall_watch, NULL);
    }
    if (ctx->world_size == 1) {
        signal(SIGINT, previous_int);
        signal(SIGTERM, previous_term);
    }

    // TrainResult curve: bin-mean over log_history (same as artifact metrics).
    DictItem* target = dict_find(&last_log, target_key);
    result.score = target ? (float)target->value : 0;

    int points = use_selfplay ? 1 : puf_ini_get(ini, "sweep", "downsample");
    assert(points >= 1 && points <= TRAIN_RESULT_MAX_POINTS
        && "sweep.downsample must be in [1, TRAIN_RESULT_MAX_POINTS]");
    result.points = points;

    if (log_history.size == 0 || points == 1) {
        result.scores[0] = result.score;
        result.costs[0] = result.cost;
        result.step_points[0] = result.steps;
    } else {
        double tmp[TRAIN_RESULT_MAX_POINTS];
        log_history_bin_mean(&log_history, target_key, points, tmp);
        for (int p = 0; p < points; p++) {
            result.scores[p] = (float)tmp[p];
        }
        log_history_bin_mean(&log_history, "uptime", points, tmp);
        for (int p = 0; p < points; p++) {
            result.costs[p] = (float)tmp[p];
        }
        log_history_bin_mean(&log_history, "agent_steps", points, tmp);
        for (int p = 0; p < points; p++) {
            result.step_points[p] = (float)tmp[p];
        }
        result.scores[points - 1] = result.score;
        result.costs[points - 1] = result.cost;
        result.step_points[points - 1] = result.steps;
    }

    long bot_games = !stopped && use_selfplay ? puf_ini_get(ini, "selfplay", "eval_bot_games") : 0;
    int max_opp = use_selfplay ? puf_ini_get(ini, "selfplay", "eval_pool_size") : 0;
    long pool_games = !stopped && use_selfplay ? puf_ini_get(ini, "selfplay", "eval_games") : 0;
    int bot_ladder = use_selfplay && bot_games > 0 && final_checkpoint[0];
    int pool_eval = !bot_ladder && use_selfplay && max_opp > 0
        && pool_games > 0 && final_checkpoint[0];
    long eval_episodes = stopped ? 0 : puf_ini_get(ini, "base", "eval_episodes");
    int eval_epoch = (int)pufferl->epoch;
    char eval_ckpt[4096] = {0};
    if (final_checkpoint[0]) {
        snprintf(eval_ckpt, sizeof(eval_ckpt), "%s", final_checkpoint);
    }
    // Close every rank before rank-0 eval. Eval on the live DP trainer leaves
    // child vec workers in BUF_RUNNING/BUF_WAITING while rank 0 waitpid()s
    // (and previously poisoned rank-0 CUDA graphs if children exited early).
    close_pufferl(pufferl);
    // Evaluation changes vector sizes and policy settings, not the training record.
    Ini* training_ini = ini;
    Ini eval_ini = {};
    eval_ini.num_sections = ini->num_sections;
    eval_ini.sections = (Dict*)calloc(eval_ini.num_sections, sizeof(Dict));
    for (int i = 0; i < eval_ini.num_sections; ++i) {
        dict_copy(&eval_ini.sections[i], &ini->sections[i]);
    }
    ini = &eval_ini;
    if (ctx->artifact_owner && !bot_ladder && !pool_eval && eval_episodes > 0
            && eval_ckpt[0]) {
        puf_ini_put(ini, "base.load_model_path", eval_ckpt);
        TrainContext eval_ctx = {
            .rank = 0,
            .world_size = 1,
            .gpu_id = ctx->gpu_id,
            .artifact_owner = 1,
            .nccl_id = NULL,
        };
        PuffeRL* ep = eval_make(ini, &eval_ctx, EVAL_SCORE, 0);
        EvalResult r = eval_loop(ini, ep, EVAL_SCORE, 1, 0, eval_episodes,
            &last_log, eval_epoch);
        result.score = result.scores[result.points - 1] = r.score;
        close_pufferl(ep);
    }

    char log_path[4096];
    snprintf(log_path, sizeof(log_path), "%s/%s.ini", log_dir, run_id);
    if (ctx->artifact_owner) {
        FILE* fp = fopen(log_path, "w");
        assert(fp && "failed to open log for writing");
        fprintf(fp, "# PufferLib log v1\n");
        puf_ini_write(fp, training_ini);
        fclose(fp);
    }

    // Final Protein point (points=1): bot ladder > pool match > train curve.
    if (bot_ladder && ctx->artifact_owner) {
        puf_ini_put(ini, "base.load_model_path", final_checkpoint);
        puf_ini_put(ini, "env.num_agents", "1");
        puf_ini_put(ini, "env.num_bots", "1");
        puf_ini_put(ini, "selfplay.enabled", "0");
        puf_ini_put(ini, "vec.num_policies", "1");
        puf_ini_put(ini, "vec.hist_policy_percent", "0");
        // [bot_eval] keys are [env] names (dr, not env.dr). Dotted keys break
        // sweep argv, which flattens as section.key and splits on the last dot.
        Dict* bot_eval = puf_ini_section(ini, "bot_eval", 1);
        for (int i = 0; i < bot_eval->size; i++) {
            DictItem* over = &bot_eval->items[i];
            char ek[PUF_DICT_MAX_KEY + 8];
            snprintf(ek, sizeof(ek), "env.%s", over->key);
            puf_ini_put(ini, ek, over->str);
        }
        // Fixed parallelism; ignore swept train total_agents. Each env plays
        // bot_games / ladder_envs games, so bots face a warmed-up kNN rather
        // than being re-measured cold once per env.
        char nbuf[32];
        long envs = puf_ini_get(ini, "selfplay", "eval_bot_envs");
        snprintf(nbuf, sizeof(nbuf), "%ld", envs);
        puf_ini_put(ini, "vec.total_agents", nbuf);
        long threads = puf_ini_get(ini, "selfplay", "eval_bot_threads");
        if (threads > 0) {
            snprintf(nbuf, sizeof(nbuf), "%ld", threads);
            puf_ini_put(ini, "vec.num_threads", nbuf);
        }
        double ladder[SELFPLAY_MAX_LADDER];
        int rungs = puf_ini_get_list(ini, "selfplay", "eval_bots", ladder,
            SELFPLAY_MAX_LADDER);
        // One PuffeRL for the whole ladder. close_pufferl frees nothing, so a
        // trainer per rung is a leak. Swap bot_policy and restart instead.
        PuffeRL* ep = eval_make(ini, ctx, EVAL_SCORE, 0);
        float sum = 0;
        for (int i = 0; i < rungs; i++) {
            if (PUF_BACKEND != PUF_GPU) {
                for (int e = 0; e < ep->vec->size; e++) {
                    puf_set_bot_policy(&ep->vec->envs[e], (int)ladder[i]);
                }
            }
            env_restart(ep);
            EvalResult r = eval_loop(ini, ep, EVAL_SCORE, 0, 0, bot_games, NULL, 0);
            sum += r.perf;
            printf("bot_eval policy=%d games=%d perf=%.4f\n",
                (int)ladder[i], r.games, r.perf);
        }
        close_pufferl(ep);
        result.score = result.scores[0] = sum / rungs;
        result.points = 1;
        result.costs[0] = result.cost;
        result.step_points[0] = result.steps;
        dict_set(&last_log, "selfplay/bot_ladder_perf", result.score);
        printf("bot_eval mean_perf=%.4f\n", result.score);
    } else if (pool_eval && ctx->artifact_owner) {
        puf_ini_put(ini, "base.load_model_path", final_checkpoint);
        TrainContext eval_ctx = {.world_size = 1, .artifact_owner = 1};
        int n_opp = 0;
        float sum = 0;
        for (int i = 0; i < league.size && n_opp < max_opp; i++) {
            if (strcmp(league.members[i].path, final_checkpoint) == 0) {
                continue;
            }
            puf_ini_put(ini, "base.load_enemy_model_path", league.members[i].path);
            PuffeRL* ep = eval_make(ini, &eval_ctx, EVAL_MATCH, 0);
            EvalResult r = eval_loop(ini, ep, EVAL_MATCH, 0, 0, pool_games, NULL, 0);
            close_pufferl(ep);
            sum += r.score;
            n_opp++;
            printf("selfplay_eval vs %s games=%d score=%.4f draw=%.4f\n",
                league.members[i].path, r.games, r.score, r.draw);
        }
        if (n_opp) {
            result.score = result.scores[0] = sum / n_opp;
            result.points = 1;
            result.costs[0] = result.cost;
            result.step_points[0] = result.steps;
            dict_set(&last_log, "selfplay/pool_score", result.score);
            printf("selfplay_eval mean_score=%.4f n=%d\n", result.score, n_opp);
        }
    }

    if (ctx->artifact_owner) {
        assert(log_history.size == 0 || dict_find(&last_log, target_key));
        puf_log_history_add(&log_history, &last_log);
        FILE* fp = fopen(log_path, "a");
        assert(fp && "failed to open log for writing");
        fprintf(fp, "\n[metrics]\n");

        // Last snapshot keys (train + selfplay eval overlays).
        if (log_history.size > 0) {
            int metric_points = points;
            double* out = (double*)calloc(metric_points, sizeof(double));
            Dict* key_src = &log_history.items[log_history.size - 1];
            for (int k = 0; k < key_src->size; k++) {
                const char* key = key_src->items[k].key;
                if (strncmp(key, "loss/", 5) == 0) {
                    continue;
                }
                log_history_bin_mean(&log_history, key, metric_points, out);
                fprintf(fp, "%s = ", key);
                for (int i = 0; i < metric_points; i++) {
                    fprintf(fp, "%s%.17g", i ? "," : "", out[i]);
                }
                fputc('\n', fp);
            }
            free(out);
        }
        fclose(fp);
    }
    for (int i = 0; i < log_history.size; i++) {
        dict_clear(&log_history.items[i]);
    }
    free(log_history.items);
    free(league.members);
    puf_ini_free(&eval_ini);
    return result;
}

// Fork DP workers before any CUDA/NCCL call (those start runtime threads;
// fork after that SIGSEGVs children and rank 0 hangs in ncclCommInitRank).
// Rank 0 generates the NCCL id after fork and pipes it. Sweep trials occupy
// contiguous GPU blocks; rank 0 owns the last GPU and writes TrainResult.
TrainResult launch_train(Ini* ini) {
    int mb = puf_ini_get(ini, "train", "minibatch_size");
    int horizon = puf_ini_get(ini, "train", "horizon");
    int agents = puf_ini_get(ini, "vec", "total_agents");
    int world_size = puf_ini_get(ini, "train", "gpus");
    int gpu_offset = puf_ini_get(ini, "base", "gpu_offset");
    assert(world_size >= 1 && "train.gpus must be >= 1");
    assert(horizon > 0 && mb % horizon == 0
        && "train.minibatch_size must be divisible by train.horizon");
    assert((long)mb <= (long)horizon * agents
        && "train.minibatch_size must be <= train.horizon * vec.total_agents");
    assert(agents % (mb / horizon) == 0
        && "vec.total_agents must be divisible by minibatch rows");
    assert(horizon % ADV_VEC_WIDTH == 0
        && "train.horizon must be a multiple of ADV_VEC_WIDTH (4 float / 8 bf16)");

    const char* run_id = puf_ini_get_str(ini, "base", "run_id");
    if (!run_id[0] || strcmp(run_id, "None") == 0) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%ld", (long)(1000.0 * wall_clock()));
        puf_ini_put(ini, "base.run_id", buf);
    }

    int nccl_pipe[2] = {-1, -1};
    if (world_size > 1) {
        assert(pipe(nccl_pipe) == 0 && "pipe failed");
    }

    int n_workers = world_size - 1;
    pid_t* pids = (pid_t*)calloc(n_workers, sizeof(pid_t));
    for (int rank = world_size - 1; rank >= 1; rank--) {
        pid_t pid = fork();
        assert(pid >= 0 && "fork failed");
        if (pid == 0) {
            close(nccl_pipe[1]);
            ncclUniqueId nccl_id;
            assert(read(nccl_pipe[0], &nccl_id, sizeof(nccl_id)) == (ssize_t)sizeof(nccl_id)
                && "failed to read ncclUniqueId");
            assert(freopen("/dev/null", "w", stdout) == stdout);
            TrainContext child = {
                .rank = rank,
                .world_size = world_size,
                .gpu_id = gpu_offset + rank - 1,
                .artifact_owner = 0,
                .nccl_id = &nccl_id,
            };
            run_train(ini, &child);
            // Rank 0 may still be in post-train eval. Stay alive until it
            // closes the pipe; exiting earlier aborts NCCL and poisons rank 0
            // CUDA graphs (cudaGraphLaunch fails in pufferl_forward).
            char b;
            ssize_t n = read(nccl_pipe[0], &b, 1);
            assert(n >= 0);
            close(nccl_pipe[0]);
            puf_ini_free(ini);
            exit(0);
        }
        pids[rank - 1] = pid;
    }

    ncclUniqueId nccl_id;
    ncclUniqueId* nccl_ptr = NULL;
    if (world_size > 1) {
        close(nccl_pipe[0]);
        ncclGetUniqueId(&nccl_id);
        for (int i = 0; i < n_workers; i++) {
            assert(write(nccl_pipe[1], &nccl_id, sizeof(nccl_id)) == (ssize_t)sizeof(nccl_id)
                && "failed to write ncclUniqueId");
        }
        nccl_ptr = &nccl_id;
    }

    TrainContext host = {
        .rank = 0,
        .world_size = world_size,
        .gpu_id = gpu_offset + world_size - 1,
        .artifact_owner = 1,
        .nccl_id = nccl_ptr,
    };
    TrainResult result = run_train(ini, &host);
    if (world_size > 1) {
        close(nccl_pipe[1]);
    }
    for (int i = 0; i < n_workers; i++) {
        int status = 0;
        waitpid(pids[i], &status, 0);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0
            && "train rank worker failed");
    }
    free(pids);

    // Sweep parent reads this over the pipe; CLI train ignores (result_fd=0).
    int result_fd = puf_ini_get(ini, "base", "result_fd");
    if (result_fd > 0) {
        assert(write(result_fd, &result, sizeof(result)) == sizeof(result));
        close(result_fd);
    }
    return result;
}

#ifdef PUFFERLIB_BUILD_MAIN
int main(int argc, char** argv) {
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
    if (argc < 2) {
        fprintf(stderr,
            "usage: %s train|eval|match|sweep [latest|MODEL.bin] [--headless] [--section.key=value ...]\n",
            argv[0]);
        exit(1);
    }
    const char* mode = argv[1];
    // Train forks DP workers; CUDA before that fork SIGSEGVs the children.
    if (strcmp(mode, "train") != 0) {
        int total_gpus = 0;
        assert(cudaGetDeviceCount(&total_gpus) == cudaSuccess && total_gpus >= 1
            && "no CUDA devices available");
    }
    int argi = 2;
    const char* model = NULL;
    if (strcmp(mode, "eval") == 0 && argi < argc && argv[argi][0] &&
            argv[argi][0] != '-' && strchr(argv[argi], '=') == NULL) {
        model = argv[argi++];
    }
    int headless = 0;
    char* ini_argv[argc > 0 ? (size_t)argc : 1];
    int ini_argc = 0;
    for (int i = argi; i < argc; i++) {
        if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
            continue;
        }
        ini_argv[ini_argc++] = argv[i];
    }
    Ini ini = {0};
    puf_ini_load_env(&ini, PUFFER_ENV_NAME, ini_argc, ini_argv);
    std::string resume = puf_ini_get_str(&ini, "base", "resume_training_state");
    if (resume != "None") {
        // The saved recipe overrides the current profile, which supplies only
        // keys added since the save; arguments still override both.
        puf_ini_free(&ini);
        ini = {};
        puf_ini_load_env(&ini, PUFFER_ENV_NAME, 0, NULL);
        puf_ini_load_file(&ini, (resume + "/config.ini").c_str());
        puf_ini_put(&ini, "base.run_id", "None");
        for (int i = 0; i < ini_argc; ++i) {
            puf_ini_apply_arg(&ini, "base", ini_argv[i], i);
        }
        checkpoint::Require(strcmp(puf_ini_get_str(&ini, "base", "env_name"),
            PUFFER_ENV_NAME) == 0, "checkpoint belongs to a different environment");
    }
    if (model) {
        puf_ini_put(&ini, "base.load_model_path", model);
    }
    TrainContext ctx = {.world_size = 1, .artifact_owner = 1};
    int render = !headless;

    if (strcmp(mode, "train") == 0) {
        launch_train(&ini);
    } else if (strcmp(mode, "sweep") == 0) {
        run_sweep(&ini, argv[0]);
    } else if (strcmp(mode, "eval") == 0) {
        run_eval(&ini, &ctx, EVAL_SCORE, 1, render);
    } else if (strcmp(mode, "match") == 0) {
        run_eval(&ini, &ctx, EVAL_MATCH, 1, render);
    } else {
        assert(0 && "unknown mode (train|eval|match|sweep)");
    }

    puf_ini_free(&ini);
    return 0;
}
#endif
