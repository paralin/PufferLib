#pragma once

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ini.h"
#include "raylib.h"
#ifdef PLATFORM_WEB
void puf_web_vsync(void);
#else
static void puf_web_vsync(void) {
}
#endif

typedef struct Env Env;
typedef struct Log Log;

typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    // An expert row, written with the observation. When expert_weight is
    // finite, the trainer executes expert_actions in place of its sample and
    // trains the learner to imitate them with that weight; weight 0 only
    // advances the recurrent state. NaN marks a free row.
    float* expert_weight;
    float* expert_actions;
    // Positive integer group ID for critic-free RLOO/GRPO bank branches; 0 for normal rows.
    float* group_id;
    int policy;
} Agent;

// Env backend identity. Trainer: if (PUF_BACKEND == PUF_GPU) — not #if.
// GPU env sources #define PUF_BACKEND PUF_GPU before including this header.
#define PUF_CPU 0
#define PUF_GPU 1
#ifndef PUF_BACKEND
#define PUF_BACKEND PUF_CPU
#endif

// Shared env API. CPU: per-env Env*. GPU: Env* is device batch base; step/reset
// run the full vector inside the env. puf_bind_stream / puf_vec_create are GPU
// create-path hooks (CPU builds get stubs in pufferl).
void puf_init(Env* env, Dict* kwargs);
void puf_reset(Env* env);
void puf_step(Env* env);
// CPU: host Env*. GPU: device batch base; implementation D2Hs what it needs and draws.
void puf_render(Env* env);
void puf_close(Env* env);
void puf_log(Log* log, Dict* out);
// Bot ladder writes this between rungs so one PuffeRL can eval a whole ladder.
// Default no-op; envs with scripted opponents #define PUF_HAS_BOT_POLICY and
// assign env->bot_policy.
#ifndef PUF_HAS_BOT_POLICY
static inline void puf_set_bot_policy(Env* env, int bot_policy) {
}
#endif

// One save of the learner's weights, with the layout and return units needed
// to run it: values estimate the gamma-discounted sum of rewards times
// reward_scale. weights is valid only during the call.
typedef struct PufLearnerSave {
    const float* weights;
    long count;
    int hidden_size, num_layers, layer_norm, value_bins;
    float value_min, value_max, reward_scale, gamma;
} PufLearnerSave;

// The trainer reports every save of the learner's weights, starting with its
// initial weights, from the training thread. Default no-op; envs that plan
// with the learner's network #define PUF_HAS_LEARNER_SAVES and define it.
#ifndef PUF_HAS_LEARNER_SAVES
static inline void puf_learner_saved(const PufLearnerSave* save) {
}
#endif

typedef uint16_t bf16;

static inline bf16 f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (uint16_t)(bits >> 16);
}

static inline float bf16_to_f32(bf16 b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#if defined(__AVX2__)
static inline void store_f32x8_as_bf16(bf16* dst, __m256 v) {
    __m256i vi = _mm256_srli_epi32(_mm256_castps_si256(v), 16);
    __m128i lo = _mm256_castsi256_si128(vi);
    __m128i hi = _mm256_extracti128_si256(vi, 1);
    _mm_storeu_si128((__m128i*)dst, _mm_packus_epi32(lo, hi));
}
#endif
