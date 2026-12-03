#pragma once

// Conditional controls use p(initial) p(final|initial) p(time|initial,final).
// Each group stores S + S*S + S*S*K logits; the environment supplies S and K.
#ifdef PUF_CONDITIONAL_GROUPS
constexpr int kConditionalGroups[] = PUF_CONDITIONAL_GROUPS;
constexpr int kConditionalGroupCount = sizeof(kConditionalGroups) / sizeof(int);
constexpr int kConditionalTimes = PUF_CONDITIONAL_TIMES;
static_assert(NUM_ATNS == 3 * kConditionalGroupCount);

__host__ __device__ constexpr int ConditionalWidth() {
    constexpr int groups[] = PUF_CONDITIONAL_GROUPS;
    int width = 0;
    for (int size : groups) {
        width += size + size * size * (1 + kConditionalTimes);
    }
    return width;
}

__host__ __device__ constexpr int ConditionalMaxGroup() {
    constexpr int groups[] = PUF_CONDITIONAL_GROUPS;
    int maximum = 0;
    for (int size : groups) {
        maximum = size > maximum ? size : maximum;
    }
    return maximum;
}

// ConditionalGroupSize returns an environment-defined control alphabet size.
__device__ int ConditionalGroupSize(int group) {
    constexpr int sizes[] = PUF_CONDITIONAL_GROUPS;
    return sizes[group];
}

// ConditionalTable writes normalized log probabilities for one table.
__device__ void ConditionalTable(const precision_t* logits, float* logps, int n) {
    float maximum = -INFINITY;
    for (int i = 0; i < n; ++i) {
        maximum = fmaxf(maximum, to_float(logits[i]));
    }
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += expf(to_float(logits[i]) - maximum);
    }
    float normalizer = maximum + logf(sum);
    for (int i = 0; i < n; ++i) {
        logps[i] = to_float(logits[i]) - normalizer;
    }
}

// ConditionalScore returns the log probability of a factor chain from cached tables.
__device__ float ConditionalScore(const float* logps, const float* actions,
        bool dealias_time = false) {
    float result = 0;
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        int final_base = offset + size;
        int time_base = final_base + size * size;
        int initial = (int)actions[3 * group];
        int final = (int)actions[3 * group + 1];
        int time = (int)actions[3 * group + 2];
        result += logps[offset + initial] + logps[final_base + initial * size + final];
        if (!dealias_time || initial != final) {
            result += logps[time_base + (initial * size + final) * kConditionalTimes + time];
        }
        offset = time_base + size * size * kConditionalTimes;
    }
    return result;
}

// ConditionalLogProb caches every table and scores the sampled factor chain.
__device__ float ConditionalLogProb(const precision_t* logits,
        const float* actions, float* logps, bool dealias_time = false) {
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        int final_base = offset + size;
        int time_base = final_base + size * size;
        ConditionalTable(logits + offset, logps + offset, size);
        for (int initial = 0; initial < size; ++initial) {
            int row = final_base + initial * size;
            ConditionalTable(logits + row, logps + row, size);
            for (int final = 0; final < size; ++final) {
                if (dealias_time && initial == final) {
                    continue;
                }
                row = time_base + (initial * size + final) * kConditionalTimes;
                ConditionalTable(logits + row, logps + row, kConditionalTimes);
            }
        }
        offset = time_base + size * size * kConditionalTimes;
    }
    return ConditionalScore(logps, actions, dealias_time);
}

// ConditionalDraw samples one table and accumulates its selected log mass.
__device__ int ConditionalDraw(const precision_t* logits, int n,
        curandStatePhilox4_32_10_t* rng, float* logp) {
    constexpr int cache_size = ConditionalMaxGroup() > kConditionalTimes
        ? ConditionalMaxGroup() : kConditionalTimes;
    float cache[cache_size];
    ConditionalTable(logits, cache, n);
    float draw = curand_uniform(rng);
    float cumulative = 0;
    int selected = n - 1;
    for (int i = 0; i < n; ++i) {
        cumulative += expf(cache[i]);
        if (draw < cumulative) {
            selected = i;
            break;
        }
    }
    *logp += cache[selected];
    return selected;
}

// ConditionalSample writes the complete factor chain and its log probability.
__device__ float ConditionalSample(const precision_t* logits, float* actions,
        curandStatePhilox4_32_10_t* rng, bool dealias_time = false) {
    float logp = 0;
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        int initial = ConditionalDraw(logits + offset, size, rng, &logp);
        int final_base = offset + size;
        int final = ConditionalDraw(logits + final_base + initial * size, size, rng, &logp);
        int time_base = final_base + size * size;
        int time = 0;
        if (!dealias_time || initial != final) {
            time = ConditionalDraw(logits + time_base + (initial * size + final)
                * kConditionalTimes, kConditionalTimes, rng, &logp);
        }
        actions[3 * group] = initial;
        actions[3 * group + 1] = final;
        actions[3 * group + 2] = time;
        offset = time_base + size * size * kConditionalTimes;
    }
    return logp;
}

// ConditionalEntropy returns the entropy of one normalized categorical table.
__device__ float ConditionalEntropy(const float* logps, int size) {
    float result = 0;
    for (int i = 0; i < size; ++i) {
        result -= expf(logps[i]) * logps[i];
    }
    return result;
}

// ChainGradient is d times the derivative of one chain's log probability with
// respect to a table logit. Tables off the chain's path contribute nothing.
__device__ float ChainGradient(bool on_path, bool selected, float probability, float d) {
    return on_path ? d * ((selected ? 1.0f : 0.0f) - probability) : 0.0f;
}

// ConditionalGradient replaces cached log probabilities with exact chain-rule
// gradients of d_logp times the log probability of actions, plus d_teacher
// times that of teacher when teacher is set. Entropy includes every
// conditional table, weighted by its prefix.
__device__ float ConditionalGradient(float* logps, const float* actions, float d_logp,
        const float* teacher, float d_teacher, float d_entropy,
        bool dealias_time = false) {
    float total_entropy = 0;
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        int selected_initial = (int)actions[3 * group];
        int selected_final = (int)actions[3 * group + 1];
        int selected_time = (int)actions[3 * group + 2];
        int teacher_initial = teacher ? (int)teacher[3 * group] : -1;
        int teacher_final = teacher ? (int)teacher[3 * group + 1] : -1;
        int teacher_time = teacher ? (int)teacher[3 * group + 2] : -1;
        int final_base = offset + size;
        int time_base = final_base + size * size;
        float initial_entropy = ConditionalEntropy(logps + offset, size);
        float downstream[ConditionalMaxGroup()] = {};
        float expected_downstream = 0;
        for (int initial = 0; initial < size; ++initial) {
            float initial_probability = expf(logps[offset + initial]);
            int final_row = final_base + initial * size;
            float final_entropy = ConditionalEntropy(logps + final_row, size);
            float time_entropies[ConditionalMaxGroup()] = {};
            float expected_time_entropy = 0;
            for (int final = 0; final < size; ++final) {
                float final_probability = expf(logps[final_row + final]);
                int time_row = time_base + (initial * size + final) * kConditionalTimes;
                if (dealias_time && initial == final) {
                    time_entropies[final] = 0.0f;
                    for (int time = 0; time < kConditionalTimes; ++time) {
                        logps[time_row + time] = 0.0f;
                    }
                    continue;
                }
                float time_entropy = ConditionalEntropy(logps + time_row, kConditionalTimes);
                time_entropies[final] = time_entropy;
                expected_time_entropy += final_probability * time_entropy;
                float prefix = initial_probability * final_probability;
                for (int time = 0; time < kConditionalTimes; ++time) {
                    float lp = logps[time_row + time];
                    float probability = expf(lp);
                    float pg = ChainGradient(initial == selected_initial
                            && final == selected_final, time == selected_time, probability, d_logp)
                        + ChainGradient(initial == teacher_initial && final == teacher_final,
                            time == teacher_time, probability, d_teacher);
                    logps[time_row + time] = pg
                        + d_entropy * prefix * probability * (-time_entropy - lp);
                }
            }
            downstream[initial] = final_entropy + expected_time_entropy;
            expected_downstream += initial_probability * downstream[initial];
            for (int final = 0; final < size; ++final) {
                float lp = logps[final_row + final];
                float probability = expf(lp);
                float pg = ChainGradient(initial == selected_initial,
                        final == selected_final, probability, d_logp)
                    + ChainGradient(initial == teacher_initial,
                        final == teacher_final, probability, d_teacher);
                logps[final_row + final] = pg + d_entropy * initial_probability * probability
                    * (-final_entropy - lp + time_entropies[final] - expected_time_entropy);
            }
        }
        total_entropy += initial_entropy + expected_downstream;
        for (int initial = 0; initial < size; ++initial) {
            float lp = logps[offset + initial];
            float probability = expf(lp);
            logps[offset + initial] =
                ChainGradient(true, initial == selected_initial, probability, d_logp)
                + ChainGradient(true, initial == teacher_initial, probability, d_teacher)
                + d_entropy * probability * (-initial_entropy - lp
                    + downstream[initial] - expected_downstream);
        }
        offset = time_base + size * size * kConditionalTimes;
    }
    return total_entropy;
}
#endif
