#pragma once

// Conditional controls use p(initial) p(final|initial) p(time|initial,final).
// Each group stores S + S*S + S*S*K logits; the environment supplies S and K.
// When aim_on_combat is enabled (for environments with at least 3 groups where
// groups 0, 1 are aim and group 2 is combat), groups 0 and 1 condition on
// combat's active action key k = (c_final != 0 ? c_final : c_init): k == 0 uses
// the base logits, and k in 1..S_c-1 adds a zero-initialized residual delta
// table appended after the base logits.
#ifdef PUF_CONDITIONAL_GROUPS
constexpr int kConditionalGroups[] = PUF_CONDITIONAL_GROUPS;
constexpr int kConditionalGroupCount = sizeof(kConditionalGroups) / sizeof(int);
constexpr int kConditionalTimes = PUF_CONDITIONAL_TIMES;
static_assert(NUM_ATNS == 3 * kConditionalGroupCount);

__host__ __device__ constexpr int ConditionalGroupWidth(int size) {
    return size + size * size * (1 + kConditionalTimes);
}

__host__ __device__ constexpr int ConditionalGroupOffset(int target) {
    constexpr int groups[] = PUF_CONDITIONAL_GROUPS;
    int offset = 0;
    for (int g = 0; g < target; ++g) {
        offset += ConditionalGroupWidth(groups[g]);
    }
    return offset;
}

__host__ __device__ constexpr int ConditionalBaseWidth() {
    constexpr int groups[] = PUF_CONDITIONAL_GROUPS;
    int width = 0;
    for (int size : groups) {
        width += ConditionalGroupWidth(size);
    }
    return width;
}

__host__ __device__ constexpr int ConditionalAimDeltaWidth() {
    constexpr int groups[] = PUF_CONDITIONAL_GROUPS;
    if (kConditionalGroupCount < 3) {
        return 0;
    }
    int aim_width = ConditionalGroupWidth(groups[0]) + ConditionalGroupWidth(groups[1]);
    return (groups[2] - 1) * aim_width;
}

__host__ __device__ constexpr int ConditionalWidth(bool aim_on_combat = false) {
    return ConditionalBaseWidth() + (aim_on_combat ? ConditionalAimDeltaWidth() : 0);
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

// ConditionalCombatKey maps combat's (initial, final) pair to the active combat
// action in 0..S_combat-1 (0 only when neutral throughout the window).
__device__ __forceinline__ int ConditionalCombatKey(int initial, int final) {
    return final != 0 ? final : initial;
}

// ConditionalAimTableOffset returns the logps/delta offset for aim group (0 or 1)
// under combat key k in 0..S_combat-1. k == 0 uses the base table; k >= 1 uses
// the residual delta block appended after ConditionalBaseWidth().
__device__ __forceinline__ int ConditionalAimTableOffset(int group, int key) {
    constexpr int w0 = ConditionalGroupWidth(kConditionalGroups[0]);
    constexpr int w1 = kConditionalGroupCount > 1
        ? ConditionalGroupWidth(kConditionalGroups[1]) : 0;
    if (key <= 0) {
        return group == 1 ? w0 : 0;
    }
    return ConditionalBaseWidth() + (key - 1) * (w0 + w1) + (group == 1 ? w0 : 0);
}

// ConditionalTableAdd writes normalized log probabilities for base + delta
// (or base alone when delta is null).
__device__ void ConditionalTableAdd(const precision_t* base, const precision_t* delta,
        float* logps, int n) {
    float maximum = -INFINITY;
    for (int i = 0; i < n; ++i) {
        float v = to_float(base[i]) + (delta ? to_float(delta[i]) : 0.0f);
        maximum = fmaxf(maximum, v);
    }
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        float v = to_float(base[i]) + (delta ? to_float(delta[i]) : 0.0f);
        sum += expf(v - maximum);
    }
    float normalizer = maximum + logf(sum);
    for (int i = 0; i < n; ++i) {
        float v = to_float(base[i]) + (delta ? to_float(delta[i]) : 0.0f);
        logps[i] = v - normalizer;
    }
}

// ConditionalTable writes normalized log probabilities for one table.
__device__ void ConditionalTable(const precision_t* logits, float* logps, int n) {
    ConditionalTableAdd(logits, nullptr, logps, n);
}

// ConditionalGroupLogProb caches all normalized tables for one group.
__device__ void ConditionalGroupLogProb(const precision_t* base, const precision_t* delta,
        float* logps, int size, bool dealias_time) {
    int final_base = size;
    int time_base = final_base + size * size;
    ConditionalTableAdd(base, delta, logps, size);
    for (int initial = 0; initial < size; ++initial) {
        int row = final_base + initial * size;
        ConditionalTableAdd(base + row, delta ? delta + row : nullptr, logps + row, size);
        for (int final = 0; final < size; ++final) {
            if (dealias_time && initial == final) {
                continue;
            }
            row = time_base + (initial * size + final) * kConditionalTimes;
            ConditionalTableAdd(base + row, delta ? delta + row : nullptr,
                logps + row, kConditionalTimes);
        }
    }
}

// ConditionalGroupScore scores one group's (initial, final, time) from cached tables.
__device__ float ConditionalGroupScore(const float* logps, int size,
        int initial, int final, int time, bool dealias_time) {
    int final_base = size;
    int time_base = final_base + size * size;
    float result = logps[initial] + logps[final_base + initial * size + final];
    if (!dealias_time || initial != final) {
        result += logps[time_base + (initial * size + final) * kConditionalTimes + time];
    }
    return result;
}

// ConditionalScore returns the log probability of a factor chain from cached tables.
__device__ float ConditionalScore(const float* logps, const float* actions,
        bool dealias_time = false, bool aim_on_combat = false) {
    float result = 0;
    int combat_key = (aim_on_combat && kConditionalGroupCount >= 3)
        ? ConditionalCombatKey((int)actions[6], (int)actions[7]) : 0;
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        int table_offset = (aim_on_combat && kConditionalGroupCount >= 3 && group < 2)
            ? ConditionalAimTableOffset(group, combat_key) : offset;
        result += ConditionalGroupScore(logps + table_offset, size,
            (int)actions[3 * group], (int)actions[3 * group + 1],
            (int)actions[3 * group + 2], dealias_time);
        offset += ConditionalGroupWidth(size);
    }
    return result;
}

// ConditionalLogProb caches every table and scores the sampled factor chain.
__device__ float ConditionalLogProb(const precision_t* logits,
        const float* actions, float* logps, bool dealias_time = false,
        bool aim_on_combat = false) {
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        ConditionalGroupLogProb(logits + offset, nullptr, logps + offset,
            size, dealias_time);
        offset += ConditionalGroupWidth(size);
    }
    if (aim_on_combat && kConditionalGroupCount >= 3) {
        int s0 = ConditionalGroupSize(0);
        int s1 = ConditionalGroupSize(1);
        int sc = ConditionalGroupSize(2);
        int w0 = ConditionalGroupWidth(s0);
        for (int key = 1; key < sc; ++key) {
            int off0 = ConditionalAimTableOffset(0, key);
            int off1 = ConditionalAimTableOffset(1, key);
            ConditionalGroupLogProb(logits, logits + off0, logps + off0, s0, dealias_time);
            ConditionalGroupLogProb(logits + w0, logits + off1, logps + off1, s1, dealias_time);
        }
    }
    return ConditionalScore(logps, actions, dealias_time, aim_on_combat);
}

// ConditionalDrawAdd samples one table (base + optional delta) and accumulates log mass.
__device__ int ConditionalDrawAdd(const precision_t* base, const precision_t* delta,
        int n, curandStatePhilox4_32_10_t* rng, float* logp) {
    constexpr int cache_size = ConditionalMaxGroup() > kConditionalTimes
        ? ConditionalMaxGroup() : kConditionalTimes;
    float cache[cache_size];
    ConditionalTableAdd(base, delta, cache, n);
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

// ConditionalDraw samples one table and accumulates its selected log mass.
__device__ int ConditionalDraw(const precision_t* logits, int n,
        curandStatePhilox4_32_10_t* rng, float* logp) {
    return ConditionalDrawAdd(logits, nullptr, n, rng, logp);
}

// ConditionalGroupSample samples (initial, final, time) for one group.
__device__ void ConditionalGroupSample(const precision_t* base, const precision_t* delta,
        int size, float* out_actions, curandStatePhilox4_32_10_t* rng,
        float* logp, bool dealias_time) {
    int initial = ConditionalDrawAdd(base, delta, size, rng, logp);
    int final_base = size;
    int final_row = final_base + initial * size;
    int final = ConditionalDrawAdd(base + final_row,
        delta ? delta + final_row : nullptr, size, rng, logp);
    int time_base = final_base + size * size;
    int time = 0;
    if (!dealias_time || initial != final) {
        int time_row = time_base + (initial * size + final) * kConditionalTimes;
        time = ConditionalDrawAdd(base + time_row,
            delta ? delta + time_row : nullptr, kConditionalTimes, rng, logp);
    }
    out_actions[0] = initial;
    out_actions[1] = final;
    out_actions[2] = time;
}

// ConditionalSample writes the complete factor chain and its log probability.
__device__ float ConditionalSample(const precision_t* logits, float* actions,
        curandStatePhilox4_32_10_t* rng, bool dealias_time = false,
        bool aim_on_combat = false) {
    float logp = 0;
    if (aim_on_combat && kConditionalGroupCount >= 3) {
        constexpr int off2 = ConditionalGroupOffset(2);
        int s2 = ConditionalGroupSize(2);
        ConditionalGroupSample(logits + off2, nullptr, s2, actions + 6,
            rng, &logp, dealias_time);
        int key = ConditionalCombatKey((int)actions[6], (int)actions[7]);
        int s0 = ConditionalGroupSize(0);
        int s1 = ConditionalGroupSize(1);
        int w0 = ConditionalGroupWidth(s0);
        const precision_t* delta0 = key > 0 ? logits + ConditionalAimTableOffset(0, key) : nullptr;
        const precision_t* delta1 = key > 0 ? logits + ConditionalAimTableOffset(1, key) : nullptr;
        ConditionalGroupSample(logits, delta0, s0, actions, rng, &logp, dealias_time);
        ConditionalGroupSample(logits + w0, delta1, s1, actions + 3, rng, &logp, dealias_time);
        int offset = off2 + ConditionalGroupWidth(s2);
        for (int group = 3; group < kConditionalGroupCount; ++group) {
            int size = ConditionalGroupSize(group);
            ConditionalGroupSample(logits + offset, nullptr, size,
                actions + 3 * group, rng, &logp, dealias_time);
            offset += ConditionalGroupWidth(size);
        }
        return logp;
    }
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        ConditionalGroupSample(logits + offset, nullptr, size,
            actions + 3 * group, rng, &logp, dealias_time);
        offset += ConditionalGroupWidth(size);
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

// ConditionalGroupGradient replaces one group's cached log probabilities with
// exact chain-rule gradients. When pair_extra_ent is non-null (size * size),
// pair_extra_ent[initial * size + final] adds downstream conditional entropy
// that depends on (initial, final) but not on time.
__device__ float ConditionalGroupGradient(float* glogps, int size,
        int selected_initial, int selected_final, int selected_time, float d_logp,
        int teacher_initial, int teacher_final, int teacher_time, float d_teacher,
        float d_entropy, bool dealias_time, const float* pair_extra_ent = nullptr) {
    int final_base = size;
    int time_base = final_base + size * size;
    float initial_entropy = ConditionalEntropy(glogps, size);
    float downstream[ConditionalMaxGroup()] = {};
    float expected_downstream = 0;
    for (int initial = 0; initial < size; ++initial) {
        float initial_probability = expf(glogps[initial]);
        int final_row = final_base + initial * size;
        float final_entropy = ConditionalEntropy(glogps + final_row, size);
        float time_entropies[ConditionalMaxGroup()] = {};
        float expected_time_entropy = 0;
        for (int final = 0; final < size; ++final) {
            float final_probability = expf(glogps[final_row + final]);
            int time_row = time_base + (initial * size + final) * kConditionalTimes;
            float extra = pair_extra_ent ? pair_extra_ent[initial * size + final] : 0.0f;
            if (dealias_time && initial == final) {
                time_entropies[final] = extra;
                expected_time_entropy += final_probability * extra;
                for (int time = 0; time < kConditionalTimes; ++time) {
                    glogps[time_row + time] = 0.0f;
                }
                continue;
            }
            float time_entropy = ConditionalEntropy(glogps + time_row, kConditionalTimes);
            time_entropies[final] = time_entropy + extra;
            expected_time_entropy += final_probability * time_entropies[final];
            float prefix = initial_probability * final_probability;
            for (int time = 0; time < kConditionalTimes; ++time) {
                float lp = glogps[time_row + time];
                float probability = expf(lp);
                float pg = ChainGradient(initial == selected_initial
                        && final == selected_final, time == selected_time, probability, d_logp)
                    + ChainGradient(initial == teacher_initial && final == teacher_final,
                        time == teacher_time, probability, d_teacher);
                glogps[time_row + time] = pg
                    + d_entropy * prefix * probability * (-time_entropy - lp);
            }
        }
        downstream[initial] = final_entropy + expected_time_entropy;
        expected_downstream += initial_probability * downstream[initial];
        for (int final = 0; final < size; ++final) {
            float lp = glogps[final_row + final];
            float probability = expf(lp);
            float pg = ChainGradient(initial == selected_initial,
                    final == selected_final, probability, d_logp)
                + ChainGradient(initial == teacher_initial,
                    final == teacher_final, probability, d_teacher);
            glogps[final_row + final] = pg + d_entropy * initial_probability * probability
                * (-final_entropy - lp + time_entropies[final] - expected_time_entropy);
        }
    }
    for (int initial = 0; initial < size; ++initial) {
        float lp = glogps[initial];
        float probability = expf(lp);
        glogps[initial] =
            ChainGradient(true, initial == selected_initial, probability, d_logp)
            + ChainGradient(true, initial == teacher_initial, probability, d_teacher)
            + d_entropy * probability * (-initial_entropy - lp
                + downstream[initial] - expected_downstream);
    }
    return initial_entropy + expected_downstream;
}

// ConditionalGradient replaces cached log probabilities with exact chain-rule
// gradients of d_logp times the log probability of actions, plus d_teacher
// times that of teacher when teacher is set. Entropy includes every
// conditional table, weighted by its prefix.
__device__ float ConditionalGradient(float* logps, const float* actions, float d_logp,
        const float* teacher, float d_teacher, float d_entropy,
        bool dealias_time = false, bool aim_on_combat = false) {
    if (aim_on_combat && kConditionalGroupCount >= 3) {
        constexpr int off2 = ConditionalGroupOffset(2);
        int s0 = ConditionalGroupSize(0);
        int s1 = ConditionalGroupSize(1);
        int s2 = ConditionalGroupSize(2);
        int w0 = ConditionalGroupWidth(s0);
        int w1 = ConditionalGroupWidth(s1);

        // Prefix probabilities P(K = k) for each combat key k in 0..s2-1.
        float key_prob[ConditionalMaxGroup()] = {};
        for (int ci = 0; ci < s2; ++ci) {
            float pi = expf(logps[off2 + ci]);
            int final_row = off2 + s2 + ci * s2;
            for (int cf = 0; cf < s2; ++cf) {
                float pf = expf(logps[final_row + cf]);
                key_prob[ConditionalCombatKey(ci, cf)] += pi * pf;
            }
        }

        int sel_key = ConditionalCombatKey((int)actions[6], (int)actions[7]);
        int tea_key = teacher ? ConditionalCombatKey((int)teacher[6], (int)teacher[7]) : -1;

        // Compute gradients and conditional entropies for aim groups (0 and 1)
        // under every combat key k.
        float aim_ent[ConditionalMaxGroup()] = {};
        for (int key = 0; key < s2; ++key) {
            float d_lp = (key == sel_key) ? d_logp : 0.0f;
            float d_tea = (teacher && key == tea_key) ? d_teacher : 0.0f;
            float d_ent = d_entropy * key_prob[key];
            int off0 = ConditionalAimTableOffset(0, key);
            int off1 = ConditionalAimTableOffset(1, key);
            float e0 = ConditionalGroupGradient(logps + off0, s0,
                (int)actions[0], (int)actions[1], (int)actions[2], d_lp,
                teacher ? (int)teacher[0] : -1, teacher ? (int)teacher[1] : -1,
                teacher ? (int)teacher[2] : -1, d_tea, d_ent, dealias_time);
            float e1 = ConditionalGroupGradient(logps + off1, s1,
                (int)actions[3], (int)actions[4], (int)actions[5], d_lp,
                teacher ? (int)teacher[3] : -1, teacher ? (int)teacher[4] : -1,
                teacher ? (int)teacher[5] : -1, d_tea, d_ent, dealias_time);
            aim_ent[key] = e0 + e1;
        }

        // Residual chain rule: logits(key) = base + delta[key] for key >= 1,
        // so base accumulates gradients from all keys 0..s2-1.
        for (int key = 1; key < s2; ++key) {
            int off0 = ConditionalAimTableOffset(0, key);
            int off1 = ConditionalAimTableOffset(1, key);
            for (int j = 0; j < w0; ++j) {
                logps[j] += logps[off0 + j];
            }
            for (int j = 0; j < w1; ++j) {
                logps[w0 + j] += logps[off1 + j];
            }
        }

        // Combat group gradient includes downstream aim entropy per (ci, cf).
        float pair_extra[ConditionalMaxGroup() * ConditionalMaxGroup()] = {};
        for (int ci = 0; ci < s2; ++ci) {
            for (int cf = 0; cf < s2; ++cf) {
                pair_extra[ci * s2 + cf] = aim_ent[ConditionalCombatKey(ci, cf)];
            }
        }
        float total_entropy = ConditionalGroupGradient(logps + off2, s2,
            (int)actions[6], (int)actions[7], (int)actions[8], d_logp,
            teacher ? (int)teacher[6] : -1, teacher ? (int)teacher[7] : -1,
            teacher ? (int)teacher[8] : -1, d_teacher, d_entropy, dealias_time,
            pair_extra);

        // Remaining independent groups (jump, taunt, ...).
        int offset = off2 + ConditionalGroupWidth(s2);
        for (int group = 3; group < kConditionalGroupCount; ++group) {
            int size = ConditionalGroupSize(group);
            total_entropy += ConditionalGroupGradient(logps + offset, size,
                (int)actions[3 * group], (int)actions[3 * group + 1],
                (int)actions[3 * group + 2], d_logp,
                teacher ? (int)teacher[3 * group] : -1,
                teacher ? (int)teacher[3 * group + 1] : -1,
                teacher ? (int)teacher[3 * group + 2] : -1,
                d_teacher, d_entropy, dealias_time);
            offset += ConditionalGroupWidth(size);
        }
        return total_entropy;
    }

    float total_entropy = 0;
    int offset = 0;
    for (int group = 0; group < kConditionalGroupCount; ++group) {
        int size = ConditionalGroupSize(group);
        total_entropy += ConditionalGroupGradient(logps + offset, size,
            (int)actions[3 * group], (int)actions[3 * group + 1],
            (int)actions[3 * group + 2], d_logp,
            teacher ? (int)teacher[3 * group] : -1,
            teacher ? (int)teacher[3 * group + 1] : -1,
            teacher ? (int)teacher[3 * group + 2] : -1,
            d_teacher, d_entropy, dealias_time);
        offset += ConditionalGroupWidth(size);
    }
    return total_entropy;
}
#endif
