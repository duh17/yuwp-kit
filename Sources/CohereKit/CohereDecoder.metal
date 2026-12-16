// Cohere Transcribe 2 — Transformer decoder Metal 4 kernels: the one-token step
// and the prompt prefill.
//
// Port of `CohereDecoderKernels` (Yuwp) with per-row symmetric int8 weights
// (`CohereInt8RowQuantizer`): one float32 scale per row, hoisted out of the K loop.
//
// Numerics: products accumulate in float32 and round once to bfloat16, with the
// residual sum inside that rounding. The step's normalized products multiply
// `x * norm_w` in float32 and apply the uniform RMS factor after the sum
// (single-pass streaming RMSNorm); the LM head argmax skips that positive factor,
// which leaves the logits' order unchanged. Per-head QK RMSNorm and SwiGLU keep
// the reference's intermediate bfloat16 roundings. The prefill's row RMSNorm
// rounds as MLX's `rms_norm` does (`round(w * round(x * inv))`), as Yuwp's
// prefill does.
//
// The int8 matvec and prefill products, single-pass streaming RMSNorm, attention
// routine and fused-norm products are adapted from cohere-metal
// (https://github.com/BradleyFarquharson/cohere-metal, commits 4b6b50d and
// 03ee5b8c0597c8bd414875944ddacbac96985d58):
//
//   MIT License
//
//   Copyright (c) 2026 Bradley Farquharson
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.

#include <metal_stdlib>
using namespace metal;

// Function constants for decoder kernel specialization.
constant int FC_K [[function_constant(0)]];
constant int FC_N [[function_constant(1)]];
constant bool FC_HAS_RES [[function_constant(2)]];
constant int FC_HQ [[function_constant(4)]];
constant int FC_HKV [[function_constant(5)]];
constant int FC_D [[function_constant(6)]];
constant int FC_L [[function_constant(7)]];
constant float FC_EPS [[function_constant(8)]];
constant float FC_LOG2_BASE [[function_constant(9)]];
// The scoring variant of the argmax kernel also writes each threadgroup's
// `(logit max, sum of exp(logit - max), RMS factor)`, the logits with the RMS factor
// applied, from which the host reads the chosen token's log-probability.
constant bool FC_SCORE [[function_constant(10)]];
constant bool COHERE_SCORE = is_function_constant_defined(FC_SCORE) && FC_SCORE;
// The biased variant of the argmax kernel applies the RMS factor before adding
// the sparse `(token, bonus)` bias list produced by `cohere_dec_bias_step`.
constant bool FC_BIAS [[function_constant(11)]];
constant bool COHERE_BIAS = is_function_constant_defined(FC_BIAS) && FC_BIAS;

constant uint COHERE_BIAS_MAX_ACTIVE = 64;
constant uint COHERE_BIAS_MAX_PHRASES = 128;

struct CohereBiasNode {
    uint32_t token_and_count;
    uint32_t child_start;
    float cum_bonus;
    float last_terminal_bonus;
    uint4 phrase_mask;
    uint4 terminal_mask;
};

struct CohereBiasParams {
    uint32_t eos_token_id;
    uint32_t cooldown_steps;
    uint32_t has_input_token;
    uint32_t max_entries;
};

struct CohereBiasEntry {
    uint32_t token;
    float bonus;
};

struct CohereBiasListHeader {
    uint32_t count;
    uint32_t _pad;
};

struct CohereBiasState {
    uint32_t step;
    uint32_t active_count;
    uint32_t active_nodes[COHERE_BIAS_MAX_ACTIVE];
    uint32_t cooldown_until[COHERE_BIAS_MAX_PHRASES];
};

constant float COHERE_LOG2E = 1.4426950408889634f;
constant int COHERE_ATTN_NSG = 32;

inline float dec_round_bf(float x) {
    return static_cast<float>(static_cast<bfloat>(x));
}

// MLX's `Sigmoid` (mlx/backend/metal/kernels/unary_ops.h), rounded to bfloat.
inline float dec_sigmoid_bf(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return dec_round_bf(x < 0.0f ? y : 1.0f - y);
}

// 16 int8 weights (one `uint4`) dotted with 16 activations.
inline float dec_q8_dot16(uint4 q, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1)
         + dot(float4(as_type<char4>(q.z)), x2) + dot(float4(as_type<char4>(q.w)), x3);
}

// One simdgroup's int8 product of `row` (and with `PAIRED`, of row `FC_N + row`)
// with `x`: each lane streams 16 weights per pass, `x` scaled by `norm_w` in float32
// with `NORM`, and the squares of `x` summed into `ss` with `SS`. Unscaled: the
// caller applies the row scale (and the RMS factor) after the simdgroup sum.
template <bool NORM, bool SS, bool PAIRED>
inline void dec_q8_rows(
    const device uint4* w,
    const device bfloat* x,
    const device bfloat* norm_w,
    int row,
    uint lane,
    thread float& acc,
    thread float& acc2,
    thread float& ss
) {
    const int K16 = FC_K / 16;
    const int iters = K16 / 32;
    for (int it = 0; it < iters; ++it) {
        const int k16 = it * 32 + int(lane);
        const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + k16 * 16);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        if (SS) ss += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
        if (NORM) {
            const device vec<bfloat, 4>* nwp = (const device vec<bfloat, 4>*)(norm_w + k16 * 16);
            x0 *= float4(nwp[0]); x1 *= float4(nwp[1]); x2 *= float4(nwp[2]); x3 *= float4(nwp[3]);
        }
        acc += dec_q8_dot16(w[size_t(row) * K16 + k16], x0, x1, x2, x3);
        if (PAIRED) acc2 += dec_q8_dot16(w[size_t(FC_N + row) * K16 + k16], x0, x1, x2, x3);
    }
}

inline float dec_rms_inv(float ss) {
    return metal::precise::rsqrt(simd_sum(ss) / float(FC_K) + FC_EPS);
}

// MARK: - Step products (1 row per simdgroup)

kernel void cohere_dec_norm_matvec_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const int row = int(tgid * sgs + sgitg);
    if (row >= FC_N) return;
    float acc = 0.0f, acc2 = 0.0f, ss = 0.0f;
    dec_q8_rows<true, true, false>(w, x, norm_w, row, lane, acc, acc2, ss);
    const float inv = dec_rms_inv(ss);
    acc = simd_sum(acc) * inv * scales[row];
    if (lane == 0) y[row] = static_cast<bfloat>(acc);
}

kernel void cohere_dec_embed_norm_matvec_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* table [[buffer(2)]],
    const device uint32_t* token [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    device bfloat* x_out [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const int row = int(tgid * sgs + sgitg);
    if (row >= FC_N) return;
    const uint id = 0xFFFFu - (token[0] & 0xFFFFu);
    const device bfloat* src = table + size_t(id) * FC_K;
    if (row == 0) {
        for (int i = int(lane); i < FC_K; i += 32) x_out[i] = src[i];
    }
    float acc = 0.0f, acc2 = 0.0f, ss = 0.0f;
    dec_q8_rows<true, true, false>(w, src, norm_w, row, lane, acc, acc2, ss);
    const float inv = dec_rms_inv(ss);
    acc = simd_sum(acc) * inv * scales[row];
    if (lane == 0) y[row] = static_cast<bfloat>(acc);
}

kernel void cohere_dec_matvec_residual_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* res [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const int row = int(tgid * sgs + sgitg);
    if (row >= FC_N) return;
    float acc = 0.0f, acc2 = 0.0f, ss = 0.0f;
    dec_q8_rows<false, false, false>(w, x, x, row, lane, acc, acc2, ss);
    acc = simd_sum(acc) * scales[row];
    if (lane == 0) y[row] = static_cast<bfloat>(float(res[row]) + acc);
}

kernel void cohere_dec_norm_matvec_swiglu_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const int row = int(tgid * sgs + sgitg);
    if (row >= FC_N) return;
    float acc = 0.0f, acc2 = 0.0f, ss = 0.0f;
    dec_q8_rows<true, true, true>(w, x, norm_w, row, lane, acc, acc2, ss);
    const float inv = dec_rms_inv(ss);
    acc = simd_sum(acc) * inv * scales[row];
    acc2 = simd_sum(acc2) * inv * scales[FC_N + row];
    if (lane == 0) {
        // silu(gate) * up with the reference's roundings: gate and up as stored,
        // the sigmoid, the product with the gate, the product with up.
        const float g = dec_round_bf(acc);
        const float u = dec_round_bf(acc2);
        const float s = dec_round_bf(1.0f / (1.0f + metal::exp(-g)));
        y[row] = static_cast<bfloat>(dec_round_bf(g * s) * u);
    }
}

inline float dec_bias_lookup(
    const device CohereBiasListHeader* header,
    const device CohereBiasEntry* entries,
    uint token
) {
    const uint count = header->count;
    if (count == 0) return 0.0f;
    if (token < entries[0].token || token > entries[count - 1].token) return 0.0f;
    uint lo = 0, hi = count;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const uint mid_tok = entries[mid].token;
        if (mid_tok < token) {
            lo = mid + 1;
        } else if (mid_tok > token) {
            hi = mid;
        } else {
            return entries[mid].bonus;
        }
    }
    return 0.0f;
}

inline uint4 dec_bias_active_mask(const device uint32_t* cooldown_until, uint step) {
    uint4 mask = uint4(0);
    for (uint w = 0; w < 4; ++w) {
        uint word = 0;
        for (uint b = 0; b < 32; ++b) {
            if (cooldown_until[w * 32 + b] <= step) {
                word |= (1u << b);
            }
        }
        mask[w] = word;
    }
    return mask;
}

inline uint dec_bias_find_child(const device CohereBiasNode* nodes, uint node_idx, uint token) {
    const CohereBiasNode node = nodes[node_idx];
    const uint count = node.token_and_count >> 16;
    if (count == 0) return 0;
    uint lo = node.child_start;
    uint hi = lo + count;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const uint mid_tok = nodes[mid].token_and_count & 0xFFFFu;
        if (mid_tok < token) {
            lo = mid + 1;
        } else if (mid_tok > token) {
            hi = mid;
        } else {
            return mid;
        }
    }
    return 0;
}

inline void dec_bias_append_unique(thread uint* list, thread uint& count, uint value) {
    for (uint i = 0; i < count; ++i) {
        if (list[i] == value) return;
    }
    if (count < COHERE_BIAS_MAX_ACTIVE) {
        list[count++] = value;
    }
}

inline void dec_bias_upsert_sorted(
    device CohereBiasEntry* entries,
    thread uint& count,
    uint max_entries,
    uint token,
    float bonus
) {
    if (bonus <= 0.0f) return;
    uint lo = 0, hi = count;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if (entries[mid].token < token) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < count && entries[lo].token == token) {
        entries[lo].bonus = max(entries[lo].bonus, bonus);
        return;
    }
    if (count >= max_entries) return;
    for (uint i = count; i > lo; --i) {
        entries[i] = entries[i - 1];
    }
    entries[lo].token = token;
    entries[lo].bonus = bonus;
    count += 1;
}

// Advances the GPU prefix-tree bias state by the previously chosen token (when
// `params.has_input_token != 0`) and writes a sorted sparse `(token, bonus)` list
// for all eligible children of the root and active nodes, plus `eos_token_id` with
// the best active-child bonus (never a root-only bonus).
// Dispatched as a single 1-thread threadgroup right before `cohere_dec_norm_matvec_argmax_q8`.
kernel void cohere_dec_bias_step(
    const device CohereBiasNode* nodes [[buffer(0)]],
    device CohereBiasState* state [[buffer(1)]],
    const device uint32_t* input_token [[buffer(2)]],
    device CohereBiasListHeader* out_header [[buffer(3)]],
    device CohereBiasEntry* out_entries [[buffer(4)]],
    constant CohereBiasParams& params [[buffer(5)]]
) {
    uint step = state->step;
    const uint4 pre_active = dec_bias_active_mask(state->cooldown_until, step);

    uint next_active[COHERE_BIAS_MAX_ACTIVE];
    uint next_count = 0;

    const CohereBiasNode root = nodes[0];
    const uint root_children = root.token_and_count >> 16;
    const uint root_children_end = root.child_start + root_children;

    if (params.has_input_token != 0) {
        const uint chosen = 0xFFFFu - (input_token[0] & 0xFFFFu);
        step += 1;
        state->step = step;

        uint4 completed = uint4(0);
        uint4 advanced_phrases = uint4(0);
        uint4 abandoned_phrases = uint4(0);
        const uint prev_count = min(state->active_count, COHERE_BIAS_MAX_ACTIVE);
        for (uint i = 0; i < prev_count; ++i) {
            const uint node_idx = state->active_nodes[i];
            const uint child_idx = dec_bias_find_child(nodes, node_idx, chosen);
            if (child_idx != 0) {
                const CohereBiasNode child = nodes[child_idx];
                if (any((child.phrase_mask & pre_active) != uint4(0))) {
                    completed |= (child.terminal_mask & pre_active);
                    advanced_phrases |= (child.phrase_mask & pre_active);
                    dec_bias_append_unique(next_active, next_count, child_idx);
                }
            } else {
                const CohereBiasNode prev_node = nodes[node_idx];
                const bool is_non_terminal = all(prev_node.terminal_mask == uint4(0));
                const bool is_deep = (node_idx >= root_children_end);
                const bool is_repeat = ((prev_node.token_and_count & 0xFFFFu) == chosen);
                if (is_non_terminal && (is_deep || is_repeat)) {
                    abandoned_phrases |= (prev_node.phrase_mask & pre_active);
                }
            }
        }
        const uint4 abandoned_cooldown = abandoned_phrases & ~advanced_phrases;
        const uint4 root_eligible = pre_active & ~(completed | abandoned_cooldown);
        const uint root_child = dec_bias_find_child(nodes, 0, chosen);
        if (root_child != 0) {
            const CohereBiasNode child = nodes[root_child];
            if (any((child.phrase_mask & root_eligible) != uint4(0))) {
                completed |= (child.terminal_mask & root_eligible);
                dec_bias_append_unique(next_active, next_count, root_child);
            }
        }
        const uint4 all_cooldown = completed | abandoned_cooldown;
        if (params.cooldown_steps > 0 && any(all_cooldown != uint4(0))) {
            for (uint w = 0; w < 4; ++w) {
                uint bits = all_cooldown[w];
                while (bits != 0) {
                    const uint bit = ctz(bits);
                    const uint phrase_idx = w * 32 + bit;
                    state->cooldown_until[phrase_idx] = step + params.cooldown_steps;
                    bits &= bits - 1;
                }
            }
        }
    }

    const uint4 active_mask = dec_bias_active_mask(state->cooldown_until, step);

    uint kept = 0;
    for (uint i = 0; i < next_count; ++i) {
        const uint idx = next_active[i];
        const CohereBiasNode n = nodes[idx];
        const uint child_count = n.token_and_count >> 16;
        if (child_count > 0 && any((n.phrase_mask & active_mask) != uint4(0))) {
            state->active_nodes[kept++] = idx;
        }
    }
    state->active_count = kept;

    uint out_count = 0;
    float max_bonus = 0.0f;

    for (uint i = 0; i < root_children; ++i) {
        const CohereBiasNode child = nodes[root.child_start + i];
        if (any((child.phrase_mask & active_mask) != uint4(0)) && child.cum_bonus > 0.0f) {
            if (out_count < params.max_entries) {
                out_entries[out_count].token = child.token_and_count & 0xFFFFu;
                out_entries[out_count].bonus = child.cum_bonus;
                out_count += 1;
            }
        }
    }

    for (uint a = 0; a < kept; ++a) {
        const CohereBiasNode parent = nodes[state->active_nodes[a]];
        const uint p_children = parent.token_and_count >> 16;
        for (uint i = 0; i < p_children; ++i) {
            const CohereBiasNode child = nodes[parent.child_start + i];
            if (any((child.phrase_mask & active_mask) != uint4(0))) {
                const float bonus = child.cum_bonus - parent.last_terminal_bonus;
                if (bonus > 0.0f) {
                    dec_bias_upsert_sorted(
                        out_entries,
                        out_count,
                        params.max_entries,
                        child.token_and_count & 0xFFFFu,
                        bonus
                    );
                    max_bonus = max(max_bonus, bonus);
                }
            }
        }
    }

    if (max_bonus > 0.0f) {
        dec_bias_upsert_sorted(out_entries, out_count, params.max_entries, params.eos_token_id, max_bonus);
    }

    out_header->count = out_count;
}

// The final norm, the tied LM head and the argmax: each logit (without the
// uniform positive RMS factor, unless `COHERE_BIAS` adds true-nat bonuses) rounded
// to bfloat16 and packed above its inverted row, so `max` picks the larger logit
// and, on a tie, the lower id. A row whose `suppressed` byte is set never competes,
// and leaves the scoring sums too. With `COHERE_BIAS`, the bias is added to the
// scaled accumulator before the single bfloat16 rounding, so an unbonused row
// ranks exactly as it does in the plain kernel. The scoring sums stay on the
// unbiased logits; the chosen row's unbiased logit is written for the host.
kernel void cohere_dec_norm_matvec_argmax_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    device atomic_uint* y [[buffer(4)]],
    device float4* score_partials [[buffer(5), function_constant(COHERE_SCORE)]],
    const device uchar* suppressed [[buffer(6)]],
    const device CohereBiasListHeader* bias_header [[buffer(7), function_constant(COHERE_BIAS)]],
    const device CohereBiasEntry* bias_entries [[buffer(8), function_constant(COHERE_BIAS)]],
    device float* unbiased_logits [[buffer(9), function_constant(COHERE_BIAS)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const int row = int(tgid * sgs + sgitg);

    uint best = 0;
    float logit = -INFINITY;
    float inv = 0.0f;
    if (row < FC_N && suppressed[row] == 0) {
        float acc = 0.0f, acc2 = 0.0f, ss = 0.0f;
        if (COHERE_SCORE || COHERE_BIAS) {
            dec_q8_rows<true, true, false>(w, x, norm_w, row, lane, acc, acc2, ss);
            inv = dec_rms_inv(ss);
        } else {
            dec_q8_rows<true, false, false>(w, x, norm_w, row, lane, acc, acc2, ss);
        }
        acc = simd_sum(acc) * scales[row];
        if (COHERE_BIAS) {
            // Add the bonus in accumulator units before the one bfloat16 rounding.
            float ranked_acc = acc;
            if (lane == 0) {
                const float bonus = dec_bias_lookup(bias_header, bias_entries, uint(row));
                if (bonus != 0.0f) {
                    ranked_acc += bonus / inv;
                }
            }
            const bfloat rounded_logit = static_cast<bfloat>(ranked_acc);
            const uint rounded = as_type<ushort>(rounded_logit);
            const uint ordered = (rounded & 0x8000u) ? (~rounded & 0xFFFFu) : (rounded | 0x8000u);
            best = (ordered << 16) | (0xFFFFu - uint(row));
            if (COHERE_SCORE) {
                const float unbiased = float(static_cast<bfloat>(acc)) * inv;
                logit = unbiased;
                if (lane == 0) {
                    unbiased_logits[row] = unbiased;
                }
            }
        } else {
            const bfloat rounded_logit = static_cast<bfloat>(acc);
            const uint rounded = as_type<ushort>(rounded_logit);
            const uint ordered = (rounded & 0x8000u) ? (~rounded & 0xFFFFu) : (rounded | 0x8000u);
            best = (ordered << 16) | (0xFFFFu - uint(row));
            logit = float(rounded_logit) * inv;
        }
    }

    threadgroup uint group_best[32];
    threadgroup float group_logit[32];
    threadgroup float group_inv[32];
    if (lane == 0) {
        group_best[sgitg] = best;
        if (COHERE_SCORE) {
            group_logit[sgitg] = logit;
            group_inv[sgitg] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        uint value = lane < sgs ? group_best[lane] : 0u;
        value = simd_max(value);
        if (lane == 0) atomic_fetch_max_explicit(&y[0], value, memory_order_relaxed);
        if (COHERE_SCORE) {
            const float l = lane < sgs ? group_logit[lane] : -INFINITY;
            const float m = simd_max(l);
            const float s = simd_sum(isinf(l) ? 0.0f : metal::exp(l - m));
            const float factor = simd_max(lane < sgs ? group_inv[lane] : 0.0f);
            if (lane == 0) score_partials[tgid] = float4(m, s, factor, 0.0f);
        }
    }
}

// MARK: - Prompt prefill (all prompt tokens at once)

// `y = [res +] x · wᵀ` for `M` rows of `x` `(M, K)`: each simdgroup takes 2 weight
// rows and reads them once for up to 8 tokens, accumulating in float32.
// Dispatched with `threadgroups = (ceil(N / 4), ceil(M / 8))`, 64 threads each.
kernel void cohere_dec_prefill_q8(
    const device uint4* w [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* res [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant int& M [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr int NV = 8;
    const int K16 = FC_K / 16;
    const int m0 = int(tgid.y) * NV;
    const int mCount = min(NV, M - m0);
    const int row0 = (int(tgid.x) * 2 + int(sg)) * 2;
    if (row0 >= FC_N || mCount <= 0) return;
    const bool has1 = (row0 + 1) < FC_N;
    const device uint4* w0 = w + size_t(row0) * K16;
    const device uint4* w1 = w0 + K16;
    float acc0[NV], acc1[NV];
    for (int v = 0; v < NV; ++v) {
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
    }
    for (int k16 = int(lane); k16 < K16; k16 += 32) {
        const uint4 q0 = w0[k16];
        const uint4 q1 = has1 ? w1[k16] : uint4(0);
        for (int v = 0; v < mCount; ++v) {
            const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + size_t(m0 + v) * FC_K + k16 * 16);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc0[v] += dec_q8_dot16(q0, x0, x1, x2, x3);
            if (has1) acc1[v] += dec_q8_dot16(q1, x0, x1, x2, x3);
        }
    }
    const float sc0 = scales[row0];
    const float sc1 = has1 ? scales[row0 + 1] : 0.0f;
    for (int v = 0; v < mCount; ++v) {
        const float a0 = simd_sum(acc0[v]) * sc0;
        const float a1 = has1 ? simd_sum(acc1[v]) * sc1 : 0.0f;
        if (lane == 0) {
            const size_t o = size_t(m0 + v) * FC_N + row0;
            y[o] = FC_HAS_RES ? static_cast<bfloat>(float(res[o]) + a0) : static_cast<bfloat>(a0);
            if (has1) y[o + 1] = FC_HAS_RES ? static_cast<bfloat>(float(res[o + 1]) + a1) : static_cast<bfloat>(a1);
        }
    }
}

// RMSNorm of each row of `x` `(M, K)` as MLX's `rms_norm` rounds it.
// Dispatched with one 32-thread threadgroup per row.
kernel void cohere_dec_rmsnorm_rows(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* norm_w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const device bfloat* xr = x + size_t(row) * FC_K;
    device bfloat* yr = y + size_t(row) * FC_K;
    float ss = 0.0f;
    for (int i = int(lane); i < FC_K; i += 32) {
        const float v = float(xr[i]);
        ss += v * v;
    }
    const float inv = dec_rms_inv(ss);
    for (int i = int(lane); i < FC_K; i += 32) {
        yr[i] = static_cast<bfloat>(float(norm_w[i]) * dec_round_bf(float(xr[i]) * inv));
    }
}

// `silu(gate) * up` of each row of the stacked `[gate; up]` product `(M, 2 * N)`,
// rounded as MLX's separate operations are.
// Dispatched with threads `(N, M)`.
kernel void cohere_dec_swiglu_rows(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const int i = int(gid.x);
    if (i >= FC_N) return;
    const size_t base = size_t(gid.y) * 2 * FC_N;
    const float g = float(gate_up[base + i]);
    const float u = float(gate_up[base + FC_N + i]);
    y[size_t(gid.y) * FC_N + i] = static_cast<bfloat>(dec_round_bf(g * dec_sigmoid_bf(g)) * u);
}

// MARK: - Decoder Self-Attention and Cross-Attention

inline void dec_head_norm(const device bfloat* src, const device bfloat* w, uint lane, thread float* x) {
    const int D = FC_D;
    const int PER = D / 32;
    float ss = 0.0f;
    for (int i = 0; i < PER; ++i) {
        x[i] = float(src[int(lane) * PER + i]);
        ss += x[i] * x[i];
    }
    const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + FC_EPS);
    for (int i = 0; i < PER; ++i) {
        x[i] = dec_round_bf(float(w[int(lane) * PER + i]) * dec_round_bf(x[i] * inv));
    }
}

inline float dec_attend(
    threadgroup const float* q,
    const device bfloat* keys,
    const device bfloat* values,
    int count,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* red
) {
    const int D = FC_D;
    const int PER = D / 32;
    float qv[8];
    for (int i = 0; i < PER; ++i) qv[i] = q[int(lane) * PER + i];

    float m = -1e30f;
    float l = 0.0f;
    float o[8];
    for (int i = 0; i < PER; ++i) o[i] = 0.0f;

    for (int j0 = int(sg) * 4; j0 < count; j0 += COHERE_ATTN_NSG * 4) {
        float s[4];
        float v[4][8];
        for (int u = 0; u < 4; ++u) {
            const int j = min(j0 + u, count - 1);
            const device bfloat* kr = keys + size_t(j) * D + int(lane) * PER;
            const device bfloat* vr = values + size_t(j) * D + int(lane) * PER;
            float dotv = 0.0f;
            for (int i = 0; i < PER; ++i) {
                dotv += float(kr[i]) * qv[i];
                v[u][i] = float(vr[i]);
            }
            s[u] = dotv;
        }
        for (int u = 0; u < 4; ++u) s[u] = (j0 + u < count) ? simd_sum(s[u]) : -1e30f;
        const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
        const float corr = exp2(m - mn);
        l *= corr;
        for (int i = 0; i < PER; ++i) o[i] *= corr;
        for (int u = 0; u < 4; ++u) {
            const float p = exp2(s[u] - mn);
            l += p;
            for (int i = 0; i < PER; ++i) o[i] += p * v[u][i];
        }
        m = mn;
    }

    threadgroup float* rm = red + COHERE_ATTN_NSG * D;
    threadgroup float* rl = rm + COHERE_ATTN_NSG;
    for (int i = 0; i < PER; ++i) red[sg * D + int(lane) * PER + i] = o[i];
    if (lane == 0) {
        rm[sg] = m;
        rl[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float my_m = lane < COHERE_ATTN_NSG ? rm[lane] : -1e30f;
        const float my_l = lane < COHERE_ATTN_NSG ? rl[lane] : 0.0f;
        const float mx = simd_max(my_m);
        const float wgt = lane < COHERE_ATTN_NSG ? exp2(my_m - mx) : 0.0f;
        const float total = simd_sum(wgt * my_l);
        if (lane < COHERE_ATTN_NSG) rm[lane] = wgt / total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= uint(D)) return 0.0f;
    float out = 0.0f;
    for (int g = 0; g < COHERE_ATTN_NSG; ++g) out += rm[g] * red[g * D + tid];
    return out;
}

// Self-attention of `positions[2]` consecutive tokens from position `positions[0]`
// (one for a step, the whole prompt for the prefill), one threadgroup per query
// head: per token, q/k RMSNorm and RoPE, the key and value written into the
// layer's cache in place, then causal attention over the cache. Both query heads
// of a key head write the same values.
kernel void cohere_dec_self_attention(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* cache_k [[buffer(3)]],
    device bfloat* cache_v [[buffer(4)]],
    const device int* positions [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    threadgroup float* tg_mem [[threadgroup(0)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int D = FC_D;
    const int PER = D / 32;
    const int GROUP = FC_HQ / FC_HKV;
    const int HALF = D / 2;
    const int QKV = (FC_HQ + 2 * FC_HKV) * D;
    const uint kvh = h / uint(GROUP);
    const int first = positions[0];
    const int rows = positions[2];

    threadgroup float* q_tg = tg_mem;
    threadgroup float* red = tg_mem + D;

    device bfloat* ck = cache_k + size_t(kvh) * FC_L * D;
    device bfloat* cv = cache_v + size_t(kvh) * FC_L * D;

    for (int r = 0; r < rows; ++r) {
        const int pos = first + r;
        const device bfloat* row = qkv + size_t(r) * QKV;
        if (sg < 2) {
            float x[8];
            dec_head_norm(row + (sg == 0 ? int(h) : FC_HQ + int(kvh)) * D, sg == 0 ? q_w : k_w, lane, x);
            const bool upper = lane >= 16;
            for (int i = 0; i < PER; ++i) {
                const int j = int(lane % 16) * PER + i;
                const float inv_freq = metal::exp2(-(float(j) * (FC_LOG2_BASE / float(HALF))));
                const float theta = float(pos) * inv_freq;
                const float c = metal::fast::cos(theta);
                const float s = metal::fast::sin(theta);
                const float other = simd_shuffle_xor(x[i], 16);
                x[i] = upper ? metal::fma(x[i], c, other * s) : metal::fma(x[i], c, -(other * s));
            }
            if (sg == 0) {
                const float scale = metal::rsqrt(float(D)) * COHERE_LOG2E;
                for (int i = 0; i < PER; ++i) q_tg[int(lane) * PER + i] = dec_round_bf(x[i]) * scale;
            } else {
                for (int i = 0; i < PER; ++i) ck[size_t(pos) * D + int(lane) * PER + i] = static_cast<bfloat>(x[i]);
            }
        } else if (sg == 2) {
            for (int i = 0; i < PER; ++i) {
                cv[size_t(pos) * D + int(lane) * PER + i] = row[(FC_HQ + FC_HKV + int(kvh)) * D + int(lane) * PER + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const float o = dec_attend(q_tg, ck, cv, pos + 1, tid, lane, sg, red);
        if (tid < uint(D)) out[size_t(r) * FC_HQ * D + h * uint(D) + tid] = static_cast<bfloat>(o);
        // The next token reuses `q_tg` and `red`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Cross-attention of token `y` of the grid's rows over one layer's keys and
// values `(heads, frames, headDim)` (`positions[1]` frames), one
// threadgroup per query head `x`.
kernel void cohere_dec_cross_attention(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* keys [[buffer(2)]],
    const device bfloat* values [[buffer(3)]],
    const device int* positions [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    threadgroup float* tg_mem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int D = FC_D;
    const int PER = D / 32;
    const uint h = tgid.x;
    const size_t rowBase = size_t(tgid.y) * FC_HQ * D;
    const int frames = positions[1];

    threadgroup float* q_tg = tg_mem;
    threadgroup float* red = tg_mem + D;

    if (sg == 0) {
        float x[8];
        dec_head_norm(q + rowBase + int(h) * D, q_w, lane, x);
        const float scale = metal::rsqrt(float(D)) * COHERE_LOG2E;
        for (int i = 0; i < PER; ++i) q_tg[int(lane) * PER + i] = x[i] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t base = size_t(h) * frames * D;
    const float o = dec_attend(q_tg, keys + base, values + base, frames, tid, lane, sg, red);
    if (tid < uint(D)) out[rowBase + h * uint(D) + tid] = static_cast<bfloat>(o);
}
