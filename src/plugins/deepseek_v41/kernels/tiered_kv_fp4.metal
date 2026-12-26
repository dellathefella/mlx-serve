// TieredKV lossless FP4 snapshot pack/unpack (QK=3 comp e2m1+e4m3, QK=2 idx_k e2m1+ue8m0)
// and Lower-O(1) temporal-novelty + representation-energy surprise scoring.
auto dsv41_e4m3_code = [](float f) -> uchar {
  uint fb = as_type<uint>(f) & 0x7FFFFFFFu;
  uchar bits;
  if (fb >= (543u << 21)) bits = 0x7E;
  else if (fb < (121u << 23)) {
    const uint dm = 141u << 23;
    bits = uchar(as_type<uint>(as_type<float>(fb) + as_type<float>(dm)) - dm);
  } else {
    const uint odd = (fb >> 20) & 1u;
    fb += (uint(7 - 127) << 23) + 0x7FFFFu;
    fb += odd;
    bits = uchar(fb >> 20);
  }
  return bits & 0x7Fu;
};

auto dsv41_e4m3_decode = [](uchar v) -> float {
  const ushort sv = ushort(v & 0x7Fu);
  const ushort u = (sv << 7) | (((sv + 1u) >> 7) << 14);
  return float(as_type<half>(u)) * 256.0f;
};

auto dsv41_e2m1_code_abs = [](float m) -> uchar {
  return uchar(int(m > 0.25f) + int(m > 1.25f) + int(m > 2.5f) + int(m > 5.0f) +
               int(m >= 0.75f) + int(m >= 1.75f) + int(m >= 3.5f));
};

#if TIERED_OP == 0
// Pack comp [rows, 512] bfloat16 -> [rows, 72] uint32 (32 blocks of 16 e2m1 nibbles + 32 e4m3 scale bytes).
const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
const uint row = threadgroup_position_in_grid.y;
const uint grp = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sub = lane >> 4;
const uint t = lane & 15u;
uchar v_pair[2];
for (uint pair = 0; pair < 2u; ++pair) {
  const uint blk = grp * 4u + pair * 2u + sub;
  const bfloat16_t val = x[size_t(row) * 512u + blk * 16u + t];
  const ushort y_bits = as_type<ushort>(val);
  const uint sgn_bit = (y_bits >> 15) & 1u;
  const float sgn = sgn_bit ? -1.0f : 1.0f;
  float amax = metal::abs(float(val));
  for (ushort m = 8; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
  const uchar v_est = dsv41_e4m3_code(metal::max(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f));
  uchar chosen_v = v_est;
  const float sc_est = dsv41_e4m3_decode(v_est);
  uchar chosen_k = dsv41_e2m1_code_abs(metal::clamp(metal::abs(float(val)) / sc_est, 0.0f, 6.0f));
  const int deltas[8] = {0, -1, 1, -2, 2, -3, 3, int(0x10) - int(v_est)};
  for (int ci = 0; ci < 8; ++ci) {
    const int vc = metal::clamp(int(v_est) + deltas[ci], 0, 0x7E);
    const float sc = dsv41_e4m3_decode(uchar(vc));
    uchar match_k = 0;
    ushort ok = 0;
#pragma clang loop unroll(full)
    for (uint k = 0; k < 8u; ++k) {
      if (as_type<ushort>(bfloat16_t((sgn * lut[k]) * sc)) == y_bits) {
        match_k = uchar(k);
        ok = 1;
      }
    }
    ushort all_ok = ok;
    for (ushort m = 8; m > 0; m >>= 1) all_ok &= metal::simd_shuffle_xor(all_ok, m);
    if (all_ok) {
      chosen_v = uchar(vc);
      chosen_k = match_k;
      break;
    }
  }
  uint word = uint((sgn_bit << 3) | uint(chosen_k)) << ((t & 7u) * 4u);
  word |= metal::simd_shuffle_xor(word, ushort(1));
  word |= metal::simd_shuffle_xor(word, ushort(2));
  word |= metal::simd_shuffle_xor(word, ushort(4));
  if ((t & 7u) == 0u) out[size_t(row) * 72u + blk * 2u + (t >> 3)] = word;
  v_pair[pair] = chosen_v;
}
const uchar v0 = v_pair[0];
const uchar v1 = uchar(metal::simd_shuffle(ushort(v_pair[0]), ushort(16)));
const uchar v2 = v_pair[1];
const uchar v3 = uchar(metal::simd_shuffle(ushort(v_pair[1]), ushort(16)));
if (lane == 0u) {
  out[size_t(row) * 72u + 64u + grp] = uint(v0) | (uint(v1) << 8) | (uint(v2) << 16) | (uint(v3) << 24);
}

#elif TIERED_OP == 1
// Unpack comp [rows, 72] uint32 -> [rows, 512] bfloat16.
const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
const uint c = thread_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint blk = c >> 4;
const uint t = c & 15u;
const uint nib_word = x[size_t(row) * 72u + blk * 2u + (t >> 3)];
const uint nib = (nib_word >> ((t & 7u) * 4u)) & 0xFu;
const uint sc_word = x[size_t(row) * 72u + 64u + (blk >> 2)];
const uchar v = uchar((sc_word >> ((blk & 3u) * 8u)) & 0x7Fu);
const float sc = dsv41_e4m3_decode(v);
const float sgn = (nib & 8u) ? -1.0f : 1.0f;
out[size_t(row) * 512u + c] = bfloat16_t((sgn * lut[nib & 7u]) * sc);

#elif TIERED_OP == 2
// Pack idx_k [rows, 128] bfloat16 -> [rows, 17] uint32 (4 blocks of 32 e2m1 nibbles + 4 ue8m0 scale bytes).
const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
uchar exps[4];
for (uint blk = 0; blk < 4u; ++blk) {
  const bfloat16_t val = x[size_t(row) * 128u + blk * 32u + lane];
  const ushort y_bits = as_type<ushort>(val);
  const uint sgn_bit = (y_bits >> 15) & 1u;
  const float sgn = sgn_bit ? -1.0f : 1.0f;
  const float amax = metal::simd_max(metal::abs(float(val)));
  const float sc_raw = metal::max(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f);
  const uint ab = as_type<uint>(sc_raw);
  const int e_est = int(((ab >> 23) & 0xFFu) + ((ab & 0x7FFFFFu) != 0u ? 1u : 0u));
  uchar chosen_e = uchar(metal::clamp(e_est, 1, 254));
  uchar chosen_k = dsv41_e2m1_code_abs(metal::clamp(metal::abs(float(val)) / as_type<float>(uint(chosen_e) << 23), 0.0f, 6.0f));
  const int deltas[6] = {0, 1, -1, 2, -2, 1 - e_est};
  for (int ci = 0; ci < 6; ++ci) {
    const int ec = metal::clamp(e_est + deltas[ci], 1, 254);
    const float sc = as_type<float>(uint(ec) << 23);
    uchar match_k = 0;
    bool ok = false;
#pragma clang loop unroll(full)
    for (uint k = 0; k < 8u; ++k) {
      if (as_type<ushort>(bfloat16_t((sgn * lut[k]) * sc)) == y_bits) {
        match_k = uchar(k);
        ok = true;
      }
    }
    if (metal::simd_all(ok)) {
      chosen_e = uchar(ec);
      chosen_k = match_k;
      break;
    }
  }
  uint word = uint((sgn_bit << 3) | uint(chosen_k)) << ((lane & 7u) * 4u);
  word |= metal::simd_shuffle_xor(word, ushort(1));
  word |= metal::simd_shuffle_xor(word, ushort(2));
  word |= metal::simd_shuffle_xor(word, ushort(4));
  if ((lane & 7u) == 0u) out[size_t(row) * 17u + blk * 4u + (lane >> 3)] = word;
  exps[blk] = chosen_e;
}
if (lane == 0u) {
  out[size_t(row) * 17u + 16u] = uint(exps[0]) | (uint(exps[1]) << 8) | (uint(exps[2]) << 16) | (uint(exps[3]) << 24);
}

#elif TIERED_OP == 3
// Unpack idx_k [rows, 17] uint32 -> [rows, 128] bfloat16.
const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
const uint c = thread_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint blk = c >> 5;
const uint w_idx = (c >> 3) & 3u;
const uint t = c & 7u;
const uint nib = (x[size_t(row) * 17u + blk * 4u + w_idx] >> (t * 4u)) & 0xFu;
const uint e = (x[size_t(row) * 17u + 16u] >> (blk * 8u)) & 0xFFu;
const float sc = as_type<float>(e << 23);
const float sgn = (nib & 8u) ? -1.0f : 1.0f;
out[size_t(row) * 128u + c] = bfloat16_t((sgn * lut[nib & 7u]) * sc);

#elif TIERED_OP == 4
// Score middle candidate rows j = anchor + mid_idx: ||idx_k[j] - idx_k[j-1]||_2 + 0.25 * ||comp[j]||_2.
const uint mid_idx = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint j = uint(meta[0]) + mid_idx;
const device bfloat16_t* ik_cur = idx_k + size_t(j) * 128u;
const device bfloat16_t* ik_prv = idx_k + size_t(j - 1u) * 128u;
float nov2 = 0.0f;
#pragma clang loop unroll(full)
for (uint i = 0; i < 4u; ++i) {
  const uint d = lane * 4u + i;
  const float diff = float(ik_cur[d]) - float(ik_prv[d]);
  nov2 += diff * diff;
}
nov2 = metal::simd_sum(nov2);

const device bfloat16_t* cp_cur = comp + size_t(j) * 512u;
float eng2 = 0.0f;
#pragma clang loop unroll(full)
for (uint i = 0; i < 16u; ++i) {
  const uint d = lane * 16u + i;
  const float v = float(cp_cur[d]);
  eng2 += v * v;
}
eng2 = metal::simd_sum(eng2);

if (lane == 0u) {
  out[mid_idx] = metal::sqrt(nov2) + 0.25f * metal::sqrt(eng2);
}
#endif
