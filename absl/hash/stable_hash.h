// Copyright 2026 The Abseil Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// -----------------------------------------------------------------------------
// File: stable_hash.h
// -----------------------------------------------------------------------------
//
// Hash functions whose values are the same in every process, build and on every
// supported CPU, so they may be written to disk. Changing a value here breaks
// files that already exist.

#ifndef ABSL_HASH_STABLE_HASH_H_
#define ABSL_HASH_STABLE_HASH_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "absl/base/attributes.h"
#include "absl/base/config.h"
#include "absl/base/internal/unaligned_access.h"

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace absl {
ABSL_NAMESPACE_BEGIN
namespace stable_hash {

inline constexpr uint64_t kMultiplier = 0xd6e8feb86659fd93;
inline constexpr size_t kInlineBytes = 12;
inline constexpr size_t kGroupWords = 8;

alignas(16) inline constexpr uint64_t kKeys[32] = {
    0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0,
    0x082efa98ec4e6c89, 0x452821e638d01377, 0xbe5466cf34e90c6c,
    0xc0ac29b7c97c50dd, 0x3f84d5b5b5470917, 0x9216d5d98979fb1b,
    0xd1310ba698dfb5ac, 0x2ffd72dbd01adfb7, 0xb8e1afed6a267e96,
    0xba7c9045f12c7f99, 0x24a19947b3916cf7, 0x0801f2e2858efc16,
    0x636920d871574e69, 0xa458fea3f4933d7e, 0x0d95748f728eb658,
    0x718bcd5882154aee, 0x7b54a41dc25a59b5, 0x9c30d5392af26013,
    0xc5d1b023286085f0, 0xca417918b8db38ef, 0x8e79dcb0603a180e,
    0x6c9e0e8bb01e8a3e, 0xd71577c1bd314b27, 0x78af2fda55605c60,
    0xe65525f3aa55ab94, 0x5748986263e81440, 0x55ca396a2aab10b6,
    0xb4cc5c341141e8ce, 0xa15486af7c72e993,
};

enum KeyIndex : size_t {
  kInlineKey = 0,
  kStripeKeys = 5,
  kMergeKey = 13,
  kGroupKey = 14,
  kWideKey = 15,
};

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashWord(uint64_t word) {
  word ^= word >> 32;
  word *= kMultiplier;
  word ^= word >> 32;
  word *= kMultiplier;
  return word ^ (word >> 32);
}

#if defined(__x86_64__)

using Block = __m128i;

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block LoadBlock(const void* p) {
  return _mm_loadu_si128(static_cast<const Block*>(p));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block LoadEnds(const char* p, size_t size) {
  return _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const Block*>(p)),
      _mm_loadl_epi64(reinterpret_cast<const Block*>(p + size - 8)));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Number(uint64_t value) {
  return _mm_cvtsi64_si128(static_cast<int64_t>(value));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Pair(uint64_t low, uint64_t high) {
  return _mm_set_epi64x(static_cast<int64_t>(high), static_cast<int64_t>(low));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Zero() { return _mm_setzero_si128(); }

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Start(Block key, Block block) {
  return _mm_xor_si128(key, block);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Round(Block lane, Block block) {
  return _mm_aesenc_si128(lane, block);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block End(Block lane) {
  return _mm_aesenc_si128(lane, Zero());
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Fuse(Block value, Block other) {
  return _mm_aesenc_si128(value, other);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t Low(Block value) {
  return static_cast<uint64_t>(_mm_cvtsi128_si64(value));
}

#elif defined(__aarch64__)

using Block = uint8x16_t;

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block LoadBlock(const void* p) {
  return vld1q_u8(static_cast<const uint8_t*>(p));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block LoadEnds(const char* p, size_t size) {
  return vcombine_u8(vld1_u8(reinterpret_cast<const uint8_t*>(p)),
                     vld1_u8(reinterpret_cast<const uint8_t*>(p + size - 8)));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Number(uint64_t value) {
  return vreinterpretq_u8_u64(vsetq_lane_u64(value, vdupq_n_u64(0), 0));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Pair(uint64_t low, uint64_t high) {
  return vreinterpretq_u8_u64(
      vcombine_u64(vcreate_u64(low), vcreate_u64(high)));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Zero() { return vdupq_n_u8(0); }

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Start(Block key, Block block) {
  return vaesmcq_u8(vaeseq_u8(key, block));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Round(Block lane, Block block) {
  return vaesmcq_u8(vaeseq_u8(lane, block));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block End(Block lane) { return lane; }

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Fuse(Block value, Block other) {
  return veorq_u8(vaesmcq_u8(vaeseq_u8(value, Zero())), other);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t Low(Block value) {
  return vgetq_lane_u64(vreinterpretq_u64_u8(value), 0);
}

#else
#error "stable_hash.h needs the AES instructions of x86-64 or arm64"
#endif

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Key(size_t index) {
  return LoadBlock(kKeys + 2 * index);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block SizeKey(size_t size) {
  return LoadBlock(reinterpret_cast<const char*>(kKeys) + size);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Next(Block lane, Block block) {
  return Round(Round(lane, Zero()), block);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block Scramble(Block lane, Block tweak) {
  return End(Round(Round(Round(lane, tweak), Zero()), Zero()));
}

template <KeyIndex K>
ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashBlock(Block block) {
  return Low(Scramble(Start(Key(K), block), Zero()));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashBlock(uint64_t low,
                                                       uint64_t high) {
  return HashBlock<kWideKey>(Pair(low, high));
}

template <typename Word>
ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashWords(size_t count,
                                                       Word&& word) {
  assert(count >= 2);
  uint64_t first = word(0);
  size_t next = 1;
  while (true) {
    const size_t group = std::min(count - next + 1, kGroupWords);
    Block lane = Start(Key(kGroupKey), Pair(first, word(next)));
    for (size_t i = 2; i < group; i += 2) {
      lane = Next(lane, Pair(word(next + i - 1),
                             i + 1 < group ? word(next + i) : 0));
    }
    const uint64_t hash = Low(Scramble(lane, Number(group)));
    next += group - 1;
    if (next == count) {
      return hash;
    }
    first = hash;
  }
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashUpto16(const char* p,
                                                        size_t size) {
  return Low(Scramble(Start(SizeKey(size), LoadEnds(p, size)), Zero()));
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashUpto64(const char* p,
                                                        size_t size) {
  const size_t middle = size / 32 * 16;
  const char* last = p + size - 16;
  Block lane = Start(SizeKey(size), LoadBlock(p));
  lane = Next(lane, LoadBlock(last));
  lane = Next(lane, LoadBlock(p + middle));
  lane = Next(lane, LoadBlock(last - middle));
  return Low(Scramble(lane, Zero()));
}

template <size_t Lanes>
ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashStripes(const char* p,
                                                         size_t size) {
  constexpr size_t kStripe = 16 * Lanes;
  const char* last = p + size - kStripe;
  Block lanes[Lanes];
  for (size_t i = 0; i < Lanes; ++i) {
    lanes[i] = Start(Key(kStripeKeys + i), LoadBlock(p + 16 * i));
  }
  for (size_t at = kStripe; at + kStripe < size; at += kStripe) {
    for (size_t i = 0; i < Lanes; ++i) {
      lanes[i] = Round(lanes[i], LoadBlock(p + at + 16 * i));
    }
  }
  for (size_t i = 0; i < Lanes; ++i) {
    lanes[i] = End(Round(lanes[i], LoadBlock(last + 16 * i)));
  }
  for (size_t half = Lanes / 2; half > 0; half /= 2) {
    for (size_t i = 0; i < half; ++i) {
      lanes[i] = Fuse(Fuse(lanes[i], Zero()), lanes[i + half]);
    }
  }
  return Low(Scramble(Start(Key(kMergeKey), lanes[0]),
                      Number(size * kMultiplier)));
}

uint64_t HashOver128(const char* p, size_t size);

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashLong(const char* p,
                                                      size_t size) {
  if (size <= 16) {
    return HashUpto16(p, size);
  }
  if (size <= 64) {
    return HashUpto64(p, size);
  }
  if (size <= 128) {
    return HashStripes<4>(p, size);
  }
  return HashOver128(p, size);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline Block InlineBlock(const char* p,
                                                      size_t size) {
  uint64_t head = 0;
  uint64_t tail = 0;
  if (size >= 8) {
    head = absl::base_internal::UnalignedLoad64(p);
    tail = uint64_t{absl::base_internal::UnalignedLoad32(p + size - 4)} >>
           ((kInlineBytes - size) * 8);
  } else if (size >= 4) {
    head = uint64_t{absl::base_internal::UnalignedLoad32(p)} |
           uint64_t{absl::base_internal::UnalignedLoad32(p + size - 4)}
               << ((size - 4) * 8);
  } else if (size > 0) {
    head = uint64_t{static_cast<uint8_t>(p[0])} |
           uint64_t{static_cast<uint8_t>(p[size / 2])} << (size / 2 * 8) |
           uint64_t{static_cast<uint8_t>(p[size - 1])} << ((size - 1) * 8);
  }
  return Pair(size | head << 32, head >> 32 | tail << 32);
}

ABSL_ATTRIBUTE_ALWAYS_INLINE inline uint64_t HashBytes(const char* p,
                                                       size_t size) {
  return size > kInlineBytes ? HashLong(p, size)
                             : HashBlock<kInlineKey>(InlineBlock(p, size));
}

}  // namespace stable_hash
ABSL_NAMESPACE_END
}  // namespace absl

#endif  // ABSL_HASH_STABLE_HASH_H_
