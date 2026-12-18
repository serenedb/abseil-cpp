// Copyright 2025 The Abseil Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// -----------------------------------------------------------------------------
// File: resize_and_overwrite.h
// -----------------------------------------------------------------------------
//
// This file contains a polyfill for C++23's
// std::basic_string<CharT,Traits,Allocator>::resize_and_overwrite
//
// The polyfill takes the form of a free function:

// template<typename T, typename Op>
// void StringResizeAndOverwrite(T& str, typename T::size_type count, Op op);
//
// This avoids the cost of initializing a suitably-sized std::string when it is
// intended to be used as a char array, for example, to be populated by a
// C-style API.
//
// Example usage:
//
// std::string IntToString(int n) {
//   std::string result;
//   constexpr size_t kMaxIntChars = 10;
//   absl::StringResizeAndOverwrite(
//       result, kMaxIntChars, [n](char* buffer, size_t buffer_size) {
//         return snprintf(buffer, buffer_size, "%d", n);
//       });
//   return result;
//  }
//
// https://en.cppreference.com/w/cpp/string/basic_string/resize_and_overwrite.html
// https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2021/p1072r10.html

#ifndef ABSL_STRINGS_RESIZE_AND_OVERWRITE_H_
#define ABSL_STRINGS_RESIZE_AND_OVERWRITE_H_

#include <string>  // IWYU pragma: keep
#include <utility>

#include "absl/base/config.h"
#include "absl/base/dynamic_annotations.h"

namespace absl {
ABSL_NAMESPACE_BEGIN

// Resizes `str` to contain at most `n` characters, using the user-provided
// operation `op` to modify the possibly indeterminate contents. `op` must
// return the finalized length of `str`.
//
// Invalidates all iterators, pointers, and references into `str`, regardless
// of whether reallocation occurs.
//
// `op(value_type* buf, size_t buf_size)` is allowed to write `value_type{}` to
// `buf[buf_size]`, which facilitiates interoperation with functions that write
// a trailing NUL. Please note that this requirement is more strict than
// `basic_string::resize_and_overwrite()`, which allows writing an abitrary
// value to `buf[buf_size]`.
template <typename T, typename Op>
void StringResizeAndOverwrite(T& str, typename T::size_type n, Op op) {
#ifdef ABSL_HAVE_MEMORY_SANITIZER
  const typename T::size_type old_size = str.size();
  str.resize_and_overwrite(n, [old_size, &op](auto* buf, auto buf_size) {
    if (old_size < buf_size) {
      ABSL_ANNOTATE_MEMORY_IS_UNINITIALIZED(
          buf + old_size,
          (buf_size - old_size) * sizeof(typename T::value_type));
    }
    return std::move(op)(auto(buf), auto(buf_size));
  });
  // Only check the newly grown region `[old_size, str.size()]` (including the
  // trailing NUL terminator). Checking the entire string would cause quadratic
  // MSan verification on repeated small appends or shrinks.
  if (str.size() > old_size) {
    __msan_check_mem_is_initialized(
        str.data() + old_size,
        (str.size() - old_size + 1) * sizeof(typename T::value_type));
  } else {
    __msan_check_mem_is_initialized(str.data() + str.size(),
                                    sizeof(typename T::value_type));
  }
#else
  str.resize_and_overwrite(n, std::move(op));
#endif
}

ABSL_NAMESPACE_END
}  // namespace absl

#endif  // ABSL_STRINGS_RESIZE_AND_OVERWRITE_H_
