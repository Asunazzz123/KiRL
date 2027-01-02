#pragma once

#include "kirl/cuda/memory.cuh"

namespace kirl::cuda {
// Host dispatch checks the first address, row width and batch stride.
// The gradient is a fresh, contiguous allocation with the same row width.
template <class T, class Policy>
struct alignas(Policy::load_bytes ? Policy::load_bytes : alignof(T)) Pack {
  static constexpr int width = Policy::load_bytes ? Policy::load_bytes / sizeof(T) : 1;
  T elements[width];

  __device__ __forceinline__ static Pack load(const T* ptr) {
    return *reinterpret_cast<const Pack*>(ptr);
  }
  __device__ __forceinline__ void store(T* ptr) const {
    if constexpr (Policy::force_vector_store) {
      // On SM80 NVCC can split an aligned BF16 pack into narrow stores.
      // Copy the bits without aliasing, then issue one 16-byte global store.
      static_assert(sizeof(elements) == sizeof(uint4) && alignof(Pack) >= 16);
      uint4 bits;
      __builtin_memcpy(&bits, elements, sizeof(bits));
      asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
                   :: "l"(ptr), "r"(bits.x), "r"(bits.y), "r"(bits.z), "r"(bits.w)
                   : "memory");
    } else {
      *reinterpret_cast<Pack*>(ptr) = *this;
    }
  }
};
}  // namespace kirl::cuda
