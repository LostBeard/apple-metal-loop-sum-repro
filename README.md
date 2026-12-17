# Apple GPUs: a 64-bit sum in a loop is doubled (Metal shader compiler)

A compute kernel of about 15 lines, one thread, unsigned integers only. A counter `c` and two sums `s0`, `s1` are kept as `uint2` (low and high
32 bits, with a carry). Both sums add `c` in every iteration; `s0` adds it once more after the loop. With two or more iterations `s1`
comes out exactly doubled (200 iterations: 636800 instead of 318400). `s0` is right.

- **`main.swift`**: plain Metal, no browser. `swiftc -O main.swift -o repro && ./repro`; the Actions tab runs it on GitHub's Macs.
- **`index.html`**: the same loop in WebGL2 and WebGPU. Open it in a browser on an Apple device.

Reported: [Chromium 597851530](https://issues.chromium.org/issues/597851530), [WebKit 336540](https://bugs.webkit.org/show_bug.cgi?id=336540).

Live page: https://lostbeard.github.io/apple-metal-loop-sum-repro/

## Results

| Where | Device | Result |
|---|---|---|
| Metal, no browser | GitHub runner, macOS 26.7.3, M2 Pro (virtual GPU) | wrong |
| Metal, no browser | GitHub runner, macOS 15.8.3, M2 Pro (virtual GPU) | wrong |
| Chrome 159, WebGPU and WebGL2 | Mac, Apple M4 and M6 | wrong |
| WebKit 27.2, WebGL2 | Mac | wrong |
| Safari, WebGL2 | iPad Pro 11 2021 (iOS 18), iPad Pro 11 2022 (27), iPad Pro 13 2024 (27), iPad Pro 13 2025 (26), iPhone 14 (26), iPhone 15 Pro (27), iPhone 18 Pro (27) | wrong |
| Safari, WebGPU | the same devices, except the 2021 iPad, which has no WebGPU | right |
| Chrome, WebGL2 | Windows, SwiftShader | right |

In plain Metal:

| Kernel | Result |
|---|---|
| hand-written, `uint2` | wrong |
| as Chrome (Dawn / Tint) writes it from WGSL | wrong |
| the same with `#pragma clang optimize off` | right |
| the 64-bit halves in separate `uint` variables | right |
| without the addition after the loop | right |

Fast math on or off makes no difference.

## Why it is not undefined behaviour

- Only unsigned integers: "Unsigned integers shall obey the laws of arithmetic modulo 2^n" (Metal Shading Language Specification 4.1, page 115).
- Every variable is initialised, the loop ends, and all buffer accesses are in bounds.
- One thread, with separate input and output buffers: no data race.

## What it needs

Two sums in `uint2`, the carry into the high word, and the addition after the loop. The error is `c` added twice in every iteration: with
`s1 += c + 1` instead, the result is twice the sum of `c`, plus `n`. A loop that depends on a built-in such as `thread_position_in_grid`
or `threadgroup_position_in_grid` came out right in our tests (through WebGPU).
