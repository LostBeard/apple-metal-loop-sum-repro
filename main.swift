// Runs small Metal compute kernels, one thread each, and compares their sums with the same arithmetic done on the CPU. No browser, no library.
import Foundation
import Metal

let header = "#include <metal_stdlib>\nusing namespace metal;\n"

// A counter c and two 64-bit sums (low and high 32 bits in a uint2). Both sums add c in every iteration; s0 adds it once more after the loop.
let vectors = header + """
kernel void k(device uint* o [[buffer(0)]], const device uint* n [[buffer(1)]]) {
  uint2 c = uint2(0u), s0 = uint2(0u), s1 = uint2(0u);
  uint const count = n[0];
  for (uint i = 0u; i < count; i++) {
    uint const a = s0.x + c.x;
    s0 = uint2(a, s0.y + c.y + select(0u, 1u, a < c.x));
    uint const b = s1.x + c.x;
    s1 = uint2(b, s1.y + c.y + select(0u, 1u, b < c.x));
    uint const d = c.x + 16u;
    c = uint2(d, c.y + select(0u, 1u, d < 16u));
  }
  uint const e = s0.x + c.x;
  s0 = uint2(e, s0.y + c.y + select(0u, 1u, e < c.x));
  o[0] = s0.x; o[1] = s0.y; o[2] = s1.x; o[3] = s1.y;
}
"""

// The same kernel as Chrome 159 (Dawn / Tint) writes it from WGSL, with the long entry point name shortened.
let chrome = header + """
struct tint_struct { device array<uint, 4>* tint_member; const device array<uint, 4>* tint_member_1; };
[[max_total_threads_per_threadgroup(1)]]
kernel void k(device array<uint, 4>* v_1 [[buffer(0)]], const device array<uint, 4>* v_2 [[buffer(1)]]) {
  tint_struct const v_3 = tint_struct{.tint_member=v_1, .tint_member_1=v_2};
  uint2 v_4 = uint2(0u);
  uint2 v_5 = uint2(0u);
  uint2 v_6 = uint2(0u);
  uint const v_7 = (*v_3.tint_member_1)[0];
  {
    uint2 v_8 = uint2(4294967295u);
    uint v_9 = 0u;
    while(true) {
      if (all((v_8 == uint2(0u)))) { break; }
      if ((v_9 < v_7)) { } else { break; }
      uint const v_10 = (v_5.x + v_4.x);
      v_5 = uint2(v_10, ((v_5.y + v_4.y) + select(0u, 1u, (v_10 < v_4.x))));
      uint const v_11 = (v_6.x + v_4.x);
      v_6 = uint2(v_11, ((v_6.y + v_4.y) + select(0u, 1u, (v_11 < v_4.x))));
      uint const v_12 = (v_4.x + 16u);
      v_4 = uint2(v_12, (v_4.y + select(0u, 1u, (v_12 < 16u))));
      {
        uint const v_13 = (v_8.x - 1u);
        v_8.x = v_13;
        uint const v_14 = uint((v_13 == 4294967295u));
        v_8.y = (v_8.y - v_14);
        v_9 = (v_9 + 1u);
      }
    }
  }
  uint const v_15 = (v_5.x + v_4.x);
  v_5 = uint2(v_15, ((v_5.y + v_4.y) + select(0u, 1u, (v_15 < v_4.x))));
  (*v_3.tint_member)[0] = v_5.x;
  (*v_3.tint_member)[1] = v_5.y;
  (*v_3.tint_member)[2] = v_6.x;
  (*v_3.tint_member)[3] = v_6.y;
}
"""

// Controls. The browsers give the right sums for both.
let scalars = header + """
kernel void k(device uint* o [[buffer(0)]], const device uint* n [[buffer(1)]]) {
  uint c = 0u, ch = 0u, a = 0u, ah = 0u, b = 0u, bh = 0u;
  uint const count = n[0];
  for (uint i = 0u; i < count; i++) {
    uint const p = a + c; ah = ah + ch + select(0u, 1u, p < c); a = p;
    uint const q = b + c; bh = bh + ch + select(0u, 1u, q < c); b = q;
    uint const r = c + 16u; ch = ch + select(0u, 1u, r < 16u); c = r;
  }
  uint const s = a + c; ah = ah + ch + select(0u, 1u, s < c); a = s;
  o[0] = a; o[1] = ah; o[2] = b; o[3] = bh;
}
"""
let noAddAfterLoop = vectors.replacingOccurrences(of: """
  uint const e = s0.x + c.x;
  s0 = uint2(e, s0.y + c.y + select(0u, 1u, e < c.x));

""", with: "")
let notOptimized = vectors.replacingOccurrences(of: "kernel void k(", with: "#pragma clang optimize off\nkernel void k(")
precondition(noAddAfterLoop != vectors && notOptimized != vectors)

func reference(_ n: UInt32, addAfterLoop: Bool) -> [UInt32] {
    var c: UInt64 = 0, s0: UInt64 = 0, s1: UInt64 = 0
    for _ in 0..<n { s0 += c; s1 += c; c += 16 }
    if addAfterLoop { s0 += c }
    return [UInt32(truncatingIfNeeded: s0), UInt32(s0 >> 32), UInt32(truncatingIfNeeded: s1), UInt32(s1 >> 32)]
}

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { print("no Metal device"); exit(2) }
print("\(device.name), macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
let families: [(String, MTLGPUFamily)] = [("apple7", .apple7), ("apple8", .apple8), ("apple9", .apple9), ("mac2", .mac2), ("metal3", .metal3)]
print("families: " + families.filter { device.supportsFamily($0.1) }.map { $0.0 }.joined(separator: " "))

var wrong = 0
for (name, source, after) in [("hand-written, uint2", vectors, true), ("as Chrome writes it", chrome, true), ("control: no vectors", scalars, true),
                              ("control: no add after the loop", noAddAfterLoop, false), ("uint2, optimize off", notOptimized, true)] {
    for fast in [false, true] {
        let options = MTLCompileOptions()
        options.fastMathEnabled = fast
        do {
            let library = try device.makeLibrary(source: source, options: options)
            let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "k")!)
            var notes: [String] = []
            for n: UInt32 in [1, 2, 3, 200] {
                var input: [UInt32] = [n, 0, 0, 0]
                let out = device.makeBuffer(length: 16, options: .storageModeShared)!
                let inp = device.makeBuffer(bytes: &input, length: 16, options: .storageModeShared)!
                memset(out.contents(), 0xFF, 16)
                let commands = queue.makeCommandBuffer()!, encoder = commands.makeComputeCommandEncoder()!
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(out, offset: 0, index: 0)
                encoder.setBuffer(inp, offset: 0, index: 1)
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
                if let e = commands.error { notes.append("n=\(n) GPU error \(e)"); continue }
                let got = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: UInt32.self, capacity: 4), count: 4))
                let want = reference(n, addAfterLoop: after)
                if got != want { notes.append("n=\(n): s0 \(got[0]) (\(want[0])), s1 \(got[2]) (\(want[2]))") }
            }
            if !notes.isEmpty { wrong += 1 }
            print("\(notes.isEmpty ? "right" : "WRONG")  \(name), fast math \(fast ? "on" : "off")  \(notes.joined(separator: "; "))")
        } catch { print("error  \(name): \(error)") }
    }
}
print("\(wrong) of 10 runs wrong. In brackets: the right value, computed on the CPU.")
