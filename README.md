# A 64-bit sum in a loop, on Apple GPUs

`main.swift` runs a Metal compute kernel of about 15 lines, one thread, unsigned integers only, and compares the result with the CPU.
Two sums add the same counter in a loop; one of them adds it once more after the loop. In browsers on Apple GPUs the other sum
comes out doubled. This repository checks whether the same happens without a browser.

    swiftc -O main.swift -o repro && ./repro
