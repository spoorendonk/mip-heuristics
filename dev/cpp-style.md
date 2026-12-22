# C++ style

The language level, naming, data structures and performance rules of the C++ code; read it before you write or change C++ under `src/` or `tests/`. The threading and solver-state rules are in `dev/engine-rules.md`.

- C++23 with modern features (`std::expected`, concepts, ranges, `constexpr`); `#pragma once`; minimal includes, forward-declare where possible. The headers the patch includes into HiGHS's own sources stay C++11 (`dev/engine-rules.md`).
- Formatting is Google-based (`.clang-format`), **naming is not** (`.clang-tidy` enforces it): functions, locals, parameters and namespaces `lower_case`; classes `CamelCase`; private members with a **trailing** `_`; file-scope, static, class and `constexpr` constants `kCamelCase`; files `snake_case.h`/`.cpp`. Read `.clang-tidy`'s comments before changing a check.
- **Hot loops use flat `std::vector` plus index arrays.** No `std::map`, `std::set`, `std::unordered_*` or `std::list` on a per-attempt or per-step path, and no allocation inside a worker's step loop; `reserve()` known sizes.
- **No O(n) scan** where an incremental structure exists or is cheap to keep: hold an index list beside the flag array and iterate that.
- Pass by `const&` or `std::span`; no vector copies across the runner boundary.
- Profile before micro-optimizing, and price the gain against the presolve chain's ~4% of a solve (`dev/options.md`, Observability). Don't trade speed for "clean code".
- On a complexity warning, split along independent responsibilities, not mechanically. Where the domain is the complexity, say why in a comment and suppress it there.
