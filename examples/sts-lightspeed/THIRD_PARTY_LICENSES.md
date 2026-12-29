# Third-Party Licenses

## `sts_lightspeed`

- **Upstream repository**: https://github.com/gamerpuppy/sts_lightspeed
- **Pinned commit SHA**: `7476a81954020087da31d41d16fddf475746ec2d`
- **License**: MIT License (full text preserved at `vendor/sts_lightspeed/LICENSE.md`)
- **Vendored scope**: Minimal pure C++17 combat/game core (`include/`, `src/combat/`, `src/game/` excluding `SaveFile.cpp`, `src/sim/search/Action.cpp`). No `nlohmann/json`, `pybind11`, `apps/`, `bindings/`, or `SimHelpers.cpp` files are compiled.
- **Local patches applied**:
  1. Removed `#include "game/SaveFile.h"` and unused `initFromSaveFile` / `initFromSave` / `initRelicsFromSave` methods from `src/game/Deck.cpp` and `src/game/GameContext.cpp` to eliminate the `nlohmann/json` dependency.
  2. Made `sts::BattleContext::sum` `inline static constexpr int sum = 0;` in `include/combat/BattleContext.h` and removed the non-atomic benchmark counter writes in `src/combat/BattleContext.cpp` so concurrent read/write of distinct `BattleContext` instances across threads is data-race-free.
  3. Removed `#include "sim/search/BattleScumSearcher2.h"` and its 11 `search::g_debug_scum_search->printSearchStack(...)` debug-abort print lines from `src/combat/CardManager.cpp` so the adapter does not need to compile the unused `BattleScumSearcher2.cpp` search debugger.
  4. Added `#include <algorithm>` and fixed the `STS_LIGHTSPEED_STS_COMMON_H` header-guard typo in `include/sts_common.h` for GCC 13/14 `libstdc++` C++17 portability.
  5. Dropped unused `src/sim/SimHelpers.cpp` from `build.rs` so the non-atomic `SimHelpers::theInstance` singleton is never compiled or linked.
