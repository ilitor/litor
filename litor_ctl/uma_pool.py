from __future__ import annotations

SLOTS_TOTAL = 24576
FIXED_GIB = 16.5
MARGIN_GIB = 1.0
MIN_BUDGET_GIB = 4.0
MEASURED_BUDGET_GIB = 12
GIB_PER_GB = 0.9313

def slot_gib(expert_gb: float) -> float:
    return float(expert_gb) * 1e9 / SLOTS_TOTAL / 2 ** 30

def demand_gib(cache_slots: int, budget_gib: float, expert_gb: float, fixed_gib: float = FIXED_GIB) -> float:
    s = slot_gib(expert_gb)
    held = min(float(budget_gib), max(0, SLOTS_TOTAL - int(cache_slots)) * s)
    return fixed_gib + int(cache_slots) * s + 2.0 * held

def pool_gib(shared_vram_gb: float) -> float:
    return float(shared_vram_gb) * GIB_PER_GB

def safe_budget_gib(cache_slots: int, expert_gb: float, shared_vram_gb: float, fixed_gib: float = FIXED_GIB) -> float:
    s = slot_gib(expert_gb)
    room = pool_gib(shared_vram_gb) - MARGIN_GIB - fixed_gib - int(cache_slots) * s
    return max(MIN_BUDGET_GIB, float(int(room / 2.0)))

def too_much(cache_slots: int, budget_gib: float, expert_gb: float, shared_vram_gb: float) -> bool:
    return demand_gib(cache_slots, budget_gib, expert_gb) > pool_gib(shared_vram_gb) - MARGIN_GIB

def fixed_cache_and_budget(args) -> tuple[int, float] | None:
    a = [str(x) for x in args or []]

    def value(flag: str):
        return a[a.index(flag) + 1] if flag in a[:-1] else None
    cache, budget = value("--expert-cache"), value("--resident-budget-gib")
    if cache is None or budget is None or not cache.isdigit():
        return None
    try:
        return int(cache), float(budget)
    except ValueError:
        return None

def stop_advice(args) -> str | None:
    fixed = fixed_cache_and_budget(args)
    if fixed is None:
        return None
    cache, budget = fixed
    return (f"This PC's graphics chip shares its memory with the RAM. The settings fix the expert cache at {cache} slots and keep a {budget:g} GiB RAM "
            f"budget; the experts the smaller cache leaves out are pinned in that shared memory, and it can run out. Lower the budget "
            f"(--resident-budget-gib {MEASURED_BUDGET_GIB} in the model's settings) or set --expert-cache auto, then start again.")
