"""
Deterministic inventory intelligence.

Demand forecasting (what the model predicts) and current inventory (what a store
actually has on the shelf) are two separate things — this module never invents a
"current stock" value. The caller must supply it (from a user input or a real
inventory system). Given that plus the model's demand forecast, this module runs
a standard lead-time / safety-stock / reorder-point calculation. Same inputs
always produce the same outputs — there is no randomness anywhere in this file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.utils import safe_divide


@dataclass
class InventoryConfig:
    period_days: int = 30          # the demand figure fed in is treated as this many days of sales
    lead_time_days: int = 7        # time to receive a new order after placing it
    demand_variability: float = 0.30   # coefficient of variation assumed for daily demand
    service_level_z: float = 1.65      # ~95% service level (standard safety-stock z-score)
    overstock_multiplier: float = 2.5  # stock beyond this multiple of reorder point = overstock

    def clamped(self) -> "InventoryConfig":
        return InventoryConfig(
            period_days=max(1, self.period_days),
            lead_time_days=max(0, self.lead_time_days),
            demand_variability=max(0.0, self.demand_variability),
            service_level_z=max(0.0, self.service_level_z),
            overstock_multiplier=max(1.01, self.overstock_multiplier),
        )


@dataclass
class InventoryResult:
    daily_demand: float
    lead_time_demand: float
    safety_stock: float
    reorder_point: float
    days_of_inventory: float
    inventory_gap: float
    status: str
    risk_level: str
    action: str
    color: str


def classify_inventory(current_stock: float, demand_period_units: float, config: InventoryConfig | None = None) -> InventoryResult:
    """
    demand_period_units: predicted unit demand over `config.period_days` (e.g. a monthly forecast).
    current_stock: user-supplied on-hand inventory (units).
    """
    cfg = (config or InventoryConfig()).clamped()

    daily_demand = safe_divide(demand_period_units, cfg.period_days)
    lead_time_demand = daily_demand * cfg.lead_time_days
    demand_std_daily = daily_demand * cfg.demand_variability
    safety_stock = cfg.service_level_z * demand_std_daily * math.sqrt(cfg.lead_time_days)
    reorder_point = lead_time_demand + safety_stock
    inventory_gap = current_stock - reorder_point

    if daily_demand <= 1e-9:
        days_of_inventory = float("inf") if current_stock > 0 else 0.0
    else:
        days_of_inventory = current_stock / daily_demand

    if daily_demand <= 1e-9 and current_stock <= 0:
        status, risk, color = "No Demand Signal", "NONE", "#6B7280"
        action = "No forecasted demand and no stock on hand — nothing to action."
    elif current_stock <= lead_time_demand:
        status, risk, color = "Critical Stockout Risk", "HIGH", "#DC2626"
        action = "Place an emergency reorder immediately — stock will not cover even the supplier lead time."
    elif current_stock < reorder_point:
        status, risk, color = "Low Stock / Reorder Required", "MEDIUM-HIGH", "#EA580C"
        action = "Trigger a reorder now to rebuild safety stock before lead-time demand consumes it."
    elif current_stock <= reorder_point * cfg.overstock_multiplier:
        status, risk, color = "Healthy Inventory", "LOW", "#16A34A"
        action = "No action needed — stock is within the healthy operating range."
    else:
        status, risk, color = "Excess Inventory / Overstock", "MEDIUM", "#CA8A04"
        action = "Hold or reduce incoming orders; consider a promotion to move excess stock and free up capital."

    return InventoryResult(
        daily_demand=daily_demand,
        lead_time_demand=lead_time_demand,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        days_of_inventory=days_of_inventory,
        inventory_gap=inventory_gap,
        status=status,
        risk_level=risk,
        action=action,
        color=color,
    )
