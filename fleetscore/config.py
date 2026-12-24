"""Tunable thresholds and cost assumptions. All values are documented assumptions."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DetectionConfig:
    smooth_window_s: int = 3          # centred rolling-median window for accelerations
    harsh_brake_mps2: float = -3.0    # longitudinal decel threshold
    harsh_accel_mps2: float = 2.7     # longitudinal accel threshold
    harsh_corner_mps2: float = 3.5    # |lateral accel| threshold
    min_duration_s: int = 2           # debounce: samples above threshold needed
    merge_gap_s: int = 3              # debounce: merge events closer than this
    speeding_ratio: float = 1.10      # speed > limit * ratio
    speeding_min_s: int = 15          # sustained seconds to count as speeding
    idle_speed_kmh: float = 2.0       # engine on & speed below this = idle
    idle_min_s: int = 120             # idle longer than this is an "excessive idle" event
    weave_window_s: int = 30          # rolling window for erratic (phone-use-like) detection
    weave_hysteresis_mps2: float = 0.6
    weave_min_crossings: int = 4
    erratic_min_s: int = 20
    trip_gap_s: int = 180             # ping gap that splits two trips
    stop_min_s: int = 30              # stationary time to call a stop inside a trip


@dataclass(frozen=True)
class ScoringConfig:
    weights: dict = field(default_factory=lambda: {
        "harsh_brake": 1.0, "harsh_accel": 0.6, "harsh_corner": 1.0,
        "speeding": 1.0, "erratic": 2.0,
    })
    base_score: float = 75.0          # score at exactly the fleet-expected risk
    points_per_doubling: float = 25.0  # score lost per doubling of risk ratio


@dataclass(frozen=True)
class FuelConfig:
    idle_l_per_h: float = 0.9         # assumed diesel van idle burn
    fuel_price_per_l: float = 1.40    # assumed price, fictional currency units ($)
    co2_kg_per_l: float = 2.68        # diesel combustion CO2
    policy_idle_s: int = 120          # idling beyond this per stop is avoidable
