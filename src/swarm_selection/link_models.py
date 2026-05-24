from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


Position2D = Tuple[float, float]


@dataclass(frozen=True)
class LinkModelConfig:
    environment_type: str = "suburban"
    carrier_freq_ghz: float = 2.4
    reference_bandwidth_mhz: float = 20.0
    tx_power_dbm: float = 23.0
    noise_floor_dbm: float = -89.0
    good_rate_threshold_mbps: float = 40.0
    medium_rate_threshold_mbps: float = 10.0
    good_rtt_threshold_ms: float = 30.0
    medium_rtt_threshold_ms: float = 90.0
    airborne_altitude_threshold_m: float = 30.0
    a2a_base_los_probability: float = 0.95
    a2a_nlos_excess_loss_db: float = 3.0


@dataclass(frozen=True)
class LinkEstimate:
    link_type: str
    horizontal_distance_m: float
    slant_distance_m: float
    elevation_angle_deg: float
    los_probability: float
    expected_path_loss_db: float
    estimated_rate_mbps: float
    estimated_rtt_ms: float
    network_profile: str


_A2G_ENVIRONMENT_PARAMS: Dict[str, Dict[str, float]] = {
    "suburban": {"a": 4.88, "b": 0.43, "eta_los": 0.1, "eta_nlos": 21.0},
    "urban": {"a": 9.61, "b": 0.16, "eta_los": 1.0, "eta_nlos": 20.0},
    "dense_urban": {"a": 12.08, "b": 0.11, "eta_los": 1.6, "eta_nlos": 23.0},
    "highrise_urban": {"a": 27.23, "b": 0.08, "eta_los": 2.3, "eta_nlos": 34.0},
    "rural": {"a": 4.88, "b": 0.43, "eta_los": 0.0, "eta_nlos": 19.0},
}


def horizontal_distance_m(a: Position2D, b: Position2D) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return math.hypot(dx, dy)


def slant_distance_m(horizontal_distance_m: float, altitude_delta_m: float) -> float:
    return math.hypot(float(horizontal_distance_m), float(altitude_delta_m))


def _fspl_db(distance_m: float, carrier_freq_ghz: float) -> float:
    safe_distance_km = max(float(distance_m) / 1000.0, 1e-6)
    safe_freq_ghz = max(float(carrier_freq_ghz), 1e-6)
    return 92.45 + 20.0 * math.log10(safe_distance_km) + 20.0 * math.log10(safe_freq_ghz)


def _estimate_rate_mbps(path_loss_db: float, cfg: LinkModelConfig) -> float:
    snr_db = float(cfg.tx_power_dbm) - float(path_loss_db) - float(cfg.noise_floor_dbm)
    snr_linear = 10.0 ** (snr_db / 10.0)
    spectral_eff = max(0.0, math.log2(1.0 + snr_linear))
    return max(0.0, float(cfg.reference_bandwidth_mhz) * spectral_eff)


def _estimate_rtt_ms(rate_mbps: float, link_type: str) -> float:
    base_ms = 8.0 if link_type == "a2a" else 15.0
    return base_ms + 1200.0 / (max(rate_mbps, 0.0) + 1.0)


def _classify_profile(rate_mbps: float, rtt_ms: float, cfg: LinkModelConfig) -> str:
    if rate_mbps >= cfg.good_rate_threshold_mbps and rtt_ms <= cfg.good_rtt_threshold_ms:
        return "good"
    if rate_mbps >= cfg.medium_rate_threshold_mbps and rtt_ms <= cfg.medium_rtt_threshold_ms:
        return "medium"
    return "poor"


def estimate_a2g_link(
    *,
    uav_position_m: Position2D,
    uav_altitude_m: float,
    edge_position_m: Position2D,
    edge_altitude_m: float,
    cfg: LinkModelConfig,
) -> LinkEstimate:
    params = _A2G_ENVIRONMENT_PARAMS.get(cfg.environment_type, _A2G_ENVIRONMENT_PARAMS["suburban"])
    horizontal_m = horizontal_distance_m(uav_position_m, edge_position_m)
    altitude_delta_m = max(float(uav_altitude_m) - float(edge_altitude_m), 0.0)
    slant_m = slant_distance_m(horizontal_m, altitude_delta_m)
    elevation_deg = math.degrees(math.atan2(altitude_delta_m, max(horizontal_m, 1e-6)))
    los_probability = 1.0 / (1.0 + params["a"] * math.exp(-params["b"] * (elevation_deg - params["a"])))
    fspl_db = _fspl_db(slant_m, cfg.carrier_freq_ghz)
    path_loss_db = fspl_db + los_probability * params["eta_los"] + (1.0 - los_probability) * params["eta_nlos"]
    rate_mbps = _estimate_rate_mbps(path_loss_db, cfg)
    rtt_ms = _estimate_rtt_ms(rate_mbps, "a2g")
    profile = _classify_profile(rate_mbps, rtt_ms, cfg)
    return LinkEstimate(
        link_type="a2g",
        horizontal_distance_m=horizontal_m,
        slant_distance_m=slant_m,
        elevation_angle_deg=elevation_deg,
        los_probability=los_probability,
        expected_path_loss_db=path_loss_db,
        estimated_rate_mbps=rate_mbps,
        estimated_rtt_ms=rtt_ms,
        network_profile=profile,
    )


def estimate_a2a_link(
    *,
    tx_position_m: Position2D,
    tx_altitude_m: float,
    rx_position_m: Position2D,
    rx_altitude_m: float,
    cfg: LinkModelConfig,
) -> LinkEstimate:
    horizontal_m = horizontal_distance_m(tx_position_m, rx_position_m)
    altitude_delta_m = abs(float(tx_altitude_m) - float(rx_altitude_m))
    slant_m = slant_distance_m(horizontal_m, altitude_delta_m)
    elevation_deg = math.degrees(math.atan2(altitude_delta_m, max(horizontal_m, 1e-6)))
    los_probability = max(
        0.75,
        min(
            0.99,
            cfg.a2a_base_los_probability
            - 0.00008 * horizontal_m
            + 0.0005 * min(float(tx_altitude_m), float(rx_altitude_m)),
        ),
    )
    fspl_db = _fspl_db(slant_m, cfg.carrier_freq_ghz)
    path_loss_db = fspl_db + (1.0 - los_probability) * cfg.a2a_nlos_excess_loss_db
    rate_mbps = _estimate_rate_mbps(path_loss_db, cfg)
    rtt_ms = _estimate_rtt_ms(rate_mbps, "a2a")
    profile = _classify_profile(rate_mbps, rtt_ms, cfg)
    return LinkEstimate(
        link_type="a2a",
        horizontal_distance_m=horizontal_m,
        slant_distance_m=slant_m,
        elevation_angle_deg=elevation_deg,
        los_probability=los_probability,
        expected_path_loss_db=path_loss_db,
        estimated_rate_mbps=rate_mbps,
        estimated_rtt_ms=rtt_ms,
        network_profile=profile,
    )


def estimate_uav_to_edge_link(
    *,
    uav_position_m: Position2D,
    uav_altitude_m: float,
    edge_position_m: Position2D,
    edge_altitude_m: float,
    cfg: LinkModelConfig,
) -> LinkEstimate:
    if edge_altitude_m >= cfg.airborne_altitude_threshold_m:
        return estimate_a2a_link(
            tx_position_m=uav_position_m,
            tx_altitude_m=uav_altitude_m,
            rx_position_m=edge_position_m,
            rx_altitude_m=edge_altitude_m,
            cfg=cfg,
        )
    return estimate_a2g_link(
        uav_position_m=uav_position_m,
        uav_altitude_m=uav_altitude_m,
        edge_position_m=edge_position_m,
        edge_altitude_m=edge_altitude_m,
        cfg=cfg,
    )
