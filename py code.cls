#!/usr/bin/env python3
"""
Wireless Charging System for Electric Vehicle (EV) — SS Resonant IPT Model
Author: (you)
Python 3.9+ | numpy, matplotlib (scipy optional for golden-section, but not required)

What this script does:
- Models a Series–Series (SS) compensated inductive power transfer (IPT) link
- Tx and Rx coils with mutual inductance M = k * sqrt(L1 * L2)
- Frequency sweep to find power, currents, and efficiency
- Misalignment model: k = k0 * exp(-(dx/ax)^2 - (dy/ay)^2) * exp(-(gap/ag))
- Simple hill-climb controller to tune frequency to maximize delivered power
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from typing import Tuple, Dict, List, Callable, Optional

# -----------------------------
# Utility dataclasses
# -----------------------------

@dataclass
class Coil:
    L: float          # Inductance [H]
    R: float          # Series resistance [Ohm]
    C_series: float   # Series compensation capacitor [F]

@dataclass
class Load:
    R_ac: float       # Equivalent AC load seen by Rx at fundamental [Ohm]

@dataclass
class LinkGeom:
    k0: float         # Nominal coupling at perfect alignment and nominal gap
    gap: float        # Air gap [m]
    dx: float = 0.0   # Lateral offset x [m]
    dy: float = 0.0   # Lateral offset y [m]

@dataclass
class MisalignmentModel:
    ax: float = 0.15   # lateral decay length x [m]
    ay: float = 0.15   # lateral decay length y [m]
    ag: float = 0.25   # gap decay length [m]
    def _call_(self, geom: LinkGeom) -> float:
        # Smooth exponential roll-off of coupling with misalignment and gap
        return geom.k0 * math.exp(- (geom.dx / self.ax)*2 - (geom.dy / self.ay)*2) * math.exp(- (geom.gap / self.ag))

@dataclass
class Source:
    V_rms: float  # inverter fundamental RMS voltage [V]

@dataclass
class SystemParams:
    tx: Coil
    rx: Coil
    load: Load
    source: Source
    misalign: MisalignmentModel
    geom: LinkGeom


# -----------------------------
# Core IPT math (SS compensation)
# -----------------------------

def complex_impedance_series(L: float, C: float, R: float, w: float) -> complex:
    """Z = R + j*w*L + 1/(j*w*C)"""
    jwL = 1j * w * L
    one_over_jwC = -1j / (w * C) if C > 0 else complex(0.0, 0.0)
    return R + jwL + one_over_jwC

def solve_currents(params: SystemParams, w: float, k: float) -> Tuple[complex, complex]:
    """
    Solve linear system for currents I1 (Tx) and I2 (Rx):
    [V1] = [Z1  j*w*M] [I1]
    [ 0]   [j*w*M  Z2] [I2]
    where M = k*sqrt(L1*L2), Z1 = Tx series branch, Z2 = Rx series branch + load.
    """
    tx, rx, load, source = params.tx, params.rx, params.load, params.source
    M = k * math.sqrt(tx.L * rx.L)
    Z1 = complex_impedance_series(tx.L, tx.C_series, tx.R, w)
    Z2 = complex_impedance_series(rx.L, rx.C_series, rx.R, w) + load.R_ac
    jwM = 1j * w * M

    # Solve 2x2 system
    # V1 = Z1*I1 + jwM*I2
    # 0  = jwM*I1 + Z2*I2
    # From second eq: I1 = -(Z2/jwM) * I2 (unless jwM=0)
    # Use linear solver for robustness
    A = np.array([[Z1, jwM],
                  [jwM, Z2]], dtype=complex)
    b = np.array([source.V_rms, 0.0+0.0j], dtype=complex)
    I1, I2 = np.linalg.solve(A, b)
    return I1, I2

def power_and_efficiency(params: SystemParams, w: float, k: float) -> Dict[str, float]:
    I1, I2 = solve_currents(params, w, k)
    tx, rx, load, source = params.tx, params.rx, params.load, params.source

    # Powers (using RMS phasors): P = Re{V * I*}
    # Load power (resistive): P_load = |I2|^2 * R_load
    P_load = (abs(I2)**2) * load.R_ac

    # Copper losses
    P_tx_cu = (abs(I1)**2) * tx.R
    P_rx_cu = (abs(I2)**2) * rx.R

    # Source input power
    # V1 phasor is source.V_rms at angle 0; input current is I1
    P_in = (source.V_rms * np.conjugate(I1)).real

    # Some numerical safety: negative due to numerical quirks -> clip
    P_in = max(P_in, 0.0)

    # Efficiency
    eta = P_load / P_in if P_in > 1e-9 else 0.0

    return {
        "P_in": float(P_in),
        "P_load": float(P_load),
        "eta": float(eta),
        "I1_rms": float(abs(I1)),
        "I2_rms": float(abs(I2))
    }

def coupling_from_geom(params: SystemParams) -> float:
    return params.misalign(params.geom)


# -----------------------------
# Frequency utilities
# -----------------------------

def resonant_cap(L: float, f0: float) -> float:
    """Series capacitor value to resonate with L at f0: C = 1/( (2πf0)^2 * L )"""
    w0 = 2 * math.pi * f0
    return 1.0 / (w0**2 * L)

def sweep_frequency(params: SystemParams, f_start: float, f_stop: float, num: int, k: Optional[float] = None):
    freqs = np.linspace(f_start, f_stop, num)
    k_val = coupling_from_geom(params) if k is None else k
    P_in, P_load, eta = [], [], []
    I1s, I2s = [], []
    for f in freqs:
        res = power_and_efficiency(params, 2*math.pi*f, k_val)
        P_in.append(res["P_in"]); P_load.append(res["P_load"]); eta.append(res["eta"])
        I1s.append(res["I1_rms"]); I2s.append(res["I2_rms"])
    return freqs, np.array(P_in), np.array(P_load), np.array(eta), np.array(I1s), np.array(I2s)

# -----------------------------
# Simple maximum-power controller (perturb & observe on frequency)
# -----------------------------

class MPPTFrequencyController:
    """
    Simple hill-climb on frequency to maximize delivered power P_load.
    Not a real-time digital control model, but demonstrates adaptation.
    """
    def _init_(self, f_min: float, f_max: float, f_init: float, df_init: float):
        self.f_min = f_min
        self.f_max = f_max
        self.f = np.clip(f_init, f_min, f_max)
        self.df = df_init
        self.last_power = None
        self.last_dir = 1.0

    def step(self, params: SystemParams) -> Tuple[float, Dict[str, float]]:
        k = coupling_from_geom(params)
        metrics = power_and_efficiency(params, 2*math.pi*self.f, k)
        P = metrics["P_load"]

        if self.last_power is None:
            self.last_power = P
            return self.f, metrics

        if P >= self.last_power:
            # keep direction, slightly increase step
            self.f += self.last_dir * self.df
            self.df *= 1.05
            self.last_power = P
        else:
            # reverse direction and shrink step
            self.last_dir *= -1.0
            self.df *= 0.5
            self.f += self.last_dir * self.df
            self.last_power = P

        # bounds
        if self.f < self.f_min:
            self.f = self.f_min; self.last_dir = 1.0
        if self.f > self.f_max:
            self.f = self.f_max; self.last_dir = -1.0

        return self.f, metrics


# -----------------------------
# Demo / Visualization
# -----------------------------

def run_demo():
    # --- Design targets (typical WPT for EV uses 85 kHz region per SAE J2954) ---
    f0 = 85e3            # design resonant frequency [Hz]
    V_in = 300.0         # inverter fundamental RMS [V] (e.g., ~425 Vdc bus -> 300 Vrms fundamental)
    L1 = 200e-6          # Tx inductance [H]
    L2 = 200e-6          # Rx inductance [H]
    R1 = 0.15            # Tx copper loss [Ohm]
    R2 = 0.12            # Rx copper loss [Ohm]
    k0 = 0.2             # nominal coupling at perfect align + nominal gap (typical order)
    gap = 0.18           # 18 cm air gap (pad-to-vehicle) [m]
    RL = 8.0             # Equivalent AC load [Ohm] (models rectifier+battery at operating point)

    # Compute series capacitors for resonance at f0
    C1 = resonant_cap(L1, f0)
    C2 = resonant_cap(L2, f0)

    # Build parameter set
    params = SystemParams(
        tx=Coil(L=L1, R=R1, C_series=C1),
        rx=Coil(L=L2, R=R2, C_series=C2),
        load=Load(R_ac=RL),
        source=Source(V_rms=V_in),
        misalign=MisalignmentModel(ax=0.18, ay=0.18, ag=0.35),
        geom=LinkGeom(k0=k0, gap=gap, dx=0.0, dy=0.0)
    )

    print("System parameters:")
    for k, v in asdict(params).items():
        print(f"  {k}: {v}")
    print()

    # --- Baseline frequency sweep ---
    f_span = (60e3, 110e3)
    freqs, Pin, Pload, eta, I1, I2 = sweep_frequency(params, f_span[0], f_span[1], num=500)

    f_opt_idx = np.argmax(Pload)
    f_opt = freqs[f_opt_idx]
    print(f"Baseline max P_load at {f_opt/1e3:.1f} kHz: {Pload[f_opt_idx]:.1f} W, efficiency {eta[f_opt_idx]*100:.1f}%")

    # --- Plot baseline ---
    plt.figure()
    plt.title("Wireless Charging — Frequency Sweep (Aligned)")
    plt.plot(freqs/1e3, Pload, label="P_load [W]")
    plt.plot(freqs/1e3, Pin, label="P_in [W]")
    plt.plot(freqs/1e3, 100*eta, label="Efficiency [%]")
    plt.xlabel("Frequency [kHz]")
    plt.ylabel("Value (W or %)")
    plt.grid(True)
    plt.legend()

    # --- Misalignment scenario: car shifts laterally during parking ---
    # Simulate a timeline where the vehicle moves, reducing k, and a controller tunes frequency
    steps = 120
    t = np.arange(steps)  # arbitrary time steps
    dx_profile = np.linspace(0.00, 0.20, steps)   # up to 20 cm offset
    dy_profile = np.zeros_like(dx_profile)
    gap_profile = gap * np.ones_like(dx_profile)

    ctrl = MPPTFrequencyController(f_min=60e3, f_max=110e3, f_init=f_opt, df_init=200.0)  # Hz

    f_hist, P_hist, eta_hist, k_hist = [], [], [], []
    for i in range(steps):
        params.geom.dx = float(dx_profile[i])
        params.geom.dy = float(dy_profile[i])
        params.geom.gap = float(gap_profile[i])

        f_cmd, metrics = ctrl.step(params)
        f_hist.append(f_cmd)
        P_hist.append(metrics["P_load"])
        eta_hist.append(metrics["eta"]*100.0)
        k_hist.append(coupling_from_geom(params))

    f_hist = np.array(f_hist); P_hist = np.array(P_hist); eta_hist = np.array(eta_hist); k_hist = np.array(k_hist)

    # --- Plot controller behavior under misalignment ---
    plt.figure()
    plt.title("Frequency Controller under Misalignment (Perturb & Observe)")
    plt.plot(t, f_hist/1e3, label="f_cmd [kHz]")
    plt.plot(t, P_hist, label="P_load [W]")
    plt.plot(t, eta_hist, label="Efficiency [%]")
    plt.plot(t, k_hist, label="Coupling k")
    plt.xlabel("Time step")
    plt.grid(True)
    plt.legend()

    # --- Show current magnitudes at optimal point (aligned) ---
    I1_opt, I2_opt = I1[f_opt_idx], I2[f_opt_idx]
    print(f"At optimal aligned frequency {f_opt/1e3:.2f} kHz:")
    print(f"  Tx current (RMS): {I1_opt:.2f} A")
    print(f"  Rx current (RMS): {I2_opt:.2f} A")

    # --- Safety quick checks (for design intuition) ---
    V_tx_cap_rms = I1_opt * (1/(2*math.pi*f_opt*C1))
    print(f"  Tx series capacitor reactance |Xc1|: {1/(2*math.pi*f_opt*C1):.2f} Ohm, voltage (approx): {V_tx_cap_rms:.1f} Vrms")

    plt.show()


# -----------------------------
# Entry
# -----------------------------

if _name_ == "_main_":
    run_demo()