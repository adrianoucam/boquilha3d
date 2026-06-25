# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np

REED_STRENGTH_FACTOR = {1.0: 0.60, 1.5: 0.75, 2.0: 0.88, 2.5: 1.00, 3.0: 1.15, 3.5: 1.32, 4.0: 1.52, 4.5: 1.75, 5.0: 2.00}
REED_LIBRARY = {
    "cane": {"mass_g": 1.37, "E_gpa": 5.9, "modal_freqs_hz": [786.27, 1157.53, 1767.41, 2266.02], "damping": [0.015, 0.011, 0.018, 0.012]},
    "legere": {"mass_g": 2.29, "E_gpa": 12.8, "modal_freqs_hz": [910.0, 1340.0, 2040.0, 2620.0], "damping": [0.018, 0.014, 0.020, 0.016]},
    "fibracell": {"mass_g": 2.23, "E_gpa": 5.23, "modal_freqs_hz": [760.0, 1120.0, 1710.0, 2190.0], "damping": [0.020, 0.016, 0.022, 0.018]},
    "venn": {"mass_g": 3.16, "E_gpa": 6.7, "modal_freqs_hz": [786.27, 1157.53, 1767.41, 2266.02], "damping": [0.015, 0.011, 0.018, 0.012]},
    "carbon": {"mass_g": 2.77, "E_gpa": 30.1, "modal_freqs_hz": [1250.0, 1840.0, 2800.0, 3580.0], "damping": [0.012, 0.010, 0.015, 0.012]},
    "bari": {"mass_g": 3.00, "E_gpa": 2.9, "modal_freqs_hz": [590.0, 870.0, 1330.0, 1710.0], "damping": [0.022, 0.018, 0.024, 0.020]},
}

def nearest_strength(value):
    allowed = np.array(sorted(REED_STRENGTH_FACTOR.keys()))
    return float(allowed[np.argmin(np.abs(allowed - value))])

class ReedModalModel:
    def __init__(self, reed_type="legere", reed_strength=3.0, tip_opening_mm=1.10, reed_width_mm=14.0, active_length_mm=28.0, lip_damping=1.0):
        if reed_type not in REED_LIBRARY:
            reed_type = "legere"
        self.reed_type = reed_type
        self.data = REED_LIBRARY[reed_type]
        self.strength = nearest_strength(reed_strength)
        self.strength_factor = REED_STRENGTH_FACTOR[self.strength]
        self.tip_opening_m = tip_opening_mm * 1e-3
        self.width_m = reed_width_mm * 1e-3
        self.active_length_m = active_length_mm * 1e-3
        self.mass_total_kg = self.data["mass_g"] * 1e-3
        self.E_pa = self.data["E_gpa"] * 1e9
        self.modal_freqs_hz = np.array(self.data["modal_freqs_hz"], dtype=float) * np.sqrt(self.strength_factor)
        self.zeta = np.array(self.data["damping"], dtype=float) * lip_damping
        participation = np.array([0.24, 0.12, 0.08, 0.06])
        self.modal_masses_kg = self.mass_total_kg * participation
        self.modal_coupling = np.array([1.0, 0.35, 0.20, 0.12])

    def pressure_threshold_pa(self):
        return float(1800.0 * self.strength_factor + 450.0 * (self.tip_opening_m * 1000.0))

    def brightness_mass_factor(self):
        ref = REED_LIBRARY["cane"]["mass_g"] * 1e-3 * 0.24
        return float(np.clip(ref / max(self.modal_masses_kg[0], 1e-12), 0.55, 1.65))

    def frf(self, freqs_hz):
        H = np.zeros_like(freqs_hz, dtype=np.complex128)
        effective_area = self.width_m * self.active_length_m * 0.35
        for m, f_nat in enumerate(self.modal_freqs_hz):
            omega = 2.0 * np.pi * freqs_hz
            omega_n = 2.0 * np.pi * f_nat
            zeta = self.zeta[m]
            mass = max(self.modal_masses_kg[m], 1e-12)
            numerator = effective_area * self.modal_coupling[m] / mass
            denominator = (omega_n**2 - omega**2) + 1j * (2.0 * zeta * omega_n * omega)
            H += numerator / denominator
        return H

    def simulate(self, pressure_pa, fs, duration, playing_f0):
        n = int(fs * duration)
        t = np.arange(n) / fs
        dt = 1.0 / fs
        nmodes = len(self.modal_freqs_hz)
        q = np.zeros((nmodes, n))
        qd = np.zeros((nmodes, n))
        drive = max(0.0, pressure_pa - self.pressure_threshold_pa())
        effective_area = self.width_m * self.active_length_m * 0.35
        for i in range(1, n):
            p_drive = drive * (0.55 + 0.35 * np.sin(2*np.pi*playing_f0*t[i]) + 0.10*np.sin(2*np.pi*2*playing_f0*t[i]))
            for m in range(nmodes):
                omega = 2*np.pi*self.modal_freqs_hz[m]
                force = p_drive * effective_area * self.modal_coupling[m]
                acc = force / max(self.modal_masses_kg[m], 1e-12) - 2*self.zeta[m]*omega*qd[m, i-1] - omega**2*q[m, i-1]
                qd[m, i] = qd[m, i-1] + acc * dt
                q[m, i] = q[m, i-1] + qd[m, i] * dt
        tip_disp = np.sum(q * self.modal_coupling[:, None], axis=0)
        tip_disp = np.clip(tip_disp, -0.25 * self.tip_opening_m, 0.92 * self.tip_opening_m)
        opening = np.maximum(self.tip_opening_m - tip_disp, 0.08 * self.tip_opening_m)
        return t, tip_disp, opening, opening * self.width_m

    def summary(self):
        return {
            "reed_type": self.reed_type,
            "reed_strength_used": self.strength,
            "reed_strength_factor": self.strength_factor,
            "reed_mass_total_g": self.mass_total_kg * 1000.0,
            "reed_E_gpa": self.E_pa / 1e9,
            "reed_active_length_mm": self.active_length_m * 1000.0,
            "reed_modal_freq_1_hz": float(self.modal_freqs_hz[0]),
            "reed_modal_freq_2_hz": float(self.modal_freqs_hz[1]),
            "reed_modal_freq_3_hz": float(self.modal_freqs_hz[2]),
            "reed_modal_freq_4_hz": float(self.modal_freqs_hz[3]),
            "reed_modal_mass_1_kg": float(self.modal_masses_kg[0]),
            "reed_brightness_mass_factor": self.brightness_mass_factor(),
        }
