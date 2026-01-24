import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Physical parameters

wavelength = 1064e-9
k = 2 * np.pi / wavelength

P_abs = 0.3                  # absorbed power [W]
dn_dT = 1e-5                 # thermo-optic coefficient [1/K]
kappa = 1.4                  # thermal conductivity [W/m/K]
optic_thickness = 0.05       # 5 cm optic
beam_radius = 0.03

grid_size = 0.06
N = 400
x = np.linspace(-grid_size, grid_size, N)
X, Y = np.meshgrid(x, x)
R2 = X**2 + Y**2

# ============================================================
# Temperature field (steady-state, axisymmetric proxy)
# ============================================================
def temperature_field(R2):
    T = (P_abs / (2 * np.pi * kappa)) * np.exp(-R2 / beam_radius**2)
    return gaussian_filter(T, sigma=8)

T = temperature_field(R2)

# ============================================================
# Refractive index change
# ============================================================
delta_n = dn_dT * T

# ============================================================
# Thermal phase distortion
# ============================================================
thermal_phase = k * delta_n * optic_thickness

# ============================================================
# Estimate equivalent thermal lens
# ============================================================
r = np.sqrt(R2)
phase_radial = thermal_phase[N//2, :]
coeff = np.polyfit(r[N//2:], phase_radial[N//2:], 2)
f_thermal = 1 / (2 * coeff[0] / k)

print(f"Equivalent thermal lens focal length ≈ {f_thermal:.2f} m")

# ============================================================
# Apply to Gaussian beam
# ============================================================
E0 = np.exp(-R2 / beam_radius**2)
E_out = E0 * np.exp(1j * thermal_phase)


plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(T)
plt.title("Temperature Rise [K]")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(thermal_phase)
plt.title("Thermal Phase Distortion [rad]")
plt.colorbar()

plt.tight_layout()
plt.show()
