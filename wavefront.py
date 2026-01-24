import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Global parameters (ETpathfinder-inspired, scaled)
# ============================================================
wavelength = 1064e-9
k = 2 * np.pi / wavelength
arm_length = 10.0           # scaled ETpf arm [m]
w0 = 0.03                   # beam waist [m]
grid_size = 0.06
N = 512

# ============================================================
# Spatial grid
# ============================================================
x = np.linspace(-grid_size, grid_size, N)
X, Y = np.meshgrid(x, x)
R2 = X**2 + Y**2

# ============================================================
# Gaussian beam
# ============================================================
def gaussian_beam(R2, w0):
    return np.exp(-R2 / w0**2)

E_in = gaussian_beam(R2, w0)

# ============================================================
# Optical aberrations (surface + thermal proxy)
# ============================================================
def low_order_aberration(R2, strength=1e-9):
    """Smooth phase distortions (Zernike-like proxy)"""
    return strength * (R2 / np.max(R2)) * np.random.randn(*R2.shape)

# ============================================================
# Fresnel propagation
# ============================================================
def fresnel_propagate(E, L):
    fx = np.fft.fftfreq(N, d=(2 * grid_size) / N)
    FX, FY = np.meshgrid(fx, fx)
    H = np.exp(-1j * np.pi * wavelength * L * (FX**2 + FY**2))
    return np.fft.ifft2(np.fft.fft2(E) * H)

# ============================================================
# Interferometer arms
# ============================================================
phase_err_1 = k * low_order_aberration(R2, strength=5e-9)
phase_err_2 = k * low_order_aberration(R2, strength=5e-9)

E1 = fresnel_propagate(E_in * np.exp(1j * phase_err_1), arm_length)
E2 = fresnel_propagate(E_in * np.exp(1j * phase_err_2), arm_length)

# ============================================================
# Recombination
# ============================================================
E_dark = E1 - E2
E_bright = E1 + E2

P_dark = np.sum(np.abs(E_dark)**2)
P_bright = np.sum(np.abs(E_bright)**2)

contrast_defect = P_dark / P_bright
print(f"Contrast defect = {contrast_defect:.3e}")

# ============================================================
# Mode overlap with ideal Gaussian
# ============================================================
def mode_overlap(E, E_ref):
    num = np.abs(np.sum(E * np.conj(E_ref)))**2
    den = np.sum(np.abs(E)**2) * np.sum(np.abs(E_ref)**2)
    return num / den

overlap = mode_overlap(E_dark, E_in)
print(f"Mode overlap (dark vs ideal) = {overlap:.3e}")

# ============================================================
# Plots
# ============================================================
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(np.angle(E1), cmap='twilight')
plt.title("Arm 1 Phase")
plt.colorbar()

plt.subplot(1,3,2)
plt.imshow(np.abs(E_dark)**2)
plt.title("Dark Port Intensity")
plt.colorbar()

plt.subplot(1,3,3)
plt.imshow(np.abs(E_bright)**2)
plt.title("Bright Port Intensity")
plt.colorbar()

plt.tight_layout()
plt.show()
