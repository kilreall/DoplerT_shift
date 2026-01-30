import numpy as np 
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.optimize import curve_fit
from numba import njit, types

# Physics constants

h_ = 1.054571817e-34 # J*s
m_Rb = 1.4192261e-25 # kg
k_B = 1.38e-23 # J/K


@njit(cache=True, fastmath=True)
def make_vz_grid(TK, v0z):
    sigma = np.sqrt(k_B*TK/m_Rb)
    vmin = v0z - SIGMA_CUT*sigma
    vmax = v0z + SIGMA_CUT*sigma
    vz = np.linspace(vmin, vmax, NV)
    return vz

@njit(cache=True, fastmath=True)
def f_vz(vz, TK, v0z):
    return np.sqrt(m_Rb/(2*np.pi*k_B*TK))*np.exp(-m_Rb*(vz-v0z)**2/(2*k_B*TK))

@njit(cache=True, fastmath=True)
def Aj(tyj, dj):
    Wj = np.sqrt(W0**2 + dj**2)
    return np.cos(Wj*tyj/2) + 1j*dj/Wj*np.sin(Wj*tyj/2)

@njit(cache=True, fastmath=True)
def Bj(tyj, dj):
    Wj = np.sqrt(W0**2 + dj**2)
    return W0/Wj*np.sin(Wj*tyj/2)

@njit(cache=True, fastmath=True)
def DD(vz, d_w):
    return d_w - h_*keff**2/(2*m_Rb) - vz*keff

@njit(cache=True, fastmath=True)
def Ne(alpha_, vz, d_w, T, ty):
    d1 = DD(vz, d_w)
    d2 = d1 + alpha_*T
    d3 = d1 + 2*alpha_*T

    A1 = Aj(ty, d1)
    A2 = Aj(2*ty, d2)
    A3 = Aj(ty, d3)

    B1 = Bj(ty, d1)
    B2 = Bj(2*ty, d2)
    B3 = Bj(ty, d3)

    K1e = B1*A2*A3
    K2e = B1*B2*B3 - B2*A1.conjugate()*A3*np.exp(1j*alpha_*T**2)
    K3e = A1.conjugate()*A2.conjugate()*B3

    return np.abs(K1e)**2 + np.abs(K2e)**2 + np.abs(K3e)**2

@njit(cache=True, fastmath=True)
def Ne_a(alpha_, TK, v0z, d_w, T, ty):

    vz = make_vz_grid(TK, v0z)
    integrand = Ne(alpha_, vz, d_w, T, ty) * f_vz(vz, TK, v0z)
    return np.trapz(integrand, vz)

def fitf(alpha, g, TK, v0z, A, B, d_w, T, ty):

    alpha_ = alpha - keff*g
    
    return A*Ne_a(alpha_, TK, v0z, d_w, T, ty) + B


def show(a1, a2, na):


    a_range = np.linspace(a1, a2, na)
    P = np.array([fitf(alpha*2*np.pi, g, TK, v0z, A, B, d_w, T, ty) for alpha in a_range])

    plt.plot(a_range, P)
    for i in range(100):
        P = np.array([fitf(alpha*2*np.pi, g, TK, v0z, A, B, d_w + i, T, ty) for alpha in a_range])
        print(i)

    plt.show()

# fit template
def fitd(a_range, p):

    p0 = [g, TK, v0z, A, B, d_w, T, ty]
    popt, pcov = curve_fit(fitf, a_range*2*np.pi, p, p0)

    return 1

# parameters

keff = 2 * 2*np.pi/780e-9

# fit parameters

T = 110e-6 
ty = 20e-6 # pi/2 impulse
g = 9.8
TK = 5.4e-6 # temperature
v0z = 0 # Start central vertical velocity
# d_AC = 0 # Stark shift
A = 1 # amplitude coef
B = 0 # base coef
d_w = h_*keff**2/(2*m_Rb) # Start detuning


# Sequences

W0 = np.pi/(2*ty)

# integral parameters
NV = 1000 
SIGMA_CUT = 8.0

# data and analytics 
a1 = -6.5e8
a2 = 6.5e8
na = 500

show(a1, a2, na)
