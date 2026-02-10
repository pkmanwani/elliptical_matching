import numpy as np
import re
import matplotlib.pyplot as plt
import h5py as h5
import os
import glob
import multiprocessing
import functools
import matplotlib
import matplotlib.colors as colors
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.interpolate import interp1d
import matplotlib.patches as patches
from scipy.interpolate import RectBivariateSpline
from scipy.stats import norm
import contextlib
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
plt.rcParams['figure.dpi'] =200
matplotlib.rcParams.update({'font.size': 10})
from scipy.integrate import odeint
from functions import prediction_functions as pf
from functions import plasma_functions as plasma
from functions import beam_functions as beam
from functions import constants

def parameters(n0, E, sigma_z, Q, z):
    """
    n0 is the density of the plasma, (m^-3)
    E is the energy of the beam, (eV)
    epsxn and epsyn are the normalized emittance of the beam, (m)
    sigma_z is the bunch length, (m)
    Q is the total charge of the beam, (C)
    z is the longitudinal position of the transverse slice, (kp-1)
    """
    gamma = E/(0.511e6)+1
    wp = np.sqrt((n0*constants.e**2)/(constants.m_e*constants.epsilon_0))
    kp = wp/constants.c

    I_b_m = Q/(n0*constants.e*np.sqrt(2*np.pi)*sigma_z)
    I_b_m_n = I_b_m*kp**2
    # print(I_b_m)

    I_b_n = I_b_m_n*np.exp(-z**2/(2*(kp*sigma_z)**2))

    return I_b_n, gamma

def ellipse_shape_self(Q_k, a_k, b_k, gamma_k, xp, yp, window_k, num_points_k):
    # Constraint to ensure xp > a
    constraint_xp_positive = {'type': 'ineq', 'fun': lambda params: params[0] - a_k}

    # Constraint to ensure yp > b
    constraint_yp_positive = {'type': 'ineq', 'fun': lambda params: params[1] - b_k}

    # Original constraint to ensure xp > yp
    constraint_xp_greater_yp = {'type': 'ineq', 'fun': lambda params: params[0] - params[1]}

    # Combine all constraints in a list, including the new positivity constraints
    constraints = [constraint_xp_positive, constraint_yp_positive, constraint_xp_greater_yp]

    partial_func = functools.partial(compute_sumtot_self, Q=Q_k, a=a_k, b=b_k, gamma=gamma_k, window=window_k,
                                     num_points=num_points_k)

    # print(1)
    initial_guess = [xp, yp]
    # print(xp,yp)
    # Pass the constraint to the minimize function
    result = minimize(partial_func, initial_guess, constraints=constraints)
    optimal_xp, optimal_yp = result.x
    cost = result.fun

    return cost, optimal_xp, optimal_yp


def compute_sumtot_self(params, Q, a, b, gamma, window, num_points):
    num_points = num_points

    x = np.linspace(-window, window, num_points)
    y = np.linspace(-window, window, num_points)

    xp, yp = params

    # a = np.sqrt(2) * ab(xp, yp, gamma, epsx)
    # b = np.sqrt(2) * bb(xp, yp, gamma, epsy)
    if xp < a or yp < b or xp <  yp:
        sumtot = np.inf
    else:
        nb = Q / (np.pi * a * b)

        vz = nb * a * b / ((xp + 1) * (yp + 1))

        t = np.linspace(0.01, 0.01 + 2 * np.pi, num_points // 10)
        X_ellipse = xp * np.cos(t)
        Y_ellipse = yp * np.sin(t)
        # print(1)
        diff_ellipse_x = (1 + vz) * plasma.fex(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eix(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * beam.ebx(nb, X_ellipse, Y_ellipse, a, b)
        diff_ellipse_y = (1 + vz) * plasma.fey(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eiy(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * beam.eby(nb, X_ellipse, Y_ellipse, a, b)

        sumx = np.sum(np.multiply(diff_ellipse_x, 1 / xp) ** 2)
        sumy = np.sum(np.multiply(diff_ellipse_y, 1 / yp) ** 2)

        sumtot = sumx + sumy

        # print(nb, a, b, params, sumtot)
    return sumtot

def kbeta_x(z,model, plasma_upramp_end,sigma, length,n_pe, gamma_b,ellipticity):
    n_pe = plasma.plasma_density(z, model, plasma_upramp_end,sigma, length)*n_pe
    omega_pe = np.sqrt(n_pe*constants.e**2/(constants.epsilon_0*constants.m_e))
    omega_beta = omega_pe/np.sqrt((1+ellipticity**2)*gamma_b)
    result = omega_beta/constants.c
    return result

def kbeta_y(z,model, plasma_upramp_end,sigma, length,n_pe, gamma_b,ellipticity):
    n_pe = plasma.plasma_density(z, model,plasma_upramp_end, sigma, length)*n_pe
    omega_pe = np.sqrt(n_pe*constants.e**2/(constants.epsilon_0*constants.m_e))
    omega_beta = omega_pe*(ellipticity)/np.sqrt((1+ellipticity**2)*gamma_b)
    result = omega_beta/constants.c
    return result

def guess_flattop(n0, E, a, b, sigma_z, Q):
    #Assuming blowout
    gamma = E/(0.511e6) + 1
    #sigma_x = calculate_matched_beam(n0, gamma, epsxn)[0]
    #sigma_y = calculate_matched_beam(n0, gamma, epsyn)[0]
    #print(sigma_x,sigma_y,sigma_z)
    kpn1 = plasma.calculate_kpn1(n0)[0]
    nb = 2*beam.calculate_beam_density(Q,a*kpn1,b*kpn1,sigma_z)/n0
    #print(f"Guess Beam density: {nb}")
    #print(nb)
    #a = np.sqrt(2)*sigma_x
    #b = np.sqrt(2)*sigma_y
    alpha_b = a/b
    xp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))+1)
    yp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))-1)
    xp_g = xp
    yp_g = yp
    return xp_g,yp_g

def optimize_boundary_parameters_single(n_pe, E, a,b, sigma_z,
                                          Q, longitudinal_position, window_size=4, num_points=2000):
    """
    Optimize k-beta parameters based on input physical parameters and optimization settings.

    Parameters:
    n0 (float): Initial particle density
    E (float): Energy
    a(float): spot-size
    b(float): spot-size
    sigma_z (float): Bunch length
    Q (float): Charge
    z (float): Longitudinal position
    window_size (int, optional): Window size for the optimization algorithm. Default is 5.
    num_points (int, optional): Number of points for the optimization. Default is 2000.

    Returns:
    tuple: Optimized kbeta_x and kbeta_y parameters
    """
    # Calculate n0 based on the given parameters
    # print(n_pe)
    # print(plasma_density(zs, model, plasma_upramp_end, sigma, length))
    n0 = n_pe
    kp = plasma.calculate_kp(n0)
    # Calculate initial parameters using the provided inputs
    I_b_n, gamma = parameters(n0, E, sigma_z, Q, longitudinal_position)
    #print(f"Normalized current: {I_b_n}")
    # Get initial guesses for optimization
    xp_g, yp_g = guess_flattop(n0, E, a*kp, b*kp, sigma_z, Q)
    #print(f"Spot sizes : {a,b}")
    #print(f"Guess {xp_g,yp_g}")

    # Optimize ellipse shape parameters
    cost, xp_op, yp_op = ellipse_shape_self(I_b_n, a*kp, b*kp, gamma, xp_g, yp_g, window_size, num_points)
    # Calculate ellipticity (assumed to be needed for kbeta calculation)
    ellipticity = xp_op / yp_op

    return xp_op, yp_op, ellipticity

def ode_plasma_estimate_ellipticity_corrected_flattop(vars, z, Q, emit_nx, emit_ny, sigma_z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe,E,window_size,num_points,min_density):
    beta_x, alpha_x, beta_y, alpha_y = vars
    kp = plasma.calculate_kp(n_pe)
    gamma_b = E / 0.511e6 + 1
    a = np.sqrt(2)*beam.sigma_beam(beta_x,emit_nx,gamma_b)
    b = np.sqrt(2)*beam.sigma_beam(beta_y, emit_ny, gamma_b)
    #print(f"Normalize beam {a,b}")
    density_value = plasma.plasma_density(z, model, plasma_upramp_end, plasma_sigma, plasma_length)


    # print(n_pe)
    if density_value < min_density:
        ellipticity = 1.0
    else:
        xp, yp, ellipticity = optimize_boundary_parameters_single(density_value * n_pe, E, a,
                                                                  b, sigma_z, Q, 0, window_size, num_points)
    #print(f"Ellipticity : {ellipticity}")
    k_x = kbeta_x(z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, gamma_b, ellipticity)
    k_y = kbeta_y(z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, gamma_b, ellipticity)
    #print(k_x * beta_x)
    #print(k_y * beta_y)
    dbeta_xdt = -2 * alpha_x
    dbeta_ydt = -2 * alpha_y
    dalpha_xdt = -(1 + (-alpha_x) ** 2) / beta_x + (k_x ** 2) * beta_x
    dalpha_ydt = -(1 + (-alpha_y) ** 2) / beta_y + (k_y ** 2) * beta_y

    #print(beta_x,alpha_x,beta_y,alpha_y)
    #print(dbeta_xdt, dalpha_xdt, dbeta_ydt, dalpha_ydt)
    return [dbeta_xdt, dalpha_xdt, dbeta_ydt, dalpha_ydt]

def ode_plasma_axisymmetric(vars,zs,model,plasma_upramp_end,sigma,length,n_pe,E,ellipticity=1):
    gamma_b = E / 0.511e6 + 1
    beta_x, alpha_x, beta_y, alpha_y  = vars
    #define plasma density
    k_x = kbeta_x(zs, model,plasma_upramp_end,sigma,length,n_pe,gamma_b,ellipticity=1)
    k_y = kbeta_y(zs, model,plasma_upramp_end,sigma,length,n_pe,gamma_b,ellipticity=1)
    dbeta_xdt = -2 * alpha_x
    dbeta_ydt = -2 * alpha_y
    dalpha_xdt = -(1 + (-alpha_x) ** 2) / beta_x + (k_x ** 2) * beta_x
    dalpha_ydt = -(1 + (-alpha_y) ** 2) / beta_y + (k_y ** 2) * beta_y
    #print(dalpha_xdt,dalpha_ydt)
    return [dbeta_xdt, dalpha_xdt,dbeta_ydt,dalpha_ydt]

#Plasma
n0_base = 3e22
n_pe= n0_base
plasma_half_length = 240e-6
plasma_sigma = 5e-6
kpn1=pf.plasma.calculate_kpn1(n_pe)
print(f"Plasma skin depth: {kpn1[0]}")
print(f"Plasma wavelength: {kpn1[1]}")
min_density = 1e-4

#Beam (2) reversed
emit_nx = 4.79e-6
emit_ny = 11.6e-6
sigma_x = 59e-6
sigma_y = 5.36e-6
sigma_z = 13.9e-6
Q =1.6e-9
nb = beam.calculate_beam_density(Q, sigma_x, sigma_y, sigma_z)/n0_base
print(nb)
E = 10e9
gamma = E/0.511e6 + 1
gamma_b = gamma
#Numerical long beam
window_size=4
num_points=500

#Define simulation length
plasma_points = 500
#extra_length = 5e-2
zs_plasma = np.linspace(-plasma_half_length-4*plasma_sigma,plasma_half_length+4*plasma_sigma,plasma_points)
drift_length = 40e-2
drift_points = 200
zs_drift = np.linspace(plasma_half_length+4*plasma_sigma,plasma_half_length+4*plasma_sigma+drift_length,drift_points)
zs = np.concatenate((zs_plasma,zs_drift))
#ellipticity = 2
ellipticity = 1
plasma_upramp_end = 0
model='gaussian'


#Twiss parameters at waist
beta_x0 = beam.beta_beam(gamma_b, sigma_x, emit_nx)
beta_y0 = beam.beta_beam(gamma_b, sigma_y, emit_ny)
print(f"Beta at waist: {beta_x0,beta_y0}")
alpha_x0 = 0
alpha_y0 = 0
initial_drift = [beta_x0,alpha_x0,beta_y0,alpha_y0]
#Lets start with them
solution_drift = odeint(pf.ode_drift, initial_drift, zs)
solution_plasma = odeint(ode_plasma_estimate_ellipticity_corrected_flattop, initial_drift, zs,  args=(Q, emit_nx, emit_ny, sigma_z, model, plasma_upramp_end, plasma_sigma, plasma_half_length, n_pe, E,window_size,num_points,min_density),rtol=1e-6, atol=1e-8, mxstep=10000)
solution_axi = odeint(pf.ode_plasma_axisymmetric, initial_drift, zs,  args=(model, plasma_upramp_end, plasma_sigma, plasma_half_length, n_pe, E,1),rtol=1e-6, atol=1e-8, mxstep=10000)
#Drift
beta_x_drift = solution_drift[:,0]
alpha_x_drift = solution_drift[:,1]
beta_y_drift = solution_drift[:,2]
alpha_y_drift = solution_drift[:,3]
#Plasma
beta_x_plasma = solution_plasma[:,0]
alpha_x_plasma = solution_plasma[:,1]
beta_y_plasma = solution_plasma[:,2]
alpha_y_plasma = solution_plasma[:,2]

#Assuming axisymmetry
beta_x_axi = solution_axi[:, 0]
alpha_x_axi = solution_axi[:, 1]
beta_y_axi = solution_axi[:, 2]
alpha_y_axi = solution_axi[:, 3]

sigma_x_plasma = np.sqrt(beta_x_plasma*emit_nx/gamma_b)
sigma_y_plasma = np.sqrt(beta_y_plasma*emit_ny/gamma_b)
sigma_x_axi = np.sqrt(beta_x_axi*emit_nx/gamma_b)
sigma_y_axi = np.sqrt(beta_y_axi*emit_ny/gamma_b)
sigma_x_drift = np.sqrt(beta_x_drift*emit_nx/gamma_b)
sigma_y_drift = np.sqrt(beta_y_drift*emit_ny/gamma_b)

# Plot the solution but reverse it
fig, (ax2, ax1) = plt.subplots(2, 1, figsize=(6, 8), sharex=True)
# Adjust space between subplots
plt.subplots_adjust(hspace=0.06)

sigma_x_drift_line, = ax1.plot(zs, sigma_y_drift*1e6, color='orange', label='x (vacuum)')
sigma_x_line, = ax1.plot(zs, sigma_y_plasma*1e6, color='red', label=r'x ($\alpha_p$)')
sigma_x_axi_line, = ax1.plot(zs, sigma_y_axi*1e6, color='red', linestyle='dotted',label=r'x ($\alpha_p=1$)')
sigma_y_drift_line, = ax1.plot(zs, sigma_x_drift*1e6, color='blue', label='y (vacuum)')
sigma_y_line, = ax1.plot(zs, sigma_x_plasma*1e6, color='green', label=r'y ($\alpha_p$)')
sigma_y_axi_line, = ax1.plot(zs, sigma_x_axi*1e6, color='green', linestyle='dotted',label=r'y ($\alpha_p=1$)')
#density_line, =  ax2.plot(zs_all, density_asym,color='pink', label=r'$n_b$ ($\alpha_p$)')
# Plot density and ellipticity on ax2
#ax1.plot(zs_all, ellipticity_all, label='Ellipticity')
#ax1.plot(zs_all, density_all, color='purple', label='Density')
#ax1.plot(zst,ellipticity_all, label=r'$\alpha_p$ (flattop)')
#blank_handle, = ax1.plot(np.NaN, np.NaN, '-', color='none', label='')
handles, labels = ax1.get_legend_handles_labels()
#handles, labels = ax1.get_legend_handles_labels()
#handles.append(blank_handle)  # Adding the blank line to the handles list
#labels.append('')  # Adding an empty string as a label

#density_line, = ax1.plot(-zs_drift, np.multiply(density, 100), color='purple', label='Plasma profile (a.u.)')
#handles.append(density_line)  # Adding the blank line to the handles list
#labels.append('Plasma profile (a.u.)')
#ax1.set_ylim(0, 5e2)
#ax2.set_yticks(np.linspace(0, 200, num=5))
#ax1.set_xlim(-0.4, 0.4)

# Add labels for the first subplot
ax1.set_ylabel(r'$\sigma$ ($\mu$m)')

# Second subplot for beta_x and beta_y
beta_x_drift_line, = ax2.plot(zs, beta_y_drift*1e2, color='orange', label='x (vacuum)')
#ax2.plot(-zs_drift,ellipticity_all, label='$\alpha_p$')
beta_x_line, = ax2.plot(zs, beta_y_plasma*1e2, color='red', label='x ($\alpha_p$)')
beta_x_line_axi, = ax2.plot(zs, beta_y_axi*1e2, color='red', linestyle='dotted', label='x ($\alpha_p=1$)')
#beta_x_wrong_line, = ax2.plot(zs_all, beta_x_plasma_wrong*1e2, color='red', linestyle='dotted', label='x (axi)')
beta_y_drift_line, = ax2.plot(zs, beta_x_drift*1e2, color='blue', label='y (vacuum)')
beta_y_line, = ax2.plot(zs, beta_x_plasma*1e2, color='green', label='y ($\alpha_p$)')
beta_y_line_axi, = ax2.plot(zs, beta_x_axi*1e2, color='green', linestyle='dotted', label='x ($\alpha_p=1$)')

#beta_y_wrong_line, = ax2.plot(zs_all, beta_y_plasma_wrong*1e2, color='green', linestyle='dotted', label='y (axi)')
#ellipticity_all = np.array(ellipticity_all)
#density_all = np.array(density_all)
#zs_all_full = np.concatenate([-zs_all[::-1], zs_all])
#ellipticity_all_full = np.concatenate([ellipticity_all[::-1], ellipticity_all])
#density_full = np.concatenate([density[::-1], density])  # if symmetric

# Plot
#ax2.plot(zs_all, ellipticity_all, label='Ellipticity')
#ax2.plot(zs_all, density_all, color='purple', label='Plasma density')

# Plot density and ellipticity on ax2
#ax2.plot(density, ellipticity_all, color='purple', label='Ellipticity')
#density_line2, = ax2.plot(-zs_drift, np.multiply(density, 1), color='purple', label='Plasma profile (a.u.)')
#ax2.set_ylim(0, 3)
#ax2.set_xlim(-0.06, 0.06)
#ax2.set_yticks(np.linspace(0, 2, num=5))
#plt.xticks(np.linspace(-0.04, 0.04, num=3))
# Add labels for the second subplot
ax2.set_ylabel(r'$\beta$ (cm)')
ax1.set_xlabel('z (m)')

#blank_handle2, = ax1.plot(np.NaN, np.NaN, '-', color='none', label='')

# Add a single legend
fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(0.44, 1.02), fancybox=True, shadow=True, ncol=3,fontsize=12)
plt.suptitle(rf"Charge: {Q*1e9:.2f}, Plasma density : {n0_base/1e6} $cm^-3$, $\frac{{\sigma_x}}{{\sigma_y}}$:{sigma_y/sigma_x:.2f}")
# Save the plot
plt.savefig(f'sigma_beta_10_1.png', bbox_inches='tight')
plt.show()
plt.close()
