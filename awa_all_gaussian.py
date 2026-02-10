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
n0_base = 1e20
n_pe= n0_base
kpn1=pf.plasma.calculate_kpn1(n_pe)
print(kpn1)
window_size=4
num_points=100
# Declare intrinsic parameters
emit_nx = 200e-6
emit_ny = 2e-6
sigma_z = 600e-6
Q =3.0e-9
E = 63e6
gamma = E/0.511e6 + 1
gamma_b = gamma
#Define plasma parameters
points = 20
#emittance_n_x = 0.9e-6
plasma_length = 2e-2
plasma_sigma = 0.2e-2
#extra_length = 5e-2
zs = np.linspace(0,plasma_length+4*plasma_sigma, points)
#ellipticity = 2
ellipticity_2 = 1
plasma_upramp_end = 0
model='gaussian'

#Lets first get the initial beta function
#beta_x,beta_y -> f(alpha_p, plasma_density)
#alpha_p -> g(sigma_x,sigma_y, plasma_density)
#sigma_x, sigma_y -> h(beta_x,beta_y,emittance_x,emittance_y)
emit_nx = 200e-6
emit_ny = 2e-6
E = 63e6
gamma = E/0.511e6 + 1
gamma_b = gamma

#Normalized matched beam
def ab(xp, yp, gamma, epsx):
    return np.sqrt(1/np.sqrt(plasma.Kx(xp, yp, gamma))*epsx)

def bb(xp, yp, gamma, epsy):
    return np.sqrt(1/np.sqrt(plasma.Ky(xp, yp, gamma))*epsy)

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

def guess_adiabatic_gaussian(n0, E, epsxn, epsyn, sigma_z, Q):
    #Assuming blowout
    gamma = E/(0.511e6) + 1
    sigma_x = calculate_matched_beam_axisymmetric(n0, gamma, epsxn)[0]
    sigma_y = calculate_matched_beam_axisymmetric(n0, gamma, epsyn)[0]
    #print(sigma_x,sigma_y,sigma_z)
    #print(nb)
    nb = beam.calculate_beam_density(Q, sigma_x,sigma_y, sigma_z) / n0
    print(f"Guess Beam density: {nb}")
    a = sigma_x * plasma.calculate_kp(n0)
    b = sigma_y * plasma.calculate_kp(n0)
    alpha_b = a/b
    xp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))+1)
    yp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))-1)
    xp_g = xp
    yp_g = yp
    return xp_g,yp_g


def ellipse_shape_g_self(Q_k, a_k, b_k, gamma_k, xp, yp, window_k, num_points_k):
    # Constraint to ensure xp > a
    constraint_xp_positive = {'type': 'ineq', 'fun': lambda params: params[0] - a_k}

    # Constraint to ensure yp > b
    constraint_yp_positive = {'type': 'ineq', 'fun': lambda params: params[1] - b_k}

    # Original constraint to ensure xp > yp
    constraint_xp_greater_yp = {'type': 'ineq', 'fun': lambda params: params[0] - params[1]}

    # Original constraint to ensure xp / yp < sqrt(epsx/epsy)
    # constraint_ellip = {'type': 'ineq', 'fun': lambda params: 1 - params[0]/params[1]}

    # Combine all constraints in a list, including the new positivity constraints
    # constraints = [constraint_xp_positive, constraint_yp_positive, constraint_xp_greater_yp, constraint_ellip]
    constraints = [constraint_xp_positive, constraint_yp_positive, constraint_xp_greater_yp]

    partial_func = functools.partial(compute_sumtot_g_self, Q=Q_k, a=a_k, b=b_k, gamma=gamma_k, window=window_k,
                                     num_points=num_points_k)

    # print(1)
    initial_guess = [xp, yp]

    # Pass the constraint to the minimize function
    result = minimize(partial_func, initial_guess, constraints=constraints)
    optimal_xp, optimal_yp = result.x
    cost = result.fun
    # print(optimal_xp / optimal_yp)
    # a = ab(optimal_xp, optimal_yp, gamma_k, a_k)
    # b = bb(optimal_xp, optimal_yp, gamma_k, b_k)

    return cost, optimal_xp, optimal_yp


def compute_sumtot_g_self(params, Q, a, b, gamma, window, num_points):
    num_points = num_points

    x = np.linspace(-window, window, num_points)
    y = np.linspace(-window, window, num_points)

    xp, yp = params

    # a = ab(xp, yp, gamma, epsx)
    # b = bb(xp, yp, gamma, epsy)
    if xp < a or yp < b or xp < 0.9999 * yp:
        sumtot = np.inf
    else:
        nb = Q / (np.pi * a * b * 2)

        t = np.linspace(0.01, 0.01 + 2 * np.pi, num_points // 10)
        X_ellipse = xp * np.cos(t)
        Y_ellipse = yp * np.sin(t)

        vz = nb * a * b / ((xp + 1) * (yp + 1))
        efieldx_asym, efieldy_asym = beam.efield_gaussian(a, b, num_points, nb, window)[2:]
        efieldx_interpolator = RectBivariateSpline(x, y, efieldx_asym)
        efieldy_interpolator = RectBivariateSpline(x, y, efieldy_asym)

        diff_ellipse_x = (1 + vz) * plasma.fex(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eix(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * efieldx_interpolator.ev(Y_ellipse, X_ellipse)
        diff_ellipse_y = (1 + vz) * plasma.fey(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eiy(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * efieldy_interpolator.ev(Y_ellipse, X_ellipse)

        sumx = np.sum((diff_ellipse_x / xp) ** 2)
        sumy = np.sum((diff_ellipse_y / yp) ** 2)

        sumtot = sumx + sumy
        # print(nb, a, b, params, sumtot)
    return sumtot

def beta_matched_x(n_pe, gamma_b,ellipticity):
    omega_pe = np.sqrt(n_pe*constants.e**2/(constants.epsilon_0*constants.m_e))
    omega_beta = omega_pe/np.sqrt((1+(ellipticity**2))*gamma_b)
    result = omega_beta/constants.c
    return 1/result

def beta_matched_y(n_pe, gamma_b,ellipticity):
    omega_pe = np.sqrt(n_pe * constants.e ** 2 / (constants.epsilon_0 * constants.m_e))
    omega_beta = omega_pe*ellipticity/np.sqrt((1+(ellipticity**2))*gamma_b)
    result = omega_beta/constants.c
    return 1/result

def ellipse_shape_self_adiabatic_gaussian(Q_k, epsx_k, epsy_k, gamma_k, xp, yp, window_k, num_points_k):
    # Constraint to ensure xp > a
    constraint_xp_positive = {'type': 'ineq',
                              'fun': lambda params: params[0] - ab(params[0], params[1], gamma_k, epsx_k)}

    # Constraint to ensure yp > b
    constraint_yp_positive = {'type': 'ineq',
                              'fun': lambda params: params[1] - bb(params[0], params[1], gamma_k, epsy_k)}

    # Original constraint to ensure xp > yp
    constraint_xp_greater_yp = {'type': 'ineq', 'fun': lambda params: params[0] - params[1]}

    # Combine all constraints in a list, including the new positivity constraints
    constraints = [constraint_xp_positive, constraint_yp_positive, constraint_xp_greater_yp]

    partial_func = functools.partial(compute_sumtot_self_adiabatic_gaussian, Q=Q_k, epsx=epsx_k, epsy=epsy_k, gamma=gamma_k,
                                     window=window_k, num_points=num_points_k)

    # print(1)
    initial_guess = [xp, yp]
    # Pass the constraint to the minimize function
    result = minimize(partial_func, initial_guess, constraints=constraints)
    optimal_xp, optimal_yp = result.x
    cost = result.fun

    a = ab(optimal_xp, optimal_yp, gamma_k, epsx_k)
    b =  bb(optimal_xp, optimal_yp, gamma_k, epsy_k)

    return cost, optimal_xp, optimal_yp, a, b
def compute_sumtot_self_adiabatic_gaussian(params, Q, epsx, epsy, gamma, window, num_points):
    num_points = num_points

    x = np.linspace(-window, window, num_points)
    y = np.linspace(-window, window, num_points)

    xp, yp = params

    a = ab(xp, yp, gamma, epsx)
    b = bb(xp, yp, gamma, epsy)
    if xp < a or yp < b or xp < 0.999 * yp:
        sumtot = np.inf
    else:
        nb = Q / (2*np.pi * a * b)

        vz = nb * a * b / ((xp + 1) * (yp + 1))

        t = np.linspace(0.01, 0.01 + 2 * np.pi, num_points // 10)
        X_ellipse = xp * np.cos(t)
        Y_ellipse = yp * np.sin(t)

        efieldx_asym, efieldy_asym = beam.efield_gaussian(a, b, num_points, nb, window)[2:]
        efieldx_interpolator = RectBivariateSpline(x, y, efieldx_asym)
        efieldy_interpolator = RectBivariateSpline(x, y, efieldy_asym)

        diff_ellipse_x = (1 + vz) * plasma.fex(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eix(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * efieldx_interpolator.ev(Y_ellipse, X_ellipse)
        diff_ellipse_y = (1 + vz) * plasma.fey(X_ellipse, Y_ellipse, xp, yp) - vz * plasma.eiy(X_ellipse, Y_ellipse, xp,
                                                                                               yp) + (
                                     1 - vz) * efieldy_interpolator.ev(Y_ellipse, X_ellipse)

        sumx = np.sum((diff_ellipse_x / xp) ** 2)
        sumy = np.sum((diff_ellipse_y / yp) ** 2)

        sumtot = sumx + sumy
        # print(nb, a, b, params, sumtot)
    return sumtot

def match_beta_parameters_single_adiabatic_gaussian(n_pe, E, epsxn, epsyn, sigma_z, Q, longitudinal_position, window_size=5,
                                           num_points=2000):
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

    n0 = n_pe
    gamma = E / 0.511e6 + 1
    xp_op, yp_op, ellipticity = optimize_boundary_parameters_single_emittance_gaussian(n_pe, E, epsxn, epsyn, sigma_z, Q,
                                                                              longitudinal_position, window_size,
                                                                              num_points)
    print(f"Adiabatic Ellipticity : {ellipticity}")
    # Calculate kbeta parameters
    beta_x = beta_matched_x(n0, gamma, ellipticity)
    beta_y = beta_matched_y(n0, gamma, ellipticity)

    return beta_x, beta_y

def optimize_boundary_parameters_single_emittance_gaussian(n_pe, E, epsxn, epsyn, sigma_z,
                                          Q, longitudinal_position, window_size=4, num_points=2000):
    """
    Optimize k-beta parameters based on input physical parameters and optimization settings.

    Parameters:
    n0 (float): Initial particle density
    E (float): Energy
    epsxn (float): Normalized emittance in the x-direction
    epsyn (float): Normalized emittance in the y-direction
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

    # Calculate initial parameters using the provided inputs
    I_b_n, epsx, epsy, gamma = parameters_emittance(n0, E, epsxn, epsyn, sigma_z, Q, longitudinal_position)

    # Get initial guesses for optimization
    xp_g, yp_g = guess_adiabatic_gaussian(n0, E, epsxn, epsyn, sigma_z, Q)

    # Optimize ellipse shape parameters
    cost, xp_op, yp_op, a_op, b_op = ellipse_shape_self_adiabatic_gaussian(I_b_n, epsx, epsy, gamma, xp_g, yp_g, window_size, num_points)

    # Calculate ellipticity (assumed to be needed for kbeta calculation)
    ellipticity = xp_op / yp_op

    return xp_op, yp_op, ellipticity

def guess_gaussian(n0, E, a, b, sigma_z, Q):
    #Assuming blowout
    gamma = E/(0.511e6) + 1
    #sigma_x = calculate_matched_beam(n0, gamma, epsxn)[0]
    #sigma_y = calculate_matched_beam(n0, gamma, epsyn)[0]
    #print(sigma_x,sigma_y,sigma_z)
    kpn1 = plasma.calculate_kpn1(n0)[0]
    nb = beam.calculate_beam_density(Q,a*kpn1,b*kpn1,sigma_z)/n0
    print(f"Guess Beam density: {nb}")
    #print(nb)
    #a = np.sqrt(2)*sigma_x
    #b = np.sqrt(2)*sigma_y
    alpha_b = a/b
    xp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))+1)
    yp = a*np.sqrt((alpha_b**2-1)/(2*(alpha_b)**2))*np.sqrt(np.sqrt(1 + ((4*(alpha_b*nb)**2)/((alpha_b**2-1)**2)))-1)
    xp_g = xp
    yp_g = yp
    return xp_g,yp_g

def optimize_boundary_parameters_single_gaussian(n_pe, E, a,b, sigma_z,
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
    print(f"Normalized current: {I_b_n}")
    # Get initial guesses for optimization
    xp_g, yp_g = guess_gaussian(n0, E, a*kp, b*kp, sigma_z, Q)
    print(f"Spot sizes : {a,b}")
    print(f"Guess {xp_g,yp_g}")

    # Optimize ellipse shape parameters
    cost, xp_op, yp_op = ellipse_shape_g_self(I_b_n, a*kp, b*kp, gamma, xp_g, yp_g, window_size, num_points)
    # Calculate ellipticity (assumed to be needed for kbeta calculation)
    ellipticity = xp_op / yp_op

    return xp_op, yp_op, ellipticity

def parameters_emittance(n0, E, epsxn, epsyn, sigma_z, Q, z):
    """
    n0 is the density of the plasma, (m^-3)
    E is the energy of the beam, (eV)
    epsxn and epsyn are the normalized emittance of the beam, (m)
    sigma_z is the bunch length, (m)
    Q is the total charge of the beam, (C)
    z is the longitudinal position of the transverse slice, (kp-1)
    """
    e0 = 1.602*10**(-19)
    m0 = 9.109*10**(-31)
    c = 299792458
    epsilon0 = 8.854*10**(-12)
    gamma = E/(5.11*10**5)
    wp = np.sqrt((n0*e0**2)/(m0*epsilon0))
    kp = wp/c

    I_b_m = Q/(n0*e0*np.sqrt(2*np.pi)*sigma_z)
    I_b_m_n = I_b_m*kp**2
    # print(I_b_m)

    I_b_n = I_b_m_n*np.exp(-z**2/(2*(kp*sigma_z)**2))
    epsx = epsxn*kp/gamma
    epsy = epsyn*kp/gamma

    return I_b_n, epsx, epsy, gamma

def calculate_matched_beam_axisymmetric(n_pe, gamma_b, emittance_normalized):
    kpn1 = plasma.calculate_kpn1(n_pe)[0]
    beta = kpn1*np.sqrt(2.0*gamma_b)
    emittance = emittance_normalized/gamma_b
    spot_size = np.sqrt(emittance*beta)
    return spot_size, beta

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

beta_x_inside, beta_y_inside = match_beta_parameters_single_adiabatic_gaussian(n_pe, E, emit_nx, emit_ny, sigma_z, Q, 0,window_size,num_points)
initial_conditions = [beta_x_inside, 0,beta_y_inside,0]  # Initial values of x and y
initial_conditions_axi = [beta_matched_x(n_pe, gamma_b, 1), 0, beta_matched_y(n_pe, gamma_b, 1),0]  # Initial values of x and y
print(rf'Inside plasma parameters ($\beta_x$, $\alpha_x$, $\beta_y$, $\alpha_y$): {initial_conditions}')
print(rf'Inside plasma parameters axi ($\beta_x_axi$, $\alpha_x_axi$, $\beta_y_axi$, $\alpha_y_axi$): {initial_conditions_axi}')

density = []
xp_all=[]
yp_all=[]
ellipticity_all=[]
density_ellipticity_map = {}
zs_all = []
tolerance = 1e-2
print(f'Minimum density: {tolerance}')
min_density = tolerance
zs = np.linspace(0,plasma_length+4*plasma_sigma, points)
zs_drift = np.linspace(zs.min(),zs.max(),points)

def ode_plasma_estimate_ellipticity_corrected_gaussian(vars, z, Q, emit_nx, emit_ny, sigma_z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe,E,window_size,num_points,min_density):
    beta_x, alpha_x, beta_y, alpha_y = vars
    kp = plasma.calculate_kp(n_pe)
    gamma_b = E / 0.511e6 + 1
    a = beam.sigma_beam(beta_x,emit_nx,gamma_b)
    b = beam.sigma_beam(beta_y, emit_ny, gamma_b)
    #print(f"Normalize beam {a,b}")
    density_value = plasma.plasma_density(z, model, plasma_upramp_end, plasma_sigma, plasma_length)
    #print(n_pe)
    if density_value < min_density:
        ellipticity = 1.0
    else:
        xp, yp, ellipticity = optimize_boundary_parameters_single_gaussian(density_value * n_pe, E, a,
                                                                b, sigma_z, Q, 0, window_size, num_points)
    print(f"Ellipticity : {ellipticity}")
    # Estimate kbeta_x and kbeta_y using the new functions
    k_x = kbeta_x(z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, gamma_b, ellipticity)
    k_y = kbeta_y(z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, gamma_b, ellipticity)
    print(k_x*beta_x)
    print(k_y * beta_y)
    dbeta_xdt = -2 * alpha_x
    dbeta_ydt = -2 * alpha_y
    dalpha_xdt = -(1 + (-alpha_x) ** 2) / beta_x + (k_x ** 2) * beta_x
    dalpha_ydt = -(1 + (-alpha_y) ** 2) / beta_y + (k_y ** 2) * beta_y
    print(beta_x,alpha_x,beta_y,alpha_y)
    print(dbeta_xdt, dalpha_xdt, dbeta_ydt, dalpha_ydt)
    return [dbeta_xdt, dalpha_xdt, dbeta_ydt, dalpha_ydt]

def ellipse_shape_self_adiabatic_gaussian(Q_k, epsx_k, epsy_k, gamma_k, xp, yp, window_k, num_points_k):
    # Constraint to ensure xp > a
    constraint_xp_positive = {'type': 'ineq',
                              'fun': lambda params: params[0] - ab(params[0], params[1], gamma_k, epsx_k)}

    # Constraint to ensure yp > b
    constraint_yp_positive = {'type': 'ineq',
                              'fun': lambda params: params[1] - bb(params[0], params[1], gamma_k, epsy_k)}

    # Original constraint to ensure xp > yp
    constraint_xp_greater_yp = {'type': 'ineq', 'fun': lambda params: params[0] - params[1]}

    # Combine all constraints in a list, including the new positivity constraints
    constraints = [constraint_xp_positive, constraint_yp_positive, constraint_xp_greater_yp]

    partial_func = functools.partial(compute_sumtot_self_adiabatic_gaussian, Q=Q_k, epsx=epsx_k, epsy=epsy_k, gamma=gamma_k,
                                     window=window_k, num_points=num_points_k)

    # print(1)
    initial_guess = [xp, yp]
    # Pass the constraint to the minimize function
    result = minimize(partial_func, initial_guess, constraints=constraints)
    optimal_xp, optimal_yp = result.x
    cost = result.fun

    a = ab(optimal_xp, optimal_yp, gamma_k, epsx_k)
    b =  bb(optimal_xp, optimal_yp, gamma_k, epsy_k)

    return cost, optimal_xp, optimal_yp, a, b

#Now solution includes ellipticity too!
solution = odeint(ode_plasma_estimate_ellipticity_corrected_gaussian, initial_conditions, zs_drift,  args=(Q, emit_nx, emit_ny, sigma_z, model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, E,window_size,num_points,min_density))
#solution_axi = odeint(ode_plasma_axisymmetric, initial_conditions_axi, zs_drift,  args=(model, plasma_upramp_end, plasma_sigma, plasma_length, n_pe, gamma_b))

beta_x= solution[:,0]
beta_y = solution[:,2]
plt.plot(zs,beta_x*1e2)
plt.plot(zs,beta_y*1e2)
plt.savefig('Initial solution.png')