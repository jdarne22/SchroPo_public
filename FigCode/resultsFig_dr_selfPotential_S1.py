# pylint: disable=C,W
import DataObj as do 
import astroUtils as au
import sysUtils as su
import gridUtils as gu
import plotUtils as pu
import fig_meshDensities 
import fig_meshAndPartDens
import time
import numpy as np
import mathUtils as mu 
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


simNames = ["simAll/Segue_1/physTest1a_S1_1e6_plummer_astars_0.005_256"]

labels = ['Segue 1 1e6 M$_\odot$']
colors = ['r','g','b','c','m','y']

import os
import tomllib
N = 256
toml_dir = os.path.join(os.getcwd(), f"../../HaloConstructor_public/Data/Segue1_{N}_1e2m22_NFW")
with open(os.path.join(toml_dir, "params.toml"), "rb") as f:
	data = tomllib.load(f)

	Rhalf = data["Rhalf"]
R_halves = [Rhalf]

def _toml_float(x):
	# HaloConstructor writes some values as e.g. "np.float64(0.2154...)"
	if isinstance(x, str):
		x = x.replace("np.float64(", "").rstrip(")")
	return float(x)

# halo the simulation was actually built with (HaloConstructor_public/Code/UFD_profile.py)
rho0_halo = _toml_float(data["rho0"])
Rs_halo = _toml_float(data["Rs"])
sigma_halo = _toml_float(data["sigma"])


M_stars = [1e6]

### NFW profile parameters
meandens = 2.775e+11*0.7**2 * 0.31 * 1e-9 # mean density
# Rhalf = 0.3 # half light radius
# dervived parameters
### virial radius: using the relationship between the virial and half-light radius from https://arxiv.org/abs/1212.2980

# need to adjust the mass so its easier to sim?
# Mvir = (4*np.pi/3)*200*meandens*Rvir**3 # virial mass in solar masses
# con = Rvir / Rs # concentration parameter
# rho0 = Mvir/4/np.pi/Rs**3 /(np.log(1+con)-con/(1+con)) # scale density in solar masses / kpc^3


def RadialGrid():
	# log spaced so the grid resolves stellar R_half << 0.01 kpc, and avoids r = 0
	return np.logspace(-4, 1, 4096)


def CumTrapz(y, x):
	return np.concatenate(([0.], np.cumsum(0.5*(y[1:] + y[:-1])*np.diff(x))))


def EnclosedMass(r, rho):
	# mass inside r[0] assuming constant density there
	return 4*np.pi/3*r[0]**3*rho[0] + CumTrapz(4*np.pi*r**2*rho, r)



def PlotActualR(d,fo,i):
	Rs = 2. # scale radius in kpc
	Rvir = R_halves[i]/0.015 
	Mvir = (4*np.pi/3)*200*meandens*Rvir**3 # virial mass in solar masses
	con = Rvir / Rs # concentration parameter
	rho0 = Mvir/4/np.pi/Rs**3 /(np.log(1+con)-con/(1+con)) # scale density in solar masses / kpc^3

	rc = au.CoreRadius(d.m22, Mvir=Mvir)
	M_c = au.CoreMass(d.m22, Mvir=Mvir)
	#print(d.simName + " r_c:" + str(rc) )
	#print(d.simName + "M_c: " + str(M_c) )

	#t = np.load(d.dataDir + "t.npy")
	data_drops = d.data_drops
	t = np.linspace(0, d.Tf, data_drops + 1)

	#R_half = np.load(d.dataDir + "R_half.npy")
	R_half = np.zeros(data_drops + 1)

	for j in range(data_drops + 1):
		r, v = d.LoadCorpData(j, center = True)
		R = np.sqrt(np.sum(np.abs(r)**2, axis = 1))
		R_half[j] = np.median(R)


	if (len(t) > 60):
		t = t[::4]
		R_half = R_half[::4]


	label_ = labels[i] if len(labels) > 0 else simNames[i]

	if i == 0:
		fo.AddLine([-1],[0],mk = 'o', color = 'k', label = 'simulated data')
		fo.AddLine([],[],ls = '--', color = 'k', label = 'predictions')
		fo.AddLine(t, R_half,mk = 'o', color = colors[i], label = label_)
	else:
		fo.AddLine(t, R_half,mk = 'o', color = colors[i], label = label_)


def LoadExtras(d):
	d.LoadExtraParams(('fraction_FDM',))
	d.fraction_FDM = d.extraParams['fraction_FDM']


def PlotPredictedR(d,fo,j,M):
	# TODO: this using algorithm from resultsFig_delta_r_with_phi_rms
	dx = d.L / d.N
	t_data = np.load(d.dataDir + "t.npy")
	R_half_data = np.load(d.dataDir + "R_half.npy")

	R,_,_ = gu.sphrGrid(d.N,d.L)
	psi = d.LoadPsi(0)
	rho = np.sum(np.abs(psi)**2,axis=0)
	#print(np.sum(np.abs(psi)**2)*d.dx**3 / d.fraction_FDM)

	r, phi_rms = GetPhiRms(d, R_halves[j])
	rvals, F, rc, rho_core = GetForce_alt(d, R_halves[j], M)
	F *= 1.2
	dr = rvals[1] - rvals[0]

	F_at_r = np.interp(r, rvals, F)

	Potential_Energy = np.cumsum(F*dr)
	v_sigma = np.sqrt(F*rvals)
	sigma_dm = np.max(v_sigma)
	Kinetic_Energy = 0.5*np.sqrt(F*rvals)**2
	Energy_Total = Kinetic_Energy + Potential_Energy - 0.25*au.G*M / rvals**2

	#print(d.m22, 2*np.pi * d.hbar_[0] / sigma_dm**2)
	lam_ = 2*np.pi * d.hbar_[0] / sigma_dm
	rho_max = np.max(rho)
	tau = 2*np.pi * d.hbar_[0] / sigma_dm**2

	t = np.linspace(0, d.Tf, 1024)
	N_int = len(t)
	dt = d.Tf / N_int
	R_half_predicted_sol = np.zeros(N_int)
	R_half_predicted_sol[0] = R_half_data[0]
	E_tot_at_r = np.interp(r, rvals, Energy_Total)

	time0 = time.time()
	for i in range(1,N_int):
		F_at_r_val = np.interp(R_half_predicted_sol[i-1], rvals, F)

		phi_rms_at_r_val = np.interp(R_half_predicted_sol[i-1], r, phi_rms)

		delta_E = 0.1*0.5*phi_rms_at_r_val*dt / tau

		delta_R = delta_E / (F_at_r_val + au.G*M/2. / R_half_predicted_sol[i-1]**2)

		R_half_predicted_sol[i] = R_half_predicted_sol[i-1] + delta_R
		
		su.PrintTimeUpdate(i, N_int,time0)

	fo.AddLine(t, R_half_predicted_sol, color = colors[j], ls= '--')


def GetPhiRms(d, Rhalf):
	Rs = 2. # scale radius in kpc
	Rvir = Rhalf/0.015 
	Mvir = (4*np.pi/3)*200*meandens*Rvir**3 # virial mass in solar masses
	con = Rvir / Rs # concentration parameter
	rho0 = Mvir/4/np.pi/Rs**3 /(np.log(1+con)-con/(1+con)) # scale density in solar masses / kpc^3

	rc = au.CoreRadius(d.m22, Mvir=Mvir)
	M_c = au.CoreMass(d.m22, Mvir=Mvir)
	#print(d.simName + " r_c:" + str(rc) )
	#print(d.simName + "M_c: " + str(M_c) )

	r = RadialGrid()
	rho1 = au.Core(r, d.m22, au.CoreRadius(d.m22, Mvir=Mvir))
	rho2 = au.CoredNFW(r, Rs, rho0, d.m22, au.CoreRadius(d.m22, Mvir=Mvir))
	# rho =0.5 * (rho1 + rho2)
	rho = rho2
	M_encl = EnclosedMass(r, rho)
	sigma_ = np.sqrt(au.G * Mvir / Rvir)
	lam_ = d.hbar_[0] / sigma_
	# Phi = M_encl * au.G * lam_ / (r + dr /2.)**2 * d.fraction_FDM
	Phi = M_encl * au.G * lam_ / (r)**2

	return r, Phi.astype('float64')


def GetForce_alt(d, Rhalf):
	# same halo as HaloConstructor: NFW(Rs, rho0) from params.toml, Mvir = M_NFW(Rvir)
	Rs = Rs_halo
	rho0 = rho0_halo
	Rvir = Rhalf/0.015
	Mvir = float(au.M_NFW(Rvir, Rs, rho0))

	rc = au.CoreRadius(d.m22, Mvir=Mvir, zeta=350.)
	#print(d.simName + " r_c:" + str(rc) )

	r = RadialGrid()
	rho = au.CoredNFW(r, Rs, rho0, d.m22, rc = float(np.squeeze(rc)))
	M_encl = EnclosedMass(r, rho)
	F = au.G*M_encl / r**2

	return r, F.astype('float64'), rc, rho


def GetForce(d,R,rho, M):
	dx = d.L / d.N

	rvals = np.linspace(dx/2.,d.L/2.,1024)
	F = np.zeros(len(rvals))

	for i in range(len(rvals)):
		r_ = rvals[i]
		M_encl = np.sum(rho[R<r_])*dx**3
		F[i] = au.G * (M_encl/d.fraction_FDM)/ r_**2

	return rvals, F




def PlotPredictedR_alt(d,fo,j, M):
	# TODO: this using algorithm from resultsFig_delta_r_with_phi_rms
	dx = d.L / d.N
	#t_data = np.load(d.dataDir + "t.npy")
	data_drops = d.data_drops
	t = np.linspace(0, d.Tf, data_drops + 1)

	#R_half = np.load(d.dataDir + "R_half.npy")
	R_half = np.zeros(data_drops + 1)

	for i in range(data_drops + 1):
		r, v = d.LoadCorpData(i, center = True)
		R = np.sqrt(np.sum(np.abs(r)**2, axis = 1))
		R_half[i] = np.median(R)


	R,_,_ = gu.sphrGrid(d.N,d.L)
	psi = d.LoadPsi(0)
	rho = np.sum(np.abs(psi)**2,axis=0)
	#print(np.sum(np.abs(psi)**2)*d.dx**3 / d.fraction_FDM)

	r, phi_rms = GetPhiRms(d, R_halves[j])
	# r = np.linspace(dx / 2., d.L/2., len(phi_rms))
	# rvals, F = GetForce(d,R,rho)
	rvals, F, rc, rho_dm = GetForce_alt(d, R_halves[j])
	# print(F[10])
	# F *= 10.
	# print(F[10])

	F_at_r = np.interp(r, rvals, F)

	Potential_Energy = CumTrapz(F, rvals)
	v_sigma = np.sqrt(F*rvals)
	sigma_dm = np.max(v_sigma)
	Kinetic_Energy = 0.5*np.sqrt(F*rvals)**2
	magic_number = 0.5
	Energy_Total = Kinetic_Energy + Potential_Energy - magic_number*au.G*M / rvals

	# print(d.m22, 2*np.pi * d.hbar_[0] / sigma_dm**2)
	lam_ = 2*np.pi * d.hbar_[0] / sigma_dm
	rho_max = np.max(rho)
	# use the halo's actual velocity dispersion (params.toml), not the NFW peak circular velocity
	tau = 2*np.pi * d.hbar_[0] / sigma_halo**2
	print("tau [Myr]:", tau)

	t_data = t
	t = np.linspace(0, d.Tf, 512)
	N_int = len(t)
	dt = d.Tf / N_int
	R_half_predicted_sol = np.zeros(N_int)
	R_half_predicted_sol[0] = R_half[0]
	E_tot_at_r = np.interp(r, rvals, Energy_Total)

	time0 = time.time()

	R_half_initial = R_half_predicted_sol[0]

	# method 1: exponential below rc/5, energy method above
	R_half_energy = np.zeros(N_int)
	R_half_energy[0] = R_half_initial
	for i in range(1,N_int):
		R_current = R_half_energy[i-1]
		if R_current < rc/5.:
			R_half_energy[i] = R_half_initial * np.exp(t[i]/tau / 2.)
		else:
			E_tot_at_r_val = np.interp(R_current, rvals, Energy_Total)
			phi_rms_at_r_val = np.interp(R_current, r, phi_rms)
			E_final = 0.2*0.5*phi_rms_at_r_val*dt / tau + E_tot_at_r_val
			R_half_energy[i] = np.interp(E_final,E_tot_at_r,r)
	fo.AddLine(t, R_half_energy, color = colors[j], ls= '-.')

	# method 2: t_disrupt
	M_star = M                      # already passed in as M_stars[j]
	# DM density where the stars sit (CoredNFW is a pure cusp here, so rho at r->0 is meaningless)
	rho_core = np.interp(R_half_initial, rvals, rho_dm)
	M_dm = rho_core * R_half_initial**3
	t_disrupt = tau * (M_star / M_dm) / 4 / np.pi
	print("t_disrupt [Myr]:", t_disrupt)

	R_half_predicted_sol = R_half_initial / (1. - t / t_disrupt)
	R_half_predicted_sol[t >= t_disrupt] = np.nan   # blows up at t_disrupt, negative after


	fo.AddLine(t, R_half_predicted_sol, color = colors[j], ls= '--')

	# best fit of the t_disrupt form to the simulated R_half, for comparison
	disrupt = lambda tt, td: R_half_initial / (1. - tt / td)
	(t_disrupt_fit,), _ = curve_fit(disrupt, t_data, R_half, p0 = [2*t_data[-1]],
		bounds = (t_data[-1]*1.0001, 1e8))
	print("t_disrupt best fit [Myr]:", t_disrupt_fit, " fit/predicted:", t_disrupt_fit / t_disrupt)
	fo.AddLine(t, disrupt(t, t_disrupt_fit), color = 'k', ls = ':', alpha = .6)

	alpha = 1.8
	beta = .2*.5 / np.pi / 2 * d.fraction_FDM
	R_i = R_half_predicted_sol[0]
	C = alpha*au.G*M / R_i - 2*R_i / beta / sigma_dm
	#print(d.fraction_FDM)

	a = -2/ beta / sigma_dm
	b = t-C
	c = alpha*au.G*M

	predict_plus = -b/2/a + np.sqrt(b**2 - 4*a*c)/2/a
	predict_minus = -b/2/a - np.sqrt(b**2 - 4*a*c)/2/a
	#print(b**2, C, 2*R_i / beta / sigma_dm)
	predict_massless = sigma_dm*.2*.5/4. / np.pi  * t * d.fraction_FDM + R_i
	fo.AddLine(t, predict_plus, color = colors[j], ls= ':', alpha = .3)



def Main():
	fo = pu.FigObj()

	ax = None
	for i in range(len(simNames)):
		name = simNames[i]
		print("Plotting " + name)
		d = do.MeshDataObj(name)
		d0 = do.MeshDataObj(simNames[0])
		LoadExtras(d)
		LoadExtras(d0)
		PlotActualR(d,fo,i)
		PlotPredictedR_alt(d0,fo,i, M = M_stars[i])



	fo.SetXLabel(r'$t \, [\mathrm{Myr}]$')
	fo.SetYLabel(r'$R \, [\mathrm{kpc}]$')

	fo.SetYLim(0,0.1)
	fo.SetXLim(0,10000.0)

	fo.SetTitle("Heating in halo")
	fo.legend(fontsize = 16)

	fo.Save("../Data/simAll/Segue_1/solitonHeatingHalo_selfPotential_0.5")

	fo.show()

if __name__ == "__main__":
	Main()