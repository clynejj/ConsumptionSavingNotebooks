import numpy as np
from numba import njit, prange

 # consav
from consav import linear_interp # for linear interpolation

# local modules
import utility

@njit(parallel=True)
def lifecycle(sim,sol,par):
    """ simulate full life-cycle """

    # unpack (to help numba optimize)
    p = sim.p
    m = sim.m
    c = sim.c
    a = sim.a
    u = sim.u
    
    for t in range(par.simT):
        for i in prange(par.simN): # in parallel
            
            # a. beginning of period states
            if t == 0:
                p[t,i] = sim.p0[i]  # from KV2010 initial draw (=1 if homogeneous)
                m[t,i] = sim.m0[i]  # from KV2010 initial draw (=1 if homogeneous)
            else:
                p[t,i] = sim.psi[t,i]*p[t-1,i]
                # apply income tax (HSV): after-tax income = lambda * y^(1-delta)
                y_gross = sim.xi[t,i]*p[t,i]
                y_net = par.lambda_inc * (y_gross ** (1.0 - par.delta_inc))
                m[t,i] = par.R*a[t-1,i] + y_net

            # b. choices
            c[t,i] = linear_interp.interp_2d(par.grid_p,par.grid_m,sol.c[t],p[t,i],m[t,i])
            # end-of-period assets: cash-on-hand minus total spending (price × quantity, incl. GST)
            a[t,i] = m[t,i] - (1.0 + par.tau_gst)*c[t,i]
            # instantaneous utility
            u[t,i] = utility.func(c[t,i],par)