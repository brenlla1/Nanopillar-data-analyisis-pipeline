# -*- coding: utf-8 -*-
"""
Created on Tue Mar  3 16:26:03 2026

@author: abl21
"""



def super_gaussian_shape(x, y, x0, y0, sigma, n):
    r2 = ((x - x0) / sigma)**2 + ((y - y0) / sigma)**2
    return np.exp(-np.abs(r2)**n)


# --- Residual function (fits only nonlinear parameters) ---
def residual_nonlinear(params, x, y, z):
    x0, y0, sigma, n = params
        
    f = super_gaussian_shape(x, y, x0, y0, sigma, n)
    # Solve for linear A,B via least squares: z ≈ A*f + B
    M = np.vstack([f, np.ones_like(f)]).T
    A, B = np.linalg.lstsq(M, z, rcond=None)[0]

    z_fit = A * f + B
    return z - z_fit



def compute_super_gauss_fit( rois ):
    # images reside along the last 2 dimensions
    n_x, n_y = rois.shape[-2:]
    rois = rois.reshape(-1, n_x, n_y)

    x = np.arange( n_x )
    y = np.arange( n_y )
    xy, yx = np.meshgrid(x, y)
    xdata, ydata = xy.ravel(), yx.ravel()
    
    centre_list, fit_list, fwhm_list = [], [], []
    for roi in rois:
        x0, y0 = center_of_mass( roi )
        # --- Nonlinear fit ---
        p0 = [y0, x0, 5, 2.0]   # initial [x0, y0, sigma, n]
        bounds = ([0, 0, 0.1, 0.5], [n_x, n_y, 30, 10])
        
        zdata = roi.ravel()
        res = least_squares(residual_nonlinear, p0, bounds=bounds, args=(xdata, ydata, zdata))
        
        x0, y0, sigma, n = res.x       
        # params.append( res.x )
        # sigma_list.append( sigma )
        
        f = super_gaussian_shape(xdata, ydata, *res.x)
        M = np.vstack([f, np.ones_like(f)]).T
        A, B = np.linalg.lstsq(M, zdata, rcond=None)[0]
        z_fit = A * super_gaussian_shape(xy, yx, *res.x) + B
        
        fwhm = 2*sigma*(np.log(2)**(1/(2*n)))
        
        centre_list.append( (x0, y0) )
        fit_list.append( z_fit )
        fwhm_list.append( fwhm )
        
        
    return centre_list, fit_list, fwhm_list






