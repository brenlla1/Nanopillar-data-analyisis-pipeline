# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 10:52:56 2025

This file one defines functions, does not run any code

To analyse data, after using file

Run the following scripts:
    
1. pipeline-nanopillar-in-out-ratio.py, it defines functions
2. run-full-pipeline.py, specify in the variable file_names the names we want to analyse.
   This finds the center of the nanopillars and aligns data in x,y
3. register-data-sets-z.py, defines some functions
4. run-z-reg.py, runs the z registration


@author: abl21
"""

from scipy.ndimage import percentile_filter, uniform_filter, center_of_mass, gaussian_filter

from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import least_squares


# roifile has to be installed, not part of standard Python package
import tifffile


SIDE_TO_EXCLUDE = 5 # Number must be odd
SIDE_REFINED = SIDE - 2*SIDE_TO_EXCLUDE
HALF_SIDE_REFINED = SIDE_REFINED//2

EDGES_TO_CLIP = [HALF_SIDE_REFINED, SIDE-HALF_SIDE_REFINED-1]

NANOP_RADIUS = 11
INNER_RADIUS = 3.5



# %% functions to analyse data

def rolling_mean_centered(x, k):
    assert k % 2 == 1, "k must be odd for centered window"
    r = k // 2
    x_pad = np.pad(x, ((r, r), (0,0), (0,0)), mode='edge')
    windows = sliding_window_view(x_pad, k, axis=0)
    return windows.mean(axis=-1)


def retrieve_files(folder, extension):
    files = [os.path.join(folder, file)
                 for file in os.listdir(folder)
                 if file.endswith(extension) ]
    return files


def get_data_npz(file_name):
    
    file = np.load(file_name)
    imgs = {}    
    for key in CHANNEL_NAMES:
        imgs[key] = file[key]
        
    return imgs


def compute_centre_mass(imgs, masks=None, gauss_filter_sigma=None):
    
    og_dims = imgs['nanop'].shape
    n_nanop, n_z, n_x, n_y = og_dims

    # optional gaussian filter
    if gauss_filter_sigma:
        sigma = gauss_filter_sigma      
        imgs_nanop_gauss_filter = np.array( [ gaussian_filter( img, sigma ) for img in 
                                         imgs['nanop'].reshape(-1, n_x, n_y) ] )
    else:
        imgs_nanop_gauss_filter = imgs['nanop'].reshape(-1, n_x, n_y)

    if masks==None:
        masks = np.ones_like( imgs_nanop_gauss_filter )
    
    nanop_center_mass = \
    [ center_of_mass(i*j) for i,j in zip(imgs_nanop_gauss_filter, masks) ]
    
    #nanop_center_mass = np.round( nanop_center_mass ).astype(np.int16)   
    nanop_center_mass = np.clip(  nanop_center_mass, *EDGES_TO_CLIP )
    
    y_centres, x_centres = nanop_center_mass.T
    
    return x_centres, y_centres  


def refine_centre_mass(imgs):
    
    x_centres, y_centres = compute_centre_mass(imgs)
        
    square_masks = [create_mask_from_coord(imgs['nanop'][0,0],(i,j), shape='square', half_side=HALF_SIDE_REFINED )
                    for i,j in zip(x_centres, y_centres)] 
       
    x_centres, y_centres = compute_centre_mass(imgs, masks=square_masks)
    
    return x_centres, y_centres



def take_rois_given_masks(imgs, mask):
    # take regions from square mask
    
    n_x_cropped = HALF_SIDE_REFINED*2 + 1    
    og_dims = imgs['nanop'].shape   
    imgs_reg_xy = {}
    
    for key in CHANNEL_NAMES:        
        imgs_reg_xy[key] = imgs[key][mask.astype( bool )].reshape(*og_dims[:2], n_x_cropped, n_x_cropped)
    
    return imgs_reg_xy



def create_mask_from_coord(img, center_coord, half_side=HALF_SIDE, shape='square', invert=False):
    """extracts a square subimage given a list with center_coord"""
    
    xc, yc = center_coord
    
    if shape=='square':
        half_side = round( half_side )
        xc, yc = round(xc), round(yc)
        xc, yc = np.clip(xc, *EDGES_TO_CLIP), np.clip(yc, *EDGES_TO_CLIP)
        
        mask = np.zeros_like(img)
        x_min = xc - half_side
        x_max = xc + half_side + 1
        y_min = yc - half_side
        y_max = yc + half_side + 1  
        mask[y_min:y_max, x_min:x_max] = 1 # original

    if shape=='circle':
        n_x, n_y = img.shape
        Y, X = np.ogrid[:n_x, :n_y]   
        mask = (X - xc) ** 2 + (Y - yc) ** 2 < half_side ** 2
    
    if shape=='donut':
        inner_radius, outer_radius = half_side
        mask = create_mask_from_coord(img, center_coord, half_side=outer_radius, shape='circle')
        mask_circular_inner = create_mask_from_coord(img, center_coord, half_side=inner_radius, shape='circle')
        mask[mask_circular_inner.astype(bool)] = 0
    
    if invert==True:
        mask = np.invert(mask)
    
    return mask.astype(np.int8)   




def compute_mask_dict(rois, inner_radius, nanop_radius, refined_side, centres):
    
    og_dims = rois['nanop'].shape
     
    mask_dict = {}
    mask_dict['donut'] = [create_mask_from_coord(rois['nanop'][0, 0], centre, half_side=(inner, outer), shape='donut')
                          for centre, inner, outer  in zip(centres, inner_radius, nanop_radius)]

    mask_dict['out'] = [create_mask_from_coord(rois['nanop'][0, 0], centre, half_side=outer, shape='circle', invert=True)
                        for centre, outer in zip(centres, nanop_radius)]
    
    mask_dict['square'] = [create_mask_from_coord(rois['nanop'][0, 0], centre, half_side=refined_side, shape='square')
                           for centre in centres]
    
    mask_dict['circle'] = [create_mask_from_coord(rois['nanop'][0, 0], centre, half_side=outer, shape='circle' )
                           for centre, outer in zip(centres, nanop_radius)]
    
    for key in mask_dict:
        mask_dict[key] = np.array( mask_dict[key] ).reshape(*og_dims)
    
    
    return mask_dict
    


def compute_intensities(imgs_arr, mask_in, mask_out):
     
    intensities = {}   
    intensities['ins'] = ( imgs_arr*mask_in ).sum((-2,-1)) / mask_in.sum((-2,-1))
    intensities['out'] = ( imgs_arr*mask_out ).sum((-2,-1)) / mask_out.sum((-2,-1))
       
    intensities['ratio'] = intensities['ins'] / intensities['out']
   
    return intensities


def calculate_median_radius(intensities, radiuses, n_z):
    max_vals_idx = np.argmax( intensities, axis=1 ) # shape (n_nanop,)
    max_vals_idx = np.clip(max_vals_idx, 2, n_z-3)
    
    radiuses = radiuses.reshape(-1, n_z)
    nanop_radius_centre = []
    for i, centre in enumerate(max_vals_idx):
        temp = radiuses[i, centre-2:centre+3]
        nanop_radius_centre.append( temp )
        
    nanop_radius_centre = np.array( nanop_radius_centre )
    
    return np.median( nanop_radius_centre, 1 )
    


# %% functions to save data

def save_tiffs_mosaic(imgs, imgs_reg_xy, masks_square, masks_in):
    """Function is unfinished"""
    
    og_dims = imgs['nanop'].shape
    n_nanop, n_z, n_x, n_y = og_dims
       
    def create_square_centre_masks():
        
        center_coord = (SIDE//2, SIDE//2)
        square_masks_centered = create_mask_from_coord(imgs['nanop'][0, 0], center_coord, half_side=HALF_SIDE_REFINED, shape='square')
        square_masks_centered = np.broadcast_to(square_masks_centered, og_dims)     
        
        return square_masks_centered
        
      
    square_masks_centered = create_square_centre_masks()
    
    #mosaic = np.zeros( [n_nanop, n_z, n_x*2, n_y*2] )     
    keys = list( imgs.keys() )      
    names = [i+'.tiff' for i in keys]      
    
    imgs_norm, imgs_reg_xy_norm = {}, {}
    for key in keys:
        max_vals = imgs[key].max(axis=(1,2,3))
        imgs_norm[key] = 255*imgs[key] / max_vals[:, None, None, None]
        
        max_vals = imgs_reg_xy[key].max(axis=(1,2,3))
        imgs_reg_xy_norm[key] = 255*imgs_reg_xy[key] / max_vals[:, None, None, None]
        
        bottom_left = np.ones( og_dims )*255
        np.place( bottom_left.ravel(), square_masks_centered.ravel(), imgs_reg_xy_norm[key].ravel() )
        bottom_left = bottom_left.reshape(*og_dims)
        
        top_row = np.concatenate( [imgs_norm[key], masks_in*255], axis=3 )
        bottom_row = np.concatenate( [bottom_left, masks_in*255], axis=3 )
           
        mosaic = np.concatenate( [top_row, bottom_row], axis=2 )
    
    return mosaic
    

def save_tiffs_channels(imgs, imgs_reg_xy, folder_path, file_name):
    
    def normalize_imgs(val=255):
        # normalize images to 255
        imgs_norm, imgs_reg_xy_norm = {}, {}
        for key in imgs:
            max_vals = imgs[key].max(axis=(1,2,3))
            imgs_norm[key] = val*imgs[key] / max_vals[:, None, None, None]
            
            max_vals = imgs_reg_xy[key].max(axis=(1,2,3))
            imgs_reg_xy_norm[key] = val*imgs_reg_xy[key] / max_vals[:, None, None, None]
        
        return imgs_norm, imgs_reg_xy_norm
    
    #imgs_norm, imgs_reg_xy_norm = normalize_imgs()
    imgs_norm, imgs_reg_xy_norm = imgs, imgs_reg_xy
    
    # define keys manually so they are in the proper order   
    keys = CHANNEL_NAMES
    stack_imgs = np.stack([imgs_norm[key] for key in keys], axis=2)#.astype(np.uint8)
    stack_imgs_reg_xy = np.stack([imgs_reg_xy_norm[key] for key in keys], axis=2)#.astype(np.uint8)

    file_name_2_save = os.path.join(folder_path, file_name[:-4] + r'rois-reg-xy' + r'.tiff')
    tifffile.imwrite(file_name_2_save, stack_imgs_reg_xy, imagej=True, metadata={'axes': 'TZCYX'})
    


def save_mosaic_stack(imgs1, imgs2, name):
    """file is implicit"""
    
    mosaics = []
    for i, (img1, img2) in enumerate( zip(imgs1, imgs2),  start=1):
        
        top_row = np.block([i for i in img1])
        bottom_row = np.block([i for i in img2])
        
        mosaic = np.concatenate([top_row, bottom_row]).astype(np.float32) 
        mosaics.append( mosaic )

    mosaics = np.stack(mosaics).astype(np.float32)
    file_name_2_save = file[:-4] + name + r'.tiff'
    tifffile.imwrite(file_name_2_save, mosaics, imagej=True, metadata={'axes': 'ZYX'})  
    
    return mosaics



def save_tiff_imgs_reg_xy(imgs_reg_xy):   
    
    imgs_to_save = np.stack([imgs_reg_xy[key] for key in imgs_reg_xy.keys()], axis=1)
    imgs_to_save = np.swapaxes(imgs_to_save, 1,2)
        
    file_name_to_save = file[:-4] + r'_imgs_reg_xy' + r'.tiff'  
    
    tifffile.imwrite(file_name_to_save, imgs_to_save, imagej=True, metadata={'axes': 'TZCYX'}) 
    
    




# %% functions for super-Gaussian fit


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
        p0 = [y0, x0, 3, 2.0]   # initial [x0, y0, sigma, n]
        bounds = ([0, 0, 0.1, 0.5], [n_x, n_y, 30, 10])
        
        zdata = roi.ravel()
        res = least_squares(residual_nonlinear, p0, bounds=bounds, args=(xdata, ydata, zdata),
                            ftol=1e-06, xtol=1e-03, max_nfev=100)
        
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












