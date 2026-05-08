# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 19:01:07 2025

@author: abl21
"""

from skimage import measure
import roifile
import io
import zipfile



#SIDE = 39 # SIDE is predefined by the npz file when we create rois. Number must be odd
HALF_SIDE = SIDE//2

SIDE_TO_EXCLUDE = 5 # Number must be odd
SIDE_REFINED = SIDE - 2*SIDE_TO_EXCLUDE
HALF_SIDE_REFINED = SIDE_REFINED//2

EDGES_TO_CLIP = [HALF_SIDE_REFINED, SIDE-HALF_SIDE_REFINED-1]

SAVE = True
SAVE_TIFF = True


def dict_to_structured_array(data_dict):
    keys = list(data_dict.keys())
    values = list(zip(*[data_dict[k] for k in keys]))
    dtype = [(k, np.array(data_dict[k]).dtype) for k in keys]
    return np.array(values, dtype=dtype)


def run_pipeline(file, save=False, save_tiff=False):
    
    rois = np.load( file )
    rois = dict( rois )
    
    n_nanop, n_z, n_x, n_y = rois['nanop'].shape

    # swap x and y when doing fit or centre_of_mass   ????
    print( file )

    #fit all nanopillar z-stacks to super-Gaussian
    rois_rolling_mean = np.array( [ rolling_mean_centered(i , 5) for i in rois['nanop'] ] )
    
    centre_list, fit_list, fwhm_list = compute_super_gauss_fit( rois_rolling_mean )
    # lists with len n_nanop*n_z
    rois['nanop_fits'] = np.array(fit_list).reshape(n_nanop, n_z, n_x, n_y)
    
    # tweak donut parameters here
    nanop_radius = np.array(fwhm_list)*0.8 # shape (n_nanop, n_z)
    nanop_radius = np.clip(nanop_radius, 5, 25 )
    inner_radius = np.clip(nanop_radius - 8, 2, None)
       
    # shape (n_nanop, n_x, n_y)
    mask_dict = compute_mask_dict(rois, inner_radius, nanop_radius, HALF_SIDE_REFINED, centre_list)
    
    intensities = {}
    for key in CHANNEL_NAMES:
        intensities[key] = compute_intensities( rois[key], mask_dict['donut'], mask_dict['out'] ) 
    
    # for nanopillar we take a circle instead of a donut, so we recalculate here
    intensities['nanop'] = compute_intensities( rois['nanop'], mask_dict['circle'], mask_dict['out'] ) 
    median_nanop_radius = calculate_median_radius(intensities['nanop']['ins'], nanop_radius, n_z)  

    imgs_reg_xy = take_rois_given_masks(rois, mask_dict['square'])  
      
    vars_to_save = {
    'intensities': intensities   
    }
    
    folder_path, file_name = os.path.split( file )
    file_name_no_extension = file_name.split('.')[0]
    
    if save==True:
        for name, var in vars_to_save.items():
            np.save( os.path.join(folder, file_name_no_extension + r'-' + name + r'.npy'), var)
    
    donut_key = r'bin1'
    if save_tiff==True:
        
        save_tiff_imgs_reg_xy( imgs_reg_xy )
        
        donuts = np.where( mask_dict['donut'], rois[donut_key], 0)      
        save_mosaic_stack(rois[donut_key], donuts, r'_donuts')
               
        max_vals = rois['nanop'].max((-2,-1)) # shape (n_nanop, n_z)
        nanops_norm = rois['nanop'] / max_vals[:, :, None, None]  
        fits_norm = rois['nanop_fits'] / max_vals[:, :, None, None] 
        save_mosaic_stack(nanops_norm, fits_norm, r'_nanop_fits')  
    
    return imgs_reg_xy, median_nanop_radius



npz_files = retrieve_files(folder, r'.npz')
# loop over files
list_radiuses, list_imgs_reg_xy = [], []
for file in npz_files:
    if file.endswith( r'radius-intensity.npz' ): continue
    imgs_reg_xy, nanop_radius = run_pipeline( file, save=SAVE, save_tiff=SAVE_TIFF )   
    list_imgs_reg_xy.append( imgs_reg_xy )
    list_radiuses.append( nanop_radius )


np.save( os.path.join(folder, r"radiuses.npy"), np.array(list_radiuses, dtype=object) )










