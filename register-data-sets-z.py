# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 09:57:14 2025

intensities has keys: ins, out, ratio
imgs has keys: stain, membr, nanop
imgs_reg_xy has keys: stain, membr, nanop, centre_mass

@author: abl21
"""

import tifffile
import os


def read_data(folder):        
    """" """
    file_intensities = os.path.join( folder, r'intensities.npy' )
    file_reg_xy = os.path.join( folder, r'imgs_reg_xy.npy' )

    intensities_og = np.load( file_intensities, allow_pickle=True )
    imgs_reg_xy = np.load( file_reg_xy, allow_pickle=True )
    
    return intensities_og[()], imgs_reg_xy[()]


def read_data_from_file(file_names):
    """" """
    file_intensities, file_reg_xy = file_names 
    intensities_og = np.load( file_intensities, allow_pickle=True )
    imgs_reg_xy = np.load( file_reg_xy, allow_pickle=True )
    
    return intensities_og[()], imgs_reg_xy[()]
    

def get_profiles(imgs_reg_xy):
    profiles = imgs_reg_xy.copy() # why copy instead of profiles = {} ?
    for key in profiles:
        profiles[key] = imgs_reg_xy[key].mean( (-2,-1) )  # shape (n_nanop, n_z)
    return profiles


def get_avgs(file_name):
    """  Get averages along different projections for xy-registerd data"""
    
    _, imgs_reg_xy = read_data_from_file( file_name )
        
    avg_imgs_reg_xy = imgs_reg_xy.copy()   
    for key in avg_imgs_reg_xy:
        avg_imgs_reg_xy[key] = imgs_reg_xy[key].mean(0) # shape (n_z, xpix_cropped, xpix_cropped)

    # Get z profile for individual nanopillars and membranes
    profiles = imgs_reg_xy.copy()
    for key in profiles:
        profiles[key] = imgs_reg_xy[key].mean( (-2,-1) )  # shape (n_nanop, n_z)

    avg_profiles = profiles.copy()
    for key in avg_profiles:
        avg_profiles[key] = profiles[key].mean(0) # shape (n_z,)
    
    return avg_imgs_reg_xy, profiles, avg_profiles



def get_shift(profile, centre_pos=10):
   
    max_zslice = profile.argmax()               
    shift = centre_pos - max_zslice
     
    return shift


def shift_data(data, shift):
    ret = np.roll(data, shift, axis=1)       
    if shift < 0:
        ret[:, shift:] = np.nan
    elif shift > 0:
        ret[:, :shift] = np.nan
    return ret  


def register_data(intensities_og, shift, nanop_corr=1):
    
    intensities_reg_z = copy.deepcopy(intensities_og)   
    for key in intensities_og:
        for sub_key in intensities_og[key]:
            if key=='nanop':
                intensities_reg_z[key][sub_key] = shift_data(intensities_og[key][sub_key], shift)
            else:
                intensities_reg_z[key][sub_key] = shift_data(intensities_og[key][sub_key] / nanop_corr, shift)

    return intensities_reg_z


def register_imgs(file_names, shift):
    
    def shift_imgs(imgs, shift ):        
        imgs = imgs.astype( np.float32 ) # need float so I can set to nans shifted values 
        ret = np.roll( imgs, shift, axis=1 )        
        if shift < 0:
            ret[:, shift:] = np.nan
        elif shift > 0:
            ret[:, :shift] = np.nan
        return ret   
        
    _, imgs_reg_xy = read_data_from_file( file_names )
    imgs_reg_xy = imgs_reg_xy
    imgs_reg_xyz = imgs_reg_xy.copy()
    for key in imgs_reg_xy:
        imgs_reg_xyz[key] = shift_imgs( imgs_reg_xy[key], shift )
        
    return imgs_reg_xyz


def get_avg_img( imgs ):
    """get avg image of imgs with inhomogeneous size
       imgs is a list with n_cells
       each img has shape (n_nanop, n_z, n_x, n_y)
       n_nanop is different for each experiment
       n_z is typically 16
       """
       
    n_cells = len( imgs )
    shapes = [i.shape for i in imgs]
    n_nanops, n_zs, n_xs, n_ys = list( zip(*shapes) )
    
    # xpix dimensions should be odd
    minx = min( n_xs )
    side = minx // 2
    
    centres = [i // 2 for i in n_xs]
    
    # each element following list shape (n_nanop, n_z, n_x_cropped, n_y_cropped)
    cropped_centered_imgs = [img[:,:,centre-side:centre+side+1, centre-side:centre+side+1] 
                             for img, centre in zip(imgs, centres)]
    
    # shape (n_cells, n_nanops, n_z, n_x_cropped, n_y_cropped)
    cropped_centered_imgs = np.array( cropped_centered_imgs ) 
    
    avg_imgs_each_cell = cropped_centered_imgs.mean(1) # shape (n_cells, n_z, n_x_cropped, n_y_cropped)

    # shape (n_z, n_x_cropped, n_y_cropped)
    avg_img_all_cells = np.average( avg_imgs_each_cell, axis=0, weights=None )

    return cropped_centered_imgs, avg_imgs_each_cell, avg_img_all_cells


def save_reg_imgs( folder ):

    def save_as_tif(fname, arr):
        arr[np.isnan(arr)] = 0
        arr = np.swapaxes(arr, 0, 1)
        tifffile.imwrite(fname, arr, imagej=True)
    
    fname_mems = [os.path.join(i,r'reg_membranes.tif') for i in folder]
    fname_nanops = [os.path.join(i,r'reg_nanopillars.tif') for i in folder]
       
    for arr, fname in zip(reg_nanops, fname_nanops):
        save_as_tif(fname, arr)
       
    for arr, fname in zip(reg_mems, fname_mems):
        save_as_tif(fname, arr)


def compare_curve_flat_mem():
      
    # shape (n_cells, n_z)
    avg_reg_intensity_ins = np.array( [i.mean(0) for i in reg_intensity_ins] )
    avg_reg_intensity_out = np.array( [i.mean(0) for i in reg_intensity_outs] )
    
    ins_slice6 = avg_reg_intensity_ins[:, 6] # shape (n_cells,)
    out_slice6 = avg_reg_intensity_out[:, 6]
    
    ins_slice10 = avg_reg_intensity_ins[:, 10] # shape (n_cells,)
    out_slice10 = avg_reg_intensity_out[:, 10] 
    
    # shape (n_cells, n_z)
    ratio_ins_to_slice6 = avg_reg_intensity_ins / out_slice6[:,None]
    
    return avg_reg_intensity_ins, avg_reg_intensity_out, ratio_ins_to_slice6


def get_xy_profiles(imgs_list):
    
    imgs_arr = np.array(imgs_list) # shape should be (n_cells, n_z, n_x, n_y)
    
    n_x = imgs_arr.shape[-1]
    center = n_x // 2
    
    x_profiles = imgs_arr[:,:, center, :] # shape (n_cells, n_z, n_y)
    x_profiles = x_profiles / np.nanmax(x_profiles, axis=-1)[:,:,None]
       
    y_profiles = imgs_arr[:,:,:, center]  # shape (n_cells, n_z, n_x)
    y_profiles = y_profiles / np.nanmax(y_profiles, axis=-1)[:,:,None]
      
    xpix = np.arange( n_x )

    return xpix, x_profiles, y_profiles


def compare_og_reg_imgs(idx_cell, idx_z=8, plot=False):
    
    og_mem = avg_mem[idx_cell][idx_z] 
    mem = avg_mem_reg_xyz[idx_cell][idx_z] 
        
    og_nanop = avg_nanop[idx_cell][idx_z] 
    nanop = avg_nanop_reg_xyz[idx_cell][idx_z] 
           
    centre_og, centre = og_mem.shape[0] // 2, mem.shape[0] // 2
    shift = centre_og - centre
    
    # image profiles at the center
    og_mem_profile = og_mem[centre_og] 
    reg_mem_profile = mem[centre]
    
    og_nanop_profile  = og_nanop[centre_og]
    reg_nanop_profile = nanop[centre]    
    # xx is longer
    xx, x = np.arange(og_mem.shape[0]) ,np.arange(shift, mem.shape[0]+shift)+1   
    
    if plot==True:
 
        fig, ax = plt.subplots(1, 2)
        ax[0].imshow( og_mem)
        ax[1].imshow( mem )
        
        fig, ax = plt.subplots(1, 2)
        ax[0].imshow( og_nanop)
        ax[1].imshow( nanop )
    
        fig, ax = plt.subplots( 1, 2, figsize=(10,3) )
        ax[0].plot( xx, og_mem_profile )
        ax[0].plot( x, reg_mem_profile )
        
        ax[1].plot( xx, og_nanop_profile)
        ax[1].plot( x, reg_nanop_profile )
    
    return x, xx, og_mem_profile, reg_mem_profile, og_nanop_profile, reg_nanop_profile























