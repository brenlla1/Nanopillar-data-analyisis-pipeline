# -*- coding: utf-8 -*-
"""
Created on Wed May 14 22:05:25 2025

@author: abl21
"""


import copy

CENTRE_POS = 8
idx_base = CENTRE_POS - 2
idx_tip = CENTRE_POS + 2

def get_files_by_extension(directory, extension):
    return [
        file
        for file in os.listdir(directory)
        if file.lower().endswith(extension.lower()) and os.path.isfile(os.path.join(directory, file))
    ]

def get_npy_files_in_folder(folder):
    
    def find_matches(substring, strings):
        return [s for s in strings if substring in s]
    
    npy_files = get_files_by_extension(folder, r'.npy')
    npy_files = [os.path.join(folder, i) for i in npy_files]

    intensity_files = find_matches(r'intensities.npy', npy_files)
    img_files = find_matches(r'imgs_reg_xy.npy', npy_files)

    #npy_files_zipped = list(zip(intensity_files, img_files))
    
    return intensity_files, img_files
    

file_intensities = get_npy_files_in_folder(folder)[0]


#%%

list_intensities_og, list_imgs_reg_xy = [], []
list_avg_imgs_reg_xy, list_profiles, list_avg_profiles = [], [], []
list_intensities_reg_z, list_imgs_reg_xyz = [], []
list_shifts, list_avg_intensities_reg_z = [], []
for file_intensity in file_intensities:
    
    # get data
    intensities_og = np.load( file_intensity, allow_pickle=True )
    intensities_og = intensities_og[()]

    # append it
    list_intensities_og.append( intensities_og )
    
    nanop_corr = intensities_og['nanop']['ins'].mean(0)
    nanop_corr = nanop_corr / nanop_corr.max()
    shift = get_shift( nanop_corr, centre_pos=CENTRE_POS )
    list_shifts.append( shift ) 
           
    intensities_reg_z = register_data(intensities_og, shift, nanop_corr=nanop_corr[None, :])
    list_intensities_reg_z.append(intensities_reg_z)
    
    avg_intensities_reg_z = copy.deepcopy( intensities_reg_z )  
    for key in intensities_reg_z:
        for sub_key in intensities_reg_z[key]:
            avg_intensities_reg_z[key][sub_key] = np.nanmean( intensities_reg_z[key][sub_key], axis=0) 
  
    list_avg_intensities_reg_z.append( avg_intensities_reg_z )












