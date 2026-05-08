# -*- coding: utf-8 -*-
"""
Created on Fri Apr 11 11:18:01 2025
Do not run the whole file
File is splitted in cells, run one cell at a time

creates a npz file in each cell folder

@author: abl21
"""

from skimage.restoration import rolling_ball
from scipy.ndimage import median_filter, gaussian_filter, center_of_mass
from skimage.feature import corner_peaks
from skimage.registration import phase_cross_correlation
import matplotlib.path as mpltPath
import tifffile

SIDE = 41
HALF_SIDE = SIDE//2
SAVE = True
SAVE_TIFF = False

#CHANNEL_NAMES = ['cell_mask', 'nanop'] # 1/2/24
#CHANNEL_NAMES = ['bin1', 'cell_mask', 'nanop'] 
#CHANNEL_NAMES = ['nanop', 'cell_mask'] # 21/2/24
CHANNEL_NAMES = ['bin1', 'nanop'] # 14/3/24


CHANNEL_ROLL = (0,0)
#CHANNEL_ROLL = (0,0,0)

CHANNEL_ORDER = [[0, 1]]*n_files
#CHANNEL_ORDER = [[0, 1, 2]]*n_files
#CHANNEL_ORDER =  [[0,1,2,3]]*3 + [[0,1,3,2]]*10 sometimes channel order changes middle of experiment


#%% functions


def clean_img(img):
    # substracts background and gaussian filter
    img_gauss = gaussian_filter(img, 3)
    background = rolling_ball(img_gauss, radius=SIDE)
    img_gauss_backgr = img_gauss - background    
    img_median = median_filter(img_gauss_backgr, size=10)

    return img_median


def find_nanop(img):
    theshold = np.percentile(img, 90)
    peaks = corner_peaks( img,  min_distance=int(HALF_SIDE*1.25), threshold_abs=theshold, exclude_border=SIDE)

    return peaks


def plot_cell_roi(cell_roi, peaks_inside):
    fig, ax = plt.subplots()
    ax.imshow(img_nanop_avg)
    cell_coord = cell_roi.coordinates()
    ax.plot(*cell_coord.T)
    ax.plot(peaks_inside.T[1], peaks_inside.T[0], 'x', color='b');


def plot_cell_mask(cell_mask, peaks_inside):
    fig, (ax1, ax2) = plt.subplots(1,2, sharex=True, sharey=True)
    ax1.imshow( img_nanop_avg )
    ax1.plot(peaks_inside.T[1], peaks_inside.T[0], 'x', color='b');
    
    ax2.imshow(cell_mask)
    ax2.plot(peaks_inside.T[1], peaks_inside.T[0], 'x', color='b');

   
def get_shifts(img_stack, max_shift=10):
       
    shifts = [phase_cross_correlation(im_ref, im_mov, upsample_factor=10)[0] 
              for im_ref, im_mov in zip(img_stack[:-1], img_stack[1:])]

    shifts = np.array( shifts )
    shifts = np.clip(shifts, -max_shift, max_shift)
    shifts = np.insert(shifts, 0, 0, axis=0) # because we calculate shifts with respect 1st one
    shifts = np.cumsum(shifts, axis=0)
    
    return shifts


def get_peaks_inside(peaks, cell_roi=None, cell_mask=None):
    
    if cell_roi is not None:
        cell_coord = cell_roi.coordinates()
        cell_path = mpltPath.Path( np.fliplr(cell_coord) )
        inside = cell_path.contains_points(peaks, radius=0.0)
        peaks_inside = peaks[inside]
    
    if cell_mask is not None:
        inside = cell_mask[*peaks.T]
        peaks_inside = peaks[inside]   
        
    return peaks_inside
    

def extract_rois_cell_mask_drift(imgs, peaks_inside, shifts): 
       
    rois = []
    for shift, img in zip(shifts, imgs):
        rois_zstack = []
        for peak in peaks_inside:
            current_peak = peak + np.round(shift).astype(peak.dtype)
            roi = img[ current_peak[0]-HALF_SIDE:current_peak[0]+HALF_SIDE+1,
                       current_peak[1]-HALF_SIDE:current_peak[1]+HALF_SIDE+1 ]
            rois_zstack.append( roi )
        
        rois.append(rois_zstack)
    
    rois = np.array( rois )
    
    return np.swapaxes(rois,0,1), peaks_inside  
    


#%% run pipeline


for imgs_arr, cell_mask, name, channel_order in zip(imgs_list, cell_masks, names, CHANNEL_ORDER):
  
    channel_names = [CHANNEL_NAMES[i] for i in channel_order]
    nz = imgs_arr.shape[1]
   
    imgs = {}    
    for i, key in enumerate(channel_names):
       imgs[key] = imgs_arr[i]
        
    img_nanop_avg = imgs['nanop'][nz//2-5:nz//2+5].mean(0)
    img_clean = clean_img( img_nanop_avg )
    peaks = find_nanop( img_clean )  
    if peaks.size==0: continue # no peaks found
    
    #shifts = get_shifts(imgs['nanop'], max_shift=9)
    shifts = np.zeros(nz) # toggle this and previous line if you want to correct for drift
        
    peaks_inside = get_peaks_inside(peaks, cell_mask=cell_mask)
    
    channel_roll_dict = dict( zip( CHANNEL_NAMES, CHANNEL_ROLL ) )
    rois = {}    
    for key in CHANNEL_NAMES:       
        img_channel = np.roll( imgs[key], channel_roll_dict[key] )        
        rois[key], peaks_inside  = extract_rois_cell_mask_drift(img_channel, peaks_inside, shifts) 
     
    plot_cell_mask(cell_mask, peaks_inside)

    file_without_extension = name.replace("/", "-")   
    file_to_save = os.path.join(folder, file_without_extension)    
    #print(file_to_save)
    if SAVE==True:
        np.savez(file_to_save, **rois)
        print( file_to_save )
    
         
    if SAVE_TIFF==True:                
        for key in rois:
            if key in ('fwhm', 'centroids'): continue
        
            metadata = {'axes': 'ZYX'} if key=='nanop_fit' else {'axes': 'TZYX'}
            tiff_file_name_to_save = file_to_save + r'-' + key + r'.tiff'
            tifffile.imwrite(tiff_file_name_to_save, rois[key],
                             imagej=True, metadata=metadata )
        
       

#%% testing



