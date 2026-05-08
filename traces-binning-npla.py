# -*- coding: utf-8 -*-
"""
Created on Thu Apr 30 14:09:24 2026

traces  binning 4 npla sizes

@author: abl21
"""

#%% define folders, files

folder1 = r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29"
folder2 = r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask"
folder3 = r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask"
folder_β1 = r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025"

# then run register-data-sets-z.py and run-z-reg.py

folder = folder_β1
runfile('E:/OneDrive - University of St Andrews/Paolo Annibale\'s files - QUBICS/Software/Alfonso/Nanopillars-gradient-size-March-2026/run-z-reg.py', current_namespace=True)

list_intensities_reg_z_beta1 = list_intensities_reg_z.copy()


#%% Treat data

def nanop_tip(list_intensities_reg_z, key):
    
    intensities, expressions = [], []
    for cell in list_intensities_reg_z:
        expression = cell[key]['out'][:, idx_base] # shape is (n_nanop)
        expression_avg = expression.mean()
        #intensity_ins_norm_base = cell[key]['ins'] / expression[:, None]
        intensity_ins_norm_base = cell[key]['ins'] / expression_avg
        
        expressions.append( expression ); intensities.append( intensity_ins_norm_base )
    
    return expression, intensities


expression, intensities = nanop_tip(list_intensities_reg_z, 'cell_mask')
#intensities = np.concatenate(intensities, axis=0)

data_radius = np.load(file_radius, allow_pickle=True)['arr_0'][()]
radiuses = data_radius['radiuses']

bins = [0,13,18,21,24]
indices = np.digitize(radiuses, bins)

intensities = np.concatenate(intensities, axis=0)
for i in range(1,5): plt.plot( np.nanmean(intensities[indices==i], 0) )


#%% concatenate cell_mask data


file1, file2, file3, file_beta1 = [ os.path.join( i, r"radius-intensity.npz") for i in [folder1, folder2, folder3, folder_β1] ]


data1 = np.load(file1, allow_pickle=True)
data2 = np.load(file2, allow_pickle=True)
data3 = np.load(file3, allow_pickle=True)

data_beta1  = np.load(file_beta1, allow_pickle=True)

data1 = data1['arr_0'][()]
data2 = data2['arr_0'][()]
data3 = data3['arr_0'][()]
data_beta1 = data_beta1['arr_0'][()]

radi1, radi2, radi3, radi_beta1 = data1['radiuses'], data2['radiuses'], data3['radiuses'], data['radiuses']

# for i in (radi1, radi2, radi3, radi ):
#     f, ax = plt.subplots()
#     plt.hist(i, bins=30)

bins1, bins2, bins3, bins_beta1 = [0,13,18,21,24], [0,13.5,16.5,19.5,24], [0,13,16,20,24], [0,12,15,19.25,25]


#%% do the traces

zz = np.arange(20)

indices = np.digitize(radi_beta1, bins_beta1)
expression, intensities = nanop_tip(list_intensities_reg_z_beta1, 'snap549')

intensities = np.concatenate(intensities, axis=0)
f, ax = plt.subplots()
for i in range(1,5):
    line = np.nanmean(intensities[indices==i], 0)
    ax.plot(zz, line, label='rr' )
    error = np.nanstd(intensities[indices==i], 0) / (indices==i).sum()**0.5
    ax.fill_between(zz, line-error, line+error, color='C'+str(i-1), alpha=0.25, label='_nolegend_')

ax.set_xlabel('z-slice')
ax.set_ylabel('Intensity inside')
ax.legend([ '250 nm', '500 nm', '750 nm', '1,000 nm'], loc='upper left')
ax.fill_between([idx_base, idx_tip], [0, 0], y2=[2, 2], alpha=0.5, color=[0.5]*3)

ax.set_xlim([3.5, 12.5]); ax.set_ylim([0.25, 2.5]); 



#%% compare avg saved with calculated 

ref = list_avg_intensities_reg_z[0]['cell_mask']['ins']
cell = list_intensities_reg_z[0]
res = np.nanmean(cell['cell_mask']['ins'],axis=0)

np.allclose(ref, res)
















