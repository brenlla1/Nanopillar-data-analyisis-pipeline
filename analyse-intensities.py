# -*- coding: utf-8 -*-
"""
Created on Wed Apr 23 19:10:39 2025

@author: abl21
"""


key = 'beta2'
def nanop_tip(list_avg_intensities_reg_z, key):
      
    expression = [i[key]['out'][idx_base] for i in list_avg_intensities_reg_z]   
    intensity_ins_norm_base = [i[key]['ins']/j for i, j in zip(list_avg_intensities_reg_z, expression)]
    
    return expression, intensity_ins_norm_base


expression, intensity_ins_norm_base = nanop_tip(list_avg_intensities_reg_z, key)

delta_tip_centre = [i[idx_tip]-i[CENTRE_POS] for i in intensity_ins_norm_base]
delta_tip_base = [i[idx_tip]-i[idx_base] for i in intensity_ins_norm_base]


f, ax = plt.subplots()
ax.plot(expression,  delta_tip_centre, 'o');

ax.set_xlabel('level expression')
ax.set_ylabel('Δ tip - centre')


f, ax = plt.subplots()
ax.plot(expression,  delta_tip_base, 'o');

ax.set_xlabel('level expression')
ax.set_ylabel('Δ tip - base')



#%% radius vs intensity

list_radiuses = np.load( os.path.join(folder, r"radiuses.npy"), allow_pickle=True )


key = 'beta2'
intensities_base = []
intensities_centre = []
intensities_tip = []
expressions = []
for elem in list_intensities_reg_z[1:]:
    intensity_base = np.array( [ i[idx_base] for i in elem[key]['ins'] ] )
    intensity_centre = np.array( [ i[CENTRE_POS] for i in elem[key]['ins'] ] )
    intensity_tip = np.array( [ i[idx_tip] for i in elem[key]['ins'] ] )
    
    expression = np.array( [ i[idx_base] for i in elem[key]['out'] ] )
    
    intensities_base.append( intensity_base / expression )
    intensities_centre.append( intensity_centre / expression )
    intensities_tip.append( intensity_tip / expression )
    
    expressions.append(expression)
    
    
radiuses = np.concatenate(list_radiuses)   
 
intensities_base = np.concatenate( intensities_base )
intensities_centre = np.concatenate( intensities_centre )
intensities_tip = np.concatenate( intensities_tip )

expressions = np.concatenate( expressions )

n_elements = expressions.size
radiuses = radiuses[:n_elements]



f, ax = plt.subplots()

ax.plot(radiuses, intensities_tip, '.')
ax.set_xlabel('fwhm nanopillar / pixels')
ax.set_ylabel('intensity at tip nanopillar')



file_to_save = os.path.join(folder, r'radius-intensity-bin1')
dict_points = { 
                'delta_tip_base': delta_tip_base,
                'delta_tip_centre': delta_tip_centre,
                'expression': expression,
                'expressions':expressions,
                'intensities_tip': intensities_tip,
                'intensities_base': intensities_base,
                'intensities_centre':intensities_centre,
                'radiuses': radiuses
                }

np.savez(file_to_save, **dict_points)





#%% radius vs intensity, level expression


colors = expressions 

f, ax = plt.subplots()
sc = ax.scatter(radiuses, intensities_centre, c=colors, cmap='gist_rainbow', s=14)
ax.set_xlabel('radius nanopillar')
ax.set_ylabel('intensity at centre nanopillar')

cbar = plt.colorbar(sc)
cbar.set_label('level expression')


f, ax = plt.subplots()
sc = ax.scatter(radiuses, intensities_tip, c=colors, cmap='gist_rainbow', s=14)
ax.set_xlabel('radius nanopillar')
ax.set_ylabel('intensity at tip nanopillar')

cbar = plt.colorbar(sc)
cbar.set_label('level expression')




#%% func to plot



def create_flattened_axes(plot_shape):
    
    fig, axes = plt.subplots(*plot_shape)  
    
    return axes.flatten()

#n_samples = np.prod(PLOT_SHAPE)


#%% β1

PLOT_SHAPE = (2,2)


axes = create_flattened_axes( PLOT_SHAPE )
for ax, elem1, elem2 in zip(axes, intensity_ins_norm_base_cellmask, list_avg_intensities_reg_z):
    data = elem1
    nanop = elem2['nanop']['ins']
    ax.plot(data)
    ax.plot(nanop/np.nanmax(nanop)*1.5, color='k')
    #ax.plot(data.argmax(), data.max(), 'x')



#%% All lines

f, ax = plt.subplots()

#zz = np.arange(16)+1

for i in intensity_ins_norm_base_bin1: ax.plot(i-i[idx_base], color='g')

#for i in intensity_ins_norm_base_cellmask: ax.plot(i-i[idx_base], color='r')

ax.fill_between([idx_base, idx_tip], [-1.5,-1.5], y2=[4.5,4.5], alpha=0.5, color=[0.5]*3)

ax.set_xlabel('z slice')
ax.set_ylabel('Intensity inside npla')


#%% shaded plot

n_z = 16

intensity_ins_norm_base_arr = np.stack( [i[CENTRE_POS-n_z//2:CENTRE_POS+n_z//2] for i in intensity_ins_norm_base_bin1] )
intensity_ins_norm_base_set_zero = intensity_ins_norm_base_arr - intensity_ins_norm_base_arr[:, idx_base][:,None]

mean, std = np.nanmean(intensity_ins_norm_base_set_zero, axis=0), np.nanstd(intensity_ins_norm_base_set_zero, axis=0)
std_err = std/intensity_ins_norm_base_arr.shape[0]**0.5

f, ax = plt.subplots()
zz = np.arange(n_z)+1

ax.plot(zz, mean, color='r')
ax.fill_between(zz, mean-std_err, y2=mean+std_err, alpha=0.5, color='r')

ax.fill_between([idx_base, idx_tip], [-1,-1], y2=[3,3], alpha=0.5, color=[0.5]*3)

ax.set_xlabel('z slice')
ax.set_ylabel('Intensity inside npla')



#%% save data as csv


# name = r"traces.csv"
# file = os.path.join(folder, name)

# df = pd.DataFrame(intensity_ins_norm_base).T
# df.to_csv(file, index=False, header=False)

name = r"traces-bin1.csv"
file = os.path.join(folder, name)

df = pd.DataFrame(intensity_ins_norm_base).T
df.to_csv(file, index=False, header=False)

# name = r"traces-cellmask.csv"
# file = os.path.join(folder, name)

# df = pd.DataFrame(intensity_ins_norm_base_cellmask).T
# df.to_csv(file, index=False, header=False)



#%% plot 2 sets points

tt = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\30-10-2025\radius-intensity.npz")


f, ax = plt.subplots()

#ax.scatter(radiuses, intensities_tip, color='r' )
ax.scatter(tt['radiuses'], tt['intensities_tip'], color='b' )

ax.set_xlabel('radius nanopillar')
ax.set_ylabel('intensity at tip nanopillar')



f, ax = plt.subplots()

#ax.scatter(radiuses, intensities_centre, color='r' )
ax.scatter(tt['radiuses'], tt['intensities_centre'], color='b' )

ax.set_xlabel('radius nanopillar')
ax.set_ylabel('intensity at centre nanopillar')


ax.legend(['cell mask', 'receptor'])



#%% plot all data sets wih nanopillars exciting 458 nm

data1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29\radius-intensity.npz", allow_pickle=True)
data2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask\radius-intensity.npz", allow_pickle=True)
data3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask\radius-intensity.npz", allow_pickle=True)

data  = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025\radius-intensity.npz", allow_pickle=True)


data1 = data1['arr_0'][()]
data2 = data2['arr_0'][()]
data3 = data3['arr_0'][()]
data = data['arr_0'][()]

f, ax = plt.subplots()



ax.scatter(data1['radiuses'], data1['intensities_tip'], color='c' )
ax.scatter(data2['radiuses'], data2['intensities_tip'], color='c' )
ax.scatter(data3['radiuses'], data3['intensities_tip'], color='c' )

ax.scatter(data['radiuses'], data['intensities_tip'], color='k' )



ax.set_xlabel('fwhm nanopillar / pixels')
ax.set_ylabel('intensity at tip nanopillar')


radius_all = np.r_[data1['radiuses'], data2['radiuses'], data3['radiuses']]



# f, ax = plt.subplots()

# bins = np.linspace(10, 25, 40)

# ax.hist(radius_all, bins=bins, facecolor='k', alpha=0.5, edgecolor='k' )

# ax.set_xlabel(r'diameter / pixels')
# ax.set_ylabel(r'count')



tips_all = np.r_[data1['intensities_tip'], data2['intensities_tip'], data3['intensities_tip']]




f, ax = plt.subplots()

bins = np.linspace(0.5, 3.5, 40)

ax.hist(tips_all, bins=bins, facecolor='c', alpha=0.5, edgecolor='k',density=True )

ax.set_xlabel(r'fwhm / pixels')
ax.set_ylabel(r'count')


ax.hist(data['intensities_tip'], bins=bins, facecolor='k', alpha=0.5, edgecolor='k',density=True )




#%% plot all data sets plus normal size nanopillars

data_cellmask1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29\radius-intensity.npz", allow_pickle=True)
data_cellmask2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask\radius-intensity.npz", allow_pickle=True)
data_cellmask3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask\radius-intensity.npz", allow_pickle=True)

data1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025\radius-intensity.npz", allow_pickle=True)
data2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\11-07-2025\H9c2-nanopillars-bin1-gfp-beta1-snap549\radius-intensity.npz", allow_pickle=True)

data_cellmask1 = data_cellmask1['arr_0'][()]
data_cellmask2 = data_cellmask2['arr_0'][()]
data_cellmask3 = data_cellmask3['arr_0'][()]

data1 = data1['arr_0'][()]
data2 = data2['arr_0'][()]

f, ax = plt.subplots()

ax.scatter(data_cellmask1['radiuses'], data_cellmask1['intensities_tip'], color='c', s=10 )
ax.scatter(data_cellmask2['radiuses'], data_cellmask2['intensities_tip'], color='c', s=10 )
ax.scatter(data_cellmask3['radiuses'], data_cellmask3['intensities_tip'], color='c', s=10 )

ax.scatter(data1['radiuses'], data1['intensities_tip'], color='k', s=15 )
ax.scatter(data2['radiuses'], data2['intensities_tip'], color='r', s=12, alpha=0.5, linewidths=0 )


ax.set_xlabel('fwhm nanopillar / pixels')
ax.set_ylabel('intensity at tip nanopillar')


radius_cell_mask = np.r_[data_cellmask1['radiuses'], data_cellmask2['radiuses'], data_cellmask3['radiuses']]

f, ax = plt.subplots()

bins = np.linspace(10, 25, 40)

ax.hist(radius_cell_mask, bins=bins, facecolor='k', alpha=0.5 )

ax.set_xlabel(r'diameter / pixels')
ax.set_ylabel(r'count')


tips_cell_mask = np.r_[data_cellmask1['intensities_tip'], data_cellmask2['intensities_tip'], data_cellmask3['intensities_tip']]


f, ax = plt.subplots()

bins = np.linspace(0.5, 3.5, 40)

#ax.hist(tips_cell_mask, bins=bins, facecolor='c', alpha=0.5, edgecolor='k',density=True )

ax.set_xlabel(r'fwhm / pixels')
ax.set_ylabel(r'count')

ax.hist(data1['intensities_tip'], bins=bins, facecolor='k', alpha=0.5, edgecolor='k',density=True )
ax.hist(data2['intensities_tip'], bins=bins, facecolor='r', alpha=0.5, edgecolor='k',density=True )



#%% Leverhulme plot

data_cellmask1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29\radius-intensity.npz", allow_pickle=True)
data_cellmask2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask\radius-intensity.npz", allow_pickle=True)
data_cellmask3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask\radius-intensity.npz", allow_pickle=True)

data1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025\radius-intensity.npz", allow_pickle=True)
# beta1, gradient size

data2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\11-07-2025\H9c2-nanopillars-bin1-gfp-beta1-snap549\radius-intensity.npz", allow_pickle=True)
# beta1, normal size npla

data3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2025-11-10\radius-intensity.npz", allow_pickle=True)
# cellmask, normal size npla


data_cellmask1 = data_cellmask1['arr_0'][()]
data_cellmask2 = data_cellmask2['arr_0'][()]
data_cellmask3 = data_cellmask3['arr_0'][()]

data1 = data1['arr_0'][()]
data2 = data2['arr_0'][()]
data3 = data3['arr_0'][()]

f, ax = plt.subplots()

ax.scatter(data_cellmask1['radiuses'], data_cellmask1['intensities_tip'], color='c', s=10 )
ax.scatter(data_cellmask2['radiuses'], data_cellmask2['intensities_tip'], color='c', s=10 )
ax.scatter(data_cellmask3['radiuses'], data_cellmask3['intensities_tip'], color='c', s=10 )
ax.scatter(data3['radiuses'], data3['intensities_tip'], color='c', s=10 )

ax.scatter(data1['radiuses'], data1['intensities_tip'], color='k', s=15 )
ax.scatter(data2['radiuses'], data2['intensities_tip'], color='k', s=12 )# alpha=0.5, linewidths=0 )


ax.set_xlabel('fwhm nanopillar / pixels')
ax.set_ylabel('intensity at tip nanopillar')


radius_cell_mask = np.r_[data_cellmask1['radiuses'], data_cellmask2['radiuses'], data_cellmask3['radiuses']]
tips_cell_mask = np.r_[data_cellmask1['intensities_tip'], data_cellmask2['intensities_tip'], data_cellmask3['intensities_tip']]


f, ax = plt.subplots()

bins = np.linspace(0.5, 3.5, 40)

#ax.hist(tips_cell_mask, bins=bins, facecolor='c', alpha=0.5, edgecolor='k',density=True )

ax.set_xlabel(r'fwhm / pixels')
ax.set_ylabel(r'count')

ax.hist(data1['intensities_tip'], bins=bins, facecolor='k', alpha=0.5, edgecolor='k',density=True )
ax.hist(data2['intensities_tip'], bins=bins, facecolor='r', alpha=0.5, edgecolor='k',density=True )



#%% Leverhulme plot - binning

data_cellmask1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29\radius-intensity.npz", allow_pickle=True)
data_cellmask2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask\radius-intensity.npz", allow_pickle=True)
data_cellmask3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask\radius-intensity.npz", allow_pickle=True)

data1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025\radius-intensity.npz", allow_pickle=True)
# beta1, gradient size

data_cellmask1 = data_cellmask1['arr_0'][()]
data_cellmask2 = data_cellmask2['arr_0'][()]
data_cellmask3 = data_cellmask3['arr_0'][()]

data1 = data1['arr_0'][()]

radius_cellmask = np.r_[data_cellmask1['radiuses'], data_cellmask2['radiuses'], data_cellmask3['radiuses']]*50
centres_cellmask = np.r_[data_cellmask1['intensities_centre'], data_cellmask2['intensities_centre'], data_cellmask3['intensities_centre']]

radius_beta1 = data1['radiuses']*50
centres_beta1 = data1['intensities_centre']


# binning part here
bins = np.arange(0, 1201, 50) # x ranges

points_cellmask = np.stack([radius_cellmask, centres_cellmask]).T
indices_cellmask = np.digitize(points_cellmask[:, 0], bins)
groups_cellmask = [points_cellmask[indices_cellmask == i] for i in range(1, len(bins)+1)]
centres_mass_cellmask = np.array([i.mean(0) for i in groups_cellmask])

points_beta1 = np.stack([radius_beta1, centres_beta1]).T
indices_beta1 = np.digitize(points_beta1[:, 0], bins)
groups_beta1 = [points_beta1[indices_beta1 == i] for i in range(1, len(bins)+1)]
centres_mass_beta1 = np.array([i.mean(0) for i in groups_beta1])

# scatter no error bars
# f, ax = plt.subplots()

# ax.scatter(radius_cellmask, centres_cellmask, color='c', s=10 )
# ax.scatter(radius_beta1, centres_beta1, color=(0.45,)*3, s=15 )

# ax.set_xlabel('fwhm nanopillar / nm')
# ax.set_ylabel('Intensity at centre nanopillar')

# ax.scatter(*centres_mass_cellmask.T, color='b', s=70, marker='x' )
# ax.scatter(*centres_mass_beta1.T, color='k', s=70, marker='x' )

# ax.set_xlim( [200, 1230] )
# ax.set_ylim( [0, 4.2] )


# errorbars
f2, ax2 = plt.subplots()
cellmask_errs = np.array([np.std(i, axis=0)/(i.shape[0]**0.5) for i in groups_cellmask])
beta1_errs = np.array([np.std(i, axis=0)/(i.shape[0]**0.5)  for i in groups_beta1])


ax2.scatter(radius_cellmask, centres_cellmask, color='c', s=30, alpha=0.25, edgecolors='none' )
ax2.scatter(radius_beta1, centres_beta1, color=(0.45,)*3, s=30, alpha=0.25, edgecolors='none' )

ax2.set_xlabel('fwhm nanopillar / nm')
ax2.set_ylabel('Intensity at centre nanopillar')

ax2.errorbar(*centres_mass_cellmask.T, xerr=cellmask_errs.T[0], yerr=cellmask_errs.T[1], 
             fmt='o', capsize=3, markersize=1, color='b')

ax2.errorbar(*centres_mass_beta1.T, xerr=beta1_errs.T[0], yerr=beta1_errs.T[1], 
             fmt='o', capsize=3, markersize=1, color='k')

ax2.set_xlim( [200, 1230] )
ax2.set_ylim( [0, 4.2] )

ax2.set_xlabel('fwhm nanopillar / nm')
ax2.set_ylabel('intensity at centre nanopillar')


#%% binning 4 npla sizes

data_cellmask1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-01-29\radius-intensity.npz", allow_pickle=True)
data_cellmask2 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-05\Cell-mask\radius-intensity.npz", allow_pickle=True)
data_cellmask3 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\Alfonso\2026-02-12\Cell-mask\radius-intensity.npz", allow_pickle=True)

data1 = np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\2025\30-10-2025\radius-intensity.npz", allow_pickle=True)
# beta1, gradient size

data_cellmask1 = data_cellmask1['arr_0'][()]
data_cellmask2 = data_cellmask2['arr_0'][()]
data_cellmask3 = data_cellmask3['arr_0'][()]

data1 = data1['arr_0'][()]

radius_cellmask = np.r_[data_cellmask1['radiuses'], data_cellmask2['radiuses'], data_cellmask3['radiuses']]*50
centres_cellmask = np.r_[data_cellmask1['intensities_centre'], data_cellmask2['intensities_centre'], data_cellmask3['intensities_centre']]

radius_beta1 = data1['radiuses']*50
centres_beta1 = data1['intensities_centre']


# binning part here
bins = [0, 400, 690, 845, 1000, 1201] # x ranges

points_cellmask = np.stack([radius_cellmask, centres_cellmask]).T
indices_cellmask = np.digitize(points_cellmask[:, 0], bins)
groups_cellmask = [points_cellmask[indices_cellmask == i] for i in range(1, len(bins)+1)]
centres_mass_cellmask = np.array([i.mean(0) for i in groups_cellmask])

points_beta1 = np.stack([radius_beta1, centres_beta1]).T
indices_beta1 = np.digitize(points_beta1[:, 0], bins)
groups_beta1 = [points_beta1[indices_beta1 == i] for i in range(1, len(bins)+1)]
centres_mass_beta1 = np.array([i.mean(0) for i in groups_beta1])


# errorbars
f2, ax2 = plt.subplots()
cellmask_errs = np.array([np.std(i, axis=0)/(i.shape[0]**0.5) for i in groups_cellmask])
beta1_errs = np.array([np.std(i, axis=0)/(i.shape[0]**0.5)  for i in groups_beta1])
# cellmask_errs = np.array([np.std(i, axis=0) for i in groups_cellmask])
# beta1_errs = np.array([np.std(i, axis=0) for i in groups_beta1])


ax2.scatter(radius_cellmask, centres_cellmask, color='c', s=30, alpha=0.5, edgecolors='none' )
ax2.scatter(radius_beta1, centres_beta1, color=(0.45,)*3, s=30, alpha=0.5, edgecolors='none' )

ax2.set_xlabel('fwhm nanopillar / nm')
ax2.set_ylabel('Intensity at centre nanopillar')

ax2.errorbar(*centres_mass_cellmask.T, xerr=cellmask_errs.T[0], yerr=cellmask_errs.T[1], 
             fmt='o', capsize=3, markersize=1, color='b')

ax2.errorbar(*centres_mass_beta1.T, xerr=beta1_errs.T[0], yerr=beta1_errs.T[1], 
             fmt='o', capsize=3, markersize=1, color='k')

ax2.set_xlim( [200, 1230] )
ax2.set_ylim( [0, 4.2] )

ax2.set_xlabel('fwhm nanopillar / nm')
ax2.set_ylabel('intensity at centre nanopillar')





# %% histogram

# make histogram
# color code by level expression
# use proper label for radius, convert to nm


f, ax = plt.subplots()

bins = np.linspace(0.4, 8.8, 30)


ax.hist(intensities_tip, bins=bins, facecolor='b', alpha=0.5, edgecolor='k', density=True)
#ax.hist(intensities_centre, bins=bins, facecolor='b', alpha=0.5, edgecolor='k', density=True)

ax.set_xlabel(r'Intensity tip nanopillar')
ax.set_ylabel(r'count')




# %% histogram radiuses

# make histogram
# color code by level expression
# use proper label for radius, convert to nm


f, ax = plt.subplots()

bins = np.linspace(10, 25, 40)

ax.hist(radiuses, bins=bins, facecolor='k', alpha=0.5, edgecolor='k' )

ax.set_xlabel(r'diameter / pixels')
ax.set_ylabel(r'count')





# %% color code + control

tt=np.load(r"E:\OneDrive - University of St Andrews\Paolo Annibale's files - QUBICS\Data\Confocal Data\tmk5\30-10-2025\radius-intensity.npz")


f, ax = plt.subplots()

colors = tt['expressions'] 

ax.scatter(radiuses/2*50, intensities_tip, color='k', s=20 )
sc = ax.scatter(tt['radiuses']/2*50, tt['intensities_tip'], c=colors, cmap='gist_rainbow', s=30 )

cbar = plt.colorbar(sc)
cbar.set_label('level expression')



ax.set_xlabel('radius nanopillar / nm')
ax.set_ylabel('intensity at tip nanopillar')



f, ax = plt.subplots()

colors = tt['expressions'] 

ax.scatter(radiuses/2*50, intensities_centre, color='k', s=20 )
sc = ax.scatter(tt['radiuses']/2*50, tt['intensities_centre'], c=colors, cmap='gist_rainbow', s=30 )

cbar = plt.colorbar(sc)
cbar.set_label('level expression')



ax.set_xlabel('radius nanopillar / nm')
ax.set_ylabel('intensity at tip nanopillar')


ax.legend(['cell mask', 'receptor'])





















