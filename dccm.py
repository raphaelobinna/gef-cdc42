import MDAnalysis as mda
from MDAnalysis.analysis import align
from MDAnalysis.analysis.rms import RMSF
import numpy as np
import matplotlib.pyplot as plt

# Load trajectory
u = mda.Universe('md.tpr', 'md_fit.xtc')
ca = u.select_atoms('name CA')

# Align trajectory
align.AlignTraj(u, u, select='backbone', in_memory=True).run()

# Calculate position deviations
positions = np.array([ca.positions for ts in u.trajectory])
mean_pos = positions.mean(axis=0)
deviations = positions - mean_pos

# Calculate correlation matrix
n_atoms = len(ca)
corr_matrix = np.zeros((n_atoms, n_atoms))

for i in range(n_atoms):
    for j in range(n_atoms):
        corr_matrix[i,j] = np.dot(deviations[:,i,:].flatten(), 
                                   deviations[:,j,:].flatten())

# Normalize
for i in range(n_atoms):
    for j in range(n_atoms):
        corr_matrix[i,j] /= np.sqrt(corr_matrix[i,i] * corr_matrix[j,j])

# Plot
plt.figure(figsize=(10,8))
plt.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(label='Cross-correlation')
plt.xlabel('Residue')
plt.ylabel('Residue')
plt.title('Dynamic Cross-Correlation Matrix')
plt.savefig('dccm.png', dpi=300)