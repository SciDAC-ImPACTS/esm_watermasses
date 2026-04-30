import os
import subprocess

from fastjmd95 import drhodt, drhods
import numpy as np
from scipy import signal
import xarray as xr


def build_wmt_fluxes(data):
    """
    Build surface density, temperature and salinity fluxes for calculating
    surface Water Mass Transformation.
    """

    # Define constants
    cp_sw = 3996.0     # Heat capacity of seawater [J kg-1 K-1]
    rho_sw = 1026.0   # Seawater density constant [kg m-3]
    rho_fw = 1000.0   # Freshwater density constant [kg m3]

    # Get surface salinity and temperature
    S, T = [data[name].isel(depth=0) for name in ('salinity', 'temperature')]

    # Add up total Heat and FW fluxes
    ctgys = {
        'Heat': ['rad', 'latent', 'sensible', 'seaIce'],
        'FW'  : ['evaporation', 'precipitation', 'runoff', 'seaIce'],
    }
    for ctgy, names in ctgys.items():
        data[f'total{ctgy}Flux'] = sum([data[f'{name}{ctgy}Flux'] for name in names])

    # Calculate expansion coefficients
    alpha = -drhodt(S, T, 0) / rho_sw
    beta = drhods(S, T, 0) / rho_sw

    # Temperature volume flux [degC m s-1]
    data['temperatureFlux'] = data['totalHeatFlux'] / cp_sw / rho_sw

    # Salinity volume flux [S m s-1]
    data['salinityFlux'] = (
        - data['totalFWFlux'] * S / rho_fw           # -kgFW/m2/s * S * m3/kgFW
        + data['seaIceSalinityFlux'] * 1e3 / rho_sw  # kgSalt/m2/s * gSalt/kgSalt * m3/kgSW
        + data['salinityRestoring']                  # S m s-1
    )

    # Density fluxes [kg m-2 s-1]
    data['densityHeatFlux'] = -alpha * rho_sw * data['temperatureFlux']
    data['densitySaltFlux'] = beta * rho_fw * data['salinityFlux']
    data['densityTotalFlux'] = data['densityHeatFlux'] + data['densitySaltFlux']

    return data


def remap_variable(da, mapfile, bbox=[-99, 44, -35, 84], cache=True):
    """
    Regrid an xarray.DataArray variable from the MPAS unstructured mesh to
    lonlat.

    Parameters
    ----------
    da : xarray.DataArray
        DataArray on source grid

    mapfile : str
        Path to regridding weights file

    bbox : list
        Bounding box to trim regridded field to

    cache : bool
        File caching flag (if True, cache files in /tmp)
    """

    # Build filenames
    varName = da.name
    meshname = mapfile.split('_')[1]
    prefix = f'/tmp/{varName}_{meshname}'
    if 'depth' in da.coords:
        prefix = f'{prefix}_{float(da.depth.values):.0f}m'
    if 'time' in da.coords:
        years = da.time[[0, -1]].dt.year
        prefix = f'{prefix}_{years[0]:03d}-{years[1]:03d}'
    filename_cached = f'{prefix}.nc'
    filename_remapped = f'{prefix}_remapped.nc'

    # If remapped file is not cached, rebuild it
    if not os.path.exists(filename_remapped):

        # If no cache file, rebuild it
        if not os.path.exists(filename_cached):
            if 'time' in da.coords:
                da = da.mean(dim='time')
            ds = xr.open_dataset(mapfile)
            array = np.full(ds.sizes['n_a'], np.nan)
            nCells = da.nCells.astype(int).values
            array[nCells] = da.values
            ds = xr.Dataset({varName: ('nCells', array)})
            ds[varName].encoding = {'dtype': 'float32', '_FillValue': -1e20}
            ds.to_netcdf(filename_cached)
    
        # Remap file
        args = [
            'ncremap', '--no_stdin', '-m', mapfile,
            filename_cached, filename_remapped,
        ]
        subprocess.run(args, check=True)

    # Open remapped file and trim to bbox
    da = xr.open_dataset(filename_remapped)[varName]
    da = da.sel(lon=slice(*bbox[:2]), lat=slice(*bbox[2:]))

    # Remove temporary variables
    if not cache:
        os.remove(filename_cached)
        os.remove(filename_remapped)

    return da


def downsample(array, widths=(5, 5), func='mean'):
    """Downsample array using a groupby mean every w elements.
    Pads the array dimensions with nan so that `numpy.reshape` can be used
    in the groupby operation.
    """

    # Resample array
    pad = [(0, w-dim%w) for dim, w in zip(array.shape, widths)]
    array = np.pad(array, pad, constant_values=np.nan)
    args = [arg for dim, w in zip(array.shape, widths) for arg in (int(dim/w), w)]
    axis = tuple(i for i, e in enumerate(args) if e in widths)
    array = getattr(np, 'nan' + func)(array.reshape(*args), axis=axis)
    
    return array


def lowpass(data, cutoff=10, window_type='boxcar'):
    """Apply a Finite Impulse Response (FIR) lowpass filter according
    to the window_type and cutoff using a convolution algorithm
    """
    
    # Calculate low-pass signal
    window = signal.get_window(window_type, cutoff)
    filtered = np.convolve(data, window / sum(window), mode='same')
    
    return filtered


def plot_binned_curve(
    ax, x, array, w=5, color=None, ls=None,
    label=None, smoothing=False, force_zero=False,
):
    """
    Plot the mean and variability of binned curve (e.g., surface density
    transformation).
    """
    
    # Set color (default black)
    color = 'k' if color is None else color
    
    # Get mean and percentile variability
    mean = array.mean(axis=0)
    offset = float(mean[-1]) if force_zero else 0
    mean = mean - offset
    var = [getattr(np, func)(array, axis=0) - offset for func in ('min', 'max')]
    
    # Lowpass filter
    if smoothing:
        mean = lowpass(mean, w)
        var = [lowpass(bound, w) for bound in var]
    
    # Plot
    ax.fill_between(x, *var, fc=color, ec=color, alpha=0.15)
    ax.plot(x, mean, color=color, ls=ls, label=label)


def clabel_cartopy(
    ax, c, pos, proj, proj_ref, fontsize=10,
    inline=True, inline_spacing=-11.5,
):
    """
    Add contour labels to a cartopy projection plot.

    Parameters
    ----------
    ax : matplotlib.pyplot.axis
        Matplotlib axis object

    c : matplotlib.pyplot.contour
        Matplotlib contour collection

    pos : list of tuples
        List of label positions and rotations (lon, lat, deg)

    proj : cartopy projection
        Projection of the cartopy plot

    proj_ref : cartopy projection
        Reference projection of the cartopy plot (e.g., crs.PlateCarree)
    """

    # Add contour labels to cartopy projection plot
    pos = np.array(list(zip(*pos)))
    pos, angles = pos[:2, :], pos[2, :]
    pos = proj.transform_points(proj_ref, *pos)
    pos = [tuple(xy) for xy in pos[:, :2]]
    labels = ax.clabel(
        c, manual=pos, fontsize=fontsize,
        inline=inline, inline_spacing=inline_spacing,
    )
    for l, angle in zip(labels, angles):
        l.set_rotation(angle)
