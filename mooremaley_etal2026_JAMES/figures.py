import geojson
import numpy as np
import xarray as xr
from cartopy import crs, feature
from fastjmd95 import rho as calc_rho
from matplotlib import pyplot as plt, patches, colors
from scipy.ndimage import gaussian_filter

import viztools


def plot_study_area(geojson_path):
    """
    Plot map of the subpolar North Atlantic ocean and overlay analysis regions.

    Figure 1 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    geojson_path : str
        Path to geojson files that define study area regions

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """
    
    # Make map figure
    proj, proj_ref = crs.LambertConformal(-30, 60), crs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10, 7.5), subplot_kw={'projection': proj})
    ax.set_extent([-57, -2, 45, 70])

    # Add coastlines and gridlines
    ax.add_feature(feature.NaturalEarthFeature(
        'physical', 'land', '10m',
        color='dimgray', edgecolor='k', linewidth=0.5,
    ))
    gl = ax.gridlines(
        linestyle=':', linewidth=0.75, color='gray', draw_labels=True,
        xlocs=range(-80, 41, 20), x_inline=False,
        ylocs=range(50, 81, 10), y_inline=False,
    )
    gl.bottom_labels, gl.right_labels = False, False

    # Add bathymetry
    url = (
        'https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/'
        '60s/60s_bed_elev_netcdf/ETOPO_2022_v1_60s_N90W180_bed.nc'
    )
    ds = xr.open_dataset(url).sel(lon=slice(-80, 21, 10), lat=slice(45, 76, 10))
    c = ax.contourf(
        ds.lon, ds.lat, -ds.z, levels=range(0, 5001, 250),
        cmap='Blues', extend='max', transform=proj_ref,
        zorder=-10, alpha=0.7, antialiased=True,
    )

    # Add polygons
    fc = []
    for region in ['iceland_rockall', 'irminger_sea', 'labrador_sea']:
        with open(f'{geojson_path}/{region}.geojson') as f:
            fc.append(geojson.load(f)['features'][0])
    fc = geojson.FeatureCollection(fc)
    for feat in fc['features']:
        xy = np.array(feat['geometry']['coordinates'][0])
        ax.add_patch(patches.Polygon(
            xy, fc='mistyrose', ec='r', lw=2,
            alpha=0.5, transform=proj_ref, zorder=-10,
        ))

    # Add annotations
    annotations = [
        {'str': 'Iceland\nBasin'       , 'xy': (0.65, 0.55), 'c': 'k', 'w': 'bold'  , 'r':   0},
        {'str': 'Irminger\nSea'        , 'xy': (0.45, 0.60), 'c': 'k', 'w': 'bold'  , 'r':   0},
        {'str': 'Labrador\nSea'        , 'xy': (0.15, 0.50), 'c': 'k', 'w': 'bold'  , 'r':   0},
        {'str': 'Nordic\nSeas'         , 'xy': (0.77, 0.85), 'c': 'k', 'w': 'bold'  , 'r':   0},
        {'str': 'Greenland'            , 'xy': (0.37, 0.89), 'c': 'w', 'w': 'bold'  , 'r':   0},
        {'str': 'Iceland'              , 'xy': (0.64, 0.72), 'c': 'w', 'w': 'bold'  , 'r':   0},
        {'str': 'Canada'               , 'xy': (0.04, 0.30), 'c': 'w', 'w': 'bold'  , 'r':   0},
        {'str': 'U.K.'                 , 'xy': (0.95, 0.28), 'c': 'w', 'w': 'bold'  , 'r':   0},
        {'str': 'OSNAP\nEast'          , 'xy': (0.37, 0.48), 'c': 'k', 'w': 'normal', 'r': -15},
        {'str': 'OSNAP\nWest'          , 'xy': (0.21, 0.37), 'c': 'k', 'w': 'normal', 'r':  66},
        {'str': 'Iceland-Faroe\nRidge' , 'xy': (0.75, 0.68), 'c': 'k', 'w': 'normal', 'r': -27},
        {'str': 'Reykjanes\nRidge'     , 'xy': (0.54, 0.55), 'c': 'k', 'w': 'normal', 'r':  52},
        {'str': 'Davis\nStrait'        , 'xy': (0.17, 0.85), 'c': 'k', 'w': 'normal', 'r': -17},
    ]
    for ann in annotations:
        ax.text(
            *ann['xy'], ann['str'], color=ann['c'], fontweight=ann['w'],
            rotation=ann['r'], ha='center', va='center', transform=ax.transAxes,
        )

    # Colorbar
    cax = fig.add_axes([0.45, 0.09, 0.45, 0.02])
    cbar = fig.colorbar(
        c, cax=cax, label='Depth [m]', orientation='horizontal',
        ticks=range(0, 5001, 1000),
    )

    return fig


def plot_AMOC(datasets, filename_rapid):
    """
    Plot the AMOC time series at 26.5N and the mean density-coordinate AMOC
    during years 51-60.

    Figure 2 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `moc` variables.

    filename_rapid : str
        Path to the RAPID data netCDF file.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Plotting properties for meshes
    meshes = {
        'LR': {'c': 'tab:blue'  , 'cpos': [(20, 23), (10, 27.7)]},
        'HR': {'c': 'tab:orange', 'cpos': [(20, 23), (-20, 26.7), (-15, 27.2), (10, 27.5)]},
    }

    # Axis properties for bottom panels
    axprops = [
        {'ylim': [26.5, 22], 'yticks': [22], 'ticksoff': 'bottom'},
        {'ylim': [28.2, 26.5], 'yticks': [27, 28], 'ticksoff': 'top'},
    ]
    
    # Make figure layout
    fig = plt.figure(figsize=(10, 6.5))
    axs_top = fig.add_subplot([0.1, 0.57, 0.8, 0.33])
    xpos, ypos = [0.1, 0.51], ([0.38, 0.1], [0.1, 0.28])
    axs_bot = [fig.add_subplot([x, y[0], 0.39, y[1]]) for x in xpos for y in zip(*ypos)]
    axs_bot = np.array(axs_bot).reshape(2, 2)
    axs_top.set_xlim(0, 60)
    axs_top.set_ylim(5, 28)
    tslc = slice('0051-01-01', '0060-12-31')

    # Plot RAPID timeseries
    ds = xr.open_dataset(filename_rapid)
    amoc = ds.moc_mar_hc10.resample(time='1ME').mean()
    time = amoc.time.dt.decimal_year.values - 1948
    axs_top.plot(time, amoc, 'k-', alpha=0.4, zorder=0)
    amoc = ds.moc_mar_hc10.resample(time='1YE').mean()
    time = amoc.time.dt.decimal_year.values - 1948.5
    axs_top.plot(time, amoc, 'ko-', ms=4, zorder=1, label='obs')

    # Loop through simulations
    for axs, meshName, label in zip(axs_bot, meshes, ['(b)', '(c)']):

        # Load AMOC dataset
        ds = datasets[meshName]

        # Plot top panel, AMOC timeseries
        amoc = ds.mocResolved
        if 'mocGM' in ds:
            amoc = amoc + ds.mocGM
        amoc = amoc.sel(latMOC=26.5, method='nearest').max(dim='depth')
        time = amoc.time.dt.decimal_year.values - 1
        axs_top.plot(
            time, amoc, color=meshes[meshName]['c'], alpha=0.4, zorder=0,
        )
        amoc = amoc.resample(time='1YE').mean()
        time = amoc.time.dt.decimal_year.values - 1.5
        axs_top.plot(
            time, amoc, '-o', color=meshes[meshName]['c'],
            ms=4, zorder=1, label=meshName,
        )
        
        # Plot bottom panels, mean AMOC
        lat, sigma = ds.latMOCdensity, ds.densityBins
        amoc = ds.mocDensity.sel(time=tslc).mean(dim='time').T
        for ax, props in zip(axs, axprops):
            c = ax.contourf(
                lat, sigma, amoc, levels=np.arange(-25, 26),
                cmap='BrBG_r', extend='both',
            )
            cs = ax.contour(
                lat, sigma, amoc, levels=[5, 10, 15, 20, 25], colors='k',
            )
            ax.set_xlim(-35.5, 80)
            ax.set_ylim(props['ylim'])
            ax.yaxis.set_ticks(props['yticks'])
            ax.spines[props['ticksoff']].set_visible(False)
            ax.clabel(
                cs, inline=1, manual=meshes[meshName]['cpos'],
                fontsize=10, fmt='%d Sv',
            )
            if meshName == 'HR':
                ax.yaxis.set_ticklabels('')
        axs[0].xaxis.set_ticks([])
        axs[0].text(0.01, 0.7, f'{label} {meshName}', transform=axs[0].transAxes)
        axs[1].plot([-35.5, 80], [26.5, 26.5], 'k--', clip_on=False)
        axs[1].set_xlabel('Latitude')

    # Final formatting
    axs_top.grid(ls=':')
    axs_top.set_xlabel('Years since start of simulation')
    axs_top.set_ylabel('[Sv]')
    axs_top.text(0.005, 0.92, '(a)', transform=axs_top.transAxes)
    axs_bot[0, 1].set_ylabel(
        'Potential Density ($\\sigma_0$) [kg m$^{-3}$]', y=0.72,
    )
    axs_top.legend(
        loc=3, borderpad=0.3, borderaxespad=0.15,
        labelspacing=0.3, frameon=False,
    )

    # Add colorbar
    cax = fig.add_axes([0.15, -0.01, 0.7, 0.025])
    fig.colorbar(
        c, cax=cax, label='[Sv]', ticks=[-20, -10, 0, 10, 20],
        orientation='horizontal',
    )
    
    return fig


def plot_biases(datasets, datapath, decade=5):
    """Plot simulation biases for several variables, as the difference
    between the simulations and the observations.

    Figure 3 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `cell` variables.

    datapath : str
        Path to the directory containing the observation netCDF files.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Plotting parameters for variables
    variables = {
        'temperature': {
            'title': 'Ann. surface temperature',
            'units': '[$^{\\circ}$C]', 'cmap': 'inferno',
            'clims': (-2, 26, 1, 6), 'cticks': (0, 26, 5, 6, 2),
        },
        'salinity': {
            'title': 'Ann. surface salinity',
            'units': '', 'cmap': 'viridis',
            'clims': (32, 36.8, 0.25, 2.5), 'cticks': (32, 36.1, 1, 2, 1),
        },
        'mixedLayerDepth': {
            'title': 'JFM mixed layer depth',
            'units': '[m]', 'cmap': 'BuPu',
            'clims': (0, 701, 50, 500), 'cticks': (0, 701, 200, 500, 250),
        },
        'iceFraction': {
            'title': 'JFM sea ice fraction',
            'units': '[fraction]', 'cmap': 'Blues',
            'clims': (0, 1.1, 0.1, 0.8), 'cticks': (0, 1.1, 0.2, 0.8, 0.4),
        },
    }

    # Plotting parameters for meshes
    meshes = {
        'LR': {
            'sigmalabels': [
                (-15, 46, -10), (-18, 52, -10), (-20, 61,  10),
                (-8, 69, -80), (2, 73, -50),
            ],
        },
        'HR': {
            'sigmalabels': [
                (-16, 42, -5), (-18, 49, -25), (-20, 56, -30),
                (-35, 62, 70), (1, 67,  85),
            ],
        },
    }

    # Load observation datasets
    #   - requires these datasets to be downloaded/compiled from their
    #     respective sources and placed into `datapath`
    data_obs = {}
    filename = f'{datapath}/MODEL.SST.HAD187001-198110.OI198111-201203.nc'
    ds = xr.open_dataset(filename).sel(time=slice('1998-01-01', '2007-12-31'))
    ds['lon'] = ds['lon'].where(ds['lon'] <= 180, ds['lon'] - 360)
    data_obs['temperature'] = ds.SST.mean(dim='time').sortby('lon')
    filename = f'{datapath}/Aquarius_V3_SSS_Monthly.nc'
    data_obs['salinity'] = xr.open_dataset(filename).SSS.mean(dim='time')
    filename = f'{datapath}/holtetalley_mld_climatology.nc'
    ds = xr.open_dataset(filename).swap_dims({'iLAT': 'lat', 'iLON': 'lon'})
    data_obs['mixedLayerDepth'] = ds.mld_dt_mean.isel(iMONTH=[0, 1, 2]).mean(dim='iMONTH')
    filename = f'{datapath}/SSMI_NASATeam_gridded_concentration_NH_jfm.interp0.5x0.5.nc'
    ds = xr.open_dataset(filename).rename({'t_lat': 'lat', 't_lon': 'lon'})
    data_obs['iceFraction'] = ds.AICE

    # Make map figure
    proj, proj_ref = crs.LambertConformal(-40, 60), crs.PlateCarree()
    extent = [-75, -8, 31, 82]
    fig, axs = plt.subplots(
        4, 3, figsize=(10, 13), subplot_kw={'projection': proj},
        gridspec_kw={'hspace': 0.05, 'wspace': 0.05},
    )

    # Loop through meshes
    for col, meshName in zip(axs.T[1:], meshes):

        # Slice simulation dataset and get sigma
        mapfile = f'{datapath}/map_GMPAS{meshName}_to_0.5x0.5degree_bilinear.nc'
        ds = datasets[meshName][decade]
        idx_JFM = ds.time.dt.month.isin([1, 2, 3])
        sigma = ds.density.isel(depth=0).sel(time=idx_JFM) - 1000
        sigma = viztools.remap_variable(sigma, mapfile)

        # Set column title
        col[0].set_title(f'{meshName} $-$ obs (years 51-60)')

        # Loop through variables
        for ax_left, ax_right, varName in zip(axs[:, 0], col, variables):

            # Get variable array
            da_obs = data_obs[varName]
            title, units, cmap, clims, cticks = variables[varName].values()
            if varName in ['mixedLayerDepth', 'iceFraction']:
                da = ds[varName].sel(time=idx_JFM)
            else:
                da = ds[varName].isel(depth=0)
            da = viztools.remap_variable(da, mapfile)
            da = da.interp(lon=da_obs.lon, lat=da_obs.lat)

            # Plot observed data and add colorbar
            if meshName == 'LR':
                c = ax_left.contourf(
                    da_obs.lon, da_obs.lat, da_obs,
                    levels=np.arange(*clims[:3]), extend='both',
                    cmap=cmap, transform=proj_ref,
                )
                ax_left.set_extent(extent)
                ax_left.add_feature(feature.NaturalEarthFeature(
                    'physical', 'land', '110m', color='gray', edgecolor='k',
                ))
                pos = ax_left.get_position()
                ax_left.set_position([pos.x0-0.07, pos.y0, pos.width, pos.height])
                cax = fig.add_axes([pos.x1-0.06, pos.y0, 0.01, pos.height])
                ticks = np.arange(*cticks[:3])
                cbar = fig.colorbar(c, cax=cax, label=units, ticks=ticks)
                ax_left.text(
                    -0.08, 0.5, title, va='center',
                    rotation=90, transform=ax_left.transAxes,
                )

            # Plot bias and sigma
            c = ax_right.contourf(
                da_obs.lon, da_obs.lat, da - da_obs,
                levels=np.arange(-clims[3], clims[3]+clims[2], clims[2]),
                extend='both', cmap='RdBu_r', transform=proj_ref,
            )
            cs = ax_right.contour(
                sigma.lon, sigma.lat, sigma, colors='k', linewidths=0.75,
                levels=[27, 27.2, 27.4, 27.6, 27.8], transform=proj_ref,
            )
            if varName == 'temperature':
                viztools.clabel_cartopy(
                    ax_right, cs, meshes[meshName]['sigmalabels'],
                    proj, proj_ref,
                )

            # Add continents
            ax_right.set_extent(extent)
            ax_right.add_feature(feature.NaturalEarthFeature(
                'physical', 'land', '110m', color='gray', edgecolor='k',
            ))

            # Add bias colorbar
            if meshName == 'HR':
                pos = ax_right.get_position()
                cax = fig.add_axes([pos.x1+0.01, pos.y0, 0.01, pos.height])
                ticks = np.arange(-cticks[3], cticks[3] + cticks[4], cticks[4])
                cbar = fig.colorbar(c, cax=cax, label=units, ticks=ticks)
    
    # Add col[0] title and panel labels
    axs[0, 0].set_title('Observations')
    for k, ax in enumerate(axs.T.ravel()):
        ax.text(
            0.025, 0.925, f'({chr(97+k)})', transform=ax.transAxes,
            bbox={'boxstyle': 'square', 'facecolor': 'w'},
        )

    return fig


def plot_adjustment(dataset, mapfile):
    """
    Plot the surface fields that show the simulation adjustment over the
    first few years.

    Figures 4-5 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    dataset : dict of xarray.Dataset
        Dataset containing the `cell` variables for a given mesh.

    mapfile : str
        Path to the mapping weights file.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Plotting parameters for variables
    variables = {
        'temperature': {
            'title': 'JFM surface temperature',
            'units': '[$^{\\circ}$C]', 'cmap': 'inferno',
            'clims': (-2, 15, 1, 0), 'cticks': (-2, 15, 2),
        },
        'salinity': {
            'title': 'JFM surface salinity',
            'units': '', 'cmap': 'viridis',
            'clims': (33, 35.81, 0.25, 34.5), 'cticks': (33, 35.81, 0.5),
        },
        'density': {
            'title': 'JFM surface density',
            'units': '[kg m$^{-3}$]', 'cmap': 'PuBu',
            'clims': (26.5, 28.01, 0.1, 27.4), 'cticks': (26.6, 28.01, 0.2),
        },
        'mixedLayerDepth': {
            'title': 'JFM mixed layer depth',
            'units': '[m]', 'cmap': 'BuPu',
            'clims': (0, 1001, 50, 500), 'cticks': (0, 1001, 200),
        },
        'velocity': {
            'title': 'Ann. surface velocity',
            'units': '[m s$^{-1}$]', 'cmap': 'OrRd',
            'clims': (0, 0.31, 0.02), 'cticks': (0, 0.31, 0.1),
        },
    }

    # Make map figure
    proj, proj_ref = crs.LambertConformal(-40, 60), crs.PlateCarree()
    extent = [-62, 0, 45, 80]
    fig, axs = plt.subplots(
        5, 3, figsize=(9, 14.5), subplot_kw={'projection': proj},
        gridspec_kw={'hspace': 0.05, 'wspace': 0.05},
    )

    # Loop through time ranges
    got_lonlat_uv = False
    for col, years in zip(axs.T, [(1, 1), (2, 2), (3, 7)]):

        # Slice dataset
        tslc = slice(f'{years[0]:04d}-01-01', f'{years[1]:04d}-12-31')
        ds = dataset.sel(time=tslc)
        idx_JFM = ds.time.dt.month.isin([1, 2, 3])

        # Set column title
        if np.diff(years) == 0:
            title = f'Year {years[0]}'
        else:
            title = f'Years {years[0]}-{years[1]}'
        col[0].set_title(title)

        # Loop through variables
        for ax, varName in zip(col, variables):

            # Unpack properties
            title, units, cmap, clims, cticks = variables[varName].values()

            # Get speed and plot velocity vectors
            if varName == 'velocity':
                uv = []
                for name in ['velocityZonalResolved', 'velocityMeridionalResolved']:
                    da = ds[name].isel(depth=0)
                    da = viztools.remap_variable(da, mapfile)
                    if not got_lonlat_uv:
                        lon_uv = viztools.downsample(da.lon.values, widths=(5,))
                        lat_uv = viztools.downsample(da.lat.values, widths=(3,))
                        got_lonlat_uv = True
                    uv.append(da)
                da = np.sqrt(uv[0]**2 + uv[1]**2)
                u, v = [viztools.downsample(var.values, widths=(3, 5)) for var in uv]
                q = ax.quiver(
                    lon_uv, lat_uv, u, v, scale=1, width=0.005,
                    transform=proj_ref, zorder=10,
                )

            # Get scalars and plot reference contour
            else:
                da = ds[varName].sel(time=idx_JFM)
                if 'depth' in da.coords:
                    da = da.isel(depth=0)
                da = viztools.remap_variable(da, mapfile)
                if varName == 'density':
                    da = da - 1000
                ax.contour(
                    da.lon, da.lat, da, colors='w',
                    levels=[clims[3]], transform=proj_ref,
                )

            # Plot scalar filled contours
            c = ax.contourf(
                da.lon, da.lat, da, cmap=cmap, levels=np.arange(*clims[:3]),
                extend='both', transform=proj_ref,
            )

            # Add map
            ax.set_extent(extent)
            ax.add_feature(feature.NaturalEarthFeature(
                'physical', 'land', '110m', color='gray', edgecolor='k',
            ))

            # Add side title and colorbar
            if years[0] == 1:
                ax.text(
                    -0.08, 0.5, title, va='center', rotation=90,
                    transform=ax.transAxes,
                )
            elif years[0] == 3:
                pos = ax.get_position()
                cax = fig.add_axes([pos.x1+0.01, pos.y0, 0.01, pos.height])
                cbar = fig.colorbar(
                    c, cax=cax, label=units, ticks=np.arange(*cticks),
                )
                if varName != 'velocity':
                    cax.plot([0, 1], [clims[3], clims[3]], 'w-', lw=3)

    # Add panel labels
    for k, ax in enumerate(axs.ravel()):
        ax.text(
            0.025, 0.92, f'({chr(97+k)})', transform=ax.transAxes,
            bbox={'boxstyle': 'square', 'facecolor': 'w'},
        )

    return fig, axs


def plot_osnap_transport(datasets):
    """
    Plot velocity and density along the OSNAP-West and OSNAP-East transects.

    Figure 6 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `transect` variables for a given mesh.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """
    
    # Annotations
    annotations = {
        'Labrador\nCurrent'                   : {'xy': [0.060, 1.030], 'c': 'sienna'},
        'Deep\nWestern\nBoundary\nCurrent'    : {'xy': [-0.08, 0.300], 'c': 'sienna'},
        'West\nGreenland-\nIrminger\nCurrent' : {'xy': [0.300, 1.030], 'c': 'sienna'},
        'East\nGreenland-\nIrminger\nCurrent' : {'xy': [0.430, 1.030], 'c': 'sienna'},
        'Irminger\nCurrent'                   : {'xy': [0.560, 1.030], 'c': 'sienna'},
        'East\nReykjanes\nRidge\nCurrent'     : {'xy': [0.660, 1.030], 'c': 'sienna'},
        'North Atlantic Current'              : {'xy': [0.830, 1.030], 'c': 'sienna'},
        'Canada'                              : {'xy': [0.045, 0.800], 'c': 'wheat'},
        'Greenland'                           : {'xy': [0.370, 0.500], 'c': 'wheat'},
        'Reykjanes\nRidge'                    : {'xy': [0.590, 0.250], 'c': 'wheat'},
        'Rockall\nPlateau'                    : {'xy': [0.840, 0.550], 'c': 'wheat'},
        'Labrador Basin'                      : {'xy': [0.200, 0.025], 'c': 'w'},
        'Irminger\nBasin'                     : {'xy': [0.470, 0.050], 'c': 'w'},
        'Iceland\nBasin'                      : {'xy': [0.730, 0.100], 'c': 'w'},
        'Rockall\nTrough'                     : {'xy': [0.940, 0.310], 'c': 'w'},
    }

    # Make figure
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'hspace': 0.1})
    tslc = slice('0003-01-01', '0007-12-31')

    # Loop through meshes and transects
    for ax, meshName, panellabel in zip(axs, ['LR', 'HR'], ['(a)', '(b)']):
        
        # Load transect variables along OSNAP-W + OSNAP-E
        varNames = ['distTransect', 'density', 'velocityNormalResolved']
        transect = {varName: [] for varName in varNames}
        for transectName in ['OSNAP West', 'OSNAP East']:
            ds = datasets[meshName].sel(time=tslc, transectNames=transectName)
            ds = ds.sel(nTransectEdges=ds.edgeTransect.notnull())
            depth = ds.depth * 1e-3
            for varName in varNames:
                da = ds[varName]
                if 'time' in da.coords:
                    da = da.mean(dim='time')
                transect[varName].append(da.values)
        distance = transect['distTransect']
        distance[1] = distance[1] + distance[0][-1] + 50
        distance = np.hstack(distance)
        density = np.vstack(transect['density']).T - 1000
        velocity = np.vstack(transect['velocityNormalResolved']).T
        velocity = np.ma.masked_equal(velocity, 0)
            
        # Plot velocity pcolor and density contours and add contour labels
        c = ax.pcolormesh(
            distance, depth, velocity, vmin=-0.2, vmax=0.2, cmap='BrBG_r',
            rasterized=True,
        )
        cs = ax.contour(
            distance, depth, density, levels=[27.4, 27.7, 27.8, 27.9],
            colors='k', linewidths=0.75,
        )
        clocs = [
            (800, 3), (850, 1.5), (900, 0.5), (600, 0),
            (1700, 3), (2400, 2), (2500, 1), (2400, 0.4),
        ]
        ax.clabel(cs, manual=clocs)

        # Formatting
        ax.set_facecolor('gray')
        ax.set_xlim(0, 3800)
        ax.set_ylim(4.3, 0)

        # Add annotations
        if meshName == 'LR':
            for label, ann in annotations.items():
                rotation = 90 if label == 'Greenland' else 0
                ax.text(
                    *ann['xy'], label, ha='center', color=ann['c'],
                    fontsize=10.5, rotation=rotation, transform=ax.transAxes,
                )
            ax.arrow(
                -0.025, 0.43, 0.11, 0, head_width=0.05, head_length=0.01,
                fc='k', clip_on=False, transform=ax.transAxes,
            )
        title = f'{panellabel} {meshName}'
        ax.text(0.01, 0.02, title, color='w', transform=ax.transAxes)

    # Final formatting
    axs[0].xaxis.set_ticklabels('')
    axs[1].set_xlabel('Distance [km]')
    axs[1].set_ylabel('Depth [km]', y=1.05)

    # Add colorbar
    cax = fig.add_axes([0.91, 0.15, 0.01, 0.7])
    clabel = 'Poleward velocity [m s$^{-1}$]'
    fig.colorbar(c, cax=cax, label=clabel, ticks=np.arange(-0.2, 0.21, 0.1))
    
    return fig


def plot_surface_WMT(datasets, datapath, binName, binLevels):
    """
    Plot water mass transformation as a function of binName.

    Figures 7-9 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `cell` variables.

    datapath : str
        Path to the directory containing the observation netCDF files.

    binName: str
        Variable name of the binning dimension
        (one of 'density', 'temperature', 'salinity')

    binLevels: list
        List of 3 levels for binning the 2D surface transformation

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Bin properties (bins are 10x larger here for 2D transformation plots)
    #   w is the smoothing width, which has been reduced to 3 here because
    #   the TS binsizes in the data are doubled to (0.2, 0.02) in the data
    bin_props = {
        'density': {
            'w': 5, 'xlim': [27, 27.85, 0.2], 'ylim': [-3.0, 14.0, 5],
            'clim': [-20, 21, 1], 'binsize': 0.1, 'units': '[kg m$^{-3}$]',
        },
        'temperature': {
            'w': 3, 'xlim': [-2, 12.00, 2.0], 'ylim': [-8.0, 1.50, 2], 
            'clim': [-20, 21, 1], 'binsize': 1.0, 'units': '[$^{\\circ}$C]',
        },
        'salinity': {
            'w': 3, 'xlim': [33, 35.60, 0.5], 'ylim': [-2.5, 0.40, 1], 
            'clim': [-10, 11, 1], 'binsize': 0.1, 'units': '',
        },
    }
    w, xlim, ylim, clim, binsize, units = bin_props[binName].values()
    binNameFull = binName + 'Total' if binName == 'density' else binName

    # Plotting properties for meshes
    meshes = {
        'LR': {'title': 'Low Resolution', 'c': 'tab:blue'},
        'HR': {'title': 'High Resolution', 'c': 'tab:orange'},
    }

    # Plot details
    proj, proj_ref = crs.LambertConformal(-20, 70), crs.PlateCarree()
    extent = [-58, 7, 50, 78]
    tslc = slice('0003-01-01', '0007-12-31')
    levels = np.arange(*clim)
    levels = levels[levels != 0]

    # Make plot
    fig = plt.figure(figsize=(12, 8.5))
    gs = plt.GridSpec(3, 3, hspace=0.05, wspace=0.04, width_ratios=[1.32, 1, 1])
    axs_left = np.array([fig.add_subplot(gs[row, 0]) for row in range(3)])
    axs_right = []
    for col in range(1, 3):
        axs = [fig.add_subplot(gs[row, col], projection=proj) for row in range(3)]
        axs_right.append(axs)
    axs_right = np.array(axs_right)
    for ax in axs_left:
        pos = ax.get_position()
        ax.set_position([pos.x0-0.01, pos.y0, pos.width, pos.height])

    # Left panels
    regionNames = ['Iceland-Rockall', 'Irminger Sea', 'Labrador Sea']
    for ax, regionName in zip(axs_left, regionNames):

        # Loop through regions
        for meshName in ['LR', 'HR']:

            # Slice dataset
            ds = datasets['binned'][meshName].sel(
                time=tslc, regionNames=regionName,
            )
            bins = ds[binName + 'Bins'].values

            # Plot water mass transformation
            wmt = ds[binNameFull + 'Transformation'].resample(time='1YE').mean()
            viztools.plot_binned_curve(
                ax, bins, wmt, w=w, color=meshes[meshName]['c'],
                label=meshName, smoothing=True,
            )
        
        # Add zero line
        ax.plot(ax.get_xlim(), [0, 0], 'k--')

        # Add bin levels
        for binLevel in binLevels:
            ax.plot([binLevel, binLevel], ylim[:2], 'k--')

        # Formatting
        ax.set_xlim(xlim[:2])
        ax.set_ylim(ylim[:2])
        ax.xaxis.set_ticks(np.arange(xlim[0], xlim[1]+0.001, xlim[2]))
        ax.grid(ls=':')
        ax.text(0.01, 0.02, regionName, transform=ax.transAxes)
        if regionName != 'Labrador Sea':
            ax.xaxis.set_ticklabels('')

        # Custom y-ticks
        start = 0
        while start - ylim[2] >= ylim[0]:
            start = start - ylim[2]
        ax.yaxis.set_ticks(np.arange(start, ylim[1]+0.001, ylim[2]))

    # Final formatting
    label = binName.capitalize()
    axs_left[2].set_xlabel(f'{label} {units}')
    axs_left[1].set_ylabel(f'{label} transformation [Sv]')
    axs_left[0].set_title('Surface water mass transformation')
    axs_left[2].legend(loc=1)
    for k, ax in zip(range(3), axs_left):
        ax.text(0.015, 0.91, f'({chr(97+k)})', transform=ax.transAxes)

    # Right panels
    for col, meshName in zip(axs_right, ['LR', 'HR']):

        col[0].set_title(f"{meshes[meshName]['title']} ({meshName})")

        # Define mapfile        
        mapfile = f'{datapath}/map_GMPAS{meshName}_to_0.5x0.5degree_bilinear.nc'

        # Slice dataset and define binning array
        ds = datasets['cell'][meshName][0].sel(time=tslc)
        array = ds[binName][:, 0]
        if binName == 'density':
            array = array - 1000

        # Get min and max of the JFM binning array
        idx_JFM = ds.time.dt.month.isin([1, 2, 3])
        array_JFM = []
        for func in ['min', 'max']:
            da = getattr(array.sel(time=idx_JFM), func)(dim='time')
            da.name = f'{binName}_JFM_{func}'
            array_JFM.append(viztools.remap_variable(da, mapfile))
        
        # Calculate WMT surface fluxes
        flux = viztools.build_wmt_fluxes(ds)[f'{binNameFull}Flux']

        # Loop through binLevels
        for ax, level in zip(col, binLevels):

            # Sample surface flux over binning array 
            idx = (array > level - binsize / 2) & (array < level + binsize / 2)
            da = flux.where(idx, 0).mean(dim='time')
            da.name = f'{binNameFull}Flux_{level}'
            da = viztools.remap_variable(da, mapfile)
            da = da / binsize  # Units are m/s, or equivalently Sv km-2
            da = 1e6 * da      # Units are now 1e-6 Sv km-2

            # Plot 2D transformation
            c = ax.contourf(
                da.lon, da.lat, da, levels=levels, cmap='PiYG_r',
                extend='both', transform=proj_ref, zorder=-10,
            )

            # Plot outcrop extent
            for arr, ls in zip(array_JFM, ['-', '--']):
                ax.contour(
                    arr.lon, arr.lat, arr, levels=[level], colors='gray',
                    linestyles=ls, linewidths=0.75, transform=proj_ref,
                )

            # Add map
            ax.set_extent(extent)
            ax.add_feature(feature.NaturalEarthFeature(
                'physical', 'land', '50m', color='gray', edgecolor='k',
            ))

            if meshName == 'LR':
                ax.text(
                    0.07, 0.02, f'{level:.1f} {units}', transform=ax.transAxes,
                )
    
    # Add colorbar
    cax = fig.add_axes([0.505, 0.08, 0.35, 0.015])
    label = label + ' transformation [$10^{-6}$ Sv km$^{-2}$]'
    fig.colorbar(
        c, cax=cax, label=label, ticks=range(*clim[:2], 5),
        orientation='horizontal',
    )

    # Add panel label
    for k, ax in zip(range(6), axs_right.T.ravel()):
        ax.text(
            0.025, 0.91, f'({chr(100+k)})', transform=ax.transAxes,
            bbox={'boxstyle': 'square', 'facecolor': 'w'},
        )

    return fig


def plot_volumetric_TS(datasets):
    """
    Plot the difference in volumetric TS between the HR and LR simulations.

    Figure 11a-c from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `cell` variables.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Water mass annotations
    annotations = {
        'Iceland-Rockall': {
            'SPMW' : [35.30, 34.80, 8.6, 8.5],
            'LSW'  : [34.88, 34.57, 3.3, 2.0],
            'ISOW' : [35.05, 35.10, 3.9, 4.2],
        },
        'Irminger Sea': {
            'SPMW' : [35.30, 34.80, 8.6, 8.5],
            'LSW'  : [34.88, 34.57, 3.3, 2.0],
            'ISOW' : [35.05, 35.10, 3.9, 4.2],
            'DSOW' : [34.95, 35.00, 2.0, 1.0],
        },
        'Labrador Sea': {
            'NEADW': [35.00, 35.10, 3.9, 4.2],
            'LSW'  : [34.88, 34.57, 3.3, 2.0],
            'DSOW' : [34.95, 35.00, 2.0, 1.0],
        },
    }
    
    # Make plot
    fig, axs = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={'wspace': 0.05})
    tslc = slice('0003-01-01', '0007-12-31')
    bbox=[33.7, 35.7, -1.2, 12.5]

    # Get ST dims and calculate density field
    dims = ['salinity', 'temperature']
    ST = [datasets['LR'][f'{dim}Bins'].values for dim in dims]
    sigma = calc_rho(*np.meshgrid(*ST), 0) - 1000

    # Loop through regions
    for ax, regionName in zip(axs, ['Labrador Sea', 'Irminger Sea', 'Iceland-Rockall']):
    
        # Get volumetric TS for both meshes
        #   divide by 4 to correct for (0.2, 0.02) TS binsizes relative to paper
        da = []
        for meshName in ['LR', 'HR']:
            ds = datasets[meshName].sel(time=tslc).sel(regionNames=regionName)
            da.append(ds.binnedVolumeTS.mean(dim='time') / 4)
        da = da[1] - da[0]

        # Plot density contours
        cs = ax.contour(
            *ST, sigma, levels=np.arange(26, 28.1, 1),
            colors='gray', linewidths=0.3, zorder=-6,
        )
        ax.clabel(cs, manual=[(34.2, 12), (34.7, 8), (35.3, 4)])
        cs = ax.contour(*ST, sigma, levels=[27.6], colors='k', zorder=-6)
        ax.clabel(cs, manual=[(35.5, 9)])

        # Plot volumetric TS
        c = ax.pcolormesh(
            *ST, da, norm=colors.SymLogNorm(10, vmin=-2e4, vmax=2e4),
            cmap='RdBu_r', rasterized=True, zorder=-10,
        )

        # Add water mass annotations
        for label, pos in annotations[regionName].items():
            ax.plot(pos[0], pos[2], 'o', mec='k', mfc='magenta')
            ax.text(pos[1], pos[3], label)

        # Formatting
        ax.grid(color='k', ls=':')
        ax.set_xlim(bbox[:2])
        ax.set_ylim(bbox[2:])
        ax.xaxis.set_ticks(np.arange(34, 35.6, 0.5))
        ax.yaxis.set_ticks(range(0, 14, 2))
        ax.set_title(regionName)
        if regionName != 'Labrador Sea':
            ax.yaxis.set_ticklabels('')
    
    # Axis labels
    axs[1].set_xlabel('Salinity')
    axs[0].set_ylabel('Potential temperature [$^{\\circ}$C]')
    
    # Colorbar
    cax = fig.add_axes([0.175, -0.1, 0.675, 0.04])
    cbar = fig.colorbar(
        c, cax=cax, label='Difference in volume [km$^{-3}$]',
        orientation='horizontal',
    )

    # Add panel label
    for k, ax in enumerate(axs.ravel()):
        ax.text(0.01, 0.93, f'({chr(97+k)})', transform=ax.transAxes)

    return fig


def plot_WMF_TS(datasets, ctgy, w=4):
    """
    Plot water mass formation budget terms in TS space.

    Figures 10-12 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `cell` variables.

    ctgy : str
        Category to plot (one of 'wmt', 'transport', 'residual')

    w : int
        Downsampling pixel window for surface TS WMT (default 4)

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Boundary transport annotations
    arrowprops = {
        'headwidth': 5, 'headlength': 5, 'width': 0.1,
        'ec': 'navy', 'fc': 'navy',
    }
    annotations = {
        'Iceland-Rockall': {
            'NAC' : [35.00, 35.40, 11.7, 11.0],
            'NC'  : [35.58, 35.40,  6.0,  8.0],
            'ERRC': [35.50, 35.25,  4.4,  6.4],
            'ISOW': [35.50, 35.11,  2.5,  4.1],
            'LSW' : [34.50, 34.85,  4.5,  4.0],
            'ISO' : [35.30, 35.00, -1.0, -0.1],
        },
        'Irminger Sea': {
            'IC'  : [35.50, 35.25,  4.8,  7.0],
            'ISOW': [35.50, 35.11,  2.5,  4.1],
            'EGIC': [34.60, 34.90,  6.0,  4.5],
            'DSOW': [35.40, 35.00,  1.2,  3.0],
            'LSW' : [34.90, 34.90,  1.2,  3.0],
            'DSO' : [35.30, 35.00, -1.0, -0.1],
        },
        'Labrador Sea': {
            'WGIC': [34.70, 34.95,  6.2,  4.5],
            'DWBC': [34.88, 34.88,  0.5,  3.0],
            'DSOW': [35.40, 35.00,  1.2,  3.0],
        },
    }
    
    # Plotting properties for categories
    ctgys = {
        'wmt'      : {'clabel': 'Surface water mass formation'},
        'transport': {'clabel': 'Boundary transport'},
        'residual' : {'clabel': 'Residual volume flux'},
     }
    
    # Plotting properties for meshes
    meshes = {
        'LR': {'title': 'Low Resolution'},
        'HR': {'title': 'High Resolution'},
    }

    # Make plot
    fig, axs = plt.subplots(
        2, 3, figsize=(9, 6),
        gridspec_kw={'wspace': 0.05, 'hspace': 0.05},
    )
    tslc = slice('0003-01-01', '0007-12-31')
    bbox=[33.7, 35.7, -1.2, 12.5]

    # Get ST dims and calculate density field
    dims = ['salinity', 'temperature']
    ST = [datasets['LR'][f'{dim}Bins'].values for dim in dims]
    ST_vector = [viztools.downsample(dim, widths=(w,)) for dim in ST]
    sigma = calc_rho(*np.meshgrid(*ST), 0) - 1000
    
    # Loop through meshes
    for row, meshName in zip(axs, ['LR', 'HR']):
    
        # Add meshName label
        row[2].text(
            1.02, 0.5, f'{meshes[meshName]['title']} ({meshName})',
            weight='bold', va='center', rotation=-90, transform=row[2].transAxes,
        )
    
        # Loop through regions
        for ax, regionName in zip(row, ['Labrador Sea', 'Irminger Sea', 'Iceland-Rockall']):
            
            # Get WMT, WMF, and binned transport
            ds = datasets[meshName].sel(time=tslc, regionNames=regionName)
            WMT = [ds[f'{dim}TransformationTS'].mean(dim='time') for dim in dims]
            WMF = -sum([np.gradient(da, axis=dim) for da, dim in zip(WMT, [1, 0])])
            WMF = gaussian_filter(WMF, 1)
            transport = -ds.binnedTransportTS.mean(dim='time')
    
            # Downsample and mask WMT vectors
            WMT = [viztools.downsample(array, widths=(w, w)) * w for array in WMT]
            mask = np.sqrt(WMT[0]**2 + WMT[1]**2) < 0.01
            WMT = [np.ma.masked_where(mask, array) for array in WMT]
            
            # Assign DataArray based on plot category
            if ctgy == 'wmt':
                da = WMF
            elif ctgy == 'transport':
                da = transport
            elif ctgy == 'residual':
                da = transport - WMF
            else:
                raise ValueError(f'Unknown TS plot category {ctgy}')

            # Divide by 4 to correct for (0.2, 0.02) TS binsizes relative to paper
            da = da / 4
    
            # Plot density contours
            cs = ax.contour(
                *ST, sigma, levels=np.arange(26, 28.1, 1),
                colors='gray', linewidths=0.3, zorder=-6,
            )
            ax.clabel(cs, manual=[(34.2, 12), (34.7, 8), (35.3, 4)])
            cs = ax.contour(*ST, sigma, levels=[27.6], colors='k', zorder=-6)
            ax.clabel(cs, manual=[(35.5, 9)])
    
            # Plot WMF budget term
            c = ax.pcolormesh(
                *ST, da, norm=colors.SymLogNorm(1e-3, vmin=-0.1, vmax=0.1),
                cmap='PiYG_r', rasterized=True, zorder=-10,
            )

            # Category-specific plotting
            if ctgy == 'wmt':  # ---------- Plot WMT vectors
                q = ax.quiver(*ST_vector, *WMT, scale=5, width=0.007, zorder=-8)
                if meshName == 'LR' and regionName == 'Labrador Sea':
                    qk = ax.quiverkey(q, 0.85, 0.04, 0.5, '0.5 Sv')
                    qk.set_zorder(0)
            elif ctgy == 'transport':  # -- Add boundary transport annotations
                for label, pos in annotations[regionName].items():
                    ax.annotate(
                        label + '$_{\\text{t}}$', xytext=(pos[0], pos[2]), xy=(pos[1], pos[3]),
                        color='navy', fontsize=10.5, ha='center', arrowprops=arrowprops,
                    )
    
            # Formatting
            ax.grid(color='k', ls=':')
            ax.set_xlim(bbox[:2])
            ax.set_ylim(bbox[2:])
            ax.xaxis.set_ticks(np.arange(34, 35.6, 0.5))
            ax.yaxis.set_ticks(range(0, 14, 2))
            if meshName == 'LR':
                ax.xaxis.set_ticklabels('')
                ax.set_title(regionName)
            if regionName != 'Labrador Sea':
                ax.yaxis.set_ticklabels('')
    
    # Axis labels
    axs[1, 1].set_xlabel('Salinity')
    axs[1, 0].set_ylabel('Potential temperature [$^{\\circ}$C]', y=1.01)

    # Add emphasis boxes for residual volume flux
    if ctgy == 'residual':
        boxes = [
            (0.20, -0.01, 0.30, 0.12, 40),
            (0.26, -0.05, 0.35, 0.30, 65),
            (0.30,  0.02, 0.35, 0.10, 35),
            (0.46,  0.14, 0.17, 0.12, 40),
        ]
        for ax, box in zip(axs[:, :2].ravel(), boxes):
            ax.add_patch(patches.Rectangle(
                box[:2], box[2], box[3], ec='blue', lw=2, angle=box[4],
                rotation_point='xy', fill=False, transform=ax.transAxes,
            ))
        label = 'Residual\nvolume flux\ndue to\nsurface\nformation'
        axs[1, 1].text(
            0.01, 0.47, label, fontsize=10.5, color='blue',
            transform=axs[1, 1].transAxes,
        )
    
    # Colorbar
    cax = fig.add_axes([0.175, -0.02, 0.675, 0.02])
    cbar = fig.colorbar(
        c, cax=cax, label=f"{ctgys[ctgy]['clabel']} [Sv]",
        orientation='horizontal',
    )

    # Add panel label
    for k, ax in enumerate(axs.ravel()):
        ax.text(0.01, 0.93, f'({chr(97+k)})', transform=ax.transAxes)

    return fig


def plot_salinity_budget(datasets, regionName):
    """
    Plot mixed layer salinity budget for a desired region.

    Figure 13 from Moore-Maley et al. 2026, JAMES.

    Parameters
    ----------
    datasets : dict of xarray.Dataset
        Datasets containing the `cell` variables.

    regionName : str
        Name of region.

    Returns
    -------
    fig : matplotlib.figure
        Matplotlib figure handle.
    """

    # Color palette
    palette = {
        'dSdt': 'k', 'TEND': 'tab:green', 'ENT': 'm',
        'ADV': 'royalblue', 'BDY': 'orange', 'MIX': 'orangered', 'SURF': 'c',
    }
    
    # Make plot
    fig, axs = plt.subplots(7, 1, figsize=(10, 12))
    ypos = [0.82, 0.76, 0.60, 0.54, 0.38, 0.32, 0.1]
    heights = [0.14, 0.055, 0.14, 0.055, 0.14, 0.055, 0.20]
    for ax, y, height in zip(axs, ypos, heights):
        ax.set_position([0.1, y, 0.8, height])
    tslc = slice('0001-01-01', '0008-02-01')
    legend_props = dict(
        handlelength=1.2, handletextpad=0.2, borderpad=0.3,
        borderaxespad=0.15, columnspacing=0.7,
    )
    
    # Get time index
    ds = datasets['budget']['LR'].sel(time=tslc)
    time, depth = ds.time.dt.decimal_year - 1, ds.depth
    
    # Calculate budget terms
    budget = {'LR': {}, 'HR': {}}
    for meshName in ['HR', 'LR']:
    
        # Get budget terms
        ds = datasets['budget'][meshName].sel(time=tslc, regionNames=regionName)
        budget[meshName]['ENT'] = ds.salEntTend
        budget[meshName]['BDY'] = ds.salHorzAdvFlux
        budget[meshName]['SURF'] = ds.salSurfTend
        budget[meshName]['ADV'] = ds.salAdvTend - budget[meshName]['BDY']
        budget[meshName]['MIX'] = ds.salMixTend - budget[meshName]['SURF']
        budget[meshName]['TEND'] = sum(budget[meshName].values())
        budget[meshName]['dSdt'] = np.gradient(ds.salinityML, time * 365, axis=0)
        budget[meshName]['salinity'] = ds.salinity.interp(depth=depth).T
    
        # Get MLD from cell data (no aggregate MLD available)
        ds = datasets['coords'][meshName].sel(regionNames=regionName)
        regionMask = ds.regionCellMasks.values
        area = ds.areaCell.values[regionMask]
        da = datasets['cell'][meshName][0].sel(time=tslc).mixedLayerDepth
        budget[meshName]['MLD'] = (da.values[:, regionMask] * area).sum(axis=1) / area.sum()
    
    # Get HR-LR differences
    budget['diff'] = {name: budget['HR'][name] - budget['LR'][name] for name in budget['LR']}
    
    # Plot salinity and mixed layer depth
    c = axs[6].contourf(
        time, depth, budget['diff']['salinity'],
        levels=np.arange(-0.8, 0.81, 0.05), extend='both', cmap='RdBu',
    )
    for meshName, ls in zip(['HR', 'LR'], ['-', ':']):
        axs[6].plot(time, budget[meshName]['MLD'], 'k', ls=ls, label=f'MLD ({meshName})')
    axs[6].set_xlim([0, 7])
    axs[6].set_ylim(400, 0)
    axs[6].set_xlabel('Years since start of simulation')
    axs[6].set_ylabel('[m]')
    axs[6].text(0.005, 0.93, '(d)', transform=axs[6].transAxes)
    axs[6].legend()
    
    # Loop through subpanels and budget variable groups
    panels = [axs[:2], axs[2:4], axs[4:6]]
    groups = [('dSdt', 'TEND', 'ENT'), ('ADV', 'BDY'), ('MIX', 'SURF')]
    for k, panel, group in zip(range(3), panels, groups):
    
        # Plot basic
        for name in group:
            for meshName, ls in zip(['HR', 'LR'], ['-', ':']):
                label = name if meshName == 'HR' else None
                panel[0].plot(
                    time, budget[meshName][name], ls=ls,
                    color=palette[name], label=label, zorder=-10,
                )
            panel[1].plot(
                time, budget['diff'][name], ls='-',
                color=palette[name], zorder=-10,
            )
    
        # Formatting
        panel[0].set_ylabel('Salinity Tend. [d$^{-1}$]')
        panel[1].set_ylabel('HR$-$LR [d$^{-1}$]')
        panel[1].yaxis.tick_right() 
        panel[1].yaxis.set_label_position('right')
        panel[0].text(0.005, 0.9, f'({chr(97+k)})', transform=panel[0].transAxes)
        if 'dSdt' in group:
            ylims = [(-0.03, 0.02), (-0.01, 0.01)]
        else:
            ylims = [(-0.16, 0.16), (-0.06, 0.07)]
        for ax, ylim in zip(panel, ylims):
            ax.set_xlim([0, 7])
            ax.set_ylim(ylim)
            ax.xaxis.set_ticklabels('')
            ax.grid(ls=':')
    
        # Add legends
        l = panel[0].legend(loc=4, ncol=len(group), **legend_props)
        if 'MIX' in group:
            panel[0].add_artist(l)
            handles = []
            for meshName, ls in zip(['HR', 'LR'], ['-', ':']):
                h, = panel[0].plot(-100, -100, 'k', ls=ls, label=meshName)
                handles.append(h)
            panel[0].legend(handles=handles, loc=1, ncol=2, frameon=False, **legend_props)
            panel[1].plot(-100, -100, 'k-', label='HR$-$LR')
            panel[1].legend(loc=1, frameon=False, **legend_props)
    
    # Add June 15th indicator lines
    for ax in axs:
        for x in np.arange(0.455, 5):
            ax.axvline(x, color='lime', ls='--', lw=1, zorder=10)
    
    # Add colorbar
    cax = fig.add_axes([0.2, 0.03, 0.6, 0.012])
    fig.colorbar(
        c, cax=cax, label='Salinity Difference (HR$-$LR)',
        orientation='horizontal',
    )

    return fig
