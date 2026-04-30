import numpy as np
from scipy.interpolate import interp1d


def calc_ML_budget_terms(data, coords):
    """
    Calculate mixed layer budget terms for all regions in `coords`.

    Parameters
    ----------
    data : dict or xarray.Dataset
        Dictionary or xarray Dataset of required simulation variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    Returns
    -------
    data : dict or xarray.Dataset
        Dictionary or xarray Dataset updated to contain budget terms
    """

    # Tracer naming conventions
    tracers = {'temperature': {'key': 'temp'}, 'salinity': {'key': 'sal'}}
    data['budget'] = {}

    # Load coordinate variables into memory
    landMaskCell = coords.landMask.values.T
    maxLevelCell = coords.maxLevelCell.values
    areaCell = coords.areaCell.values

    # Get cell depth-averaging variables
    H_Masked, H_Total, midDepthCell = _mask_layerThickness_to_boundary(
        data['cell']['layerThickness'], data['cell']['mixedLayerDepth']
    )

    # Calculate cell variable depth-averages over mixed layer
    for tracer, attr in tracers.items():
        names = [f"{attr['key']}{ctgy}Tend" for ctgy in ('Adv', 'Mix', 'Surf')]
        for varName in [tracer] + names:
            array = data['cell'][varName]
            data['cell'][f'{varName}ML'] = np.nansum(array * H_Masked, axis=0) / H_Total

    # Get entrainment velocity
    dt = np.diff(data['HF']['time']).mean().total_seconds()
    velEnt = -np.diff(data['HF']['mixedLayerDepth'], axis=0).mean(axis=0) / dt

    # Loop through region boundary variables
    varNames = [
        'layerThickness', 'mixedLayerDepth',
        'tempHorzAdvFlux', 'salHorzAdvFlux',
    ]
    iterables = [coords[name].values for name in ('regionNames', 'dvRegion')]
    iterables.extend([data['region'][name] for name in varNames])
    for variables in zip(*iterables):

        # Unpack variables
        regionName, idx = variables[0], np.isfinite(variables[1])
        variables = [array[idx].T for array in variables[1:]]
        dvEdge, H, MLD, tempEdgeflux, salEdgeflux = variables
        tracers['temperature']['flux'] = tempEdgeflux
        tracers['salinity']['flux'] = salEdgeflux

        # Get depth-averaging variables along region edge
        H_masked, H_total, _ = _mask_layerThickness_to_boundary(H, MLD)

        # Now get region mask and apply to variables
        regionMask = coords.regionCellMasks.sel(regionNames=regionName).values
        w_r = velEnt[regionMask]
        MLD = data['cell']['mixedLayerDepth'][regionMask]
        midDepth = midDepthCell[:, regionMask]
        landMask = landMaskCell[:, regionMask]
        maxLevel = maxLevelCell[regionMask]
        areaRegion = areaCell[regionMask]
        areaTotal = (areaRegion[None, :] * landMask).sum(axis=1)

        # Loop through tracers (i.e., temperature, salinity)
        for tracer, attrs in tracers.items():

            # Init temporary budget dict and unpack attrs
            budget = {}
            key, edgeFlux = attrs['key'], attrs['flux']

            # Get tracer, mixed layer tracer, and entrainment term
            budget[tracer] = data['cell'][tracer][:, regionMask]
            budget[f'{tracer}ML'] = data['cell'][f'{tracer}ML'][regionMask]
            array = _interpolate_to_depth(budget[tracer], midDepth, MLD, maxLevel)
            budget[f'{key}EntTend'] = (budget[f'{tracer}ML'] - array) / MLD * w_r
            budget[tracer] = budget[tracer].T

            # Calculate depth-average edge flux over mixed layer
            budget[f'{key}HorzAdvFlux'] = np.nansum(edgeFlux * H_masked, axis=0) / H_total

            # Get mixed layer advective tendency, and combine mixing and
            # surface tendencies (both are turbulent)
            budget[f'{key}AdvTend'] = data['cell'][f'{key}AdvTendML'][regionMask]
            array = 0
            for ctgy in ['Mix', 'Surf']:
                array = array + data['cell'][f'{key}{ctgy}TendML'][regionMask]
            budget[f'{key}MixTend'] = array

            # Get surface tendency from WMT surface tracer fluxes
            budget[f'{key}SurfTend'] = data['wmt'][f'{tracer}Flux'][regionMask] / MLD

            # Loop through budget terms for the present tracer
            for varName, array in budget.items():

                # Area-average array
                if array.ndim > 1:
                    total, weights = areaTotal, areaRegion[:, None]
                else:
                    total = areaTotal[0]
                    if varName == f'{key}HorzAdvFlux':
                        weights = dvEdge
                    else:
                        weights = areaRegion
                avg = np.nansum(array * weights, axis=0) / total

                # If tendency, convert from s-1 to d-1
                if varName.removesuffix('ML') != tracer:
                    avg = avg * 86400

                # Append to list in data
                if varName not in data['budget']:
                    data['budget'][varName] = []
                data['budget'][varName].append(avg)

    # Concatenate over regions
    for varName, values in data['budget'].items():
        data['budget'][varName] = np.array(values)

    return data


def _mask_layerThickness_to_boundary(layerThickness, boundaryDepth):
    """
    Mask layerThickness to a desired boundary depth.

    Thickness values are scaled to the fraction of the layer near the
    boundary depth, and zero below. Boundary depth can be a scalar (uniform)
    value, or an array (e.g., mixed layer depth). This function works for
    cell, edge and vertex quantities, as long as layerThickness and
    boundaryDepth are co-located.

    Parameters
    ----------
    layerThickness : numpy.ndarray
        Layer thickness array (dimensions must be [depth, space])

    boundaryDepth : int, float, or numpy.ndarray
        Boundary depth. May be scalar (uniform) or array (e.g., MLD) quantity

    Returns
    -------
    thicknessMasked : numpy.ndarray
        Masked layer thickness array

    thicknessTotal : numpy.ndarray
        Depth-integrated masked layer thickness (i.e., boundary layer depth)
        This quantity is equal to boundaryDepth in principle, but if they
        differ, this quantity is provided for better accuracy when depth-
        integrating arrays over the boundary layer.

    midDepth : numpy.ndarray
        Midpoint depth array, needed for vertical interpolation
    """

    # Get depths
    n = layerThickness.shape[1]
    bottomDepth = np.cumsum(layerThickness, axis=0)
    topDepth = np.vstack([np.zeros((1, n)), bottomDepth[:-1]])
    midDepth = (topDepth + bottomDepth) / 2

    # Build mask
    if np.isscalar(boundaryDepth):
        depth = boundaryDepth
    else:
        depth = boundaryDepth[None, :]
    mask = np.clip((depth - topDepth) / layerThickness, 0, 1)
    thicknessMasked = layerThickness * mask
    thicknessTotal = np.nansum(thicknessMasked, axis=0)

    return thicknessMasked, thicknessTotal, midDepth


def _interpolate_to_depth(array, depths, depth_interp, maxLevel):
    """Interpolate a 3D field to a depth.

    Parameters
    ----------
    array : numpy.ndarray
        Array to interpolate (dimensions must be [depth, space])

    depths : numpy.ndarray
        Corresponding midpoint depths of array

    depth_interp : int, float, or numpy.ndarray
        Interpolation depth (e.g., mixed layer depth)

    maxLevel : numpy.ndarray
        Maximum vertical indices containing water cells

    Returns
    -------
    array_interp : numpy.ndarray
        Depth-interpolated array
    """

    # Expand depth_interp if scalar
    if np.isscalar(depth_interp):
        depth_interp = np.full(len(array), depth_interp)

    # Interpolate to depth
    array_interp = []
    for arr, z, zi, kmax in zip(array.T, depths.T, depth_interp, maxLevel):
        valid = np.isfinite(z)
        try:
            interpolated = interp1d(z[valid], arr[valid])(zi)
        except ValueError:
            interpolated = arr[kmax]
        array_interp.append(interpolated)
    array_interp = np.array(array_interp)

    return array_interp
