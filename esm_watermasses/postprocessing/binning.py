import numpy as np

from esm_watermasses.postprocessing.process_velocities import calc_transport


def get_bins_edges(start, stop, step):
    """
    Get bins and edges

    Parameters
    ----------
    start : float
        Minimum bound value

    stop : float
        Maximum bound value

    step : float
        Step size

    Returns
    -------
    bins : numpy.ndarray
        Array of bin centers (length N)

    edges : numpy.ndarray
        Array of bin edges (length N+1)
    """

    # Get bins and edges
    bins = np.arange((stop - start) / step + 2) * step + start
    edges = bins - step / 2

    return bins[:-1], edges


def bin_by_region(data, coords, params):
    """
    Bin edge transport and cell volume by region

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of binning parameters (see package examples)

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables, including
        binned quantities
    """

    # Calculate volume and normal boundary transport
    areaCell = coords.areaCell.values
    volume = data['cell']['layerThickness'] * areaCell[None, :] * 1e-9
    transports = calc_transport(data['region'], coords, 'region')
    for varName, array in data['wmt'].items():
        data['wmt'][varName] = array * areaCell

    # Get regionMasks and move region index to 0
    regionMasks = np.moveaxis(coords.regionCellMasks.values, -1, 0)

    # Bin by T,S,rho and TS
    data['binned'] = {}
    data = _bin_by_region_1D(data, volume, transports, regionMasks, params)
    data = _bin_by_region_TS(data, volume, transports, regionMasks, params)

    return data


def _apply_bins(varName, data, bins, arrays, weights):
    """
    Apply binning using np.histogram

    Parameters
    ----------
    varName : str
        Variable name to use in the `data` dict

    data : dict
        Dictionary for storing the lists of binned variables by region

    bins : np.ndarray or list of np.ndarray
        Array(s) of bin edges

    arrays : np.ndarray or list of np.ndarray
        Field(s) over which binning will be applied (e.g., density)

    weights : np.ndarray
        Quantity being binned via histogram weighting (e.g., volume)

    Returns
    -------
    data : dict
        Updated dictionary for storing the lists of binned variables by region
    """

    # Apply binning using np.histogram
    if isinstance(arrays, list):
        h, _, _ = np.histogram2d(*arrays, bins=bins, weights=weights)
    else:
        h, _ = np.histogram(arrays, bins=bins, weights=weights)
    if varName not in data:
        data[varName] = []
    data[varName].append(h)

    return data


def _bin_by_region_1D(data, volume, transports, regionMasks, params):
    """
    Bin edge transport and cell volume by temperature, salinity, and density (1D)

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    volume : numpy.ndarray
        Total volume of each cell

    transports : numpy.ndarray
        Total transports on region edges

    regionMasks : numpy.ndarray
        Region cell masks array

    params : dict
        Dictionary of binning parameters (see package examples)

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables, including
        binned quantities
    """

    # Iterate through bin dims
    for dimName in params:

        # Get arrays and edges
        normalize = 1000 if dimName == 'density' else 0
        arraysEdge = data['region'][dimName] - normalize
        arrayCell = data['cell'][dimName] - normalize
        start, stop, binsize = params[dimName]
        bins = get_bins_edges(start, stop, binsize)[1]

        # Bin by region
        binned = {}
        iterables = zip(arraysEdge, transports, regionMasks)
        for arrayEdge, transport, regionMask in iterables:

            # Boundary transport
            array = arrayEdge.ravel()
            binned = _apply_bins(
                f'binnedTransport{dimName.capitalize()}', binned, bins,
                array, transport.ravel(),
            )

            # Volume
            array = arrayCell[:, regionMask].ravel()
            binned = _apply_bins(
                f'binnedVolume{dimName.capitalize()}', binned, bins,
                array, volume[:, regionMask].ravel(),
            )

            # Surface WMT
            array = arrayCell[0, regionMask]
            if dimName == 'density':
                for ctgy in ['Total', 'Heat', 'Salt']:
                    binned = _apply_bins(
                        f'{dimName}{ctgy}Transformation', binned, bins,
                        array, data['wmt'][f'{dimName}{ctgy}Flux'][regionMask],
                    )
            else:
                binned = _apply_bins(
                    f'{dimName}Transformation', binned, bins,
                    array, data['wmt'][f'{dimName}Flux'][regionMask],
                )

        # Aggregate binned arrays (and scale transformation by 1e-6 / binsize)
        for varName, values in binned.items():
            if 'Transformation' in varName:
                scale = 1e-6 / binsize 
            else:
                scale = 1
            data['binned'][varName] = np.array(values) * scale

    return data


def _bin_by_region_TS(data, volume, transports, regionMasks, params):
    """
    Bin edge transport and cell volume by temperature-salinity (2D)

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    volume : numpy.ndarray
        Total volume of each cell

    transports : numpy.ndarray
        Total transports on region edges

    regionMasks : numpy.ndarray
        Region cell masks array

    params : dict
        Dictionary of binning parameters (see package examples)

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables, including
        binned quantities
    """

    # Get arrays and edges
    bins, arraysEdge, arraysCell = [], [], []
    for dimName in ['temperature', 'salinity']:
        arraysEdge.append(data['region'][dimName])
        arraysCell.append(data['cell'][dimName])
        bins.append(get_bins_edges(*params[dimName])[1])

    # Bin by region
    binned = {}
    iterables = zip(*arraysEdge, transports, regionMasks)
    for arr1, arr2, transport, regionMask in iterables:

        # Boundary transport
        arrays = [arr.ravel() for arr in (arr1, arr2)]
        binned = _apply_bins(
            'binnedTransportTS', binned, bins,
            arrays, transport.ravel(),
        )

        # Volume
        arrays = [arr[:, regionMask].ravel() for arr in arraysCell]
        binned = _apply_bins(
            'binnedVolumeTS', binned, bins,
            arrays, volume[:, regionMask].ravel(),
        )

        # Temperature and salinity
        arrays = [arr[0, regionMask] for arr in arraysCell]
        for dimName in ['temperature', 'salinity']:
            binned = _apply_bins(
                f'{dimName}TransformationTS', binned, bins,
                arrays, data['wmt'][f'{dimName}Flux'][regionMask],
            )

    # Aggregate binned arrays
    for varName, values in binned.items():
        if 'Transformation' in varName:
            binsize = params[varName.split('Transformation')[0]][2]
            scale = 1e-6 / binsize
        else:
            scale = 1
        data['binned'][varName] = np.array(values) * scale

    return data
