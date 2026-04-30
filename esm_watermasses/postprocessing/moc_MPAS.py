from itertools import pairwise
import numpy as np

from esm_watermasses.postprocessing.binning import get_bins_edges


def calc_MOC_density(data, coords):
    """
    Calculate AMOC in density coordinates

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables
        on the edges defined by ctgy

    coords : xarray.Dataset
        Dataset of coordinate variables

    Returns
    -------
    ds : dict of xarray.Dataset
        Dictionary of Datasets containing 2D, binned, and transect
        postprocessing fields
    """

    # Get bins
    sigmaBins, binEdges = get_bins_edges(22, 29, 0.1)
    latMOC = np.arange(-35, 84)

    # Get coords
    names = ['latCell', 'cellsOnEdge', 'edgesOnCell', 'edgeSigns']
    latCell, cellsOnEdge, edgesOnCell, edgeSigns = [coords[name].values for name in names]
    regionMask = coords.regionCellMasks.sel(regionNames='Atlantic Ocean').values

    # Variable names
    varNames = ['velocityNormalResolved', 'layerThickness', 'density', 'temperature', 'salinity']

    # Get southern transect
    idx = np.where(coords.transectNames == 'SAMBA')[0][0]
    v, h, sigma0, T, S = [data['transect'][name][0] for name in varNames]
    transport = v * h * coords.dvTransect[idx].values[:, None]
    sigma0 = sigma0 - 1000
    sigma0[np.isnan(sigma0)] = 0
    transport[np.isnan(transport)] = 0
    amocSouth, _ = np.histogram(sigma0, bins=binEdges, weights=transport)

    # Get interior
    v = data['edge'][varNames[0]]
    h, sigma0, T, S = [data['cell'][name] for name in varNames[1:]]
    h = (h[:, cellsOnEdge[:, 0]] + h[:, cellsOnEdge[:, 1]]) / 2
    transport = v * h * coords.dvEdge.values
    sigma0 = (sigma0[:, cellsOnEdge[:, 0]] + sigma0[:, cellsOnEdge[:, 1]]) / 2
    sigma0 = sigma0 - 1000
    sigma0[np.isnan(sigma0)] = 0
    transport[np.isnan(transport)] = 0

    # Loop through latitude bins
    amocInterior = []
    for lat0, lat1 in pairwise(latMOC):
        cells = (latCell >= lat0) & (latCell < lat1) & regionMask
        edges, signs = edgesOnCell[cells, :].ravel(), edgeSigns[cells, :].ravel()
        idx = edges >= 0
        edges, signs = edges[idx], signs[idx]
        binned, _ = np.histogram(
            sigma0[:, edges].ravel(),
            bins=binEdges,
            weights=(transport[:, edges] * signs).ravel(),
        )
        amocInterior.append(binned)

    # Calculate full AMOC
    amocTotal = -amocSouth[None, :] + np.cumsum(amocInterior, axis=0)
    amoc = np.cumsum(amocTotal[:, ::-1], axis=1)[:, ::-1] * 1e-6

    return amoc
