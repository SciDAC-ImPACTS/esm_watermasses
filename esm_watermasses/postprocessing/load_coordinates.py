import numpy as np
import xarray as xr

from esm_watermasses.config.loader import load_config
from esm_watermasses.postprocessing import transects_MPAS, transects_POP
from esm_watermasses.postprocessing.utilities import build_results_filename


def load_coords(params):
    """
    Load model coordinate variables and build transect coordinates.

    Parameters
    ----------
    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    coords : xarray.Dataset
        Dataset of coordinate variables
    """

    # Define run variables
    run_vars = params['run']

    # Load coordinate variables
    coords = _load_coords_from_file(params)

    # Load regionCellMasks
    if 'masking' in params:
        coords['regionCellMasks'] = _load_mask_from_file(params['masking'])

    # Trim to bbox
    if run_vars['model_name'] == 'MPAS' and 'bbox' in run_vars:
        coords = _trim_to_bbox(coords, run_vars['bbox'])

    # Build transect masks
    if 'masking' in params:
        coords = _build_transect_masks_from_regions(coords, params)

    # Convert regionCellMasks to bool and merge coords and transects
    coords['regionCellMasks'] = coords.regionCellMasks.astype(bool)

    # Build remaining coords
    coords = _build_remaining_coords(coords)

    # Global attributes
    coords.attrs['model_name'] = run_vars['model_name']
    coords.attrs['short_name'] = run_vars['short_name']
    coords.attrs['mesh_name'] = run_vars['mesh_name']

    return coords


def _load_coords_from_file(params):
    """
    Load coordinate variables from file.

    Parameters
    ----------
    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    coords : xarray.Dataset
        Dataset of coordinate variables
    """

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')
    definitions = definitions['coordinates']

    # Load mesh dataset and initialize coords dict
    run_vars = params['run']
    datasets = {'mesh': xr.open_dataset(run_vars['mesh_file'], decode_timedelta=False)}
    coords = {}

    # Iterate through coordinate names
    for name in params['coordinates']:

        # Determine coordinate source file, and load if not already loaded
        defn = definitions[name]
        component = defn['type'] if 'type' in defn else 'mesh'
        if component not in datasets:
            filename = build_results_filename('0001-01', run_vars, component=component)
            datasets[component] = xr.open_dataset(filename, decode_timedelta=False)

        # Load and postprocess coordinate array
        defn = defn[run_vars['model_name']]
        coord = datasets[component][defn['name']].values
        if 'conversion' in defn:
            conversion = defn['conversion']
            if conversion == 'deg':
                coord = np.rad2deg(coord)
            else:
                coord = coord * conversion
        if 'lon' in name:
            coord = np.where(coord > 180, coord - 360, coord)
        if 'On' in name or name == 'maxLevelCell':
            coord = coord - 1
        coords[name] = (defn['dims'], coord)

    # Convert to xarray Dataset and add attributes
    coords = xr.Dataset(coords)
    for name in params['coordinates']:
        coords[name].attrs['units'] = definitions[name]['units']

    return coords


def _build_remaining_coords(coords):
    """
    """

    # Build nCells on subdomain
    nCells = np.arange(coords.sizes['nCells'])[:, None]

    # Build midpoint depths
    depths = coords.refBottomDepth.values
    depths = 0.5 * (np.insert(depths[:-1], 0, 0) + depths)
    coords['refMidDepth'] = ('nVertLevels', depths)

    # Build landmask
    coords['landMask'] = (coords.nVertLevels <= coords.maxLevelCell).T

    # Replace nonsense edge IDs with -1 in `edgesOnCell` (problem for HR meshfile)
    valid = np.any(coords.cellsOnEdge[coords.edgesOnCell] == nCells[:, None], axis=2)
    coords['edgesOnCell'] = coords.edgesOnCell.where(valid, -1)

    # Get edge sign on cell
    isNegative = coords.cellsOnEdge[coords.edgesOnCell, 0] == nCells
    coords['edgeSigns'] = xr.where(isNegative, -1, 1)

    return coords


def _load_mask_from_file(params):
    """
    Load region cell mask from file.

    Parameters
    ----------
    params : dict
        Dictionary of masking parameters

    Returns
    -------
    masks : xarray.DataArray
        DataArray containing regionCellMasks
    """

    # Load regionCellMasks from file
    ds = xr.open_dataset(params['mask_file'])
    masks = ds.regionCellMasks
    if 'regionNames' not in masks.dims:
        masks.coords['regionNames'] = ds.regionNames.astype(str)
        masks = masks.swap_dims({'nRegions': 'regionNames'})
    if 'regions' in params:
        masks = masks.sel(regionNames=params['regions'])

    return masks


def _build_transect_masks_from_regions(coords, params):
    """
    Build transect masks from regions

    Parameters
    ----------
    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    coords : xarray.Dataset
        Dataset of coordinate variables (including transect coords)
    """

    # Get transects
    model = params['run']['model_name']
    mask_vars = params['masking']
    filename, transectNames = None, None
    if 'region_transects_file' in mask_vars:
        filename = mask_vars['region_transects_file']
        if 'transects' in mask_vars:
            transectNames = mask_vars['transects']
    if model == 'MPAS':
        coords = transects_MPAS.get_transect_masks_from_regions(
            coords, regionTransectFile=filename, transectNames=transectNames,
        )
    elif model == 'POP':
        coords = transects_POP.get_transect_masks_from_regions(
            coords, regionTransectFile=filename, transectNames=transectNames,
        )
    else:
        raise ValueError(f'Invalid model identifier: {model}')

    return coords


def _trim_to_bbox(coords, bbox, buffer=1):
    """
    Trim nCells and nEdges to bounding box. MPAS only.

    Parameters
    ----------
    coords : xarray.Dataset
        Dataset of coordinate variables

    bbox : list or tuple
        Bounding box [lon_min, lon_max, lat_min, lat_max]

    buffer : float
        Buffer size for nCells mask around nEdges mask [deg]

    Returns
    -------
    coords : xarray.Dataset
        Dataset of coordinate variables, trimmed to bbox
    """

    # Loop over Cell and Edge (use buffer to ensure outside cells are kept)
    for key, buf in zip(['Cell', 'Edge'], [buffer, 0]):

        # Get subdomain from bbox
        lons, lats = [coords[f'{var}{key}'] for var in ('lon', 'lat')]
        subdomain, = np.where(
            (lons > bbox[0] - buf) & (lons < bbox[1] + buf) &
            (lats > bbox[2] - buf) & (lats < bbox[3] + buf)
        )

        # Discard land edges
        if key == 'Edge':
            subdomain = subdomain[np.all(coords.cellsOnEdge[subdomain, :] > 0, axis=1)]

        # Downselect to subdomain
        coords = coords.isel(**{f'n{key}s': subdomain})

    # Get vertices subdomain from edges
    coords = coords.isel(nVertices=np.unique(coords.verticesOnEdge))

    # Convert 'On' arrays to subdomain
    for varName in coords:
        if 'On' in varName:
            dimName = f"n{varName.split('On')[0].capitalize()}"
            lookup = {val: i for i, val in enumerate(coords[dimName].values)}
            var_subdomain = [[lookup.get(val, -1) for val in row] for row in coords[varName].values]
            coords[varName] = (coords[varName].dims, np.array(var_subdomain))

    return coords
