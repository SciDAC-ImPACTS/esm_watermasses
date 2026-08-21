from datetime import timedelta
import numpy as np
import xarray as xr

from esm_watermasses.config.loader import load_config
from esm_watermasses.postprocessing import transects_MPAS, transects_POP
from esm_watermasses.postprocessing.utilities import build_results_filename, xrtime_to_cftime


def load_variables(datecode, params, coords, prefix='timeMonthly_avg_'):
    """
    Load variables from results file for a given datecode.

    Parameters
    ----------
    datecode : str
        Date code string (yyyy-mm)

    params : dict
        Dictionary of analysis parameters (see package examples)

    coords : xarray.Dataset
        Dataset of coordinate variables

    prefix : str
        Variable name prefix in results file

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables updated with timestamps
    """

    # Transect functions
    get_edge_fields = {
        'MPAS': transects_MPAS.get_edge_fields,
        'POP': transects_POP.get_edge_fields,
    }

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')['variables']
    run_vars = params['run']
    model = run_vars['model_name']
    if 'masking' in params:
        transectTypes = ['region']
        if 'region_transects_file' in params['masking']:
            transectTypes.append('transect')

    # Load monthly ocean file by default, and get time
    filename = build_results_filename(datecode, run_vars)
    datasets = {'ocean': xr.open_dataset(filename, decode_timedelta=False)}
    bounds = []
    for name in ('start', 'end'):
        dt = datasets['ocean'][f'xtime_{name}Monthly'].values[0]
        bounds.append(xrtime_to_cftime(dt))
    coords['time'] = bounds[0] + timedelta(days=int((bounds[1] - bounds[0]).days / 2))

    # Initialize data dict
    data = _init_data(params)

    # Load high-frequency variables (MPAS cell variables only)
    if 'variables_HF' in params:
        data['HF'], coords = _load_HF_variables(datecode, params, coords)

    # Loop through variable names
    for varName in params['variables']:

        # Determine variable source file, and load if not already loaded
        defn = definitions[varName]
        component = defn['type'] if 'type' in defn else 'ocean'
        if component not in datasets:
            filename = build_results_filename(datecode, run_vars, component=component)
            datasets[component] = xr.open_dataset(filename, decode_timedelta=False)

        # Check that variable exists in results file
        varNameFull = prefix + defn[model]['name']
        if varNameFull not in datasets[component]:
            raise KeyError(f'Variable {varNameFull} not found in results component file {component}')

        # Load variable as Numpy array
        array = datasets[component][varNameFull][0, ...]
        dims, array = array.dims, array.values

        # Get AMOC and bypass remaining (hardcoded for Atlantic and refBottomDepth)
        if 'moc' in varName:
            if model == 'MPAS':
                array = array[0, ...].T
            elif model == 'POP':
                array = array[1, :, 1:, :].sum(axis=0).T
            data['transect'][varName] = array

        # Else go through variable processing
        else:

            # Subdomains, masks and conversions
            for dim in ['nCells', 'nEdges']:
                if dim in dims:
                    array = array[coords[dim].values, ...]
                    if dim == 'nCells' and 'nVertLevels' in dims:
                        array[~coords.landMask] = np.nan
            if 'conversion' in defn[model]:
                array = array * defn[model]['conversion']

            # Get edge fields and save normalVelocity for density AMOC calc
            if 'masking' in params:
                mask_vars = params['masking']
                if 'transectVars' in mask_vars and varName in mask_vars['transectVars']:
                    if 'velocity' in varName or 'HorzAdvFlux' in varName:
                        velocity = True
                    else:
                        velocity = False
                    for transectType in transectTypes:
                        data[transectType][varName] = get_edge_fields[model](
                            transectType, array, coords, velocity=velocity,
                        )
                if (mask_vars['calc_amoc'] and 'Normal' in varName
                    and 'transect' in transectTypes):
                    data['edge'][varName] = array.T

            # Store cell quantities
            if 'nEdges' not in dims:

                # Transpose if MPAS
                if 'nCells' in dims and 'nVertLevels' in dims:
                    array = array.T

                # Store as variable or aggregate
                if 'ctgy' in defn:
                    ctgy = defn['ctgy']
                    if ctgy not in data['cell']:
                        data['cell'][ctgy] = 0
                    data['cell'][ctgy] = data['cell'][ctgy] + array
                else:
                    data['cell'][varName] = array

    return data, coords


def _load_HF_variables(datecode, params, coords):
    """
    Load high-frequency variables from results file for a given datecode.
    MPAS-only, cell variables only.

    Parameters
    ----------
    datecode : str
        Date code string (yyyy-mm)

    params : dict
        Dictionary of analysis parameters (see package examples)

    coords : xarray.Dataset
        Dataset of coordinate variables

    Returns
    -------
    data : dict
        Dictionary of high-frequency results

    coords : xarray.Dataset
        Dataset of coordinate variables updated with snapshot times
    """

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')['variables']
    run_vars = params['run']
    model = run_vars['model_name']

    # Load high-frequency results file
    filename = build_results_filename(datecode, run_vars, ftype='highfreq')
    ds = xr.open_dataset(filename, decode_timedelta=False)

    # Get snapshot times
    data = {'time': np.array([xrtime_to_cftime(dt) for dt in ds.xtime.values])}

    # Load variables on subdomain
    for varName in params['variables_HF']:
        varNameFull = definitions[varName][model]['name']
        array = ds[varNameFull]
        dims = array.dims
        array = array.values[:, coords.nCells.values, ...]
        if 'nVertLevels' in dims:
            array[:, ~coords.landMask] = np.nan
            array = array.transpose(0, 2, 1)
        data[varName] = array

    return data, coords


def _init_data(params):
    """
    Initialize data dictionary

    Parameters
    ----------
    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    data : dict
        Initialized dictionary for storing postprocessed results variables
    """

    # Initialize data dictionary
    data = {'cell': {}}
    if 'masking' in params:
        if params['masking']['calc_amoc']:
            data['edge'] = {}
        data['region'] = {}
        if 'region_transects_file' in params['masking']:
            data['transect'] = {}
    if any('moc' in var for var in params['variables']):
        data['transect'] = {}

    return data
