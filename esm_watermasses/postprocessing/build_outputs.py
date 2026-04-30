from datetime import datetime

import numpy as np
import xarray as xr

from esm_watermasses.postprocessing.binning import get_bins_edges
from esm_watermasses.config.loader import load_config


def build_output_cell(data, coords, params, ftype='monthly'):
    """
    Build 2D and 3D outputs

    Parameters
    ----------
    data : dict
        Dictionary of 2D postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    ftype : str
        Results file type (monthly or highfreq, MPAS only)

    Returns
    -------
    ds : xarray.Dataset
        Dataset of 2D postprocessed results variables
    """

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')['variables']
    model = params['run']['model_name']

    # Model-specific space dimensions
    if model == 'MPAS':
        space_dims, ndim = ['nCells'], 2
    elif model == 'POP':
        space_dims, ndim = ['nlat', 'nlon'], 3

    # Build coordinates dict
    if ftype == 'highfreq':
        coordinates = {'time': data.pop('time')}
    else:
        coordinates = {'time': [coords.time.values.item()]}

    # Init variables dict from coordinate variables
    # (space_dims will auto-populate as coordinates)
    names = ['lonCell', 'latCell', 'areaCell']
    variables = {name: coords[name] for name in names}

    # Add data arrays to variables dict
    for varName, values in data.items():
        if ftype == 'monthly':
            values = values[None, ...]
        if values.ndim > ndim:
            if 'depth' not in coordinates:
                coordinates['depth'] = coords.refMidDepth.values
            dims = ['time', 'depth'] + space_dims
        else:
            dims = ['time'] + space_dims
        attrs = _get_variable_attrs(varName, params['variables'], definitions)
        variables[varName] = (dims, values, attrs)

    # Build dataset
    ds = xr.Dataset(variables, coordinates)
    ds = _add_global_attrs_encoding(ds, params['run'])

    return ds


def build_output_binned(data, coords, params):
    """
    Build binned output

    Parameters
    ----------
    data : dict
        Dictionary of binned postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    ds : xarray.Dataset
        Dataset of binned postprocessed results variables
    """

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')['variables']

    # Build coordinates dict
    coordinates = {
        'time': [coords.time.values.item()],
        'regionNames': coords.regionNames,
    }
    for name, args in params['binning'].items():
        if any(name in key.lower() for key in data):
            coordinates[f'{name}Bins'], _ = get_bins_edges(*args)

    # Build variables dict
    variables = {}
    for varName, values in data.items():
        if 'Transformation' in varName or 'Transport' in varName:
            units = 'Sv'
        elif 'Volume' in varName:
            units = 'km3'
        else:
            msg = (
                f'Variable name {varName} does not include Transformation, '
                'Transport or Volume.'
            )
            raise NameError(msg)
        dims = _get_dims_binned(varName, params['binning'])
        attrs = {'units': units}
        variables[varName] = (dims, values[None, ...], attrs)

    # Build dataset
    ds = xr.Dataset(variables, coordinates)
    ds = _add_global_attrs_encoding(ds, params['run'])

    return ds


def build_output_budget(data, coords, params):
    """
    Build budget variable outputs.

    Parameters
    ----------
    data : dict
        Dictionary of binned postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    ds : xarray.Dataset
        Dataset of binned postprocessed results variables
    """

    # Build coordinates dict
    coordinates = {
        'time': [coords.time.values.item()],
        'regionNames': coords.regionNames,
        'depth': coords.refMidDepth.values,
    }

    # Build variables dict
    variables = {}
    for varName, values in data.items():
        if values.ndim > 1:
            dims = ['time', 'regionNames', 'depth']
        else:
            dims = ['time', 'regionNames']
        if 'temperature' in varName:
            units = 'degC'
        elif 'salinity' in varName:
            units = 'unitless'
        elif 'temp' in varName:
            units = 'degC/d'
        elif 'sal' in varName:
            units = '1/d'
        else:
            msg = (
                f'Unknown budget variable name {varName}.'
            )
            raise NameError(msg)
        attrs = {'units': units}
        variables[varName] = (dims, values[None, ...], attrs)

    # Build dataset
    ds = xr.Dataset(variables, coordinates)
    ds = _add_global_attrs_encoding(ds, params['run'])

    return ds


def build_output_transect(data, coords, params):
    """
    Build transect output

    Parameters
    ----------
    datestamp : datetime.datetime
        Datetime corresponding to the beginning of the monthly average

    data : dict
        Dictionary of postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    ds : xarray.Dataset
        Dataset of transect postprocessed results variables
    """

    # Load YAML variable definitions
    definitions = load_config('variable_metadata')['variables']

    # Model name
    model = params['run']['model_name']

    # Initialize coordinates and variables dicts
    coordinates = {
        'time': [coords.time.values.item()],
        'depth': coords.refMidDepth.values,
    }
    variables = {}

    # Get variable names
    transectNames = [name for name in data if 'moc' not in name]
    mocNames = [name for name in data if 'moc' in name]

    # Build transect variables
    if transectNames:

        # Add transectNames to coordinates
        coordinates['transectNames'] = coords.transectNames

        # Get relevant coordinate variables
        names = ['lon', 'lat', 'dv', 'dist', 'sign']
        if model == 'MPAS':
            names.append('edge')
        elif model == 'POP':
            names.extend(['j', 'i'])
        for name in names:
            key = f'{name}Transect'
            variables[key] = coords[key]

        # Get transect quanities from data
        for varName in transectNames:
            if data[varName].ndim > 2:
                dims = ['time', 'transectNames', 'nTransectEdges', 'depth']
            else:
                dims = ['time', 'transectNames', 'nTransectEdges']
            attrs = {'units': definitions[varName]['units']}
            variables[varName] = (dims, data[varName][None, ...], attrs)

    # Build meridional variables
    if mocNames:
        for varName in mocNames:
            if varName == 'mocDensity':  # Lats and sigmas are HARDCODED
                coordinates['densityBins'], _ = get_bins_edges(22, 29, 0.1)
                coordinates['latMOCdensity'] = np.arange(-34.5, 83)
                dims = ['time', 'latMOCdensity', 'densityBins']
            else:
                coordinates['latMOC'] = coords.latMOC.values
                dims = ['time', 'latMOC', 'depth']
            attrs = {'units': definitions[varName]['units']}
            variables[varName] = (dims, data[varName][None, ...], attrs)

    # Build dataset
    ds = xr.Dataset(variables, coordinates)
    ds = _add_global_attrs_encoding(ds, params['run'])

    return ds


def _get_dims_binned(varName, params):
    """
    Get dimensions for binned variable

    Parameters
    ----------
    varName : str
        Binned variable name

    params : dict
        Dictionary of binnning parameters (see package examples)

    Returns
    -------
    dims : list
        List of dim names
    """

    # Get dimensions
    if 'TS' in varName:
        dims = ['time', 'regionNames', 'temperatureBins', 'salinityBins']
    else:
        for name in params:
            if name in varName.lower():
                dims = ['time', 'regionNames', f'{name}Bins']
                break
        else:
            msg = f'Variable name {varName} does not conform to bin naming conventions.'
            raise NameError(msg)

    return dims


def _add_global_attrs_encoding(ds, params):
    """
    Add global attributes and encoding parameters to dataset

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset of postprocessed results variables

    params : dict
        Dictionary of analysis parameters (see package examples)

    Returns
    -------
    ds : xarray.Dataset
        Dataset of postprocessed results variables, with global attributes added
    """

    # Global attributes
    for key in ['model_name', 'short_name', 'long_name', 'mesh_name']:
        ds.attrs[key] = params[key]
    if 'bbox' in params:
        ds.attrs['bbox'] = repr(params['bbox'])
    ds.attrs['date_created'] = datetime.now().strftime('%Y-%m-%d_%H:%M:%S')

    # Encoding
    for varName in list(ds.coords) + list(ds):
        dtype = str(ds[varName].dtype)
        if varName == 'time':
            encoding = {
                'dtype': 'int32',
                'units': "days since 0001-01-01 00:00:00",
                'calendar': 'noleap',
            }
        elif varName == 'signTransect':
            encoding = {'dtype': 'int8', '_FillValue': -128}
        elif varName == 'edgeTransect' or 'int' in dtype:
            encoding = {'dtype': 'int32', '_FillValue': -1}
        elif 'float' in dtype:
            encoding = {'dtype': 'float32', '_FillValue': -1e20}
        else:
            continue
        ds[varName].encoding = encoding | {'zlib': False}

    return ds


def _get_variable_attrs(varName, varNames, definitions):
    """
    Get variable attributes

    Parameters
    ----------
    varName : str
        Variable name

    varNames : list
        List of all variable names included in postprocessing

    definitions : dict
        Dictionary of variable definitions

    Returns
    -------
    attrs : str
        Variable attributes
    """

    # Trim ML
    if 'ML' in varName:
        varName = varName.split('ML')[0]

    # Build variable attributes
    attrs = {'units': definitions[varName]['units']}
    history_attr = []
    for name, defn in definitions.items():
        if 'ctgy' in defn and defn['ctgy'] == varName and name in varNames:
            history_attr.append(name)
    if history_attr:
        attrs['history'] = ' + '.join(history_attr)

    return attrs
