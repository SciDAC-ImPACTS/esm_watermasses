from dateutil.parser import parse
from itertools import zip_longest
import os

from cftime import DatetimeNoLeap
import numpy as np
import xarray as xr


def xrtime_to_cftime(time_xr):
    """
    Convert an xarray time byte-string to a CFtime-aware object

    Parameters
    ----------
    time_xr : byte-str
        Xarray time byte string

    Returns
    -------
    time_cf : cftime.DatetimeNoLeap
        CFtime-aware object
    """

    # Convert xarray time to CFtime-aware object
    dt = parse(time_xr.decode('utf-8').split('_')[0])
    time_cf = DatetimeNoLeap(dt.year, dt.month, dt.day)

    return time_cf


def get_datecode(filenumber):
    """
    Get datecode from filenumber.

    Parameters
    ----------
    filenumber : int
        Sequential results file number (months starting at zero)

    Returns
    -------
    datecode : str
        Date code string (yyyy-mm)
    """

    # Parse datecode from filenumber
    year = filenumber // 12 + 1
    month = filenumber % 12 + 1
    datecode = f'{year:04d}-{month:02d}'

    return datecode


def build_results_filename(datecode, params, component='ocean', ftype='monthly'):
    """
    Build results filename from analysis parameters and datecode.

    Parameters
    ----------
    datecode : str
        Date code string (yyyy-mm)

    params : dict
        Dictionary of analysis parameters (see package examples)

    component : str
        Model component (ocean or seaice, MPAS only)

    ftype : str
        Results file type (monthly or highfreq, MPAS only)

    Returns
    -------
    filename : str
        Path to results file
    """

    # Get params for building the filename structure
    keys = ['model_name', 'long_name', 'prefix', 'results_path']
    model, long_name, prefix, results_path = [params[key] for key in keys]

    # Parse multiple run directories
    run_year = int(datecode.split('-')[0])
    if not isinstance(results_path, str):
        for run_dir in results_path[1]:
            years = list(map(int, run_dir.split('_')[-2:]))
            if years[0] <= run_year <= years[1]:
                results_path = os.path.join(results_path[0], run_dir)
                break
        else:
            msg = (
                f'Date {datecode} not available in results record for simulation {long_name}'
            )
            raise ValueError(msg)

    # Build filename
    if model == 'MPAS':
        datestr = f'{datecode}-01_00.00.00' if ftype == 'highfreq' else f'{datecode}-01'
        strings = [long_name, params[f'{component}_name'], prefix, params[f'{ftype}_name'], datestr, 'nc']
    elif model == 'POP':
        strings = [long_name, prefix, datecode, 'nc']
    else:
        raise ValueError(f'Invalid model identifier: {model}')
    filename = os.path.join(results_path, '.'.join(strings))

    return filename


def get_transect_distance(lons, lats, d0=0, radius=6362):
    """
    Calculate the great circle (haversine) distance in kilometers
    between two points on the earth (specified in decimal degrees)

    Parameters
    ----------
    lons : numpy.ndarray
        Array of transect longitudes

    lats : numpy.ndarray
        Array of transect latitudes

    d0 : float
        Starting distance along transect (km)

    radius : float
        Earth's radius (km)

    Returns
    -------
    distance : numpy.ndarray
        Array of cumulative transect distances at midpoints (km)
    """

    # Calculate cumulative haversine distance
    lons, lats = np.deg2rad(lons), np.deg2rad(lats)
    angle = np.arcsin(np.sqrt(
        np.sin(np.diff(lats)/2)**2
        + np.cos(lats[:-1])
        * np.cos(lats[1:])
        * np.sin(np.diff(lons)/2)**2
    ))
    distance = 2 * radius * angle
    distance = np.insert(np.cumsum(distance) + d0, 0, d0)

    return distance


def stack_arrays(arrays):
    """
    Stack list of unequal length arrays into 2D array, padding with NaNs

    Parameters
    ----------
    arrays : list
        List of arrays corresponding to unequal length transects

    Returns
    -------
    arrays_stacked : numpy.ndarray
        Array of stacked transects, padded with NaN to the length
        of the longest transect
    """

    # Get fill value based on array shape
    shape = arrays[0].shape
    if len(shape) > 1:
        fillvalue = np.full(shape[1], np.nan)
    else:
        fillvalue = np.nan

    # Stack arrays
    arrays_stacked = np.stack(list(zip_longest(*arrays, fillvalue=fillvalue)), axis=1)

    return arrays_stacked


def build_transect_xarray(edgeMasks):
    """
    Stack transect coordinate variables and convert to xarray

    Parameters
    ----------
    edgeMasks : dict
        Dictionary of edge coordinate and mask variables

    Returns
    -------
    ds : xarray.Dataset
        Dataset of edge coordinate and mask variables
    """

    # Loop through ctgys
    ds = {}
    for ctgy, masks in edgeMasks.items():

        # Build coordinates dict
        dims = [ctgy + 'Names', f'n{ctgy.capitalize()}Edges']
        coordinates = {dims[0]: list(masks.keys())}

        # Stack transects or region edges
        variables = {}
        for mask in masks.values():
            for key, values in mask.items():
                if key not in variables:
                    variables[key] = []
                variables[key].append(values)

        # Convert stacked transects to arrays and add xarray dims
        for key, values in variables.items():
            variables[key] = (dims, stack_arrays(values))

        # Create xr.Dataset and merge with coords
        ds[ctgy] = xr.Dataset(variables, coordinates)

    return ds
