import numpy as np
import xarray as xr
import yaml

from esm_watermasses.config.loader import load_config
from esm_watermasses.postprocessing import build_outputs
from esm_watermasses.postprocessing.binning import bin_by_region
from esm_watermasses.postprocessing.budget import calc_ML_budget_terms
from esm_watermasses.postprocessing.load_coordinates import load_coords
from esm_watermasses.postprocessing.load_variables import load_variables
from esm_watermasses.postprocessing.moc_MPAS import calc_MOC_density
from esm_watermasses.postprocessing.process_velocities import process_velocities_POP
from esm_watermasses.postprocessing.wmt import build_wmt_fluxes


def process_results_file(paramsFile, datecode, coordsFile=None):
    """
    Process results file

    Parameters
    ----------
    paramsFile : str
        Path to analysis parameters file (see package examples)

    datecode : str
        Date code string (yyyy-mm)

    coordsFile : str
        Path to postprocessed coordinates file
        (build file from scratch if None)

    Returns
    -------
    ds : dict of xarray.Dataset
        Dictionary of Datasets containing 2D, binned, and transect
        postprocessing fields
    """

    # Load YAML params
    with open(paramsFile, 'r') as f:
        params = yaml.safe_load(f)
    model = params['run']['model_name']
    variables = params['variables']

    # Load coords
    if coordsFile is not None:
        coords = xr.open_dataset(coordsFile)
    else:
        coords = load_coords(params)

    # Load variables
    if model == 'MPAS':
        prefix = 'timeMonthly_avg_'
    elif model == 'POP':
        prefix = ''
    data, coords = load_variables(datecode, params, coords, prefix=prefix)

    # Process velocity
    if model == 'POP' and any('velocity' in var for var in variables):
        data = process_velocities_POP(data, coords)

    # Build wmt fluxes
    data['wmt'] = build_wmt_fluxes(data['cell'])

    # Calculate budget terms
    data = calc_ML_budget_terms(data, coords)

    # Build cell outputs
    ds = {'cell': build_outputs.build_output_cell(
        data['cell'], coords, params, ftype='monthly',
    )}

    # Build HF outputs
    if 'variables_HF' in params:
        ds['HF'] = build_outputs.build_output_cell(
            data['HF'], coords, params, ftype='highfreq',
        )

    # Build binned outputs
    if 'binning' in params:
        data = bin_by_region(data, coords, params['binning'])
        ds['binned'] = build_outputs.build_output_binned(
            data['binned'], coords, params,
        )

    # Build budget outputs
    ds['budget'] = build_outputs.build_output_budget(
        data['budget'], coords, params,
    )

    # Build transect outputs
    if 'masking' in params and 'region_transects_file' in params['masking']:
        if params['masking']['calc_amoc']:
            data['transect']['mocDensity'] = calc_MOC_density(data, coords)
        ds['transect'] = build_outputs.build_output_transect(
            data['transect'], coords, params,
        )

    return ds
