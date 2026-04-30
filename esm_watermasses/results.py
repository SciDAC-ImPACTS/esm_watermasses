"""Postprocess results"""

import os
import sys
import yaml

from esm_watermasses.postprocessing.process_results_file import process_results_file
from esm_watermasses.postprocessing.utilities import get_datecode

def add_arguments(parser):
    """
    Add arguments to parser
    """
    parser.add_argument('config', help='Path to config file')
    parser.add_argument('-f', '--filenumber', default=None, help='Path to config file')


def main(args):
    """
    Postprocess results
    """

    # Get paramsFile and check filenumber
    paramsFile = args.config
    if args.filenumber is not None:
        filenumber = int(args.filenumber)
    else:
        print('Please specify a results file number')
        sys.exit(1)

    # Load YAML params
    with open(paramsFile, 'r') as f:
        params = yaml.safe_load(f)

    # Check coords file
    save_path = params['run']['save_path']
    filename = f"{params['run']['short_name']}_coords.nc"
    filename = os.path.join(save_path, filename)
    if os.path.exists(filename):
        coordsFile = filename
    else:
        coordsFile = None

    # Process results
    datecode = get_datecode(filenumber)
    ds = process_results_file(paramsFile, datecode, coordsFile=coordsFile)

    # Save to netcdf
    save_path = os.path.join(save_path, 'monthly')
    os.makedirs(save_path, exist_ok=True)
    for key in ds:
        filename = f"{params['run']['short_name']}_{key}_{datecode}.nc"
        filename = os.path.join(save_path, filename)
        ds[key].to_netcdf(filename, unlimited_dims=['time'])
