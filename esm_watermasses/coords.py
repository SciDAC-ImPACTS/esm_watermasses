"""Build coordinates file"""

import os
import yaml

from esm_watermasses.postprocessing.load_coordinates import load_coords


def add_arguments(parser):
    """
    Add arguments to parser
    """
    parser.add_argument('config', help='Path to config file')


def main(args):
    """
    Build coordinates file
    """

    # Load YAML params
    with open(args.config, 'r') as f:
        params = yaml.safe_load(f)

    # Build paths and directories
    save_path = params['run']['save_path']
    os.makedirs(save_path, exist_ok=True)

    # Build coordinates dataset
    ds = load_coords(params)

    # Save to netcdf
    filename = f"{params['run']['short_name']}_coords.nc"
    filename = os.path.join(save_path, filename)
    ds.to_netcdf(filename)
