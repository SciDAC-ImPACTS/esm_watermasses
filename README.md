# `esm_watermasses`
A water mass analysis package for gridded ocean and atmospheric data and Earth system model output.

## Installation

Installation requires setting up a conda environment.
```
conda config --add channels conda-forge
conda config --set channel_priority strict
conda create -y -n esm_watermasses --file dev-spec.txt
conda activate esm_watermasses
python -m pip install --no-deps --no-build-isolation -e .
```

## Usage

`esm_watermasses` is designed to perform postprocessing on individual simulation results
files, with the goal of processing these files in parallel.

All postprocessing parameters are provided via
a `params.yaml` file. Example files can be found in the
[examples](https://github.com/lanl/esm_watermasses/blob/main/examples) directory. The
following four paths need to be updated in these example files prior to running
`esm_watermasses`
```
mesh_file, results_path, save_path, mask_file
```

A coordinates file can be pre-built and then loaded for each results file. To build
the coordinates file
```
esm_watermasses coords /path/to/parameters.yaml
```

For postprocessing a results file
```
esm_watermasses results -f 0 /path/to/parameters.yaml
```
where the `-f` flag specifies the record number (e.g., months of simulation starting
from zero).

## Copyright

LANL Software Release O5099.

This program is Open-Source under the BSD 3-Clause License. Please refer to the
[LICENSE](https://github.com/lanl/esm_watermasses/blob/main/LICENSE) file for
more information.

Copyright (c) 2026. Triad National Security, LLC. All rights reserved.

This program was produced under U.S. Government contract 89233218CNA000001 for
Los Alamos National Laboratory (LANL), which is operated by Triad National
Security, LLC for the U.S. Department of Energy/National Nuclear Security
Administration. All rights in the program are reserved by Triad National
Security, LLC, and the U.S. Department of Energy/National Nuclear Security
Administration. The Government is granted for itself and others acting on its
behalf a nonexclusive, paid-up, irrevocable worldwide license in this material
to reproduce, prepare. derivative works, distribute copies to the public,
perform publicly and display publicly, and to permit others to do so.

(End of Notice)