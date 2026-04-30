import numpy as np


def calc_transport(data, coords, ctgy):
    """
    Calculate transport

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables
        on the edges defined by ctgy

    coords : xarray.Dataset
        Dataset of coordinate variables

    ctgy : str
        Edges category (region or transect)

    Returns
    -------
    transport : numpy.ndarray
        Total transport on the edges defined by ctgy
    """

    # Get total velocity
    velocityTotal = [data[name] for name in data if 'velocityNormal' in name]
    velocityTotal = sum(velocityTotal)

    # Calculate transport
    model = coords.model_name
    dvEdge = coords[f'dv{ctgy.capitalize()}'].values[..., None]
    if model == 'MPAS':
        layerThickness = data['layerThickness']
    elif model == 'POP':
        layerThickness = coords.layerThickness.values[None, None, :]
    transport = velocityTotal * layerThickness * dvEdge * 1e-6

    return transport


def process_velocities_POP(data, coords):
    """
    Process POP velocities.

    Specifically, rotate u,v velocities and get edge-normal
    velocities along transects.

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables,
        with processed POP velocities
    """

    # Rotate POP 2D velocities
    data['cell'] = _rotate_velocities(data['cell'], coords)

    # Process edge velocities
    for ctgy in ['region', 'transect']:
        if ctgy in data:
            data[ctgy] = _normal_from_uv(data[ctgy], coords, ctgy)

    return data


def _get_uv_names(data):
    """
    Get u,v name pairs from dict keys

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    Returns
    -------
    names : list
        List of u,v names
        (e.g. [[u_resolved, u_GM, ...], [v_resolved, v_GM, ...]])
    """

    # Get u,v name pairs
    comps = ['Zonal', 'Meridional']
    names = [[key for key in data if comp in key] for comp in comps]

    return names


def _rotate_velocities(data, coords):
    """
    Rotate velocities

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables

    coords : xarray.Dataset
        Dataset of coordinate variables

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables,
        with POP velocities rotated
    """

    # Get angles
    angles = coords.angle.values[None, ...]
    cosa, sina = np.cos(angles), np.sin(angles)

    # Rotate velocities
    for uname, vname in zip(*_get_uv_names(data)):
        u_rot = data[uname] * cosa - data[vname] * sina
        v_rot = data[uname] * sina + data[vname] * cosa
        data[uname], data[vname] = u_rot, v_rot

    return data


def _normal_from_uv(data, coords, ctgy):
    """
    Get normal velocities from u,v edge pairs

    Parameters
    ----------
    data : dict
        Dictionary of postprocessed results variables
        on the edges defined by ctgy

    coords : xarray.Dataset
        Dataset of coordinate variables

    ctgy : str
        Edges category (region or transect)

    Returns
    -------
    data : dict
        Dictionary of postprocessed results variables,
        including normal velocities
    """

    # Get normal velocities from u,v edge pairs
    vcomponents = coords[f'vComp{ctgy.capitalize()}'].values
    idx = vcomponents == 'v'
    for uname, vname in zip(*_get_uv_names(data)):
        nname = uname.replace('Zonal', 'Normal')
        data[nname] = np.copy(data[uname])
        data[nname][idx, :] = data[vname][idx, :]

    return data
