from fastjmd95 import drhodt, drhods

from esm_watermasses.config.loader import load_config


def build_wmt_fluxes(data_in):
    """
    Build surface density, temperature and salinity fluxes for calculating
    surface Water Mass Transformation.

    Parameters
    ----------
    data_in : dict or xarray.Dataset
        Dictionary or xarray Dataset of required simulation variables

    Returns
    -------
    data_out : dict
        Dictionary of surface fluxes for calculating surface
        Water Mass Transformation
    """

    # Define constants
    cp_sw, rho_sw, rho_fw = _define_constants()

    # Load variable definitions
    definitions = load_config('variable_metadata')['variables']

    # Init storage dicts
    data_out, fluxes, gottotal = {}, {}, {}

    # Aggregate variables into flux categories
    for varName in data_in:
        if varName in definitions:
            defn = definitions[varName]
            if 'wmt' in defn:
                ctgy = defn['wmt']
                if ctgy not in gottotal:
                    gottotal[ctgy] = False
                if 'total' in varName:
                    fluxes[ctgy] = data_in[varName]
                    gottotal[ctgy] = True
                if not gottotal[ctgy]:
                    if ctgy not in fluxes:
                        fluxes[ctgy] = 0
                    fluxes[ctgy] = fluxes[ctgy] + data_in[varName]

    # Calculate expansion coefficients
    alpha, beta = _calc_expansion_coefficients(
        data_in['salinity'][0], data_in['temperature'][0], rho_sw=rho_sw,
    )

    # Temperature volume flux [degC m s-1]
    data_out['temperatureFlux'] = fluxes['heat'] / cp_sw / rho_sw

    # Salinity volume flux [S m s-1]
    data_out['salinityFlux'] = (
        fluxes['salt'] * 1e3 / rho_sw -     # kgSalt/m2/s * gSalt/kgSalt * m3/kgSW
        fluxes['FW'] * data_in['salinity'][0] / rho_fw  # -kgFW/m2/s * S * m3/kgFW
    )

    # Add salinity restoring, if present
    if 'salinity' in fluxes:
        data_out['salinityFlux'] = data_out['salinityFlux'] + fluxes['salinity']

    # Density fluxes [kg m-2 s-1]
    data_out['densityHeatFlux'] = -alpha * rho_sw * data_out['temperatureFlux']
    data_out['densitySaltFlux'] = beta * rho_fw * data_out['salinityFlux']
    data_out['densityTotalFlux'] = (
        data_out['densityHeatFlux'] + data_out['densitySaltFlux']
    )

    return data_out


def _define_constants():
    """
    Define constants for use in water mass transformation calculations.

    Returns
    -------
    cpsw : float
        Heat capacity of seawater [J kg-1 K-1]

    rho_sw : float
        Seawater density constant [kg m-3]

    rho_fw : float
        Freshwater density constant [kg m3]
    """

    # Define constants
    cpsw = 3996.0     # Heat capacity of seawater [J kg-1 K-1]
    rho_sw = 1026.0   # Seawater density constant [kg m-3]
    rho_fw = 1000.0   # Freshwater density constant [kg m3]

    return cpsw, rho_sw, rho_fw


def _calc_expansion_coefficients(S, T, P=0, rho_sw=None):
    """
    Calculate expansion coefficients following Jacket and McDougall 1995.

    Parameters
    ----------
    S : np.ndarray
        Practical salinity array

    T : np.ndarray
        Potential temperature array

    P : np.ndarray or float
        Pressure array or constant

    rho_sw : float or None
        Density constant of seawater (if None, load from `define_constants`)

    Returns
    -------
    alpha : np.ndarray
        Array of temperature exansion coefficient (1/degC)

    beta: np.ndarray
        Array of haline contraction coefficient (unitless)
    """

    # Define constants
    if rho_sw is None:
        _, rho_sw, _ = _define_constants()

    # Calculate expansion coefficients
    alpha = -drhodt(S, T, P) / rho_sw
    beta = drhods(S, T, P) / rho_sw

    return alpha, beta
