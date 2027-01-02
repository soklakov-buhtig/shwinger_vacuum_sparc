import numpy as np
from scipy.optimize import minimize
from vacuum_physics import model_velocity_knudsen

def calibrate_vacuum_parameters(R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha, fixed_rho=None):
    if fixed_rho is not None:
        rho_val = float(fixed_rho)

        def loss_1d(x):
            k_scalar = float(x[0])
            if k_scalar < 1e-5:
                return 1e10
            V_pred = model_velocity_knudsen(
                [k_scalar, rho_val],
                R_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha
            )
            return np.sum((Vobs_cal - V_pred) ** 2)

        res_1d = minimize(loss_1d, [0.5], method='Nelder-Mead')
        return max(float(res_1d.x[0]), 1e-5), rho_val

    RHO_SCALE = 1e-7  # Масштаб космологической плотности [10^9 M_sun / kpc^3]

    def loss_function(x):
        k_scalar = float(x[0])
        rho_scaled = float(x[1])
        if k_scalar < 1e-5 or rho_scaled < 0.0:
            return 1e10

        rho_nfm = rho_scaled * RHO_SCALE
        V_pred = model_velocity_knudsen(
            [k_scalar, rho_nfm],
            R_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha
        )
        return np.sum((Vobs_cal - V_pred) ** 2)

    # Совместная 2D-оптимизация (k_shear, rho_nfm) в нормированных координатах
    res = minimize(loss_function, [0.2, 1.0], method='Nelder-Mead')
    k_shear_calibrated = max(float(res.x[0]), 1e-5)
    rho_nfm_calibrated = max(float(res.x[1]), 0.0) * RHO_SCALE

    return k_shear_calibrated, rho_nfm_calibrated
