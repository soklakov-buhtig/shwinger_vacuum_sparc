import numpy as np
from constants import C_LIGHT, G_EFF, LAMBDA_0_SCHWINGER

def get_combined_knudsen(lambda_0, R, M_bar, z0_profile, M_bh=0.0):
    # M_bar и M_bh в SPARC_DATABASE заданы в одинаковых единицах (10^9 M_sun)
    M_total = M_bar + M_bh
    rho_torus = M_total / (2 * np.pi * np.maximum(R, 1e-3) * np.maximum(z0_profile, 1e-3))
    rho_torus = np.maximum(rho_torus, 1e-25)

    # Кнудсен через площадь торца
    return lambda_0 / rho_torus


def model_velocity_knudsen(params, R, Vbar, M_bar, R_d, z_c, M_bh, alpha):
    k_shear = params[0]
    rho_bg = params[1] if len(params) > 1 else 0.0
    lambda_0 = LAMBDA_0_SCHWINGER
    a0_base = 3600.0 * k_shear

    a_bh = (G_EFF * M_bh) / np.maximum(R**2, 1e-3)
    a_newton = (Vbar**2 / R) + a_bh

    # Изотропное ускорение сферической массы нефермионной среды внутри радиуса R (Стадия 1)
#    a_nfm = (4.0 / 3.0) * np.pi * G_EFF * rho_bg * R
    # Плотность шара нефермионной среды с добавкой A = n - 1 из Paper I (Eq. 14)
    c_kms = C_LIGHT / 1e3
    A_gal = (G_EFF * (float(M_bar[-1]) + float(M_bh))) / ((c_kms**2) * max(float(R[-1]), 1e-3))
    rho_nfm_gal = rho_bg * (1.0 + A_gal)
    a_nfm = (4.0 / 3.0) * np.pi * G_EFF * rho_nfm_gal * R



    a_iso = a_newton + a_nfm

    z0_profile = z_c * (1.0 + (R / R_d)**2)

    # Расчет локального барионного числа Кнудсена
    Kn = get_combined_knudsen(lambda_0, R, M_bar, z0_profile, M_bh)

    # Аналитический переход: упругость плавно затухает в центр через экспоненту np.exp(-Kn)
    a_eff = (a0_base / (1.0 + Kn)) * (1.0 / np.maximum(Kn, 1e-6)**alpha) * np.exp(-Kn)

    a_total = (a_iso + np.sqrt(a_iso**2 + 4 * a_iso * a_eff)) / 2
    V_mod = np.sqrt(a_total * R)

    return V_mod


