# vacuum_stats.py
import numpy as np

def calculate_global_mape_stats(sparc_database, calibration_galaxy, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen, quality_filter=None):

#def calculate_global_mape_stats(sparc_database, calibration_galaxy, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen):
    """
    Вычисляет глобальные статистические показатели MAPE по всей выборке из 174 галактик,
    исключая текущую опорную галактику калибровки.
    """
    galaxies_list = list(sparc_database.keys())
    all_mapes = {}

    for g_name in galaxies_list:
        if g_name == calibration_galaxy:
            continue
        if quality_filter is not None and sparc_database[g_name].get("Q") != quality_filter:
            continue
        
        # Извлекаем экспериментальные данные
        R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g = get_exact_sparc_data(g_name)
        
        # Рассчитываем теоретическую скорость модели
        V_mod_g = model_velocity_knudsen(final_params, R_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, alpha)
        
        # Фиксируем локальный MAPE
        mape_g = np.mean(np.abs((Vobs_g - V_mod_g) / Vobs_g)) * 100
        all_mapes[g_name] = mape_g

    if len(all_mapes) > 0:
        mapes_values = list(all_mapes.values())
        
        max_mape = np.max(mapes_values)
        min_mape = np.min(mapes_values)
        
        # Вытаскиваем имена полярных систем
        max_galaxy = [name for name, val in all_mapes.items() if val == max_mape][0]
        min_galaxy = [name for name, val in all_mapes.items() if val == min_mape][0]
        
        return {
            "count": len(mapes_values),
            "mean": np.mean(mapes_values),
            "median": np.median(mapes_values),
            "max_value": max_mape,
            "max_name": max_galaxy,
            "min_value": min_mape,
            "min_name": min_galaxy,
            "std": np.std(mapes_values)
        }

    return None

def find_best_calibration_galaxy(sparc_database, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters):
    """
    Перебирает все галактики в базе в качестве калибровочных, 
    находит ту, у которой средний MAPE по остальным 174 системам минимален,
    и возвращает её имя.
    """
    galaxies_list = list(sparc_database.keys())
    best_galaxy = None
    lowest_global_mean = float('inf')
    
    for test_cal_galaxy in galaxies_list:
        # 1. Извлекаем данные для тестовой калибровки
        R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c = get_exact_sparc_data(test_cal_galaxy)
        
        # 2. Рассчитываем коэффициент сдвига для этой конкретной системы
        k_shear_test, rho_nfm_test = calibrate_vacuum_parameters(R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c, alpha)
        test_params = [k_shear_test, rho_nfm_test]
        
        # 3. Считаем средний MAPE по остальным 174 системам при такой калибровке
        stats = calculate_global_mape_stats(
            sparc_database, test_cal_galaxy, test_params, alpha, 
            get_exact_sparc_data, model_velocity_knudsen
        )
        
        # 4. Фиксируем глобальный минимум
        if stats and stats["mean"] < lowest_global_mean:
            lowest_global_mean = stats["mean"]
            best_galaxy = test_cal_galaxy
            
    return best_galaxy

def evaluate_all_calibrators_distribution(sparc_database, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters):
    medians = []
    means = []
    for cal_g in sparc_database.keys():
        R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c = get_exact_sparc_data(cal_g)
        k_test, rho_test = calibrate_vacuum_parameters(R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c, alpha)
        st = calculate_global_mape_stats(sparc_database, cal_g, [k_test, rho_test], alpha, get_exact_sparc_data, model_velocity_knudsen)
        if st:
            medians.append(st["median"])
            means.append(st["mean"])
    return {
        "med_p25": np.percentile(medians, 25), "med_p50": np.percentile(medians, 50), "med_p75": np.percentile(medians, 75),
        "mean_p50": np.percentile(means, 50)
    }
def calculate_astrophysical_benchmarks(
    sparc_database,
    calibration_galaxy,
    final_params,
    alpha,
    get_exact_sparc_data,
    model_velocity_knudsen,
    quality_filter=None,
    k_global=3,
    sigma_sys=7.0
):

    """
    Вычисляет общепринятые астрофизические метрики по валидационной выборке SPARC:
    - приведенный хи-квадрат (chi2_red) по каждой галактике и по ансамблю;
    - информационные критерии AIC и BIC (сравнение с MOND и NFW/ΛCDM при фиксированных M/L);
    - разброс остатков на радиальном соотношении ускорений RAR (sigma_RAR в dex);
    - остатки барионного соотношения Талли-Фишера BTFR (в dex).
    """
    chi2_list = []
    chi2_red_list = []
    chi2_sys_red_list = []
    chi2_mond_red_list = []
    chi2_nfw_red_list = []

    total_chi2 = 0.0
    total_chi2_sys = 0.0
    total_chi2_mond = 0.0
    total_chi2_nfw = 0.0
    total_points = 0
    valid_galaxies = 0

    log_g_obs_all = []
    log_g_mod_all = []
    log_g_bar_all = []
    log_g_mond_all = []
    log_g_nfw_all = []

    # Стандартное ускорение Милгрома a0 = 1.2e-10 м/с^2 в единицах [км^2 / (с^2 * кпк)]
    a0_mond = 3703.0
    G_const = 4.30091e-6  # кпк * (км/с)^2 / M_sun


    btfr_mbar = []
    btfr_vmod = []
    btfr_vobs = []

    for g_name, g_data in sparc_database.items():
        if g_name == calibration_galaxy:
            continue
        if quality_filter is not None and g_data.get("Q") != quality_filter:
            continue

        R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g = get_exact_sparc_data(g_name)
        V_mod_g = model_velocity_knudsen(final_params, R_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, alpha)

        # Извлекаем экспериментальную ошибку скорости e_Vobs из базы (если отсутствует — консервативная оценка 5% + 2 км/с)
        err_v = g_data.get("e_Vobs", None)
        if err_v is None:
            err_v = g_data.get("errV", 0.05 * Vobs_g + 2.0)
        err_v = np.maximum(np.asarray(err_v, dtype=float), 1.0)

        # 1. Хи-квадрат (чистый и с учётом систематики диска sigma_sys в квадратуре)
        n_pts = len(R_g)
        if n_pts == 0:
            continue

        err_tot = np.sqrt(err_v ** 2 + sigma_sys ** 2)

        chi2_g = float(np.sum(((Vobs_g - V_mod_g) / err_v) ** 2))
        chi2_sys_g = float(np.sum(((Vobs_g - V_mod_g) / err_tot) ** 2))

        # Эталон 1: Классический MOND (формула интерполяции McGaugh et al. 2016 RAR)
        g_bar_full = np.where(R_g > 0, (Vbar_g ** 2) / R_g, 0.0)
        denom_mond = 1.0 - np.exp(-np.sqrt(np.maximum(g_bar_full / a0_mond, 1e-12)))
        g_mond_full = np.where(R_g > 0, g_bar_full / np.maximum(denom_mond, 1e-12), 0.0)
        V_mond_g = np.sqrt(np.maximum(g_mond_full * R_g, 0.0))
        chi2_mond_g = float(np.sum(((Vobs_g - V_mond_g) / err_tot) ** 2))

        # Эталон 2: Гало NFW без индивидуальной подгонки (соотношение M_halo - c200 Dutton & Maccio 2014)
        m_bar_tot = max(float(M_bar_g[-1]) * 1e9, 1e6)
        m_200 = m_bar_tot * 30.0  # Стандартная барионная фракция f_b ~ 1/30
        c_200 = 10.0 ** (0.905 - 0.101 * np.log10(m_200 / 1e12))
        r_200 = (m_200 / 1.15e11) ** (1.0 / 3.0) * 100.0  # кпк для H0 = 70
        r_s = max(r_200 / c_200, 0.1)
        x_nfw = np.maximum(R_g / r_s, 1e-5)
        f_c = np.log(1.0 + c_200) - c_200 / (1.0 + c_200)
        m_nfw_r = m_200 * (np.log(1.0 + x_nfw) - x_nfw / (1.0 + x_nfw)) / max(f_c, 1e-6)
        v_nfw_sq = np.where(R_g > 0, G_const * m_nfw_r / R_g, 0.0)
        V_nfw_g = np.sqrt(np.maximum(Vbar_g ** 2 + v_nfw_sq, 0.0))
        chi2_nfw_g = float(np.sum(((Vobs_g - V_nfw_g) / err_tot) ** 2))

        chi2_list.append(chi2_g)
        chi2_red_list.append(chi2_g / n_pts)
        chi2_sys_red_list.append(chi2_sys_g / n_pts)
        chi2_mond_red_list.append(chi2_mond_g / n_pts)
        chi2_nfw_red_list.append(chi2_nfw_g / n_pts)

        total_chi2 += chi2_g
        total_chi2_sys += chi2_sys_g
        total_chi2_mond += chi2_mond_g
        total_chi2_nfw += chi2_nfw_g
        total_points += n_pts
        valid_galaxies += 1

        # 2. Радиальное соотношение ускорений RAR: g = V^2 / R
        mask = (R_g > 0) & (Vobs_g > 0) & (V_mod_g > 0) & (Vbar_g > 0)
        if np.any(mask):
            g_obs = (Vobs_g[mask] ** 2) / R_g[mask]
            g_mod = (V_mod_g[mask] ** 2) / R_g[mask]
            g_bar = (Vbar_g[mask] ** 2) / R_g[mask]
            g_mond = (V_mond_g[mask] ** 2) / R_g[mask]
            g_nfw = (V_nfw_g[mask] ** 2) / R_g[mask]

            log_g_obs_all.extend(np.log10(g_obs))
            log_g_mod_all.extend(np.log10(g_mod))
            log_g_bar_all.extend(np.log10(g_bar))
            log_g_mond_all.extend(np.log10(g_mond))
            log_g_nfw_all.extend(np.log10(g_nfw))


        # 3. Барионное соотношение Талли-Фишера BTFR (оценка по внешней плоской части — последние 3 точки)
        if n_pts >= 3:
            v_flat_obs = np.mean(Vobs_g[-3:])
            v_flat_mod = np.mean(V_mod_g[-3:])
            m_tot_bar = M_bar_g[-1]
            if v_flat_obs > 0 and v_flat_mod > 0 and m_tot_bar > 0:
                btfr_mbar.append(np.log10(m_tot_bar))
                btfr_vobs.append(np.log10(v_flat_obs))
                btfr_vmod.append(np.log10(v_flat_mod))

    if valid_galaxies == 0 or total_points == 0:
        return None

    log_g_obs_all = np.array(log_g_obs_all)
    log_g_mod_all = np.array(log_g_mod_all)
    log_g_bar_all = np.array(log_g_bar_all)
    log_g_mond_all = np.array(log_g_mond_all)
    log_g_nfw_all = np.array(log_g_nfw_all)

    # Разброс остатков RAR в dex (наша модель против MOND и NFW)
    rar_residuals = log_g_obs_all - log_g_mod_all
    rar_scatter_dex = float(np.std(rar_residuals))
    rar_bias_dex = float(np.mean(rar_residuals))
    rar_scatter_mond_dex = float(np.std(log_g_obs_all - log_g_mond_all))
    rar_scatter_nfw_dex = float(np.std(log_g_obs_all - log_g_nfw_all))

    # Глобальные информационные критерии для нашей модели (k = k_global параметров на весь каталог)
    aic_model = total_chi2 + 2 * k_global
    bic_model = total_chi2 + k_global * np.log(total_points)

    k_mond = 1
    k_cdm = 2 * valid_galaxies
    delta_bic_penalty_vs_cdm = (k_cdm - k_global) * np.log(total_points)
    delta_aic_penalty_vs_cdm = 2 * (k_cdm - k_global)

    # BTFR разброс по скорости (log10 V_obs - log10 V_mod) в dex
    btfr_v_scatter_dex = float(np.std(np.array(btfr_vobs) - np.array(btfr_vmod))) if btfr_vobs else 0.0

    return {
        "galaxies_count": valid_galaxies,
        "points_count": total_points,
        "total_chi2": total_chi2,
        "global_chi2_red": total_chi2 / max(total_points - k_global, 1),
        "median_chi2_red": float(np.median(chi2_red_list)),
        "median_chi2_sys_red": float(np.median(chi2_sys_red_list)),
        "median_chi2_mond_red": float(np.median(chi2_mond_red_list)),
        "median_chi2_nfw_red": float(np.median(chi2_nfw_red_list)),
        "mean_chi2_red": float(np.mean(chi2_red_list)),
        "chi2_red_array": np.array(chi2_red_list),
        "chi2_sys_red_array": np.array(chi2_sys_red_list),
        "aic": float(aic_model),
        "bic": float(bic_model),
        "k_model": k_global,
        "k_cdm": k_cdm,
        "delta_aic_complexity_vs_cdm": float(delta_aic_penalty_vs_cdm),
        "delta_bic_complexity_vs_cdm": float(delta_bic_penalty_vs_cdm),
        "rar_scatter_dex": rar_scatter_dex,
        "rar_scatter_mond_dex": rar_scatter_mond_dex,
        "rar_scatter_nfw_dex": rar_scatter_nfw_dex,
        "rar_bias_dex": rar_bias_dex,
        "log_g_bar": log_g_bar_all,
        "log_g_obs": log_g_obs_all,
        "log_g_mod": log_g_mod_all,
        "log_g_mond": log_g_mond_all,
        "log_g_nfw": log_g_nfw_all,
        "btfr_v_scatter_dex": btfr_v_scatter_dex
    }

def scan_stage4_alpha(
    sparc_database,
    calibration_galaxy,
    alpha_grid,
    get_exact_sparc_data,
    model_velocity_knudsen,
    calibrate_vacuum_parameters,
    sigma_sys=7.0
):
    """
    1D-скан чувствительности по показателю упрочнения alpha при фиксированном
    пороге Швингера (LAMBDA_0_SCHWINGER) с перекалибровкой (k_shear, rho_nfm)
    на опорной галактике в каждой точке сетки.
    """
    n_a = len(alpha_grid)
    mape_med = np.zeros(n_a)
    mape_mean = np.zeros(n_a)
    dwarf_mape = np.zeros(n_a)
    rar_dex = np.zeros(n_a)
    total_chi2 = np.zeros(n_a)
    kshear_arr = np.zeros(n_a)
    rho_arr = np.zeros(n_a)

    R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c = get_exact_sparc_data(calibration_galaxy)
    val_cache = []
    for g_name, g_data in sparc_database.items():
        if g_name == calibration_galaxy:
            continue
        R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g = get_exact_sparc_data(g_name)
        err_v = np.maximum(np.asarray(g_data.get("e_Vobs", g_data.get("errV", 0.05 * Vobs_g + 2.0)), dtype=float), 1.0)
        err_tot = np.sqrt(err_v**2 + sigma_sys**2)
        is_dwarf = (np.max(Vobs_g) < 80.0) if len(Vobs_g) > 0 else False
        mask = (R_g > 0) & (Vobs_g > 0) & (Vbar_g > 0)
        val_cache.append((R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask))

    for i, alp in enumerate(alpha_grid):
        k_cal, rho_cal = calibrate_vacuum_parameters(
            R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c, float(alp)
        )
        kshear_arr[i] = k_cal
        rho_arr[i] = rho_cal
        params_i = [k_cal, rho_cal]

        mapes_all, mapes_dwarfs, rar_res = [], [], []
        chi2_sum = 0.0

        for R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask in val_cache:
            V_mod_g = model_velocity_knudsen(
                params_i, R_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, float(alp)
            )
            mape_g = float(np.mean(np.abs((Vobs_g - V_mod_g) / Vobs_g)) * 100.0)
            mapes_all.append(mape_g)
            if is_dwarf:
                mapes_dwarfs.append(mape_g)
            chi2_sum += float(np.sum(((Vobs_g - V_mod_g) / err_tot) ** 2))

            m_valid = mask & (V_mod_g > 0)
            if np.any(m_valid):
                rar_res.extend(np.log10((Vobs_g[m_valid]**2) / R_g[m_valid]) - np.log10((V_mod_g[m_valid]**2) / R_g[m_valid]))

        mape_med[i] = np.median(mapes_all)
        mape_mean[i] = np.mean(mapes_all)
        dwarf_mape[i] = np.median(mapes_dwarfs) if mapes_dwarfs else np.nan
        rar_dex[i] = np.std(rar_res) if rar_res else np.nan
        total_chi2[i] = chi2_sum

    return {
        "alpha_grid": np.array(alpha_grid),
        "mape_med": mape_med,
        "mape_mean": mape_mean,
        "dwarf_mape": dwarf_mape,
        "rar_dex": rar_dex,
        "total_chi2": total_chi2,
        "kshear": kshear_arr,
        "rho_nfm": rho_arr
    }

def scan_rho_sensitivity(
    sparc_database,
    calibration_galaxy,
    rho_grid,
    alpha,
    get_exact_sparc_data,
    model_velocity_knudsen,
    calibrate_vacuum_parameters,
    sigma_sys=7.0
):
    """
    1D-скан по фиксированной вселенской плотности rho_nfm (от космологического уровня
    тёмной материи ~3.6e-8 до галактического ~2e-4) с калибровкой единственного параметра k_shear.
    """
    n_r = len(rho_grid)
    mape_med = np.zeros(n_r)
    mape_mean = np.zeros(n_r)
    dwarf_mape = np.zeros(n_r)
    rar_dex = np.zeros(n_r)
    total_chi2 = np.zeros(n_r)
    kshear_arr = np.zeros(n_r)

    R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c = get_exact_sparc_data(calibration_galaxy)
    val_cache = []
    for g_name, g_data in sparc_database.items():
        if g_name == calibration_galaxy:
            continue
        R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g = get_exact_sparc_data(g_name)
        err_v = np.maximum(np.asarray(g_data.get("e_Vobs", g_data.get("errV", 0.05 * Vobs_g + 2.0)), dtype=float), 1.0)
        err_tot = np.sqrt(err_v**2 + sigma_sys**2)
        is_dwarf = (np.max(Vobs_g) < 80.0) if len(Vobs_g) > 0 else False
        mask = (R_g > 0) & (Vobs_g > 0) & (Vbar_g > 0)
        val_cache.append((R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask))

    for i, rho_val in enumerate(rho_grid):
        k_cal, _ = calibrate_vacuum_parameters(
            R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c, float(alpha), fixed_rho=float(rho_val)
        )
        kshear_arr[i] = k_cal
        params_i = [k_cal, float(rho_val)]

        mapes_all, mapes_dwarfs, rar_res = [], [], []
        chi2_sum = 0.0

        for R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask in val_cache:
            V_mod_g = model_velocity_knudsen(
                params_i, R_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, float(alpha)
            )
            mape_g = float(np.mean(np.abs((Vobs_g - V_mod_g) / Vobs_g)) * 100.0)
            mapes_all.append(mape_g)
            if is_dwarf:
                mapes_dwarfs.append(mape_g)
            chi2_sum += float(np.sum(((Vobs_g - V_mod_g) / err_tot) ** 2))

            m_valid = mask & (V_mod_g > 0)
            if np.any(m_valid):
                rar_res.extend(np.log10((Vobs_g[m_valid]**2) / R_g[m_valid]) - np.log10((V_mod_g[m_valid]**2) / R_g[m_valid]))

        mape_med[i] = np.median(mapes_all)
        mape_mean[i] = np.mean(mapes_all)
        dwarf_mape[i] = np.median(mapes_dwarfs) if mapes_dwarfs else np.nan
        rar_dex[i] = np.std(rar_res) if rar_res else np.nan
        total_chi2[i] = chi2_sum

    return {
        "rho_grid": np.array(rho_grid),
        "mape_med": mape_med,
        "mape_mean": mape_mean,
        "dwarf_mape": dwarf_mape,
        "rar_dex": rar_dex,
        "total_chi2": total_chi2,
        "kshear": kshear_arr
    }

def scan_lambda_sensitivity(
    sparc_database,
    calibration_galaxy,
    lambda_grid,
    alpha,
    get_exact_sparc_data,
    model_velocity_knudsen,
    calibrate_vacuum_parameters,
    sigma_sys=7.0
):
    """
    1D-скан по порогу перехода lambda_0 вокруг предела Швингера (LAMBDA_0_SCHWINGER)
    с перекалибровкой (k_shear, rho_nfm) на опорной галактике в каждой точке сетки.
    """
    import vacuum_physics as vp

    n_l = len(lambda_grid)
    mape_med = np.zeros(n_l)
    mape_mean = np.zeros(n_l)
    dwarf_mape = np.zeros(n_l)
    rar_dex = np.zeros(n_l)
    total_chi2 = np.zeros(n_l)
    kshear_arr = np.zeros(n_l)
    rho_arr = np.zeros(n_l)

    R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c = get_exact_sparc_data(calibration_galaxy)
    val_cache = []
    for g_name, g_data in sparc_database.items():
        if g_name == calibration_galaxy:
            continue
        R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g = get_exact_sparc_data(g_name)
        err_v = np.maximum(np.asarray(g_data.get("e_Vobs", g_data.get("errV", 0.05 * Vobs_g + 2.0)), dtype=float), 1.0)
        err_tot = np.sqrt(err_v**2 + sigma_sys**2)
        is_dwarf = (np.max(Vobs_g) < 80.0) if len(Vobs_g) > 0 else False
        mask = (R_g > 0) & (Vobs_g > 0) & (Vbar_g > 0)
        val_cache.append((R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask))

    orig_lam = vp.LAMBDA_0_SCHWINGER
    try:
        for i, lam_val in enumerate(lambda_grid):
            vp.LAMBDA_0_SCHWINGER = float(lam_val)
            k_cal, rho_cal = calibrate_vacuum_parameters(
                R_c, Vobs_c, Vbar_c, M_c, Rd_c, zc_c, Mbh_c, float(alpha)
            )
            kshear_arr[i] = k_cal
            rho_arr[i] = rho_cal
            params_i = [k_cal, rho_cal]

            mapes_all, mapes_dwarfs, rar_res = [], [], []
            chi2_sum = 0.0

            for R_g, Vobs_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, err_tot, is_dwarf, mask in val_cache:
                V_mod_g = model_velocity_knudsen(
                    params_i, R_g, Vbar_g, M_bar_g, R_d_g, z_c_g, M_bh_g, float(alpha)
                )
                mape_g = float(np.mean(np.abs((Vobs_g - V_mod_g) / Vobs_g)) * 100.0)
                mapes_all.append(mape_g)
                if is_dwarf:
                    mapes_dwarfs.append(mape_g)
                chi2_sum += float(np.sum(((Vobs_g - V_mod_g) / err_tot) ** 2))

                m_valid = mask & (V_mod_g > 0)
                if np.any(m_valid):
                    rar_res.extend(np.log10((Vobs_g[m_valid]**2) / R_g[m_valid]) - np.log10((V_mod_g[m_valid]**2) / R_g[m_valid]))

            mape_med[i] = np.median(mapes_all)
            mape_mean[i] = np.mean(mapes_all)
            dwarf_mape[i] = np.median(mapes_dwarfs) if mapes_dwarfs else np.nan
            rar_dex[i] = np.std(rar_res) if rar_res else np.nan
            total_chi2[i] = chi2_sum
    finally:
        vp.LAMBDA_0_SCHWINGER = orig_lam

    return {
        "lambda_grid": np.array(lambda_grid),
        "mape_med": mape_med,
        "mape_mean": mape_mean,
        "dwarf_mape": dwarf_mape,
        "rar_dex": rar_dex,
        "total_chi2": total_chi2,
        "kshear": kshear_arr,
        "rho_nfm": rho_arr
    }
