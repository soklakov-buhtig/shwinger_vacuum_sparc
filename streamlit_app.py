import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from sparc_data import SPARC_DATABASE
from constants import LAMBDA_0_SCHWINGER, ALPHA_STAGE1
from vacuum_physics import model_velocity_knudsen, get_combined_knudsen
from vacuum_calibration import calibrate_vacuum_parameters
# Добавить к вашим импортам в начале файла
#from vacuum_stats import calculate_global_mape_stats, find_best_calibration_galaxy
from vacuum_stats import (
    calculate_global_mape_stats,
    find_best_calibration_galaxy,
    evaluate_all_calibrators_distribution,
    calculate_astrophysical_benchmarks,
    scan_stage4_alpha,
    scan_rho_sensitivity,
    scan_lambda_sensitivity
)


from vacuum_groups import calculate_and_display_group_stats

# Настройка страницы веб-интерфейса
st.set_page_config(page_title="SPARC Vacuum Model", layout="wide")
st.title("🛸 Интерактивная модель упруго-пластической нефермионной энергии")
st.markdown("### Верификация кривых вращения каталога SPARC на базе механики сплошных сред")


# --- 2. ИСТИННЫЕ ДАННЫЕ ИЗ КАТАЛОГА SPARC ---
def get_exact_sparc_data(galaxy_name):
    g = SPARC_DATABASE[galaxy_name]
    
    # Считаем суммарный барионный профиль скорости по Ньютону из чистых компонентов
    vbul = g.get("Vbul", 0.0)
    vbar = np.sqrt(g["Vgas"]**2 + 0.5 * g["Vdisk"]**2 + 0.7 * vbul**2)
#   vbar = np.sqrt(g["Vgas"]**2 + 0.5 * g["Vdisk"]**2) #старая версия
    
    
    # Считаем эталонный профиль барионной массы
    G_const = 4.30091e-6
#   m_bar = (vbar**2) * (g["R"] * 1000) / G_const / 1e9
    m_bar = (vbar**2) * (g["R"]) / G_const / 1e9
#   m_bar = np.maximum(m_bar, 1e-3) # Защита центра от нуля
    m_bar = np.maximum(m_bar, 1e-6) # Защита центра от нуля
    
    return g["R"], g["Vobs"], vbar, m_bar, g["R_d"], g["z_c"], g["M_bh"]


# --- 3. КОНСТАНТЫ СРЕДЫ (ПРЕДЕЛ ШВИНГЕРА И СТАДИЯ 4) ---
st.sidebar.header("🎛️ Константы среды")
alpha = st.sidebar.slider("Показатель упрочнения alpha:", min_value=0.0, max_value=0.30, value=float(ALPHA_STAGE1), step=0.01)
lambda_0_fixed = LAMBDA_0_SCHWINGER
st.sidebar.code(f"alpha: {alpha:.2f}\nlambda_0 (Sch): {lambda_0_fixed:.4e}")


# --- 4. ВЫБОР ГАЛАКТИКИ И ЗАПУСК КАЛИБРОВКИ ПО КНОПКЕ ---
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Настройка калибровки")

galaxies_keys = list(SPARC_DATABASE.keys())
if "best_galaxy_found" not in st.session_state:
    st.session_state["best_galaxy_found"] = None

if st.sidebar.button("🔍 Найти лучший калибратор (175)", use_container_width=True):
    st.session_state["best_galaxy_found"] = find_best_calibration_galaxy(
        SPARC_DATABASE, [0.0, 0.0], alpha,
        get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters
    )

best_galaxy_found = st.session_state["best_galaxy_found"]
default_index = galaxies_keys.index(best_galaxy_found) if best_galaxy_found in galaxies_keys else 0

calibration_galaxy = st.sidebar.selectbox(
    "Опорная галактика для калибровки:",
    galaxies_keys,
    index=default_index
)

if st.sidebar.button("🎯 Откалибровать и рассчитать выборку", use_container_width=True):
    R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal = get_exact_sparc_data(calibration_galaxy)
    k_cal, rho_cal = calibrate_vacuum_parameters(
        R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha
    )
    st.session_state["stage1_cal"] = {
        "galaxy": calibration_galaxy,
        "k_shear": k_cal,
        "rho_nfm": rho_cal
    }

cal_state = st.session_state.get("stage1_cal")
if cal_state is None:
    st.info("Нажмите **«🎯 Откалибровать и рассчитать выборку»** на боковой панели для запуска расчёта.")
    st.stop()

calibration_galaxy = cal_state["galaxy"]
k_shear_calibrated = cal_state["k_shear"]
rho_nfm_calibrated = cal_state["rho_nfm"]
final_params = [k_shear_calibrated, rho_nfm_calibrated]

st.sidebar.subheader("📈 Результаты калибровки:")
st.sidebar.code(
    f"Опорная: {calibration_galaxy}\n"
    f"k_shear: {k_shear_calibrated:.6f}\n"
    f"rho_nfm: {rho_nfm_calibrated:.4e}"
)


# --- ЕДИНАЯ ФУНКЦИЯ ОТРИСОВКИ БЛОКА СТАТИСТИКИ И ГРУПП ---
def render_stats_block(title_prefix, quality_filter=None, show_best_cal=False):
    stats = calculate_global_mape_stats(
        SPARC_DATABASE, calibration_galaxy, final_params, alpha,
        get_exact_sparc_data, model_velocity_knudsen, quality_filter=quality_filter
    )
    if stats:
        st.sidebar.markdown("---")
        st.sidebar.subheader(f"📊 {title_prefix} ({stats['count']} г.):")
        st.sidebar.metric(label="Среднее значение MAPE", value=f"{stats['mean']:.2f}%")
        st.sidebar.metric(label="Медианное значение MAPE", value=f"{stats['median']:.2f}%")
        if show_best_cal and best_galaxy_found:
            st.sidebar.markdown(f"<p style='font-size:12px; color:#4F8BF9; margin-top:-10px; margin-bottom:10px;'>🏆 Лучшая калибровка: <b>{best_galaxy_found}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Максимальное MAPE", value=f"{stats['max_value']:.2f}%")
        st.sidebar.markdown(f"<p style='font-size:11px; color:gray; margin-top:-15px; margin-bottom:10px;'>Галактика: <b>{stats['max_name']}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Минимальное MAPE", value=f"{stats['min_value']:.2f}%")
        st.sidebar.markdown(f"<p style='font-size:11px; color:gray; margin-top:-15px; margin-bottom:10px;'>Галактика: <b>{stats['min_name']}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Стандартное отклонение", value=f"{stats['std']:.2f}%")

        calculate_and_display_group_stats(
            SPARC_DATABASE, calibration_galaxy, final_params, alpha,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters,
            quality_filter=quality_filter
        )

# 1. Полная выборка (все 174 галактики)
render_stats_block("Статистика по выборке", quality_filter=None, show_best_cal=True)

# 2. Эталонная выборка высокого качества (Q = 1)
render_stats_block("Выборка высокого качества Q=1", quality_filter=1, show_best_cal=False)

st.markdown("#### 📊 Перекрёстная проверка по всем 175 калибраторам (All-175 Leave-One-In)")
if st.button("📊 Рассчитать Leave-One-In (175 галактик)"):
    st.session_state["cv_dist"] = evaluate_all_calibrators_distribution(
        SPARC_DATABASE, [0.0, 0.0], alpha,
        get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters
    )

if "cv_dist" in st.session_state:
    cv_dist = st.session_state["cv_dist"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Медиана MAPE (25-й квантиль)", f"{cv_dist['med_p25']:.2f}%")
    c2.metric("Медиана MAPE (50-й, центр)", f"{cv_dist['med_p50']:.2f}%")
    c3.metric("Медиана MAPE (75-й квантиль)", f"{cv_dist['med_p75']:.2f}%")
    c4.metric("Среднее MAPE (50-й квантиль)", f"{cv_dist['mean_p50']:.2f}%")

st.markdown("---")
# --- АСТРОФИЗИЧЕСКИЕ БЕНЧМАРКИ ДЛЯ v3 (chi2_red, AIC, BIC, RAR, BTFR + MOND & NFW) ---
st.markdown("#### 🔭 Астрофизические бенчмарки (валидационная выборка SPARC)")

sigma_sys = st.slider(
    "Систематическая погрешность барионной модели σ_sys (км/с, в квадратуре к errV):",
    min_value=0.0, max_value=15.0, value=7.0, step=0.5,
    help="Учитывает некруговые движения газа, бары и вариации M/L при фиксированных D и i (стандарт Li et al. 2020: 5–10 км/с)."
)

bench_all = calculate_astrophysical_benchmarks(
    SPARC_DATABASE, calibration_galaxy, final_params, alpha,
    get_exact_sparc_data, model_velocity_knudsen, quality_filter=None, k_global=2, sigma_sys=sigma_sys
)
bench_q1 = calculate_astrophysical_benchmarks(
    SPARC_DATABASE, calibration_galaxy, final_params, alpha,
    get_exact_sparc_data, model_velocity_knudsen, quality_filter=1, k_global=2, sigma_sys=sigma_sys
)


if bench_all:
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric(
        f"Медиана χ²_red (σ_sys={sigma_sys:.1f})",
        f"{bench_all['median_chi2_sys_red']:.2f}",
        f"MOND: {bench_all['median_chi2_mond_red']:.2f} | NFW: {bench_all['median_chi2_nfw_red']:.2f}"
    )
    b2.metric(
        "Медиана χ²_red (чистый errV)",
        f"{bench_all['median_chi2_red']:.2f}",
        f"Q=1: {bench_q1['median_chi2_red']:.2f}" if bench_q1 else None
    )
    b3.metric(
        "RAR разброс σ (dex)",
        f"{bench_all['rar_scatter_dex']:.3f}",
        f"MOND: {bench_all['rar_scatter_mond_dex']:.3f} | NFW: {bench_all['rar_scatter_nfw_dex']:.3f}"
    )
    b4.metric("BTFR разброс V (dex)", f"{bench_all['btfr_v_scatter_dex']:.3f}")
    b5.metric("Выигрыш ΔBIC по сложности vs ΛCDM", f"+{bench_all['delta_bic_complexity_vs_cdm']:.0f}", f"k={bench_all['k_model']} против {bench_all['k_cdm']}")

    with st.expander("📈 Показать диаграмму RAR (с кривыми MOND и NFW) и гистограмму χ²_red", expanded=True):
        col_rar, col_hist = st.columns(2)
        with col_rar:
            fig_rar = go.Figure()
            # Наблюдения SPARC
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_obs"],
                mode='markers', name='SPARC (наблюдения)',
                marker=dict(color='rgba(0,0,0,0.22)', size=4)
            ))
            # NFW (ΛCDM без подгонки)
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_nfw"],
                mode='markers', name=f"NFW (σ={bench_all['rar_scatter_nfw_dex']:.3f} dex)",
                marker=dict(color='rgba(160,80,220,0.35)', size=4)
            ))
            # Классический MOND
            sort_idx = np.argsort(bench_all["log_g_bar"])
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"][sort_idx], y=bench_all["log_g_mond"][sort_idx],
                mode='lines', name=f"MOND RAR (σ={bench_all['rar_scatter_mond_dex']:.3f} dex)",
                line=dict(color='green', width=2.2)
            ))
            # Наша модель (Максвелл-Кнудсен)
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_mod"],
                mode='markers', name=f"Вакуум (σ={bench_all['rar_scatter_dex']:.3f} dex)",
                marker=dict(color='rgba(255,40,40,0.45)', size=4)
            ))
            # Линия Ньютона 1:1
            g_line = np.linspace(np.min(bench_all["log_g_bar"]), np.max(bench_all["log_g_bar"]), 100)
            fig_rar.add_trace(go.Scatter(
                x=g_line, y=g_line, mode='lines', name='1:1 (Ньютон)',
                line=dict(color='blue', dash='dash', width=1.5)
            ))
            fig_rar.update_layout(
                title="RAR: Вакуум против MOND и NFW",
                xaxis_title="log10(g_bar) [км²/с²/кпк]",
                yaxis_title="log10(g_obs / g_mod) [км²/с²/кпк]",
                height=400, margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.7)")
            )
            st.plotly_chart(fig_rar, use_container_width=True)

        with col_hist:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=np.clip(bench_all["chi2_sys_red_array"], 0, 15),
                nbinsx=30, name=f'С учётом σ_sys={sigma_sys:.1f} км/с',
                marker_color='#2E8B57', opacity=0.75
            ))
            fig_hist.add_trace(go.Histogram(
                x=np.clip(bench_all["chi2_red_array"], 0, 15),
                nbinsx=30, name='Только формальный errV',
                marker_color='#4F8BF9', opacity=0.55
            ))
            fig_hist.update_layout(
                barmode='overlay',
                title=f"Распределение χ²_red (медиана = {bench_all['median_chi2_sys_red']:.2f} против {bench_all['median_chi2_red']:.2f})",
                xaxis_title="χ²_red (обрезано на 15)",
                yaxis_title="Число галактик",
                height=400, margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99, bgcolor="rgba(255,255,255,0.7)")
            )
            st.plotly_chart(fig_hist, use_container_width=True)
st.markdown("---")

# --- 4.5. СТАДИЯ 4: 1D-СКАН ПО ПОКАЗАТЕЛЮ УПРОЧНЕНИЯ alpha ---
with st.expander("🧪 Стадия 4: 1D-скан по alpha (при фиксированном пороге Швингера lambda_0)", expanded=False):
    st.caption("Проверяет зависимость точности от alpha ∈ [0.00, 0.25] с перекалибровкой (k_shear, rho_nfm) на опорной галактике.")
    sc1, sc2 = st.columns([3, 1])
    n_pts_scan = sc1.select_slider("Число точек сетки alpha:", options=[6, 11, 26], value=11)
    run_scan = sc2.button("🚀 Запустить скан alpha", use_container_width=True)

    @st.cache_data
    def get_cached_stage4_scan(_db, cal_g, n_pts, s_sys):
        a_grid = np.linspace(0.0, 0.25, n_pts)
        return scan_stage4_alpha(
            _db, cal_g, a_grid,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters, sigma_sys=s_sys
        )

    if run_scan or "scan_s4_done" in st.session_state:
        st.session_state["scan_s4_done"] = True
        s4 = get_cached_stage4_scan(SPARC_DATABASE, calibration_galaxy, n_pts_scan, sigma_sys)
        a_arr = s4["alpha_grid"]

        c_l, c_r = st.columns(2)
        with c_l:
            fig_s4_mape = go.Figure()
            fig_s4_mape.add_trace(go.Scatter(x=a_arr, y=s4["mape_med"], mode='lines+markers', name='Медиана MAPE (все 174, %)'))
            fig_s4_mape.add_trace(go.Scatter(x=a_arr, y=s4["mape_mean"], mode='lines+markers', name='Среднее MAPE (все 174, %)'))
            fig_s4_mape.add_trace(go.Scatter(x=a_arr, y=s4["dwarf_mape"], mode='lines+markers', name='Медиана MAPE карликов (<80 км/с, %)'))
            fig_s4_mape.update_layout(title="MAPE (%) от показателя alpha", xaxis_title="alpha", yaxis_title="MAPE (%)", height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_s4_mape, use_container_width=True)

        with c_r:
            fig_s4_rar = make_subplots(specs=[[{"secondary_y": True}]])
            fig_s4_rar.add_trace(go.Scatter(x=a_arr, y=s4["rar_dex"], mode='lines+markers', name='RAR σ (dex)', line=dict(color='crimson')), secondary_y=False)
            fig_s4_rar.add_trace(go.Scatter(x=a_arr, y=s4["total_chi2"], mode='lines+markers', name='Суммарный χ²', line=dict(color='royalblue', dash='dash')), secondary_y=True)
            fig_s4_rar.update_layout(title="RAR σ (dex) и суммарный χ² от alpha", xaxis_title="alpha", height=360, margin=dict(l=10, r=10, t=40, b=10))
            fig_s4_rar.update_yaxes(title_text="RAR σ (dex)", secondary_y=False)
            fig_s4_rar.update_yaxes(title_text="Суммарный χ²", secondary_y=True)
            st.plotly_chart(fig_s4_rar, use_container_width=True)

        best_i = int(np.argmin(s4["mape_med"]))
        d_chi2 = float(s4["total_chi2"][0] - s4["total_chi2"][best_i])
        st.info(
            f"**Минимум медианы MAPE:** α = {a_arr[best_i]:.3f} → Median MAPE = {s4['mape_med'][best_i]:.2f}% "
            f"(против {s4['mape_med'][0]:.2f}% при α=0), Mean MAPE = {s4['mape_mean'][best_i]:.2f}%, "
            f"Карлики = {s4['dwarf_mape'][best_i]:.2f}%, RAR = {s4['rar_dex'][best_i]:.3f} dex, "
            f"Δχ² = {d_chi2:+.1f} (порог BIC > +8.1), k_shear = {s4['kshear'][best_i]:.4f}, rho_nfm = {s4['rho_nfm'][best_i]:.4e}."
        )

st.markdown("---")

# --- 4.6. 1D-СКАН ПО ПЛОТНОСТИ СРЕДЫ rho_nfm (КОСМОЛОГИЧЕСКИЙ ТЕСТ, 1 ПАРАМЕТР k_shear) ---
with st.expander("🌌 Тест космологической плотности: 1D-скан по rho_nfm (от ρ_DM = 3.6e-8 до 2e-4)", expanded=False):
    st.caption("Фиксирует плотность среды rho_nfm и калибрует только один параметр k_shear на опорной галактике.")
    rc1, rc2 = st.columns([3, 1])
    n_pts_rho = rc1.select_slider("Число точек логарифмической сетки rho_nfm:", options=[11, 21, 31], value=21)
    run_rho_scan = rc2.button("🚀 Запустить скан плотности", use_container_width=True)

    @st.cache_data
    def get_cached_rho_scan(_db, cal_g, n_pts, alp_val, s_sys):
        r_grid = np.geomspace(1e-8, 2e-4, n_pts)
        return scan_rho_sensitivity(
            _db, cal_g, r_grid, alp_val,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters, sigma_sys=s_sys
        )

    if run_rho_scan or "scan_rho_done" in st.session_state:
        st.session_state["scan_rho_done"] = True
        sr = get_cached_rho_scan(SPARC_DATABASE, calibration_galaxy, n_pts_rho, alpha, sigma_sys)
        r_arr = sr["rho_grid"]

        rl, rr = st.columns(2)
        with rl:
            fig_r_mape = go.Figure()
            fig_r_mape.add_trace(go.Scatter(x=r_arr, y=sr["mape_med"], mode='lines+markers', name='Медиана MAPE (все 174, %)'))
            fig_r_mape.add_trace(go.Scatter(x=r_arr, y=sr["mape_mean"], mode='lines+markers', name='Среднее MAPE (все 174, %)'))
            fig_r_mape.add_trace(go.Scatter(x=r_arr, y=sr["dwarf_mape"], mode='lines+markers', name='Медиана MAPE карликов (<80 км/с, %)'))
            fig_r_mape.add_vline(x=3.6e-8, line_dash="dash", line_color="limegreen", annotation_text="ρ_DM (3.6e-8)")
            fig_r_mape.update_xaxes(type="log", title_text="rho_nfm [10^9 M_sun / кпк^3]")
            fig_r_mape.update_layout(title="MAPE (%) от плотности rho_nfm", yaxis_title="MAPE (%)", height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_r_mape, use_container_width=True)

        with rr:
            fig_r_rar = make_subplots(specs=[[{"secondary_y": True}]])
            fig_r_rar.add_trace(go.Scatter(x=r_arr, y=sr["rar_dex"], mode='lines+markers', name='RAR σ (dex)', line=dict(color='crimson')), secondary_y=False)
            fig_r_rar.add_trace(go.Scatter(x=r_arr, y=sr["total_chi2"], mode='lines+markers', name='Суммарный χ²', line=dict(color='royalblue', dash='dash')), secondary_y=True)
            fig_r_rar.add_vline(x=3.6e-8, line_dash="dash", line_color="limegreen", annotation_text="ρ_DM (3.6e-8)")
            fig_r_rar.update_xaxes(type="log", title_text="rho_nfm [10^9 M_sun / кпк^3]")
            fig_r_rar.update_layout(title="RAR σ (dex) и суммарный χ² от rho_nfm", height=360, margin=dict(l=10, r=10, t=40, b=10))
            fig_r_rar.update_yaxes(title_text="RAR σ (dex)", secondary_y=False)
            fig_r_rar.update_yaxes(title_text="Суммарный χ²", secondary_y=True)
            st.plotly_chart(fig_r_rar, use_container_width=True)

        idx_dm = int(np.argmin(np.abs(r_arr - 3.6e-8)))
        idx_opt = int(np.argmin(sr["mape_med"]))
        st.info(
            f"**В точке космологической тёмной материи (ρ_DM ≈ {r_arr[idx_dm]:.2e}):** "
            f"Median MAPE = {sr['mape_med'][idx_dm]:.2f}%, Mean MAPE = {sr['mape_mean'][idx_dm]:.2f}%, "
            f"Карлики = {sr['dwarf_mape'][idx_dm]:.2f}%, RAR = {sr['rar_dex'][idx_dm]:.3f} dex, "
            f"χ² = {sr['total_chi2'][idx_dm]:.0f}, k_shear = {sr['kshear'][idx_dm]:.4f}.\n\n"
            f"**Глобальный минимум медианы MAPE по сетке (ρ = {r_arr[idx_opt]:.2e}):** "
            f"Median MAPE = {sr['mape_med'][idx_opt]:.2f}%, Карлики = {sr['dwarf_mape'][idx_opt]:.2f}%, "
            f"RAR = {sr['rar_dex'][idx_opt]:.3f} dex, χ² = {sr['total_chi2'][idx_opt]:.0f}, k_shear = {sr['kshear'][idx_opt]:.4f}."
        )

st.markdown("---")

# --- 4.7. 1D-СКАН ПО ПОРОГУ ПЕРЕХОДА lambda_0 ВОКРУГ ПРЕДЕЛА ШВИНГЕРА ---
with st.expander("⚡ Тест порога Швингера: 1D-скан по lambda_0 (от 3e-6 до 3e-4)", expanded=False):
    st.caption("Проверяет чувствительность модели к порогу перехода lambda_0 вокруг теоретического предела Швингера (3.19e-5).")
    lc1, lc2 = st.columns([3, 1])
    n_pts_lam = lc1.select_slider("Число точек логарифмической сетки lambda_0:", options=[11, 21, 31], value=21)
    run_lam_scan = lc2.button("🚀 Запустить скан lambda_0", use_container_width=True)

    @st.cache_data
    def get_cached_lam_scan(_db, cal_g, n_pts, alp_val, s_sys):
        l_grid = np.geomspace(3e-6, 3e-4, n_pts)
        return scan_lambda_sensitivity(
            _db, cal_g, l_grid, alp_val,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters, sigma_sys=s_sys
        )

    if run_lam_scan or "scan_lam_done" in st.session_state:
        st.session_state["scan_lam_done"] = True
        sl = get_cached_lam_scan(SPARC_DATABASE, calibration_galaxy, n_pts_lam, alpha, sigma_sys)
        l_arr = sl["lambda_grid"]

        ll, lr = st.columns(2)
        with ll:
            fig_l_mape = go.Figure()
            fig_l_mape.add_trace(go.Scatter(x=l_arr, y=sl["mape_med"], mode='lines+markers', name='Медиана MAPE (все 174, %)'))
            fig_l_mape.add_trace(go.Scatter(x=l_arr, y=sl["mape_mean"], mode='lines+markers', name='Среднее MAPE (все 174, %)'))
            fig_l_mape.add_trace(go.Scatter(x=l_arr, y=sl["dwarf_mape"], mode='lines+markers', name='Медиана MAPE карликов (<80 км/с, %)'))
            fig_l_mape.add_vline(x=float(LAMBDA_0_SCHWINGER), line_dash="dash", line_color="gold", annotation_text="λ_Sch (3.19e-5)")
            fig_l_mape.update_xaxes(type="log", title_text="lambda_0 [10^9 M_sun / кпк^2]")
            fig_l_mape.update_layout(title="MAPE (%) от порога lambda_0", yaxis_title="MAPE (%)", height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_l_mape, use_container_width=True)

        with lr:
            fig_l_rar = make_subplots(specs=[[{"secondary_y": True}]])
            fig_l_rar.add_trace(go.Scatter(x=l_arr, y=sl["rar_dex"], mode='lines+markers', name='RAR σ (dex)', line=dict(color='crimson')), secondary_y=False)
            fig_l_rar.add_trace(go.Scatter(x=l_arr, y=sl["total_chi2"], mode='lines+markers', name='Суммарный χ²', line=dict(color='royalblue', dash='dash')), secondary_y=True)
            fig_l_rar.add_vline(x=float(LAMBDA_0_SCHWINGER), line_dash="dash", line_color="gold", annotation_text="λ_Sch (3.19e-5)")
            fig_l_rar.update_xaxes(type="log", title_text="lambda_0 [10^9 M_sun / кпк^2]")
            fig_l_rar.update_layout(title="RAR σ (dex) и суммарный χ² от lambda_0", height=360, margin=dict(l=10, r=10, t=40, b=10))
            fig_l_rar.update_yaxes(title_text="RAR σ (dex)", secondary_y=False)
            fig_l_rar.update_yaxes(title_text="Суммарный χ²", secondary_y=True)
            st.plotly_chart(fig_l_rar, use_container_width=True)

        idx_sch = int(np.argmin(np.abs(l_arr - float(LAMBDA_0_SCHWINGER))))
        idx_lopt = int(np.argmin(sl["mape_med"]))
        st.info(
            f"**В точке предела Швингера (λ_Sch ≈ {l_arr[idx_sch]:.2e}):** "
            f"Median MAPE = {sl['mape_med'][idx_sch]:.2f}%, Карлики = {sl['dwarf_mape'][idx_sch]:.2f}%, "
            f"RAR = {sl['rar_dex'][idx_sch]:.3f} dex, χ² = {sl['total_chi2'][idx_sch]:.0f}, "
            f"k_shear = {sl['kshear'][idx_sch]:.4f}, rho_nfm = {sl['rho_nfm'][idx_sch]:.4e}.\n\n"
            f"**Минимум медианы MAPE по сетке (λ₀ = {l_arr[idx_lopt]:.2e}):** "
            f"Median MAPE = {sl['mape_med'][idx_lopt]:.2f}%, Карлики = {sl['dwarf_mape'][idx_lopt]:.2f}%, "
            f"RAR = {sl['rar_dex'][idx_lopt]:.3f} dex, χ² = {sl['total_chi2'][idx_lopt]:.0f}."
        )


# --- 5. МАТРИЧНЫЙ ВЫВОД ВСЕХ 6 ГАЛАКТИК ---
#galaxies_list = list(SPARC_DATABASE.keys())
all_galaxies = list(SPARC_DATABASE.keys())
per_page = 20
page = st.number_input("Страница каталога (по 20 галактик):", min_value=1, max_value=int(np.ceil(len(all_galaxies) / per_page)), value=1)
galaxies_list = all_galaxies[(page - 1) * per_page : page * per_page]
#galaxies_list = list(SPARC_DATABASE.keys())[:4]  # Временный лимит на 4 графика


for row_idx in range(int(np.ceil(len(galaxies_list) / 2))):
    col1, col2 = st.columns(2)
    for col_idx, current_col in enumerate([col1, col2]):
        if (row_idx * 2 + col_idx) >= len(galaxies_list):
            break
        g_name = galaxies_list[row_idx * 2 + col_idx]
        
        R, Vobs, Vbar, M_bar, R_d, z_c, M_bh = get_exact_sparc_data(g_name)
        # Рассчитываем скорость
        V_mod = model_velocity_knudsen(final_params, R, Vbar, M_bar, R_d, z_c, M_bh, alpha)
        
        z0_profile = z_c * (1.0 + (R / R_d)**2)
        # Рассчитываем кумулятивную (накопленную) барионную массу в тоннах/массах Солнца по радиусу
        G_const_solar = 4.30091e-6 
#       accumulated_mass_g = (Vbar ** 2) * (R * 1000) / G_const_solar / 1e9
        accumulated_mass_g = (Vbar ** 2) * (R) / G_const_solar / 1e9
        Kn_profile_bh = get_combined_knudsen(lambda_0_fixed, R, M_bar, z0_profile, M_bh)
        

        mape = np.mean(np.abs((Vobs - V_mod) / Vobs)) * 100
        
        with current_col:
            if g_name == calibration_galaxy:
                st.markdown(f"### 🌌 {g_name} 👑 <span style='color:#FFD700; font-size:14px; font-weight:bold;'>[ ОПОРНАЯ ГАЛАКТИКА КАЛИБРОВКИ ]</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"### 🌌 {g_name}")
            
            st.info(f"MAPE: {mape:.2f}%")
            
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.07, specs=[[{"secondary_y": False}], [{"secondary_y": True}]])

            fig.add_trace(go.Scatter(x=R, y=Vobs, mode='markers', name='SPARC', marker=dict(color='yellow', size=7)), row=1, col=1)
            fig.add_trace(go.Scatter(x=R, y=Vbar, mode='lines', name='Baryons', line=dict(color='blue', dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=R, y=V_mod, mode='lines', name='Model', line=dict(color='red', width=2.5)), row=1, col=1)
            
            fig.add_trace(go.Scatter(x=R, y=Kn_profile_bh, mode='lines', name='Kn', line=dict(color='orange', width=1.5)), row=2, col=1, secondary_y=False)

            fig.update_layout(height=450, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
            fig.update_yaxes(title_text="Kn / M_bar", type="log", row=2, col=1, secondary_y=False)

            fig.update_yaxes(title_text="Kn", type="log", row=2, col=1)

            # --- НАША НОВАЯ СТРОКА НАСТРОЙКИ ПРАВОЙ ОСИ ДЛЯ ТОЛЩИНЫ ДИСКА ---
# Локальная привязка и калибровка правой линейной оси y3 для толщины текущей галактики

        # Направляем фиолетовый пунктир строго на правую независимую ось нижнего подграфика
            fig.add_trace(go.Scatter(x=R, y=z0_profile, mode='lines', name='z0 Profile', line=dict(color='violet', width=1.7, dash='dot')), row=2, col=1, secondary_y=True)
        # Явно переименовываем текстовый ярлык правой вертикальной оси на нижнем этаже карточки
            fig.update_yaxes(title_text="z0 (kpc)", secondary_y=True, row=2, col=1)

            # Яркая голубая линия накопленной барионной массы на нижнем этаже
            fig.add_trace(go.Scatter(x=R, y=accumulated_mass_g, mode='lines', name='M_bar(R)', line=dict(color='cyan', width=2)), row=2, col=1)

            fig.update_xaxes(title_text="R (kpc)", row=2, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
