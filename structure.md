# structure.md — Архитектура и справочник модулей `sparc-vacuum-model` (Paper II v2)

## 1. Назначение документа
Единый технический справочник репозитория модернизации второго препринта (`Paper II v2`, DOI v1: `10.5281/zenodo.24446953`). Фиксирует актуальную файловую структуру, сигнатуры функций, единицы измерения, потоки данных между модулями и узкие места, подлежащие рефакторингу в ходе выполнения планов `clean_plans/stage1.md` — `stage4.md`.

---

## 2. Дерево файлов репозитория

```text
shwinger_vacuum_sparc/
├── .devcontainer/                  # Конфигурация среды разработки
├── clean_plans/                    # Чистовые инженерные планы стадий модернизации (v2)
│   └── stage1.md                   # План Стадии 1 (актуальная версия)
├── plans/                          # Черновые/архивные наброски планов (stage 1..4)
├── README.md                       # Описание проекта и бенчмарки первой редакции
├── Rotmod_LTG.zip                  # Архив кинематических кривых SPARC (175 файлов *_rotmod.dat)
├── gemini_setting_prompt (19).md   # Установочный файл инструкций и правил работы для Gemini
├── requirements.txt                # Зависимости Python (numpy, scipy, streamlit, plotly)
├── sparc_to_correct.py             # Исходная сводная таблица Table1.mrt каталога SPARC (Lelli et al., 2016)
├── sparc_parser.py                 # Парсер геометрии и флага качества из sparc_to_correct.py
├── sparc_data.py                   # Сборщик словаря SPARC_DATABASE из Rotmod_LTG.zip и sparc_parser.py
├── vacuum_physics.py               # Ядро физики: число Кнудсена и модельная кривая вращения
├── vacuum_calibration.py           # Оптимизатор параметров модели по опорной галактике
├── vacuum_stats.py                 # Глобальные метрики MAPE, Leave-One-In CV, RAR/BTFR/BIC и 2D-скан
├── vacuum_groups.py                # Классификация на 4 кинематические группы (HSB, LSB, CDW, LDW)
└── streamlit_app.py                # Интерактивный веб-дашборд и отрисовка графиков Plotly
```

---

## 3. Схема потоков данных

```text
[Rotmod_LTG.zip] ──────► sparc_data.py ◄────── sparc_parser.py ◄────── [sparc_to_correct.py (Table1.mrt)]
                               │
                               ▼
                       SPARC_DATABASE (175 галактик)
                               │
                               ▼
              streamlit_app.py :: get_exact_sparc_data()
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
vacuum_calibration.py   vacuum_stats.py      vacuum_groups.py
         │                     │                     │
         └─────────────────────┼─────────────────────┘
                               ▼
                       vacuum_physics.py
```

---

## 4. Детальное описание модулей и сигнатур

### 4.1. Слой данных и парсинга
1. **`sparc_to_correct.py`** (неизменяемая база)
   * Содержит текстовую таблицу `Table1.mrt` для 175 галактик SPARC.
   * Ключевые колонки по пробелам (`parts`): `parts[0]` — имя галактики, `parts[1]` — морфологический тип Хаббла `T`, `parts[11]` — масштабная длина диска `Rdisk` (кпк), `parts[17]` — флаг качества `Q` (`1`, `2`, `3`).
2. **`sparc_parser.py`**
   * `get_galaxy_geometry_from_table(galaxy_name) -> tuple[float, float, float, int]`
   * Возвращает `(r_disk, z_c, m_bh, q_flag)`:
     * `z_c = 0.08 * r_disk` (`T <= 3`), `0.12 * r_disk` (`4 <= T <= 8`), `0.25 * r_disk` (`T >= 9`);
     * `m_bh = 0.001` для `NGC3198`, `0.0001` (`10^9 M_sun`) для остальных;
     * Фолбэк при отсутствии объекта: `(4.0, 0.35, 0.001, 3)`.
3. **`sparc_data.py`**
   * `read_galaxy_from_zip(archive_path, galaxy_name) -> tuple[np.ndarray, ...]`
     Читает `*_rotmod.dat` из `Rotmod_LTG.zip`, возвращая `(R, Vobs, errV, Vgas, Vdisk, Vbul)`.
   * При импорте собирает глобальный словарь `SPARC_DATABASE[g_name]` с ключами: `"R"`, `"Vobs"`, `"errV"`, `"Vgas"`, `"Vdisk"`, `"Vbul"`, `"R_d"`, `"z_c"`, `"Q"`, `"M_bh"`.

### 4.2. Физическое ядро и калибровка
4. **`vacuum_physics.py`**
   * `get_combined_knudsen(lambda_0, R, M_bar, z0_profile, M_bh=0.0) -> np.ndarray`
     Вычисляет барионное число Кнудсена `Kn(R) = lambda_0 / rho_torus`, где `rho_torus = (M_bar + M_bh) / (2 * pi * R * z0_profile)` в единицах `[10^9 M_sun / kpc^2]`.
   * `model_velocity_knudsen(params, R, Vbar, M_bar, R_d, z_c, M_bh, alpha) -> np.ndarray`
     * Распаковка: `k_shear, lambda_0, *_ = params` (зарезервировано место под третий параметр `rho_nfm`).
     * Константы: `G_CONST = 4.30091e-6` `[kpc * (km/s)^2 / M_sun]`, `a0_base = 3600.0 * k_shear` `[(km/s)^2 / kpc]`.
     * Возвращает `V_mod` `[km/s]`.
5. **`vacuum_calibration.py`**
   * `calibrate_vacuum_parameters(R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha, lambda_0_fixed) -> float`
     * Минимизирует L2-невязку `sum((Vobs_cal - V_pred)^2)` методом `Nelder-Mead` по скаляру `k_shear` (ограничение `k_scalar >= 1e-5`, старт `[1.0]`).
### 4.3. Статистика, бенчмарки и группы
6. **`vacuum_stats.py`**
   * `calculate_global_mape_stats(sparc_database, calibration_galaxy, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen, quality_filter=None) -> dict | None`
     Возвращает `count`, `mean`, `median`, `max_value`, `max_name`, `min_value`, `min_name`, `std` по `N - 1` галактикам (исключая `calibration_galaxy`).
   * `find_best_calibration_galaxy(sparc_database, final_params, alpha, get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters) -> str`
     Перебирает все 175 галактик как калибровочные и возвращает имя системы с минимальным средним MAPE по остальным 174.
   * `evaluate_all_calibrators_distribution(...) -> dict`
     Возвращает квартили `med_p25`, `med_p50`, `med_p75` и `mean_p50` по кросс-валидации `All-175 Leave-One-In`.
   * `calculate_astrophysical_benchmarks(..., quality_filter=None, k_global=3, sigma_sys=7.0) -> dict | None`
     Вычисляет `chi2_red` (с чистым `errV` и с квадратурным `sigma_sys`), `AIC`, `BIC`, `delta_bic_complexity_vs_cdm` (`k_cdm = 2 * valid_galaxies`), `rar_scatter_dex` (против `MOND` и безподгоночного `NFW`) и `btfr_v_scatter_dex`.
   * `scan_alpha_lambda_grid(sparc_database, calibration_galaxy, alpha_grid, lambda_grid, ...) -> dict`
     2D-скан по сетке `(alpha, lambda_0)` с предзагрузкой кэша `val_cache`.

7. **`vacuum_groups.py`**
   * `calculate_and_display_group_stats(..., quality_filter=None) -> None`
     Делит каталог на 4 группы по `max(Vobs)`: `HSB` (`>= 150`), `LSB` (`80..150`), `CDW` (`50..80`), `LDW` (`< 50` км/с), находит лучшего локального калибратора внутри каждой группы и рендерит сводку в `st.sidebar`.

### 4.4. Веб-интерфейс
8. **`streamlit_app.py`**
   * `get_exact_sparc_data(galaxy_name) -> tuple[np.ndarray, ..., float, float, float]`
     Вычисляет суммарную барионную скорость `vbar = sqrt(Vgas^2 + 0.5 * Vdisk^2 + 0.7 * Vbul^2)` и кумулятивную барионную массу `m_bar = max((vbar^2 * R) / G_const / 1e9, 1e-6)` `[10^9 M_sun]`.
   * Отрисовывает сайдбар управления, метрики `All-175 Leave-One-In`, блок бенчмарков (`RAR` и гистограмму `chi2_red`), 2D-сканер чувствительности (по кнопке `st.button`) и пагинированную галерею карточек галактик (по 20 на страницу, 2 колонки).

---

## 5. Сводная таблица единиц измерения в коде

| Величина | Обозначение в коде | Единицы измерения | Переводной множитель |
| :--- | :--- | :--- | :--- |
| Галактоцентрический радиус | `R`, `R_d`, `z_c` | `kpc` | `1 kpc = 3.08568e19 m` |
| Скорости | `Vobs`, `Vbar`, `V_mod`, `sigma_sys` | `km/s` | `1 km/s = 1e3 m/s` |
| Массы | `M_bar`, `M_bh` | `10^9 M_sun` | `10^9 M_sun = 1.98847e39 kg` |
| Гравитационная постоянная | `G_CONST` | `kpc * (km/s)^2 / M_sun` | `4.30091e-6` (`4300.91` для масс в `10^9 M_sun`) |
| Поверхностная плотность | `rho_torus`, `lambda_0` | `10^9 M_sun / kpc^2` | `1 [10^9 M_sun / kpc^2] = 2.0884 kg/m^2` |
| Объёмная плотность среды | `rho_nfm` (вводится в v2) | `10^9 M_sun / kpc^3` | `1 [10^9 M_sun / kpc^3] = 1 M_sun / pc^3 = 6.768e-17 kg/m^3` |
| Ускорения | `a_newton`, `a_eff`, `a0_base` | `(km/s)^2 / kpc` | `1 [(km/s)^2 / kpc] = 3.24078e-14 m/s^2` |

---

## 6. Технические узлы, требующие модернизации при переходе к v2

1. **Автозапуск тяжёлых циклов в `streamlit_app.py`:** вызовы `find_best_calibration_galaxy` (строка 65) и `get_cached_cv_stats` (строка 121) выполняются автоматически при старте страницы. При переходе на 2D-оптимизацию `(k_shear, rho_nfm)` их запуск должен быть переведён строго на кнопки (`st.button`) с сохранением результата в `st.session_state`.
2. **Жёсткая сборка списка `[k_shear, lambda_0]`:** в `vacuum_stats.py` (строки 65, 81, 82, 241) и `vacuum_groups.py` (строка 51) параметры пересобираются как двухэлементный список `[k_test, final_params[1]]`. При добавлении `rho_nfm` третьим элементом нужно передавать `final_params[2:]` (или кортеж `(k_test, rho_test)`).
3. **Масштабирование переменных в `vacuum_calibration.py`:** при совместной оптимизации `k_shear ~ 1e-1` и `rho_nfm ~ 1e-7..1e-4` требуется безразмерная нормировка параметров оптимизатора (`log10(rho_nfm)` или масштабный множитель `1e6`), чтобы избежать вырождения симплекса `Nelder-Mead`.
4. **Мелкий баг в `vacuum_groups.py` (строка 67):** лишняя проверка `'lowest_global_mean' in locals()` внутри цикла поиска лучшего калибратора группы.
