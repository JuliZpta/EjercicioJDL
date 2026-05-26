"""
NIVEL 1 - FUSION DE CARACTERISTICAS Y ESTIMACION DE ENTIDADES
==============================================================
Objetivo: transformar los datos crudos en indicadores normalizados
y caracteristicas utiles para los niveles superiores del modelo JDL.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import SEED, RAW_DIR, PROCESSED_DIR, DELPHI_DIR, STREAMING_PARAMS
from utils import guardar_csv, cargar_csv, calcular_estadisticas, normalizar_minmax

np.random.seed(SEED)


def cargar_datos_nivel0():
    """Carga los datos procesados del nivel 0."""
    ruta = PROCESSED_DIR / "datos_nivel0.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontro {ruta}. Ejecute nivel0_datos.py primero.")
    df = pd.read_csv(ruta)
    print(f"✓ Datos Nivel 0 cargados: {len(df)} registros")
    return df


def cargar_pesos_delphi():
    """Carga los pesos del Delphi para I_QoS."""
    ruta = DELPHI_DIR / "pesos_delphi_iqos.csv"
    if ruta.exists():
        pesos = pd.read_csv(ruta).iloc[0]
        return {"w1": pesos["w1_tasa_desc"], "w2": pesos["w2_uso_bw"], "w3": pesos["w3_latencia"]}
    # Valores por defecto derivados del Delphi
    return {"w1": 0.325, "w2": 0.368, "w3": 0.307}


def construir_indicadores(df):
    """
    Construye los indicadores normalizados del nivel 1.
    
    Indicadores:
    - I_uso_BW: indice de utilizacion del ancho de banda (0-1)
    - I_saturacion: indice de saturacion de capacidad de usuarios (0-1)
    - I_tasa_desc: tasa de desconexion (0-1)
    - I_latencia: presion de latencia (0-1)
    - I_QoS: indice compuesto de calidad de servicio
    
    Args:
        df: DataFrame con datos sinteticos del nivel 0
    
    Returns:
        DataFrame con indicadores agregados
    """
    print("\n--- Construyendo Indicadores Normalizados ---")

    b_max = STREAMING_PARAMS["bw_max_mbps"]
    u_max = STREAMING_PARAMS["max_users"]
    latencia_umbral = STREAMING_PARAMS["umbral_latencia_ms"]
    pesos = cargar_pesos_delphi()

    # Indicador 1: Uso de ancho de banda (0-1)
    df["I_uso_BW"] = np.clip(df["bw_utilizado_mbps"] / b_max, 0, 1)

    # Indicador 2: Saturacion de usuarios (0-1)
    df["I_saturacion"] = np.clip(df["usuarios_conectados"] / u_max, 0, 1)

    # Indicador 3: Tasa de desconexion (0-1)
    # Acumulado: desconectados hasta el momento / totales hasta el momento
    totales_cum = np.arange(1, len(df) + 1)
    desc_cum = df["desconectado"].cumsum()
    df["I_tasa_desc"] = desc_cum / totales_cum

    # Indicador 4: Presion de latencia (0-1)
    df["I_latencia"] = np.clip(df["latencia_ms"] / latencia_umbral, 0, 1)

    # Indicador 5: I_QoS compuesto (0-1, 1 = mejor calidad)
    w1, w2, w3 = pesos["w1"], pesos["w2"], pesos["w3"]
    df["I_QoS"] = np.clip(
        1 - (w1 * df["I_tasa_desc"] + w2 * df["I_uso_BW"] + w3 * df["I_latencia"]),
        0, 1
    )

    print(f"  I_uso_BW:      media={df['I_uso_BW'].mean():.3f}, "
          f"min={df['I_uso_BW'].min():.3f}, max={df['I_uso_BW'].max():.3f}")
    print(f"  I_saturacion:  media={df['I_saturacion'].mean():.3f}, "
          f"min={df['I_saturacion'].min():.3f}, max={df['I_saturacion'].max():.3f}")
    print(f"  I_tasa_desc:   media={df['I_tasa_desc'].mean():.3f}, "
          f"min={df['I_tasa_desc'].min():.3f}, max={df['I_tasa_desc'].max():.3f}")
    print(f"  I_latencia:    media={df['I_latencia'].mean():.3f}, "
          f"min={df['I_latencia'].min():.3f}, max={df['I_latencia'].max():.3f}")
    print(f"  I_QoS:         media={df['I_QoS'].mean():.3f}, "
          f"min={df['I_QoS'].min():.3f}, max={df['I_QoS'].max():.3f}")
    print(f"  Pesos Delphi:  w1={w1:.3f}, w2={w2:.3f}, w3={w3:.3f}")

    return df


def matriz_correlacion(df, columnas=None):
    """
    Construye y analiza la matriz de correlacion de Pearson.
    
    Args:
        df: DataFrame con indicadores
        columnas: Columnas a incluir (None = todas las numericas)
    
    Returns:
        DataFrame con matriz de correlacion
    """
    print("\n--- Matriz de Correlacion de Pearson ---")

    if columnas is None:
        columnas = [
            "I_uso_BW", "I_saturacion", "I_tasa_desc",
            "I_latencia", "I_QoS", "usuarios_conectados",
            "bw_utilizado_mbps", "duracion_sesion_min",
            "velocidad_descarga_usuario_mbps", "latencia_ms"
        ]

    cols_disponibles = [c for c in columnas if c in df.columns]
    corr_matrix = df[cols_disponibles].corr(method="pearson")

    print("\nCorrelaciones con I_QoS (variable objetivo):")
    if "I_QoS" in corr_matrix.columns:
        qos_corr = corr_matrix["I_QoS"].drop("I_QoS").sort_values(ascending=False)
        for var, val in qos_corr.items():
            print(f"  {var:<35} r = {val:+.3f}")

    return corr_matrix


def seleccion_variables(corr_matrix):
    """
    Realiza la seleccion de variables combinando criterio estadistico
    (correlacion con I_QoS) y criterio experto (Delphi).
    
    Args:
        corr_matrix: Matriz de correlacion
    
    Returns:
        Tuple (variables_seleccionadas, justificacion_df)
    """
    print("\n--- Seleccion de Variables ---")

    # Cargar consenso Delphi para justificacion
    delphi_path = DELPHI_DIR / "delphi_consenso.csv"
    if delphi_path.exists():
        delphi = pd.read_csv(delphi_path)
    else:
        delphi = None

    if "I_QoS" in corr_matrix.columns:
        qos_corr = corr_matrix["I_QoS"].drop("I_QoS").abs().sort_values(ascending=False)
    else:
        qos_corr = pd.Series(dtype=float)

    # Mapeo de variables del modelo a variables Delphi
    mapeo_delphi = {
        "I_uso_BW": "ancho_banda_utilizado",
        "I_saturacion": "usuarios_simultaneos",
        "I_tasa_desc": "tasa_desconexiones_forzadas",
        "I_latencia": "latencia_red",
        "bw_utilizado_mbps": "ancho_banda_utilizado",
        "usuarios_conectados": "usuarios_simultaneos",
        "duracion_sesion_min": "duracion_promedio_sesion",
        "velocidad_descarga_usuario_mbps": "throughput_usuarios",
        "latencia_ms": "latencia_red",
    }

    justificaciones = []
    print(f"\n{'Variable':<30} {'|r|(I_QoS)':>10} {'Peso Delphi':>12} {'Seleccionada'}")
    print("-" * 70)

    variables_seleccionadas = []
    for var in qos_corr.index:
        r_abs = qos_corr[var]
        var_delphi = mapeo_delphi.get(var, "")
        peso_delphi = None

        if delphi is not None and var_delphi:
            match = delphi[delphi["variable"] == var_delphi]
            if len(match) > 0:
                peso_delphi = match.iloc[0]["peso_final"]

        # Criterio de seleccion: |r| > 0.3 O peso Delphi > 7
        seleccionada = r_abs > 0.3 or (peso_delphi is not None and peso_delphi > 7)
        if var not in ["I_QoS"]:
            variables_seleccionadas.append(var)

        peso_str = f"{peso_delphi:.1f}" if peso_delphi else "N/A"
        print(f"{var:<30} {r_abs:>10.3f} {peso_str:>12} {'SI' if seleccionada else 'NO'}")

        justificaciones.append({
            "variable": var,
            "correlacion_abs": round(r_abs, 3),
            "var_delphi": var_delphi,
            "peso_delphi": peso_delphi if peso_delphi else None,
            "seleccionada": seleccionada,
            "justificacion_estadistica": (
                f"Correlacion significativa con I_QoS (|r|={r_abs:.3f})"
                if r_abs > 0.3 else
                f"Correlacion debil con I_QoS (|r|={r_abs:.3f})"
            ),
            "justificacion_experta": (
                f"Alta prioridad segun panel Delphi (peso={peso_delphi:.1f})"
                if peso_delphi and peso_delphi > 7 else
                "Prioridad moderada o baja segun panel Delphi"
            )
        })

    jdf = pd.DataFrame(justificaciones)
    guardar_csv(jdf, "seleccion_variables_nivel1.csv", PROCESSED_DIR)

    return variables_seleccionadas, jdf


def analisis_pca(df):
    """
    Realiza analisis de componentes principales (PCA) complementario.
    
    Args:
        df: DataFrame con indicadores
    
    Returns:
        Tuple (pca, varianza_explicada, componentes_df)
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    print("\n--- Analisis PCA (Componentes Principales) ---")

    columnas_pca = [
        "I_uso_BW", "I_saturacion", "I_tasa_desc",
        "I_latencia", "duracion_sesion_min",
        "velocidad_descarga_usuario_mbps"
    ]
    cols_disp = [c for c in columnas_pca if c in df.columns]

    X = df[cols_disp].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=min(len(cols_disp), 5))
    pca.fit(X_scaled)

    varianza = pca.explained_variance_ratio_
    varianza_acum = np.cumsum(varianza)

    print("\nVarianza explicada por componente:")
    for i, (v, va) in enumerate(zip(varianza, varianza_acum)):
        print(f"  PC{i+1}: {v*100:.1f}% (acumulado: {va*100:.1f}%)")

    # Componentes principales
    componentes = pd.DataFrame(
        pca.components_.T,
        index=cols_disp,
        columns=[f"PC{i+1}" for i in range(len(varianza))]
    )
    print("\nCargas de los componentes principales:")
    print(componentes.to_string())

    return pca, varianza_acum, componentes


def entrenar_modelos_baseline(df):
    """
    Entrena modelos baseline para predecir I_QoS.
    - Regresion Lineal Multiple
    - Random Forest Regressor
    
    Args:
        df: DataFrame con indicadores
    
    Returns:
        Tuple (resultados_df, modelo_rf, modelo_lr)
    """
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    print("\n--- Modelos Predictivos Baseline ---")

    X_cols = ["I_uso_BW", "I_saturacion", "I_tasa_desc", "I_latencia",
              "usuarios_conectados", "bw_utilizado_mbps"]

    X = df[X_cols].dropna()
    y = df.loc[X.index, "I_QoS"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    resultados = []

    # Modelo 1: Regresion Lineal Multiple
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    r2_lr = r2_score(y_test, y_pred_lr)

    # Cross-validation
    cv_lr = cross_val_score(lr, X, y, cv=5, scoring='r2')

    print(f"\nRegresion Lineal Multiple:")
    print(f"  MAE:  {mae_lr:.4f}")
    print(f"  RMSE: {rmse_lr:.4f}")
    print(f"  R2:   {r2_lr:.4f}")
    print(f"  R2 CV (5-fold): {cv_lr.mean():.4f} +/- {cv_lr.std():.4f}")

    resultados.append({
        "modelo": "Regresion Lineal",
        "mae": round(mae_lr, 4),
        "rmse": round(rmse_lr, 4),
        "r2": round(r2_lr, 4),
        "r2_cv_mean": round(cv_lr.mean(), 4),
        "r2_cv_std": round(cv_lr.std(), 4)
    })

    # Modelo 2: Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    r2_rf = r2_score(y_test, y_pred_rf)

    cv_rf = cross_val_score(rf, X, y, cv=5, scoring='r2')

    print(f"\nRandom Forest Regressor:")
    print(f"  MAE:  {mae_rf:.4f}")
    print(f"  RMSE: {rmse_rf:.4f}")
    print(f"  R2:   {r2_rf:.4f}")
    print(f"  R2 CV (5-fold): {cv_rf.mean():.4f} +/- {cv_rf.std():.4f}")

    resultados.append({
        "modelo": "Random Forest",
        "mae": round(mae_rf, 4),
        "rmse": round(rmse_rf, 4),
        "r2": round(r2_rf, 4),
        "r2_cv_mean": round(cv_rf.mean(), 4),
        "r2_cv_std": round(cv_rf.std(), 4)
    })

    resultados_df = pd.DataFrame(resultados)
    guardar_csv(resultados_df, "modelos_baseline_nivel1.csv", PROCESSED_DIR)

    # Importancia de variables del Random Forest
    importancia = pd.DataFrame({
        "variable": X_cols,
        "importancia": rf.feature_importances_
    }).sort_values("importancia", ascending=False)

    print("\nImportancia de Variables (Random Forest):")
    for _, row in importancia.iterrows():
        print(f"  {row['variable']:<30} {row['importancia']:.4f}")

    return resultados_df, rf, lr


def ejecutar_nivel1():
    """
    Ejecuta todas las tareas del Nivel 1.
    """
    print("=" * 60)
    print("  NIVEL 1 - FUSION DE CARACTERISTICAS")
    print("  Arquitectura JDL de Fusion de Datos")
    print("=" * 60)

    # Cargar datos
    df = cargar_datos_nivel0()
    pesos = cargar_pesos_delphi()
    print(f"  Pesos Delphi cargados: {pesos}")

    # Paso 1: Construir indicadores normalizados
    df = construir_indicadores(df)

    # Paso 2: Matriz de correlacion
    corr_matrix = matriz_correlacion(df)

    # Paso 3: Seleccion de variables
    vars_sel, justificacion = seleccion_variables(corr_matrix)

    # Paso 4: PCA
    pca, varianza_acum, componentes = analisis_pca(df)

    # Paso 5: Modelos baseline
    resultados, modelo_rf, modelo_lr = entrenar_modelos_baseline(df)

    # Guardar dataframe con indicadores
    columnas_indicadores = [
        "usuario_id", "tiempo_llegada_min", "hora_dia",
        "tipo_conexion", "calidad_video", "bw_requerido_mbps",
        "I_uso_BW", "I_saturacion", "I_tasa_desc",
        "I_latencia", "I_QoS",
        "usuarios_conectados", "bw_utilizado_mbps",
        "latencia_ms", "duracion_sesion_min", "desconectado"
    ]
    cols_disp = [c for c in columnas_indicadores if c in df.columns]
    guardar_csv(df[cols_disp], "indicadores_nivel1.csv", PROCESSED_DIR)

    print("\n" + "=" * 60)
    print("  NIVEL 1 COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    print(f"  Indicadores construidos: 5")
    print(f"  Variables seleccionadas: {len(vars_sel)}")
    print(f"  Varianza explicada PCA (2 comp): {varianza_acum[1]*100:.1f}%")
    print(f"  Mejor R2 baseline: {resultados['r2'].max():.4f}")

    return {
        "df": df,
        "corr_matrix": corr_matrix,
        "pca": pca,
        "resultados": resultados,
        "modelo_rf": modelo_rf,
        "modelo_lr": modelo_lr
    }


if __name__ == "__main__":
    resultados = ejecutar_nivel1()
