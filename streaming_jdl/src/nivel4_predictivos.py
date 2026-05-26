"""
NIVEL 4 - REFINAMIENTO DEL PROCESO MEDIANTE MODELOS PREDICTIVOS
================================================================
Objetivo: evaluar el desempeno del modelo construido, contrastarlo con
modelos de machine learning y proponer mejoras concretas.

Entrena modelos de regresion y clasificacion, compara FIS vs ML.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import SEED, PROCESSED_DIR
from utils import guardar_csv, cargar_csv

np.random.seed(SEED)


def cargar_datos_nivel4():
    """
    Carga y prepara el dataset combinando Nivel 2 (FIS) y Nivel 3 (Monte Carlo).
    """
    # Cargar salida FIS (Nivel 2)
    fis_path = PROCESSED_DIR / "salida_fis_nivel2.csv"
    sim_path = PROCESSED_DIR / "simulacion_nivel3.csv"

    df_fis = None
    df_sim = None

    if fis_path.exists():
        df_fis = pd.read_csv(fis_path)
        print(f"✓ FIS Nivel 2 cargado: {len(df_fis)} registros")

    if sim_path.exists():
        df_sim = pd.read_csv(sim_path)
        print(f"✓ Simulacion Nivel 3 cargada: {len(df_sim)} registros")
    else:
        raise FileNotFoundError(f"No se encontro {sim_path}")

    return df_fis, df_sim


def preparar_dataset_regresion(df_sim):
    """
    Prepara dataset para regresion (predecir QoS).
    
    Features: lambda, bw_efectivo, duracion_media, p_hd, p_4k
    Target: qos (continuo)
    """
    X_cols = ['lambda', 'bw_efectivo', 'duracion_media', 'p_hd', 'p_4k']
    y_col = 'qos'

    # Verificar columnas
    cols_disp = [c for c in X_cols if c in df_sim.columns]
    if not cols_disp:
        raise ValueError(f"Columnas no encontradas: {X_cols}")

    X = df_sim[cols_disp].dropna()
    y = df_sim.loc[X.index, y_col]

    print(f"\nDataset Regresion: {len(X)} muestras, {len(cols_disp)} features")
    print(f"  Target (QoS): mean={y.mean():.4f}, std={y.std():.4f}")

    return X, y, cols_disp


def preparar_dataset_clasificacion(df_sim):
    """
    Prepara dataset para clasificacion (predecir nivel de riesgo).
    
    Categoriza QoS en niveles de riesgo:
    - bajo: qos >= 0.7
    - medio: 0.4 <= qos < 0.7
    - alto: qos < 0.4
    """
    def cat_riesgo(qos):
        if qos >= 0.7:
            return 'bajo'
        elif qos >= 0.4:
            return 'medio'
        else:
            return 'alto'

    X_cols = ['lambda', 'bw_efectivo', 'duracion_media', 'p_hd', 'p_4k']
    cols_disp = [c for c in X_cols if c in df_sim.columns]

    X = df_sim[cols_disp].dropna()
    y = df_sim.loc[X.index, 'qos'].apply(cat_riesgo)

    print(f"\nDataset Clasificacion: {len(X)} muestras, {len(cols_disp)} features")
    for cat in ['bajo', 'medio', 'alto']:
        count = (y == cat).sum()
        print(f"  {cat}: {count} ({count/len(y)*100:.1f}%)")

    return X, y, cols_disp


def entrenar_modelos_regresion(X, y, feature_names):
    """
    Entrena modelos de regresion con validacion cruzada 5-fold.
    
    Modelos: Linear, KNN, Decision Tree, Random Forest, Gradient Boosting
    
    Returns:
        DataFrame con metricas comparativas
    """
    from sklearn.model_selection import cross_val_score, KFold
    from sklearn.linear_model import LinearRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score

    print("\n--- Entrenando Modelos de Regresion (Target: QoS) ---")

    modelos = {
        "Regresion Lineal": LinearRegression(),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=SEED),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    resultados = []

    for nombre, modelo in modelos.items():
        try:
            # Cross-validation
            mae_scores = -cross_val_score(modelo, X, y, cv=cv, scoring='neg_mean_absolute_error')
            rmse_scores = np.sqrt(-cross_val_score(modelo, X, y, cv=cv, scoring='neg_mean_squared_error'))
            r2_scores = cross_val_score(modelo, X, y, cv=cv, scoring='r2')

            resultados.append({
                "modelo": nombre,
                "tipo": "regresion",
                "mae_cv_mean": round(mae_scores.mean(), 4),
                "mae_cv_std": round(mae_scores.std(), 4),
                "rmse_cv_mean": round(rmse_scores.mean(), 4),
                "rmse_cv_std": round(rmse_scores.std(), 4),
                "r2_cv_mean": round(r2_scores.mean(), 4),
                "r2_cv_std": round(r2_scores.std(), 4),
            })

            print(f"  {nombre:<25} MAE={mae_scores.mean():.4f} "
                  f"RMSE={rmse_scores.mean():.4f} R2={r2_scores.mean():.4f}")

        except Exception as e:
            print(f"  {nombre}: Error - {e}")

    resultados_df = pd.DataFrame(resultados)
    guardar_csv(resultados_df, "modelos_regresion_nivel4.csv", PROCESSED_DIR)

    # Entrenar el mejor modelo con todos los datos para feature importance
    mejor_modelo = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    mejor_modelo.fit(X, y)

    return resultados_df, mejor_modelo


def entrenar_modelos_clasificacion(X, y, feature_names):
    """
    Entrena modelos de clasificacion con validacion cruzada 5-fold.
    
    Modelos: Decision Tree, Random Forest, Gradient Boosting
    
    Returns:
        DataFrame con metricas comparativas
    """
    from sklearn.model_selection import cross_val_score, KFold
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score
    from sklearn.preprocessing import LabelEncoder

    print("\n--- Entrenando Modelos de Clasificacion (Target: Nivel Riesgo) ---")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    modelos = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    resultados = []

    for nombre, modelo in modelos.items():
        try:
            acc = cross_val_score(modelo, X, y_encoded, cv=cv, scoring='accuracy')
            f1 = cross_val_score(modelo, X, y_encoded, cv=cv, scoring='f1_macro')

            resultados.append({
                "modelo": nombre,
                "tipo": "clasificacion",
                "accuracy_cv_mean": round(acc.mean(), 4),
                "accuracy_cv_std": round(acc.std(), 4),
                "f1_macro_cv_mean": round(f1.mean(), 4),
                "f1_macro_cv_std": round(f1.std(), 4),
            })

            print(f"  {nombre:<25} Acc={acc.mean():.4f} F1-macro={f1.mean():.4f}")

        except Exception as e:
            print(f"  {nombre}: Error - {e}")

    resultados_df = pd.DataFrame(resultados)
    guardar_csv(resultados_df, "modelos_clasificacion_nivel4.csv", PROCESSED_DIR)

    return resultados_df


def calcular_feature_importance(modelo_rf, feature_names):
    """
    Calcula importancia de variables con Random Forest y Permutation Importance.
    
    Returns:
        DataFrame con importancias
    """
    print("\n--- Importancia de Variables ---")

    if hasattr(modelo_rf, 'feature_importances_'):
        importancia = pd.DataFrame({
            "variable": feature_names,
            "rf_importance": modelo_rf.feature_importances_
        }).sort_values("rf_importance", ascending=False)

        print("  Feature Importance (Random Forest):")
        for _, row in importancia.iterrows():
            print(f"    {row['variable']:<25} {row['rf_importance']:.4f}")

        guardar_csv(importancia, "feature_importance_nivel4.csv", PROCESSED_DIR)
        return importancia

    return None


def comparar_fis_vs_ml(df_fis, df_sim):
    """
    Compara la salida del FIS (Nivel 2) con predicciones del mejor modelo ML.
    
    Args:
        df_fis: DataFrame con salida FIS
        df_sim: DataFrame con resultados Monte Carlo
    
    Returns:
        DataFrame con comparacion
    """
    from sklearn.ensemble import RandomForestRegressor

    print("\n--- Comparacion FIS vs ML ---")

    if df_fis is None or 'nivel_riesgo_fis' not in df_fis.columns:
        print("  No se puede comparar: datos FIS no disponibles")
        return None

    # Preparar features para ML
    X_cols = ['I_uso_BW', 'I_saturacion', 'I_tasa_desc', 'I_latencia']
    cols_disp = [c for c in X_cols if c in df_fis.columns]

    if len(cols_disp) < 2:
        print("  Columnas insuficientes para comparacion")
        return None

    X = df_fis[cols_disp].dropna()
    y_fis = df_fis.loc[X.index, 'nivel_riesgo_fis']

    # Entrenar modelo ML para predecir el riesgo FIS
    modelo_ml = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    modelo_ml.fit(X, y_fis)
    y_ml = modelo_ml.predict(X)

    # Calcular metricas de comparacion
    from sklearn.metrics import mean_absolute_error, r2_score
    mae = mean_absolute_error(y_fis, y_ml)
    r2 = r2_score(y_fis, y_ml)

    print(f"  MAE entre FIS y ML: {mae:.4f}")
    print(f"  R2 entre FIS y ML:  {r2:.4f}")

    # Identificar escenarios con discrepancia > 15%
    diff_pct = np.abs(y_fis.values - y_ml) / np.maximum(y_fis.values, 0.001) * 100
    discretos = diff_pct > 15
    pct_discrepancia = discretos.mean() * 100

    print(f"\n  Registros con discrepancia > 15%: {discretos.sum()} ({pct_discrepancia:.1f}%)")

    # Analisis de casos con mayor discrepancia
    if discretos.sum() > 0:
        indices_discrepancia = np.where(discretos)[0][:5]
        print("\n  Top 5 casos con mayor discrepancia:")
        for idx in indices_discrepancia:
            print(f"    Registro {idx}: FIS={y_fis.iloc[idx]:.4f}, "
                  f"ML={y_ml[idx]:.4f}, Diff={diff_pct[idx]:.1f}%")

    # Guardar comparacion
    comparacion = pd.DataFrame({
        "fis_riesgo": y_fis.values,
        "ml_riesgo": y_ml,
        "diferencia_pct": diff_pct,
        "discrepancia_significativa": discretos
    })
    guardar_csv(comparacion, "comparacion_fis_ml_nivel4.csv", PROCESSED_DIR)

    return comparacion


def propuesta_refinamiento():
    """
    Genera propuesta de refinamiento basada en los resultados.
    """
    print("\n--- Propuesta de Refinamiento del Modelo ---")
    print()
    print("1. AJUSTE DE REGLAS DEL FIS:")
    print("   - Refinar reglas para escenarios de transicion (medio-alto)")
    print("   - Agregar reglas especificas para saturacion alta + BW medio")
    print()
    print("2. VARIABLES A AGREGAR:")
    print("   - Tiempo promedio en cola como input adicional al FIS")
    print("   - Tasa de cambio de usuarios (derivada) para anticipar saturacion")
    print("   - Hora del dia como factor de demanda ciclica")
    print()
    print("3. PARAMETROS DE SIMULACION A RECALIBRAR:")
    print("   - Ajustar lambda con datos reales por hora del dia (M-Lab)")
    print("   - Calibrar umbral de timeout en cola con datos de abandono reales")
    print("   - Incorporar estacionalidad semanal en la demanda")
    print()
    print("4. MEJORAS METODOLOGICAS:")
    print("   - Validar reglas FIS con datos historicos de plataformas reales")
    print("   - Implementar ensemble FIS + ML con pesos adaptativos")
    print("   - Agregar intervalo de confianza a las predicciones del modelo")


def ejecutar_nivel4():
    """
    Ejecuta todas las tareas del Nivel 4.
    """
    print("=" * 60)
    print("  NIVEL 4 - MODELOS PREDICTIVOS Y REFINAMIENTO")
    print("  Arquitectura JDL de Fusion de Datos")
    print("=" * 60)

    # Cargar datos
    df_fis, df_sim = cargar_datos_nivel4()

    # Regresion
    X_reg, y_reg, feature_names_reg = preparar_dataset_regresion(df_sim)
    resultados_regresion, modelo_rf = entrenar_modelos_regresion(X_reg, y_reg, feature_names_reg)

    # Clasificacion
    X_clas, y_clas, feature_names_clas = preparar_dataset_clasificacion(df_sim)
    resultados_clasificacion = entrenar_modelos_clasificacion(X_clas, y_clas, feature_names_clas)

    # Feature importance
    importancia = calcular_feature_importance(modelo_rf, feature_names_reg)

    # Comparacion FIS vs ML
    comparacion = comparar_fis_vs_ml(df_fis, df_sim)

    # Propuesta de refinamiento
    propuesta_refinamiento()

    print(f"\n{'='*60}")
    print(f"  NIVEL 4 COMPLETADO EXITOSAMENTE")
    print(f"{'='*60}")
    print(f"  Mejor R2 regresion: {resultados_regresion['r2_cv_mean'].max():.4f}")
    print(f"  Mejor F1 clasificacion: {resultados_clasificacion['f1_macro_cv_mean'].max():.4f}")

    return resultados_regresion, resultados_clasificacion


if __name__ == "__main__":
    ejecutar_nivel4()
