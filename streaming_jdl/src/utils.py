"""
Funciones auxiliares compartidas para el proyecto streaming JDL.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def asegurar_directorios():
    """Crea los directorios necesarios si no existen."""
    from config import RAW_DIR, PROCESSED_DIR, DELPHI_DIR
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DELPHI_DIR.mkdir(parents=True, exist_ok=True)


def calcular_estadisticas(df, columnas=None):
    """
    Calcula estadísticas descriptivas completas para las columnas especificadas.
    
    Args:
        df: DataFrame de pandas
        columnas: Lista de columnas a analizar (None = todas las numéricas)
    
    Returns:
        DataFrame con estadísticas descriptivas
    """
    if columnas is None:
        columnas = df.select_dtypes(include=[np.number]).columns.tolist()
    
    stats = []
    for col in columnas:
        serie = df[col].dropna()
        if len(serie) == 0:
            continue
        
        stat = {
            'variable': col,
            'count': len(serie),
            'mean': serie.mean(),
            'std': serie.std(),
            'min': serie.min(),
            'q1': serie.quantile(0.25),
            'median': serie.median(),
            'q3': serie.quantile(0.75),
            'max': serie.max(),
            'iqr': serie.quantile(0.75) - serie.quantile(0.25),
            'skewness': serie.skew(),
            'kurtosis': serie.kurtosis(),
            'cv': (serie.std() / serie.mean() * 100) if serie.mean() != 0 else np.nan
        }
        stats.append(stat)
    
    return pd.DataFrame(stats)


def detectar_outliers_iqr(serie, factor=1.5):
    """
    Detecta valores atípicos usando el método IQR.
    
    Args:
        serie: Serie de pandas
        factor: Factor multiplicador del IQR (default 1.5)
    
    Returns:
        Tuple con (mascara_outliers, limite_inferior, limite_superior)
    """
    q1 = serie.quantile(0.25)
    q3 = serie.quantile(0.75)
    iqr = q3 - q1
    limite_inf = q1 - factor * iqr
    limite_sup = q3 + factor * iqr
    outliers = (serie < limite_inf) | (serie > limite_sup)
    return outliers, limite_inf, limite_sup


def normalizar_minmax(serie, rango=(0, 1)):
    """
    Normaliza una serie al rango especificado usando Min-Max.
    
    Args:
        serie: Serie de pandas
        rango: Tupla (min, max) del rango objetivo
    
    Returns:
        Serie normalizada
    """
    min_val = serie.min()
    max_val = serie.max()
    if max_val == min_val:
        return pd.Series(rango[0], index=serie.index)
    
    normalizada = (serie - min_val) / (max_val - min_val)
    return normalizada * (rango[1] - rango[0]) + rango[0]


def calcular_cv(valores):
    """
    Calcula el coeficiente de variación.
    
    Args:
        valores: Lista o array de valores
    
    Returns:
        CV en porcentaje
    """
    valores = np.array(valores)
    media = np.mean(valores)
    if media == 0:
        return np.nan
    return (np.std(valores) / media) * 100


def verificar_consenso(cv, umbral=20):
    """
    Verifica si hay consenso según el CV.
    
    Args:
        cv: Coeficiente de variación en porcentaje
        umbral: Umbral para considerar consenso (default 20%)
    
    Returns:
        True si hay consenso (CV < umbral)
    """
    return cv < umbral


def guardar_csv(df, ruta, directorio=None, index=False):
    """
    Guarda un DataFrame en CSV con verificación.
    
    Args:
        df: DataFrame a guardar
        ruta: Nombre del archivo o ruta completa
        directorio: Directorio base (opcional)
        index: Si incluir el índice (default False)
    """
    ruta = Path(ruta)
    if directorio is not None:
        ruta = Path(directorio) / ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=index)
    print(f"✓ Guardado: {ruta} ({len(df)} filas, {len(df.columns)} columnas)")


def cargar_csv(ruta):
    """
    Carga un CSV con verificación.
    
    Args:
        ruta: Ruta del archivo
    
    Returns:
        DataFrame cargado
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {ruta}")
    
    df = pd.read_csv(ruta)
    print(f"✓ Cargado: {ruta} ({len(df)} filas, {len(df.columns)} columnas)")
    return df


def formato_numero(valor, decimales=2):
    """
    Formatea un número con decimales especificados.
    
    Args:
        valor: Número a formatear
        decimales: Cantidad de decimales
    
    Returns:
        String formateado
    """
    if pd.isna(valor):
        return "N/A"
    return f"{valor:.{decimales}f}"


def generar_resumen_calidad(df):
    """
    Genera un resumen de calidad del dataset.
    
    Args:
        df: DataFrame
    
    Returns:
        DataFrame con información de calidad por columna
    """
    resumen = []
    for col in df.columns:
        info = {
            'columna': col,
            'tipo': str(df[col].dtype),
            'no_nulos': df[col].notna().sum(),
            'nulos': df[col].isna().sum(),
            'pct_nulos': (df[col].isna().sum() / len(df)) * 100,
            'unicos': df[col].nunique()
        }
        if df[col].dtype in ['int64', 'float64']:
            info['min'] = df[col].min()
            info['max'] = df[col].max()
            info['media'] = df[col].mean()
        resumen.append(info)
    
    return pd.DataFrame(resumen)
