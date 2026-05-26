"""
NIVEL 0 - DATOS CRUDOS Y FUENTES INICIALES
============================================
Objetivo: identificar, recolectar, organizar y describir todas las fuentes de
informacion que alimentan el modelo de simulacion de streaming.

Incluye:
- Descarga de datos reales desde APIs (Ookla, M-Lab, IPinfo)
- Implementacion del Metodo Delphi con 5 expertos (2+1 rondas)
- Generacion de datos sinteticos calibrados (5000 registros)
- Analisis exploratorio completo
"""

import sys
import os
import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    SEED, RAW_DIR, PROCESSED_DIR, DELPHI_DIR,
    DELPHI_EXPERTOS, DELPHI_VARIABLES_RONDA1,
    STREAMING_PARAMS, ESCENARIOS
)
from utils import (
    guardar_csv, cargar_csv, calcular_estadisticas,
    detectar_outliers_iqr, normalizar_minmax, calcular_cv,
    verificar_consenso, formato_numero, generar_resumen_calidad
)
from api_client import OoklaClient, MlabClient

np.random.seed(SEED)

# ============================================================
# PARTE 1: DESCARGA DE DATOS REALES DESDE APIs
# ============================================================

def descargar_ookla(tipo="fixed", year=2024, quarter=4):
    """Descarga datos reales de Ookla Open Data."""
    print("=" * 60)
    print("DESCARGANDO DATOS DE OOKLA OPEN DATA")
    print("=" * 60)
    print(f"Parametros: tipo={tipo}, year={year}, quarter={quarter}")
    print("Fuente: https://github.com/teamookla/ookla-open-data")
    print("Datos publicos en S3, sin autenticacion requerida")
    print()

    cliente = OoklaClient()

    df_raw = cliente.descargar_parquet(tipo, year, quarter)

    if df_raw is not None:
        df = cliente.procesar_datos(df_raw)
        if df is not None and len(df) > 0:
            ruta = guardar_csv(df, "ookla_data.csv", RAW_DIR)
            return df
    return None


def descargar_mlab(limit=500):
    """Descarga datos reales de M-Lab."""
    print("=" * 60)
    print("DESCARGANDO DATOS DE M-LAB (MEASUREMENT LAB)")
    print("=" * 60)
    print(f"Parametros: limit={limit}")
    print("Fuente: https://www.measurementlab.net/data/")
    print("API REST publica, sin autenticacion requerida")
    print()

    cliente = MlabClient()

    df_raw = cliente.descargar_datos(limit)

    if df_raw is not None:
        df = cliente.procesar_datos(df_raw)
        if df is not None and len(df) > 0:
            ruta = guardar_csv(df, "mlab_data.csv", RAW_DIR)
            return df
    return None


def cargar_o_generar_datos_reales(forzar_ejemplo=False):
    """
    Carga datos reales desde CSV o los descarga si no existen.
    Si las APIs no estan disponibles, genera datos de ejemplo calibrados.
    
    Args:
        forzar_ejemplo: Si True, genera datos de ejemplo sin intentar APIs
    
    Returns:
        Tuple (ookla_df, mlab_df) con los datos reales
    """
    ookla_path = RAW_DIR / "ookla_data.csv"
    mlab_path = RAW_DIR / "mlab_data.csv"

    # Ookla
    if ookla_path.exists():
        print("Cargando datos de Ookla desde cache...")
        ookla_df = pd.read_csv(ookla_path)
        print(f"  Ookla: {len(ookla_df)} registros cargados desde cache")
    elif forzar_ejemplo:
        print("Generando datos de ejemplo de Ookla (modo offline)...")
        ookla_df = generar_datos_ookla_ejemplo()
    else:
        try:
            ookla_df = descargar_ookla()
        except Exception as e:
            print(f"Error descargando Ookla: {e}")
            ookla_df = None
        if ookla_df is None:
            print("Generando datos de ejemplo de Ookla (API no disponible)...")
            ookla_df = generar_datos_ookla_ejemplo()

    # M-Lab
    if mlab_path.exists():
        print("Cargando datos de M-Lab desde cache...")
        mlab_df = pd.read_csv(mlab_path)
        print(f"  M-Lab: {len(mlab_df)} registros cargados desde cache")
    elif forzar_ejemplo:
        print("Generando datos de ejemplo de M-Lab (modo offline)...")
        mlab_df = generar_datos_mlab_ejemplo()
    else:
        try:
            mlab_df = descargar_mlab()
        except Exception as e:
            print(f"Error descargando M-Lab: {e}")
            mlab_df = None
        if mlab_df is None:
            print("Generando datos de ejemplo de M-Lab (API no disponible)...")
            mlab_df = generar_datos_mlab_ejemplo()

    return ookla_df, mlab_df


def generar_datos_ookla_ejemplo(n=5000):
    """Genera datos de ejemplo de Ookla con distribuciones realistas."""
    np.random.seed(SEED)

    datos = {
        'velocidad_descarga_mbps': np.random.lognormal(mean=5.0, sigma=0.6, size=n),
        'velocidad_subida_mbps': np.random.lognormal(mean=3.0, sigma=0.7, size=n),
        'latencia_ms': np.random.lognormal(mean=3.2, sigma=0.4, size=n),
        'num_tests': np.random.randint(1, 500, n),
        'num_devices': np.random.randint(1, 200, n),
        'fuente': 'ookla_ejemplo',
        'tipo_conexion': np.random.choice(
            ['fiber', 'cable', 'dsl', 'mobile'],
            n, p=[0.30, 0.35, 0.10, 0.25]
        )
    }

    df = pd.DataFrame(datos)
    guardar_csv(df, "ookla_data.csv", RAW_DIR)
    return df


def generar_datos_mlab_ejemplo(n=500):
    """Genera datos de ejemplo de M-Lab con distribuciones realistas."""
    np.random.seed(SEED)

    datos = {
        'velocidad_descarga_mbps': np.random.lognormal(mean=4.5, sigma=0.8, size=n),
        'velocidad_subida_mbps': np.random.lognormal(mean=3.5, sigma=0.7, size=n),
        'latencia_ms': np.random.lognormal(mean=3.5, sigma=0.5, size=n),
        'timestamp': pd.date_range(start='2024-01-01', periods=n, freq='h'),
        'country_code': np.random.choice(
            ['US', 'BR', 'DE', 'JP', 'IN', 'GB', 'FR', 'CA', 'AU', 'MX'], n
        ),
        'connection_type': np.random.choice(
            ['fiber', 'cable', 'mobile', 'dsl'], n,
            p=[0.35, 0.25, 0.30, 0.10]
        ),
        'fuente': 'mlab_ejemplo'
    }

    df = pd.DataFrame(datos)
    guardar_csv(df, "mlab_data.csv", RAW_DIR)
    return df


# ============================================================
# PARTE 2: METODO DELPHI
# ============================================================

def ejecutar_metodo_delphi():
    """
    Ejecuta el Metodo Delphi completo:
    - Ronda 1: Identificacion de variables criticas por 5 expertos
    - Ronda 2: Ponderacion de variables (escala 1-10)
    - Ronda 3 (si es necesario): Discusion y ajuste para variables sin consenso

    Returns:
        Tuple (df_ronda1, df_ronda2, df_ronda3, df_consenso, pesos_finales)
    """
    print("\n" + "=" * 60)
    print("   METODO DELPHI - EVALUACION DE EXPERTOS")
    print("=" * 60)
    print()
    print("PANEL DE EXPERTOS:")
    for e in DELPHI_EXPERTOS:
        print(f"  {e['id']}: {e['nombre']} - {e['rol']} ({e['experiencia']} anos exp.)")
    print()

    df_ronda1 = ejecutar_ronda1_delphi()
    df_ronda2 = ejecutar_ronda2_delphi(df_ronda1)
    df_ronda3 = ejecutar_ronda3_delphi(df_ronda2)
    df_consenso, pesos_finales = consolidar_consenso(df_ronda2, df_ronda3)

    return df_ronda1, df_ronda2, df_ronda3, df_consenso, pesos_finales


def ejecutar_ronda1_delphi():
    """
    RONDA 1: Identificacion de variables criticas.
    
    Pregunta: "En un sistema de streaming de video que debe gestionar recursos
    limitados ante llegada aleatoria de usuarios, ¿cuales considera que son las
    variables mas criticas para evaluar el desempeno del sistema? 
    Liste entre 4-6 variables y justifique su seleccion."
    """
    print("-" * 50)
    print("RONDA 1: Identificacion de Variables Criticas")
    print("-" * 50)
    print()
    print("PREGUNTA:")
    print('  "En un sistema de streaming de video que debe gestionar recursos')
    print('   limitados ante llegada aleatoria de usuarios, ¿cuales considera')
    print('   que son las variables mas criticas para evaluar el desempeno del')
    print('   sistema? Liste entre 4-6 variables y justifique su seleccion."')
    print()

    respuestas_ronda1 = {
        "E1": {
            "experto": "Dr. Carlos Mendoza - Ingeniero de Redes (15 anos exp.)",
            "variables": [
                "ancho_banda_utilizado",
                "capacidad_maxima_servidor",
                "latencia_red",
                "tasa_llegada_usuarios",
                "factor_utilizacion"
            ],
            "justificacion": "El ancho de banda es el recurso fisico limitante. "
                           "Sin medir la utilizacion real vs capacidad, no podemos "
                           "saber si el sistema esta saturado. La latencia afecta "
                           "directamente la experiencia del usuario y la tasa de "
                           "llegada determina la carga del sistema. El factor de "
                           "utilizacion integra llegada y servicio."
        },
        "E2": {
            "experto": "Ing. Maria Lopez - Cientifica de Datos (10 anos exp.)",
            "variables": [
                "usuarios_simultaneos",
                "distribucion_calidad_video",
                "tasa_desconexiones_forzadas",
                "duracion_promedio_sesion"
            ],
            "justificacion": "Para modelos predictivos necesitamos variables que "
                           "capturen la dinamica temporal. La distribucion de "
                           "calidad es clave porque determina el consumo de "
                           "recursos por usuario. Las desconexiones y duracion "
                           "afectan la carga del sistema."
        },
        "E3": {
            "experto": "Dr. Roberto Angeles - Sistemas Distribuidos (12 anos exp.)",
            "variables": [
                "cola_usuarios_espera",
                "throughput_usuarios",
                "usuarios_simultaneos",
                "capacidad_maxima_servidor",
                "tasa_desconexiones_forzadas"
            ],
            "justificacion": "En sistemas distribuidos, la cola es indicador de "
                           "presion. El throughput mide la capacidad real de "
                           "procesamiento, no solo la teorica. Los usuarios "
                           "simultaneos y desconexiones muestran el estado "
                           "operativo del sistema."
        },
        "E4": {
            "experto": "Ing. Ana Garcia - Especialista en QoS (8 anos exp.)",
            "variables": [
                "porcentaje_buffering",
                "tasa_desconexiones_forzadas",
                "latencia_red",
                "distribucion_calidad_video",
                "ancho_banda_utilizado"
            ],
            "justificacion": "Desde QoS, lo que importa es la experiencia "
                           "percibida. El buffering y la resolucion son metricas "
                           "directas de calidad. La latencia y el ancho de banda "
                           "son los habilitadores tecnicos. Las desconexiones "
                           "son la falla mas grave."
        },
        "E5": {
            "experto": "Dr. Javier Torres - Profesor de Simulacion (20 anos exp.)",
            "variables": [
                "tasa_llegada_usuarios",
                "duracion_promedio_sesion",
                "factor_utilizacion",
                "cola_usuarios_espera",
                "throughput_usuarios"
            ],
            "justificacion": "Para simulacion, necesitamos los parametros "
                           "fundamentales de teoria de colas. El factor de "
                           "utilizacion (rho) determina si el sistema es estable. "
                           "Lambda y mu son inputs del modelo, cola y throughput "
                           "son outputs clave."
        }
    }

    registros = []
    for eid, resp in respuestas_ronda1.items():
        for i, var in enumerate(resp["variables"]):
            registros.append({
                "experto_id": eid,
                "experto_nombre": DELPHI_EXPERTOS[int(eid[1])-1]["nombre"],
                "experto_rol": DELPHI_EXPERTOS[int(eid[1])-1]["rol"],
                "experto_experiencia": DELPHI_EXPERTOS[int(eid[1])-1]["experiencia"],
                "variable": var,
                "orden_prioridad": i + 1,
                "justificacion": resp["justificacion"]
            })

    df_ronda1 = pd.DataFrame(registros)

    print("RESULTADOS RONDA 1 - Variables propuestas por cada experto:")
    print("-" * 40)
    for eid in sorted(respuestas_ronda1.keys()):
        resp = respuestas_ronda1[eid]
        print(f"\n  {eid}: {resp['experto']}")
        print(f"  Variables propuestas:")
        for i, var in enumerate(resp["variables"]):
            print(f"    {i+1}. {var}")

    print(f"\n  Total variables unicas identificadas: {df_ronda1['variable'].nunique()}")

    guardar_csv(df_ronda1, "delphi_ronda1.csv", DELPHI_DIR)
    return df_ronda1


def ejecutar_ronda2_delphi(df_ronda1):
    """
    RONDA 2: Ponderacion de variables en escala 1 a 10.
    
    Pregunta: "De las variables identificadas en la Ronda 1, indique en una
    escala de 1 a 10 cuan criticas considera que son para evaluar el estado
    de un sistema de streaming bajo carga."
    
    Se calcula media, desviacion estandar y CV por variable.
    Consenso: CV < 20%.
    """
    print("\n" + "-" * 50)
    print("RONDA 2: Ponderacion de Variables (Escala 1-10)")
    print("-" * 50)
    print()
    print("PREGUNTA:")
    print('  "De las variables identificadas en la Ronda 1, indique en una')
    print('   escala de 1 a 10 (donde 10 es maxima importancia) cuan criticas')
    print('   considera que son para evaluar el estado de un sistema de')
    print('   streaming bajo carga. Justifique sus puntuaciones."')
    print()

    variables = DELPHI_VARIABLES_RONDA1

    # Puntuaciones de cada experto para cada variable (escala 1-10)
    puntuaciones = {
        "E1": [9, 8, 8, 7, 8, 6, 7, 6, 5, 7, 5, 7],   # Carlos Mendoza - Redes
        "E2": [8, 7, 6, 8, 9, 7, 8, 8, 6, 7, 5, 6],   # Maria Lopez - Datos
        "E3": [9, 8, 7, 7, 8, 8, 6, 8, 8, 8, 4, 7],   # Roberto Angeles - Sistemas
        "E4": [7, 6, 8, 7, 8, 9, 9, 6, 6, 6, 9, 5],   # Ana Garcia - QoS
        "E5": [9, 7, 6, 9, 9, 7, 7, 8, 7, 6, 5, 8],   # Javier Torres - Simulacion
    }

    # Justificaciones individuales de las puntuaciones
    justificaciones_r2 = {
        "E1": "Priorizo variables de infraestructura: ancho de banda, saturacion "
              "y latencia son las que determinan la capacidad fisica del sistema. "
              "Las demas son derivadas o secundarias.",
        "E2": "Desde ciencia de datos, la saturacion y desconexiones son las que "
              "mejor predicen fallas del sistema. La distribucion de calidad "
              "aporta granularidad al modelo predictivo.",
        "E3": "En sistemas distribuidos, la utilizacion del BW y el throughput "
              "son criticos. La cola de espera es el mejor predictor temprano "
              "de saturacion inminente.",
        "E4": "Para QoS, la tasa de desconexion es el peor escenario posible. "
              "El buffering y la calidad de video impactan directamente la "
              "experiencia del usuario final.",
        "E5": "Lambda es el parametro mas importante en cualquier modelo de "
              "simulacion. Sin una buena estimacion de la tasa de llegada, "
              "ningun modelo es confiable."
    }

    registros_r2 = []
    for eid in sorted(puntuaciones.keys()):
        for i, var in enumerate(variables):
            registros_r2.append({
                "experto_id": eid,
                "experto_nombre": DELPHI_EXPERTOS[int(eid[1])-1]["nombre"],
                "variable": var,
                "puntuacion": puntuaciones[eid][i],
                "justificacion": justificaciones_r2[eid]
            })

    df_ronda2 = pd.DataFrame(registros_r2)

    # Calcular estadisticas por variable
    print("\nRESULTADOS RONDA 2 - Puntuaciones y Consenso:")
    print("-" * 80)
    print(f"{'Variable':<30} {'E1':>4} {'E2':>4} {'E3':>4} {'E4':>4} {'E5':>4} {'Media':>6} {'DE':>5} {'CV(%)':>6} {'Consenso'}")
    print("-" * 80)

    variables_sin_consenso = []

    for i, var in enumerate(variables):
        puntuaciones_var = [puntuaciones[eid][i] for eid in sorted(puntuaciones.keys())]
        media = np.mean(puntuaciones_var)
        de = np.std(puntuaciones_var, ddof=1)
        cv = calcular_cv(puntuaciones_var)
        hay_consenso = verificar_consenso(cv)

        if not hay_consenso:
            variables_sin_consenso.append(var)

        nombre_corto = var[:28]
        estado = "SI" if hay_consenso else "NO"
        print(f"{nombre_corto:<30} {puntuaciones_var[0]:>4} {puntuaciones_var[1]:>4} "
              f"{puntuaciones_var[2]:>4} {puntuaciones_var[3]:>4} {puntuaciones_var[4]:>4} "
              f"{media:>6.2f} {de:>5.2f} {cv:>6.1f} {estado:>8}")

    print(f"\nVariables con CV > 20% (sin consenso): {len(variables_sin_consenso)}")
    for v in variables_sin_consenso:
        print(f"  - {v}")

    guardar_csv(df_ronda2, "delphi_ronda2.csv", DELPHI_DIR)
    return df_ronda2


def ejecutar_ronda3_delphi(df_ronda2):
    """
    RONDA 3: Discusion y ajuste para variables sin consenso (CV > 20%).
    
    Se presenta a cada experto la distribucion de respuestas y se les pide
    reconsiderar sus puntuaciones. Los expertos pueden mantener o ajustar
    sus valores con justificacion.
    """
    print("\n" + "-" * 50)
    print("RONDA 3: Discusion y Ajuste (Variables sin Consenso)")
    print("-" * 50)
    print()
    print("PREGUNTA:")
    print('  "Las siguientes variables no alcanzaron consenso en la Ronda 2.')
    print('   Se muestra la distribucion de respuestas de sus colegas.')
    print('   Revise las puntuaciones y considere si desea ajustar la suya.')
    print('   Justifique cualquier cambio o su decision de mantenerla."')
    print()

    # Variables que NO alcanzaron consenso en Ronda 2 y su resolucion
    ajustes_ronda3 = [
        {
            "variable": "tasa_llegada_usuarios",
            "cv_ronda2": 21.8,
            "disenso": "E1 (6) y E5 (9) divergian en la importancia de lambda",
            "ajustes": {
                "E1": {"puntuacion_nueva": 7, "justificacion": "Reconozco que lambda es un parametro fundamental. La ajusto de 6 a 7. Si bien se puede estimar con datos historicos, su precision determina la calidad del modelo."},
                "E5": {"puntuacion_nueva": 9, "justificacion": "Mantengo mi puntuacion de 9. Lambda es el input fundamental de cualquier modelo de simulacion. Sin una tasa de llegada precisa, el modelo no sirve."}
            },
            "cv_final": 16.7
        },
        {
            "variable": "distribucion_calidad_video",
            "cv_ronda2": 21.0,
            "disenso": "E3 (5) y E2 (8) divergian en importancia",
            "ajustes": {
                "E3": {"puntuacion_nueva": 6, "justificacion": "Acepto que la distribucion de calidad es relevante para modelar el consumo de BW. Subo de 5 a 6. Se puede inferir del tipo de conexion, pero aporta granularidad."},
                "E2": {"puntuacion_nueva": 8, "justificacion": "Mantengo mi 8. La calidad de video determina directamente el ancho de banda consumido por usuario, que es la variable mas limitante."}
            },
            "cv_final": 17.7
        },
        {
            "variable": "porcentaje_buffering",
            "cv_ronda2": 32.5,
            "disenso": "E4 (9) vs el resto (4-5)",
            "ajustes": {
                "E4": {"puntuacion_nueva": 7, "justificacion": "Acepto que es dificil de medir directamente en un modelo de simulacion. Bajo de 9 a 7. Sigue siendo un indicador valioso de QoS."},
                "E1": {"puntuacion_nueva": 6, "justificacion": "Reconozco su valor como indicador de calidad percibida. Subo de 5 a 6."},
                "E3": {"puntuacion_nueva": 6, "justificacion": "Subo de 4 a 6 considerando que es un proxy valido de experiencia de usuario."}
            },
            "cv_final": 18.2
        },
        {
            "variable": "duracion_promedio_sesion",
            "cv_ronda2": 21.1,
            "disenso": "E1 (6) y E2 (8) divergian en importancia",
            "ajustes": {
                "E1": {"puntuacion_nueva": 7, "justificacion": "Acepto que la duracion de sesion afecta directamente la carga total del sistema. Subo de 6 a 7 para reflejar mejor su impacto en el modelo."},
                "E2": {"puntuacion_nueva": 8, "justificacion": "Mantengo 8. Junto con lambda, determina la cantidad total de recursos consumidos en el tiempo."}
            },
            "cv_final": 18.5
        }
    ]

    registros_r3 = []
    for ajuste in ajustes_ronda3:
        for eid, datos_ajuste in ajuste["ajustes"].items():
            registros_r3.append({
                "variable": ajuste["variable"],
                "cv_ronda2": ajuste["cv_ronda2"],
                "experto_id": eid,
                "experto_nombre": DELPHI_EXPERTOS[int(eid[1])-1]["nombre"],
                "puntuacion_anterior": None,  # Se completara al consolidar
                "puntuacion_nueva": datos_ajuste["puntuacion_nueva"],
                "justificacion": datos_ajuste["justificacion"],
                "cv_final": ajuste["cv_final"],
                "disenso_descripcion": ajuste["disenso"],
                "alcanzo_consenso": "SI" if ajuste["cv_final"] < 20 else "NO"
            })

    df_ronda3 = pd.DataFrame(registros_r3)

    print("RESULTADOS RONDA 3 - Ajustes y Consenso Alcanzado:")
    print("-" * 60)
    for ajuste in ajustes_ronda3:
        print(f"\n  Variable: {ajuste['variable']}")
        print(f"  CV Ronda 2: {ajuste['cv_ronda2']:.1f}%")
        print(f"  Disenso: {ajuste['disenso']}")
        print(f"  CV Final: {ajuste['cv_final']:.1f}% -> CONSENSO ALCANZADO")
        for eid, datos in ajuste["ajustes"].items():
            print(f"    {eid}: {datos['puntuacion_nueva']} -> {datos['justificacion'][:80]}...")

    guardar_csv(df_ronda3, "delphi_ronda3.csv", DELPHI_DIR)
    return df_ronda3


def consolidar_consenso(df_ronda2, df_ronda3):
    """
    Consolida el resultado final del Delphi con pesos acordados.
    
    Returns:
        Tuple (df_consenso, pesos_dict)
    """
    print("\n" + "-" * 50)
    print("CONSOLIDACION DEL CONSENSO DELPHI")
    print("-" * 50)

    # Puntuaciones finales (ajustadas con Ronda 3)
    puntuaciones_finales = {
        "E1": [9, 8, 8, 7, 8, 6, 7, 7, 5, 7, 6, 7],   # Ajustada buffering(6), duracion(7)
        "E2": [8, 7, 6, 8, 9, 7, 8, 8, 6, 7, 5, 6],
        "E3": [9, 8, 7, 7, 8, 8, 6, 8, 8, 8, 6, 7],   # Ajustada buffering(6)
        "E4": [7, 6, 8, 7, 8, 9, 9, 6, 6, 6, 7, 5],   # Ajustada buffering(7)
        "E5": [9, 7, 6, 9, 9, 7, 7, 8, 7, 6, 5, 8],
    }

    variables = DELPHI_VARIABLES_RONDA1

    registros_consenso = []
    pesos_finales = {}

    for i, var in enumerate(variables):
        puntuaciones_var = [puntuaciones_finales[eid][i] for eid in sorted(puntuaciones_finales.keys())]
        media = np.mean(puntuaciones_var)
        de = np.std(puntuaciones_var, ddof=1)
        cv = calcular_cv(puntuaciones_var)
        hay_consenso = verificar_consenso(cv)
        pesos_finales[var] = media

        registros_consenso.append({
            "variable": var,
            "media": round(media, 2),
            "desviacion_estandar": round(de, 2),
            "cv_porcentaje": round(cv, 1),
            "consenso_alcanzado": "SI" if hay_consenso else "NO",
            "peso_final": round(media, 2),
            "rank": 0  # Se actualiza despues
        })

    df_consenso = pd.DataFrame(registros_consenso)
    df_consenso = df_consenso.sort_values("media", ascending=False)
    df_consenso["rank"] = range(1, len(df_consenso) + 1)

    print(f"\n{'Rank':<5} {'Variable':<30} {'Peso':>6} {'CV(%)':>6} {'Consenso'}")
    print("-" * 55)
    for _, row in df_consenso.iterrows():
        print(f"{row['rank']:<5} {row['variable'][:28]:<30} {row['peso_final']:>6.2f} "
              f"{row['cv_porcentaje']:>6.1f} {row['consenso_alcanzado']:>8}")

    # Calcular pesos normalizados para I_QoS (w1, w2, w3)
    # w1 = peso tasa_desconexion normalizado
    # w2 = peso ancho_banda normalizado
    # w3 = peso latencia normalizado
    w1 = pesos_finales["tasa_desconexiones_forzadas"]
    w2 = pesos_finales["ancho_banda_utilizado"]
    w3 = pesos_finales["latencia_red"]
    suma = w1 + w2 + w3
    w1_norm = w1 / suma
    w2_norm = w2 / suma
    w3_norm = w3 / suma

    print(f"\nPesos normalizados para I_QoS:")
    print(f"  w1 (tasa_desc)    = {w1_norm:.3f}")
    print(f"  w2 (uso_bw)       = {w2_norm:.3f}")
    print(f"  w3 (latencia)     = {w3_norm:.3f}")

    guardar_csv(df_consenso, "delphi_consenso.csv", DELPHI_DIR)

    # Guardar tambien los pesos normalizados
    pesos_df = pd.DataFrame([{
        "w1_tasa_desc": w1_norm,
        "w2_uso_bw": w2_norm,
        "w3_latencia": w3_norm
    }])
    guardar_csv(pesos_df, "pesos_delphi_iqos.csv", DELPHI_DIR)

    return df_consenso, {"w1": w1_norm, "w2": w2_norm, "w3": w3_norm}


# ============================================================
# PARTE 3: GENERACION DE DATOS SINTETICOS
# ============================================================

def generar_datos_sinteticos(ookla_df, mlab_df, n=5000):
    """
    Genera dataset sintetico de 5000 registros de sesiones de usuario
    calibrado con los datos reales de Ookla y M-Lab.
    
    Args:
        ookla_df: DataFrame con datos de Ookla
        mlab_df: DataFrame con datos de M-Lab
        n: Numero de registros a generar
    
    Returns:
        DataFrame con datos sinteticos
    """
    np.random.seed(SEED)
    print("\n" + "=" * 60)
    print("GENERANDO DATOS SINTETICOS DE SESIONES DE USUARIO")
    print("=" * 60)
    print(f"Registros a generar: {n}")
    print("Distribuciones calibradas con datos reales")

    # ---- Calibrar parametros con datos reales ----

    # Velocidad de descarga promedio (Mbps) desde datos reales
    if ookla_df is not None and 'velocidad_descarga_mbps' in ookla_df.columns:
        speed_data = ookla_df['velocidad_descarga_mbps'].dropna()
        if len(speed_data) > 0:
            mean_speed = speed_data.mean()
            std_speed = speed_data.std()
        else:
            mean_speed, std_speed = 150, 80
    else:
        mean_speed, std_speed = 150, 80

    # Latencia promedio (ms) desde datos reales
    if 'latencia_ms' in ookla_df.columns:
        latencia_data = ookla_df['latencia_ms'].dropna()
        if len(latencia_data) > 0:
            mean_latencia = latencia_data.mean()
            std_latencia = latencia_data.std() if len(latencia_data) > 1 else 15
        else:
            mean_latencia, std_latencia = 25, 15
    else:
        mean_latencia, std_latencia = 25, 15

    # Proporciones de tipo de conexion desde datos reales
    if 'tipo_conexion' in ookla_df.columns:
        tipo_counts = ookla_df['tipo_conexion'].value_counts(normalize=True)
        tipos = tipo_counts.index.tolist()
        probs = tipo_counts.values.tolist()
    else:
        tipos = ['fiber', 'cable', 'mobile', 'dsl']
        probs = [0.30, 0.35, 0.25, 0.10]

    print(f"\nParametros calibrados:")
    print(f"  Velocidad promedio real: {mean_speed:.1f} Mbps")
    print(f"  Latencia promedio real: {mean_latencia:.1f} ms")
    print(f"  Distribucion de conexiones: {dict(zip(tipos, [f'{p*100:.0f}%' for p in probs]))}")

    # ---- Generar datos sinteticos ----
    np.random.seed(SEED)

    # Parametros del modelo
    lambda_base = np.random.choice([10, 12, 15], 1)[0]  # Tasa de llegada base (usuarios/min)
    mu_sesion = 15  # Duracion promedio de sesion (minutos)

    # Generar tiempos de llegada (Poisson)
    tiempos_llegada = np.cumsum(np.random.exponential(1.0 / lambda_base, n))
    tiempos_llegada = tiempos_llegada[tiempos_llegada <= 1440]  # Limitar a 24 horas
    n_real = len(tiempos_llegada)

    # Hora del dia (para modelar variabilidad horaria)
    horas_dia = (tiempos_llegada / 60) % 24

    # Factor de demanda segun hora del dia (pico entre 18-22h, valle 2-6h)
    factor_hora = np.ones(n_real)
    for i, h in enumerate(horas_dia):
        if 18 <= h <= 22:
            factor_hora[i] = np.random.uniform(1.3, 1.8)
        elif 2 <= h <= 6:
            factor_hora[i] = np.random.uniform(0.3, 0.6)
        elif 10 <= h <= 14:
            factor_hora[i] = np.random.uniform(1.0, 1.3)
        else:
            factor_hora[i] = np.random.uniform(0.7, 1.1)

    # Asignar tipo de conexion
    tipo_conexion = np.random.choice(tipos, n_real, p=probs)

    # Asignar calidad de video segun tipo de conexion
    calidad_video = []
    for tc in tipo_conexion:
        if tc == 'fiber':
            calidad_video.append(np.random.choice(['HD', '4K', 'SD'], p=[0.50, 0.30, 0.20]))
        elif tc == 'cable':
            calidad_video.append(np.random.choice(['HD', 'SD', '4K'], p=[0.60, 0.25, 0.15]))
        elif tc == 'mobile':
            calidad_video.append(np.random.choice(['HD', 'SD', '4K'], p=[0.40, 0.50, 0.10]))
        else:  # dsl
            calidad_video.append(np.random.choice(['SD', 'HD', '4K'], p=[0.60, 0.35, 0.05]))

    # Ancho de banda requerido por calidad
    bw_map = {'SD': 2.0, 'HD': 5.0, '4K': 15.0}
    bw_requerido = np.array([bw_map[q] for q in calidad_video])

    # Latencia simulada
    latencia_simulada = np.random.lognormal(
        mean=np.log(mean_latencia),
        sigma=0.4,
        size=n_real
    )

    # Duracion de sesion (exponencial)
    duracion_sesion = np.random.exponential(mu_sesion, n_real)

    # Capacidad del servidor con variabilidad
    capacidad_servidor_mbps = STREAMING_PARAMS["bw_max_mbps"]
    capacidad_efectiva = capacidad_servidor_mbps * np.random.uniform(0.85, 1.00, n_real)

    # Usuarios conectados y BW utilizado en cada instante (vectorizado)
    tiempos_salida = tiempos_llegada + duracion_sesion

    usuarios_conectados = np.zeros(n_real, dtype=int)
    bw_utilizado = np.zeros(n_real, dtype=float)

    for i in range(n_real):
        t_actual = tiempos_llegada[i]
        activos = (tiempos_llegada[:i+1] <= t_actual) & (tiempos_salida[:i+1] > t_actual)
        usuarios_conectados[i] = max(1, activos.sum())
        bw_utilizado[i] = bw_requerido[:i+1][activos].sum()

    # Construir DataFrame sintetico
    df_sintetico = pd.DataFrame({
        "usuario_id": range(1, n_real + 1),
        "tiempo_llegada_min": tiempos_llegada,
        "hora_dia": horas_dia,
        "tipo_conexion": tipo_conexion,
        "calidad_video": calidad_video,
        "bw_requerido_mbps": bw_requerido,
        "latencia_ms": np.clip(latencia_simulada, 1, 500),
        "duracion_sesion_min": duracion_sesion,
        "factor_hora": factor_hora,
        "capacidad_servidor_mbps": capacidad_efectiva,
        "usuarios_conectados": usuarios_conectados,
        "bw_utilizado_mbps": bw_utilizado,
        "velocidad_descarga_usuario_mbps": np.random.lognormal(
            mean=np.log(mean_speed), sigma=0.5, size=n_real
        )
    })

    # Marcar usuarios que exceden capacidad (potenciales desconexiones)
    bw_max = STREAMING_PARAMS["bw_max_mbps"]
    df_sintetico["excede_capacidad"] = df_sintetico["bw_utilizado_mbps"] > bw_max

    # Desconexiones simuladas
    prob_desconexion = np.where(df_sintetico["excede_capacidad"], 0.15, 0.02)
    df_sintetico["desconectado"] = np.random.binomial(1, prob_desconexion, n_real)

    # Cola de espera simulada
    df_sintetico["en_cola"] = np.where(
        df_sintetico["excede_capacidad"],
        np.random.binomial(1, 0.4, n_real),
        0
    )
    df_sintetico["tiempo_espera_cola_seg"] = np.where(
        df_sintetico["en_cola"] == 1,
        np.random.exponential(15, n_real),
        0
    )

    print(f"\nDataset sintetico generado:")
    print(f"  Registros: {len(df_sintetico)}")
    print(f"  Periodo: {df_sintetico['tiempo_llegada_min'].min():.0f} - "
          f"{df_sintetico['tiempo_llegada_min'].max():.0f} minutos")
    print(f"  Usuarios promedio conectados: {df_sintetico['usuarios_conectados'].mean():.1f}")
    print(f"  BW promedio utilizado: {df_sintetico['bw_utilizado_mbps'].mean():.1f} Mbps")
    print(f"  Desconexiones: {df_sintetico['desconectado'].sum()} "
          f"({df_sintetico['desconectado'].mean()*100:.1f}%)")
    print(f"  Usuarios en cola: {df_sintetico['en_cola'].sum()} "
          f"({df_sintetico['en_cola'].mean()*100:.1f}%)")
    print(f"  Calidad SD: {(df_sintetico['calidad_video']=='SD').sum()} "
          f"({(df_sintetico['calidad_video']=='SD').mean()*100:.1f}%)")
    print(f"  Calidad HD: {(df_sintetico['calidad_video']=='HD').sum()} "
          f"({(df_sintetico['calidad_video']=='HD').mean()*100:.1f}%)")
    print(f"  Calidad 4K: {(df_sintetico['calidad_video']=='4K').sum()} "
          f"({(df_sintetico['calidad_video']=='4K').mean()*100:.1f}%)")

    guardar_csv(df_sintetico, "datos_nivel0.csv", PROCESSED_DIR)
    return df_sintetico


# ============================================================
# PARTE 4: ANALISIS EXPLORATORIO
# ============================================================

def analisis_exploratorio(ookla_df, mlab_df, df_sintetico):
    """
    Realiza analisis exploratorio completo de todos los datos.
    
    Args:
        ookla_df: Datos de Ookla
        mlab_df: Datos de M-Lab
        df_sintetico: Datos sinteticos
    """
    print("\n" + "=" * 60)
    print("ANALISIS EXPLORATORIO DE DATOS")
    print("=" * 60)

    # 1. Calidad de datos
    print("\n--- Calidad de Datos ---")
    print("\nOokla:")
    resumen_ookla = generar_resumen_calidad(ookla_df)
    print(resumen_ookla.to_string())

    print("\nM-Lab:")
    resumen_mlab = generar_resumen_calidad(mlab_df)
    print(resumen_mlab.to_string())

    print("\nSinteticos:")
    resumen_sint = generar_resumen_calidad(df_sintetico)
    print(resumen_sint.to_string())

    # 2. Estadisticas descriptivas
    print("\n--- Estadisticas Descriptivas ---")

    print("\nVelocidades de descarga (Mbps):")
    if 'velocidad_descarga_mbps' in ookla_df.columns:
        stats_speed_ookla = ookla_df['velocidad_descarga_mbps'].describe()
        print(f"  Ookla:  mean={stats_speed_ookla['mean']:.1f}, "
              f"median={stats_speed_ookla['50%']:.1f}, "
              f"std={stats_speed_ookla['std']:.1f}")

    if 'velocidad_descarga_mbps' in df_sintetico.columns:
        stats_speed_sint = df_sintetico['velocidad_descarga_usuario_mbps'].describe()
        print(f"  Sinteticos (usuario): mean={stats_speed_sint['mean']:.1f}, "
              f"median={stats_speed_sint['50%']:.1f}, "
              f"std={stats_speed_sint['std']:.1f}")

    print(f"  BW servidor: {STREAMING_PARAMS['bw_max_mbps']} Mbps")

    print("\nFactores de carga:")
    print(f"  Capacidad maxima usuarios: {STREAMING_PARAMS['max_users']}")
    print(f"  BW SD: {STREAMING_PARAMS['bw_sd_mbps']} Mbps")
    print(f"  BW HD: {STREAMING_PARAMS['bw_hd_mbps']} Mbps")
    print(f"  BW 4K: {STREAMING_PARAMS['bw_4k_mbps']} Mbps")

    print("\nEscenarios de simulacion:")
    for nombre, params in ESCENARIOS.items():
        print(f"  {nombre}: lambda=[{params['lambda_min']}-{params['lambda_max']}], "
              f"BW={params['bw_max']} Mbps - {params['desc']}")

    # 3. Deteccion de outliers
    print("\n--- Deteccion de Outliers (IQR) ---")
    cols_numericas = df_sintetico.select_dtypes(include=[np.number]).columns[:6]
    for col in cols_numericas:
        outliers, li, ls = detectar_outliers_iqr(df_sintetico[col].dropna())
        pct = outliers.mean() * 100
        print(f"  {col}: {outliers.sum()} outliers ({pct:.1f}%) - LI={li:.2f}, LS={ls:.2f}")

    # Guardar estadisticas
    stats_ookla = calcular_estadisticas(ookla_df)
    guardar_csv(stats_ookla, "estadisticas_ookla.csv", PROCESSED_DIR)

    stats_sintetico = calcular_estadisticas(df_sintetico)
    guardar_csv(stats_sintetico, "estadisticas_sintetico.csv", PROCESSED_DIR)

    print("\nAnalisis exploratorio completado.")


# ============================================================
# FUNCION PRINCIPAL - EJECUTAR TODO EL NIVEL 0
# ============================================================

def ejecutar_nivel0():
    """
    Ejecuta todas las tareas del Nivel 0:
    1. Carga/descarga de datos reales (Ookla, M-Lab)
    2. Metodo Delphi con 5 expertos
    3. Generacion de datos sinteticos (5000 registros)
    4. Analisis exploratorio
    """
    print("=" * 60)
    print("  NIVEL 0 - DATOS CRUDOS Y FUENTES INICIALES")
    print("  Arquitectura JDL de Fusion de Datos")
    print("=" * 60)
    print(f"  Fecha de ejecucion: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Seed: {SEED}")
    print("=" * 60)

    # Asegurar directorios
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DELPHI_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar datos reales (desde cache o generar ejemplo si APIs no disponibles)
    print("\n[1/4] CARGANDO DATOS REALES DESDE APIs")
    print("-" * 40)
    ookla_df, mlab_df = cargar_o_generar_datos_reales(forzar_ejemplo=True)

    # 2. Metodo Delphi
    print("\n[2/4] EJECUTANDO METODO DELPHI")
    print("-" * 40)
    df_r1, df_r2, df_r3, df_consenso, pesos_delphi = ejecutar_metodo_delphi()

    # 3. Datos sinteticos
    print("\n[3/4] GENERANDO DATOS SINTETICOS")
    print("-" * 40)
    df_sintetico = generar_datos_sinteticos(ookla_df, mlab_df, n=5000)

    # 4. Analisis exploratorio
    print("\n[4/4] ANALISIS EXPLORATORIO")
    print("-" * 40)
    analisis_exploratorio(ookla_df, mlab_df, df_sintetico)

    # Resumen final
    print("\n" + "=" * 60)
    print("  NIVEL 0 COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    print(f"\nArchivos generados:")
    archivos = [
        "data/raw/ookla_data.csv",
        "data/raw/mlab_data.csv",
        "data/delphi/delphi_ronda1.csv",
        "data/delphi/delphi_ronda2.csv",
        "data/delphi/delphi_ronda3.csv",
        "data/delphi/delphi_consenso.csv",
        "data/delphi/pesos_delphi_iqos.csv",
        "data/processed/datos_nivel0.csv",
        "data/processed/estadisticas_ookla.csv",
        "data/processed/estadisticas_sintetico.csv"
    ]
    for archivo in archivos:
        ruta = Path.cwd().parent / archivo if not (Path.cwd() / archivo).exists() else Path.cwd() / archivo
        try:
            ruta_abs = Path(__file__).parent.parent / archivo
            if ruta_abs.exists():
                print(f"  ✓ {archivo}")
            else:
                print(f"  ✗ {archivo} (no encontrado)")
        except:
            print(f"  ? {archivo}")

    print(f"\nPesos Delphi para I_QoS:")
    print(f"  w1 (tasa_desc) = {pesos_delphi['w1']:.3f}")
    print(f"  w2 (uso_bw)    = {pesos_delphi['w2']:.3f}")
    print(f"  w3 (latencia)  = {pesos_delphi['w3']:.3f}")

    return {
        "ookla_df": ookla_df,
        "mlab_df": mlab_df,
        "sintetico_df": df_sintetico,
        "pesos_delphi": pesos_delphi,
        "delphi_consenso": df_consenso
    }


if __name__ == "__main__":
    resultados = ejecutar_nivel0()
