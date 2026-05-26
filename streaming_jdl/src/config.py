"""
Configuración del proyecto streaming JDL.
Contiene tokens de APIs y parámetros del modelo.
"""

import os
from pathlib import Path

# Directorios base del proyecto
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DELPHI_DIR = DATA_DIR / "delphi"

# Tokens de APIs (mapeo para configurar después)
# IPinfo: https://ipinfo.io/signup (plan gratuito: 50,000 requests/mes)
IPINFO_TOKEN = os.getenv("IPINFO_TOKEN", "")

# Ookla Open Data: datos públicos en S3, no requiere token
OOKLA_S3_BUCKET = "ookla-open-data"
OOKLA_BASE_URL = f"https://{OOKLA_S3_BUCKET}.s3.amazonaws.com"

# M-Lab: datos públicos, no requiere token
MLAB_API_URL = "https://api.measurementlab.net/v1/measurements"

# Parámetros del modelo de simulación
SEED = 42  # Semilla para reproducibilidad

# Parámetros de streaming (valores base, se calibran con datos reales)
STREAMING_PARAMS = {
    "bw_sd_mbps": 2.0,        # Ancho de banda por usuario SD
    "bw_hd_mbps": 5.0,        # Ancho de banda por usuario HD
    "bw_4k_mbps": 15.0,       # Ancho de banda por usuario 4K
    "bw_max_mbps": 500.0,     # Capacidad máxima del servidor (se ajusta por escenario)
    "max_users": 200,         # Capacidad máxima de usuarios simultáneos
    "umbral_latencia_ms": 100, # Latencia umbral crítica en ms
    "umbral_cola_seg": 30,    # Tiempo máximo en cola antes de desconexión
}

# Escenarios de simulación
ESCENARIOS = {
    "optimista": {"lambda_min": 3, "lambda_max": 5, "bw_max": 500, "desc": "Hora valle, baja demanda"},
    "base": {"lambda_min": 8, "lambda_max": 12, "bw_max": 500, "desc": "Operación estándar"},
    "pesimista": {"lambda_min": 18, "lambda_max": 22, "bw_max": 500, "desc": "Hora pico alta demanda"},
    "critico": {"lambda_min": 28, "lambda_max": 35, "bw_max": 500, "desc": "Evento viral o falla parcial"},
    "capacidad_ampliada": {"lambda_min": 18, "lambda_max": 22, "bw_max": 800, "desc": "Inversión en infraestructura"},
}

# Parámetros Delphi
DELPHI_EXPERTOS = [
    {
        "id": "E1",
        "nombre": "Dr. Carlos Mendoza",
        "rol": "Ingeniero de Redes",
        "experiencia": 15,
        "enfoque": "Infraestructura y ancho de banda"
    },
    {
        "id": "E2",
        "nombre": "Ing. María López",
        "rol": "Científica de Datos",
        "experiencia": 10,
        "enfoque": "Modelos predictivos y ML"
    },
    {
        "id": "E3",
        "nombre": "Dr. Roberto Ángeles",
        "rol": "Investigador en Sistemas Distribuidos",
        "experiencia": 12,
        "enfoque": "Arquitectura y escalabilidad"
    },
    {
        "id": "E4",
        "nombre": "Ing. Ana García",
        "rol": "Especialista en QoS",
        "experiencia": 8,
        "enfoque": "Calidad de servicio y UX"
    },
    {
        "id": "E5",
        "nombre": "Dr. Javier Torres",
        "rol": "Profesor de Simulación",
        "experiencia": 20,
        "enfoque": "Modelos de simulación y validación"
    },
]

# Variables identificadas en Delphi Ronda 1
DELPHI_VARIABLES_RONDA1 = [
    "ancho_banda_utilizado",
    "capacidad_maxima_servidor",
    "latencia_red",
    "tasa_llegada_usuarios",
    "usuarios_simultaneos",
    "distribucion_calidad_video",
    "tasa_desconexiones_forzadas",
    "duracion_promedio_sesion",
    "cola_usuarios_espera",
    "throughput_usuarios",
    "porcentaje_buffering",
    "factor_utilizacion",
]

# Funciones de pertenencia del FIS (Nivel 2)
FIS_PARAMS = {
    "uso_bw": {
        "bajo": [0, 0, 0.25, 0.45],
        "medio": [0.35, 0.55, 0.70],
        "alto": [0.60, 0.80, 1, 1]
    },
    "saturacion": {
        "baja": [0, 0, 0.30, 0.50],
        "media": [0.35, 0.50, 0.70],
        "alta": [0.60, 0.80, 1, 1]
    },
    "tasa_desconexion": {
        "baja": [0, 0, 0.20, 0.40],
        "media": [0.30, 0.50, 0.65],
        "alta": [0.55, 0.75, 1, 1]
    },
    "nivel_riesgo": {
        "bajo": [0, 0, 0.25, 0.40],
        "medio": [0.30, 0.50, 0.70],
        "alto": [0.60, 0.80, 1, 1]
    }
}

print(f"Configuración cargada desde: {BASE_DIR}")
print(f"Directorio de datos: {DATA_DIR}")
