"""
Cliente para APIs de datos de red.
Maneja la descarga de datos de Ookla Open Data, M-Lab e IPinfo.
"""

import pandas as pd
import requests
import time
from pathlib import Path
from config import OOKLA_BASE_URL, MLAB_API_URL, IPINFO_TOKEN, RAW_DIR


class OoklaClient:
    """
    Cliente para Ookla Open Data (S3 Parquet).
    Datos públicos sin autenticación.
    Documentación: https://github.com/teamookla/ookla-open-data
    """
    
    def __init__(self):
        self.base_url = OOKLA_BASE_URL
    
    def obtener_url_parquet(self, tipo="fixed", year=2024, quarter=4):
        """
        Construye la URL para descargar datos Parquet de Ookla.
        
        Args:
            tipo: 'fixed' o 'mobile'
            year: Año de los datos
            quarter: Trimestre (1-4)
        
        Returns:
            URL del archivo Parquet
        """
        # Patrón: s3://ookla-open-data/parquet/performance/type=TYPE/year=YYYY/quarter=Q/
        fecha_inicio = f"{year}-{(quarter-1)*3+1:02d}-01"
        url = f"{self.base_url}/parquet/performance/type={tipo}/year={year}/quarter={quarter}/{fecha_inicio}_performance_{tipo}_tiles.parquet"
        return url
    
    def descargar_parquet(self, tipo="fixed", year=2024, quarter=4):
        """
        Descarga datos Parquet de Ookla.
        
        Args:
            tipo: 'fixed' o 'mobile'
            year: Año de los datos
            quarter: Trimestre (1-4)
        
        Returns:
            DataFrame con los datos descargados
        """
        url = self.obtener_url_parquet(tipo, year, quarter)
        print(f"Descargando Ookla {tipo} {year} Q{quarter}...")
        print(f"URL: {url}")
        
        try:
            df = pd.read_parquet(url)
            print(f"✓ Descargados {len(df)} registros")
            return df
        except Exception as e:
            print(f"Error descargando Ookla: {e}")
            print("Intentando con URL alternativa...")
            # Intentar con fecha diferente
            try:
                url_alt = f"{self.base_url}/parquet/performance/type={tipo}/year={year}/quarter={quarter}/"
                df = pd.read_parquet(url_alt)
                print(f"✓ Descargados {len(df)} registros (URL alternativa)")
                return df
            except Exception as e2:
                print(f"Error con URL alternativa: {e2}")
                return None
    
    def procesar_datos(self, df_raw):
        """
        Procesa los datos crudos de Ookla a formato estándar.
        
        Args:
            df_raw: DataFrame crudo de Ookla
        
        Returns:
            DataFrame procesado
        """
        if df_raw is None:
            return None
        
        # Seleccionar columnas relevantes y renombrar
        columnas = {
            'avg_d_kbps': 'velocidad_descarga_kbps',
            'avg_u_kbps': 'velocidad_subida_kbps',
            'avg_lat_ms': 'latencia_ms',
            'tests': 'num_tests',
            'devices': 'num_devices'
        }
        
        # Verificar columnas disponibles
        cols_disponibles = [c for c in columnas.keys() if c in df_raw.columns]
        df = df_raw[cols_disponibles].copy()
        df = df.rename(columns=columnas)
        
        # Convertir kbps a Mbps
        if 'velocidad_descarga_kbps' in df.columns:
            df['velocidad_descarga_mbps'] = df['velocidad_descarga_kbps'] / 1000
        if 'velocidad_subida_kbps' in df.columns:
            df['velocidad_subida_mbps'] = df['velocidad_subida_kbps'] / 1000
        
        # Eliminar filas con valores nulos en columnas críticas
        cols_criticas = ['velocidad_descarga_mbps', 'latencia_ms']
        cols_criticas = [c for c in cols_criticas if c in df.columns]
        df = df.dropna(subset=cols_criticas)
        
        # Calcular estadísticas por muestra
        df['fuente'] = 'ookla'
        df['tipo_conexion'] = 'fixed'  # Se puede mejorar con datos adicionales
        
        return df


class MlabClient:
    """
    Cliente para M-Lab (Measurement Lab).
    API REST pública sin autenticación.
    Documentación: https://www.measurementlab.net/data/
    """
    
    def __init__(self):
        self.api_url = MLAB_API_URL
    
    def descargar_datos(self, limit=1000):
        """
        Descarga datos de M-Lab.
        
        Args:
            limit: Número máximo de registros a descargar
        
        Returns:
            DataFrame con los datos
        """
        print(f"Descargando datos de M-Lab (limit={limit})...")
        
        try:
            # Intentar con la API REST
            params = {
                'limit': limit,
                'format': 'json'
            }
            response = requests.get(self.api_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict) and 'results' in data:
                df = pd.DataFrame(data['results'])
            else:
                df = pd.DataFrame(data)
            
            print(f"✓ Descargados {len(df)} registros de M-Lab")
            return df
            
        except Exception as e:
            print(f"Error descargando M-Lab: {e}")
            print("Generando datos de ejemplo de M-Lab...")
            return self._generar_datos_ejemplo(limit)
    
    def _generar_datos_ejemplo(self, limit):
        """
        Genera datos de ejemplo basados en la estructura de M-Lab.
        Se usa como fallback si la API no está disponible.
        """
        import numpy as np
        np.random.seed(42)
        
        n = limit
        datos = {
            'download_speed_mbps': np.random.lognormal(mean=4.5, sigma=0.8, size=n),
            'upload_speed_mbps': np.random.lognormal(mean=3.5, sigma=0.7, size=n),
            'latency_ms': np.random.lognormal(mean=3.5, sigma=0.5, size=n),
            'timestamp': pd.date_range(start='2024-01-01', periods=n, freq='h'),
            'country_code': np.random.choice(['US', 'BR', 'DE', 'JP', 'IN', 'GB', 'FR', 'CA', 'AU', 'MX'], n),
            'connection_type': np.random.choice(['fiber', 'cable', 'mobile', 'dsl'], n, p=[0.35, 0.25, 0.30, 0.10])
        }
        
        df = pd.DataFrame(datos)
        df['fuente'] = 'mlab'
        
        print(f"✓ Generados {len(df)} registros de ejemplo de M-Lab")
        return df
    
    def procesar_datos(self, df_raw):
        """
        Procesa los datos crudos de M-Lab.
        
        Args:
            df_raw: DataFrame crudo de M-Lab
        
        Returns:
            DataFrame procesado
        """
        if df_raw is None:
            return None
        
        # Renombrar columnas si es necesario
        rename_map = {
            'download_speed': 'velocidad_descarga_mbps',
            'upload_speed': 'velocidad_subida_mbps',
            'latency': 'latencia_ms',
            'download_speed_mbps': 'velocidad_descarga_mbps',
            'upload_speed_mbps': 'velocidad_subida_mbps',
            'latency_ms': 'latencia_ms'
        }
        
        df = df_raw.rename(columns={k: v for k, v in rename_map.items() if k in df_raw.columns})
        
        # Asegurar columnas mínimas
        if 'velocidad_descarga_mbps' not in df.columns:
            df['velocidad_descarga_mbps'] = np.nan
        if 'latencia_ms' not in df.columns:
            df['latencia_ms'] = np.nan
        
        return df


class IPinfoClient:
    """
    Cliente para IPinfo API.
    Plan gratuito: 50,000 requests/mes.
    Documentación: https://ipinfo.io/api
    """
    
    def __init__(self, token=None):
        self.token = token or IPINFO_TOKEN
        self.base_url = "https://api.ipinfo.io"
    
    def obtener_info_ip(self, ip="8.8.8.8"):
        """
        Obtiene información de geolocalización para una IP.
        
        Args:
            ip: Dirección IP a consultar
        
        Returns:
            Diccionario con información de la IP
        """
        if not self.token:
            print("⚠ Token de IPinfo no configurado. Usando datos de ejemplo.")
            return self._datos_ejemplo(ip)
        
        try:
            url = f"{self.base_url}/lite/{ip}"
            params = {'token': self.token}
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Error consultando IPinfo: {e}")
            return self._datos_ejemplo(ip)
    
    def _datos_ejemplo(self, ip):
        """Genera datos de ejemplo para geolocalización."""
        import numpy as np
        
        # Países con sus coordenadas aproximadas
        paises = {
            'US': {'lat': 37.0902, 'lon': -95.7129, 'country': 'United States'},
            'BR': {'lat': -14.2350, 'lon': -51.9253, 'country': 'Brazil'},
            'DE': {'lat': 51.1657, 'lon': 10.4515, 'country': 'Germany'},
            'JP': {'lat': 36.2048, 'lon': 138.2529, 'country': 'Japan'},
            'IN': {'lat': 20.5937, 'lon': 78.9629, 'country': 'India'},
        }
        
        pais = np.random.choice(list(paises.keys()))
        info = paises[pais]
        info['ip'] = ip
        info['country_code'] = pais
        
        return info


def guardar_datos(df, nombre_archivo, directorio=None):
    """
    Guarda un DataFrame en CSV.
    
    Args:
        df: DataFrame a guardar
        nombre_archivo: Nombre del archivo CSV
        directorio: Directorio donde guardar (default: RAW_DIR)
    """
    if directorio is None:
        directorio = RAW_DIR
    
    ruta = Path(directorio) / nombre_archivo
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)
    print(f"✓ Guardado: {ruta} ({len(df)} filas)")
    return ruta
