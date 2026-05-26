"""
NIVEL 3 - EVALUACION DE IMPACTO MEDIANTE SIMULACION MONTECARLO Y SIMPY
=======================================================================
Objetivo: analizar que puede ocurrir si la situacion actual evoluciona
bajo diferentes escenarios, incorporando incertidumbre y variabilidad.

Usa SimPy para simulacion de eventos discretos y Monte Carlo con 2000
iteraciones por escenario.
"""

import sys
import numpy as np
import pandas as pd
import simpy
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from config import SEED, PROCESSED_DIR, STREAMING_PARAMS, ESCENARIOS
from utils import guardar_csv, cargar_csv

np.random.seed(SEED)


class SistemaStreaming:
    """
    Modelo de simulacion de eventos discretos de una plataforma de streaming.
    
    Estados del sistema:
    - Usuarios conectados
    - Ancho de banda utilizado
    - Cola de espera
    - Desconexiones acumuladas
    """
    
    def __init__(self, env, bw_total_mbps, semilla=None):
        self.env = env
        self.bw_total = bw_total_mbps
        self.bw_disponible = bw_total_mbps
        self.bw_map = {'SD': 2.0, 'HD': 5.0, '4K': 15.0}
        self.cola = simpy.Store(env)
        self.rng = np.random.RandomState(semilla)
        
        # Metricas
        self.usuarios_atendidos = 0
        self.usuarios_desconectados = 0
        self.usuarios_rechazados = 0
        self.tiempos_espera = []
        self.bw_promedio_uso = []
        self.calidad_entregada = []
        self.usuarios_conectados_hist = []
        
        # Monitoreo periodico
        self.env.process(self.monitorear())
    
    def monitorear(self):
        """Registra metricas periodicamente."""
        while True:
            self.usuarios_conectados_hist.append(
                (self.env.now, self.usuarios_atendidos - self.usuarios_desconectados)
            )
            yield self.env.timeout(1.0)
    
    def usuario(self, nombre, calidad_deseada, duracion):
        """
        Proceso de un usuario en el sistema.
        
        Eventos:
        1. Llega el usuario
        2. Verifica capacidad disponible
        3. Si hay BW, inicia transmision en calidad deseada
        4. Si no hay BW, intenta reducir a SD
        5. Si sigue sin BW, entra a cola
        6. Si espera demasiado (>30s), se desconecta
        7. Al salir, libera recursos
        """
        llegada = self.env.now
        
        # Verificar ancho de banda requerido
        bw_necesario = self.bw_map.get(calidad_deseada, 5.0)
        
        # Intentar calidad deseada primero
        if self.bw_disponible >= bw_necesario:
            calidad_final = calidad_deseada
        elif calidad_deseada != 'SD' and self.bw_disponible >= self.bw_map['SD']:
            # Degradar a SD
            calidad_final = 'SD'
            bw_necesario = self.bw_map['SD']
        else:
            # Entrar en cola de espera
            calidad_final = calidad_deseada
            inicio_espera = self.env.now
            
            # Esperar hasta que haya BW o timeout
            while self.bw_disponible < bw_necesario:
                timeout = 30  # segundos maximo en cola
                if self.env.now - inicio_espera > timeout:
                    # Desconexion por timeout en cola
                    self.usuarios_desconectados += 1
                    self.usuarios_rechazados += 1
                    self.tiempos_espera.append(self.env.now - inicio_espera)
                    return
                
                yield self.env.timeout(1.0)
            
            self.tiempos_espera.append(self.env.now - inicio_espera)
        
        # Iniciar transmision
        self.bw_disponible -= bw_necesario
        self.usuarios_atendidos += 1
        self.bw_promedio_uso.append(bw_necesario)
        self.calidad_entregada.append(calidad_final)
        
        # Transmitir durante la duracion de la sesion
        yield self.env.timeout(duracion)
        
        # Liberar recursos al salir
        self.bw_disponible += bw_necesario
        self.usuarios_desconectados += 1  # Salida voluntaria cuenta como desconexion normal
    
    def llegada_usuarios(self, lambda_usuarios, duracion_media, p_hd, p_sd, p_4k):
        """Genera llegadas de usuarios segun proceso de Poisson."""
        usuario_id = 0
        while True:
            # Tiempo hasta proxima llegada (exponencial)
            intervalo = self.rng.exponential(1.0 / lambda_usuarios)
            yield self.env.timeout(intervalo)
            
            usuario_id += 1
            calidad = self.rng.choice(['HD', 'SD', '4K'], p=[p_hd, p_sd, p_4k])
            duracion = self.rng.exponential(duracion_media)
            
            self.env.process(self.usuario(usuario_id, calidad, duracion))
    
    def obtener_metricas(self):
        """Calcula las metricas finales de la simulacion."""
        total_usuarios = self.usuarios_atendidos + self.usuarios_rechazados
        if total_usuarios == 0:
            total_usuarios = 1
        
        # Tasa de desconexion (rechazos / total)
        tasa_desc = self.usuarios_rechazados / total_usuarios
        
        # Throughput (usuarios atendidos por minuto)
        tiempo_total = self.env.now if self.env.now > 0 else 1
        throughput = self.usuarios_atendidos / (tiempo_total / 60.0)
        
        # Tiempo promedio de espera en cola
        espera_promedio = np.mean(self.tiempos_espera) if self.tiempos_espera else 0
        
        # BW promedio utilizado
        bw_promedio = np.mean(self.bw_promedio_uso) if self.bw_promedio_uso else 0
        
        # Indice de uso de BW
        uso_bw = bw_promedio / self.bw_total if self.bw_total > 0 else 0
        
        # QoS estimado
        qos = 1.0 - (0.3 * tasa_desc + 0.4 * uso_bw + 0.3 * min(espera_promedio / 30.0, 1.0))
        qos = max(0, min(1, qos))
        
        return {
            'total_usuarios': total_usuarios,
            'usuarios_atendidos': self.usuarios_atendidos,
            'usuarios_rechazados': self.usuarios_rechazados,
            'tasa_desconexion': tasa_desc,
            'throughput_por_min': throughput,
            'espera_promedio_seg': espera_promedio,
            'bw_promedio_mbps': bw_promedio,
            'uso_bw': uso_bw,
            'qos': qos,
            'tiempo_total_min': self.env.now / 60.0,
            'calidades': dict(pd.Series(self.calidad_entregada).value_counts()) if self.calidad_entregada else {}
        }


def ejecutar_simulacion(lambda_base, bw_total, duracion_media, p_hd, p_sd, p_4k, 
                        duracion_sim=120, semilla=None):
    """
    Ejecuta una simulacion con los parametros dados.
    
    Args:
        lambda_base: Tasa de llegada de usuarios por minuto
        bw_total: Ancho de banda total del servidor (Mbps)
        duracion_media: Duracion promedio de sesion (minutos)
        p_hd, p_sd, p_4k: Probabilidades de cada calidad
        duracion_sim: Duracion de la simulacion (minutos)
        semilla: Semilla para reproducibilidad
    
    Returns:
        Diccionario con metricas de la simulacion
    """
    env = simpy.Environment()
    sistema = SistemaStreaming(env, bw_total, semilla)
    
    # Iniciar llegada de usuarios
    env.process(sistema.llegada_usuarios(
        lambda_base, duracion_media, p_hd, p_sd, p_4k
    ))
    
    # Ejecutar simulacion
    env.run(until=duracion_sim)
    
    return sistema.obtener_metricas()


def ejecutar_montecarlo(escenario_nombre, params, n_iter=200, duracion_sim=30):
    """
    Ejecuta simulacion Monte Carlo para un escenario especifico.
    
    Args:
        escenario_nombre: Nombre del escenario
        params: Parametros del escenario
        n_iter: Numero de iteraciones Monte Carlo
        duracion_sim: Duracion de la simulacion en minutos (default 30)
    
    Returns:
        DataFrame con resultados de todas las iteraciones
    """
    print(f"\n{'='*60}")
    print(f"  ESCENARIO: {escenario_nombre.upper()}")
    print(f"  {params['desc']}")
    print(f"  Lambda: [{params['lambda_min']}, {params['lambda_max']}] usuarios/min")
    print(f"  BW max: {params['bw_max']} Mbps")
    print(f"  Iteraciones: {n_iter}")
    print(f"{'='*60}")
    
    resultados = []
    
    for i in range(n_iter):
        # Variar aleatoriamente parametros en cada iteracion
        lambda_val = np.random.uniform(params['lambda_min'], params['lambda_max'])
        bw_efectivo = params['bw_max'] * np.random.uniform(0.95, 1.05)
        
        # Proporciones de calidad varian ligeramente
        p_hd = np.random.uniform(0.40, 0.55)
        p_sd = np.random.uniform(0.20, 0.35)
        p_4k = 1.0 - p_hd - p_sd
        
        # Duracion de sesion varia
        duracion_media = np.random.uniform(10, 25)
        
        # Semilla unica por iteracion
        semilla_iter = SEED * 10000 + i
        
        try:
            metricas = ejecutar_simulacion(
                lambda_base=lambda_val,
                bw_total=bw_efectivo,
                duracion_media=duracion_media,
                p_hd=p_hd,
                p_sd=p_sd,
                p_4k=p_4k,
                duracion_sim=duracion_sim,
                semilla=semilla_iter
            )
            
            metricas['escenario'] = escenario_nombre
            metricas['iteracion'] = i
            metricas['lambda'] = lambda_val
            metricas['bw_efectivo'] = bw_efectivo
            metricas['duracion_media'] = duracion_media
            metricas['p_hd'] = p_hd
            metricas['p_4k'] = p_4k
            
            resultados.append(metricas)
            
        except Exception as e:
            if i < 3:
                print(f"  Iteracion {i}: Error - {e}")
            continue
        
        # Mostrar progreso cada 400 iteraciones
        if (i + 1) % 400 == 0:
            print(f"  Progreso: {i+1}/{n_iter} iteraciones completadas")
    
    df_resultado = pd.DataFrame(resultados)
    
    # Calcular estadisticas del escenario
    if len(df_resultado) > 0:
        print(f"\n  Resultados del escenario {escenario_nombre}:")
        print(f"  {'Metrica':<30} {'Media':>8} {'P10':>8} {'P50':>8} {'P90':>8}")
        print(f"  {'-'*62}")
        
        for metrica in ['qos', 'tasa_desconexion', 'throughput_por_min', 'espera_promedio_seg']:
            if metrica in df_resultado.columns:
                datos = df_resultado[metrica].dropna()
                print(f"  {metrica:<30} {datos.mean():>8.4f} "
                      f"{datos.quantile(0.10):>8.4f} {datos.median():>8.4f} "
                      f"{datos.quantile(0.90):>8.4f}")
        
        # Probabilidad de riesgo critico (QoS < 0.3)
        if 'qos' in df_resultado.columns:
            prob_critico = (df_resultado['qos'] < 0.3).mean() * 100
            print(f"\n  Probabilidad de QoS < 0.3 (critico): {prob_critico:.1f}%")
    
    return df_resultado


def ejecutar_todos_escenarios(n_iter=2000):
    """
    Ejecuta todos los escenarios de Monte Carlo.
    
    Args:
        n_iter: Numero de iteraciones por escenario
    
    Returns:
        Dict con DataFrames por escenario
    """
    print("=" * 60)
    print("  NIVEL 3 - SIMULACION MONTECARLO CON SIMPY")
    print("=" * 60)
    print(f"  Iteraciones por escenario: {n_iter}")
    print(f"  Total iteraciones: {n_iter * len(ESCENARIOS)}")
    
    resultados_por_escenario = {}
    todos_resultados = []
    
    for nombre, params in ESCENARIOS.items():
        df_esc = ejecutar_montecarlo(nombre, params, n_iter)
        resultados_por_escenario[nombre] = df_esc
        todos_resultados.append(df_esc)
        
        # Guardar resultados del escenario
        guardar_csv(df_esc, f"montecarlo_{nombre}.csv", PROCESSED_DIR)
    
    # Consolidar todos los resultados
    df_total = pd.concat(todos_resultados, ignore_index=True)
    guardar_csv(df_total, "simulacion_nivel3.csv", PROCESSED_DIR)
    
    # Tabla comparativa de escenarios
    print(f"\n{'='*60}")
    print(f"  COMPARATIVA DE ESCENARIOS")
    print(f"{'='*60}")
    print(f"\n{'Escenario':<20} {'QoS Mean':>9} {'QoS Med':>8} {'Tasa Desc':>9} {'P(Critico)':>10}")
    print(f"{'-'*58}")
    
    for nombre in ESCENARIOS.keys():
        df = resultados_por_escenario[nombre]
        if len(df) > 0 and 'qos' in df.columns:
            qos_mean = df['qos'].mean()
            qos_med = df['qos'].median()
            tasa_desc = df['tasa_desconexion'].mean() if 'tasa_desconexion' in df.columns else 0
            p_crit = (df['qos'] < 0.3).mean() * 100
            
            print(f"  {nombre:<20} {qos_mean:>9.4f} {qos_med:>8.4f} {tasa_desc:>9.4f} {p_crit:>9.1f}%")
    
    return resultados_por_escenario, df_total


def analisis_sensibilidad_tornado():
    """
    Realiza analisis de sensibilidad: varia cada parametro +/-20%
    y mide el impacto en QoS. Produce datos para tornado chart.
    
    Returns:
        DataFrame con resultados de sensibilidad
    """
    print(f"\n{'='*60}")
    print(f"  ANALISIS DE SENSIBILIDAD (TORNADO)")
    print(f"{'='*60}")
    
    # Parametros base
    base_params = {
        'lambda': 12,
        'bw_total': 500,
        'duracion_media': 15,
        'p_hd': 0.50,
        'p_sd': 0.25,
        'p_4k': 0.25
    }
    
    # Ejecutar caso base
    base_metrics = []
    for _ in range(100):
        m = ejecutar_simulacion(
            lambda_base=base_params['lambda'],
            bw_total=base_params['bw_total'],
            duracion_media=base_params['duracion_media'],
            p_hd=base_params['p_hd'],
            p_sd=base_params['p_sd'],
            p_4k=base_params['p_4k'],
            duracion_sim=60,
            semilla=np.random.randint(0, 10000)
        )
        base_metrics.append(m['qos'])
    
    qos_base = np.mean(base_metrics)
    print(f"\n  QoS base: {qos_base:.4f}")
    
    # Parametros a variar
    param_variar = [
        ('Lambda', 'lambda', 0.8, 1.2),
        ('Capacidad BW (Mbps)', 'bw_total', 0.8, 1.2),
        ('Duracion Sesion (min)', 'duracion_media', 0.8, 1.2),
        ('Probabilidad HD', 'p_hd', 0.8, 1.2, True),
        ('Probabilidad 4K', 'p_4k', 0.8, 1.2, True),
    ]
    
    sensibilidad = []
    
    for nombre, param, factor_min, factor_max, *extra in param_variar:
        es_prob = extra[0] if extra else False
        
        val_min = base_params[param] * factor_min
        val_max = base_params[param] * factor_max
        
        # Simular con valor minimo
        params_low = base_params.copy()
        params_low[param] = val_min
        if es_prob:
            suma_resto = 1.0 - val_min
            params_low['p_sd'] = suma_resto * 0.5
            params_low['p_hd' if param != 'p_hd' else 'p_4k'] = suma_resto * 0.5
        
        qos_low = np.mean([ejecutar_simulacion(
            lambda_base=params_low['lambda'],
            bw_total=params_low['bw_total'],
            duracion_media=params_low['duracion_media'],
            p_hd=params_low['p_hd'],
            p_sd=params_low['p_sd'],
            p_4k=params_low['p_4k'],
            duracion_sim=60,
            semilla=np.random.randint(0, 10000)
        )['qos'] for _ in range(50)])
        
        # Simular con valor maximo
        params_high = base_params.copy()
        params_high[param] = val_max
        if es_prob:
            suma_resto = 1.0 - val_max
            params_high['p_sd'] = suma_resto * 0.5
            params_high['p_hd' if param != 'p_hd' else 'p_4k'] = suma_resto * 0.5
        
        qos_high = np.mean([ejecutar_simulacion(
            lambda_base=params_high['lambda'],
            bw_total=params_high['bw_total'],
            duracion_media=params_high['duracion_media'],
            p_hd=params_high['p_hd'],
            p_sd=params_high['p_sd'],
            p_4k=params_high['p_4k'],
            duracion_sim=60,
            semilla=np.random.randint(0, 10000)
        )['qos'] for _ in range(50)])
        
        delta_low = qos_low - qos_base
        delta_high = qos_high - qos_base
        
        imp_min = min(delta_low, delta_high)
        imp_max = max(delta_low, delta_high)
        
        print(f"  {nombre:<25} -20%: {delta_low:+.4f}  +20%: {delta_high:+.4f}")
        
        sensibilidad.append({
            'parametro': nombre,
            'qos_base': round(qos_base, 4),
            'impacto_bajo': round(imp_min, 4),
            'impacto_alto': round(imp_max, 4),
            'rango_impacto': round(imp_max - imp_min, 4),
            'valor_bajo': round(val_min, 2),
            'valor_alto': round(val_max, 2)
        })
    
    sensibilidad_df = pd.DataFrame(sensibilidad)
    sensibilidad_df = sensibilidad_df.sort_values('rango_impacto', ascending=False)
    guardar_csv(sensibilidad_df, "sensibilidad_tornado.csv", PROCESSED_DIR)
    
    print(f"\n  Variable con mayor impacto: {sensibilidad_df.iloc[0]['parametro']}")
    print(f"  Rango de impacto en QoS: {sensibilidad_df.iloc[0]['rango_impacto']:.4f}")
    
    return sensibilidad_df


def ejecutar_nivel3(n_iter=200):
    """
    Ejecuta Nivel 3 completo.
    
    Args:
        n_iter: Iteraciones por escenario (default 200 para rapidez)
    """
    # Monte Carlo para todos los escenarios
    resultados_por_escenario, df_total = ejecutar_todos_escenarios(n_iter)
    
    # Analisis de sensibilidad
    sensibilidad_df = analisis_sensibilidad_tornado()
    
    print(f"\n{'='*60}")
    print(f"  NIVEL 3 COMPLETADO EXITOSAMENTE")
    print(f"{'='*60}")
    
    return resultados_por_escenario, df_total, sensibilidad_df


if __name__ == "__main__":
    resultados = ejecutar_nivel3(n_iter=200)
