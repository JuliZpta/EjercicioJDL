"""
NIVEL 2 - EVALUACION DE SITUACION MEDIANTE SISTEMA DE INFERENCIA DIFUSA
========================================================================
Objetivo: producir una evaluacion integrada del estado actual del sistema
de streaming a partir de los indicadores fusionados del Nivel 1.

Implementa un sistema de inferencia difusa tipo Mamdani usando scikit-fuzzy.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import SEED, PROCESSED_DIR, FIS_PARAMS
from utils import guardar_csv, cargar_csv

np.random.seed(SEED)


def cargar_indicadores_nivel1():
    """Carga los indicadores del Nivel 1."""
    ruta = PROCESSED_DIR / "indicadores_nivel1.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontro {ruta}. Ejecute nivel1_caracteristicas.py primero.")
    df = pd.read_csv(ruta)
    print(f"✓ Indicadores Nivel 1 cargados: {len(df)} registros")
    return df


def construir_sistema_difuso():
    """
    Construye el sistema de inferencia difusa tipo Mamdani.
    
    Variables de entrada:
    - uso_bw: universo [0, 1] - conjuntos: bajo, medio, alto
    - saturacion: universo [0, 1] - conjuntos: baja, media, alta
    - tasa_desconexion: universo [0, 1] - conjuntos: baja, media, alta
    
    Variable de salida:
    - nivel_riesgo: universo [0, 1] - conjuntos: bajo, medio, alto
    
    Returns:
        Tuple (sim, uso_bw, saturacion, tasa_desc, nivel_riesgo)
    """
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    print("\n--- Construyendo Sistema de Inferencia Difusa (Mamdani) ---")

    # Rango universal
    x_universe = np.arange(0, 1.01, 0.01)

    # ---- ANTECEDENTES (Variables de entrada) ----
    uso_bw_var = ctrl.Antecedent(x_universe, 'uso_bw')
    saturacion_var = ctrl.Antecedent(x_universe, 'saturacion')
    tasa_desc_var = ctrl.Antecedent(x_universe, 'tasa_desconexion')

    # ---- CONSECUENTE (Variable de salida) ----
    nivel_riesgo_var = ctrl.Consequent(x_universe, 'nivel_riesgo')

    # ---- Funciones de pertenencia ----
    # uso_bw
    p = FIS_PARAMS["uso_bw"]
    uso_bw_var['bajo'] = fuzz.trapmf(uso_bw_var.universe, p["bajo"])
    uso_bw_var['medio'] = fuzz.trimf(uso_bw_var.universe, p["medio"])
    uso_bw_var['alto'] = fuzz.trapmf(uso_bw_var.universe, p["alto"])

    # saturacion
    p = FIS_PARAMS["saturacion"]
    saturacion_var['baja'] = fuzz.trapmf(saturacion_var.universe, p["baja"])
    saturacion_var['media'] = fuzz.trimf(saturacion_var.universe, p["media"])
    saturacion_var['alta'] = fuzz.trapmf(saturacion_var.universe, p["alta"])

    # tasa_desconexion
    p = FIS_PARAMS["tasa_desconexion"]
    tasa_desc_var['baja'] = fuzz.trapmf(tasa_desc_var.universe, p["baja"])
    tasa_desc_var['media'] = fuzz.trimf(tasa_desc_var.universe, p["media"])
    tasa_desc_var['alta'] = fuzz.trapmf(tasa_desc_var.universe, p["alta"])

    # nivel_riesgo (salida)
    p = FIS_PARAMS["nivel_riesgo"]
    nivel_riesgo_var['bajo'] = fuzz.trapmf(nivel_riesgo_var.universe, p["bajo"])
    nivel_riesgo_var['medio'] = fuzz.trimf(nivel_riesgo_var.universe, p["medio"])
    nivel_riesgo_var['alto'] = fuzz.trapmf(nivel_riesgo_var.universe, p["alto"])

    # ---- BASE DE REGLAS (15+ reglas validadas por Delphi) ----
    print("\nBase de Reglas (validada por panel Delphi):")
    print("-" * 55)

    reglas_definiciones = [
        # (uso_bw, saturacion, tasa_desc) -> riesgo | justificacion Delphi
        ("bajo", "baja", "baja", "bajo",
         "E1,E4: Con baja demanda y poca saturacion, sistema opera normal"),
        ("bajo", "media", "baja", "bajo",
         "E3: Saturacion media sin sobrecarga de BW es manejable"),
        ("bajo", "alta", "baja", "medio",
         "E2,E5: Alta saturacion de usuarios anticipa degradacion"),
        ("bajo", "baja", "alta", "medio",
         "E4: Desconexiones altas son sintoma de problema, aunque BW este libre"),
        ("bajo", "baja", "media", "bajo",
         "E1: BW bajo con usuarios pocos, sistema estable"),

        ("medio", "baja", "baja", "bajo",
         "E1,E3: BW medio con pocos usuarios, aun hay margen"),
        ("medio", "media", "media", "medio",
         "E1-E5 (CONSENSO): Punto medio en todas las variables = riesgo medio"),
        ("medio", "alta", "baja", "medio",
         "E3: Muchos usuarios con BW medio, se acerca a saturacion"),
        ("medio", "media", "alta", "alto",
         "E4: Desconexiones altas + BW medio indican problema serio"),
        ("medio", "alta", "media", "alto",
         "E2,E5: Combinacion de alta saturacion y desconexion media es critica"),

        ("alto", "baja", "baja", "medio",
         "E3: BW alto con pocos usuarios puede indicar ineficiencia"),
        ("alto", "media", "baja", "medio",
         "E1: BW alto con saturacion media, sistema bajo presion"),
        ("alto", "alta", "baja", "alto",
         "E1-E5 (CONSENSO): BW alto + saturacion alta = riesgo alto"),
        ("alto", "baja", "alta", "alto",
         "E4: Desconexiones altas independientemente de otras variables"),
        ("alto", "alta", "alta", "alto",
         "E1-E5 (CONSENSO UNANIME): Maximo riesgo, intervencion inmediata"),

        # Reglas adicionales con "independiente" (cualquier valor)
        # tasa_desconexion alta -> riesgo alto (independiente)
        ("bajo", "media", "alta", "alto",
         "E4: Tasa de desconexion alta es critica (regla independiente)"),
        ("alto", "media", "alta", "alto",
         "E4: Tasa de desconexion alta domina sobre otras variables"),
    ]

    reglas = []
    reglas_tabla = []

    for i, (bw, sat, td, riesgo, justif) in enumerate(reglas_definiciones):
        # Convertir strings a objetos Antecedent
        cond_bw = uso_bw_var[bw]
        cond_sat = saturacion_var[sat]
        cond_td = tasa_desc_var[td]
        cons = nivel_riesgo_var[riesgo]

        # Todas las reglas usan AND entre las 3 condiciones
        regla = ctrl.Rule(cond_bw & cond_sat & cond_td, cons)
        reglas.append(regla)

        reglas_tabla.append({
            "regla_id": i + 1,
            "uso_bw": bw,
            "saturacion": sat,
            "tasa_desconexion": td,
            "nivel_riesgo": riesgo,
            "justificacion_delphi": justif
        })

        print(f"  R{i+1:>2}: SI uso_bw={bw:<5} Y saturacion={sat:<5} "
              f"Y tasa_desc={td:<5} => riesgo={riesgo}")

    print(f"\n  Total reglas: {len(reglas)}")

    # Guardar tabla de reglas
    reglas_df = pd.DataFrame(reglas_tabla)
    guardar_csv(reglas_df, "reglas_fis_nivel2.csv", PROCESSED_DIR)

    # ---- Construir sistema de control ----
    sistema_ctrl = ctrl.ControlSystem(reglas)
    sim = ctrl.ControlSystemSimulation(sistema_ctrl)

    print("  Sistema Mamdani construido exitosamente")

    return sim, uso_bw_var, saturacion_var, tasa_desc_var, nivel_riesgo_var, reglas_tabla


def evaluar_riesgo_fis(df, sim):
    """
    Evalua el nivel de riesgo para cada registro del dataset usando el FIS.
    
    Args:
        df: DataFrame con indicadores del Nivel 1
        sim: Simulacion del sistema de control difuso
    
    Returns:
        DataFrame con columna nivel_riesgo_fis agregada
    """
    print(f"\n--- Evaluando Riesgo FIS para {len(df)} registros ---")

    riesgos = []
    errores = 0

    for idx in range(len(df)):
        try:
            sim.input['uso_bw'] = df.iloc[idx]['I_uso_BW']
            sim.input['saturacion'] = df.iloc[idx]['I_saturacion']
            sim.input['tasa_desconexion'] = df.iloc[idx]['I_tasa_desc']
            sim.compute()
            riesgos.append(sim.output['nivel_riesgo'])
        except Exception as e:
            errores += 1
            riesgos.append(np.nan)

    df['nivel_riesgo_fis'] = riesgos

    if errores > 0:
        print(f"  Advertencia: {errores} registros con error en FIS")
        df['nivel_riesgo_fis'] = df['nivel_riesgo_fis'].fillna(df['nivel_riesgo_fis'].median())

    # Categorizar riesgo
    def cat_riesgo(val):
        if pd.isna(val):
            return "no_evaluado"
        if val < 0.3:
            return "bajo"
        elif val < 0.5:
            return "medio"
        elif val < 0.7:
            return "alto"
        else:
            return "critico"

    df['categoria_riesgo'] = df['nivel_riesgo_fis'].apply(cat_riesgo)

    print(f"\n  Riesgo promedio: {df['nivel_riesgo_fis'].mean():.4f}")
    print(f"  Riesgo mediana:  {df['nivel_riesgo_fis'].median():.4f}")

    print(f"\n  Distribucion de categorias:")
    for cat in ["bajo", "medio", "alto", "critico"]:
        count = (df['categoria_riesgo'] == cat).sum()
        pct = count / len(df) * 100
        print(f"    {cat}: {count} registros ({pct:.1f}%)")

    return df


def visualizar_funciones_pertenencia(uso_bw_var, saturacion_var, tasa_desc_var, nivel_riesgo_var):
    """
    Guarda graficos de funciones de pertenencia (se usaran en Streamlit).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import skfuzzy as fuzz

    print("\n--- Generando graficos de funciones de pertenencia ---")

    assets_dir = Path(__file__).parent.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # uso_bw
    for mf in ['bajo', 'medio', 'alto']:
        axes[0, 0].plot(uso_bw_var.universe, fuzz.interp_membership(
            uso_bw_var.universe, uso_bw_var[mf].mf, uso_bw_var.universe),
            label=mf)
    axes[0, 0].set_title('Uso de Ancho de Banda')
    axes[0, 0].legend()
    axes[0, 0].set_xlabel('Indice (0-1)')
    axes[0, 0].set_ylabel('Pertenencia')
    axes[0, 0].grid(True, alpha=0.3)

    # saturacion
    for mf in ['baja', 'media', 'alta']:
        axes[0, 1].plot(saturacion_var.universe, fuzz.interp_membership(
            saturacion_var.universe, saturacion_var[mf].mf, saturacion_var.universe),
            label=mf)
    axes[0, 1].set_title('Saturacion de Usuarios')
    axes[0, 1].legend()
    axes[0, 1].set_xlabel('Indice (0-1)')
    axes[0, 1].set_ylabel('Pertenencia')
    axes[0, 1].grid(True, alpha=0.3)

    # tasa_desconexion
    for mf in ['baja', 'media', 'alta']:
        axes[1, 0].plot(tasa_desc_var.universe, fuzz.interp_membership(
            tasa_desc_var.universe, tasa_desc_var[mf].mf, tasa_desc_var.universe),
            label=mf)
    axes[1, 0].set_title('Tasa de Desconexion')
    axes[1, 0].legend()
    axes[1, 0].set_xlabel('Indice (0-1)')
    axes[1, 0].set_ylabel('Pertenencia')
    axes[1, 0].grid(True, alpha=0.3)

    # nivel_riesgo
    for mf in ['bajo', 'medio', 'alto']:
        axes[1, 1].plot(nivel_riesgo_var.universe, fuzz.interp_membership(
            nivel_riesgo_var.universe, nivel_riesgo_var[mf].mf, nivel_riesgo_var.universe),
            label=mf)
    axes[1, 1].set_title('Nivel de Riesgo (Salida)')
    axes[1, 1].legend()
    axes[1, 1].set_xlabel('Indice (0-1)')
    axes[1, 1].set_ylabel('Pertenencia')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(assets_dir / "funciones_pertenencia_fis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Guardado: assets/funciones_pertenencia_fis.png")

    return assets_dir


def ejecutar_nivel2():
    """
    Ejecuta todas las tareas del Nivel 2.
    """
    print("=" * 60)
    print("  NIVEL 2 - SISTEMA DE INFERENCIA DIFUSA (MAMDANI)")
    print("  Arquitectura JDL de Fusion de Datos")
    print("=" * 60)

    # Cargar indicadores
    df = cargar_indicadores_nivel1()

    # Construir FIS
    sim, uso_bw, saturacion, tasa_desc, nivel_riesgo, reglas_tabla = construir_sistema_difuso()

    # Evaluar riesgo para cada registro
    df = evaluar_riesgo_fis(df, sim)

    # Visualizar funciones de pertenencia
    visualizar_funciones_pertenencia(uso_bw, saturacion, tasa_desc, nivel_riesgo)

    # Guardar resultado
    columnas_salida = [
        "usuario_id", "I_uso_BW", "I_saturacion", "I_tasa_desc",
        "I_latencia", "I_QoS", "nivel_riesgo_fis", "categoria_riesgo",
        "usuarios_conectados", "bw_utilizado_mbps", "desconectado"
    ]
    cols_disp = [c for c in columnas_salida if c in df.columns]
    guardar_csv(df[cols_disp], "salida_fis_nivel2.csv", PROCESSED_DIR)

    print("\n" + "=" * 60)
    print("  NIVEL 2 COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    print(f"  Reglas FIS: {len(reglas_tabla)}")
    print(f"  Riesgo FIS promedio: {df['nivel_riesgo_fis'].mean():.4f}")
    print(f"  Registros evaluados: {len(df)}")

    return df


if __name__ == "__main__":
    df_resultado = ejecutar_nivel2()
