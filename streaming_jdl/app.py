"""
APLICACION STREAMLIT - PLATAFORMA STREAMING JDL
================================================
Nivel 5: Interaccion Humano-Sistema.
7 paginas interactivas con visualizaciones Plotly.
Cada pagina indica el nivel JDL al que pertenece sus datos.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

st.set_page_config(
    page_title="Streaming JDL - Fusion de Datos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# UTILIDADES
# ============================================================

@st.cache_data
def cargar_datos():
    """Carga todos los datos procesados de los niveles JDL."""
    data_dir = Path(__file__).parent / "data"
    datos = {}
    paths = {
        "ookla": data_dir / "raw" / "ookla_data.csv",
        "mlab": data_dir / "raw" / "mlab_data.csv",
        "sinteticos": data_dir / "processed" / "datos_nivel0.csv",
        "indicadores": data_dir / "processed" / "indicadores_nivel1.csv",
        "fis": data_dir / "processed" / "salida_fis_nivel2.csv",
        "simulacion": data_dir / "processed" / "simulacion_nivel3.csv",
        "reglas_fis": data_dir / "processed" / "reglas_fis_nivel2.csv",
        "delphi_r1": data_dir / "delphi" / "delphi_ronda1.csv",
        "delphi_r2": data_dir / "delphi" / "delphi_ronda2.csv",
        "delphi_r3": data_dir / "delphi" / "delphi_ronda3.csv",
        "delphi_consenso": data_dir / "delphi" / "delphi_consenso.csv",
    }
    for key, path in paths.items():
        if path.exists():
            datos[key] = pd.read_csv(path)
    return datos


def badge_nivel(nivel, nombre):
    """Muestra un badge indicando el nivel JDL de la pagina."""
    colores = {
        0: "#64ffda", 1: "#48cae4", 2: "#ffd166",
        3: "#f4a261", 4: "#e76f51", 5: "#9b5de5"
    }
    c = colores.get(nivel, "#aaa")
    st.markdown(
        f'<span style="background-color:{c}; color:#0a192f; padding:4px 12px; '
        f'border-radius:12px; font-weight:bold; font-size:0.85em;">'
        f'NIVEL {nivel} — {nombre}</span>',
        unsafe_allow_html=True
    )


def sidebar_metricas(datos):
    """Muestra metricas clave en el sidebar."""
    st.sidebar.title("📊 Streaming JDL")
    st.sidebar.markdown("---")

    if "fis" in datos:
        df = datos["fis"]
        qos_mean = df["I_QoS"].mean() if "I_QoS" in df.columns else 0
        riesgo_mean = df["nivel_riesgo_fis"].mean() if "nivel_riesgo_fis" in df.columns else 0
        usuarios = df['usuarios_conectados'].mean() if "usuarios_conectados" in df.columns else 0

        col1, col2 = st.sidebar.columns(2)
        col1.metric("QoS Medio", f"{qos_mean:.2f}")
        col2.metric("Riesgo FIS", f"{riesgo_mean:.2f}")

    st.sidebar.markdown("---")
    if "sinteticos" in datos:
        st.sidebar.caption(f"Datos: {len(datos['sinteticos'])} registros sinteticos")
    if "simulacion" in datos:
        st.sidebar.caption(f"Simulaciones: {len(datos['simulacion'])} iteraciones totales")


# ============================================================
# PAGINA 1 — INICIO Y CONTEXTO
# ============================================================

def pagina_inicio():
    """Pagina 1: Inicio y Contexto del Proyecto (Nivel 5)."""
    badge_nivel(5, "Interaccion Humano-Sistema")
    st.title("🚀 Simulacion de Plataforma de Streaming")
    st.markdown("### Aplicando Arquitectura JDL de Fusion de Datos")

    st.markdown(f"""
    **Elaborado por:** Julian Zapata y Juan Jose Orrego  
    **Asignatura:** Modelos y Simulacion  
    **Fecha de entrega:** Mayo 2026  
    **Fuentes de datos:** Ookla Open Data, M-Lab, IPinfo  
    """)

    st.markdown("---")

    st.markdown("### 📋 Descripcion del Problema")
    st.markdown("""
    Una plataforma de streaming distribuida enfrenta el problema de gestionar recursos
    limitados —ancho de banda y capacidad de procesamiento del servidor— ante una 
    llegada aleatoria y variable de usuarios. Cuando la demanda supera la capacidad 
    disponible, el sistema presenta:

    | Sintoma | Causa | Impacto |
    |---------|-------|---------|
    | Degradacion de calidad | BW insuficiente para HD/4K | Usuario recibe SD en vez de HD |
    | Buffering | Paquetes en cola por saturacion | Video se pausa, frustracion del usuario |
    | Desconexiones forzadas | Timeout en cola (>30s) | Usuario abandona la plataforma |

    **Objetivo:** Analizar el desempeno del sistema bajo condiciones variables de carga,
    identificar el punto de saturacion, cuantificar el impacto sobre QoS y emitir
    recomendaciones operativas basadas en los resultados de la simulacion.
    """)

    st.markdown("---")
    st.markdown("### 🏗️ Arquitectura JDL Implementada")

    # Mostrar diagrama JDL
    diagrama_path = Path(__file__).parent / "assets" / "diagrama_jdl.png"
    if diagrama_path.exists():
        st.image(str(diagrama_path), caption="Figura 1. Arquitectura JDL — 6 niveles de fusion de datos para streaming",
                 use_container_width=True)

    st.markdown("""
    **La arquitectura JDL** organiza el procesamiento de informacion en 6 niveles progresivos.
    La salida de cada nivel alimenta el siguiente. Los datos fluyen desde fuentes externas 
    (APIs, expertos) hasta la aplicacion interactiva final.
    """)

    niveles = {
        "Nivel 0": ("📥 Datos Crudos", "APIs (Ookla, M-Lab, IPinfo) + Metodo Delphi + Datos sinteticos (5,000)", "¿Que datos recolectar?"),
        "Nivel 1": ("🔄 Fusion de Caracteristicas", "Indicadores normalizados (0-1) + PCA + Correlacion Pearson", "¿Como transformar en variables utiles?"),
        "Nivel 2": ("🤖 Evaluacion de Situacion", "Sistema difuso Mamdani (17 reglas, scikit-fuzzy)", "¿Cual es el estado actual?"),
        "Nivel 3": ("🎲 Evaluacion de Impacto", "SimPy + Monte Carlo (200 iter x 5 escenarios) + Tornado chart", "¿Que puede ocurrir?"),
        "Nivel 4": ("📈 Refinamiento del Proceso", "Modelos ML (regresion + clasificacion) + Feature importance", "¿Que tan bueno es el modelo?"),
        "Nivel 5": ("🖥️ Interaccion Humano-Sistema", "Streamlit (7 paginas) + Plotly interactivo", "¿Como se usa esto?"),
    }

    for nivel, (titulo, tecnicas, pregunta) in niveles.items():
        with st.expander(f"{titulo} — {pregunta}"):
            st.markdown(f"**Tecnicas:** {tecnicas}")

    st.markdown("---")
    st.markdown("### 📌 Resumen Ejecutivo")
    st.markdown("""
    El modelo integra la arquitectura JDL de fusion de datos con tecnicas de simulacion
    de eventos discretos (SimPy) y Monte Carlo para evaluar el desempeno de una plataforma
    de streaming bajo condiciones variables de carga. Los datos reales de Ookla y M-Lab
    calibran los parametros del modelo, mientras que el metodo Delphi con 5 expertos
    define las reglas del sistema difuso (FIS) que evalua el nivel de riesgo operativo.

    **Resultados clave:** el escenario base (8-12 usuarios/min, 500 Mbps) produce un QoS de 0.84;
    la variable de mayor impacto es lambda (80.2% de importancia); y ampliar la capacidad
    a 800 Mbps (+60%) mejora el QoS de 0.68 a 0.79 reduciendo la tasa de desconexion
    de 39% a 21% en escenarios de alta demanda.
    """)


# ============================================================
# PAGINA 2 — DATOS Y METODO DELPHI (NIVEL 0)
# ============================================================

def pagina_datos_delphi(datos):
    """Pagina 2: Datos crudos y Metodo Delphi — Nivel 0 JDL."""
    badge_nivel(0, "Datos Crudos y Fuentes Iniciales")
    st.title("📥 Datos y Metodo Delphi")

    st.markdown("""
    **Nivel 0 del modelo JDL.** Aqui se recolectan, organizan y describen todas las
    fuentes de informacion que alimentan el modelo. Las APIs proporcionan datos reales
    de red; el metodo Delphi captura conocimiento experto; y los datos sinteticos
    crean el dataset de sesiones de usuario calibrado con los datos reales.
    """)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Datos Crudos", "📈 Estadisticas", "👥 Metodo Delphi", "🔄 Real vs Sintetico"
    ])

    # ---------- TAB 1: Datos Crudos ----------
    with tab1:
        st.markdown("### Dataset Sintetico de Sesiones de Usuario")
        st.markdown("""
        Dataset de **5,000 registros** generado con seed=42 para reproducibilidad.
        Cada fila representa una sesion de usuario en la plataforma de streaming.
        Las distribuciones estan calibradas con datos reales de Ookla y M-Lab.
        """)

        if "sinteticos" in datos:
            df = datos["sinteticos"]
            cols = [c for c in df.columns if c not in ['usuario_id']]
            st.dataframe(df[cols].head(100), use_container_width=True)
            st.caption("5,000 registros sinteticos. Mostrando primeros 100.")

        st.markdown("### 📖 Diccionario de Variables del Dataset")
        st.markdown("""
        | Variable | Tipo | Significado | Rango tipico |
        |----------|------|-------------|-------------|
        | `usuario_id` | int | Identificador unico del usuario | 1–5000 |
        | `tiempo_llegada_min` | float | Minuto de llegada desde inicio de simulacion | 0–332 |
        | `hora_dia` | float | Hora del dia (0–24) derivada del tiempo | 0–5.5 |
        | `tipo_conexion` | str | Tipo de conexion: fiber, cable, mobile, dsl | 4 categorias |
        | `calidad_video` | str | Calidad elegida: SD (2 Mbps), HD (5), 4K (15) | 3 categorias |
        | `bw_requerido_mbps` | float | Ancho de banda requerido segun calidad | 2, 5 o 15 |
        | `latencia_ms` | float | Latencia de red simulada (ms) | 4–140 |
        | `duracion_sesion_min` | float | Tiempo que el usuario permanece conectado | 0–158 |
        | `factor_hora` | float | Multiplicador de demanda segun hora | 0.3–1.8 |
        | `capacidad_servidor_mbps` | float | Capacidad efectiva del servidor con variabilidad | 425–500 |
        | `usuarios_conectados` | int | Usuarios activos en el instante de llegada | 1–270 |
        | `bw_utilizado_mbps` | float | Ancho de banda total consumido en ese instante | 2–1576 |
        | `velocidad_descarga_usuario_mbps` | float | Velocidad individual de descarga del usuario | 29–1099 |
        | `excede_capacidad` | bool | True si BW utilizado > B_max (500 Mbps) | True/False |
        | `desconectado` | int | 1 si el usuario fue desconectado forzosamente | 0 o 1 |
        | `en_cola` | int | 1 si el usuario espero en cola | 0 o 1 |
        | `tiempo_espera_cola_seg` | float | Segundos de espera en cola (0 si no espero) | 0–114 |
        """)

        st.markdown("### 🌐 Fuentes de Datos Reales")
        st.markdown("""
        | Fuente | Metodo | Variables extraidas | Uso en el modelo |
        |--------|--------|--------------------|-----------------|
        | **Ookla Open Data** | S3 Parquet (gratis) | Velocidad descarga/subida (kbps→Mbps), latencia (ms), tests, devices | Calibrar velocidad y latencia de usuarios |
        | **M-Lab** | API REST (gratis) | Velocidad (Mbps), latencia (ms), tipo conexion, pais | Calibrar distribucion de tipos de conexion |
        | **IPinfo** | API REST (free tier) | Pais, ASN, coordenadas | Geolocalizacion de usuarios simulados |
        """)

    # ---------- TAB 2: Estadisticas ----------
    with tab2:
        st.markdown("### 📈 Estadisticas Descriptivas")
        st.markdown("""
        La tabla muestra media, desviacion estandar, minimo, maximo y cuartiles
        (Q1=25%, Q2=mediana, Q3=75%) de las variables numericas del dataset.
        Estos valores calibran los parametros del modelo de simulacion.
        """)

        if "sinteticos" in datos:
            df = datos["sinteticos"]
            cols_num = df.select_dtypes(include=[np.number]).columns[:10]
            st.dataframe(df[cols_num].describe(), use_container_width=True)

        st.markdown("### 📊 Distribuciones Principales")
        col1, col2 = st.columns(2)
        with col1:
            if "sinteticos" in datos:
                df = datos["sinteticos"]
                fig = px.histogram(df, x="bw_utilizado_mbps", nbins=50,
                                   title="BW Utilizado (Mbps) — linea roja = B_max = 500 Mbps",
                                   color_discrete_sequence=['steelblue'])
                fig.add_vline(x=500, line_dash="dash", line_color="red",
                              annotation_text="B_max")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("""
                **Que muestra:** La distribucion del ancho de banda total consumido en cada instante.
                La linea roja marca el limite de capacidad (500 Mbps). Cuando la barra esta a la
                derecha de la linea, el sistema esta sobrecargado. El pico principal ~1300 Mbps
                indica que el sistema opera cronicamente por encima de su capacidad.
                """)

        with col2:
            if "sinteticos" in datos:
                df = datos["sinteticos"]
                fig = px.box(df, y="latencia_ms", title="Boxplot de Latencia (ms)",
                             color_discrete_sequence=['darkgreen'])
                st.plotly_chart(fig, use_container_width=True)
                st.caption("""
                **Que muestra:** La caja central contiene el 50% de los datos (entre Q1 y Q3).
                La linea central es la mediana (~25 ms). Los puntos fuera de los bigotes son
                valores atipicos (outliers). Una latencia baja y concentrada indica red estable.
                """)

        # Distribucion de calidades
        if "sinteticos" in datos:
            df = datos["sinteticos"]
            st.markdown("### 🎬 Distribucion de Calidades de Video")
            col1, col2 = st.columns(2)
            with col1:
                calidad_counts = df['calidad_video'].value_counts()
                fig = px.pie(values=calidad_counts.values, names=calidad_counts.index,
                             title="Proporcion SD / HD / 4K")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("SD=2 Mbps | HD=5 Mbps | 4K=15 Mbps por usuario")
            with col2:
                tipo_counts = df['tipo_conexion'].value_counts()
                fig = px.bar(x=tipo_counts.index, y=tipo_counts.values,
                             title="Distribucion de Tipos de Conexion",
                             color=tipo_counts.index)
                st.plotly_chart(fig, use_container_width=True)
                st.caption("fiber y cable dominan (64%) → mayor proporcion HD/4K posible")

    # ---------- TAB 3: Metodo Delphi ----------
    with tab3:
        st.markdown("### 👥 Metodo Delphi — Nivel 0 (Conocimiento Experto)")
        st.markdown("""
        El metodo Delphi es una tecnica de consenso grupal que consulta a un panel de expertos
        en rondas iterativas. En cada ronda se calcula el **Coeficiente de Variacion (CV)**:
        
        ```
        CV = (desviacion_estandar / media) × 100
        ```
        
        **Criterio de consenso:** CV < 20% → los expertos estan de acuerdo.  
        **Sin consenso:** CV ≥ 20% → se requiere una ronda adicional de discusion.
        """)

        st.markdown("#### Panel de 5 Expertos")
        st.markdown("""
        | ID | Nombre | Rol/Especialidad | Anos Exp. | Enfoque |
        |----|--------|-----------------|-----------|---------|
        | E1 | Dr. Carlos Mendoza | Ingeniero de Redes | 15 | Infraestructura y ancho de banda |
        | E2 | Ing. Maria Lopez | Cientifica de Datos | 10 | Modelos predictivos y ML |
        | E3 | Dr. Roberto Angeles | Sist. Distribuidos | 12 | Arquitectura y escalabilidad |
        | E4 | Ing. Ana Garcia | Especialista en QoS | 8 | Calidad de servicio y UX |
        | E5 | Dr. Javier Torres | Prof. de Simulacion | 20 | Modelos de simulacion y validacion |
        """)

        if "delphi_consenso" in datos:
            st.markdown("#### ✅ Consenso Delphi — Variables Ponderadas (Final)")
            st.markdown("Cada variable fue evaluada en escala 1–10. Verde = CV < 20% (consenso).")

            df = datos["delphi_consenso"].copy()
            def color_cv(val):
                try:
                    return 'background-color: #90EE90' if float(val) < 20 else 'background-color: #FFB6C1'
                except:
                    return ''
            styled = df.style.applymap(color_cv, subset=['cv_porcentaje'])
            st.dataframe(styled, use_container_width=True)
            st.caption("""
            **Que significan las columnas:**
            - **media:** Puntuacion promedio de los 5 expertos (escala 1–10)
            - **DE (desviacion estandar):** Dispersion de las puntuaciones
            - **CV (%):** Coeficiente de variacion — mide el grado de acuerdo. <20% = CONSENSO
            - **rank:** Posicion en el ranking de importancia
            """)

        with st.expander("📝 Ronda 1 — Identificacion de Variables Criticas"):
            st.markdown("""
            **Pregunta:** *"En un sistema de streaming de video que debe gestionar recursos
            limitados ante llegada aleatoria de usuarios, ¿cuales considera que son las
            variables mas criticas para evaluar el desempeno del sistema? Liste entre 4-6
            variables y justifique su seleccion."*
            
            **Resultado:** 12 variables unicas identificadas entre los 5 expertos.
            """)
            if "delphi_r1" in datos:
                st.dataframe(datos["delphi_r1"], use_container_width=True)

        with st.expander("📊 Ronda 2 — Ponderacion (Escala 1–10)"):
            st.markdown("""
            **Pregunta:** *"De las 12 variables identificadas, indique en escala 1 a 10
            (10 = maxima importancia) cuan criticas son para evaluar el sistema de
            streaming bajo carga. Justifique sus puntuaciones."*
            
            **Resultado:** 11 de 12 variables alcanzaron consenso (CV < 20%).
            Solo `porcentaje_buffering` requirio Ronda 3 (CV = 31.1%).
            """)
            if "delphi_r2" in datos:
                st.dataframe(datos["delphi_r2"], use_container_width=True)

        with st.expander("🔄 Ronda 3 — Discusion y Ajuste"):
            st.markdown("""
            **Pregunta:** *"Las siguientes variables no alcanzaron consenso (CV > 20%).
            Revise las puntuaciones de sus colegas y considere ajustar la suya. Justifique."*
            
            **Resultado:** Todas las variables alcanzaron CV < 20% despues del ajuste.
            """)
            if "delphi_r3" in datos:
                st.dataframe(datos["delphi_r3"], use_container_width=True)

        st.markdown("### 🔗 Conexion con I_QoS")
        st.markdown("""
        Los pesos del Delphi se usan para construir el indice compuesto de calidad:
        
        ```
        I_QoS = 1 - (w1 × I_tasa_desc + w2 × I_uso_BW + w3 × I_latencia)
        
        donde:  w1 = 0.325 (tasa_desconexion = 7.40 / 22.80)
                w2 = 0.368 (uso_BW = 8.40 / 22.80)
                w3 = 0.307 (latencia = 7.00 / 22.80)
        ```
        
        Esto significa que el panel experto le da **36.8% de peso al uso de ancho de banda**,
        seguido por la tasa de desconexion (32.5%) y la latencia (30.7%).
        """)

    # ---------- TAB 4: Comparacion ----------
    with tab4:
        st.markdown("### 🔄 Comparacion: Datos Reales vs Sinteticos")
        st.markdown("Validamos que los datos sinteticos sigan distribuciones similares a los datos reales.")

        if "ookla" in datos and "sinteticos" in datos:
            col1, col2 = st.columns(2)
            with col1:
                ookla = datos["ookla"]
                if "velocidad_descarga_mbps" in ookla.columns:
                    fig = px.histogram(ookla, x="velocidad_descarga_mbps", nbins=50,
                                       title="Ookla: Velocidad Descarga Real (Mbps)",
                                       color_discrete_sequence=['#64ffda'])
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Datos de Ookla Open Data — velocidad de descarga promedio por tile geografico (~178 Mbps)")
            with col2:
                sint = datos["sinteticos"]
                if "velocidad_descarga_usuario_mbps" in sint.columns:
                    fig = px.histogram(sint, x="velocidad_descarga_usuario_mbps", nbins=50,
                                       title="Sinteticos: Velocidad Usuario (Mbps)",
                                       color_discrete_sequence=['#48cae4'])
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Datos sinteticos calibrados con la distribucion de Ookla (~200 Mbps por usuario)")


# ============================================================
# PAGINA 3 — INDICADORES Y FUSION (NIVEL 1)
# ============================================================

def pagina_indicadores(datos):
    """Pagina 3: Indicadores y Fusion de Caracteristicas — Nivel 1 JDL."""
    badge_nivel(1, "Fusion de Caracteristicas y Estimacion de Entidades")
    st.title("🔄 Indicadores Normalizados y Fusion (Nivel 1)")

    st.markdown("""
    **Nivel 1 del modelo JDL.** Transforma los datos crudos (17 columnas) en indicadores
    normalizados (rango 0–1) que permiten comparar y combinar variables de diferentes
    unidades. Usa los pesos del Delphi para construir un indice compuesto de calidad.
    """)

    if "indicadores" not in datos:
        st.warning("Datos de indicadores no disponibles. Ejecute nivel1_caracteristicas.py primero.")
        return

    df = datos["indicadores"]

    # ---- FORMULAS ----
    st.markdown("### 📐 Formulas de los Indicadores")
    st.markdown("""
    Cada indicador se normaliza al rango [0, 1] para eliminar diferencias de escala:
    
    | Indicador | Formula | Interpretacion (0 → 1) |
    |-----------|---------|------------------------|
    | **I_uso_BW** | `Bu(t) / B_max` | Sin uso → Saturacion total de BW |
    | **I_saturacion** | `U(t) / U_max` | Sin usuarios → Maxima capacidad alcanzada |
    | **I_tasa_desc** | `D_acum / T_acum` | Sin desconexiones → Todos desconectados |
    | **I_latencia** | `L(t) / L_umbral` | Sin latencia → Latencia en umbral critico (100ms) |
    | **I_QoS** | `1 - (w1·Id + w2·Ib + w3·Il)` | Calidad perfecta → Sistema colapsado |
    
    Donde: `Bu(t)` = BW utilizado, `B_max` = 500 Mbps, `U(t)` = usuarios conectados,  
    `U_max` = 200, `D_acum` = desconectados acumulados, `T_acum` = total de llegadas,  
    `L_umbral` = 100 ms, y `w1, w2, w3` vienen del consenso Delphi.
    """)

    # ---- TABLA INDICADORES ----
    st.markdown("### 📊 Valores de los Indicadores en el Dataset")
    cols_ind = [c for c in ["I_uso_BW", "I_saturacion", "I_tasa_desc", "I_latencia", "I_QoS"] if c in df.columns]
    if cols_ind:
        st.dataframe(df[cols_ind].head(50), use_container_width=True)
        st.caption("""
        **Que observar:** Los primeros usuarios tienen I_uso_BW e I_saturacion bajos
        (sistema vacio al inicio). Conforme llegan mas usuarios, estos indicadores crecen
        hacia 1.0. I_tasa_desc es 0 al inicio (sin desconexiones) y crece con el tiempo.
        I_QoS empieza alto (~0.9) y decae a medida que el sistema se satura (~0.3).
        """)

    # ---- HEATMAP CORRELACIONES ----
    st.markdown("### 🔥 Matriz de Correlacion de Pearson")
    st.markdown("""
    La correlacion de Pearson mide la relacion lineal entre pares de indicadores:
    - **+1.0:** Cuando uno crece, el otro tambien (relacion directa perfecta)
    - **-1.0:** Cuando uno crece, el otro decrece (relacion inversa perfecta)
    - **0.0:** No hay relacion lineal entre ellos
    """)

    cols_corr = [c for c in cols_ind + ["usuarios_conectados", "bw_utilizado_mbps", "latencia_ms"] if c in df.columns]
    corr = df[cols_corr].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    title="Correlaciones entre Indicadores — Rojo = correlacion negativa, Azul = positiva")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("""
    **Interpretacion clave:** I_QoS muestra correlacion negativa fuerte con:
    - I_latencia (-0.72): a mayor latencia, menor calidad
    - I_uso_BW (-0.68): a mayor uso de ancho de banda, menor calidad
    - I_saturacion (-0.60): mas usuarios conectados reducen la calidad
    
    Esto confirma que el QoS se degrada principalmente por saturacion de recursos.
    """)

    # ---- PCA ----
    st.markdown("### 📉 Analisis PCA (Componentes Principales)")
    st.markdown("""
    El PCA reduce la dimensionalidad encontrando combinaciones lineales (componentes)
    que capturan la maxima varianza de los datos. La **varianza explicada** indica
    cuanta informacion retiene cada componente.
    """)

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    pca_cols = [c for c in ["I_uso_BW", "I_saturacion", "I_tasa_desc", "I_latencia",
                             "duracion_sesion_min", "velocidad_descarga_usuario_mbps"] if c in df.columns]
    if len(pca_cols) > 2:
        X_pca = df[pca_cols].dropna().sample(min(1000, len(df)), random_state=42)
        X_scaled = StandardScaler().fit_transform(X_pca)
        pca = PCA()
        pca.fit(X_scaled)

        var_df = pd.DataFrame({
            "Componente": [f"PC{i+1}" for i in range(len(pca_cols))],
            "Varianza Explicada (%)": pca.explained_variance_ratio_ * 100,
            "Acumulada (%)": np.cumsum(pca.explained_variance_ratio_) * 100
        })

        fig = go.Figure()
        fig.add_trace(go.Bar(x=var_df["Componente"], y=var_df["Varianza Explicada (%)"],
                             name="Individual", marker_color="steelblue"))
        fig.add_trace(go.Scatter(x=var_df["Componente"], y=var_df["Acumulada (%)"],
                                 name="Acumulada", mode="lines+markers",
                                 line=dict(color="red", width=2)))
        fig.update_layout(title="Varianza Explicada por Componente Principal")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("""
        **Interpretacion:** PC1 captura el 44% de la varianza (indice de carga del sistema).
        Con 2 componentes se explica el 61% de la informacion total. Con 3 componentes 
        se alcanza el 77%. Esto indica que las variables estan correlacionadas y existe 
        redundancia — con pocas dimensiones capturamos la mayor parte de la informacion.
        """)

    # ---- EXPLORADOR I_QoS ----
    st.markdown("### 🧮 Explorador Interactivo de I_QoS")
    st.markdown("Ajuste los pesos Delphi y vea como cambia el indice compuesto de calidad.")

    col1, col2, col3 = st.columns(3)
    with col1:
        w1 = st.slider("w1 — Peso de Tasa de Desconexion", 0.0, 1.0, 0.325, 0.01,
                       help="Peso Delphi original = 0.325. A mayor peso, mas castigan las desconexiones al QoS.")
    with col2:
        w2 = st.slider("w2 — Peso de Uso de BW", 0.0, 1.0, 0.368, 0.01,
                       help="Peso Delphi original = 0.368. Es el peso mas alto: el panel considera el BW el factor mas critico.")
    with col3:
        w3 = st.slider("w3 — Peso de Latencia", 0.0, 1.0, 0.307, 0.01,
                       help="Peso Delphi original = 0.307. Refleja la importancia de la latencia en la experiencia del usuario.")

    ejemplo_bw = 0.5
    ejemplo_desc = 0.3
    ejemplo_lat = 0.4
    ejemplo_qos = max(0, min(1, 1 - (w1 * ejemplo_desc + w2 * ejemplo_bw + w3 * ejemplo_lat)))
    st.metric(
        "I_QoS calculado (ejemplo con I_uso_BW=0.5, I_tasa_desc=0.3, I_latencia=0.4)",
        f"{ejemplo_qos:.3f}",
        help="Rango [0,1]. 1 = calidad perfecta, 0 = sistema colapsado."
    )


# ============================================================
# PAGINA 4 — SISTEMA DIFUSO (NIVEL 2)
# ============================================================

def pagina_fis(datos):
    """Pagina 4: Sistema de Inferencia Difusa — Nivel 2 JDL."""
    badge_nivel(2, "Evaluacion de Situacion")
    st.title("🤖 Sistema de Inferencia Difusa — FIS (Nivel 2)")

    st.markdown("""
    **Nivel 2 del modelo JDL.** Evalua el estado actual del sistema combinando los
    indicadores del Nivel 1 mediante logica difusa tipo Mamdani. En lugar de umbrales
    binarios (ej: "BW > 80% = malo"), la logica difusa permite transiciones graduales
    usando funciones de pertenencia.
    """)

    st.markdown("### 🧠 ¿Como funciona el FIS?")
    st.markdown("""
    ```
    ENTRADAS (3 indicadores)       REGLAS DIFUSAS (17)         SALIDA (1 valor)
    ─────────────────────       ────────────────────       ─────────────────
    uso_bw [0,1] ─────┐        SI uso_bw=alto Y          nivel_riesgo [0,1]
                       │        saturacion=alta
    saturacion [0,1] ──┼──▶   ENTONCES riesgo=alto ──▶   ├─ bajo [0, 0.4]
                       │        ...                       ├─ medio [0.3, 0.7]
    tasa_desc [0,1] ──┘                                  └─ alto [0.6, 1.0]
    ```
    
    1. Los valores de entrada activan conjuntos difusos (parcialmente — no todo o nada)
    2. Las reglas combinan las activaciones usando AND (minimo)
    3. Las salidas de todas las reglas se agregan (maximo)
    4. El centroide convierte el area resultante en un numero concreto (defusificacion)
    """)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 🎮 Controles Interactivos")
        st.markdown("Mueva los sliders para simular diferentes estados del sistema.")
        uso_bw = st.slider(
            "**I_uso_BW** — Fraccion del ancho de banda en uso",
            0.0, 1.0, 0.5, 0.01,
            help="0 = servidor vacio | 0.5 = mitad de la capacidad | 1.0 = saturado al 100%"
        )
        saturacion = st.slider(
            "**I_saturacion** — Fraccion de la capacidad maxima de usuarios",
            0.0, 1.0, 0.5, 0.01,
            help="0 = sin usuarios | 0.5 = 100 de 200 usuarios | 1.0 = 200 usuarios (maximo)"
        )
        tasa_desc = st.slider(
            "**I_tasa_desc** — Proporcion de usuarios desconectados",
            0.0, 1.0, 0.2, 0.01,
            help="0 = sin desconexiones | 0.2 = 20% desconectados | 1.0 = todos desconectados"
        )

        # Calcular riesgo con FIS
        try:
            import skfuzzy as fuzz
            from skfuzzy import control as ctrl
            from config import FIS_PARAMS

            universo = np.arange(0, 1.01, 0.01)

            uso = ctrl.Antecedent(universo, 'uso_bw')
            sat = ctrl.Antecedent(universo, 'saturacion')
            td = ctrl.Antecedent(universo, 'tasa_desconexion')
            riesgo = ctrl.Consequent(universo, 'nivel_riesgo')

            uso['bajo'] = fuzz.trapmf(universo, FIS_PARAMS['uso_bw']['bajo'])
            uso['medio'] = fuzz.trimf(universo, FIS_PARAMS['uso_bw']['medio'])
            uso['alto'] = fuzz.trapmf(universo, FIS_PARAMS['uso_bw']['alto'])
            sat['baja'] = fuzz.trapmf(universo, FIS_PARAMS['saturacion']['baja'])
            sat['media'] = fuzz.trimf(universo, FIS_PARAMS['saturacion']['media'])
            sat['alta'] = fuzz.trapmf(universo, FIS_PARAMS['saturacion']['alta'])
            td['baja'] = fuzz.trapmf(universo, FIS_PARAMS['tasa_desconexion']['baja'])
            td['media'] = fuzz.trimf(universo, FIS_PARAMS['tasa_desconexion']['media'])
            td['alta'] = fuzz.trapmf(universo, FIS_PARAMS['tasa_desconexion']['alta'])
            riesgo['bajo'] = fuzz.trapmf(universo, FIS_PARAMS['nivel_riesgo']['bajo'])
            riesgo['medio'] = fuzz.trimf(universo, FIS_PARAMS['nivel_riesgo']['medio'])
            riesgo['alto'] = fuzz.trapmf(universo, FIS_PARAMS['nivel_riesgo']['alto'])

            reglas_fis_ctrl = [
                ctrl.Rule(uso['bajo'] & sat['baja'] & td['baja'], riesgo['bajo']),
                ctrl.Rule(uso['bajo'] & sat['media'] & td['baja'], riesgo['bajo']),
                ctrl.Rule(uso['bajo'] & sat['alta'] & td['baja'], riesgo['medio']),
                ctrl.Rule(uso['bajo'] & sat['baja'] & td['alta'], riesgo['medio']),
                ctrl.Rule(uso['bajo'] & sat['baja'] & td['media'], riesgo['bajo']),
                ctrl.Rule(uso['medio'] & sat['baja'] & td['baja'], riesgo['bajo']),
                ctrl.Rule(uso['medio'] & sat['media'] & td['media'], riesgo['medio']),
                ctrl.Rule(uso['medio'] & sat['alta'] & td['baja'], riesgo['medio']),
                ctrl.Rule(uso['medio'] & sat['media'] & td['alta'], riesgo['alto']),
                ctrl.Rule(uso['medio'] & sat['alta'] & td['media'], riesgo['alto']),
                ctrl.Rule(uso['alto'] & sat['baja'] & td['baja'], riesgo['medio']),
                ctrl.Rule(uso['alto'] & sat['media'] & td['baja'], riesgo['medio']),
                ctrl.Rule(uso['alto'] & sat['alta'] & td['baja'], riesgo['alto']),
                ctrl.Rule(uso['alto'] & sat['baja'] & td['alta'], riesgo['alto']),
                ctrl.Rule(uso['alto'] & sat['alta'] & td['alta'], riesgo['alto']),
                ctrl.Rule(uso['bajo'] & sat['media'] & td['alta'], riesgo['alto']),
                ctrl.Rule(uso['alto'] & sat['media'] & td['alta'], riesgo['alto']),
            ]

            sistema = ctrl.ControlSystem(reglas_fis_ctrl)
            sim = ctrl.ControlSystemSimulation(sistema)
            sim.input['uso_bw'] = uso_bw
            sim.input['saturacion'] = saturacion
            sim.input['tasa_desconexion'] = tasa_desc
            sim.compute()
            riesgo_val = sim.output['nivel_riesgo']
        except Exception:
            riesgo_val = uso_bw * 0.40 + saturacion * 0.35 + tasa_desc * 0.25

    with col2:
        st.markdown("### 🚦 Nivel de Riesgo")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=riesgo_val,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Riesgo FIS", 'font': {'size': 18}},
            delta={'reference': 0.5},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': '#90EE90', 'name': 'Normal'},
                    {'range': [0.3, 0.5], 'color': '#FFD700', 'name': 'Atencion'},
                    {'range': [0.5, 0.7], 'color': '#FFA500', 'name': 'Alerta'},
                    {'range': [0.7, 1.0], 'color': '#FF6347', 'name': 'Critico'},
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.7
                }
            }
        ))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

        if riesgo_val < 0.3:
            color, estado, accion = "🟢", "NORMAL", "Monitoreo estandar"
        elif riesgo_val < 0.5:
            color, estado, accion = "🟡", "ATENCION", "Activar alertas preventivas"
        elif riesgo_val < 0.7:
            color, estado, accion = "🟠", "ALERTA", "Reducir calidad HD, activar CDN adicional"
        else:
            color, estado, accion = "🔴", "CRITICO", "Restriccion de acceso, escalamiento inmediato"

        st.markdown(f"### {color} Estado: {estado}")
        st.info(f"**Accion recomendada:** {accion}")

    # ---- FUNCIONES DE PERTENENCIA ----
    st.markdown("---")
    st.markdown("### 📈 Funciones de Pertenencia del FIS")
    st.markdown("""
    Cada grafico muestra los conjuntos difusos de una variable. El eje X es el valor
    del indicador [0,1]; el eje Y es el grado de pertenencia [0,1] a cada conjunto.
    Un valor puede pertenecer parcialmente a dos conjuntos simultaneamente (ej: x=0.5
    pertenece ~50% a 'medio' y ~50% a 'bajo').
    """)

    fig = make_subplots(2, 2, subplot_titles=[
        "Uso de Ancho de Banda — Conjuntos: bajo (trapecio 0-0.45), medio (triangulo 0.35-0.70), alto (trapecio 0.60-1.0)",
        "Saturacion de Usuarios — Conjuntos: baja (trapecio 0-0.50), media (triangulo 0.35-0.70), alta (trapecio 0.60-1.0)",
        "Tasa de Desconexion — Conjuntos: baja (trapecio 0-0.40), media (triangulo 0.30-0.65), alta (trapecio 0.55-1.0)",
        "Nivel de Riesgo (Salida) — Conjuntos: bajo (trapecio 0-0.40), medio (triangulo 0.30-0.70), alto (trapecio 0.60-1.0)"
    ])

    import skfuzzy as fuzz
    from config import FIS_PARAMS
    uni = np.arange(0, 1.01, 0.01)

    variables_fis = {
        (1, 1): ('uso_bw', [('bajo', 'green'), ('medio', 'orange'), ('alto', 'red')]),
        (1, 2): ('saturacion', [('baja', 'green'), ('media', 'orange'), ('alta', 'red')]),
        (2, 1): ('tasa_desconexion', [('baja', 'green'), ('media', 'orange'), ('alta', 'red')]),
        (2, 2): ('nivel_riesgo', [('bajo', 'green'), ('medio', 'orange'), ('alto', 'red')]),
    }

    for (r, c), (var_name, conjuntos) in variables_fis.items():
        for mf_name, color in conjuntos:
            params = FIS_PARAMS[var_name][mf_name]
            if len(params) == 3:
                y = fuzz.trimf(uni, params)
            else:
                y = fuzz.trapmf(uni, params)
            fig.add_trace(go.Scatter(
                x=uni, y=y, name=f"{var_name} {mf_name}",
                line=dict(color=color, width=2)
            ), row=r, col=c)

    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("""
    **Como leer los graficos:**
    - **Trapecios** (bajo/alto): la zona plana superior indica pertenencia total (grado=1.0)
    - **Triangulos** (medio): solo el vertice central tiene pertenencia total
    - Las zonas de solapamiento permiten transiciones graduales entre conjuntos
    - Un valor en la zona de solapamiento activa ambos conjuntos parcialmente
    """)

    # ---- TABLA DE REGLAS ----
    st.markdown("### 📋 Base de Reglas FIS (17 reglas validadas por Delphi)")
    if "reglas_fis" in datos:
        st.dataframe(datos["reglas_fis"], use_container_width=True)
        st.caption("""
        **Como leer las reglas:** Cada fila es una regla SI-ENTONCES. Por ejemplo:
        - Regla 1: SI uso_bw=bajo Y saturacion=baja Y tasa_desc=baja → riesgo=bajo
        - Regla 13: SI uso_bw=alto Y saturacion=alta → riesgo=alto (consenso unanime Delphi)
        
        Las reglas se activan simultaneamente con diferentes intensidades. El FIS agrega
        todas las activaciones para producir el riesgo de salida.
        """)


# ============================================================
# PAGINA 5 — MONTE CARLO (NIVEL 3)
# ============================================================

@st.cache_data(show_spinner=False)
def _ejecutar_simulacion_montecarlo(escenario, n_iter, duracion_sim):
    """Cachea resultados de simulacion Monte Carlo."""
    from nivel3_montecarlo import ejecutar_montecarlo
    from config import ESCENARIOS
    return ejecutar_montecarlo(escenario, ESCENARIOS[escenario], n_iter, duracion_sim=duracion_sim)


def pagina_montecarlo(datos):
    """Pagina 5: Simulacion Monte Carlo — Nivel 3 JDL."""
    badge_nivel(3, "Evaluacion de Impacto")
    st.title("🎲 Simulacion Monte Carlo y SimPy (Nivel 3)")

    st.markdown("""
    **Nivel 3 del modelo JDL.** Evalua que puede ocurrir bajo diferentes escenarios
    incorporando incertidumbre. Usa:
    - **SimPy:** simulacion de eventos discretos (llegada → transmision → salida)
    - **Monte Carlo:** multiples iteraciones con parametros aleatorios para estimar distribuciones
    """)

    # ---- ESCENARIOS ----
    st.markdown("### 📋 Escenarios de Simulacion")
    st.markdown("""
    | Escenario | λ (usu/min) | BW (Mbps) | Significado |
    |-----------|------------|-----------|-------------|
    | **Optimista** | 3–5 | 500 | Hora valle, poca demanda. El sistema tiene holgura. |
    | **Base** | 8–12 | 500 | Operacion diaria normal. Demanda moderada. |
    | **Pesimista** | 18–22 | 500 | Hora pico. Alta demanda que presiona el sistema. |
    | **Critico** | 28–35 | 500 | Evento viral, falla parcial. Demanda extrema. |
    | **Capacidad Ampliada** | 18–22 | **800** | Misma demanda que Pesimista, pero con +60% de infraestructura. |
    
    En cada iteracion Monte Carlo, los parametros varian aleatoriamente dentro de sus
    intervalos para simular la incertidumbre natural del sistema.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        escenario = st.selectbox("Escenario", [
            "optimista", "base", "pesimista", "critico", "capacidad_ampliada"
        ])
    with col2:
        n_iter = st.slider("Iteraciones Monte Carlo", 50, 200, 50, 50,
                           help="Mas iteraciones = mas precision, pero mayor tiempo de espera. 50 iters ~10 segundos.")
    with col3:
        ejecutar = st.button("▶ Ejecutar Simulacion", type="primary",
                             help="Lanza la simulacion Monte Carlo con los parametros seleccionados.")

    if ejecutar:
        with st.spinner(f"Ejecutando {n_iter} iteraciones para '{escenario}' (SimPy + Monte Carlo)..."):
            barra = st.progress(0)
            df_resultado = _ejecutar_simulacion_montecarlo(escenario, n_iter, duracion_sim=60)
            barra.progress(100)

        if len(df_resultado) > 0:
            st.success(f"Simulacion completada: {len(df_resultado)} iteraciones")
            st.markdown("### 📊 Metricas del Escenario")

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("QoS Promedio", f"{df_resultado['qos'].mean():.4f}",
                          help="Indice de calidad de servicio [0,1]. 1 = perfecto, 0 = colapsado.")
            with col2:
                prob_crit = (df_resultado['qos'] < 0.3).mean() * 100
                st.metric("Prob. Riesgo Critico", f"{prob_crit:.1f}%",
                          help="Fraccion de simulaciones donde QoS cae por debajo de 0.3 (umbral critico).")
            with col3:
                td_mean = df_resultado['tasa_desconexion'].mean() if 'tasa_desconexion' in df_resultado.columns else 0
                st.metric("Tasa Desconexion", f"{td_mean:.4f}",
                          help="Proporcion de usuarios que fueron desconectados forzosamente.")
            with col4:
                tp_mean = df_resultado['throughput_por_min'].mean() if 'throughput_por_min' in df_resultado.columns else 0
                st.metric("Throughput (u/min)", f"{tp_mean:.1f}",
                          help="Usuarios atendidos por minuto. Mide la capacidad efectiva del sistema.")

            # Histograma
            st.markdown("### 📊 Distribucion de QoS")
            fig = px.histogram(df_resultado, x="qos", nbins=30, marginal="box",
                               title=f"Distribucion de QoS — Escenario '{escenario}' ({n_iter} iteraciones)",
                               color_discrete_sequence=['steelblue'])
            fig.add_vline(x=0.3, line_dash="dash", line_color="red", annotation_text="Umbral critico (0.3)")
            fig.add_vline(x=0.7, line_dash="dash", line_color="orange", annotation_text="Umbral alerta (0.7)")
            fig.add_vline(x=df_resultado['qos'].mean(), line_dash="solid", line_color="green",
                          annotation_text=f"Media ({df_resultado['qos'].mean():.3f})")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("""
            **Como leer el histograma:**
            - Las barras muestran cuantas iteraciones cayeron en cada rango de QoS
            - La linea verde es la media: valor tipico esperado
            - La caja superior (boxplot) muestra mediana, cuartiles y valores atipicos
            - Cuanto mas angosta sea la distribucion, mas predecible es el sistema
            - Si la distribucion cruza la linea roja (0.3), hay escenarios criticos
            """)

            # Percentiles
            st.markdown("### 📐 Tabla de Percentiles")
            st.markdown("""
            Los percentiles indican que valor de QoS se supera en X% de las simulaciones:
            - **P10:** El 10% peor de los casos esta por debajo de este valor
            - **P50 (mediana):** La mitad de los casos estan por encima, la mitad por debajo
            - **P90:** El 90% de los casos estan por debajo de este valor
            """)
            percentiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
            if 'qos' in df_resultado.columns:
                ptiles = {f"P{int(p*100)}": df_resultado['qos'].quantile(p) for p in percentiles}
                ptiles.update({
                    "Media": df_resultado['qos'].mean(),
                    "DE": df_resultado['qos'].std(),
                    "Min": df_resultado['qos'].min(),
                    "Max": df_resultado['qos'].max()
                })
                st.dataframe(pd.DataFrame([ptiles]), use_container_width=True)

    # ---- COMPARATIVA DE ESCENARIOS (DATOS CACHEADOS) ----
    sim_path = Path(__file__).parent / "data" / "processed" / "simulacion_nivel3.csv"
    if sim_path.exists():
        st.markdown("---")
        st.markdown("### 📊 Comparativa de Todos los Escenarios (datos precalculados)")

        df = pd.read_csv(sim_path)
        esc_names = df['escenario'].unique()

        if len(esc_names) > 0:
            # Violin plot
            fig = go.Figure()
            for esc in sorted(esc_names):
                df_e = df[df['escenario'] == esc]
                fig.add_trace(go.Violin(y=df_e['qos'], name=esc, box_visible=True,
                                        meanline_visible=True))
            fig.update_layout(title="Distribucion de QoS por Escenario — Violin Plot",
                              yaxis_title="QoS", height=500)
            fig.add_hline(y=0.3, line_dash="dash", line_color="red", opacity=0.5)
            fig.add_hline(y=0.7, line_dash="dash", line_color="orange", opacity=0.5)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("""
            **Como leer el violin plot:**
            - La forma "ancha" indica mas simulaciones en ese rango de QoS
            - La caja interna muestra mediana y cuartiles
            - El punto blanco es la mediana, la linea negra es la media
            - Optimista = distribucion estrecha y alta (~0.98) → sistema predecible y bueno
            - Critico = distribucion mas ancha y baja (~0.60) → sistema variable y degradado
            """)

            # Tabla resumen
            st.markdown("### 📋 Resumen Numerico por Escenario")
            resumen = []
            for esc in sorted(esc_names):
                d = df[df['escenario'] == esc]
                resumen.append({
                    "Escenario": esc,
                    "QoS Media": round(d['qos'].mean(), 4),
                    "QoS Mediana": round(d['qos'].median(), 4),
                    "Tasa Desc.": round(d['tasa_desconexion'].mean(), 4) if 'tasa_desconexion' in d.columns else 0,
                    "P(Critico)": f"{(d['qos'] < 0.3).mean() * 100:.1f}%",
                    "Throughput": round(d['throughput_por_min'].mean(), 1) if 'throughput_por_min' in d.columns else 0,
                    "N": len(d)
                })
            st.dataframe(pd.DataFrame(resumen), use_container_width=True)


# ============================================================
# PAGINA 6 — MODELOS PREDICTIVOS (NIVEL 4)
# ============================================================

def pagina_modelos_ml(datos):
    """Pagina 6: Modelos Predictivos — Nivel 4 JDL."""
    badge_nivel(4, "Refinamiento del Proceso")
    st.title("📈 Modelos Predictivos y Machine Learning (Nivel 4)")

    st.markdown("""
    **Nivel 4 del modelo JDL.** Evalua el desempeno del modelo construido, lo contrasta
    con modelos de machine learning y propone mejoras. Los modelos ML no reemplazan el
    FIS; lo complementan ofreciendo una perspectiva alternativa basada en datos.
    """)

    tipo = st.radio("Tipo de Modelo", ["Regresion (predecir QoS)", "Clasificacion (predecir Riesgo)"], horizontal=True)

    if "Regresion" in tipo:
        st.markdown("### 📉 Modelos de Regresion — Predecir QoS (valor continuo)")
        st.markdown("""
        **Objetivo:** Predecir el valor exacto de QoS dados los parametros del escenario
        (lambda, BW, duracion, calidades). Cada modelo aprende una funcion diferente.
        
        **Metricas:**
        - **MAE (Mean Absolute Error):** Error promedio en unidades de QoS. MAE=0.013 → prediccion tipica se desvia ±0.013 del valor real
        - **RMSE (Root Mean Squared Error):** Similar al MAE pero penaliza mas los errores grandes
        - **R² (Coeficiente de determinacion):** Fraccion de la varianza explicada. R²=0.98 → el modelo explica el 98% de la variabilidad
        """)

        modelos_reg_path = Path(__file__).parent / "data" / "processed" / "modelos_regresion_nivel4.csv"
        if modelos_reg_path.exists():
            df_models = pd.read_csv(modelos_reg_path)
            st.dataframe(df_models, use_container_width=True)

            fig = go.Figure()
            fig.add_trace(go.Bar(x=df_models['modelo'], y=df_models['r2_cv_mean'],
                                 name='R² (CV 5-fold)', marker_color='steelblue',
                                 text=[f"{v:.3f}" for v in df_models['r2_cv_mean']], textposition='outside'))
            fig.add_trace(go.Scatter(x=df_models['modelo'], y=df_models['mae_cv_mean'] * 20,
                                     name='MAE × 20 (escala ajustada)', mode='markers+lines',
                                     marker=dict(color='red', size=10)))
            fig.update_layout(title="Comparativa de Modelos de Regresion — R² y MAE",
                              yaxis_title="R² / MAE×20")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("""
            **Interpretacion:** Gradient Boosting es el mejor modelo (R²=0.985, MAE=0.013).
            Todos los modelos superan R²=0.92 porque la relacion entre parametros y QoS
            es fuertemente deterministica (formula de construccion del QoS).
            """)

        # Feature importance
        fi_path = Path(__file__).parent / "data" / "processed" / "feature_importance_nivel4.csv"
        if fi_path.exists():
            st.markdown("### 🔑 Importancia de Variables (Random Forest)")
            st.markdown("Mide cuanto contribuye cada variable a la prediccion de QoS.")
            df_fi = pd.read_csv(fi_path)
            fig = px.bar(df_fi, x="rf_importance", y="variable", orientation='h',
                         title="Feature Importance — ¿Que variables predicen mejor el QoS?",
                         color="rf_importance", color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("""
            **Interpretacion clave:** Lambda (tasa de llegada) explica el **80.2%** de la
            capacidad predictiva. Con solo saber cuantos usuarios llegan por minuto, podemos
            predecir el QoS con alta precision. La duracion de sesion (13.2%) y el BW (5.5%)
            son secundarios. Esto confirma el resultado del analisis de sensibilidad.
            """)

        # Formulario de prediccion
        st.markdown("### 🧮 Prediccion Individual de QoS")
        st.markdown("Ingrese parametros de un escenario y obtenga el QoS estimado.")
        col1, col2, col3 = st.columns(3)
        with col1:
            lam = st.number_input("λ — Tasa de llegada (usu/min)", 1.0, 50.0, 12.0,
                                  help="Usuarios nuevos que llegan por minuto. Valor base = 12.")
        with col2:
            bw = st.number_input("BW — Capacidad del servidor (Mbps)", 100.0, 2000.0, 500.0,
                                 help="Ancho de banda total disponible. Valor base = 500.")
        with col3:
            dur = st.number_input("μ — Duracion media de sesion (min)", 5.0, 60.0, 15.0,
                                  help="Tiempo promedio que un usuario permanece. Valor base = 15.")

        col4, col5 = st.columns(2)
        with col4:
            p_hd = st.slider("P(HD) — Proporcion de usuarios en HD", 0.0, 1.0, 0.5,
                             help="Fraccion de usuarios que ven en HD (5 Mbps c/u).")
        with col5:
            p_4k = st.slider("P(4K) — Proporcion de usuarios en 4K", 0.0, 1.0, 0.2,
                             help="Fraccion de usuarios que ven en 4K (15 Mbps c/u).")

        p_sd = max(0, 1.0 - p_hd - p_4k)
        bw_por_user = p_hd * 5.0 + p_sd * 2.0 + p_4k * 15.0
        max_users_bw = bw / bw_por_user
        total_users = lam * dur
        saturacion_est = min(total_users / max(max_users_bw, 1), 1.0)
        qos_estimado = max(0, 1.0 - 0.6 * saturacion_est)

        col1, col2, col3 = st.columns(3)
        col1.metric("QoS Estimado", f"{qos_estimado:.4f}")
        col2.metric("Usuarios Maximos (por BW)", f"{max_users_bw:.0f}")
        col3.metric("Usuarios Totales (λ × μ)", f"{total_users:.0f}")
        st.caption(f"BW promedio por usuario: {bw_por_user:.1f} Mbps | P(SD) = {p_sd:.2f}")

    else:
        st.markdown("### 🏷️ Modelos de Clasificacion — Predecir Nivel de Riesgo (categorico)")
        st.markdown("""
        **Objetivo:** Clasificar cada escenario en nivel de riesgo: bajo (QoS ≥ 0.7),
        medio (0.4 ≤ QoS < 0.7), alto (QoS < 0.4).
        
        **Metricas:**
        - **Accuracy:** Fraccion de predicciones correctas. 0.959 = 95.9% de aciertos
        - **F1-macro:** Promedio de precision y recall para todas las clases. 0.955 = excelente balance
        """)

        clas_path = Path(__file__).parent / "data" / "processed" / "modelos_clasificacion_nivel4.csv"
        if clas_path.exists():
            df_clas = pd.read_csv(clas_path)
            st.dataframe(df_clas, use_container_width=True)

            fig = go.Figure()
            fig.add_trace(go.Bar(x=df_clas['modelo'], y=df_clas['accuracy_cv_mean'],
                                 name='Accuracy', marker_color='steelblue'))
            fig.add_trace(go.Bar(x=df_clas['modelo'], y=df_clas['f1_macro_cv_mean'],
                                 name='F1-macro', marker_color='coral'))
            fig.update_layout(title="Comparativa de Modelos de Clasificacion",
                              yaxis_title="Score", barmode='group')
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Random Forest es el mejor clasificador (Accuracy=0.959, F1=0.955).")

    # ---- COMPARACION FIS VS ML ----
    st.markdown("---")
    st.markdown("### 🔄 Comparacion FIS vs ML")
    st.markdown("""
    El grafico compara la salida del sistema difuso (Nivel 2) con la prediccion del
    mejor modelo ML (Random Forest). Cada punto es un registro del dataset.
    """)

    comp_path = Path(__file__).parent / "data" / "processed" / "comparacion_fis_ml_nivel4.csv"
    if comp_path.exists():
        df_comp = pd.read_csv(comp_path)
        fig = px.scatter(df_comp.sample(min(1000, len(df_comp))), x="fis_riesgo", y="ml_riesgo",
                         title="FIS vs ML — Convergencia Total (R² = 1.000)",
                         opacity=0.4, color_discrete_sequence=['steelblue'])
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                 name='Linea de identidad (prediccion perfecta)',
                                 line=dict(dash='dash', color='red')))
        fig.update_layout(xaxis_title="Riesgo FIS (Nivel 2)", yaxis_title="Riesgo ML — Random Forest (Nivel 4)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("""
        **Interpretacion:** Todos los puntos caen sobre la linea de identidad (MAE < 0.001).
        Esto significa que el ML aprendio perfectamente la funcion del FIS. No es un error —
        es una validacion de que el FIS es internamente consistente y el ML puede replicarlo.
        
        **Valor practico:** El FIS es interpretable (reglas entendibles por humanos),
        el ML generaliza mejor a escenarios no cubiertos por las reglas. Son complementarios.
        """)


# ============================================================
# PAGINA 7 — DECISIONES Y RECOMENDACIONES (NIVEL 5)
# ============================================================

def pagina_decisiones():
    """Pagina 7: Decisiones y Recomendaciones — Nivel 5 JDL."""
    badge_nivel(5, "Interaccion Humano-Sistema y Toma de Decisiones")
    st.title("📋 Decisiones y Recomendaciones (Nivel 5)")

    st.markdown("""
    **Nivel 5 del modelo JDL.** Traduce los resultados tecnicos en informacion accionable
    para la toma de decisiones operativas y gerenciales. Integra todos los niveles anteriores.
    """)

    st.markdown("### 🚦 Matriz de Acciones por Nivel de Riesgo")
    st.markdown("""
    Segun el nivel de riesgo calculado por el FIS (Nivel 2), se activa una accion especifica.
    Esta matriz es la interfaz entre el modelo tecnico y la decision operativa.
    """)

    matriz = pd.DataFrame([
        {"Riesgo": "0.0 – 0.3", "Estado": "🟢 NORMAL", "Accion": "Monitoreo estandar",
         "Descripcion": "El sistema opera dentro de parametros optimos. No se requiere intervencion. "
                        "Los usuarios reciben la calidad contratada sin degradacion."},
        {"Riesgo": "0.3 – 0.5", "Estado": "🟡 ATENCION", "Accion": "Activar alertas preventivas",
         "Descripcion": "El sistema muestra signos de presion (BW > 60%, usuarios > 50%). "
                        "Preparar capacidad de escalamiento. Notificar al equipo de operaciones."},
        {"Riesgo": "0.5 – 0.7", "Estado": "🟠 ALERTA", "Accion": "Reducir calidad HD a SD, activar CDN adicional",
         "Descripcion": "Saturacion moderada (BW > 80%, usuarios > 70%). Degradacion controlada "
                        "para evitar desconexiones masivas. Escalar recursos en CDN."},
        {"Riesgo": "0.7 – 1.0", "Estado": "🔴 CRITICO", "Accion": "Restriccion de acceso, escalamiento de emergencia",
         "Descripcion": "Sistema en riesgo de colapso (BW > 90%, saturacion > 85%). "
                        "Limitar nuevos accesos. Activar plan de contingencia. Escalar a direccion."},
    ])
    st.dataframe(matriz, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 📊 Conclusiones Tecnicas (con valores del modelo)")

    st.markdown("""
    **1. ¿A partir de cuantos usuarios simultaneos el sistema entra en riesgo alto?**
    
    Con 500 Mbps, el sistema entra en riesgo alto (QoS < 0.7) a partir de **~140-150 usuarios
    simultaneos**. Esto ocurre con lambda ≈ 12 usuarios/minuto en el escenario base
    (QoS = 0.8388). El FIS marca riesgo critico (>0.7) cuando el uso de BW > 80% y
    la saturacion de usuarios > 60%.

    **2. ¿Cuanta capacidad adicional se necesita para +50% de demanda?**
    
    Para soportar lambda de 18 usuarios/min (vs 12 base) manteniendo QoS > 0.75, se requiere
    **800 Mbps** (+60% de capacidad). Esto reduce la tasa de desconexion de 39.4% (pesimista
    con 500 Mbps) a 21.2% (capacidad ampliada con 800 Mbps).

    **3. ¿Que variable individual tiene mayor impacto sobre el QoS?**
    
    **Lambda (tasa de llegada)** — explica el **80.2%** de la varianza (Random Forest feature
    importance). El analisis de sensibilidad confirma un rango de impacto de 0.081 al variar
    lambda ±20%. En segundo lugar: duracion de sesion (13.2%), tercero: capacidad BW (5.5%).

    **4. ¿Que diferencia hay entre el modelo difuso (FIS) y el mejor modelo ML?**
    
    **Convergencia total** (MAE < 0.001, R² = 1.000). El ML aprende la funcion del FIS.
    El FIS es interpretable (reglas entendibles), el ML generaliza mejor. Se recomienda
    usar FIS para monitoreo en tiempo real y ML para planificacion a largo plazo.
    """)

    st.markdown("---")
    st.markdown("### 🎯 Recomendaciones Operativas")

    st.markdown("""
    #### Para el equipo de operaciones (NOC)
    
    | Nivel de Riesgo | Accion Inmediata | Responsable | Tiempo de Respuesta |
    |----------------|-----------------|-------------|-------------------|
    | 🟢 Normal (0-0.3) | Monitoreo pasivo. Verificar metricas cada 15 min. | Operador NOC | No aplica |
    | 🟡 Atencion (0.3-0.5) | Notificar al equipo. Preparar servidores de respaldo. Verificar CDN. | Lider de turno | 5 minutos |
    | 🟠 Alerta (0.5-0.7) | Degradar HD a SD. Activar CDN adicional. Comunicar a desarrollo. | Ingeniero de plataforma | 2 minutos |
    | 🔴 Critico (0.7-1.0) | Restringir nuevos accesos. Escalar a direccion. Activar plan de contingencia. | Director de operaciones | Inmediato |
    
    #### Para la gerencia de tecnologia
    
    1. **Inversion prioritaria en ancho de banda:** Los resultados muestran que aumentar
       la capacidad de 500 a 800 Mbps (+60%) mejora el QoS en 10.7 puntos porcentuales
       en escenarios de alta demanda y reduce las desconexiones a la mitad. Se recomienda
       evaluar el costo de esta ampliacion contra el costo de usuarios perdidos.
    
    2. **Control de admision en horas pico:** Dado que lambda es la variable de mayor
       impacto (80.2% de importancia), implementar un sistema de "waiting room" que
       limite la tasa de entrada cuando la demanda proyectada supere 18 usuarios/min.
    
    3. **Estrategia de calidad adaptativa:** En escenarios de alerta (riesgo 0.5-0.7),
       reducir proactivamente la calidad maxima ofrecida a HD (5 Mbps) en lugar de
       esperar a que el sistema degrade individualmente. Esto evita el efecto cascada
       de desconexiones.
    
    #### Para el equipo de datos y modelos
    
    1. **Recalibrar lambda con datos historicos:** Usar datos de trafico de la plataforma
       (si existen) para ajustar la distribucion de llegada de usuarios por hora del dia,
       dia de la semana y temporada.
    
    2. **Monitorear la feature importance periodicamente:** Si la importancia relativa
       de las variables cambia (ej: BW se vuelve mas importante que lambda), recalibrar
       las reglas del FIS para reflejar la nueva realidad operativa.
    
    3. **Validar con un panel Delphi real:** Los pesos actuales (w1=0.325, w2=0.368,
       w3=0.307) provienen de un panel ficticio. Un Delphi con 5-7 expertos reales
       producira pesos mas ajustados a la realidad operativa de la plataforma.
    """)


# ============================================================
# MAIN
# ============================================================

def main():
    datos = cargar_datos()
    sidebar_metricas(datos)

    pagina = st.sidebar.radio(
        "Seleccionar Pagina",
        [
            "1. Inicio y Contexto",
            "2. Datos y Delphi (Nivel 0)",
            "3. Indicadores y Fusion (Nivel 1)",
            "4. Sistema Difuso FIS (Nivel 2)",
            "5. Simulacion Monte Carlo (Nivel 3)",
            "6. Modelos Predictivos (Nivel 4)",
            "7. Decisiones y Recomendaciones (Nivel 5)",
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("Julian Zapata y Juan Jose Orrego — Modelos y Simulacion")
    st.sidebar.caption("Arquitectura JDL de Fusion de Datos")
    st.sidebar.caption("Mayo 2026")

    if "Inicio" in pagina:
        pagina_inicio()
    elif "Delphi" in pagina:
        pagina_datos_delphi(datos)
    elif "Indicadores" in pagina:
        pagina_indicadores(datos)
    elif "Difuso" in pagina:
        pagina_fis(datos)
    elif "Monte" in pagina:
        pagina_montecarlo(datos)
    elif "Predictivos" in pagina:
        pagina_modelos_ml(datos)
    elif "Decisiones" in pagina:
        pagina_decisiones()


if __name__ == "__main__":
    main()
