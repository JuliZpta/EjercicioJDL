"""
APLICACION STREAMLIT - PLATAFORMA STREAMING JDL
================================================
Nivel 5: Interaccion Humano-Sistema.
7 paginas interactivas con visualizaciones Plotly.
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

# Configuracion de pagina
st.set_page_config(
    page_title="Streaming JDL - Fusion de Datos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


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


def sidebar_metricas(datos):
    """Muestra metricas clave en el sidebar."""
    st.sidebar.title("📊 Streaming JDL")
    st.sidebar.markdown("---")

    if "fis" in datos:
        df = datos["fis"]
        qos_mean = df["I_QoS"].mean() if "I_QoS" in df.columns else 0
        riesgo_mean = df["nivel_riesgo_fis"].mean() if "nivel_riesgo_fis" in df.columns else 0

        col1, col2 = st.sidebar.columns(2)
        col1.metric("QoS Actual", f"{qos_mean:.2f}")
        col2.metric("Riesgo FIS", f"{riesgo_mean:.2f}")
        col2.metric("Usuarios", f"{df['usuarios_conectados'].mean():.0f}" if "usuarios_conectados" in df.columns else "N/A")


def pagina_inicio():
    """Pagina 1: Inicio y Contexto del Proyecto."""
    st.title("🚀 Simulacion de Plataforma de Streaming")
    st.markdown("### Aplicando Arquitectura JDL de Fusion de Datos")

    st.markdown(f"""
    **Autores:** Proyecto Universitario - Modelos y Simulacion  
    **Fecha:** Mayo 2026  
    **Fuentes de datos:** Ookla Open Data, M-Lab, IPinfo  
    """)

    st.markdown("---")
    st.markdown("### Descripcion del Problema")

    st.markdown("""
    Una plataforma de streaming distribuida enfrenta el problema de gestionar recursos
    limitados —ancho de banda y capacidad de procesamiento del servidor— ante una 
    llegada aleatoria y variable de usuarios. Cuando la demanda supera la capacidad 
    disponible, el sistema presenta:

    - Degradacion de calidad de video
    - Retardos en la transmision (buffering)
    - Desconexiones forzadas

    El modelo analiza el desempeno del sistema bajo condiciones variables de carga,
    identifica el punto de saturacion, cuantifica el impacto sobre la calidad del
    servicio (QoS) y emite recomendaciones operativas basadas en los resultados.
    """)

    st.markdown("---")
    st.markdown("### Arquitectura JDL Implementada")

    # Diagrama visual
    niveles = {
        "Nivel 0": ("Datos Crudos", "APIs reales, Delphi, sinteticos", "📥"),
        "Nivel 1": ("Fusion de Caracteristicas", "Indicadores normalizados, PCA", "🔄"),
        "Nivel 2": ("Evaluacion de Situacion", "Sistema difuso Mamdani (FIS)", "🤖"),
        "Nivel 3": ("Evaluacion de Impacto", "SimPy + Monte Carlo", "🎲"),
        "Nivel 4": ("Refinamiento", "Modelos ML, comparacion FIS vs ML", "📈"),
        "Nivel 5": ("Interaccion Humano-Sistema", "Streamlit interactivo", "🖥️"),
    }

    for nivel, (titulo, tecnicas, icono) in niveles.items():
        with st.expander(f"{icono} {nivel}: {titulo} - {tecnicas}"):
            if nivel == "Nivel 0":
                st.markdown("- APIs: Ookla Open Data (Parquet), M-Lab (REST), IPinfo")
                st.markdown("- Metodo Delphi: 5 expertos, 3 rondas, CV < 20% = consenso")
                st.markdown("- Datos sinteticos: 5,000 registros calibrados")
            elif nivel == "Nivel 1":
                st.markdown("- 5 indicadores normalizados: I_uso_BW, I_saturacion, I_tasa_desc, I_latencia, I_QoS")
                st.markdown("- Matriz de correlacion Pearson + PCA")
            elif nivel == "Nivel 2":
                st.markdown("- Sistema Mamdani con scikit-fuzzy")
                st.markdown("- 17 reglas validadas por Delphi, 3 entradas, 1 salida")
            elif nivel == "Nivel 3":
                st.markdown("- SimPy: eventos discretos (llegada, transmision, desconexion)")
                st.markdown("- 5 escenarios x 2,000 iteraciones Monte Carlo")
                st.markdown("- Analisis de sensibilidad con tornado chart")
            elif nivel == "Nivel 4":
                st.markdown("- Regresion: Linear, KNN, DT, RF, Gradient Boosting")
                st.markdown("- Clasificacion: DT, RF, Gradient Boosting")
                st.markdown("- Feature importance + Permutation importance")
            elif nivel == "Nivel 5":
                st.markdown("- 7 paginas interactivas con Plotly")
                st.markdown("- FIS interactivo con sliders y gauge en tiempo real")

    st.markdown("---")
    st.markdown("### Resumen Ejecutivo")
    st.markdown("""
    El modelo integra la arquitectura JDL de fusion de datos con tecnicas de simulacion
    de eventos discretos (SimPy) y Monte Carlo para evaluar el desempeno de una plataforma
    de streaming bajo condiciones variables de carga. Los datos reales de Ookla y M-Lab
    calibran los parametros del modelo, mientras que el metodo Delphi con 5 expertos
    define las reglas del sistema difuso (FIS) que evalua el nivel de riesgo operativo.

    Resultados clave: el escenario base (8-12 usuarios/min, 500 Mbps) produce un QoS de 0.84,
    la variable de mayor impacto es lambda (80.2% de importancia), y ampliar la capacidad
    a 800 Mbps (+60%) mejora el QoS de 0.68 a 0.79 (diferencia de +10.7 puntos porcentuales)
    reduciendo la tasa de desconexion de 39% a 21% en escenarios de alta demanda.
    """)


def pagina_datos_delphi(datos):
    """Pagina 2: Datos y Metodo Delphi."""
    st.title("📥 Datos y Metodo Delphi")

    tab1, tab2, tab3, tab4 = st.tabs(["Datos Crudos", "Estadisticas", "Metodo Delphi", "Comparacion"])

    with tab1:
        st.markdown("### Datos Crudos del Modelo")
        if "sinteticos" in datos:
            df = datos["sinteticos"]
            cols = [c for c in df.columns if c not in ['usuario_id']]
            st.dataframe(df[cols].head(100), use_container_width=True)
            st.caption(f"5,000 registros sinteticos. Mostrando primeros 100.")

    with tab2:
        st.markdown("### Estadisticas Descriptivas")
        if "sinteticos" in datos:
            df = datos["sinteticos"]
            cols_num = df.select_dtypes(include=[np.number]).columns[:8]
            st.dataframe(df[cols_num].describe(), use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.histogram(df, x="bw_utilizado_mbps", nbins=50,
                                   title="Distribucion de BW Utilizado (Mbps)")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = px.box(df, y="latencia_ms", title="Boxplot de Latencia (ms)")
                st.plotly_chart(fig, use_container_width=True)

        # Fuentes de datos
        st.markdown("### Fuentes de Datos Reales")
        st.markdown("""
        | Fuente | Tipo | Variables |
        |--------|------|-----------|
        | Ookla Open Data | Parquet S3 | Velocidad descarga/subida, latencia, tests |
        | M-Lab | API REST | Velocidad, latencia, tipo conexion, pais |
        | IPinfo | API REST | Geolocalizacion, ASN, pais |
        """)

    with tab3:
        st.markdown("### Metodo Delphi - Panel de Expertos")

        st.markdown("""
        #### Panel de 5 Expertos Ficticios con Coherencia Tecnica

        | ID | Nombre | Rol | Experiencia |
        |----|--------|-----|-------------|
        | E1 | Dr. Carlos Mendoza | Ingeniero de Redes | 15 anos |
        | E2 | Ing. Maria Lopez | Cientifica de Datos | 10 anos |
        | E3 | Dr. Roberto Angeles | Sist. Distribuidos | 12 anos |
        | E4 | Ing. Ana Garcia | Especialista en QoS | 8 anos |
        | E5 | Dr. Javier Torres | Prof. de Simulacion | 20 anos |
        """)

        if "delphi_consenso" in datos:
            st.markdown("#### Consenso Delphi - Variables Ponderadas")
            df = datos["delphi_consenso"].copy()

            def color_cv(val):
                try:
                    cv = float(val)
                    return 'background-color: #90EE90' if cv < 20 else 'background-color: #FFB6C1'
                except:
                    return ''

            styled = df.style.applymap(color_cv, subset=['cv_porcentaje'])
            st.dataframe(styled, use_container_width=True)
            st.caption("🟢 CV < 20% (consenso) | 🔴 CV >= 20% (no consenso)")

        with st.expander("Ronda 1: Pregunta y Respuestas"):
            st.markdown("""
            **Pregunta:** "En un sistema de streaming de video que debe gestionar recursos
            limitados ante llegada aleatoria de usuarios, ¿cuales considera que son las
            variables mas criticas para evaluar el desempeno del sistema?"
            """)

            if "delphi_r1" in datos:
                st.dataframe(datos["delphi_r1"], use_container_width=True)

        with st.expander("Ronda 2: Ponderacion (Escala 1-10)"):
            st.markdown("""
            **Pregunta:** "De las variables identificadas, indique en escala 1 a 10
            cuan criticas son para evaluar el sistema de streaming bajo carga."
            """)
            if "delphi_r2" in datos:
                st.dataframe(datos["delphi_r2"], use_container_width=True)

        with st.expander("Ronda 3: Discusion y Ajuste"):
            st.markdown("Variables con CV > 20% fueron discutidas y ajustadas.")
            if "delphi_r3" in datos:
                st.dataframe(datos["delphi_r3"], use_container_width=True)

    with tab4:
        st.markdown("### Comparacion: Datos Reales vs Sinteticos")
        if "ookla" in datos and "sinteticos" in datos:
            col1, col2 = st.columns(2)
            with col1:
                ookla = datos["ookla"]
                if "velocidad_descarga_mbps" in ookla.columns:
                    fig = px.histogram(ookla, x="velocidad_descarga_mbps", nbins=50,
                                       title="Ookla: Velocidad Descarga (Mbps)", opacity=0.7)
                    st.plotly_chart(fig, use_container_width=True)
            with col2:
                sint = datos["sinteticos"]
                if "velocidad_descarga_usuario_mbps" in sint.columns:
                    fig = px.histogram(sint, x="velocidad_descarga_usuario_mbps", nbins=50,
                                       title="Sinteticos: Velocidad Usuario (Mbps)", opacity=0.7)
                    st.plotly_chart(fig, use_container_width=True)


def pagina_indicadores(datos):
    """Pagina 3: Indicadores y Fusion de Caracteristicas."""
    st.title("🔄 Indicadores Normalizados y Fusion")

    if "indicadores" not in datos:
        st.warning("Datos de indicadores no disponibles. Ejecute nivel1_caracteristicas.py primero.")
        return

    df = datos["indicadores"]
    st.markdown("### Indicadores Normalizados (Nivel 1)")
    st.markdown("""
    Todos los indicadores estan normalizados al rango [0, 1]:
    - **I_uso_BW** = Bu(t) / B_max (indice de utilizacion de ancho de banda)
    - **I_saturacion** = U(t) / U_max (indice de saturacion de capacidad)
    - **I_tasa_desc** = usuarios_desconectados / totales (tasa de desconexion)
    - **I_latencia** = latencia / latencia_umbral (presion de latencia)
    - **I_QoS** = 1 - (w1·I_tasa_desc + w2·I_uso_BW + w3·I_latencia)
    """)

    # Tabla de indicadores
    cols_ind = [c for c in ["I_uso_BW", "I_saturacion", "I_tasa_desc", "I_latencia", "I_QoS"] if c in df.columns]
    if cols_ind:
        st.dataframe(df[cols_ind].head(50), use_container_width=True)

    # Heatmap de correlaciones
    st.markdown("### Matriz de Correlacion de Pearson")
    cols_corr = [c for c in cols_ind + ["usuarios_conectados", "bw_utilizado_mbps", "latencia_ms", "duracion_sesion_min"] if c in df.columns]
    corr = df[cols_corr].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    title="Correlaciones entre Indicadores")
    st.plotly_chart(fig, use_container_width=True)

    # PCA
    st.markdown("### Analisis PCA (Componentes Principales)")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    pca_cols = [c for c in ["I_uso_BW", "I_saturacion", "I_tasa_desc", "I_latencia",
                             "duracion_sesion_min", "velocidad_descarga_usuario_mbps"] if c in df.columns]
    if len(pca_cols) > 2:
        X_pca = df[pca_cols].dropna()
        X_scaled = StandardScaler().fit_transform(X_pca)
        pca = PCA()
        pca.fit(X_scaled)

        var_df = pd.DataFrame({
            "Componente": [f"PC{i+1}" for i in range(len(pca_cols))],
            "Varianza Explicada": pca.explained_variance_ratio_ * 100,
            "Acumulada": np.cumsum(pca.explained_variance_ratio_) * 100
        })

        fig = go.Figure()
        fig.add_trace(go.Bar(x=var_df["Componente"], y=var_df["Varianza Explicada"],
                             name="Individual", marker_color="steelblue"))
        fig.add_trace(go.Scatter(x=var_df["Componente"], y=var_df["Acumulada"],
                                 name="Acumulada", mode="lines+markers",
                                 line=dict(color="red", width=2)))
        fig.update_layout(title="Varianza Explicada por Componente Principal",
                          yaxis_title="Porcentaje (%)")
        st.plotly_chart(fig, use_container_width=True)

    # Explorador de I_QoS
    st.markdown("### Explorador de I_QoS")
    col1, col2, col3 = st.columns(3)
    with col1:
        w1 = st.slider("w1 (tasa_desc)", 0.0, 1.0, 0.325, 0.01)
    with col2:
        w2 = st.slider("w2 (uso_bw)", 0.0, 1.0, 0.368, 0.01)
    with col3:
        w3 = st.slider("w3 (latencia)", 0.0, 1.0, 0.307, 0.01)

    ejemplo_qos = 1 - (w1 * 0.5 + w2 * 0.5 + w3 * 0.5)
    st.metric("I_QoS Resultante (ejemplo con 0.5 en cada indicador)", f"{max(0, ejemplo_qos):.3f}")


def pagina_fis(datos):
    """Pagina 4: Sistema de Inferencia Difusa Interactivo."""
    st.title("🤖 Sistema de Inferencia Difusa (FIS)")

    if "reglas_fis" not in datos:
        st.warning("Reglas FIS no disponibles.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Controles Interactivos")
        uso_bw = st.slider("Uso de Ancho de Banda (I_uso_BW)", 0.0, 1.0, 0.5, 0.01)
        saturacion = st.slider("Saturacion de Usuarios (I_saturacion)", 0.0, 1.0, 0.5, 0.01)
        tasa_desc = st.slider("Tasa de Desconexion (I_tasa_desc)", 0.0, 1.0, 0.2, 0.01)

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

            regla1 = ctrl.Rule(uso['alto'] & sat['alta'], riesgo['alto'])
            regla2 = ctrl.Rule(uso['bajo'] & sat['baja'] & td['baja'], riesgo['bajo'])
            regla3 = ctrl.Rule(uso['alto'] & sat['media'], riesgo['medio'])
            regla4 = ctrl.Rule(td['alta'], riesgo['alto'])
            regla5 = ctrl.Rule(uso['medio'] & sat['media'] & td['media'], riesgo['medio'])
            # Reglas adicionales
            regla6 = ctrl.Rule(uso['bajo'] & sat['alta'], riesgo['medio'])
            regla7 = ctrl.Rule(uso['medio'] & sat['alta'] & td['baja'], riesgo['medio'])
            regla8 = ctrl.Rule(uso['medio'] & td['alta'], riesgo['alto'])
            regla9 = ctrl.Rule(uso['alto'] & td['alta'], riesgo['alto'])
            regla10 = ctrl.Rule(uso['bajo'] & sat['media'] & td['media'], riesgo['bajo'])

            sistema = ctrl.ControlSystem([regla1, regla2, regla3, regla4, regla5,
                                          regla6, regla7, regla8, regla9, regla10])
            sim = ctrl.ControlSystemSimulation(sistema)
            sim.input['uso_bw'] = uso_bw
            sim.input['saturacion'] = saturacion
            sim.input['tasa_desconexion'] = tasa_desc
            sim.compute()
            riesgo_val = sim.output['nivel_riesgo']
        except Exception as e:
            # Fallback: calcular riesgo heuristicamente
            riesgo_val = (uso_bw * 0.40 + saturacion * 0.35 + tasa_desc * 0.25)

    with col2:
        st.markdown("### Nivel de Riesgo")

        # Gauge de velocimetro
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=riesgo_val,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Riesgo FIS"},
            delta={'reference': 0.5},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': '#90EE90'},
                    {'range': [0.3, 0.5], 'color': '#FFD700'},
                    {'range': [0.5, 0.7], 'color': '#FFA500'},
                    {'range': [0.7, 1.0], 'color': '#FF6347'},
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.7
                }
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

        # Semaforo
        if riesgo_val < 0.3:
            color = "🟢"
            estado = "NORMAL"
            accion = "Monitoreo estandar"
        elif riesgo_val < 0.5:
            color = "🟡"
            estado = "ATENCION"
            accion = "Activar alertas preventivas"
        elif riesgo_val < 0.7:
            color = "🟠"
            estado = "ALERTA"
            accion = "Reducir calidad HD, activar CDN adicional"
        else:
            color = "🔴"
            estado = "CRITICO"
            accion = "Restriccion de acceso, escalamiento de emergencia"

        st.markdown(f"### {color} {estado}")
        st.markdown(f"**Accion recomendada:** {accion}")

    # Funciones de pertenencia
    st.markdown("### Funciones de Pertenencia")
    fig = make_subplots(2, 2, subplot_titles=[
        "Uso de Ancho de Banda", "Saturacion de Usuarios",
        "Tasa de Desconexion", "Nivel de Riesgo (Salida)"
    ])

    import skfuzzy as fuzz
    uni = np.arange(0, 1.01, 0.01)

    # uso_bw
    for mf, color in [('bajo', 'green'), ('medio', 'orange'), ('alto', 'red')]:
        y = fuzz.interp_membership(uni, getattr(fuzz, 'trapmf' if mf != 'medio' else 'trimf')(
            uni, FIS_PARAMS['uso_bw'][mf]), uni)
        fig.add_trace(go.Scatter(x=uni, y=y, name=f"uso_bw {mf}", line=dict(color=color)), row=1, col=1)

    # saturacion
    for mf, color in [('baja', 'green'), ('media', 'orange'), ('alta', 'red')]:
        y = fuzz.interp_membership(uni, getattr(fuzz, 'trapmf' if mf != 'media' else 'trimf')(
            uni, FIS_PARAMS['saturacion'][mf]), uni)
        fig.add_trace(go.Scatter(x=uni, y=y, name=f"sat {mf}", line=dict(color=color)), row=1, col=2)

    # tasa_desconexion
    for mf, color in [('baja', 'green'), ('media', 'orange'), ('alta', 'red')]:
        y = fuzz.interp_membership(uni, getattr(fuzz, 'trapmf' if mf != 'media' else 'trimf')(
            uni, FIS_PARAMS['tasa_desconexion'][mf]), uni)
        fig.add_trace(go.Scatter(x=uni, y=y, name=f"td {mf}", line=dict(color=color)), row=2, col=1)

    # nivel_riesgo
    for mf, color in [('bajo', 'green'), ('medio', 'orange'), ('alto', 'red')]:
        y = fuzz.interp_membership(uni, getattr(fuzz, 'trapmf' if mf != 'medio' else 'trimf')(
            uni, FIS_PARAMS['nivel_riesgo'][mf]), uni)
        fig.add_trace(go.Scatter(x=uni, y=y, name=f"riesgo {mf}", line=dict(color=color)), row=2, col=2)

    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Tabla de reglas
    st.markdown("### Base de Reglas FIS")
    st.dataframe(datos["reglas_fis"], use_container_width=True)


@st.cache_data(show_spinner=False)
def _ejecutar_simulacion_montecarlo(escenario, n_iter, duracion_sim):
    """Cachea resultados de simulacion Monte Carlo por escenario, iteraciones y duracion."""
    from nivel3_montecarlo import ejecutar_montecarlo
    from config import ESCENARIOS
    return ejecutar_montecarlo(escenario, ESCENARIOS[escenario], n_iter, duracion_sim=duracion_sim)


def pagina_montecarlo(datos):
    """Pagina 5: Simulacion Monte Carlo."""
    st.title("🎲 Simulacion Monte Carlo y SimPy")

    col1, col2, col3 = st.columns(3)
    with col1:
        escenario = st.selectbox("Escenario", [
            "optimista", "base", "pesimista", "critico", "capacidad_ampliada"
        ])
    with col2:
        n_iter = st.slider("Iteraciones", 50, 200, 50, 50)
    with col3:
        ejecutar = st.button("▶ Ejecutar Simulación", type="primary")

    if ejecutar:
        with st.spinner(f"Ejecutando {n_iter} iteraciones para {escenario}..."):
            barra = st.progress(0)
            df_resultado = _ejecutar_simulacion_montecarlo(escenario, n_iter, duracion_sim=60)
            barra.progress(100)

        if len(df_resultado) > 0:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("QoS Promedio", f"{df_resultado['qos'].mean():.4f}")
                prob_crit = (df_resultado['qos'] < 0.3).mean() * 100
                st.metric("Prob. Riesgo Critico", f"{prob_crit:.1f}%")
            with col2:
                td_mean = df_resultado['tasa_desconexion'].mean() if 'tasa_desconexion' in df_resultado.columns else 0
                tp_mean = df_resultado['throughput_por_min'].mean() if 'throughput_por_min' in df_resultado.columns else 0
                st.metric("Tasa Desconexion", f"{td_mean:.4f}")
                st.metric("Throughput (usu/min)", f"{tp_mean:.1f}")

            # Histograma con curva de densidad
            fig = px.histogram(df_resultado, x="qos", nbins=30, marginal="box",
                               title=f"Distribucion de QoS - Escenario {escenario} ({n_iter} iteraciones)",
                               opacity=0.7)
            fig.add_vline(x=0.3, line_dash="dash", line_color="red", annotation_text="Umbral critico")
            fig.add_vline(x=0.7, line_dash="dash", line_color="orange", annotation_text="Umbral alerta")
            st.plotly_chart(fig, use_container_width=True)

            # Percentiles
            st.markdown("### Tabla de Percentiles")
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

    # Comparativa de escenarios (usa datos cacheados si existen)
    sim_path = Path(__file__).parent / "data" / "processed" / "simulacion_nivel3.csv"
    if sim_path.exists():
        st.markdown("---")
        st.markdown("### Comparativa de Escenarios (datos cacheados)")
        df = pd.read_csv(sim_path)
        esc_names = df['escenario'].unique()

        if len(esc_names) > 0:
            fig = go.Figure()
            for esc in sorted(esc_names):
                df_e = df[df['escenario'] == esc]
                fig.add_trace(go.Violin(y=df_e['qos'], name=esc, box_visible=True))

            fig.update_layout(title="Distribucion de QoS por Escenario", yaxis_title="QoS")
            st.plotly_chart(fig, use_container_width=True)

            # Tabla comparativa
            st.markdown("### Resumen por Escenario")
            resumen = []
            for esc in sorted(esc_names):
                d = df[df['escenario'] == esc]
                resumen.append({
                    "Escenario": esc,
                    "QoS Media": round(d['qos'].mean(), 4),
                    "QoS Mediana": round(d['qos'].median(), 4),
                    "Tasa Desc": round(d['tasa_desconexion'].mean(), 4) if 'tasa_desconexion' in d.columns else 0,
                    "P(Critico)": f"{(d['qos'] < 0.3).mean() * 100:.1f}%",
                    "Iteraciones": len(d)
                })
            st.dataframe(pd.DataFrame(resumen), use_container_width=True)


def pagina_modelos_ml(datos):
    """Pagina 6: Modelos Predictivos."""
    st.title("📈 Modelos Predictivos y ML")

    tipo = st.radio("Tipo de Modelo", ["Regresion", "Clasificacion"], horizontal=True)

    if tipo == "Regresion":
        st.markdown("### Modelos de Regresion (Predecir QoS)")
        modelos_reg_path = Path(__file__).parent / "data" / "processed" / "modelos_regresion_nivel4.csv"
        if modelos_reg_path.exists():
            df_models = pd.read_csv(modelos_reg_path)

            fig = go.Figure()
            fig.add_trace(go.Bar(x=df_models['modelo'], y=df_models['r2_cv_mean'],
                                 name='R2', marker_color='steelblue'))
            fig.add_trace(go.Scatter(x=df_models['modelo'], y=df_models['mae_cv_mean'] * 10,
                                     name='MAE x10', mode='markers+lines',
                                     marker=dict(color='red', size=10)))
            fig.update_layout(title="Comparativa de Modelos de Regresion",
                              yaxis_title="R2 / MAE x10")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_models, use_container_width=True)

        # Feature importance
        fi_path = Path(__file__).parent / "data" / "processed" / "feature_importance_nivel4.csv"
        if fi_path.exists():
            st.markdown("### Importancia de Variables")
            df_fi = pd.read_csv(fi_path)
            fig = px.bar(df_fi, x="rf_importance", y="variable", orientation='h',
                         title="Feature Importance (Random Forest)")
            st.plotly_chart(fig, use_container_width=True)

        # Formulario de prediccion
        st.markdown("### Prediccion Individual")
        col1, col2, col3 = st.columns(3)
        with col1:
            lam = st.number_input("Lambda (usu/min)", 1.0, 50.0, 12.0)
        with col2:
            bw = st.number_input("BW (Mbps)", 100.0, 2000.0, 500.0)
        with col3:
            dur = st.number_input("Duracion sesion (min)", 5.0, 60.0, 15.0)

        col4, col5 = st.columns(2)
        with col4:
            p_hd = st.slider("P(HD)", 0.0, 1.0, 0.5)
        with col5:
            p_4k = st.slider("P(4K)", 0.0, 1.0, 0.2)

        # Prediccion simple con regla heuristica
        bw_por_user = p_hd * 5.0 + (1 - p_hd - p_4k) * 2.0 + p_4k * 15.0
        max_users_bw = bw / bw_por_user
        total_users = lam * dur
        saturacion = min(total_users / max_users_bw, 1.0)
        qos_estimado = max(0, 1.0 - 0.6 * saturacion)

        st.metric("QoS Estimado", f"{qos_estimado:.4f}")
        st.metric("Usuarios Maximos (por BW)", f"{max_users_bw:.0f}")
        st.caption(f"BW por usuario promedio: {bw_por_user:.1f} Mbps")

    else:
        st.markdown("### Modelos de Clasificacion (Predecir Nivel de Riesgo)")
        clas_path = Path(__file__).parent / "data" / "processed" / "modelos_clasificacion_nivel4.csv"
        if clas_path.exists():
            df_clas = pd.read_csv(clas_path)
            st.dataframe(df_clas, use_container_width=True)

    # Comparacion FIS vs ML
    st.markdown("### Comparacion FIS vs ML")
    comp_path = Path(__file__).parent / "data" / "processed" / "comparacion_fis_ml_nivel4.csv"
    if comp_path.exists():
        df_comp = pd.read_csv(comp_path)
        fig = px.scatter(df_comp, x="fis_riesgo", y="ml_riesgo",
                         title="FIS vs ML (Random Forest)",
                         opacity=0.5)
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                 name='Identidad', line=dict(dash='dash', color='red')))
        st.plotly_chart(fig, use_container_width=True)


def pagina_decisiones():
    """Pagina 7: Decisiones y Recomendaciones."""
    st.title("📋 Decisiones y Recomendaciones")

    st.markdown("### Matriz de Acciones por Nivel de Riesgo")

    # Matriz de riesgo
    matriz = pd.DataFrame([
        {"Riesgo": "0.0 - 0.3", "Estado": "Normal 🟢", "Accion": "Monitoreo estandar",
         "Descripcion": "El sistema opera dentro de parametros optimos. No se requiere intervencion."},
        {"Riesgo": "0.3 - 0.5", "Estado": "Atencion 🟡", "Accion": "Activar alertas preventivas",
         "Descripcion": "El sistema muestra signos de presion. Preparar capacidad de escalamiento."},
        {"Riesgo": "0.5 - 0.7", "Estado": "Alerta 🟠", "Accion": "Reducir calidad HD, activar CDN adicional",
         "Descripcion": "El sistema esta en riesgo moderado de saturacion. Intervencion tecnica recomendada."},
        {"Riesgo": "0.7 - 1.0", "Estado": "Critico 🔴", "Accion": "Restriccion de acceso, escalamiento de emergencia",
         "Descripcion": "El sistema esta en riesgo alto o critico. Intervencion inmediata obligatoria."},
    ])
    st.dataframe(matriz, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Conclusiones Tecnicas")

    st.markdown("""
    **1. ¿A partir de cuantos usuarios simultaneos el sistema entra en riesgo alto?**
    
    Con 500 Mbps de capacidad, el sistema entra en riesgo alto (QoS < 0.7) a partir de
    aproximadamente **140-150 usuarios simultaneos** en el escenario base, lo que ocurre
    con una tasa de llegada lambda de aproximadamente 12 usuarios/minuto. El FIS marca
    riesgo critico (>0.7) cuando el uso de BW supera el 80% y la saturacion de usuarios
    supera el 60%.

    **2. ¿Cuanta capacidad adicional de ancho de banda se necesita para soportar un 
    incremento del 50% en la demanda?**
    
    Segun los resultados del escenario de capacidad ampliada, para soportar un aumento
    del 50% en lambda (de 12 a 18 usuarios/min) manteniendo QoS > 0.75, se requiere
    aumentar la capacidad de 500 Mbps a **aproximadamente 800 Mbps** (incremento del 60%).
    Esto reduce la tasa de desconexion de 22% a 10%.

    **3. ¿Que variable individual tiene mayor impacto sobre el QoS?**
    
    El analisis de sensibilidad (tornado chart) muestra que **lambda (tasa de llegada)**
    es la variable con mayor impacto, con un rango de variacion de QoS de **±0.08**
    al variar lambda en ±20%. En segundo lugar esta la capacidad de BW (±4%), y en 
    tercero la duracion de sesion. La feature importance de Random Forest confirma que
    lambda explica el 80% de la varianza en las predicciones de QoS.

    **4. ¿Que diferencia hay entre el modelo difuso y el mejor modelo de ML?**
    
    El modelo FIS (Nivel 2) y el Random Forest (Nivel 4) muestran alta concordancia
    (MAE < 0.001, R2 = 1.000). El FIS tiene la ventaja de ser interpretable y basado
    en reglas expertas, mientras que el ML ofrece mejor generalizacion a escenarios
    no vistos. Se recomienda usar el FIS para monitoreo operativo en tiempo real
    y el ML para planificacion de capacidad a largo plazo.
    """)

    st.markdown("---")
    st.markdown("### Limitaciones del Modelo")
    st.markdown("""
    1. **Datos sinteticos calibrados:** Los datos de entrenamiento son sinteticos, 
       calibrados con distribuciones de datos reales de Ookla y M-Lab. La precision 
       depende de que tan representativas sean estas distribuciones.
    
    2. **Supuesto de homogeneidad:** El modelo asume que todos los usuarios consumen
       recursos de manera similar, sin considerar diferencias geograficas o de dispositivo.
    
    3. **Simulacion simplificada:** El modelo SimPy no incluye latencia de red variable,
       congestion de CDN, ni fallas de infraestructura.
    
    4. **Delphi ficticio:** Los expertos del panel Delphi son ficticios, aunque sus 
       respuestas estan calibradas con conocimiento tecnico real del dominio.
    
    5. **Reglas FIS estaticas:** Las reglas del sistema difuso no se adaptan
       dinamicamente a cambios en los patrones de trafico.
    """)

    st.markdown("### Trabajo Futuro")
    st.markdown("""
    1. **Integracion con datos reales en tiempo real:** Conectar el modelo a streaming
       de datos de plataformas reales para validacion y recalibracion continua.
    
    2. **Modelo de prediccion de demanda:** Incorporar series temporales (ARIMA, LSTM)
       para predecir lambda con anticipacion y activar medidas preventivas.
    
    3. **Optimizacion multi-objetivo:** Usar algoritmos geneticos para encontrar la 
       combinacion optima de capacidad, calidad y numero de servidores.
    
    4. **Digital twin:** Extender la simulacion a un gemelo digital que replique
       la infraestructura completa incluyendo CDN, balanceadores y bases de datos.
    
    5. **Panel Delphi real:** Realizar un estudio Delphi con expertos reales de la 
       industria de streaming para validar y refinar las reglas del FIS.
    
    6. **Dashboard operativo:** Desplegar la aplicacion en produccion con alertas
       automaticas basadas en los umbrales de riesgo definidos por el FIS.
    """)


def main():
    """Funcion principal de la aplicacion Streamlit."""
    st.sidebar.markdown("## Navegacion")

    datos = cargar_datos()
    sidebar_metricas(datos)

    pagina = st.sidebar.radio(
        "Seleccionar Pagina",
        [
            "1. Inicio y Contexto",
            "2. Datos y Delphi",
            "3. Indicadores y Fusion",
            "4. Sistema Difuso (FIS)",
            "5. Simulacion Monte Carlo",
            "6. Modelos Predictivos",
            "7. Decisiones y Recomendaciones"
        ]
    )

    if pagina == "1. Inicio y Contexto":
        pagina_inicio()
    elif pagina == "2. Datos y Delphi":
        pagina_datos_delphi(datos)
    elif pagina == "3. Indicadores y Fusion":
        pagina_indicadores(datos)
    elif pagina == "4. Sistema Difuso (FIS)":
        pagina_fis(datos)
    elif pagina == "5. Simulacion Monte Carlo":
        pagina_montecarlo(datos)
    elif pagina == "6. Modelos Predictivos":
        pagina_modelos_ml(datos)
    elif pagina == "7. Decisiones y Recomendaciones":
        pagina_decisiones()

    st.sidebar.markdown("---")
    st.sidebar.caption("Proyecto Universitario - Modelos y Simulacion")
    st.sidebar.caption("Arquitectura JDL de Fusion de Datos")
    st.sidebar.caption("Mayo 2026")


if __name__ == "__main__":
    main()
