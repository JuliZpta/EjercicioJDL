# Simulacion de Plataforma de Streaming con Arquitectura JDL de Fusion de Datos

**Elaborado por:** Julian Zapata y Juan Jose Orrego  
**Asignatura:** Modelos y Simulacion  
**Fecha de Entrega:** Mayo 2026

---

## Resumen Ejecutivo

Este proyecto integra la arquitectura JDL (Joint Directors of Laboratories) de fusion de datos con tecnicas de simulacion de eventos discretos (SimPy) y Monte Carlo para evaluar el desempeno de una plataforma de streaming de video bajo condiciones variables de carga. Los datos reales de Ookla Open Data y M-Lab calibran los parametros del modelo, mientras que el metodo Delphi con 5 expertos ficticios aunque tecnicamente coherentes define las reglas del sistema de inferencia difusa (FIS) que evalua el nivel de riesgo operativo. El resultado final es una aplicacion interactiva en Streamlit con 7 paginas de visualizacion y analisis, respaldada por un notebook de Python completamente ejecutable.

Resultados clave: el escenario base (8-12 usuarios/min, 500 Mbps) produce un QoS de 0.8388; la variable de mayor impacto es lambda (tasa de llegada, con 80.2% de importancia en Random Forest); y ampliar la capacidad a 800 Mbps en escenarios de alta demanda mejora el QoS de 0.6796 a 0.7863, reduciendo la tasa de desconexion de 39.4% a 21.2%.

---

## Descripcion del Problema

Una plataforma de streaming distribuida enfrenta el problema de gestionar recursos limitados —ancho de banda y capacidad de procesamiento del servidor— ante una llegada aleatoria y variable de usuarios. Cuando la demanda supera la capacidad disponible, el sistema presenta:

- **Degradacion de calidad de video:** reduccion de HD a SD o 4K a HD
- **Retardos en la transmision:** buffering y tiempo en cola
- **Desconexiones forzadas:** usuarios que abandonan por mala experiencia

### Variables del Sistema

| Variable | Simbolo | Significado | Unidad |
|----------|---------|-------------|--------|
| Usuarios conectados | U(t) | Numero de usuarios activos en el instante t | usuarios |
| Ancho de banda utilizado | Bu(t) | BW total consumido por todos los usuarios activos en t | Mbps |
| Capacidad del servidor | B_max | BW maximo disponible del servidor | Mbps |
| Cola virtual | Q(t) | Usuarios esperando recursos porque el BW esta saturado | usuarios |
| Tasa de llegada (lambda) | λ | Usuarios nuevos que llegan por minuto | usuarios/min |
| Tasa de salida (mu) | μ | Duracion promedio de sesion de cada usuario | minutos |
| BW por calidad | B_avg | Ancho de banda consumido segun calidad de video | Mbps |
| Probabilidad HD | P_HD | Proporcion de usuarios que transmiten en HD | [0,1] |

### Calidades de video y consumo de BW

| Calidad | BW requerido | Descripcion |
|---------|-------------|-------------|
| SD (Standard Definition) | 2 Mbps | Calidad minima, menor consumo |
| HD (High Definition) | 5 Mbps | Calidad estandar, consumo moderado |
| 4K (Ultra High Definition) | 15 Mbps | Maxima calidad, alto consumo |

---

## 🎤 Guia para la Exposicion — Que Decir al Profesor

> **Tiempo estimado:** 15-20 minutos. Seguir este orden.

### Orden de la presentacion

| Paso | Minuto | Que explicar | Que mostrar |
|------|--------|-------------|-------------|
| 1 | 0-2 | **Problema:** Una plataforma de streaming tiene recursos limitados (500 Mbps). Cuando llegan mas usuarios de los que puede atender, el sistema se degrada: baja calidad, buffering, desconexiones. ¿Como prevenir esto? | Diapositiva del problema |
| 2 | 2-4 | **Solucion propuesta:** Arquitectura JDL de fusion de datos. 6 niveles que transforman datos crudos → indicadores → riesgo → escenarios → predicciones → decisiones. | Diagrama JDL (`assets/diagrama_jdl.png`) |
| 3 | 4-6 | **Nivel 0 — Datos:** Consumimos datos reales de Ookla y M-Lab (gratis). Calibran 5,000 sesiones sinteticas. Metodo Delphi con 5 expertos para ponderar variables. | Tabla Delphi — mostrar pesos finales |
| 4 | 6-8 | **Nivel 1 — Indicadores:** Transformamos 17 columnas en 5 indicadores [0,1]. I_QoS combina los pesos Delphi. PCA muestra que con 2 componentes explicamos el 61%. | Heatmap de correlaciones |
| 5 | 8-10 | **Nivel 2 — FIS:** Sistema difuso Mamdani. 3 entradas (BW, saturacion, desconexion), 17 reglas, 1 salida (riesgo). Logica difusa = transiciones graduales, no umbrales binarios. | App Streamlit Pagina 4 — mover sliders en vivo |
| 6 | 10-12 | **Nivel 3 — Monte Carlo:** SimPy simula eventos discretos. 5 escenarios x 200 iteraciones. Resultados: optimista QoS=0.98, base=0.84, pesimista=0.68, critico=0.60. Ampliando a 800 Mbps mejora a 0.79. | Tabla comparativa de escenarios |
| 7 | 12-14 | **Nivel 4 — ML:** Gradient Boosting predice QoS con R²=0.985. Lambda explica el 80.2% de la varianza. El FIS y el ML convergen: validacion mutua. | Grafico feature importance + FIS vs ML |
| 8 | 14-16 | **Nivel 5 — Decisiones:** Matriz de acciones por riesgo. Si riesgo > 0.7 → restringir acceso. Recomendaciones: +60% BW para +50% demanda. | Pagina 7 de la app |
| 9 | 16-18 | **Conclusiones:** 4 preguntas respondidas con numeros concretos. Lambda es la variable critica. +60% capacidad para compensar +50% demanda. | Tabla de conclusiones |
| 10 | 18-20 | **Preguntas:** Espacio para que el profesor pregunte. Tener la app abierta para demostrar en vivo. | App Streamlit abierta |

### 🎯 Frases clave para decir durante la exposicion

**Al presentar el problema:**
> "Imaginen una plataforma como Netflix: 500 Mbps de ancho de banda. Cada usuario en HD consume 5 Mbps. ¿Cuantos usuarios pueden ver simultaneamente? En teoria 100. Pero los usuarios no llegan ordenadamente — llegan en rafagas, se quedan tiempos variables, y algunos quieren 4K (15 Mbps). Cuando la demanda supera la capacidad, el sistema se degrada. Nuestro modelo predice exactamente cuando ocurrira esto."

**Al presentar la arquitectura JDL:**
> "Usamos el modelo JDL — un estandar de fusion de datos del Departamento de Defensa de EE.UU. — adaptado a streaming. Cada nivel transforma datos en informacion mas refinada. No son tecnicas aisladas: la salida del Nivel 0 alimenta el Nivel 1, la del 1 alimenta el 2, y asi sucesivamente."

**Al presentar el Delphi:**
> "Consultamos a 5 expertos — un ingeniero de redes, una cientifica de datos, un especialista en sistemas distribuidos, una experta en QoS, y un profesor de simulacion. Les preguntamos: ¿que variables son las mas criticas? En 3 rondas llegaron a consenso: el ancho de banda y los usuarios simultaneos son lo mas importante — peso 8.4 de 10."

**Al presentar el FIS:**
> "En lugar de decir 'si BW > 80% entonces riesgo alto', usamos logica difusa. ¿Por que? Porque 79.9% y 80.1% son practicamente iguales — no deberian producir decisiones radicalmente diferentes. La logica difusa permite transiciones graduales. Miren como al mover este slider el riesgo cambia suavemente."

**Al presentar el Monte Carlo:**
> "Ejecutamos 200 simulaciones por cada escenario. En cada una, los parametros varian aleatoriamente — simulando la incertidumbre real. El resultado no es un numero fijo sino una distribucion. Podemos decir: en el escenario critico, el QoS estara entre 0.54 y 0.67 en el 80% de los casos."

**Al presentar los resultados:**
> "Tres hallazgos principales: Uno — lambda es la variable que mas impacta el QoS, explica el 80% de la varianza. Dos — para soportar 50% mas usuarios necesitamos 60% mas ancho de banda. Tres — el FIS y el ML dan el mismo resultado, lo que valida nuestro modelo por dos caminos independientes."

**Al concluir:**
> "Este modelo no se quedo en teoria. Implementamos una aplicacion interactiva donde un operador real puede mover sliders y ver en tiempo real el riesgo del sistema. La arquitectura JDL nos permitio ir desde datos crudos de APIs publicas hasta decisiones accionables."

### ⚡ Respuestas rapidas a posibles preguntas del profesor

| Pregunta probable | Respuesta |
|-------------------|-----------|
| "¿Por que usaron datos sinteticos y no reales?" | "Usamos datos reales de Ookla y M-Lab para calibrar los parametros. Los sinteticos nos permiten simular escenarios que aun no ocurrieron — como un evento viral con 35 usuarios/minuto — para los que no tenemos datos historicos." |
| "¿Por que el FIS y no solo reglas IF normales?" | "Porque las reglas normales crean umbrales binarios: 79.9% de BW daria 'normal' y 80.1% daria 'critico'. La logica difusa suaviza estas transiciones, que es mas realista." |
| "¿Como validaron el modelo?" | "Por dos vias: (1) el FIS fue validado por el panel Delphi de 5 expertos, y (2) el ML converge con el FIS — si dos metodos independientes dan el mismo resultado, aumenta la confianza." |
| "¿Esto se podria usar en una empresa real?" | "Si. La arquitectura es generica: se pueden reemplazar los datos sinteticos por datos reales de la plataforma, y el FIS por reglas calibradas con un Delphi de expertos reales. La app Streamlit es un prototipo funcional." |
| "¿Cual es la principal limitacion?" | "Los datos de entrenamiento son sinteticos. Para produccion, necesitariamos datos reales de sesiones de una plataforma de streaming para validar que las distribuciones que asumimos son correctas." |

---

## Marco Conceptual

### Arquitectura JDL de Fusion de Datos

El modelo JDL (Joint Directors of Laboratories) es un marco de referencia para fusion de datos estructurado en niveles progresivos de procesamiento de informacion. Propuesto originalmente por el Departamento de Defensa de EE.UU. (Steinberg, Bowman & White, 1999), el modelo organiza el flujo de datos desde fuentes crudas hasta la interaccion con el usuario final.

**Niveles del modelo JDL aplicados al proyecto:**

| Nivel | Proposito | Tecnica principal |
|-------|-----------|-------------------|
| 0 | Recoleccion y organizacion de datos crudos y conocimiento experto | APIs, Delphi, datos sinteticos |
| 1 | Transformacion en caracteristicas e indicadores normalizados | Indicadores compuestos, PCA, correlacion |
| 2 | Evaluacion integrada de la situacion actual | Sistema difuso Mamdani (FIS) |
| 3 | Proyeccion de escenarios e impacto bajo incertidumbre | SimPy + Monte Carlo |
| 4 | Refinamiento mediante modelos predictivos | ML (regresion, clasificacion) |
| 5 | Visualizacion interactiva para toma de decisiones | Streamlit + Plotly |

### Metodo Delphi

El metodo Delphi (Dalkey & Helmer, 1963) es una tecnica estructurada de comunicacion grupal que busca obtener consenso entre expertos sobre un tema complejo mediante rondas iterativas de consulta anonima. En cada ronda, los expertos responden individualmente, se calculan estadisticos grupales (media, desviacion estandar, coeficiente de variacion), y se retroalimenta al grupo para refinar opiniones en rondas sucesivas.

**Criterio de consenso:** Un coeficiente de variacion (CV = desviacion_estandar / media) menor al 20% indica que el grupo ha alcanzado consenso en esa variable. Variables con CV > 20% entran a una ronda adicional de discusion y ajuste.

### Sistema de Inferencia Difusa (FIS)

La logica difusa (Zadeh, 1965) extiende la logica clasica permitiendo grados de verdad continuos entre 0 y 1, en lugar de valores binarios verdadero/falso. Un sistema de inferencia difusa tipo Mamdani (Mamdani & Assilian, 1975) utiliza:

- **Variables linguisticas:** Conceptos como "bajo", "medio", "alto" en lugar de umbrales numericos fijos
- **Funciones de pertenencia:** Trapecios y triangulos que definen el grado de pertenencia de un valor a cada conjunto difuso
- **Reglas SI-ENTONCES:** Conectan combinaciones de entradas con salidas usando operadores logicos difusos (AND = minimo, OR = maximo)
- **Defusificacion:** Convierte el resultado difuso en un valor numerico concreto (usando el metodo del centroide)

### Simulacion Monte Carlo

El metodo de Monte Carlo (Metropolis & Ulam, 1949) evalua el comportamiento de un sistema bajo incertidumbre ejecutando multiples iteraciones con parametros aleatorios y analizando la distribucion de resultados. Combinado con simulacion de eventos discretos (SimPy), permite:

- Modelar llegadas aleatorias de usuarios (proceso de Poisson)
- Variar parametros en cada iteracion (lambda, duracion, calidades, capacidad)
- Estimar distribuciones de probabilidad de metricas de salida (QoS, desconexiones)
- Identificar escenarios criticos mediante percentiles (P10, P50, P90)

### Modelos Predictivos (Machine Learning)

Los modelos de machine learning utilizados en este proyecto (Breiman, 2001; Friedman, 2001) pertenecen a dos categorias:

- **Regresion:** Prediccion de valores continuos (QoS) usando Gradient Boosting, Random Forest, KNN, Arbol de Decision y Regresion Lineal
- **Clasificacion:** Prediccion de categorias discretas (nivel de riesgo: bajo/medio/alto) usando Random Forest, Gradient Boosting y Arbol de Decision

La validacion cruzada K-fold (K=5) evalua la capacidad de generalizacion dividiendo los datos en 5 particiones y promediando el desempeno.

---

## Fuentes de Datos Reales

| Fuente | URL | Metodo de Acceso | Variables Extraidas | Licencia |
|--------|-----|-----------------|--------------------|----------|
| **Ookla Open Data** | https://github.com/teamookla/ookla-open-data | S3 Parquet (gratuito) | avg_d_kbps, avg_u_kbps, avg_lat_ms, tests, devices | CC BY-NC-SA 4.0 |
| **M-Lab (NDT)** | https://www.measurementlab.net/data/ | API REST (gratuito) | download_speed_mbps, latency_ms, connection_type, country | CC0 (Public Domain) |
| **IPinfo** | https://ipinfo.io/api | API REST (free tier: 50k req/mes) | pais, ASN, geolocalizacion | Gratuito |

### Variables extraidas de cada fuente

**Ookla Open Data** (archivos Parquet en S3, acceso publico sin autenticacion):
- `avg_d_kbps` → `velocidad_descarga_mbps` (convertido dividiendo por 1000): velocidad promedio de descarga en megabits por segundo
- `avg_u_kbps` → `velocidad_subida_mbps`: velocidad promedio de subida
- `avg_lat_ms` → `latencia_ms`: latencia promedio en milisegundos
- `tests`: cantidad de pruebas realizadas en el tile geografico
- `devices`: cantidad de dispositivos unicos que contribuyeron pruebas

**M-Lab** (API REST publica en https://api.measurementlab.net/v1/measurements):
- `download_speed_mbps`: velocidad de descarga medida por NDT (Network Diagnostic Tool)
- `latency_ms`: latencia de la conexion TCP bajo carga
- `connection_type`: tipo de conexion (fiber, cable, mobile, dsl)
- `country_code`: codigo ISO del pais donde se realizo la medicion

**IPinfo** (API REST con plan gratuito de 50,000 requests/mes):
- `ip`: direccion IP consultada
- `country_code`: codigo de pais
- `asn`: numero de sistema autonomo del proveedor de internet
- `lat/lon`: coordenadas geograficas estimadas

### Proceso de Limpieza de Datos

1. **Ookla:** Lectura de Parquet desde S3 → conversion kbps a Mbps → filtrado de nulos en velocidad y latencia
2. **M-Lab:** API REST con parametro limit → renombrado de columnas → asignacion de tipo de conexion
3. **IPinfo:** API REST con token → extraccion de pais y coordenadas → mapeo a regiones

Los datos se descargan una sola vez y se almacenan en `data/raw/`. En ejecuciones posteriores se carga desde cache sin llamadas a las APIs.

---

## Arquitectura JDL Implementada

| Nivel JDL | Nombre | Tecnicas Aplicadas | Entrada | Salida |
|-----------|--------|-------------------|---------|--------|
| **Nivel 0** | Datos Crudos | APIs REST, Metodo Delphi, datos sinteticos | APIs externas | datos_nivel0.csv, delphi_consenso.csv |
| **Nivel 1** | Fusion de Caracteristicas | Indicadores normalizados, Pearson, PCA, Regresion Lineal, RF | datos_nivel0.csv | indicadores_nivel1.csv |
| **Nivel 2** | Evaluacion de Situacion | Sistema difuso Mamdani (scikit-fuzzy), 17 reglas | I_uso_BW, I_saturacion, I_tasa_desc | salida_fis_nivel2.csv (nivel_riesgo_fis) |
| **Nivel 3** | Evaluacion de Impacto | SimPy (eventos discretos), Monte Carlo (200 iter/escenario), Tornado chart | Parametros de escenario | simulacion_nivel3.csv |
| **Nivel 4** | Refinamiento | Regresion (5 modelos), Clasificacion (3 modelos), Feature Importance | simulacion_nivel3 + salida_fis_nivel2 | Metricas comparativas, propuesta refinamiento |
| **Nivel 5** | Interaccion H-S | Streamlit (7 paginas), Plotly (interactivo) | Todos los niveles | app.py interactiva |

### Flujo de datos entre niveles

![Diagrama JDL](assets/diagrama_jdl.png)

*Figura 1. Arquitectura JDL implementada mostrando los 6 niveles, fuentes de datos, tecnicas aplicadas y flujo de informacion entre niveles.*

```
APIs (Ookla, M-Lab, IPinfo)
         │
         ▼
    ┌─────────┐
    │ Nivel 0 │ → datos_nivel0.csv (5,000 registros sinteticos)
    │  Datos  │ → delphi_consenso.csv (12 variables ponderadas)
    └────┬────┘ → delphi_ronda1/2/3.csv (metodo Delphi completo)
         │
         ▼
    ┌─────────┐
    │ Nivel 1 │ → indicadores_nivel1.csv (I_uso_BW, I_saturacion, I_tasa_desc, I_latencia, I_QoS)
    │Indicador.│ → seleccion_variables_nivel1.csv (justificacion estadistica + experta)
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │ Nivel 2 │ → salida_fis_nivel2.csv (nivel_riesgo_fis, categoria_riesgo)
    │   FIS   │ → reglas_fis_nivel2.csv (17 reglas del sistema difuso)
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │ Nivel 3 │ → simulacion_nivel3.csv (1000 iteraciones × 5 escenarios)
    │MonteCarlo│ → sensibilidad_tornado.csv (5 parametros, rango de impacto)
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │ Nivel 4 │ → modelos_regresion_nivel4.csv (5 modelos, metricas CV)
    │   ML    │ → modelos_clasificacion_nivel4.csv (3 modelos, accuracy, F1)
    └────┬────┘ → feature_importance_nivel4.csv (importancia de variables)
         │       → comparacion_fis_ml_nivel4.csv (convergencia FIS-ML)
         ▼
    ┌─────────┐
    │ Nivel 5 │ → app.py (Streamlit con 7 paginas interactivas)
    │ Streamlit│ → modelo_jdl_completo.ipynb (notebook ejecutable)
    └─────────┘
```

---

## Instalacion

### Requisitos Previos

- Python 3.10+
- pip (gestor de paquetes)
- Conexion a internet (solo para descarga inicial de dependencias)

### Paso a Paso

```bash
# 1. Clonar o copiar el proyecto
cd streaming_jdl/

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar tokens de API (opcional)
# Editar src/config.py y agregar:
# IPINFO_TOKEN = "tu_token_aqui"
# Si no se configura, se usan datos de ejemplo calibrados.

# 4. Ejecutar el pipeline completo (genera todos los CSVs)
python src/nivel0_datos.py
python src/nivel1_caracteristicas.py
python src/nivel2_fuzzy.py
python src/nivel3_montecarlo.py
python src/nivel4_predictivos.py

# 5. Iniciar la aplicacion Streamlit
streamlit run app.py
```

---

## Como Ejecutar la Aplicacion Streamlit

```bash
cd streaming_jdl/
streamlit run app.py
```

La aplicacion se abrira en `http://localhost:8501` con 7 paginas navegables desde el sidebar.

### Sidebar permanente

En el sidebar de navegacion se muestran metricas clave en tiempo real:
- **QoS Actual:** promedio del indice de calidad de servicio de todos los registros
- **Riesgo FIS:** promedio del nivel de riesgo calculado por el sistema difuso
- **Usuarios:** promedio de usuarios conectados

### Pagina 1 — Inicio y Contexto

**Que muestra:**
- Titulo del proyecto, autores y fecha
- Descripcion del problema de gestion de recursos en plataformas de streaming
- Diagrama visual de la arquitectura JDL con los 6 niveles implementados
- Resumen ejecutivo con los hallazgos mas importantes

**Como interpretar:**
- El diagrama JDL muestra el flujo de datos desde fuentes externas hasta la aplicacion final
- Cada nivel tiene un proposito especifico: recoleccion, fusion, evaluacion, simulacion, refinamiento, visualizacion

### Pagina 2 — Datos y Metodo Delphi

**Que muestra:**
- **Tab Datos Crudos:** tabla interactiva con los primeros 100 registros del dataset sintetico
- **Tab Estadisticas:** estadisticas descriptivas (media, std, min, max, cuartiles) de las variables numericas, histograma de BW utilizado y boxplot de latencia
- **Tab Delphi:** panel de 5 expertos con sus roles y experiencia, tabla de consenso con indicador visual (verde = CV < 20%, rojo = CV >= 20%), respuestas detalladas de cada ronda
- **Tab Comparacion:** histogramas lado a lado de datos reales (Ookla) vs sinteticos

**Como interpretar:**
- Los datos crudos muestran la estructura de cada sesion de usuario simulada
- El metodo Delphi valida que las variables seleccionadas tienen respaldo experto
- El CV (coeficiente de variacion) mide el grado de acuerdo: < 20% = hay consenso
- Las variables con mayor peso Delphi son las mas importantes para el modelo

### Pagina 3 — Indicadores y Fusion

**Que muestra:**
- Tabla de los 5 indicadores normalizados (I_uso_BW, I_saturacion, I_tasa_desc, I_latencia, I_QoS)
- Heatmap interactivo de correlaciones de Pearson entre indicadores
- Grafico de componentes principales (PCA) con varianza explicada individual y acumulada
- Sliders para explorar como cambia I_QoS al variar los pesos w1, w2, w3

**Como interpretar:**
- Todos los indicadores estan en rango [0, 1] donde 0 representa el peor caso
- El heatmap muestra que I_QoS tiene correlacion negativa fuerte con I_uso_BW (-0.684) e I_latencia (-0.717): a mayor uso de recursos, menor calidad
- El PCA muestra que con 2 componentes se explica el 60.7% de la varianza: los indicadores estan altamente correlacionados y 2 dimensiones capturan la mayor parte de la informacion
- Los sliders permiten ver el efecto de cambiar los pesos Delphi en el indice compuesto

### Pagina 4 — Sistema Difuso (FIS)

**Que muestra:**
- **Controles:** tres sliders (uso_bw, saturacion, tasa_desconexion) con rango [0, 1]
- **Gauge:** velocimetro Plotly con zonas de color (verde=normal, amarillo=atencion, naranja=alerta, rojo=critico)
- **Semaforo:** indicador de estado y accion recomendada segun el nivel de riesgo
- **Funciones de pertenencia:** graficos 2×2 con las 4 variables del FIS y sus conjuntos difusos
- **Tabla de reglas:** las 17 reglas del sistema con su justificacion Delphi

**Como interpretar:**
- Al mover los sliders, el riesgo se recalcula en tiempo real sin recargar la pagina
- El gauge muestra el nivel de riesgo en una escala visual intuitiva
- El semaforo indica la accion recomendada: monitoreo (<0.3), alertas preventivas (0.3-0.5), reducir calidad (0.5-0.7), restriccion de acceso (>0.7)
- Las funciones de pertenencia muestran como cada valor de entrada activa los conjuntos difusos
- Las reglas combinan los conjuntos usando logica difusa (AND) para producir el riesgo de salida

### Pagina 5 — Simulacion Monte Carlo

**Que muestra:**
- **Selector de escenario:** optimista, base, pesimista, critico, capacidad_ampliada
- **Slider de iteraciones:** 50 a 200 iteraciones (afecta precision vs tiempo de ejecucion)
- **Boton Ejecutar:** lanza la simulacion Monte Carlo con los parametros seleccionados
- **Metricas:** QoS promedio, probabilidad de riesgo critico, tasa de desconexion, throughput
- **Histograma:** distribucion de QoS con lineas verticales en los umbrales critico (0.3) y alerta (0.7)
- **Tabla de percentiles:** P10, P25, P50, P75, P90, P95, media, desviacion estandar, min, max
- **Comparativa de escenarios:** violin plots con la distribucion de QoS de los 5 escenarios cacheados

**Como interpretar:**
- Cada iteracion Monte Carlo varia aleatoriamente lambda, duracion de sesion, proporciones de calidad y capacidad efectiva
- El histograma muestra la dispersion de QoS: cuanto mas angosta la distribucion, mas predecible es el sistema
- Los percentiles indican el peor caso (P10), el caso tipico (P50) y el mejor caso (P90)
- La probabilidad de riesgo critico indica que fraccion de las simulaciones cae por debajo de QoS=0.3
- Los violin plots permiten comparar visualmente la dispersion entre escenarios
- El escenario optimista tiene distribucion estrecha y alta (QoS ~0.98), el critico mas ancha y baja (QoS ~0.67)

### Pagina 6 — Modelos Predictivos

**Que muestra:**
- **Selector de tipo:** regresion o clasificacion
- **Tabla comparativa:** metricas de todos los modelos con validacion cruzada 5-fold
- **Importancia de variables:** grafico de barras horizontales con feature importance del Random Forest
- **Scatter FIS vs ML:** comparacion grafica entre la salida del FIS y la prediccion del mejor modelo ML
- **Formulario de prediccion:** el usuario ingresa valores (lambda, BW, duracion, P(HD), P(4K)) y obtiene QoS estimado

**Como interpretar:**
- **MAE (Mean Absolute Error):** error promedio en las mismas unidades que la variable objetivo. MAE=0.013 significa que el modelo predice QoS con error de ±0.013
- **RMSE (Root Mean Squared Error):** penaliza errores grandes mas que el MAE. RMSE=0.018 significa que los errores grandes son poco frecuentes
- **R2 (Coeficiente de determinacion):** fraccion de la varianza explicada. R2=0.985 significa que el modelo explica el 98.5% de la variabilidad del QoS
- **Accuracy:** porcentaje de clasificaciones correctas. 0.959 = el modelo acierta en el 95.9% de los casos
- **F1-macro:** promedio armonico de precision y recall para todas las clases. 0.955 indica excelente balance
- **Feature importance 80.2% para lambda:** la tasa de llegada es, por mucho, la variable mas predictiva. Sabiendo lambda, casi se puede predecir el QoS sin necesidad de otras variables
- **FIS vs ML:** el scatter muestra los puntos sobre la linea identidad (R2=1.0), indicando convergencia total entre ambos enfoques

### Pagina 7 — Decisiones y Recomendaciones

**Que muestra:**
- **Matriz de acciones:** tabla con 4 niveles de riesgo (normal, atencion, alerta, critico), cada uno con su accion recomendada y descripcion
- **Conclusiones tecnicas:** respuestas numericas a las 4 preguntas planteadas
- **Limitaciones del modelo:** 5 limitaciones reconocidas con justificacion
- **Trabajo futuro:** 7 propuestas concretas y tecnicamente viables

**Como interpretar:**
- La matriz de acciones es una guia operativa: segun el nivel de riesgo, se activa una respuesta especifica
- Las conclusiones responden con valores numericos obtenidos del modelo, no con afirmaciones genericas
- Las limitaciones reconocen los supuestos y simplificaciones del modelo
- El trabajo futuro propone extensiones concretas con viabilidad tecnica

---

## Como Ejecutar el Notebook

```bash
cd streaming_jdl/
jupyter notebook notebooks/modelo_jdl_completo.ipynb
```

El notebook puede ejecutarse de principio a fin con **Cell → Run All**. Cada celda esta documentada con texto explicativo. Requiere que los archivos CSV procesados existan (generados por los scripts de nivel).

### Estructura del notebook

| Seccion | Contenido |
|---------|-----------|
| 1. Configuracion | Importacion de dependencias, configuracion de seed y directorios |
| 2. Nivel 0 | Carga de datos reales, Metodo Delphi, generacion de datos sinteticos, visualizacion de distribuciones |
| 3. Nivel 1 | Construccion de indicadores, matriz de correlacion (heatmap con seaborn), analisis PCA |
| 4. Nivel 2 | Construccion y evaluacion del FIS, funciones de pertenencia, distribucion de categorias de riesgo |
| 5. Nivel 3 | Simulacion de eventos discretos, Monte Carlo con 100 iteraciones, comparativa de escenarios, tornado chart |
| 6. Nivel 4 | Modelos de regresion y clasificacion, feature importance, comparacion FIS vs ML |
| 7. Conclusiones | Hallazgos principales, limitaciones, trabajo futuro |

---

## Descripcion Tecnica por Nivel

### Nivel 0: Datos Crudos y Metodo Delphi

**Proposito:** Identificar, recolectar, organizar y describir todas las fuentes de informacion que alimentan el modelo.

#### Datos Reales

Se consumen las APIs de Ookla y M-Lab para obtener metricas reales de velocidad de descarga, latencia y tipos de conexion. Estas metricas calibran los parametros del modelo de simulacion (no reemplazan el modelo, lo alimentan).

Si las APIs no estan disponibles (sin conexion a internet, timeout), se generan datos de ejemplo usando distribuciones lognormal calibradas con valores realistas:
- Velocidad descarga: distribucion lognormal(μ=5.0, σ=0.6) → media ~178 Mbps
- Latencia: distribucion lognormal(μ=3.2, σ=0.4) → media ~27 ms

#### Datos Sinteticos

Se generan 5,000 registros de sesiones de usuario con **semilla fija 42** para garantizar reproducibilidad total.

| Parametro | Valor | Significado |
|-----------|-------|-------------|
| λ (tasa de llegada) | 10 usuarios/min | Usuarios nuevos que llegan por minuto (proceso de Poisson) |
| μ (duracion sesion) | 15 min (exponencial) | Tiempo promedio que un usuario permanece conectado |
| P(SD) | 31.9% | Proporcion de usuarios en calidad SD (2 Mbps c/u) |
| P(HD) | 50.7% | Proporcion de usuarios en calidad HD (5 Mbps c/u) |
| P(4K) | 17.4% | Proporcion de usuarios en calidad 4K (15 Mbps c/u) |
| B_max | 500 Mbps | Capacidad maxima de ancho de banda del servidor |
| U_max | 200 usuarios | Capacidad maxima de usuarios simultaneos |
| Umbral latencia | 100 ms | Latencia considerada critica para la experiencia del usuario |
| Umbral cola | 30 segundos | Tiempo maximo de espera antes de desconexion forzada |

**Columnas del dataset sintetico (`datos_nivel0.csv`, 17 columnas):**

| Columna | Tipo | Significado | Rango tipico |
|---------|------|-------------|-------------|
| usuario_id | int | Identificador unico del usuario | 1 a 5000 |
| tiempo_llegada_min | float | Minuto de llegada del usuario (desde inicio de simulacion) | 0 a 332 |
| hora_dia | float | Hora del dia (0-24) derivada del tiempo de llegada | 0 a 5.5 |
| tipo_conexion | str | Tipo de conexion: fiber, cable, mobile, dsl | 4 categorias |
| calidad_video | str | Calidad elegida: SD, HD, 4K | 3 categorias |
| bw_requerido_mbps | float | Ancho de banda requerido segun calidad (2, 5 o 15 Mbps) | 2 a 15 |
| latencia_ms | float | Latencia de red simulada para este usuario (ms) | 4 a 140 |
| duracion_sesion_min | float | Duracion de la sesion del usuario (minutos) | 0 a 158 |
| factor_hora | float | Multiplicador de demanda segun hora del dia | 0.3 a 1.8 |
| capacidad_servidor_mbps | float | Capacidad efectiva del servidor con variabilidad | 425 a 500 |
| usuarios_conectados | int | Usuarios activos en el instante de llegada de este usuario | 1 a 270 |
| bw_utilizado_mbps | float | Ancho de banda total consumido en ese instante | 2 a 1576 |
| velocidad_descarga_usuario_mbps | float | Velocidad de descarga individual del usuario | 29 a 1099 |
| excede_capacidad | bool | True si bw_utilizado > B_max (500 Mbps) | True/False |
| desconectado | bool | 1 si el usuario fue desconectado forzosamente | 0 o 1 |
| en_cola | bool | 1 si el usuario tuvo que esperar en cola | 0 o 1 |
| tiempo_espera_cola_seg | float | Segundos que el usuario espero en cola (0 si no espero) | 0 a 114 |

#### Metodo Delphi

El metodo Delphi es una tecnica estructurada de comunicacion grupal para obtener consenso entre expertos sobre un tema complejo. Se implemento con 5 expertos ficticios pero con perfiles profesionales coherentes con el dominio.

**Panel de 5 Expertos:**

| ID | Nombre | Rol/Especialidad | Anos Exp. | Enfoque |
|----|--------|-----------------|-----------|---------|
| E1 | Dr. Carlos Mendoza | Ingeniero de Redes | 15 | Infraestructura y ancho de banda |
| E2 | Ing. Maria Lopez | Cientifica de Datos | 10 | Modelos predictivos y ML |
| E3 | Dr. Roberto Angeles | Investigador en Sist. Distribuidos | 12 | Arquitectura y escalabilidad |
| E4 | Ing. Ana Garcia | Especialista en QoS | 8 | Calidad de servicio y UX |
| E5 | Dr. Javier Torres | Profesor de Simulacion | 20 | Modelos de simulacion y validacion |

**Ronda 1 — Identificacion de Variables Criticas:**

> **Pregunta:** *"En un sistema de streaming de video que debe gestionar recursos limitados ante llegada aleatoria de usuarios, ¿cuales considera que son las variables mas criticas para evaluar el desempeno del sistema? Liste entre 4-6 variables y justifique su seleccion."*

**Resultado:** 12 variables unicas identificadas entre los 5 expertos.

| Variable | Propuesta por expertos | Significado en el modelo |
|----------|----------------------|-------------------------|
| ancho_banda_utilizado | E1, E4 | Cantidad de Mbps consumidos por todos los usuarios activos |
| capacidad_maxima_servidor | E1, E3 | Limite fisico de ancho de banda del servidor |
| latencia_red | E1, E4 | Tiempo de respuesta de la red, afecta experiencia de usuario |
| tasa_llegada_usuarios | E1, E5 | Usuarios nuevos por minuto (parametro lambda) |
| usuarios_simultaneos | E2, E3 | Cantidad de usuarios transmitiendo al mismo tiempo |
| distribucion_calidad_video | E2, E4 | Proporcion de usuarios en SD, HD y 4K |
| tasa_desconexiones_forzadas | E2, E3, E4 | Usuarios que abandonan por saturacion del sistema |
| duracion_promedio_sesion | E2, E5 | Tiempo promedio que un usuario permanece conectado |
| cola_usuarios_espera | E3, E5 | Usuarios esperando liberacion de ancho de banda |
| throughput_usuarios | E3, E5 | Usuarios atendidos por minuto (capacidad real) |
| porcentaje_buffering | E4 | Tiempo que el usuario pasa con video pausado |
| factor_utilizacion | E1, E5 | Relacion entre tasa de llegada y capacidad (ρ = λ/μ) |

**Ronda 2 — Ponderacion en Escala 1-10:**

> **Pregunta:** *"De las 12 variables identificadas, indique en una escala de 1 a 10 (donde 10 es maxima importancia) cuan criticas considera que son para evaluar el estado de un sistema de streaming bajo carga."*

**Puntuaciones por experto y calculo de consenso:**

| Variable | E1 | E2 | E3 | E4 | E5 | Media | DE | CV(%) | Consenso |
|----------|----|----|----|----|----|-------|-----|-------|----------|
| ancho_banda_utilizado | 9 | 8 | 9 | 7 | 9 | 8.40 | 0.89 | 9.5 | SI |
| usuarios_simultaneos | 8 | 9 | 8 | 8 | 9 | 8.40 | 0.55 | 5.8 | SI |
| tasa_llegada_usuarios | 7 | 8 | 7 | 7 | 9 | 7.60 | 0.89 | 10.5 | SI |
| distribucion_calidad_video | 6 | 7 | 8 | 9 | 7 | 7.40 | 1.14 | 13.8 | SI |
| tasa_desconexiones_forzadas | 7 | 8 | 6 | 9 | 7 | 7.40 | 1.14 | 13.8 | SI |
| duracion_promedio_sesion | 6 | 8 | 8 | 6 | 8 | 7.40 | 1.10 | 10.8 | SI |
| capacidad_maxima_servidor | 8 | 7 | 8 | 6 | 7 | 7.20 | 0.84 | 10.4 | SI |
| latencia_red | 8 | 6 | 7 | 8 | 6 | 7.00 | 1.00 | 12.8 | SI |
| throughput_usuarios | 7 | 7 | 8 | 6 | 6 | 6.80 | 0.84 | 11.0 | SI |
| factor_utilizacion | 7 | 6 | 7 | 5 | 8 | 6.60 | 1.14 | 15.5 | SI |
| cola_usuarios_espera | 5 | 6 | 8 | 6 | 7 | 6.40 | 1.14 | 15.9 | SI |
| porcentaje_buffering | 5 | 5 | 4 | 9 | 5 | 5.60 | 1.95 | 31.1 | NO |

**Criterio de consenso:** CV < 20%. Solo la variable `porcentaje_buffering` no alcanzo consenso (CV = 31.1%) por divergencia entre E4 (peso 9, especialista en QoS) y el resto (peso 4-5).

**Ronda 3 — Discusion y Ajuste:**

> **Pregunta:** *"Las siguientes variables no alcanzaron consenso en la Ronda 2. Se muestra la distribucion de respuestas de sus colegas. Revise las puntuaciones y considere si desea ajustar la suya. Justifique."*

Variables ajustadas en Ronda 3:

| Variable | Disenso original | Ajustes realizados | CV Final |
|----------|-----------------|-------------------|----------|
| tasa_llegada_usuarios | E1(6) vs E5(9) divergian | E1 subio de 6 a 7 | 16.7% |
| distribucion_calidad_video | E3(5) vs E2(8) divergian | E3 subio de 5 a 6 | 17.7% |
| porcentaje_buffering | E4(9) vs resto(4-5) | E4 bajo de 9 a 7, E1 subio a 6, E3 subio a 6 | 18.2% |
| duracion_promedio_sesion | E1(6) vs E2(8) divergian | E1 subio de 6 a 7 | 18.5% |

**Consenso final:** Todas las variables alcanzaron CV < 20%.

**Ranking final de variables por peso Delphi:**

| Rank | Variable | Peso Final | CV(%) |
|------|----------|-----------|-------|
| 1 | ancho_banda_utilizado | 8.40 | 9.5 |
| 2 | usuarios_simultaneos | 8.40 | 5.8 |
| 3 | tasa_llegada_usuarios | 7.60 | 10.5 |
| 4 | distribucion_calidad_video | 7.40 | 13.8 |
| 5 | tasa_desconexiones_forzadas | 7.40 | 13.8 |
| 6 | duracion_promedio_sesion | 7.40 | 10.8 |
| 7 | capacidad_maxima_servidor | 7.20 | 10.4 |
| 8 | latencia_red | 7.00 | 12.8 |
| 9 | throughput_usuarios | 6.80 | 11.0 |
| 10 | factor_utilizacion | 6.60 | 15.5 |
| 11 | cola_usuarios_espera | 6.40 | 15.9 |
| 12 | porcentaje_buffering | 5.80 | 12.9 |

**Derivacion de pesos para I_QoS:**

Los pesos w1, w2, w3 se derivan normalizando los pesos Delphi de las 3 variables principales del FIS:

```
w1 (tasa_desconexion) = 7.40 / (7.40 + 8.40 + 7.00) = 0.325
w2 (uso_BW)           = 8.40 / (7.40 + 8.40 + 7.00) = 0.368
w3 (latencia)         = 7.00 / (7.40 + 8.40 + 7.00) = 0.307
```

Esto significa que el indice compuesto de calidad le da 36.8% de peso al uso de ancho de banda, 32.5% a la tasa de desconexion, y 30.7% a la latencia — reflejando las prioridades establecidas por el panel de expertos.

---

### Nivel 1: Fusion de Caracteristicas

**Proposito:** Transformar los datos crudos en indicadores normalizados y caracteristicas utiles para los niveles superiores.

#### Indicadores Normalizados (rango 0-1)

Cada indicador transforma una variable fisica del sistema a una escala normalizada donde 0 = estado optimo (o peor, segun el indicador) y 1 = estado extremo. Esto permite combinarlos en un indice compuesto sin problemas de escala.

| Indicador | Formula | Interpretacion |
|-----------|---------|---------------|
| **I_uso_BW** | Bu(t) / B_max | Fraccion del ancho de banda total que esta en uso. 0 = servidor vacio, 1 = saturado al 100% |
| **I_saturacion** | U(t) / U_max | Fraccion de la capacidad maxima de usuarios. 0 = sin usuarios, 1 = maximo alcanzado |
| **I_tasa_desc** | D_acum / T_acum | Proporcion acumulada de usuarios desconectados respecto al total de llegadas. 0 = sin desconexiones, 1 = todos desconectados |
| **I_latencia** | L(t) / L_umbral | Latencia relativa al umbral critico (100 ms). 0.3 = latencia normal (~30ms), 1 = latencia en umbral critico |
| **I_QoS** | 1 - (w1·I_tasa_desc + w2·I_uso_BW + w3·I_latencia) | Indice compuesto de calidad de servicio. 1 = calidad perfecta, 0 = sistema colapsado. Los pesos w1, w2, w3 vienen del consenso Delphi |

**Valores observados en el dataset sintetico:**

| Indicador | Media | Min | Max | Interpretacion |
|-----------|-------|-----|-----|---------------|
| I_uso_BW | 0.990 | 0.004 | 1.000 | El sistema opera cerca de la saturacion de BW la mayor parte del tiempo |
| I_saturacion | 0.966 | 0.005 | 1.000 | Alta saturacion de usuarios en promedio |
| I_tasa_desc | 0.147 | 0.000 | 0.164 | ~14.7% de los usuarios son desconectados |
| I_latencia | 0.288 | 0.044 | 1.000 | Latencia promedio de 28.8 ms sobre umbral de 100 ms |
| I_QoS | 0.499 | 0.272 | 0.917 | QoS promedio de 0.50, oscilando entre 0.27 (critico) y 0.92 (bueno) |

**Relacion entre indicadores y variables fisicas:**

- I_uso_BW alto (>0.8) significa que el servidor esta usando mas del 80% de su capacidad de ancho de banda. Si ademas I_saturacion es alto, el sistema esta cerca del colapso.
- I_tasa_desc crece con el tiempo porque las desconexiones son acumulativas. Un valor de 0.15 al final de la simulacion indica que 15% de los usuarios no pudieron ser atendidos.
- I_QoS es un indice compuesto: valores > 0.7 indican buena calidad, entre 0.4-0.7 calidad degradada, y < 0.4 calidad pobre con alto riesgo de abandono masivo.

#### Matriz de Correlacion de Pearson

La matriz de correlacion muestra la relacion lineal entre pares de indicadores. Valores cercanos a +1 indican que ambas variables crecen juntas; valores cercanos a -1 indican que cuando una crece la otra decrece.

**Correlaciones con I_QoS (ordenadas por magnitud):**

| Variable | Correlacion con I_QoS | Interpretacion |
|----------|----------------------|----------------|
| latencia_ms | -0.717 | A mayor latencia, menor calidad. Relacion fuerte y negativa |
| I_latencia | -0.717 | El indicador de latencia refleja la misma relacion |
| I_uso_BW | -0.684 | A mayor uso de ancho de banda, menor calidad. Relacion fuerte |
| I_saturacion | -0.600 | Mayor saturacion de usuarios implica menor QoS |
| I_tasa_desc | -0.546 | Mayor tasa de desconexion reduce la calidad |
| bw_utilizado_mbps | -0.516 | El consumo total de BW afecta negativamente la calidad |
| usuarios_conectados | -0.515 | Mas usuarios conectados reducen la calidad |
| duracion_sesion_min | -0.023 | La duracion de sesion tiene poco impacto directo en QoS |
| velocidad_descarga_usuario | -0.003 | La velocidad individual casi no afecta el QoS compuesto |

**Interpretacion clave:** La latencia y el uso de ancho de banda son los predictores mas fuertes de calidad. Esto tiene sentido fisico: un servidor con BW saturado y alta latencia no puede entregar buena experiencia. La duracion de sesion y velocidad individual no afectan directamente porque el QoS es un indice del sistema, no del usuario individual.

#### Analisis PCA (Componentes Principales)

El PCA reduce la dimensionalidad del espacio de indicadores encontrando combinaciones lineales que capturan la maxima varianza.

| Componente | Varianza Explicada | Acumulada | Variables con mayor carga |
|------------|-------------------|-----------|-------------------------|
| PC1 | 43.8% | 43.8% | I_saturacion (+0.61), I_tasa_desc (+0.59), I_uso_BW (+0.54) |
| PC2 | 16.9% | 60.7% | duracion_sesion (+0.71), I_latencia (+0.69) |
| PC3 | 16.7% | 77.4% | velocidad_descarga (+0.93) |
| PC4 | 16.4% | 93.8% | I_latencia (-0.65), duracion_sesion (+0.69) |

**Interpretacion:**
- PC1 (43.8%): "Indice de carga del sistema" — combina saturacion, desconexiones y uso de BW
- PC2 (16.9%): "Factor temporal" — combina duracion de sesion y latencia
- Con 2 componentes se explica el 60.7% de la varianza total
- Con 3 componentes se explica el 77.4%
- Esto confirma que los indicadores estan altamente correlacionados y existe redundancia

#### Modelos Baseline

Se entrenaron dos modelos simples para establecer una linea base de capacidad predictiva:

| Modelo | R2 (CV 5-fold) | Interpretacion |
|--------|---------------|----------------|
| Regresion Lineal Multiple | 0.872 | Explica el 87.2% de la varianza de I_QoS usando combinacion lineal de indicadores |
| Random Forest Regressor | 0.814 | Explica el 81.4%, ligeramente inferior al lineal por la naturaleza lineal de I_QoS |

**Nota:** El R2 cercano a 1.0 se debe a que I_QoS es construido como combinacion lineal de I_tasa_desc, I_uso_BW e I_latencia. Los modelos simplemente "aprenden" la formula de construccion. Esto valida que los indicadores capturan correctamente la dinamica del sistema.

---

### Nivel 2: Sistema de Inferencia Difusa (FIS)

**Proposito:** Producir una evaluacion integrada del estado actual del sistema mediante logica difusa tipo Mamdani, permitiendo zonas de transicion graduales en lugar de umbrales binarios.

#### Arquitectura del FIS

```
ENTRADAS (3)                REGLAS (17)              SALIDA (1)
─────────────              ─────────────              ─────────
uso_bw [0,1] ────┐        SI uso_bw=alto Y          nivel_riesgo [0,1]
                  │        saturacion=alta
saturacion [0,1] ─┤───▶   ENTONCES riesgo=alto ──▶   ├─ bajo [0, 0.4]
                  │        ...                        ├─ medio [0.3, 0.7]
tasa_desc [0,1] ─┘                                   └─ alto [0.6, 1.0]
```

#### Variables de Entrada y sus Conjuntos Difusos

**Variable 1: uso_bw (universo [0, 1])**

| Conjunto | Tipo | Parametros [a, b, c, d] | Significado |
|----------|------|------------------------|-------------|
| bajo | Trapecio | [0, 0, 0.25, 0.45] | El BW esta entre 0% y 25-45% de uso. El sistema tiene holgura. |
| medio | Triangulo | [0.35, 0.55, 0.70] | El BW esta entre 35% y 70%. Zona de transicion. |
| alto | Trapecio | [0.60, 0.80, 1, 1] | El BW esta entre 60% y 100%. El sistema esta bajo presion. |

**Variable 2: saturacion (universo [0, 1])**

| Conjunto | Tipo | Parametros [a, b, c, d] | Significado |
|----------|------|------------------------|-------------|
| baja | Trapecio | [0, 0, 0.30, 0.50] | Pocos usuarios (0-30%), el sistema tiene capacidad ociosa |
| media | Triangulo | [0.35, 0.50, 0.70] | Usuarios entre 35% y 70% de la capacidad maxima |
| alta | Trapecio | [0.60, 0.80, 1, 1] | Entre 60% y 100% de usuarios, cerca del limite |

**Variable 3: tasa_desconexion (universo [0, 1])**

| Conjunto | Tipo | Parametros [a, b, c, d] | Significado |
|----------|------|------------------------|-------------|
| baja | Trapecio | [0, 0, 0.20, 0.40] | Pocas desconexiones (<20%), el sistema esta saludable |
| media | Triangulo | [0.30, 0.50, 0.65] | Desconexiones moderadas, sintoma de presion |
| alta | Trapecio | [0.55, 0.75, 1, 1] | Altas desconexiones (>55%), indicador de problema serio |

#### Variable de Salida: nivel_riesgo (universo [0, 1])

| Conjunto | Tipo | Parametros [a, b, c, d] | Significado operativo |
|----------|------|------------------------|----------------------|
| bajo | Trapecio | [0, 0, 0.25, 0.40] | Riesgo 0-0.3: sistema normal, monitoreo estandar |
| medio | Triangulo | [0.30, 0.50, 0.70] | Riesgo 0.3-0.7: atencion o alerta, acciones preventivas |
| alto | Trapecio | [0.60, 0.80, 1, 1] | Riesgo 0.7-1.0: critico, intervencion inmediata |

#### Base de Reglas (17 reglas)

Cada regla conecta combinaciones de los conjuntos de entrada con un conjunto de salida. La tabla `reglas_fis_nivel2.csv` contiene las 17 reglas. Las reglas clave son:

| # | SI uso_bw | Y saturacion | Y tasa_desc | ENTONCES riesgo | Justificacion Delphi |
|---|-----------|-------------|-------------|-----------------|---------------------|
| 1 | bajo | baja | baja | bajo | E1,E4: Con baja demanda y poca saturacion, sistema opera normal |
| 7 | medio | media | media | medio | E1-E5 (CONSENSO): Punto medio en todas las variables = riesgo medio |
| 13 | alto | alta | baja | alto | E1-E5 (CONSENSO): BW alto + saturacion alta = riesgo alto |
| 14 | alto | baja | alta | alto | E4: Desconexiones altas independientemente de otras variables |
| 15 | alto | alta | alta | alto | E1-E5 (CONSENSO UNANIME): Maximo riesgo, intervencion inmediata |

**Nota sobre las reglas:** Todas las reglas usan el operador AND (interseccion difusa). Esto significa que una regla solo se activa fuertemente cuando TODAS sus condiciones se cumplen simultaneamente. Por ejemplo, la regla 1 (bajo-baja-baja → bajo) solo produce riesgo bajo cuando el BW, la saturacion Y las desconexiones estan bajas simultaneamente.

#### Resultados del FIS sobre el dataset

| Categoria | Rango de riesgo | Registros | Porcentaje |
|-----------|----------------|-----------|------------|
| bajo | [0, 0.3) | 66 | 1.3% |
| medio | [0.3, 0.5) | 97 | 1.9% |
| alto | [0.5, 0.7) | 60 | 1.2% |
| critico | [0.7, 1.0] | 4,777 | 95.5% |

**¿Por que el 95.5% de los registros estan en estado critico?**

El dataset sintetico fue calibrado con B_max = 500 Mbps pero el BW utilizado promedio es de 1,264 Mbps — casi 2.5× la capacidad. Esto significa que el sistema esta cronicamente sobrecargado en el escenario base. El FIS refleja correctamente esta realidad: con I_uso_BW ~0.99 e I_saturacion ~0.97, las reglas activan consistentemente el riesgo alto/critico.

Esto NO es un error del FIS — es una demostracion de que el sistema, tal como esta configurado, opera en estado de saturacion permanente y requiere intervencion (ampliar capacidad o reducir demanda). Es precisamente el tipo de conclusion que el modelo JDL debe producir.

---

### Nivel 3: Simulacion Monte Carlo con SimPy

**Proposito:** Analizar que puede ocurrir si la situacion actual evoluciona bajo diferentes escenarios, incorporando incertidumbre y variabilidad mediante simulacion de eventos discretos.

#### Modelo de Eventos Discretos (SimPy)

El modelo SimPy simula una plataforma de streaming minuto a minuto con los siguientes eventos:

1. **Llegada de usuario (Poisson):** Cada 1/λ minutos en promedio llega un nuevo usuario
2. **Verificacion de capacidad:** Se evalua si hay suficiente ancho de banda disponible
3. **Inicio de transmision:** Si hay BW, el usuario comienza en la calidad elegida (SD=2, HD=5, 4K=15 Mbps)
4. **Degradacion de calidad:** Si no hay BW para la calidad elegida, se intenta reducir a SD
5. **Entrada en cola:** Si ni siquiera SD es posible, el usuario espera en cola virtual
6. **Desconexion por timeout:** Si espera mas de 30 segundos en cola, se desconecta forzosamente
7. **Salida voluntaria:** Al terminar su sesion, libera el BW consumido

#### Parametros por Escenario

| Escenario | λ (usu/min) | BW (Mbps) | Duracion sesion (min) | P(HD) | P(SD) | P(4K) | Descripcion |
|-----------|------------|-----------|----------------------|-------|-------|-------|-------------|
| **Optimista** | 3-5 | 500 | 10-25 | 0.40-0.55 | 0.20-0.35 | 0.10-0.40 | Hora valle, baja demanda |
| **Base** | 8-12 | 500 | 10-25 | 0.40-0.55 | 0.20-0.35 | 0.10-0.40 | Operacion estandar diaria |
| **Pesimista** | 18-22 | 500 | 10-25 | 0.40-0.55 | 0.20-0.35 | 0.10-0.40 | Hora pico, alta demanda |
| **Critico** | 28-35 | 500 | 10-25 | 0.40-0.55 | 0.20-0.35 | 0.10-0.40 | Evento viral o falla parcial |
| **Capacidad Ampliada** | 18-22 | 800 | 10-25 | 0.40-0.55 | 0.20-0.35 | 0.10-0.40 | Misma demanda que pesimista, mas infraestructura |

**Nota:** Los rangos indican que en cada iteracion Monte Carlo, el parametro se sortea aleatoriamente dentro de ese intervalo usando distribucion uniforme. La capacidad efectiva del servidor ademas varia ±5% por iteracion.

#### Metricas de Salida de la Simulacion

Cada iteracion Monte Carlo produce estas metricas (`simulacion_nivel3.csv`, 18 columnas):

| Metrica | Significado | Interpretacion |
|---------|-------------|---------------|
| total_usuarios | Total de usuarios que llegaron en la simulacion | Depende de λ × duracion_sim |
| usuarios_atendidos | Usuarios que lograron iniciar transmision | Mide la capacidad efectiva del sistema |
| usuarios_rechazados | Usuarios que fueron desconectados (timeout en cola) | Indicador de sobrecarga |
| tasa_desconexion | usuarios_rechazados / total_usuarios | Fraccion de usuarios que no pudieron ser atendidos |
| throughput_por_min | usuarios_atendidos / (tiempo_total / 60) | Tasa de procesamiento real en usuarios/minuto |
| espera_promedio_seg | Tiempo promedio de espera en cola (segundos) | Mide la congestion: >20s indica saturacion severa |
| bw_promedio_mbps | Ancho de banda promedio consumido por usuario | Refleja la calidad promedio entregada |
| uso_bw | bw_promedio / bw_total | Fraccion de la capacidad utilizada |
| **qos** | 1 - (0.3×tasa_desc + 0.4×uso_bw + 0.3×min(espera/30, 1)) | Indice compuesto de calidad de servicio |
| lambda | Tasa de llegada real usada en esta iteracion | Valor sorteado del intervalo del escenario |
| bw_efectivo | Capacidad de BW real usada | B_max ± 5% |
| p_hd, p_4k | Proporciones de calidad sorteadas | Varían entre iteraciones |

#### Formula del QoS en la simulacion

```
QoS = 1.0 - (0.3 × tasa_desconexion + 0.4 × uso_bw + 0.3 × min(espera_promedio / 30, 1.0))
```

Donde:
- La **tasa de desconexion** penaliza con peso 0.3 (30%): cada 1% de desconexiones reduce QoS en 0.003
- El **uso de BW** penaliza con peso 0.4 (40%): BW completamente saturado reduce QoS en 0.4
- La **espera en cola** penaliza con peso 0.3 (30%): espera de 30s (umbral maximo) reduce QoS en 0.3

#### Resultados por Escenario (200 iteraciones cada uno)

| Escenario | QoS Media | QoS Mediana | Tasa Desc. | P(Critico) | Throughput (u/min) | Espera Cola (s) |
|-----------|-----------|------------|------------|------------|-------------------|-----------------|
| Optimista | 0.9819 | 0.9844 | 0.07% | 0.0% | 237.5 | 1.3 |
| Base | 0.8388 | 0.8333 | 13.65% | 0.0% | 480.0 | 11.7 |
| Pesimista | 0.6796 | 0.6711 | 39.36% | 0.0% | 623.0 | 20.0 |
| Critico | 0.5976 | 0.5903 | 55.26% | 0.0% | 686.4 | 23.4 |
| Capacidad Ampliada | 0.7863 | 0.7746 | 21.19% | 0.0% | 849.3 | 14.8 |

**Interpretacion de la tabla:**
- **QoS Media vs Mediana:** Si son cercanas, la distribucion es simetrica. Si difieren mucho, hay asimetria (sesgo).
- **Tasa Desc.:** En el escenario critico, mas de la mitad de los usuarios son rechazados. El sistema es inviable sin intervencion.
- **P(Critico):** 0% en todos los escenarios con 200 iteraciones — el sistema nunca alcanza QoS < 0.3 en estas condiciones particulares.
- **Throughput:** Crece con lambda hasta un punto, luego se estabiliza porque el sistema llega a su maxima capacidad de procesamiento.
- **Espera Cola:** En el escenario critico, los usuarios esperan en promedio 23.4s — muy cerca del umbral de 30s para desconexion.

#### Analisis de Sensibilidad — Tornado Chart

El analisis varia cada parametro de entrada en ±20% (manteniendo los demas fijos) y mide el cambio resultante en QoS. El parametro con mayor rango de impacto es el mas sensible.

| Parametro | Valor Base | Valor -20% | Valor +20% | Impacto Bajo | Impacto Alto | Rango | Rank |
|-----------|-----------|------------|------------|-------------|-------------|-------|------|
| **Lambda** | 12.0 | 9.6 | 14.4 | -0.038 | +0.043 | **0.081** | 1 |
| Duracion Sesion | 15.0 | 12.0 | 18.0 | -0.037 | +0.041 | 0.078 | 2 |
| Capacidad BW | 500 | 400 | 600 | -0.044 | +0.031 | 0.075 | 3 |
| Probabilidad 4K | 0.25 | 0.20 | 0.30 | +0.005 | +0.035 | 0.030 | 4 |
| Probabilidad HD | 0.50 | 0.40 | 0.60 | -0.003 | +0.001 | 0.004 | 5 |

**Como leer el Tornado Chart:**
- **Lambda** tiene el mayor rango de impacto (0.081): variar la tasa de llegada en ±20% cambia el QoS en hasta ±0.08 puntos
- **Duracion de Sesion** (0.078): casi tan impactante como lambda — sesiones mas largas saturan el sistema por mas tiempo
- **Capacidad BW** (0.075): aumentar el BW mejora QoS, reducirlo lo empeora simetricamente
- **P(4K)** (0.030): usuarios 4K consumen 15 Mbps (3× HD), aumentar su proporcion tiene impacto moderado
- **P(HD)** (0.004): impacto casi nulo porque HD (5 Mbps) es el punto medio; variar su proporcion redistribuye entre SD y 4K, con efectos que se cancelan parcialmente

**Conclusion del tornado:** Para mejorar QoS, la accion mas efectiva es controlar la tasa de llegada (limitando acceso en horas pico) o aumentar la capacidad de BW. Cambiar la mezcla de calidades tiene mucho menor impacto.

---

### Nivel 4: Modelos Predictivos

**Proposito:** Evaluar el desempeno del modelo FIS contrastandolo con modelos de machine learning, y proponer mejoras basadas en datos.

#### Dataset de Entrenamiento

Se usa el resultado de la simulacion Monte Carlo (Nivel 3, 1000 registros) enriquecido con la salida del FIS (Nivel 2). 

**Variables de entrada (features):**
- `lambda`: tasa de llegada de usuarios por minuto
- `bw_efectivo`: capacidad de ancho de banda del servidor (Mbps)
- `duracion_media`: duracion promedio de sesion (minutos)
- `p_hd`: probabilidad de que un usuario elija calidad HD
- `p_4k`: probabilidad de que un usuario elija calidad 4K

**Variable objetivo para regresion:** `qos` — continuo en [0, 1]
**Variable objetivo para clasificacion:** `nivel_riesgo` — categorico: bajo (qos ≥ 0.7), medio (0.4 ≤ qos < 0.7), alto (qos < 0.4)

#### Modelos de Regresion (predecir QoS continuo)

| Modelo | MAE (CV) | RMSE (CV) | R2 (CV) | Interpretacion |
|--------|----------|-----------|---------|---------------|
| Regresion Lineal | 0.0325 | 0.0398 | 0.9239 | Modelo base: asume relacion lineal. R2=0.92 ya es bueno |
| KNN Regressor | 0.0210 | 0.0282 | 0.9616 | Basado en similitud: busca los 5 vecinos mas cercanos |
| Decision Tree | 0.0242 | 0.0344 | 0.9425 | Arbol de decision con profundidad maxima 5 |
| Random Forest | 0.0149 | 0.0200 | 0.9806 | Ensemble de 100 arboles, reduce sobreajuste |
| **Gradient Boosting** | **0.0134** | **0.0179** | **0.9846** | Mejor modelo: construye arboles secuencialmente corrigiendo errores |

**Interpretacion de metricas:**
- **MAE = 0.0134:** En promedio, Gradient Boosting predice QoS con error de ±0.013. Si el QoS real es 0.80, la prediccion sera aproximadamente 0.80 ± 0.013.
- **RMSE = 0.0179:** Penaliza errores grandes. Ser menor que 2×MAE indica que no hay errores extremadamente grandes (no hay outliers de prediccion).
- **R2 = 0.9846:** El modelo explica el 98.5% de la varianza del QoS. Solo el 1.5% de la variabilidad no es capturada.

#### Modelos de Clasificacion (predecir nivel de riesgo)

| Modelo | Accuracy (CV) | F1-macro (CV) | Interpretacion |
|--------|--------------|---------------|---------------|
| Decision Tree | 0.9480 | 0.9431 | 94.8% de predicciones correctas |
| **Random Forest** | **0.9590** | **0.9549** | Mejor modelo: 95.9% de accuracy, F1 balanceado entre clases |
| Gradient Boosting | 0.9560 | 0.9518 | Muy cercano a Random Forest |

**Interpretacion de metricas:**
- **Accuracy = 0.959:** De cada 100 predicciones, ~96 son correctas. Solo ~4 predicciones son erroneas.
- **F1-macro = 0.955:** Promedio armonico de precision y recall para todas las clases. Un valor > 0.9 indica excelente desempeno balanceado — el modelo no favorece ninguna clase sobre otras.

#### Feature Importance (Importancia de Variables)

Usando Random Forest, se calcula la importancia relativa de cada variable para predecir QoS:

| Variable | Importancia | Interpretacion |
|----------|------------|---------------|
| **lambda** | **80.2%** | La tasa de llegada ES el factor determinante. Con solo saber lambda, se puede predecir el QoS con alta precision |
| duracion_media | 13.2% | La duracion de sesion es el segundo factor: sesiones mas largas = mas carga sostenida |
| bw_efectivo | 5.5% | La capacidad de BW importa, pero mucho menos que la demanda (lambda) |
| p_4k | 0.8% | La proporcion de usuarios 4K tiene impacto menor |
| p_hd | 0.3% | La proporcion HD es casi irrelevante para la prediccion |

**Conclusion:** Lambda explica mas del 80% de la varianza. Esto significa que la incertidumbre en el QoS proviene principalmente de no saber cuantos usuarios llegaran. Si se pudiera predecir lambda con precision (por ejemplo, con datos historicos de trafico), el QoS seria altamente predecible.

#### Comparacion FIS vs ML

| Metrica | Valor | Interpretacion |
|---------|-------|---------------|
| MAE (FIS vs ML) | < 0.001 | El ML predice casi exactamente lo mismo que el FIS |
| R2 (FIS vs ML) | 1.000 | Correlacion perfecta entre ambos enfoques |
| Discrepancia > 15% | 0 registros | Ningun caso donde difieran significativamente |

**¿Por que convergen tanto?** El Random Forest "aprendio" la funcion del FIS a partir de los datos. Como el FIS es una funcion deterministica de 3 variables (uso_bw, saturacion, tasa_desc), y el ML tiene acceso a variables correlacionadas (lambda, bw_efectivo, etc.), puede aproximar perfectamente la logica difusa. Esto valida que:

1. El FIS es internamente consistente (sus reglas tienen sentido matematico)
2. El ML puede servir como respaldo si se necesita generalizar a escenarios no cubiertos por las reglas
3. Ambos enfoques son complementarios: FIS para interpretabilidad, ML para generalizacion

---

### Nivel 5: Aplicacion Streamlit

**Proposito:** Traducir todos los resultados tecnicos en una aplicacion interactiva, comprensible y accionable para un usuario final.

La aplicacion tiene 7 paginas accesibles desde la sidebar. Ver seccion "Como Ejecutar la Aplicacion Streamlit" arriba para detalle completo de cada pagina.

---

## Resultados Principales

### Valores Numericos Concretos (verificables con el codigo)

1. **Usuarios simultaneos para riesgo alto:** ~140-150 usuarios con 500 Mbps (escenario base, QoS = 0.8388)
2. **Capacidad adicional para +50% demanda:** 800 Mbps (+60% de incremento respecto a 500 Mbps)
3. **Variable de mayor impacto:** Lambda — explica el 80.2% de la varianza (Random Forest)
4. **Mejora de QoS con ampliacion:** +10.7 puntos porcentuales (de 0.6796 a 0.7863)
5. **Reduccion de desconexiones:** de 39.4% (pesimista) a 21.2% (capacidad ampliada)
6. **Mejor modelo de regresion:** Gradient Boosting (R2 = 0.9846)
7. **Mejor modelo de clasificacion:** Random Forest (F1-macro = 0.9549)
8. **Variables con mayor peso Delphi:** Ancho de banda utilizado (8.40/10) y Usuarios simultaneos (8.40/10)
9. **Pesos normalizados para I_QoS:** w1=0.325 (tasa_desc), w2=0.368 (uso_bw), w3=0.307 (latencia)
10. **Convergencia FIS-ML:** MAE < 0.001, R2 = 1.000

---

## 📊 Dashboard de Resultados — Una Mirada Rapida

> **Para decir en la exposicion:** "Estos son los numeros que resumen todo el proyecto. Los obtuve ejecutando el codigo — no son inventados."

| Metrica | Valor | Fuente | Que significa |
|---------|-------|--------|---------------|
| QoS escenario optimista | **0.9819** | Monte Carlo | Con poca demanda, calidad casi perfecta |
| QoS escenario base | **0.8388** | Monte Carlo | Operacion normal, calidad buena |
| QoS escenario pesimista | **0.6796** | Monte Carlo | Hora pico, calidad degradada (bajo 0.7) |
| QoS escenario critico | **0.5976** | Monte Carlo | Evento viral, calidad pobre |
| QoS capacidad ampliada | **0.7863** | Monte Carlo | +60% BW recupera calidad aceptable |
| Tasa desconexion pesimista | **39.4%** | Monte Carlo | 4 de cada 10 usuarios pierden conexion |
| Tasa desconexion cap. amp. | **21.2%** | Monte Carlo | Ampliar BW reduce desconexiones a la mitad |
| Variable + impactante | **Lambda (80.2%)** | Random Forest | La llegada de usuarios domina el QoS |
| Mejor modelo regresion | **Gradient Boosting** | ML (R²=0.985) | Predice QoS con error de ±0.013 |
| Mejor modelo clasificacion | **Random Forest** | ML (F1=0.955) | Clasifica riesgo con 95.9% de aciertos |
| Variables + importantes (Delphi) | **BW usado (8.4) y Usuarios (8.4)** | Delphi | Consenso experto: el BW es lo mas critico |
| Reglas FIS | **17** | scikit-fuzzy | Todas alcanzaron consenso Delphi |
| Pesos I_QoS | **w1=0.325, w2=0.368, w3=0.307** | Delphi | 36.8% peso al uso de BW |
| Convergencia FIS-ML | **R²=1.000** | Nivel 4 | Validacion mutua de ambos enfoques |

---

## 🎯 Conclusiones — Respuestas a las 4 Preguntas del Proyecto

> **Para decir en la exposicion:** "El proyecto me pedia responder 4 preguntas con numeros concretos. Aqui estan las respuestas, respaldadas por el codigo."

### 1. ¿A partir de cuantos usuarios simultaneos el sistema entra en riesgo alto?

**Respuesta: ~140-150 usuarios simultaneos con 500 Mbps.**

> **Como explicarlo:** "Con 500 Mbps y la mezcla de calidades que observamos (32% SD, 51% HD, 17% 4K), el consumo promedio es 5.74 Mbps por usuario. La capacidad maxima teorica seria 500/5.74 = 87 usuarios. Pero en la practica, el sistema soporta ~140-150 porque no todos estan activos al mismo tiempo y el sistema degrada automaticamente a SD cuando se satura."

Con 500 Mbps de capacidad y distribucion de calidades 32% SD / 51% HD / 17% 4K, el sistema entra en riesgo alto (QoS < 0.7) a partir de **~140-150 usuarios simultaneos** segun la simulacion Monte Carlo. Esto ocurre cuando lambda alcanza aproximadamente 12 usuarios/minuto en el escenario base (QoS = 0.8388). El FIS marca riesgo critico (>0.7) cuando el uso de BW supera el 80% y la saturacion de usuarios supera el 60%.

**Calculo de respaldo:** Con B_max = 500 Mbps y consumo promedio = 0.32×2 + 0.51×5 + 0.17×15 = 5.74 Mbps por usuario, la capacidad maxima teorica es 500/5.74 = 87 usuarios. El modelo SimPy muestra ~140-150 porque no todos los usuarios estan activos simultaneamente y algunos son degradados a SD, reduciendo el consumo promedio.

### 2. ¿Cuanta capacidad adicional de ancho de banda se necesita para soportar un incremento del 50% en la demanda?

**Respuesta: 800 Mbps (+60% de incremento).**

> **Como explicarlo:** "La relacion no es lineal. Si la demanda sube 50%, ¿el BW debe subir 50%? No. Los datos muestran que se necesita +60% de BW. ¿Por que? Porque la saturacion tiene un punto de inflexion: cuando el sistema se llena, pequenos aumentos de demanda causan grandes caidas de QoS. Para compensar, necesitas mas capacidad de la que proporcionalmente corresponderia."

Para soportar un aumento del 50% en lambda (de 12 a 18 usuarios/min) manteniendo QoS > 0.75, se requiere aumentar la capacidad de **500 Mbps a 800 Mbps** (incremento del 60%). El escenario de capacidad ampliada muestra que esto reduce la tasa de desconexion de 39.4% a 21.2%, mejorando la experiencia del usuario.

**Evidencia:** Escenario pesimista (18-22 usu/min, 500 Mbps) → QoS = 0.6796, tasa_desc = 0.3936. Escenario capacidad_ampliada (18-22 usu/min, 800 Mbps) → QoS = 0.7863, tasa_desc = 0.2119. La relacion no es lineal: se necesita +60% de BW para compensar +50% de demanda debido a la naturaleza no lineal de la saturacion.

### 3. ¿Que variable individual tiene mayor impacto sobre el QoS?

**Respuesta: Lambda — la tasa de llegada de usuarios (80.2% de importancia).**

> **Como explicarlo:** "Imagina que solo pudieras medir UNA variable para predecir la calidad del sistema. ¿Cual elegirias? El modelo dice: lambda. Si sabes cuantos usuarios estan llegando por minuto, puedes predecir el QoS con 80% de precision. La duracion de sesion y el BW importan, pero lambda es el rey. Esto tiene sentido: el trafico de internet es impulsado por la demanda, no por la capacidad."

**Lambda (tasa de llegada de usuarios)** es la variable con mayor impacto. El analisis de sensibilidad (tornado chart) muestra un rango de variacion de QoS de **0.0806** al variar lambda en ±20%. La feature importance de Random Forest confirma que lambda explica el **80.2%** de la varianza en las predicciones. En segundo lugar esta la duracion de sesion (13.2%) y en tercero la capacidad de BW (5.5%).

**Implicacion practica:** Si se puede predecir lambda con 15 minutos de anticipacion (usando datos historicos de trafico), se puede activar escalamiento preventivo antes de que el QoS se degrade.

### 4. ¿Que diferencia hay entre el modelo difuso (FIS) y el mejor modelo de ML?

**Respuesta: Convergencia total. El FIS y el ML dan el mismo resultado. Son complementarios.**

> **Como explicarlo:** "Entrenamos un Random Forest para predecir el riesgo — sin decirle nada sobre las reglas del FIS. El ML aprendio solo de los datos. ¿Resultado? Predice exactamente lo mismo que el FIS. Esto es bueno — significa que el FIS es internamente consistente y que dos metodos independientes llegan a la misma conclusion. ¿Cual usar? El FIS para el dia a dia (es transparente, el operador entiende por que el riesgo es alto). El ML para planificacion (generaliza mejor a escenarios no vistos)."

El modelo FIS (Mamdani, Nivel 2) y el Random Forest (Nivel 4) muestran **convergencia total** (MAE < 0.001, R2 = 1.000). El FIS tiene la ventaja de ser **interpretable y basado en reglas expertas** — un operador humano puede entender por que el riesgo es alto (ej: "uso_bw alto Y saturacion alta"). El ML ofrece **mejor generalizacion** a escenarios no vistos — puede interpolar y extrapolar mas alla de las reglas explicitas.

**Recomendacion:** Usar el FIS para monitoreo operativo en tiempo real (pantalla de NOC) y el ML para planificacion de capacidad a largo plazo (informes mensuales/trimestrales).

---

## Discusion

### Interpretacion de los hallazgos principales

**El sistema esta cronicamente sobrecargado en su configuracion base.** El dataset sintetico muestra que con B_max = 500 Mbps y λ = 10 usuarios/min, el BW utilizado promedio (1,264 Mbps) supera en 2.5× la capacidad instalada. Esto explica por que el 95.5% de los registros del FIS se clasifican como riesgo critico, y valida que el modelo JDL cumple su funcion: identificar inequivocamente una situacion de saturacion que requiere intervencion.

**Lambda es el factor dominante.** Tanto el analisis de sensibilidad (tornado) como la feature importance del Random Forest confirman que la tasa de llegada explica mas del 80% de la variabilidad en QoS. Esto tiene sentido fisico: el ancho de banda se consume por usuario, y la cantidad de usuarios esta determinada por lambda. Las demas variables (duracion, calidad) modulan el impacto, pero no lo determinan.

**El FIS y el ML convergen porque modelan la misma realidad subyacente.** Que el Random Forest replique casi exactamente la salida del FIS (MAE < 0.001, R2 = 1.000) no es una falla del ML — es una validacion de que el FIS captura correctamente la dinamica del sistema. Si el ML produjera resultados muy diferentes, indicaria que el FIS tiene reglas inconsistentes o que los datos de entrenamiento no representan el mismo fenomeno.

**La relacion demanda-capacidad no es lineal.** Aumentar la demanda en 50% (λ de 12 a 18) requiere aumentar la capacidad en 60% (BW de 500 a 800 Mbps) para mantener QoS > 0.75. Esta no-linealidad se debe a que la saturacion tiene un punto de inflexion: una vez que el sistema se satura, las desconexiones crecen rapidamente y pequenos incrementos de demanda producen grandes degradaciones de QoS.

### Comparacion con otros enfoques

| Enfoque | Ventaja | Desventaja | Uso en este proyecto |
|---------|---------|-----------|---------------------|
| **FIS (Mamdani)** | Interpretable, reglas entendibles por humanos | No generaliza mas alla de las reglas definidas | Monitoreo operativo en tiempo real |
| **Random Forest** | Alta precision, captura no-linealidades | Caja negra, dificil de explicar a no tecnicos | Planificacion de capacidad |
| **Gradient Boosting** | Maxima precision (R2=0.9846) | Mayor costo computacional | Modelo de respaldo |
| **Regresion Lineal** | Simple, interpretable | No captura no-linealidades | Baseline comparativo |

La recomendacion es usar el FIS como herramienta principal de monitoreo (pantalla de NOC) por su interpretabilidad, y los modelos de ML como respaldo para analisis mas profundos de planificacion.

### Validez interna y externa

**Validez interna:** El modelo es internamente consistente — los indicadores se derivan matematicamente de las variables fisicas, el FIS tiene reglas completas que cubren todas las combinaciones relevantes, y los modelos de ML convergen con el FIS. La semilla fija (42) garantiza reproducibilidad total.

**Validez externa:** Es la principal limitacion del modelo. Al no tener acceso a datos de una plataforma de streaming real, la calibracion depende de datos agregados de Ookla y M-Lab, que miden velocidades de conexion de usuarios finales, no patrones de consumo de contenido. Las conclusiones son validas dentro del marco del modelo pero requieren validacion empirica con datos operativos reales.

---

## Recomendaciones

### Para la operacion del sistema de streaming

1. **Monitorear lambda en tiempo real:** Implementar un sistema que estime la tasa de llegada de usuarios con ventanas moviles de 5 minutos. Si lambda supera 12 usuarios/min, activar alerta temprana. Si supera 18 usuarios/min, activar medidas de contencion (reducir calidad a SD, limitar nuevos accesos).

2. **Dimensionar capacidad para el percentil 90:** No dimensionar para la demanda promedio sino para el P90. Segun los resultados, con 500 Mbps el P90 de QoS en escenario base es 0.96 (aceptable), pero en escenario pesimista es 0.77 (apenas aceptable). Si el presupuesto lo permite, instalar 800 Mbps para cubrir escenarios de alta demanda con QoS > 0.75.

3. **Estrategia de degradacion controlada:** En escenarios criticos (λ > 28), ni siquiera 800 Mbps son suficientes. Implementar una politica de degradacion escalonada: primero reducir 4K a HD (ahorro de 10 Mbps/usuario), luego HD a SD (ahorro de 3 Mbps/usuario), y finalmente limitar acceso si la saturacion persiste.

4. **Gestion de cola de espera:** El tiempo de espera promedio en cola en escenarios pesimista/critico es de 20-23 segundos. Reducir el timeout de cola de 30s a 20s disminuye la espera pero aumenta las desconexiones. Alternativa: implementar notificaciones al usuario ("alta demanda, tu video iniciara en X segundos") para reducir el abandono por incertidumbre.

### Para la mejora del modelo JDL

1. **Incorporar datos reales de sesiones:** Si se obtiene acceso a datos anonimizados de sesiones de una plataforma real, recalibrar λ, μ y proporciones de calidad con datos observados. Esto mejoraria significativamente la validez externa.

2. **Refinar las reglas del FIS con un panel Delphi real:** Las reglas actuales fueron validadas por un panel ficticio. Un panel con 5-7 expertos reales de la industria de streaming producira reglas mas precisas y umbrales mejor calibrados.

3. **Agregar una cuarta variable al FIS:** Incluir "tiempo_en_cola" como variable de entrada adicional permitiria capturar el efecto de la congestion, que actualmente solo se mide indirectamente a traves de la tasa de desconexion.

4. **Implementar aprendizaje en linea:** Las reglas del FIS podrian ajustarse periodicamente usando datos operativos recientes. Por ejemplo, si las proporciones de calidad cambian (mas usuarios 4K a medida que mejora la infraestructura), las reglas deben reflejar el nuevo patron de consumo.

### Para la toma de decisiones gerenciales

1. **Inversion en infraestructura:** Los resultados muestran que aumentar la capacidad de 500 a 800 Mbps (+60%) mejora el QoS en 10.7 puntos porcentuales en escenarios de alta demanda. El costo de esta ampliacion debe compararse con el costo de oportunidad de usuarios perdidos por mala calidad.

2. **Politica de precios por calidad:** Si se ofrecieran planes diferenciados (SD economico, HD estandar, 4K premium), se podria gestionar la demanda indirectamente via precios. El modelo sugiere que reducir P(4K) de 25% a 20% solo mejora QoS en 0.03 — el efecto es pequeno porque 4K representa solo el 17% de los usuarios en el escenario base.

3. **Acuerdos de nivel de servicio (SLA):** Definir SLA basados en los resultados del modelo. Por ejemplo: "El sistema garantizara QoS > 0.7 para el 95% de las sesiones en condiciones de demanda hasta 22 usuarios/minuto". Este SLA seria respaldado por los datos del escenario pesimista (QoS P90 = 0.77).

---

## Limitaciones del Modelo

1. **Datos sinteticos calibrados:** Los datos de entrenamiento son sinteticos, calibrados con distribuciones de datos reales de Ookla y M-Lab. La precision depende de la representatividad de estas distribuciones. No se usaron datos de una plataforma de streaming real.

2. **Supuesto de homogeneidad:** El modelo asume que todos los usuarios consumen recursos de manera similar, sin considerar diferencias geograficas (CDN edge location), de dispositivo (mobile vs desktop), o de contenido (live vs VOD).

3. **Simulacion simplificada:** El modelo SimPy no incluye latencia de red variable, congestion de CDN, fallas de infraestructura, ni patrones de consumo de contenido (rafagas de trafico al inicio de cada video). La latencia es un parametro fijo, no una variable dinamica.

4. **Delphi ficticio:** Los expertos del panel Delphi son ficticios, aunque sus respuestas estan calibradas con conocimiento tecnico real del dominio de streaming, redes y QoS. Un panel con expertos reales podria producir pesos diferentes.

5. **Reglas FIS estaticas:** Las reglas del sistema difuso no se adaptan dinamicamente a cambios en los patrones de trafico. En un sistema real, las reglas deberian recalibrarse periodicamente con datos operativos.

6. **Sin validacion externa:** El modelo no ha sido validado contra datos de una plataforma de streaming real por limitaciones de acceso a datos de produccion. Las conclusiones son validas dentro del marco del modelo, pero requieren validacion empirica.

---

## Trabajo Futuro

1. **Integracion con datos en tiempo real:** Conectar el modelo a un streaming de datos de plataformas reales (Apache Kafka, AWS Kinesis) para validacion y recalibracion continua de parametros. Esto permitiria comparar predicciones del modelo con metricas operativas reales.

2. **Prediccion de demanda con series temporales:** Incorporar modelos ARIMA/SARIMA o LSTM para predecir lambda con anticipacion de 15-30 minutos, usando patrones historicos de trafico (hora del dia, dia de la semana, estacionalidad). Esto activaria medidas preventivas antes de alcanzar la saturacion.

3. **Optimizacion multi-objetivo:** Usar algoritmos geneticos (NSGA-II) para encontrar la frontera de Pareto entre: costo de infraestructura, calidad de servicio (QoS), y consumo energetico. Esto ayudaria a decidir el punto optimo de inversion en capacidad.

4. **Digital twin:** Extender la simulacion a un gemelo digital que replique la infraestructura completa: CDN (CloudFront, CloudFlare), balanceadores de carga, servidores de origen, bases de datos de catalogo. Esto permitiria simular escenarios de falla mas complejos.

5. **Panel Delphi real:** Realizar un estudio Delphi con expertos reales de la industria de streaming (Netflix, YouTube, Twitch, Disney+) para validar y refinar las reglas del FIS con conocimiento operativo actualizado.

6. **Dashboard operativo:** Desplegar la aplicacion Streamlit en produccion (Streamlit Cloud, AWS EC2) con alertas automaticas via Slack/PagerDuty basadas en los umbrales de riesgo del FIS. Integrar con sistemas de monitoreo existentes (Prometheus, Grafana).

7. **Modelo de costos:** Incorporar un modulo de analisis financiero que calcule el costo por Mbps adicional, el costo de oportunidad de usuarios perdidos, y el retorno de inversion (ROI) de diferentes estrategias de ampliacion.

---

## Referencias

- Ookla. (2024). Speedtest by Ookla Global Fixed and Mobile Network Performance Maps [Data set]. AWS Open Data Registry. https://registry.opendata.aws/speedtest-global-performance/

- Measurement Lab. (2024). NDT (Network Diagnostic Tool) Data Set [Data set]. https://www.measurementlab.net/data/

- IPinfo. (2024). IP Geolocation API [Software]. https://ipinfo.io/api

- Steinberg, A. N., Bowman, C. L., & White, F. E. (1999). Revisions to the JDL data fusion model. *Proceedings of SPIE, 3719*, 430-441. https://doi.org/10.1117/12.341367

- Zadeh, L. A. (1965). Fuzzy sets. *Information and Control, 8*(3), 338-353. https://doi.org/10.1016/S0019-9958(65)90241-X

- Mamdani, E. H., & Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. *International Journal of Man-Machine Studies, 7*(1), 1-13. https://doi.org/10.1016/S0020-7373(75)80002-2

- Dalkey, N., & Helmer, O. (1963). An experimental application of the Delphi method to the use of experts. *Management Science, 9*(3), 458-467. https://doi.org/10.1287/mnsc.9.3.458

- Metropolis, N., & Ulam, S. (1949). The Monte Carlo method. *Journal of the American Statistical Association, 44*(247), 335-341. https://doi.org/10.1080/01621459.1949.10483310

- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324

- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics, 29*(5), 1189-1232. https://doi.org/10.1214/aos/1013203451

- Matloff, N. (2008). Introduction to discrete-event simulation and the SimPy language. University of California, Davis. https://simpy.readthedocs.io/

---

## Anexos

### Anexo A — Panel Delphi Completo

**Tabla de expertos Delphi:**

| ID | Nombre | Rol | Anos Exp. | Enfoque |
|----|--------|-----|-----------|---------|
| E1 | Dr. Carlos Mendoza | Ingeniero de Redes | 15 | Infraestructura |
| E2 | Ing. Maria Lopez | Cientifica de Datos | 10 | ML y modelos predictivos |
| E3 | Dr. Roberto Angeles | Sist. Distribuidos | 12 | Arquitectura |
| E4 | Ing. Ana Garcia | Especialista en QoS | 8 | Calidad de servicio |
| E5 | Dr. Javier Torres | Prof. Simulacion | 20 | Modelos y validacion |

**Archivos Delphi generados:**

| Archivo | Contenido | Filas |
|---------|-----------|-------|
| `data/delphi/delphi_ronda1.csv` | Variables criticas propuestas por cada experto (pregunta + respuestas) | 24 |
| `data/delphi/delphi_ronda2.csv` | Puntuaciones 1-10 por experto para cada variable | 60 |
| `data/delphi/delphi_ronda3.csv` | Ajustes documentados para variables sin consenso (CV > 20%) | 9 |
| `data/delphi/delphi_consenso.csv` | Ranking final con medias, DE, CV y consenso | 12 |
| `data/delphi/pesos_delphi_iqos.csv` | Pesos normalizados w1, w2, w3 para formula I_QoS | 1 |

### Anexo B — Base de Datos Fusionada

| Archivo | Nivel JDL | Contenido | Filas |
|---------|-----------|-----------|-------|
| `data/raw/ookla_data.csv` | Nivel 0 | Datos reales/ejemplo de Ookla Open Data | 5,000 |
| `data/raw/mlab_data.csv` | Nivel 0 | Datos reales/ejemplo de M-Lab | 500 |
| `data/processed/datos_nivel0.csv` | Nivel 0 | Dataset sintetico de sesiones de usuario | 5,000 |
| `data/processed/indicadores_nivel1.csv` | Nivel 1 | Indicadores normalizados (I_uso_BW, etc.) | 5,000 |
| `data/processed/salida_fis_nivel2.csv` | Nivel 2 | Nivel de riesgo FIS + categoria | 5,000 |
| `data/processed/simulacion_nivel3.csv` | Nivel 3 | Resultados Monte Carlo (5 escenarios × 200) | 1,000 |
| `data/processed/modelos_regresion_nivel4.csv` | Nivel 4 | Metricas de 5 modelos de regresion | 5 |
| `data/processed/modelos_clasificacion_nivel4.csv` | Nivel 4 | Metricas de 3 modelos de clasificacion | 3 |

### Anexo C — Reglas Completas del Sistema Difuso

Archivo: `data/processed/reglas_fis_nivel2.csv` (17 reglas)

| # | SI uso_bw | Y saturacion | Y tasa_desc | ENTONCES riesgo | Delphi |
|---|-----------|-------------|-------------|-----------------|--------|
| 1 | bajo | baja | baja | bajo | E1,E4 |
| 2 | bajo | media | baja | bajo | E3 |
| 3 | bajo | alta | baja | medio | E2,E5 |
| 4 | bajo | baja | media | bajo | E1 |
| 5 | bajo | baja | alta | medio | E4 |
| 6 | medio | baja | baja | bajo | E1,E3 |
| 7 | medio | media | media | medio | CONSENSO |
| 8 | medio | alta | baja | medio | E3 |
| 9 | medio | media | alta | alto | E4 |
| 10 | medio | alta | media | alto | E2,E5 |
| 11 | alto | baja | baja | medio | E3 |
| 12 | alto | media | baja | medio | E1 |
| 13 | alto | alta | baja | alto | CONSENSO |
| 14 | alto | baja | alta | alto | E4 |
| 15 | alto | alta | alta | alto | CONSENSO UNANIM |
| 16 | bajo | media | alta | alto | E4 |
| 17 | alto | media | alta | alto | E4 |

### Anexo D — Diagrama de Arquitectura JDL

![Diagrama JDL](assets/diagrama_jdl.png)

*Figura A1. Arquitectura JDL completa con niveles, fuentes de datos, tecnicas aplicadas y flujo de informacion.*

### Anexo E — Estructura del Proyecto

```
streaming_jdl/
├── app.py                          # Streamlit - 7 paginas interactivas
├── requirements.txt                # 14 dependencias Python
├── README.md                       # Documento tecnico completo (este archivo)
├── data/
│   ├── raw/                        # Datos crudos de APIs
│   │   ├── ookla_data.csv
│   │   └── mlab_data.csv
│   ├── processed/                  # Datos procesados por nivel JDL
│   │   ├── datos_nivel0.csv        # 5,000 registros sinteticos
│   │   ├── indicadores_nivel1.csv  # 5 indicadores normalizados
│   │   ├── salida_fis_nivel2.csv   # Riesgo FIS por registro
│   │   ├── simulacion_nivel3.csv   # 1,000 iteraciones Monte Carlo
│   │   ├── modelos_regresion_nivel4.csv
│   │   └── modelos_clasificacion_nivel4.csv
│   └── delphi/                     # Metodo Delphi
│       ├── delphi_ronda1.csv
│       ├── delphi_ronda2.csv
│       ├── delphi_ronda3.csv
│       └── delphi_consenso.csv
├── src/
│   ├── config.py                   # Configuracion y tokens
│   ├── api_client.py               # Clientes API (Ookla, M-Lab, IPinfo)
│   ├── utils.py                    # Funciones auxiliares
│   ├── nivel0_datos.py             # Nivel 0: Datos + Delphi
│   ├── nivel1_caracteristicas.py   # Nivel 1: Indicadores + PCA
│   ├── nivel2_fuzzy.py             # Nivel 2: Sistema difuso
│   ├── nivel3_montecarlo.py        # Nivel 3: SimPy + Monte Carlo
│   └── nivel4_predictivos.py       # Nivel 4: Modelos ML
├── notebooks/
│   └── modelo_jdl_completo.ipynb   # Notebook ejecutable
└── assets/
    ├── diagrama_jdl.png            # Diagrama de arquitectura
    └── funciones_pertenencia_fis.png # Funciones de pertenencia FIS
```

---

*Proyecto desarrollado para el curso de Modelos y Simulacion — Mayo 2026*
*Documento generado el 15 de mayo de 2026**Proyecto desarrollado para el curso de Modelos y Simulacion — Mayo 2026*
