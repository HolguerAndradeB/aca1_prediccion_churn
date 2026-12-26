
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

# Configuración general
st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📊",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

ARCHIVOS_MODELOS = {
    "Regresión Logística": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Red Neuronal MLP": "neural_network.pkl"
}


@st.cache_resource
def cargar_modelos():
    return {
        nombre: joblib.load(BASE / "models" / archivo)
        for nombre, archivo in ARCHIVOS_MODELOS.items()
    }


@st.cache_data
def cargar_resultados():
    with open(
        BASE / "results" / "metadata.json",
        encoding="utf-8"
    ) as archivo:
        metadata = json.load(archivo)

    resultados = pd.read_csv(
        BASE / "results" / "resultados_prueba.csv"
    )

    return metadata, resultados


try:
    modelos = cargar_modelos()
    metadata, resultados = cargar_resultados()

except Exception as error:
    st.error(f"No fue posible cargar el proyecto: {error}")
    st.stop()


# Traducciones para la interfaz
traducciones = {
    "Yes": "Sí",
    "No": "No",
    "No Offer Recorded": "Sin oferta registrada",
    "No Internet": "Sin internet",
    "Fiber Optic": "Fibra óptica",
    "Cable": "Cable",
    "DSL": "DSL",
    "Month-to-Month": "Mes a mes",
    "One Year": "Un año",
    "Two Year": "Dos años",
    "Bank Withdrawal": "Débito bancario",
    "Credit Card": "Tarjeta de crédito",
    "Mailed Check": "Cheque",
    "Online Security": "Seguridad en línea",
    "Online Backup": "Copia de seguridad",
    "Device Protection Plan": "Protección de dispositivos",
    "Premium Tech Support": "Soporte técnico premium"
}


def traducir(valor):
    return traducciones.get(valor, valor)


def opcion(campo, titulo, preferida=None):

    opciones = metadata["categorias"][campo]

    indice = (
        opciones.index(preferida)
        if preferida in opciones else 0
    )

    return st.selectbox(
        titulo,
        opciones,
        index=indice,
        format_func=traducir,
        key=campo
    )


# Encabezado
st.title("📊 Churn Analytics")

st.markdown(
    "### Sistema inteligente de retención de clientes"
)

st.caption(
    "Proyecto integrador ACA 1 | "
    "Aprendizaje Automático y Redes Neuronales | CUN"
)

# Panel principal de indicadores
recomendado = metadata["modelo_seleccionado"]

fila = resultados.loc[
    resultados["Modelo"] == recomendado
].iloc[0]

k1, k2, k3, k4 = st.columns(4)

k1.metric("Clientes analizados", "7.043")
k2.metric("Tasa de abandono", "26,54 %")
k3.metric("Modelos entrenados", "3")
k4.metric("ROC-AUC Random Forest", f"{fila['ROC_AUC']:.2%}")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "Predicción de abandono",
    "Evaluación de modelos",
    "Metodología"
])


# ==========================================
# PREDICCIÓN DE ABANDONO
# ==========================================

with tab1:

    st.subheader("Simulador de riesgo de abandono")

    st.write(
        "Ingresa las características de un cliente "
        "para obtener una clasificación predictiva."
    )

    with st.form("formulario_cliente"):

        modelo_nombre = st.selectbox(
            "Modelo predictivo",
            list(modelos.keys()),
            index=list(modelos.keys()).index(recomendado)
        )

        st.markdown("#### Información del cliente")

        col1, col2, col3 = st.columns(3)

        with col1:

            edad = st.number_input(
                "Edad",
                min_value=19,
                max_value=80,
                value=40
            )

            dependientes = st.number_input(
                "Número de dependientes",
                min_value=0,
                max_value=9,
                value=0
            )

            referidos = st.number_input(
                "Número de referidos",
                min_value=0,
                max_value=11,
                value=0
            )

        with col2:

            antiguedad = st.slider(
                "Antigüedad en meses",
                1, 72, 12
            )

            cargo_mensual = st.number_input(
                "Facturación mensual (USD)",
                min_value=18.25,
                max_value=118.75,
                value=75.00,
                step=0.25
            )

            contrato = opcion(
                "Contract",
                "Tipo de contrato",
                "Month-to-Month"
            )

        with col3:

            internet = opcion(
                "Internet Type",
                "Tipo de internet",
                "Fiber Optic"
            )

            telefono = opcion(
                "Phone Service",
                "Servicio telefónico",
                "Yes"
            )

            pago = opcion(
                "Payment Method",
                "Método de pago"
            )

        st.markdown("#### Servicios y facturación")

        col4, col5 = st.columns(2)

        with col4:

            oferta = opcion(
                "Offer",
                "Oferta comercial",
                "No Offer Recorded"
            )

        with col5:

            facturacion = opcion(
                "Paperless Billing",
                "Facturación electrónica",
                "Yes"
            )

        servicios = st.multiselect(
            "Servicios adicionales contratados",
            [
                "Online Security",
                "Online Backup",
                "Device Protection Plan",
                "Premium Tech Support"
            ],
            format_func=traducir
        )

        ejecutar = st.form_submit_button(
            "Predecir riesgo de abandono",
            type="primary",
            width="stretch"
        )

    if ejecutar:

        if internet == "No Internet" and servicios:

            st.error(
                "Verifica los servicios adicionales: "
                "el cliente no tiene internet contratado."
            )

        else:

            datos_cliente = pd.DataFrame([{
                "Age": edad,
                "Number of Dependents": dependientes,
                "Number of Referrals": referidos,
                "Tenure in Months": antiguedad,
                "Monthly Charge": cargo_mensual,
                "Additional Services": len(servicios),
                "Offer": oferta,
                "Phone Service": telefono,
                "Internet Type": internet,
                "Premium Tech Support": (
                    "Yes"
                    if "Premium Tech Support" in servicios
                    else "No"
                ),
                "Contract": contrato,
                "Paperless Billing": facturacion,
                "Payment Method": pago
            }])

            datos_cliente = datos_cliente[
                metadata["variables_predictoras"]
            ]

            modelo = modelos[modelo_nombre]

            prediccion = int(
                modelo.predict(datos_cliente)[0]
            )

            indice_clase = list(modelo.classes_).index(1)

            puntuacion = float(
                modelo.predict_proba(datos_cliente)[0][
                    indice_clase
                ]
            )

            st.divider()
            st.subheader("Resultado de la predicción")

            r1, r2 = st.columns(2)

            r1.metric(
                "Puntuación de abandono",
                f"{puntuacion:.2%}"
            )

            r2.metric(
                "Modelo utilizado",
                modelo_nombre
            )

            st.progress(puntuacion)

            if prediccion == 1:

                st.warning(
                    "El cliente fue clasificado en la "
                    "categoría de abandono. Se recomienda "
                    "revisar el caso para una posible "
                    "acción de retención."
                )

            else:

                st.success(
                    "El cliente fue clasificado en la "
                    "categoría de permanencia."
                )

            st.caption(
                "La puntuación es una estimación no "
                "calibrada del modelo y no representa "
                "una certeza de abandono futuro."
            )

            st.markdown(
                "#### Comparación para el mismo cliente"
            )

            comparacion = []

            for nombre, estimador in modelos.items():

                clase = int(
                    estimador.predict(datos_cliente)[0]
                )

                indice = list(
                    estimador.classes_
                ).index(1)

                score = estimador.predict_proba(
                    datos_cliente
                )[0][indice]

                comparacion.append({
                    "Modelo": nombre,
                    "Clasificación": (
                        "Abandono" if clase == 1
                        else "Permanece"
                    ),
                    "Puntuación (%)": round(
                        float(score) * 100, 2
                    )
                })

            st.dataframe(
                pd.DataFrame(comparacion),
                hide_index=True,
                width="stretch"
            )


# ==========================================
# EVALUACIÓN DE MODELOS
# ==========================================

with tab2:

    st.subheader("Resultados sobre datos de prueba")

    tabla = resultados.copy()

    for columna in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC"
    ]:
        tabla[columna] = (
            tabla[columna] * 100
        ).round(2)

    st.caption(
        "Métricas expresadas en porcentajes. "
        "Conjunto independiente de 1.409 registros."
    )

    st.dataframe(
        tabla,
        hide_index=True,
        width="stretch"
    )

    st.bar_chart(
        tabla.set_index("Modelo")
    )

    st.markdown("#### Matrices de confusión")

    st.image(
        str(BASE / "images" / "06_comparacion_modelos.png")
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Curvas ROC")

        st.image(
            str(BASE / "images" / "08_curvas_roc.png")
        )

    with c2:

        st.markdown("#### Importancia de variables")

        st.image(
            str(BASE / "images" / "09_importancia_variables.png")
        )

    st.info(
        "Random Forest fue seleccionado por obtener "
        "el mayor F1-score en validación cruzada."
    )


# ==========================================
# METODOLOGÍA
# ==========================================

with tab3:

    st.subheader("Metodología del proyecto")

    st.markdown("""
    1. Integración de tres fuentes de datos IBM Telco.
    2. Análisis exploratorio de datos.
    3. Limpieza e ingeniería de características.
    4. Selección de 13 variables predictoras.
    5. Transformación a 28 características.
    6. División estratificada 80/20.
    7. Validación cruzada de cinco particiones.
    8. Optimización mediante GridSearchCV.
    9. Evaluación comparativa y despliegue.
    """)

    st.markdown("#### Algoritmos implementados")

    st.markdown("""
    - **Regresión Logística:** clasificación binaria.
    - **Random Forest:** ensamble de 200 árboles.
    - **Red Neuronal MLP:** capas ocultas de 64 y 32 neuronas.
    """)

    st.markdown("#### Arquitectura de datos")

    st.write(
        "7.043 registros → 13 variables predictoras → "
        "28 características transformadas → "
        "3 modelos de clasificación."
    )

    st.image(
        str(BASE / "images" / "05_entrenamiento_mlp.png")
    )

    st.warning(
        "Prototipo académico basado en datos de ejemplo. "
        "Antes de su uso empresarial requiere validación "
        "prospectiva, calibración y revisión de equidad."
    )

st.divider()

st.caption(
    "Churn Analytics | Proyecto ACA 1 | "
    "Corporación Unificada Nacional de Educación Superior"
)
