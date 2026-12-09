
import streamlit as st
import tensorflow as tf
import numpy as np
import json

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💬",
    layout="centered"
)

st.title("💬 HelpDesk AI")

st.subheader("Enrutador Inteligente de Tickets")

st.write(
    "Analiza solicitudes de clientes mediante "
    "inteligencia artificial y recomienda una ruta "
    "de atención."
)


@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model("modelo_tickets.keras")


@st.cache_data
def cargar_clases():
    with open("clases.json", "r") as archivo:
        return json.load(archivo)


modelo = cargar_modelo()
clases = cargar_clases()


def obtener_departamento(intencion):

    if "card" in intencion:
        return "Tarjetas"

    elif any(p in intencion for p in
             ["cash", "atm", "withdrawal"]):
        return "Cuentas y efectivo"

    elif any(p in intencion for p in
             ["transfer", "beneficiary", "payment"]):
        return "Transferencias y pagos"

    elif any(p in intencion for p in
             ["cash", "cash"]):
        return "Operaciones bancarias"

    elif any(p in intencion for p in
             ["cash", "cash"]):
        return "Atención al cliente"

    else:
        return "Atención al cliente"


def obtener_prioridad(mensaje):

    texto = mensaje.lower()

    urgentes = [
        "stolen", "lost", "fraud", "scam",
        "unauthorized", "hacked", "compromised"
    ]

    altas = [
        "charged twice", "missing money",
        "wrong transaction", "blocked"
    ]

    if any(p in texto for p in urgentes):
        return "Urgente"

    elif any(p in texto for p in altas):
        return "Alta"

    else:
        return "Normal"


def generar_respuesta(departamento, prioridad):

    if prioridad == "Urgente":

        return (
            "Tu solicitud requiere atención prioritaria. "
            "Te recomendamos contactar inmediatamente "
            "con los canales oficiales de soporte para "
            "proteger tu cuenta y verificar la situación."
        )

    elif departamento == "Tarjetas":

        return (
            "Hemos recibido tu consulta relacionada "
            "con tarjetas. Nuestro equipo puede ayudarte "
            "a revisar el estado de tu tarjeta y resolver "
            "tu solicitud."
        )

    elif departamento == "Transferencias y pagos":

        return (
            "Hemos recibido tu consulta sobre pagos "
            "o transferencias. Te recomendamos verificar "
            "los datos de la operación y comunicarte "
            "con nuestro equipo de soporte."
        )

    elif departamento == "Cuentas y efectivo":

        return (
            "Hemos recibido tu consulta relacionada "
            "con tu cuenta o efectivo. Nuestro equipo "
            "puede ayudarte a revisar la operación."
        )

    else:

        return (
            "Gracias por comunicarte con nuestro servicio. "
            "Tu solicitud ha sido registrada y será "
            "atendida por el equipo correspondiente."
        )


st.divider()

st.header("Registrar nuevo ticket")

mensaje = st.text_area(
    "Describe tu consulta o problema:",
    placeholder="Example: I lost my bank card...",
    height=150
)

st.caption(
    "El modelo fue entrenado con mensajes en inglés. "
    "Para obtener mejores resultados, escribe el ticket en inglés."
)

if st.button("Analizar ticket", use_container_width=True):

    if mensaje.strip() == "":

        st.warning("Por favor, escribe un mensaje.")

    else:

        prediccion = modelo.predict(
            np.array([mensaje]),
            verbose=0
        )

        indice = np.argmax(prediccion[0])

        intencion = clases[indice]

        confianza = float(
            prediccion[0][indice] * 100
        )

        departamento = obtener_departamento(intencion)

        prioridad = obtener_prioridad(mensaje)

        respuesta = generar_respuesta(
            departamento,
            prioridad
        )

        st.divider()

        st.header("Resultado del análisis")

        st.success(f"Intención detectada: {intencion}")

        st.metric(
            "Confianza del modelo",
            f"{confianza:.2f}%"
        )

        st.write("### Enrutamiento del ticket")

        st.write("**Departamento:**", departamento)

        st.write("**Prioridad:**", prioridad)

        st.write("### Respuesta sugerida")

        st.info(respuesta)

        if confianza < 50:
            st.warning(
                "La confianza del modelo es baja. "
                "Se recomienda revisar manualmente "
                "la clasificación."
            )

        st.caption(
            "HelpDesk AI es una herramienta de apoyo. "
            "Las solicitudes urgentes deben ser "
            "verificadas por personal autorizado."
        )
