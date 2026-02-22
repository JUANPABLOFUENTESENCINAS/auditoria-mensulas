import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai

# 1. Configuración Estética de la Página
st.set_page_config(page_title="Corbel-Audit AI", layout="wide")

# Estilo para que parezca una herramienta de ingeniería profesional
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }
    </style>
    """, unsafe_allow_html=True)

# 2. Carga de Modelos
@st.cache_resource
def load_assets():
    model = joblib.load('modelo_corbel.pkl')
    sc_x = joblib.load('scaler_x.pkl')
    sc_y = joblib.load('scaler_y.pkl')
    return model, sc_x, sc_y

modelo, scaler_x, scaler_y = load_assets()

# 3. Interfaz de Usuario
st.title("🏗️ Agente de Auditoría Estructural: Ménsulas RC")
st.write("Prototipo de evaluación basado en Redes Neuronales e Inteligencia Artificial Narrativa.")

with st.sidebar:
    st.header("⚙️ Parámetros de Diseño")
    fc = st.slider("Resistencia Concreto ($f'c$ MPa)", 21, 35, 28)
    b = st.slider("Ancho de sección b (mm)", 200, 400, 300)
    d = st.slider("Peralte efectivo d (mm)", 300, 600, 500)
    a = st.slider("Brazo de palanca a (mm)", 100, 500, 250)
    rho = st.slider("Cuantía de acero ($\\rho$)", 0.0040, 0.0150, 0.0100, format="%.4f")
    
    st.markdown("---")
    api_key = st.text_input("Ingresa tu Gemini API Key", type="password")

# 4. Lógica de Predicción e Informe
if st.button("🚀 Iniciar Auditoría Completa"):
    if not api_key:
        st.error("Por favor, ingresa tu API Key para generar el reporte técnico.")
    else:
        # A. Cálculo Numérico
        input_data = pd.DataFrame([[fc, b, d, a, rho]], columns=['fc', 'b', 'd', 'a', 'rho'])
        X_scaled = scaler_x.transform(input_data)
        y_scaled = modelo.predict(X_scaled)
        pu_kn = scaler_y.inverse_transform(y_scaled.reshape(-1, 1))[0][0]
        
        # B. Presentación de Resultados en Columnas
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.metric("Capacidad de Carga Predicha ($P_u$)", f"{pu_kn:.2f} kN")
            st.info(f"Relación $a/d$: {a/d:.2f}")
            if a/d < 1.0:
                st.warning("⚠️ Elemento clasificado como Ménsula Corta.")
        
        with col2:
            st.subheader("📋 Informe Técnico del Agente IA")
            with st.spinner("Redactando diagnóstico experto..."):
                genai.configure(api_key=api_key)
                llm = genai.GenerativeModel('gemini-2.5-flash')
                
                prompt = f"""
                Actúa como un Ph.D. experto en ingeniería estructural en Bolivia. 
                Evalúa esta ménsula: f'c={fc}MPa, b={b}mm, d={d}mm, a={a}mm, rho={rho*100:.2f}%. 
                La IA predijo una capacidad de Pu={pu_kn:.2f}kN.
                1. Clasifica el elemento según la relación a/d.
                2. Comenta la coherencia del resultado numérico.
                3. Da una recomendación de seguridad basada en ACI 318.
                """
                
                try:
                    response = llm.generate_content(prompt)
                    st.markdown(response.text)
                except Exception as e:
                    st.error(f"Error de conexión con la IA: {e}")
