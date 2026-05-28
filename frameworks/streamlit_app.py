import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Enterprise Text2SQL", layout="wide")
st.title("🤖 Agen Text-to-SQL (Dynamic Visualization)")

question = st.text_input("Ajukan kueri analitik:")

if st.button("Analisis") and question:
    with st.spinner("Agen sedang menalar, mengeksekusi federated kueri, dan menyusun visualisasi..."):
        response = requests.post("http://127.0.0.1:8000/api/analyze", json={"question": question})
        result = response.json()
        
        raw_data = result.get("data", [])
        insight_config = result.get("insight_config", {})
        
        st.subheader("💡 Wawasan Analitik")
        st.info(insight_config.get("narrative", "Memproses data..."))
        
        if raw_data:
            df = pd.DataFrame(raw_data)
            
            # Membaca instruksi rendering dari Agen LLM
            c_type = insight_config.get("chart_type", "table")
            x_col = insight_config.get("x_column")
            y_col = insight_config.get("y_column")
            c_title = insight_config.get("chart_title", "Visualisasi Data")
            
            viz_col, data_col = st.columns([6, 4])
            
            with viz_col:
                st.subheader("📊 Visualisasi")
                try:
                    if c_type == "bar" and x_col and y_col:
                        fig = px.bar(df, x=x_col, y=y_col, title=c_title, color=x_col)
                        st.plotly_chart(fig, use_container_width=True)
                    elif c_type == "line" and x_col and y_col:
                        fig = px.line(df, x=x_col, y=y_col, title=c_title, markers=True)
                        st.plotly_chart(fig, use_container_width=True)
                    elif c_type == "pie" and x_col and y_col:
                        fig = px.pie(df, names=x_col, values=y_col, title=c_title)
                        st.plotly_chart(fig, use_container_width=True)
                    elif c_type == "scatter" and x_col and y_col:
                        fig = px.scatter(df, x=x_col, y=y_col, title=c_title, color=x_col)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Agen menyarankan format Tabel untuk data ini.")
                except Exception as e:
                    st.error(f"Gagal merender grafik ({c_type}). Pastikan kolom valid. Error: {e}")
                    
            with data_col:
                st.subheader("📋 Tabel Data Mentah")
                st.dataframe(df, use_container_width=True)
