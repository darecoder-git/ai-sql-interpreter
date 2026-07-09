import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import os

st.set_page_config(
    page_title="Intelligent SQL Interpreter",
    layout="wide"
)

st.title("Intelligent SQL Interpreter")

st.markdown(
    "Ask business questions in natural language"
)

# Backend API configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

question = st.text_input(
    "Ask a question",
    placeholder="What were the top selling categories in 2025?"
)

if question:
    try:
        with st.spinner("Processing your question..."):
            response = requests.post(
                f"{BACKEND_URL}/query",
                json={"question": question},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()

        # Check for errors
        if data.get("error"):
            st.error(f"Query failed: {data['error']}")
            if data.get("repair_attempts", 0) > 0:
                st.info(f"Attempted SQL repair {data['repair_attempts']} time(s)")
        else:
            # Display generated SQL
            st.subheader("Generated SQL")
            st.code(data["generated_sql"], language="sql")
            
            # Convert results to DataFrame for better display
            if data["results"]:
                df = pd.DataFrame(data["results"])
                
                st.subheader("Results")
                st.dataframe(df)
                
                # Display chart if available
                if data.get("chart"):
                    st.subheader("Visualization")
                    chart_data = data["chart"]
                    fig = go.Figure(chart_data)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Download button
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="results.csv",
                    mime="text/csv"
                )
                
                # Display metadata
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Rows", len(data["results"]))
                with col2:
                    st.metric("Execution Time", f"{data['execution_time']:.2f}s")
                
                # Display repair info if applicable
                if data.get("repair_attempts", 0) > 0:
                    st.info(f"✓ SQL was automatically repaired {data['repair_attempts']} time(s)")
            else:
                st.info("Query executed successfully but returned no results.")
                st.caption(f"Execution time: {data['execution_time']:.2f}s")

    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to backend at {BACKEND_URL}. Make sure the backend API is running.")
    except requests.exceptions.HTTPError as e:
        error_detail = "Unknown error"
        try:
            error_detail = e.response.json().get("detail", str(e))
        except:
            error_detail = str(e)
        st.error(f"Backend error: {error_detail}")
    except Exception as e:
        st.error(f"Error: {str(e)}")
