FROM python:3.11-slim
WORKDIR /app
COPY requirements-ui-streamlit.txt .
RUN pip install --no-cache-dir -r requirements-ui-streamlit.txt
COPY streamlit_app.py .
ENV API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit","run","streamlit_app.py","--server.address=0.0.0.0","--server.port=8501"]
