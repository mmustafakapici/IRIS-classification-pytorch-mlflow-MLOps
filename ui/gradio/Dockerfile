FROM python:3.11-slim
WORKDIR /app
COPY requirements-ui-gradio.txt .
RUN pip install --no-cache-dir -r requirements-ui-gradio.txt
COPY gradio_app.py .
ENV API_URL=http://api:8000 PORT=7860
EXPOSE 7860
CMD ["python","gradio_app.py"]
