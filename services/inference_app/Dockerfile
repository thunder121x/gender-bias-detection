FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 HF_HOME=/home/app/.cache/huggingface
RUN useradd --create-home app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY static static
COPY templates templates
USER app
EXPOSE 6000
HEALTHCHECK --start-period=180s --interval=15s --timeout=5s \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:6000/api/health', timeout=4)"
CMD ["gunicorn", "--bind", "0.0.0.0:6000", "--workers", "1", "--threads", "2", "--timeout", "180", "app:create_app()"]
