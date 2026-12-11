FROM python:3.10-slim

# ---- System dependencies ------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        poppler-utils \
        wget \
    && rm -rf /var/lib/apt/lists/*

# ---- Working directory --------------------------------------------------
WORKDIR /app

# ---- Python dependencies ------------------------------------------------
COPY smart_ocr/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---- Copy project source ------------------------------------------------
COPY smart_ocr/ ./smart_ocr/

# ---- Create runtime directories -----------------------------------------
RUN mkdir -p smart_ocr/outputs smart_ocr/models smart_ocr/samples

# ---- Expose Streamlit port ----------------------------------------------
EXPOSE 8501

# ---- Health check -------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD wget -qO- http://localhost:8501/_stcore/health || exit 1

# ---- Entry point --------------------------------------------------------
ENV TESSERACT_CMD=tesseract

CMD ["streamlit", "run", "smart_ocr/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
