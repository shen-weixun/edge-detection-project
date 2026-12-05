
FROM python:3.11-slim

# Install OpenCV system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 libxext6 libsm6 libxrender1 && rm -rf /var/lib/apt/lists/*

# Configure Python environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    EDGE_CLOUD_NODE_PROFILE=/app/profiles/edge.json \
    EDGE_CLOUD_NODE_DATA=/data

# Configure working directory
WORKDIR /app

# Copy project files
COPY node_server/requirements.txt ./requirements.txt
COPY src ./src
COPY node_server ./node_server

# Install Python packages
RUN python -m pip install --no-cache-dir -r requirements.txt

# Verify Linux library availability
RUN ldconfig -p | grep libxcb.so.1

# Verify OpenCV before completing the image
RUN python -c "import cv2; print('OpenCV OK:', cv2.__version__)"

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# Start API server
CMD ["uvicorn", "edgecloud.node_server:app", "--host", "0.0.0.0", "--port", "8000"]
