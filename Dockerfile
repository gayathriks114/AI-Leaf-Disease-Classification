FROM python:3.10-slim

WORKDIR /app

# Install lightweight CPU-only PyTorch first to keep image small and fast on free cloud tiers
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir numpy pillow scikit-learn scipy tornado matplotlib edge-tts

COPY . .

ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["python", "run.py"]
