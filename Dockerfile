FROM python:3.12-slim
WORKDIR /app
# The CPU build of PyTorch is much smaller than the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && mkdir /models && chown app /models
USER app
# Mount a volume here to keep the model between runs.
ENV HF_HOME=/models
EXPOSE 7860
CMD ["python", "app.py", "--host", "0.0.0.0"]
