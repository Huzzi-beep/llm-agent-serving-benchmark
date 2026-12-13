# CPU image serving the API with the rules backend. For the LLM backend, build from a CUDA base image,
# install torch/transformers/accelerate/bitsandbytes, and run with AGENT_BACKEND=hf on a GPU host.
FROM python:3.11-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY support_agent ./support_agent
COPY app ./app

ENV AGENT_BACKEND=rules
EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
