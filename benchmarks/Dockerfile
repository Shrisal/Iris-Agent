FROM python:3.12-slim

RUN useradd -m -u 1000 sandbox
WORKDIR /workspace

USER sandbox
ENV HOME=/workspace/.sandbox_tmp \
    TMPDIR=/workspace/.sandbox_tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

CMD ["python", "--version"]
