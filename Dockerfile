FROM python:3.12-slim

RUN useradd --create-home --shell /bin/bash iris
WORKDIR /app
COPY --chown=iris:iris . /app
RUN pip install --no-cache-dir -e .

ENV IRIS_HOME=/home/iris/.iris
RUN mkdir -p /home/iris/.iris /workspace && chown -R iris:iris /home/iris/.iris /workspace

USER iris
VOLUME ["/home/iris/.iris", "/workspace"]
WORKDIR /workspace
EXPOSE 8788

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8788/api/status', timeout=3)"

ENTRYPOINT ["iris"]
CMD ["ui", "--host", "0.0.0.0", "--port", "8788"]
