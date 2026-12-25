FROM python:3.12-slim

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e .

ENV IRIS_HOME=/data/iris
VOLUME ["/data/iris", "/workspace"]
WORKDIR /workspace

ENTRYPOINT ["iris"]
CMD ["chat", "--no-tui"]
