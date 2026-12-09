FROM python:3.12-slim

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY deploy/app.py /app/app.py
COPY artifacts/topic_model /app/topic_model

ENV TOPIC_MODEL_DIR=/app/topic_model \
    TOPIC_THREADS=2
EXPOSE 5020

# 模型在 uvicorn 启动阶段加载(课程 Notes: 懒加载会计入预测时间)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5020"]
