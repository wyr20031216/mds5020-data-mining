# -*- coding: utf-8 -*-
"""本地响应时间实测: 逐条 POST /predict_topic(与课程评测方式一致)。
自动拉起 uvicorn -> 等就绪 -> 逐条请求计时 -> 输出统计 -> 关闭。
"""
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
N_WARMUP, N_TEST = 3, 200
URL = "http://127.0.0.1:5020"


def main():
    sys.path.insert(0, str(ROOT))
    from common import load_dataset
    texts, _ = load_dataset()
    import numpy as np
    idx = np.random.RandomState(42).choice(len(texts), N_WARMUP + N_TEST, replace=False)
    samples = [texts[i] for i in idx]

    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "5020"],
        cwd=str(Path(__file__).resolve().parent))
    try:
        for _ in range(60):
            time.sleep(1)
            try:
                if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
        else:
            raise RuntimeError("服务 60s 内未就绪")

        s = requests.Session()
        # 预热请求单独计时(评测容器虽排除启动, 但首个请求的惰性初始化会计入总时长)
        first_ms = []
        for t in samples[:N_WARMUP]:
            t0 = time.perf_counter()
            r = s.post(f"{URL}/predict_topic", json={"news_text": t}, timeout=30)
            first_ms.append((time.perf_counter() - t0) * 1000)
            assert "topic" in r.json()

        lat = []
        for t in samples[N_WARMUP:]:
            t0 = time.perf_counter()
            r = s.post(f"{URL}/predict_topic", json={"news_text": t}, timeout=30)
            lat.append((time.perf_counter() - t0) * 1000)
            assert "topic" in r.json()

        import numpy as np
        a = np.array(lat)
        print(f"响应示例: {r.json()}")
        print(f"前 {N_WARMUP} 个请求(含惰性初始化): {[round(x,1) for x in first_ms]} ms")
        print(f"稳态 {N_TEST} 条: 均值 {a.mean():.1f} ms | p50 {np.percentile(a,50):.1f} | "
              f"p95 {np.percentile(a,95):.1f} | max {a.max():.1f} ms")
        print(f"折算 holdout 规模: 5000 条约 {a.mean()*5000/1000/60:.1f} 分钟, 10000 条约 {a.mean()*10000/1000/60:.1f} 分钟")
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        print("服务已关闭")


if __name__ == "__main__":
    main()
