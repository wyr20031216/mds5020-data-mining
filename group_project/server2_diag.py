# -*- coding: utf-8 -*-
"""新 AutoDL 服务器环境诊断。"""
import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=120):
    print(f"\n===== {title} =====")
    _si, so, se = c.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", "replace").strip()
    err = se.read().decode("utf-8", "replace").strip()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-400:])


try:
    run("GPU", "nvidia-smi -L")
    run("Python", "which python python3; python -V 2>&1; python3 -V 2>&1; ls /root/miniconda3/bin/python 2>/dev/null && echo HAS_MINICONDA")
    run("torch", "python -c \"import torch; print(torch.__version__, '| cuda:', torch.cuda.is_available())\" 2>&1 | tail -1")
    run("transformers", "python -c \"import transformers; print(transformers.__version__)\" 2>&1 | tail -1")
    run("sklearn/pandas/openpyxl", "python -c \"import sklearn, pandas; print('sklearn', sklearn.__version__, '| pandas', pandas.__version__)\" 2>&1 | tail -1; python -c \"import openpyxl; print('openpyxl ok')\" 2>&1 | tail -1")
    run("hf-mirror 连通性", "curl -sI --max-time 15 https://hf-mirror.com/hfl/rbt3/resolve/main/config.json | head -3")
    run("home 目录", "ls /root/")
finally:
    c.close()
    print("\nSSH 已断开")
