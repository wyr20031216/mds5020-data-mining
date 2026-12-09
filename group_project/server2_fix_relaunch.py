# -*- coding: utf-8 -*-
"""transformers 降级到 4.46.3(移除 kernels 集成) -> GPU 前向验证 -> 重启训练。"""
import time

import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"
PY = "/root/miniconda3/bin/python"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=900):
    print(f"\n===== {title} =====", flush=True)
    _si, so, se = c.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", "replace").strip()
    err = se.read().decode("utf-8", "replace").strip()
    code = so.channel.recv_exit_status()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-600:])
    return code, out


FORWARD_TEST = (
    "cd /root/mds5020_sub2_bert && "
    f"{PY} -c \"import os; os.environ['HF_HUB_OFFLINE']='1'; "
    "import torch; "
    "from transformers import AutoModelForSequenceClassification, AutoTokenizer; "
    "tok = AutoTokenizer.from_pretrained('./pretrained/rbt3'); "
    "m = AutoModelForSequenceClassification.from_pretrained('./pretrained/rbt3', num_labels=18).cuda().eval(); "
    "enc = tok(['元力股份:2022年年度报告'], return_tensors='pt', padding=True, truncation=True, max_length=96); "
    "enc = {k: v.cuda() for k, v in enc.items()}; "
    "out = m(**enc); "
    "print('FORWARD_OK', tuple(out.logits.shape), 'cuda', next(m.parameters()).is_cuda)\" 2>&1 | grep -v Warning | tail -3"
)

try:
    # 1. 清掉可能残留的旧进程
    run("清理残留进程", "pkill -f 01_train_cv; sleep 1; ps aux | grep 01_train_cv | grep -v grep | wc -l")

    # 2. 降级 transformers
    code, out = run("降级 transformers 到 4.46.3", f"{PY} -m pip install 'transformers==4.46.3' 2>&1 | tail -4", timeout=1200)
    run("版本确认", f"{PY} -c \"import transformers; print('transformers', transformers.__version__)\"")

    # 3. GPU 前向验证(含 eval 路径, 上次崩溃点)
    code, out = run("GPU 前向验证", FORWARD_TEST)
    if "FORWARD_OK" not in out:
        print("!! 前向验证失败, 不启动训练")
        raise SystemExit(1)

    # 4. 重启训练
    run("重启 5 折 CV",
        "cd /root/mds5020_sub2_bert && rm -f cv_run.log && "
        f"nohup {PY} 01_train_cv.py --model ./pretrained/rbt3 > cv_run.log 2>&1 & echo 'started pid' $!")

    # 5. 等 5 分钟看是否安全度过 epoch1 评估(上次崩溃点)
    print("\n等待 5 分钟观察是否通过 epoch1 评估(上次崩溃点)...", flush=True)
    time.sleep(300)
    run("训练进度", "grep -E 'Fold|epoch [0-9]+:' /root/mds5020_sub2_bert/cv_run.log | tail -8")
    run("进程与GPU", "ps aux | grep 01_train_cv | grep -v grep | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
finally:
    c.close()
    print("\nSSH 已断开; 训练后台运行中")
