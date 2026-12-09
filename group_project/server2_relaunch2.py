# -*- coding: utf-8 -*-
"""transformers 4.46.3 下重启训练, 观察 epoch1 训练+评估(此前崩溃点)。"""
import time

import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"
PY = "/root/miniconda3/bin/python"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=1200):
    print(f"\n===== {title} =====", flush=True)
    _si, so, se = c.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", "replace").strip()
    err = se.read().decode("utf-8", "replace").strip()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-400:])
    return out


try:
    run("清理旧进程", "pkill -f 01_train_cv; sleep 2; ps aux | grep 01_train_cv | grep -v grep | wc -l")
    run("启动训练",
        "cd /root/mds5020_sub2_bert && rm -f cv_run.log && "
        f"nohup {PY} 01_train_cv.py --model ./pretrained/rbt3 > cv_run.log 2>&1 & echo 'pid' $!")

    print("\n每 2 分钟轮询一次, 最多 10 分钟, 等 epoch1 完成并出现 val_weighted_f1...", flush=True)
    for i in range(5):
        time.sleep(120)
        out = run(f"轮询 {i+1}", "grep -E 'Fold|epoch [0-9]+:|Error|Traceback' /root/mds5020_sub2_bert/cv_run.log | tail -5; "
                                "ps aux | grep 01_train_cv | grep -v grep | wc -l")
        if "val_weighted_f1" in out or "Traceback" in out:
            break

    run("日志尾部", "tail -12 /root/mds5020_sub2_bert/cv_run.log")
    run("GPU 状态", "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
finally:
    c.close()
    print("\nSSH 已断开")
