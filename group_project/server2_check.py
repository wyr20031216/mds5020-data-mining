# -*- coding: utf-8 -*-
"""检查训练进程状态与完整日志。"""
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
        print("[stderr]", err[-300:])


try:
    run("进程是否存活", "ps aux | grep 01_train_cv | grep -v grep | awk '{print $2, $11, $12}' | head -3")
    run("日志最新 25 行", "tail -25 /root/mds5020_sub2_bert/cv_run.log")
    run("是否已有折级结果", "grep -E 'epoch [0-9]+:|Fold [0-9]' /root/mds5020_sub2_bert/cv_run.log | tail -10")
    run("GPU 利用率", "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
finally:
    c.close()
    print("\nSSH 已断开")
