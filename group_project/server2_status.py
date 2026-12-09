# -*- coding: utf-8 -*-
"""重连检查训练状态。"""
import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=90):
    print(f"\n===== {title} =====")
    _si, so, se = c.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", "replace").strip()
    err = se.read().decode("utf-8", "replace").strip()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-300:])


try:
    run("训练进程", "ps aux | grep 01_train_cv | grep -v grep | awk '{print $2, $14, $15}'")
    run("日志(错误与进度)", "grep -E 'Fold|epoch|Error|ValueError' /root/mds5020_sub2_bert/cv_run.log | tail -8")
    run("日志尾部", "tail -6 /root/mds5020_sub2_bert/cv_run.log")
    run("GPU", "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
finally:
    c.close()
    print("\nSSH 已断开")
