# -*- coding: utf-8 -*-
"""跑 02 全量训练导出 + 03 推理测试。"""
import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"
PY = "/root/miniconda3/bin/python"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=1800):
    print(f"\n===== {title} =====", flush=True)
    _si, so, se = c.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", "replace").strip()
    err = se.read().decode("utf-8", "replace").strip()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-500:])
    return out


try:
    out = run("02 全量训练并导出最终模型(约 5-10 分钟)",
              "cd /root/mds5020_sub2_bert && "
              f"{PY} 02_train_final.py --model ./pretrained/rbt3 2>&1 | grep -vE 'Warning|it/s|LOAD REPORT|^Key|^---|UNEXPECTED|MISSING|^Notes|^-' | tail -15")
    if "最终模型已导出" not in out:
        print("!! 02 未成功完成, 停止")
        raise SystemExit(1)

    out = run("03 推理测试(CPU, 模拟 Docker 环境)",
              "cd /root/mds5020_sub2_bert && "
              f"{PY} 03_inference_test.py 2>&1 | tail -25")
    run("导出产物清单", "ls -la /root/mds5020_sub2_bert/artifacts/topic_model/ | head -12")
finally:
    c.close()
    print("\nSSH 已断开")
