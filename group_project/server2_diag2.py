# -*- coding: utf-8 -*-
"""诊断第二次崩溃 + 换 pip 源降级 transformers + 重新启动。"""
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
    code = so.channel.recv_exit_status()
    if out:
        print(out)
    if err:
        print("[stderr]", err[-500:])
    return code, out


try:
    # 1. 这次崩溃的原因
    run("崩溃日志(最后 30 行)", "tail -30 /root/mds5020_sub2_bert/cv_run.log")

    # 2. 换清华源降级
    code, out = run("降级 transformers(清华源)",
                    f"{PY} -m pip install 'transformers==4.46.3' -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -4")
    if "Successfully installed" not in out:
        code, out = run("降级 transformers(官方源+学术加速)",
                        "source /etc/network_turbo && "
                        f"{PY} -m pip install 'transformers==4.46.3' -i https://pypi.org/simple 2>&1 | tail -4")
    run("版本确认", f"{PY} -c \"import transformers; print('transformers', transformers.__version__)\"")
finally:
    c.close()
    print("\nSSH 已断开")
