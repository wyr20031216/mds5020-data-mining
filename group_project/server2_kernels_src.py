# -*- coding: utf-8 -*-
"""读 kernels 库源码, 找到信任检查的开关(环境变量/allowlist)。"""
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
    return out


try:
    run("hf_hub.py 的信任检查逻辑(100-160行)",
        "sed -n '100,160p' /root/miniconda3/lib/python3.12/site-packages/kernels/_internals/hf_hub.py")
    run("resolver.py 280-320行",
        "sed -n '280,320p' /root/miniconda3/lib/python3.12/site-packages/kernels/_internals/resolver.py")
    run("全库搜环境变量",
        "grep -rn 'environ' /root/miniconda3/lib/python3.12/site-packages/kernels/_internals/*.py | grep -iv 'http\\|proxy' | head -15")
    run("transformers 里 kernels 的开关",
        "grep -rn 'USE_KERNELS\\|use_kernels\\|NO_KERNELS\\|kernels_enabled' /root/miniconda3/lib/python3.12/site-packages/transformers/utils/*.py 2>/dev/null | head -10")
finally:
    c.close()
    print("\nSSH 已断开")
