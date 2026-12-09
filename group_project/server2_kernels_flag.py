# -*- coding: utf-8 -*-
"""查 transformers 侧 kernels 加载的调用点和开关。"""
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
    run("kernels-community 在 transformers 里的引用点",
        "grep -rn 'kernels-community' /root/miniconda3/lib/python3.12/site-packages/transformers/ 2>/dev/null | head -5")
    run("transformers kernels 开关(环境变量)",
        "grep -rn 'TRANSFORMERS_.*KERNEL\\|KERNEL.*TRANSFORMERS\\|HF_KERNELS' /root/miniconda3/lib/python3.12/site-packages/transformers/ 2>/dev/null | grep -i env | head -8")
    run("is_kernels_available 的使用",
        "grep -rln 'is_kernels_available' /root/miniconda3/lib/python3.12/site-packages/transformers/modeling_utils.py /root/miniconda3/lib/python3.12/site-packages/transformers/utils/*.py 2>/dev/null")
    run("镜像是否代理组织 API",
        "curl -s --max-time 10 'https://hf-mirror.com/api/organizations/kernels-community/overview' | head -c 200; echo")
finally:
    c.close()
    print("\nSSH 已断开")
