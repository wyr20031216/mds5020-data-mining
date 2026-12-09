# -*- coding: utf-8 -*-
"""把服务器 artifacts 全部拉回本地。"""
import time
from pathlib import Path

import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"
LOCAL = Path(r"C:\Users\Ran_2003\.zcode\workspace\draft-43c957e2-76d1-4c1f-b4c0-2103051fbd46\group_project\mds5020_sub2_bert\artifacts")
REMOTE = "/root/mds5020_sub2_bert/artifacts"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)

try:
    sftp = c.open_sftp()
    files = sftp.listdir(REMOTE) + [f"topic_model/{x}" for x in sftp.listdir(f"{REMOTE}/topic_model")]
    LOCAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for rel in sorted(files):
        if not rel.endswith((".json", ".txt", ".csv", ".safetensors")) and "." not in Path(rel).name:
            continue
        dst = LOCAL / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        sftp.get(f"{REMOTE}/{rel}", str(dst))
        print(f"已下载 {rel} ({dst.stat().st_size/1e6:.1f} MB)")
    print(f"\n共 {len(files)} 项, 耗时 {time.time()-t0:.0f}s -> {LOCAL}")
    sftp.close()
finally:
    c.close()
    print("SSH 已断开")
