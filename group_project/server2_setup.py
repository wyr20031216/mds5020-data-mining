# -*- coding: utf-8 -*-
"""新服务器: 环境补齐 + 模型下载 + 启动训练。"""
import time

import paramiko

HOST, PORT, USER, PWD = "connect.bjb3.seetacloud.com", 23750, "root", "VEdk@EV=JCw.jw_7W:j,c,z97,a:/:0d"
PY = "/root/miniconda3/bin/python"
MIRROR = "https://hf-mirror.com/hfl/rbt3/resolve/main"
MODEL_DIR = "/root/mds5020_sub2_bert/pretrained/rbt3"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)


def run(title, cmd, timeout=600):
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


try:
    # 1. 已上传代码包的状态
    run("项目目录", "ls /root/mds5020_sub2_bert/")
    run("common.py 是否已含镜像补丁", f"grep -c HF_ENDPOINT /root/mds5020_sub2_bert/common.py || echo 0")
    run("pretrained 现状", f"ls {MODEL_DIR} 2>/dev/null || echo '不存在'")

    # 2. Python 依赖
    code, out = run("torch 检查", f"{PY} -c \"import torch; print('TORCH_OK', torch.__version__, torch.cuda.is_available())\"")
    if "TORCH_OK" not in out:
        run("安装 torch(约 2-3GB, 几分钟)", f"{PY} -m pip install torch --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3", timeout=1800)
        run("torch 复查", f"{PY} -c \"import torch; print('TORCH_OK', torch.__version__, torch.cuda.is_available())\"")
    code, out = run("其他依赖检查", f"{PY} -c \"import transformers, sklearn, pandas, openpyxl; print('DEPS_OK', transformers.__version__)\"")
    if "DEPS_OK" not in out:
        run("安装缺失依赖", f"{PY} -m pip install transformers scikit-learn pandas openpyxl 2>&1 | tail -3", timeout=1200)
        run("依赖复查", f"{PY} -c \"import transformers, sklearn, pandas, openpyxl; print('DEPS_OK', transformers.__version__)\"")

    # 3. 模型文件(hf-mirror 直连下载, 只取需要的 5 个文件)
    code, out = run("模型文件核对", f"ls {MODEL_DIR}/config.json {MODEL_DIR}/pytorch_model.bin {MODEL_DIR}/vocab.txt {MODEL_DIR}/tokenizer_config.json {MODEL_DIR}/tokenizer.json 2>/dev/null | wc -l")
    if out.strip() != "5":
        run("下载 rbt3(镜像直连)",
            f"mkdir -p {MODEL_DIR} && cd {MODEL_DIR} && "
            f"for f in config.json vocab.txt tokenizer_config.json tokenizer.json pytorch_model.bin; do "
            f"[ -s $f ] || wget -q --show-progress -O $f {MIRROR}/$f; done; ls -la {MODEL_DIR}",
            timeout=1800)

    # 4. 离线加载验证
    code, out = run("模型离线加载测试",
                    f"cd /root/mds5020_sub2_bert && {PY} -c \"import os; os.environ['HF_HUB_OFFLINE']='1'; import common; "
                    f"from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification; "
                    f"c = AutoConfig.from_pretrained('./pretrained/rbt3'); "
                    f"t = AutoTokenizer.from_pretrained('./pretrained/rbt3'); "
                    f"print('LOCAL_MODEL_OK', c.model_type, t.vocab_size)\"")
    if "LOCAL_MODEL_OK" not in out:
        print("!! 模型加载失败, 停止, 不启动训练")
        raise SystemExit(1)

    # 5. 启动训练
    run("启动 5 折 CV(nohup 后台)",
        "cd /root/mds5020_sub2_bert && rm -f cv_run.log && "
        f"nohup {PY} 01_train_cv.py --model ./pretrained/rbt3 > cv_run.log 2>&1 & echo 'started pid' $!")
    print("\n等待 100 秒确认训练稳定运行...", flush=True)
    time.sleep(100)
    run("训练日志(前 30 行)", "head -30 /root/mds5020_sub2_bert/cv_run.log")
    run("GPU 占用", "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
finally:
    c.close()
    print("\nSSH 已断开; 训练在服务器后台继续, 断连不影响")
