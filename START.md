# 独立版部署
数据来自 hsywydhddn/Simple-Text 的 51dea576bac8d45b9a06451b72774e4ed61f3013，data/en 是六份原始英语 CSV。请遵守 ReadMe++ 与 CEFR-SP 使用条款。推荐私有仓库，不要公开模型或凭证。模型权重未包含。
## 在服务器解压一次（如果已从新仓库克隆，跳过）
    cd /data/simple/simple_language
    unzip -n ~/Chapter4_Standalone.zip
    cd chapter4
## 首次发布到已创建的空私有仓库（替换账号或仓库名）
    git init -b main
    git add .
    git status --short
    git commit -m "Chapter 4 CEFR steering experiments"
    git remote add origin git@github.com:hsywydhddn/Simple-Text-Ch4.git
    git push -u origin main
同一路径已有项目时无需再次 clone。第三章父仓库用 .git/info/exclude 忽略 /chapter4/，勿把内层仓库当普通目录提交。
## 新环境
    conda create -n simple4 python=3.11 -y
    conda activate simple4
    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r requirements.txt
    python -m pip check
如选4bit另装 bitsandbytes==0.45.5。上述组合为直接依赖建议版本，不是全量测试锁文件。若驱动或架构不支持该Torch，按官方选相容版本并同步修改requirements。也可克隆第三章环境后先试 check 和 test_hook，不要在第三章环境原地升级。
## 单卡操作
    cp -n server.env.example server.env
    nano server.env
    bash run.sh check
    python test_hook.py
    bash run.sh prepare
    bash run.sh smoke
    bash run.sh train
    RUN_ID=quick bash run.sh unpaired README 10
    RUN_ID=quick bash run.sh dev README 1
    RUN_ID=quick bash run.sh report README dev
已有独立六分类器时配置 CONTROL_LOCAL_PATH 并跳过 train。正式步骤参见 README.md。独立版结果全部在当前目录 LLMGeneration/CH4/ 下。原项目评估命令仅在父目录为第三章时可用。选好层并保存到server.env后使用：
    nohup bash batch.sh > batch.log 2>&1 &
    tail -f batch.log
脚本不关机，云实例使用后要检查停止和磁盘计费。不要同时启动多个写同一路径的任务。
