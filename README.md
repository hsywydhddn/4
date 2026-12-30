# Simple-Text 第四章 Linux 单卡版
按 hsywydhddn/Simple-Text 的 51dea576bac8d45b9a06451b72774e4ed61f3013 对接。压缩包只含 chapter4，不覆盖第三章。以普通用户操作。以下均为 Bash。无需启动 API 服务。单卡需能加载模型和 KV 缓存，停止自己旧的推理服务或选空闲卡。集群用户先申请 GPU 计算节点。
## 安装
独立版自带 data/en。忽略下方老版本克隆和解压示例，按 START.md 安装。
```bash
conda create -n simple4 python=3.11 -y
conda activate simple4
nvidia-smi
# 下方示例适用于兼容 CUDA 12.4 的卡和驱动，其他组合按 pytorch.org/get-started/locally/ 选择
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
cp -n server.env.example server.env
nano server.env
bash run.sh check
python test_hook.py
bash run.sh prepare
bash run.sh smoke
```
已有配置可把第三章 local_config.env 中的四项路径复制到 server.env。VLLM_MODEL_PATH 必须是本地 HF 权重目录（含 tokenizer 和 chat template）或可访问的 HF 仓库 ID，不支持只给 vLLM 服务地址。STS_LOCAL_PATH 是 SentenceTransformer。READABERT_LOCAL_PATH 要求第三章同款六分类模型，标签0至5按 A1 到C2。BERTSCORE_LOCAL_PATH 仅在选算 BS_F1 时需要。离线服务器把 CONTROL_BASE 也改成本地 distilbert-base-uncased 目录。已有独立六分类控制器可将 CONTROL_LOCAL_PATH 指向它并跳过 train。禁止与 READABERT_LOCAL_PATH 共用模型。若网络允许可先用 Qwen/Qwen2.5-0.5B-Instruct 试跑，然后更换 RUN_ID 与权重。4bit 可选，先 python -m pip install bitsandbytes 再将 QUANT=1，需硬件兼容。调度器已设置 CUDA_VISIBLE_DEVICES 时请保留。所有数据和权重自备，遵循其许可。
## 开发集和主实验
```bash
# 仅没有控制器时执行；只使用 CEFR-SP train/dev，保存最优模型。目录必须尚不存在
bash run.sh train
# 真实模型快速自检，独立试跑目录
RUN_ID=quick bash run.sh unpaired README 10
RUN_ID=quick bash run.sh dev README 1
RUN_ID=quick bash run.sh report README dev
# 正式方向，以下命令保持相同 RUN_ID
source server.env
R=LLMGeneration/CH4/$RUN_ID
bash run.sh pairs README 250
python -c "import pandas as pd,sys;print(pd.read_csv(sys.argv[1]).keep.value_counts())" "$R/pairs.csv"
# 人工检查 CSV，保留正确的平行句，keep=1，否则填0。至少2对，建议100对以上，不够可提高250并重跑pairs。
bash run.sh fit README 100
cat "$R/layers.csv"
bash run.sh sweep README 2
bash run.sh report README sweep
cat "$R/sweep_readme_dev_report/method.csv"
# 观察 sweep.png，选择验证集双向可控且语义损失小的层。输入实际的零起始层号
read -rp 'layer: ' LAYER
export LAYER
bash run.sh dev README 5
bash run.sh report README dev
cat "$R/run_readme_dev_report/method.csv"
python analysis/diagnose.py "$R/run_readme_dev_report/cases.csv"
# 冻结参数后，将 LAYER 写入 server.env 的末行，例如 export LAYER=12，按实际选择填写
printf '\nexport LAYER=%s\n' "$LAYER" >> server.env
python -m pip freeze > "$R/environment.txt"
for c in README CEFR-SP; do
  bash run.sh test "$c" 0 || break
  bash run.sh report "$c" test || break
done
cat "$R/run_readme_test_report/method.csv"
cat "$R/run_cefr_test_report/method.csv"
```
长任务可改用下面命令。重新登录后先进入 chapter4，激活 simple4，执行 source server.env 和上面的 R=...。相同命令支持按已完成源句目标组合续跑。不要并发写同一配置。
```bash
nohup bash run.sh test README 0 > "$R/readme.log" 2>&1 &
tail -f "$R/readme.log"
# 完成后
bash run.sh report README test
```
## 评价、第三章比较
每个 report 输出 cases.csv、method.csv、target.csv、span.csv、图片。wide/方法名/en_few-shot_beginCEFR4.csv 等与第三章兼容。默认不计算BS_F1。需要时提供匹配 checkpoint 的官方 rescale baseline TSV，以免本地目录误选 baseline。下面仅适用于 roberta-large，其他模型换对应文件和层数；本项目按第三章使用第17层。
```bash
export BS_BASELINE=$(python -c 'import bert_score,pathlib;print(pathlib.Path(bert_score.__file__).parent/"rescale_baseline/en/roberta-large.tsv")')
test -f "$BS_BASELINE" && BERT=1 bash run.sh report README test
# 可选：要求IAPS原句和目标全集完全一致；路径替换为你保存的实际目录
bash run.sh import ../LLMGeneration/README/full_method "$R/iaps.csv"
EXTERNAL="$R/iaps.csv" BERT=1 bash run.sh report README test
# 可选：调用原仓库脚本复核，需其原有环境、模型与基线资源
D=$(realpath "$R/run_readme_test_report/wide")
(cd .. && PYTHONPATH=. python evaluation/evaluate_all.py --data_dir "$D/dynamic")
(cd .. && PYTHONPATH=. python evaluation/evaluate_by_span.py --baseline_dir "$D/prompt" --ours_dir "$D/dynamic")
```
重跑report会更新汇总表，不带 BERT=1 时 BS_F1 为空。原仓库跳过空输出，本版准确率将其计错，误差只统计非空项。请核对样本量。
## 实验约定
- 训练集剔除与开发或测试规范化重合的原句，保留原测试顺序。README测试296条中132条B2及以上，CEFR-SP 401条，分别396、1203个原句目标任务。dev/test/sweep 的数字是每个源等级前N条，0取全部。pairs/fit/unpaired 是总数上限，必须正数。方向由README训练抽取，跨库固定。TF-IDF 验证分数仅用于 smoke，正式入口使用神经分级器。
- fit 在block输出平均池化，使用简单减复杂、范数中位数缩放；按开发集A1/A2与B2及以上AUC分三段选层；负长度和随机向量为对照。sweep 仅对B1测试三层六个有符号强度及随机方向，每原句37次直接生成。选层须同时看语义和方向性。未验证是否有效。
- run 为贪心解码，最多96新词元。zero、copy、few（前两条保留样例）、sequential（逐级朴素基线，不能标作原论文 Step-by-step）、regen、prompt、static、dynamic、random、oneway、unguarded。初始未命中最多修正一次。动态幅度由期望等级偏差给出，方向冲突用硬标签方向和0.1最小偏差，幅度=min(CAP,K×偏差绝对值)，static固定为min(CAP,K)。oneway仅关闭反向向量，保留提示。向量加在指定层最后位置，含提示末位。接受条件为控制器绝对等级差减小且STS降幅不超过TOL，unguarded取消语义检查。raw保留修正前候选，y为接受或回退结果。独立ReadMe仅打分。seconds不是严格端到端时间。控制器未做概率校准，需核验开发集表现。请用独立语义指标和人工案例复核，勿以开发集调参成绩代替测试。
- 新模型、新方向请换 RUN_ID。调 K/CAP/TOL 或不同层时，可复制原目录中的 config.json、directions.npz、layers.csv、pairs.csv 至新RUN_ID，保留相同数据和其他设置，不复制旧输出。模型路径内的文件若变动也需换 RUN_ID。严禁使用测试集选层。
