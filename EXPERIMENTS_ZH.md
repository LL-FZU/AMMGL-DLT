# AMMGL-DLT 实验说明

请在仓库根目录执行命令。已有训练结果应另行保存，新版脚本会拒绝向非空的训练目录写入。旧的 best_params.json 不参与新实验。原始模型和调参脚本可在上游历史版本中查阅。

## 快速检查

使用仓库已有的特征和关联矩阵即可，无需重新下载数据。建议 Python 3.12。已安装支持显卡的 PyTorch 时可直接使用。

```bash
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python code/train_gcn.py --device cpu --epochs 2 --output_dir results/smoke
```

两轮短训练仅检查程序能否正常运行。论文结果必须使用预先确定的正式配置重新训练。

## 正式主实验

```bash
python code/train_gcn.py --seeds 42 123 2024 3407 2026 --output_dir results/main
```

每次重复均重新划分正样本和负样本。每折训练、验证、测试各有 612、204、204 条正样本，各配等量互不重复的未观测样本。未观测样本是代理负样本，不能解释为已证实不存在关联。每次重复中 1,020 个正样本和 1,020 个代理负样本在外层各测试一次。不同重复允许复用样本。

默认使用仓库原配置中的 128 维隐藏表示、2 层 GCN 和 4 个注意力头，统一 Dropout 为 0.1。Adam 学习率 0.0005，权重衰减 0.00001，批大小 64，最多 100 轮，连续 20 轮未改善则停止。参数是本次重评的起点，不能描述成独立数据上得到的最优值。请在看外层测试结果前确定并记录实验方案。若需要选择参数，应在每个外层折的训练部分内单独完成，不能用汇总的敏感性曲线选参后再报告同一批外层结果。

验证集 AUPR 最高的轮次用于保存权重。AUPR 按 sklearn 的 average_precision_score 计算。分类阈值只在验证集内按 F1 选择，范围 0.05 至 0.95，步长 0.01，并列取最小阈值。外层测试集只在模型和阈值确定后评估一次。

使用 --seed 42 可只跑一次，结果直接保存在指定目录。--seeds 使用 seed_数字 子目录。默认训练初始种子为划分种子加折号。可用 --init_seed 99 固定不同划分间的初始化种子基数。若仅检验初始化波动，请固定 --seed 并改变 --init_seed，使用不同输出目录。

可通过 --config 传入固定配置 JSON 文件。下例与默认主模型配置一致。隐藏维度与融合输出维度同时设置，总维度应能被注意力头数整除。全模型的 gcn_dropout 作用于融合、GCN 和解码器，gat_dropout 控制注意力。属性基线使用 magif_dropout。

```json
{
  "model": {"hidden_dim":128, "magif_out_dim":128, "gcn_num_layers":2,
            "gat_num_heads":4, "gcn_dropout":0.1, "gat_dropout":0.1, "magif_dropout":0.1},
  "training": {"epochs":100, "early_stopping_patience":20, "early_stopping_metric":"aupr",
               "learning_rate":0.0005, "batch_size":64}
}
```

## 图传播和目标边遮蔽

本分支基于 bf9a5fa 的固定划分协议。训练、消融和敏感性脚本均支持 --propagation。新实验默认使用 masked。若加载含 graph 节但缺少 propagation 字段的旧配置，脚本沿用 legacy。可用命令行参数显式覆盖。模型类型与传播方式分别保存在 config.json 中。

| 模式 | 用途 |
|---|---|
| legacy | 沿用 bf9a5fa 中的稠密 GIP、关闭 GCN 残差、沿用原注意力 |
| residual | 仅在 GCN 输出端加回 MAGIF 属性表示 |
| supported | 在 residual 基础上，使用有共同关联依据的归一化 GIP 图和逐节点逐头的稳定注意力 |
| masked | 在 supported 基础上，每次训练先遮掉当前批次的全部待预测配对，再重建两侧 GIP 和二部图 |

训练时复制该折训练正例矩阵，把当前批次所有配对置零。未标注配对原本即为零，无需读取标签来选择要移除的边。监督标签保持不变。验证和测试使用该折全部训练正例，不加入验证或测试边。每批重建图会增加计算量，批大小也影响可用的上下文边数。避免将全部训练样本放进同一个批次做正式实验。

对每侧二值关联谱，只有共享至少一个已知邻居的不同节点保留 GIP 相似度。每个节点添加权重为 1 的自环，使用对称归一化 D^(-1/2) A D^(-1/2)。无关联节点只传播自身特征。GCN 整个模块的输出加回 MAGIF 表示。GAT 依节点和注意力头分别计算 softmax，孤立节点不接收投影偏置产生的消息。仅 GCN、仅 GAT 对照采用同样的可用分支规则，属性模型不访问图。

~~~bash
python code/train_gcn.py --propagation legacy --seeds 42 123 2024 3407 2026 --output_dir results/legacy
python code/train_gcn.py --propagation residual --seeds 42 123 2024 3407 2026 --output_dir results/residual
python code/train_gcn.py --propagation supported --seeds 42 123 2024 3407 2026 --output_dir results/supported
python code/train_gcn.py --propagation masked --seeds 42 123 2024 3407 2026 --output_dir results/repaired
~~~

supported 与 masked 之间仅改变训练时的目标边遮蔽。supported 同时修改建图和注意力计算，无法单独归因到其中任意一项。复查已看过的测试划分属于探索性分析。重新划分同一数据集仍是内部验证。

## 关联频次对照和同药物排序

~~~bash
python code/degree_control.py results/repaired results/degrees
python code/paired_comparison.py results/repaired results/degrees --output_dir results/paired_degrees
python code/within_drug.py results/repaired results/within_full
python code/within_drug.py results/degrees results/within_degrees
~~~

频次对照为逻辑回归。两端分别使用 log(1 + 训练正关联数) 和是否为零两个特征。为每条训练样本计算特征时先扣除该配对本身。验证和测试使用全部训练正例计数。只在验证集上按 F1 选择分类阈值。

同药物分析在每个测试折内进行。all 限定药物相同，same_degree 进一步限定 lncRNA 训练正关联数相同，zero_degree 限定该数为零。每个分组必须同时包含已知正例和代理负例。对所有组内正负组合，正例得分较高计 1，持平计 0.5，较低计 0。每折按组合数量加权，最后对有可比组的折等权平均。near_ties 统计组内分数极差不超过 1e-6 的组数，与排序计算中严格相等的分数区别处理。不同组合会共享实体，不应把组合总数当成独立样本数。

## 输出与复核

| 文件 | 用途 |
|---|---|
| config.json | 当前配置、设备及运行版本信息 |
| fold0_splits.csv 等 | 每条样本的 RNA 和药物 ID、从 0 开始的索引、标签及分组。供不同方法共用 |
| fold0_history.csv 等 | 每轮训练损失及验证 AUROC、AUPR |
| convergence.pdf | 各折训练损失与验证 AUPR 曲线 |
| fold_metrics.csv | 逐折指标、划分校验值、最佳轮次、阈值、仅依据训练度数的排序对照和实体重叠统计 |
| all_test_predictions.csv | 测试集样本 ID、标签、分数、阈值与两侧训练度数 |
| all_folds.csv | 多次重复的全部逐折结果 |
| repeat_means.csv、repeat_summary.csv | 每次重复的五折均值及不同重复之间的均值和样本标准差。仅一次重复时不估计跨重复标准差 |

positive_seen_lnc0_drug1 表示当前折测试正样本中 lncRNA 没有训练正关联且药物有训练正关联的数量。该分组只反映正样本图覆盖情况。严格的实体留出还需排除被留出实体的所有训练样本。

## 单因素敏感性与消融实验

```bash
python code/sensitivity_analysis.py --seed 42 --output_dir results/sensitivity
python code/run_ablation.py --mode both --seeds 42 123 2024 3407 2026 --output_dir results/ablations
```

敏感性分析逐项改变隐藏维度（32、64、128、256、512）、GCN 层数（1 至 4）、GAT 头数（1、2、4、8、16）和 Dropout（0 至 0.5，步长 0.1）。每个种子复用相同的内部样本，重复配置共享同一次训练。validation_folds.csv 的 source 字段指向实际运行目录。sensitivity.csv 和同名 PDF、PNG 展示验证集分数，阴影为各折样本标准差。与早停共用验证集，这些曲线只能作描述性分析。

structure 包含直接拼接、属性基线、仅 GCN、仅 GAT、固定等权门控和完整模型。baseline_9grid 是属性基线上的九种输入组合，沿用原仓库的输入置零方式。两侧 MAGIF 按公式（3）拼接 [q1, q2, q1 ⊙ q2, |q1 − q2|]。默认每项为 128 维，融合 MLP 输入 512 维，输出 128 维。等权对照（uniform）冻结两侧门控层的权重和偏置为零，保留四项拼接、图传播和目标边遮蔽。其余结构对照使用相同划分。predict.py 加载历史两项权重时将新增列置零，保留原有打分逻辑。四项模型需从头训练。新版 GCN 的层数为实际传播次数，旧版的 1 层配置包含额外传播。旧结果与新版结果不能直接混用。

## 配对比较

```bash
python code/paired_comparison.py results/main results/ablations/structure/gcn_all --output_dir results/paired_gcn
```

示例比较完整模型与 GCN 消融模型。两个输入目录均须包含至少两个 seed_数字 子目录，每个子目录提供 fold_metrics.csv。脚本校验划分种子、折号和样本文件的 SHA-256，再按前者减后者报告差值。外部方法必须实际读取相同的划分，并对使用的原始划分文件计算校验值。仓库没有 LDA-based-GAT 等外部方法的训练实现。

使用 Nadeau–Bengio 修正的近似配对 t 检验，标准误为差值样本标准差乘以 sqrt(1/N + 1/(K-1))，其中 N 是所有外层折总数，K 是每次重复折数。比率使用外层测试集与开发集的大小之比。报告双侧未校正 P 值及 95% 区间。差值方差为零时检验留空。请预先确定主要比较和指标，多个确认性检验还需考虑多重比较校正。交叉验证与共享实体带来的依赖不能完全消除，不能将折数当作独立样本量。

参考文献为 Nadeau 与 Bengio 的 Inference for the Generalization Error（2003，DOI 10.1023/A:1024068626366）。

## 案例预测

```bash
python code/predict.py --model_dir results/main/seed_42 --output_dir results/prediction
```

案例脚本默认选验证 AUROC 最高折的完整模型，并在所有已知正关联上重建图。只用于候选排序。交叉验证的指标应来自 train_gcn.py。
