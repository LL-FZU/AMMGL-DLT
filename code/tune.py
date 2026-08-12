"""Optuna-based hyperparameter optimization for AMMGL-DLT.

Each trial is evaluated using the fixed five-fold cross-validation protocol.
The optimization objective is the mean of AUROC and AUPR.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score

import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, os.path.dirname(__file__))

from config import get_default_config
from data.dataset import LncDrugDataset
from data.graph_builder import GraphBuilder
from models.full_model import FullModel
from utils import set_seed


_DATA_CACHE: dict = {}

FIXED_GIP_GAMMA = 1.0


def load_data_once(cfg) -> dict:
    global _DATA_CACHE
    if _DATA_CACHE:
        return _DATA_CACHE
    dataset = LncDrugDataset(
        lnc_kmer2vec_dir=cfg.data.lnc_kmer2vec_dir,
        lnc_pseknc_dir=cfg.data.lnc_pseknc_dir,
        drug_maccs_dir=cfg.data.drug_maccs_dir,
        drug_graph_dir=cfg.data.drug_graph_dir,
        association_matrix_path=cfg.data.association_matrix_path,
        verbose=False,
    )
    lnc_kmer2vec, lnc_pseknc = dataset.get_lnc_features()
    drug_maccs, drug_graph    = dataset.get_drug_features()
    assoc = dataset.get_association_matrix()
    _DATA_CACHE = dict(
        lnc_kmer2vec=lnc_kmer2vec, lnc_pseknc=lnc_pseknc,
        drug_maccs=drug_maccs,     drug_graph=drug_graph,
        assoc=assoc,
    )
    print(f"[Data] lncRNA={lnc_kmer2vec.shape[0]}, "
          f"drug={drug_maccs.shape[0]}, "
          f"associations={int(assoc.sum())}")
    return _DATA_CACHE


def run_fold(params: dict, fold_idx: int, data: dict,
             cfg, device, trial=None, return_metrics: bool = False) -> tuple:
    """
    Returns
    -------
    tuple or dict
        By default, returns (best_val_auc, best_val_aupr) for backward
        compatibility. If return_metrics=True, returns AUROC, AUPR, F1,
        Recall, and the fold objective.
    """
    set_seed(cfg.training.seed + fold_idx)

    # 构图（GIP gamma 固定）。当前 held-out fold 在 GraphBuilder 中命名为 test_edges；
    # 在本调参流程中，它作为 Optuna 的验证折使用，不再引入额外测试集。
    builder = GraphBuilder(
        gip_gamma=FIXED_GIP_GAMMA,
        neg_sample_ratio=params['neg_sample_ratio'],
        n_splits=cfg.kfold.n_splits,
        verbose=False,
    )
    fg = builder.build_fold_graphs(
        association_matrix=data['assoc'],
        fold_idx=fold_idx,
        train_ratio=1.0, val_ratio=0.0,
        random_state=cfg.training.seed + fold_idx,
    )

    # 正负样本拼接
    neg_lnc, neg_drug = fg['neg_edges']
    n_neg   = len(neg_lnc)
    n_train = len(fg['train_edges'][0])
    val_edges = fg['test_edges']
    n_val   = len(val_edges[0])
    n_total = n_train + n_val

    rng  = np.random.default_rng(cfg.training.seed + fold_idx)
    perm = rng.permutation(n_neg)
    neg_lnc, neg_drug = neg_lnc[perm], neg_drug[perm]
    n_tr_neg = int(n_neg * n_train / n_total)

    def make_split(pos_edges, nl, nd):
        l = np.concatenate([pos_edges[0], nl])
        d = np.concatenate([pos_edges[1], nd])
        y = np.concatenate([np.ones(len(pos_edges[0]), np.float32),
                             np.zeros(len(nl), np.float32)])
        p = np.random.permutation(len(y))
        return l[p], d[p], y[p]

    tr = make_split(fg['train_edges'], neg_lnc[:n_tr_neg], neg_drug[:n_tr_neg])
    va = make_split(val_edges, neg_lnc[n_tr_neg:], neg_drug[n_tr_neg:])

    def to_loader(split, shuffle):
        ds = TensorDataset(
            torch.from_numpy(split[0]).long(),
            torch.from_numpy(split[1]).long(),
            torch.from_numpy(split[2]).float(),
        )
        return DataLoader(ds, batch_size=params['batch_size'],
                          shuffle=shuffle, num_workers=0)

    train_loader = to_loader(tr, shuffle=True)
    val_loader   = to_loader(va, shuffle=False)

    # 全量特征 & 图（移到 device）
    lnc_k  = torch.from_numpy(data['lnc_kmer2vec']).float().to(device)
    lnc_p  = torch.from_numpy(data['lnc_pseknc']).float().to(device)
    drg_m  = torch.from_numpy(data['drug_maccs']).float().to(device)
    drg_g  = torch.from_numpy(data['drug_graph']).float().to(device)
    lnc_adj  = torch.from_numpy(fg['lnc_graph']).float().to(device)
    drug_adj = torch.from_numpy(fg['drug_graph']).float().to(device)
    train_ei = torch.from_numpy(
        np.stack(fg['train_edges'], axis=0)).long().to(device)

    # 模型
    model = FullModel(
        lnc_kmer2vec_dim=data['lnc_kmer2vec'].shape[1],
        lnc_pseknc_dim=data['lnc_pseknc'].shape[1],
        drug_maccs_dim=data['drug_maccs'].shape[1],
        drug_graph_dim=data['drug_graph'].shape[1],
        hidden_dim=params['hidden_dim'],
        feat_dim=params['hidden_dim'],
        gcn_num_layers=params['gcn_num_layers'],
        gat_num_heads=params['gat_num_heads'],
        dropout=params['dropout'],
        gat_dropout=params['gat_dropout'],
        activation='relu',
        use_residual=False,
        decoder_num_layers=2,
    ).to(device)

    optimizer = optim.Adam(model.parameters(),
                           lr=params['lr'],
                           weight_decay=params['weight_decay'])
    criterion = nn.BCEWithLogitsLoss()

    best_objective = -np.inf
    best_metrics = None
    patience, counter = 20, 0

    for epoch in range(cfg.training.epochs):
        # --- train ---
        model.train()
        for li, di, y in train_loader:
            li, di, y = li.to(device), di.to(device), y.to(device)
            loss = criterion(
                model(lnc_k, lnc_p, drg_m, drg_g,
                      lnc_adj, drug_adj, train_ei, li, di), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        # --- validate ---
        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for li, di, y in val_loader:
                li, di = li.to(device), di.to(device)
                p = torch.sigmoid(
                    model(lnc_k, lnc_p, drg_m, drg_g,
                          lnc_adj, drug_adj, train_ei, li, di))
                probs.append(p.cpu().numpy())
                labels.append(y.numpy())

        all_labels = np.concatenate(labels)
        all_probs  = np.concatenate(probs)
        val_auc  = roc_auc_score(all_labels, all_probs)
        val_aupr = average_precision_score(all_labels, all_probs)
        val_preds = (all_probs >= 0.5).astype(int)
        val_f1 = f1_score(all_labels, val_preds, zero_division=0)
        val_recall = recall_score(all_labels, val_preds, zero_division=0)
        val_objective = float((val_auc + val_aupr) / 2.0)

        if val_objective > best_objective:
            best_objective = val_objective
            best_metrics = {
                'auc': float(val_auc),
                'aupr': float(val_aupr),
                'f1': float(val_f1),
                'recall': float(val_recall),
                'objective': float(val_objective),
            }
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

        if trial is not None:
            trial.report(val_objective, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    if best_metrics is None:
        best_metrics = {
            'auc': 0.0,
            'aupr': 0.0,
            'f1': 0.0,
            'recall': 0.0,
            'objective': 0.0,
        }

    if return_metrics:
        return best_metrics
    return best_metrics['auc'], best_metrics['aupr']


def make_objective(cfg, device, data, space):
    def objective(trial: optuna.Trial) -> float:
        params = {
            'lr':               trial.suggest_float('lr', *space['lr'], log=True),
            'hidden_dim':       trial.suggest_categorical('hidden_dim', space['hidden_dim']),
            'dropout':          trial.suggest_float('dropout', *space['dropout']),
            'gat_dropout':      trial.suggest_float('gat_dropout', *space['gat_dropout']),
            'gcn_num_layers':   trial.suggest_categorical('gcn_num_layers', space['gcn_num_layers']),
            'gat_num_heads':    trial.suggest_categorical('gat_num_heads', space['gat_num_heads']),
            'weight_decay':     trial.suggest_float('weight_decay', *space['weight_decay'], log=True),
            'batch_size':       trial.suggest_categorical('batch_size', space['batch_size']),
            'neg_sample_ratio': trial.suggest_categorical('neg_sample_ratio', space['neg_sample_ratio']),
        }
        results = [
            run_fold(params, fi, data, cfg, device, return_metrics=True)
            for fi in range(cfg.kfold.n_splits)
        ]
        auc_list = [r['auc'] for r in results]
        aupr_list = [r['aupr'] for r in results]
        f1_list = [r['f1'] for r in results]
        recall_list = [r['recall'] for r in results]
        objective_list = [r['objective'] for r in results]

        mean_auc  = float(np.mean(auc_list))
        mean_aupr = float(np.mean(aupr_list))
        mean_f1 = float(np.mean(f1_list))
        mean_recall = float(np.mean(recall_list))
        mean_objective = float(np.mean(objective_list))

        # 将各项指标存入 trial，方便事后查询
        trial.set_user_attr('mean_auc',  mean_auc)
        trial.set_user_attr('mean_aupr', mean_aupr)
        trial.set_user_attr('mean_f1', mean_f1)
        trial.set_user_attr('mean_recall', mean_recall)
        trial.set_user_attr('std_auc', float(np.std(auc_list)))
        trial.set_user_attr('std_aupr', float(np.std(aupr_list)))
        trial.set_user_attr('std_f1', float(np.std(f1_list)))
        trial.set_user_attr('std_recall', float(np.std(recall_list)))
        trial.set_user_attr('fold_metrics', [
            {'fold': int(i), **{k: float(v) for k, v in metrics.items()}}
            for i, metrics in enumerate(results)
        ])

        # 优化目标：AUC 与 AUPR 的均值（二者量纲相同，均在 [0,1]）
        return mean_objective
    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--output_dir', default='./results/tuning')
    parser.add_argument('--n_trials', type=int, default=80,
                        help='Optuna trial 总次数')
    parser.add_argument('--n1', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--n2', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--skip_verify', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.n1 is not None or args.n2 is not None:
        legacy_total = (args.n1 or 0) + (args.n2 or 0)
        n_trials = legacy_total if legacy_total > 0 else args.n_trials
    else:
        n_trials = args.n_trials

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'[Device] {device}')

    cfg  = get_default_config()
    data = load_data_once(cfg)

    print('\n' + '='*60)
    print(f'Optuna 调参（固定五折，{n_trials} 次，优化目标=mean(AUROC,AUPR)）')
    print('='*60)

    space = {
        'lr':               (1e-4, 2e-3),
        'hidden_dim':       [64, 128, 256],
        'dropout':          (0.0, 0.3),
        'gat_dropout':      (0.0, 0.3),
        'gcn_num_layers':   [1, 2],
        'gat_num_heads':    [2, 4, 8],
        'weight_decay':     (1e-6, 1e-3),
        'batch_size':       [64, 128, 256],
        'neg_sample_ratio': [1.0, 2.0, 3.0],
    }

    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
    )
    study.optimize(
        make_objective(cfg, device, data, space=space),
        n_trials=n_trials, show_progress_bar=True,
    )

    best = study.best_trial
    best_auc  = best.user_attrs.get('mean_auc',  float('nan'))
    best_aupr = best.user_attrs.get('mean_aupr', float('nan'))
    best_f1 = best.user_attrs.get('mean_f1', float('nan'))
    best_recall = best.user_attrs.get('mean_recall', float('nan'))
    print(f'\n[最优配置]  obj={best.value:.4f}  '
          f'5折AUROC={best_auc:.4f}  5折AUPR={best_aupr:.4f}  '
          f'5折F1={best_f1:.4f}  5折Recall={best_recall:.4f}')
    print(json.dumps(best.params, indent=2, ensure_ascii=False))

    best_path = os.path.join(args.output_dir, 'best_params.json')
    with open(best_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'objective': best.value,
                'mean_auc': best_auc,
                'mean_aupr': best_aupr,
                'mean_f1': best_f1,
                'mean_recall': best_recall,
                'std_auc': best.user_attrs.get('std_auc', None),
                'std_aupr': best.user_attrs.get('std_aupr', None),
                'std_f1': best.user_attrs.get('std_f1', None),
                'std_recall': best.user_attrs.get('std_recall', None),
                'fold_metrics': best.user_attrs.get('fold_metrics', []),
                'n_folds': int(cfg.kfold.n_splits),
                'n_trials': int(n_trials),
                'params': best.params,
            },
            f, indent=2, ensure_ascii=False
        )
    print(f'[已保存] {best_path}')

    completed_trials = [
        {
            'number': int(t.number),
            'objective': t.value,
            'mean_auc': t.user_attrs.get('mean_auc', None),
            'mean_aupr': t.user_attrs.get('mean_aupr', None),
            'mean_f1': t.user_attrs.get('mean_f1', None),
            'mean_recall': t.user_attrs.get('mean_recall', None),
            'params': t.params,
        }
        for t in study.trials
        if t.value is not None
    ]
    trials_path = os.path.join(args.output_dir, 'trials_summary.json')
    with open(trials_path, 'w', encoding='utf-8') as f:
        json.dump(completed_trials, f, indent=2, ensure_ascii=False)
    print(f'[已保存] {trials_path}')


if __name__ == '__main__':
    main()
    
