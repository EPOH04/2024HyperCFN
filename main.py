import argparse
import os
import torch
import yaml
import numpy as np
import pandas as pd
import torch.nn.functional as F
from yaml import SafeLoader
from dataloader import load_data
from utils import drop_incidence, drop_features, valid_node_edge_mask, hyperedge_index_masking
from utils import dotdict
from tqdm import tqdm
from utils import build_incidence_matrix
from utils import seed_everything
from models import HCoN
from utils import normalize_sparse_hypergraph_symmetric


def train(args, data, tau, trial_num):
    device = args.device
    seed_everything(args.seed)
    hx1 = torch.from_numpy(data.hx1.toarray()).float().to(device)
    hx2 = torch.from_numpy(data.hx2.toarray()).float().to(device)
    hy1 = torch.from_numpy(data.hy1.toarray()).float().to(device)
    hy2 = torch.from_numpy(data.hy2.toarray()).float().to(device)
    X = torch.from_numpy(data.X.toarray()).float().to(device)
    H = torch.from_numpy(data.H.toarray()).float().to(device)
    Y = torch.from_numpy(data.Y).float().to(device)
    idx_train = torch.LongTensor(data.idx_train).to(device)
    idx_test = torch.LongTensor(data.idx_test).to(device)
    er1 = data.er1
    er2 = data.er2
    fm1 = data.fm1
    fm2 = data.fm2
    batch_size = data.batch_size
    labels = data.labels.to(device)
    gamma1 = args.gamma1
    gamma2 = args.gamma2
    epochs = args.epochs

    pos_weight = float(H.shape[0] * H.shape[0] - H.sum()) / H.sum()
    hyperedge_index = build_incidence_matrix(H).to(device)
    num_nodes, num_edges = data.node_num, data.edge_num

    model = HCoN(X.shape[1], Y.shape[1], d1, data.n_class, alpha, beta, fussy)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)

    # 准备保存每个epoch的结果
    epoch_results = []
    trial_csv_path = f'./result/trial_{trial_num}_{setting.dataset}_details.csv'

    for epoch in tqdm(range(epochs), desc=f'Trial {trial_num}'):
        model.train()
        # Hypergraph Augmentation
        hyperedge_index1 = drop_incidence(hyperedge_index, er1)
        hyperedge_index2 = drop_incidence(hyperedge_index, er2)
        x1 = drop_features(X, fm1)
        x2 = drop_features(X, fm2)
        y1 = drop_features(Y, fm1)
        y2 = drop_features(Y, fm2)
        node_mask1, edge_mask1 = valid_node_edge_mask(hyperedge_index1, num_nodes, num_edges)
        node_mask2, edge_mask2 = valid_node_edge_mask(hyperedge_index2, num_nodes, num_edges)
        node_mask = node_mask1 & node_mask2
        edge_mask = edge_mask1 & edge_mask2

        # Encoder
        n1, e1, h1 = model(hx1, hx2, x1, hy1, hy2, y1)
        n2, e2, h2 = model(hx1, hx2, x2, hy1, hy2, y2)

        # Projection Head
        n1, n2 = model.node_projection(n1), model.node_projection(n2)
        t1 = F.log_softmax(n1, dim=1)

        e1, e2 = model.edge_projection(e1), model.edge_projection(e2)
        loss_re = F.binary_cross_entropy_with_logits(h1, H, pos_weight=pos_weight)
        loss_c = F.nll_loss(t1[idx_train], labels[idx_train])
        loss_n = model.node_level_loss(n1, n2, tau, batch_size=batch_size)
        masked_index1 = hyperedge_index_masking(hyperedge_index, num_nodes, num_edges, None, edge_mask1)
        masked_index2 = hyperedge_index_masking(hyperedge_index, num_nodes, num_edges, None, edge_mask2)
        loss_g = model.group_level_loss(e1[edge_mask], e2[edge_mask], tau, batch_size=batch_size)
        loss_m1 = model.membership_level_loss(n1, e2[edge_mask2], masked_index2, tau, batch_size=batch_size)
        loss_m2 = model.membership_level_loss(n2, e1[edge_mask1], masked_index1, tau, batch_size=batch_size)
        loss_m = (loss_m1 + loss_m2) * 0.5

        loss = (loss_n * loss_g + loss_m) * gamma1 + loss_re * gamma2 + loss_c
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # 每个epoch计算训练准确度和测试准确度
        with torch.no_grad():
            model.eval()
            
            # 训练准确度
            train_acc = accuracy(t1[idx_train], labels[idx_train])
            
            # 测试准确度
            x_encoder, y, h = model(hx1, hx2, X, hy1, hy2, Y)
            x_projected = model.node_projection(x_encoder)
            t = F.log_softmax(x_projected, dim=1)
            test_acc = accuracy(t[idx_test], labels[idx_test])
            
            # 记录所有损失和准确度
            epoch_results.append({
                'epoch': epoch + 1,
                'total_loss': loss.item(),
                'loss_re': loss_re.item(),
                'loss_FenLei': loss_c.item(),
                'loss_DuiBi': loss_n.item() * loss_g.item() + loss_m.item(),
                'train_acc': train_acc.item() * 100,
                'test_acc': test_acc.item() * 100
            })

    # 保存该trial的详细结果
    pd.DataFrame(epoch_results).to_csv(trial_csv_path, index=False)
    
    # 最终测试准确度
    with torch.no_grad():
        model.eval()
        x_encoder, y, h = model(hx1, hx2, X, hy1, hy2, Y)
        x_projected = model.node_projection(x_encoder)
        t = F.log_softmax(x_projected, dim=1)
        final_test_acc = accuracy(t[idx_test], labels[idx_test])

    return final_test_acc.item()


def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DFGCNN')
    parser.add_argument('--dataset', type=str, default='acm_co_I', help='dataset name')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--config', type=str, default='config.yaml')
    setting = parser.parse_args()
    config = yaml.load(open(setting.config), Loader=SafeLoader)[setting.dataset]
    d1 = config['num_hidden']
    drop_edge_rate_1 = config['drop_edge_rate_1']
    drop_edge_rate_2 = config['drop_edge_rate_2']
    drop_feature_rate_1 = config['drop_feature_rate_1']
    drop_feature_rate_2 = config['drop_feature_rate_2']
    batch_size = config['batch_size']
    num_epochs = config['num_epochs']
    seed = config['seed']
    learning_rate = config['learning_rate']
    weight_decay = config['weight_decay']
    gamma1 = config['gamma1']
    gamma2 = config['gamma2']
    tau = config['tau']
    fussy = config['fussy']
    alpha = config['alpha']
    beta = config['beta']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs('./result', exist_ok=True)

    X, H, labels, train_list, test_list = load_data(setting.dataset)

    idx_train = torch.LongTensor(train_list.astype(float))
    idx_test = torch.LongTensor(test_list.astype(float))
    hx1, hx2 = normalize_sparse_hypergraph_symmetric(H)
    hy1, hy2 = normalize_sparse_hypergraph_symmetric(H.transpose())

    node_num = H.shape[0]
    edge_num = H.shape[1]
    Y = np.eye(edge_num)

    data = dotdict()
    args = dotdict()

    data.hx1 = hx1
    data.hx2 = hx2
    data.hy1 = hy1
    data.hy2 = hy2
    hyperedge_index = build_incidence_matrix(H)
    data.hyperedge_index = hyperedge_index
    data.Y = Y
    data.X = X
    data.H = H
    data.er1 = drop_edge_rate_1
    data.er2 = drop_edge_rate_2
    data.fm1 = drop_feature_rate_1
    data.fm2 = drop_feature_rate_2
    data.labels = torch.LongTensor(np.where(labels)[1])
    data.n_class = labels.shape[1]
    data.node_num = node_num
    data.edge_num = edge_num
    data.batch_size = batch_size

    args.device = device
    args.epochs = num_epochs
    args.seed = seed
    args.gamma1 = gamma1
    args.gamma2 = gamma2

    acc_test = []
    for trial in range(50):
        data.idx_train = idx_train[trial]
        data.idx_test = idx_test[trial]
        test_acc = train(args, data, tau, trial + 1)
        acc_test.append(test_acc * 100)  # 直接转换为百分比
        
        # 实时显示进度和当前统计
        current_mean = np.mean(acc_test)
        current_std = np.std(acc_test)
        print(f'Trial {trial + 1}/1000: {test_acc * 100:.2f}% | '
              f'当前平均: {current_mean:.2f}±{current_std:.2f}%')

    # 计算并保存最终结果
    acc_test_percent = np.array(acc_test)
    results_csv_path = f'./result/{setting.dataset}_accuracy_results.csv'
    pd.DataFrame({
        'trial': range(1, len(acc_test_percent) + 1),
        'accuracy': acc_test_percent
    }).to_csv(results_csv_path, index=False)

    acc_mean = np.mean(acc_test_percent)
    acc_std = np.std(acc_test_percent)
    summary_csv_path = f'./result/{setting.dataset}_summary.csv'
    pd.DataFrame({
        'dataset': [setting.dataset],
        'seed': [seed],
        'mean_accuracy': [acc_mean],
        'std_accuracy': [acc_std],
        'num_trials': [len(acc_test_percent)]
    }).to_csv(summary_csv_path, index=False)
    
    print(f'dataset: {setting.dataset}, seed: {seed}')
    print(f'Average accuracy: {acc_mean:.2f} ± {acc_std:.2f}%')
    print(f'Results saved to: {results_csv_path}')
    print(f'Summary saved to: {summary_csv_path}')