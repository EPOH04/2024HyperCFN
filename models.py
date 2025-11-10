import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from layers import GraphConvolution, FGCNNLayer



class HCoN(nn.Module):
    def __init__(self, input_feat_x_dim, input_feat_y_dim, dim_l1, nclass, alpha, beta, fussy):
        super(HCoN, self).__init__()
        self.gcx1_part1 = GraphConvolution(input_feat_x_dim, dim_l1)
        self.gcx1_part2 = GraphConvolution(input_feat_y_dim, dim_l1)
        self.gcx2_part1 = GraphConvolution(dim_l1, nclass)
        self.gcx2_part2 = GraphConvolution(dim_l1, nclass)

        self.gcy1_part1 = GraphConvolution(input_feat_y_dim, dim_l1)
        self.gcy1_part2 = GraphConvolution(input_feat_x_dim, dim_l1)
        self.gcy2_part1 = GraphConvolution(dim_l1, nclass)
        self.gcy2_part2 = GraphConvolution(dim_l1, nclass)
        self.alpha = alpha
        self.beta = beta

        self.fx1 = FGCNNLayer(dim_l1, fussy)
        self.fy1 = FGCNNLayer(dim_l1, fussy)
        self.fx2 = FGCNNLayer(nclass, fussy)
        self.fy2 = FGCNNLayer(nclass, fussy)

        self.fc1_n = nn.Linear(nclass, dim_l1)
        self.fc2_n = nn.Linear(dim_l1, nclass)
        self.fc1_e = nn.Linear(nclass, dim_l1)
        self.fc2_e = nn.Linear(dim_l1, nclass)

        self.disc = nn.Bilinear(nclass, nclass, 1)

    def forward(self, hx1, hx2, x0, hy1, hy2, y0):

        alpha = self.alpha
        beta = self.beta

        # layer 1
        x_part1 = self.gcx1_part1(x0, hx1) * alpha
        x_part2 = self.gcx1_part2(y0, hx2) * (1 - alpha)
        x1 = x_part1 + x_part2
        x1 = torch.mul(x1, self.fx1(x1))

        y_part1 = self.gcy1_part1(y0, hy1) * beta
        y_part2 = self.gcy1_part2(x0, hy2) * (1 - beta)
        y1 = y_part1 + y_part2
        y1 = torch.mul(y1, self.fy1(y1))

        # layer 2
        x_part1 = self.gcx2_part1(x1, hx1) * alpha
        x_part2 = self.gcx2_part2(y1, hx2) * (1 - alpha)
        x2 = x_part1 + x_part2

        y_part1 = self.gcy2_part1(y1, hy1) * beta
        y_part2 = self.gcy2_part2(x1, hy2) * (1 - beta)
        y2 = y_part1 + y_part2

        x3 = x2 * self.fx2(x2)
        y3 = y2 * self.fy2(y2)
        h_hat = torch.mm(x2, y2.t())
        h_hat = torch.sigmoid(h_hat)

        return x3, y3, h_hat

    def f(self, x, tau):
        return torch.exp(x / tau)

    def node_projection(self, z: Tensor):
        return self.fc2_n(F.elu(self.fc1_n(z)))

    def edge_projection(self, z: Tensor):
        return self.fc2_e(F.elu(self.fc1_e(z)))

    def cosine_similarity(self, z1: Tensor, z2: Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def disc_similarity(self, z1: Tensor, z2: Tensor):
        return torch.sigmoid(self.disc(z1, z2)).squeeze()

    def __semi_loss(self, h1: Tensor, h2: Tensor, tau: float, num_negs):
        if num_negs is None:
            between_sim = self.f(self.cosine_similarity(h1, h2), tau)
            return -torch.log(between_sim.diag() / between_sim.sum(1))
        else:
            pos_sim = self.f(F.cosine_similarity(h1, h2), tau)
            negs = []
            for _ in range(num_negs):
                negs.append(h2[torch.randperm(h2.size(0))])
            negs = torch.stack(negs, dim=-1)
            neg_sim = self.f(F.cosine_similarity(h1.unsqueeze(-1).tile(num_negs), negs), tau)
            return -torch.log(pos_sim / (pos_sim + neg_sim.sum(1)))

    def __semi_loss_batch(self, h1: Tensor, h2: Tensor, tau: float, batch_size: int):
        device = h1.device
        num_samples = h1.size(0)
        num_batches = (num_samples - 1) // batch_size + 1
        indices = torch.arange(0, num_samples, device=device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size: (i + 1) * batch_size]
            between_sim = self.f(self.cosine_similarity(h1[mask], h2), tau)

            loss = -torch.log(between_sim[:, i * batch_size: (i + 1) * batch_size].diag() / between_sim.sum(1))
            losses.append(loss)
        return torch.cat(losses)

    def __loss(self, z1: Tensor, z2: Tensor, tau: float, batch_size,
               num_negs, mean):
        if batch_size is None or num_negs is not None:
            l1 = self.__semi_loss(z1, z2, tau, num_negs)
            l2 = self.__semi_loss(z2, z1, tau, num_negs)
        else:
            l1 = self.__semi_loss_batch(z1, z2, tau, batch_size)
            l2 = self.__semi_loss_batch(z2, z1, tau, batch_size)

        loss = (l1 + l2) * 0.5
        loss = loss.mean() if mean else loss.sum()
        return loss

    def node_level_loss(self, n1: Tensor, n2: Tensor, node_tau: float,
                        batch_size=None, num_negs=None,
                        mean=True):
        loss = self.__loss(n1, n2, node_tau, batch_size, num_negs, mean)
        return loss

    def group_level_loss(self, e1: Tensor, e2: Tensor, edge_tau: float,
                         batch_size=None, num_negs=None,
                         mean=True):
        loss = self.__loss(e1, e2, edge_tau, batch_size, num_negs, mean)
        return loss

    def membership_level_loss(self, n: Tensor, e: Tensor, hyperedge_index: Tensor, tau: float,
                              batch_size=None, mean=True):
        e_perm = e[torch.randperm(e.size(0))]
        n_perm = n[torch.randperm(n.size(0))]
        if batch_size is None:
            pos = self.f(self.disc_similarity(n[hyperedge_index[0]], e[hyperedge_index[1]]), tau)
            neg_n = self.f(self.disc_similarity(n[hyperedge_index[0]], e_perm[hyperedge_index[1]]), tau)
            neg_e = self.f(self.disc_similarity(n_perm[hyperedge_index[0]], e[hyperedge_index[1]]), tau)

            loss_n = -torch.log(pos / (pos + neg_n))
            loss_e = -torch.log(pos / (pos + neg_e))
        else:
            num_samples = hyperedge_index.shape[1]
            num_batches = (num_samples - 1) // batch_size + 1
            indices = torch.arange(0, num_samples, device=n.device)

            aggr_pos = []
            aggr_neg_n = []
            aggr_neg_e = []
            for i in range(num_batches):
                mask = indices[i * batch_size: (i + 1) * batch_size]

                pos = self.f(self.disc_similarity(n[hyperedge_index[:, mask][0]], e[hyperedge_index[:, mask][1]]), tau)
                neg_n = self.f(
                    self.disc_similarity(n[hyperedge_index[:, mask][0]], e_perm[hyperedge_index[:, mask][1]]), tau)
                neg_e = self.f(
                    self.disc_similarity(n_perm[hyperedge_index[:, mask][0]], e[hyperedge_index[:, mask][1]]), tau)

                aggr_pos.append(pos)
                aggr_neg_n.append(neg_n)
                aggr_neg_e.append(neg_e)
            aggr_pos = torch.cat(aggr_pos)
            aggr_neg_n = torch.cat(aggr_neg_n)
            aggr_neg_e = torch.cat(aggr_neg_e)

            loss_n = -torch.log(aggr_pos / (aggr_pos + aggr_neg_n))
            loss_e = -torch.log(aggr_pos / (aggr_pos + aggr_neg_e))

        loss_n = loss_n[~torch.isnan(loss_n)]
        loss_e = loss_e[~torch.isnan(loss_e)]
        loss = loss_n + loss_e
        loss = loss.mean() if mean else loss.sum()
        return loss
