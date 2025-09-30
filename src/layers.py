import torch
import torch.nn.functional as F 
from torch.nn import Linear, BatchNorm1d, ModuleList
from torch_geometric.nn import TransformerConv, GATConv, GCNConv

class PostGraphLayer(torch.nn.Module):

    def __init__(self, embedding_dim, fc_dim, dropout) -> None:
        super(PostGraphLayer, self).__init__()

        self.embedding_dim = embedding_dim
        self.fc_dim = fc_dim
        self.dropout = dropout

        self.linear1 = Linear(embedding_dim, fc_dim)
        self.linear2 = Linear(fc_dim, int(fc_dim / 2))
        self.linear3 = Linear(int(fc_dim / 2), 1)

    def __call__(self, x):
        x = torch.relu(self.linear1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.relu(self.linear2(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.relu(self.linear3(x))
        return x

class GATLayer(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, nb_heads, dropout) -> None:
        super(GATLayer, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.nb_heads = nb_heads
        self.dropout_rate = dropout

        self.gat_layer = GATConv(
            in_channels=feature_dim,
            out_channels=self.embedding_dim,
            heads=self.nb_heads,
            dropout=self.dropout_rate,
        )

        self.norm = BatchNorm1d(self.embedding_dim * self.nb_heads)

    def __call__(self, x, edge_index):
        x = self.gat_layer(x, edge_index)
        x = self.norm(x)
        x = torch.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return x

class GCNLayer(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, dropout) -> None:
        super(GCNLayer, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout

        self.gcn_layer = GCNConv(
            in_channels=feature_dim,
            out_channels=self.embedding_dim
        )

        self.norm = BatchNorm1d(embedding_dim)

    def __call__(self, x, edge_index):
        x = self.gcn_layer(x, edge_index)
        x = self.norm(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = torch.relu(x)
        return x

class TransformerConvLayer(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, edge_dim, nb_heads, dropout) -> None:
        super(TransformerConvLayer, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.nb_heads = nb_heads
        self.dropout_rate = dropout
        self.edge_dim = edge_dim

        self.transf_layer = TransformerConv(
            in_channels=feature_dim,
            out_channels=self.embedding_dim,
            heads=self.nb_heads,
            dropout=self.dropout_rate,
            edge_dim=self.edge_dim,
            beta=True
        )

        self.linear_layer = Linear(embedding_dim * nb_heads, embedding_dim)
        self.norm = BatchNorm1d(embedding_dim)

    def __call__(self, x, edge_features, edge_index):
        x = self.transf_layer(x, edge_index, edge_features)
        x = self.linear_layer(x)
        x = torch.relu(x)
        return x
