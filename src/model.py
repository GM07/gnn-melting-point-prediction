import abc
import torch
import torch.nn.functional as F 
from torch.nn import Linear, BatchNorm1d, ModuleList
from torch.nn.modules import Module
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool

from src.layers import GATLayer, GCNLayer, PostGraphLayer, TransformerConvLayer

class MixedGraphNetwork(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, nb_heads, nb_layers, dropout, edge_dim) -> None:
        super().__init__()

        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.nb_heads = nb_heads
        self.dropout = dropout
        self.edge_dim = edge_dim

        self.init_layer = TransformerConvLayer(
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            edge_dim=edge_dim,
            nb_heads=nb_heads,
            dropout=dropout
        )


        self.layers = ModuleList([])
        for i in range(nb_layers - 1):

            if i % 3 < 2:
                layer = TransformerConvLayer(
                    feature_dim=embedding_dim,
                    embedding_dim=embedding_dim,
                    edge_dim=edge_dim,
                    nb_heads=nb_heads,
                    dropout=dropout
                )
            else:
                layer = GCNLayer(
                    feature_dim=embedding_dim,
                    embedding_dim=embedding_dim,
                    dropout=dropout
                )

            self.layers.append(layer)

        self.linear1 = Linear(embedding_dim, int(embedding_dim / 2))
        self.activ1 = torch.nn.SiLU()
        self.linear2 = Linear(int(embedding_dim / 2), 1)
        self.activ2 = torch.nn.SiLU()

    def __call__(self, data):
        x, edge_features, edge_index, batch = data.x, data.edge_attr, data.edge_index, data.batch
        x = self.init_layer(x, edge_features=edge_features, edge_index=edge_index)

        for i, layer in enumerate(self.layers):
            
            if i % 3 < 2:
                x = layer(x, edge_features=edge_features, edge_index=edge_index)
            else:
                x = layer(x, edge_index=edge_index)

        x = global_add_pool(x, batch=batch)
        x = self.activ1(self.linear1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.activ2(self.linear2(x))

        return x
        
class TransConvNetwork(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, nb_heads, nb_layers, dropout, edge_dim, fc_dim) -> None:
        super().__init__()

        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.nb_heads = nb_heads
        self.nb_layers = nb_layers
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.fc_dim = fc_dim

        assert nb_layers > 1, 'The number of layers must be greater than 1'
    
        self.init_layer = TransformerConvLayer(
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            edge_dim=edge_dim,
            nb_heads=nb_heads,
            dropout=dropout
        )

        self.layers = ModuleList([])
        for _ in range(nb_layers - 1):
            self.layers.append(TransformerConvLayer(
                feature_dim=embedding_dim,
                embedding_dim=embedding_dim,
                edge_dim=edge_dim,
                nb_heads=nb_heads,
                dropout=dropout
            ))
        self.linear1 = Linear(embedding_dim, fc_dim)
        self.linear2 = Linear(fc_dim, int(fc_dim / 2))
        self.linear3 = Linear(int(fc_dim / 2), 1)

    def __call__(self, data):
        x, edge_features, edge_index, batch = data.x, data.edge_attr, data.edge_index, data.batch
        x = self.init_layer(x, edge_features=edge_features, edge_index=edge_index)

        for layer in self.layers:
            x = layer(x, edge_features=edge_features, edge_index=edge_index)

        x = global_add_pool(x, batch=batch)
        x = torch.relu(self.linear1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.relu(self.linear2(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.linear3(x)

        return x

class GeneralGNN(torch.nn.Module):

    def __init__(self, feature_dim, embedding_dim, nb_heads, nb_layers, dropout, fc_dim) -> None:
        super().__init__()

        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.nb_heads = nb_heads
        self.nb_layers = nb_layers
        self.dropout = dropout
        self.fc_dim = fc_dim

        assert nb_layers > 1, 'The number of layers must be greater than 1'
    
        self.init_layer = self._build_gnn_layer(
            init=True,
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            nb_heads=nb_heads,
            dropout=dropout,
        )

        self.layers = ModuleList([])
        for _ in range(nb_layers - 1):
            self.layers.append(self._build_gnn_layer(
                init=False,
                feature_dim=embedding_dim,
                embedding_dim=embedding_dim,
                nb_heads=nb_heads,
                dropout=dropout,
            ))

        self.post_graph_layer = self._build_final_layer(
            embedding_dim=self.embedding_dim, 
            nb_heads=self.nb_heads, 
            dropout=self.dropout, 
            fc_dim=fc_dim
        )

    def __call__(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.init_layer(x, edge_index=edge_index)
        for layer in self.layers:
            x = layer(x, edge_index=edge_index)

        x = global_mean_pool(x, batch)
        x = self.post_graph_layer(x)

        return x

    @abc.abstractmethod
    def _build_gnn_layer(self, init, feature_dim, embedding_dim, nb_heads, dropout) -> torch.nn.Module:
        pass

    def _build_final_layer(self, embedding_dim, nb_heads, dropout, fc_dim) -> torch.nn.Module:
        return PostGraphLayer(
            embedding_dim=embedding_dim,
            fc_dim=fc_dim,
            dropout=dropout
        )

class GATNetwork(GeneralGNN):

    def _build_gnn_layer(self, init, feature_dim, embedding_dim, nb_heads, dropout) -> Module:
        return GATLayer(
            feature_dim=feature_dim if init else feature_dim * nb_heads,
            embedding_dim=embedding_dim,
            nb_heads=nb_heads,
            dropout=dropout
        )

    def _build_final_layer(self, embedding_dim, nb_heads, dropout, fc_dim) -> Module:
        return PostGraphLayer(
            embedding_dim=embedding_dim * nb_heads,
            fc_dim=fc_dim,
            dropout=dropout
        )

class GCNNetwork(GeneralGNN):

    def __init__(self, feature_dim, embedding_dim, nb_layers, dropout, fc_dim) -> None:
        super().__init__(feature_dim, embedding_dim, 1, nb_layers, dropout, fc_dim)
    
    def _build_gnn_layer(self, init, feature_dim, embedding_dim, nb_heads, dropout) -> Module:
        return GCNLayer(
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            dropout=dropout
        )
