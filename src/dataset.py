import pandas as pd
from rdkit import Chem
import torch
import torch_geometric
from torch_geometric.data import Dataset, Data
import numpy as np 
import os
from tqdm import tqdm
from typing import Union, Tuple, List

class MoleculeDataset(Dataset):

    SMILES_COLUMN = 'SMILES'
    TEMPERATURE_COLUMN = 'Tm'
    ID_COLUMN = 'id'

    def __init__(self, root: str, filename: str, training: bool = True) -> None:
        self.filename = filename
        self.training = training
        super(MoleculeDataset, self).__init__(root)

    @property
    def raw_file_names(self) -> Union[str, List[str], Tuple[str, ...]]:
        r"""The name of the files in the :obj:`self.raw_dir` folder that must
        be present in order to skip downloading.
        """
        return self.filename
    
    @property
    def processed_file_names(self) -> Union[str, List[str], Tuple[str, ...]]:
        r"""The name of the files in the :obj:`self.processed_dir` folder that
        must be present in order to skip processing.
        """
        self.data = self._load()

        if self.training:
            return [f'train_{i}.pt' for i in list(self.data.index)]
        return [f'test_{i}.pt' for i in list(self.data.index)]

    def download(self) -> None:
        r"""Downloads the dataset to the :obj:`self.raw_dir` folder."""
        pass

    def process(self) -> None:
        self.data = self._load()

        prefix = 'train' if self.training else 'test'

        for i, sample in self.data.iterrows():
            smiles = sample[self.SMILES_COLUMN]
            id = sample[self.ID_COLUMN]
            molecule = Chem.MolFromSmiles(smiles)
            node_features = self._get_molecule_nodes_features(molecule)
            edge_features, edge_indices = self._get_molecule_edge_features(molecule)
            if self.training:
                label = torch.tensor(sample[self.TEMPERATURE_COLUMN], dtype=torch.int64)
            else:
                label = None

            data = Data(
                x=node_features,
                edge_index=edge_indices,
                edge_attr=edge_features,
                y=label,
                smiles=smiles,
                id=id
            )
            
            torch.save(data, os.path.join(self.processed_dir, f'{prefix}_{i}.pt'))

    def _get_molecule_nodes_features(self, molecule: Chem.Mol) -> torch.Tensor:
        """
        Returns all features relevant for predicting the melting point of a molecule
        """
        all = []

        for atom in molecule.GetAtoms():
            atom: Chem.Atom
            atom_features = []

            atom_features.append(atom.GetAtomicNum())
            atom_features.append(atom.GetFormalCharge())
            atom_features.append(atom.GetHybridization())
            atom_features.append(atom.GetIsAromatic())
            atom_features.append(atom.GetTotalNumHs())

            atom_features.append(atom.GetDegree())
            atom_features.append(atom.IsInRing())
            atom_features.append(atom.GetNumRadicalElectrons())
            atom_features.append(atom.GetChiralTag())

            atom_features.append(atom.GetMass())
            atom_features.append(atom.IsInRingSize(3))
            atom_features.append(atom.IsInRingSize(5))
            atom_features.append(atom.IsInRingSize(6))
            atom_features.append(atom.IsInRingSize(9))

            all.append(atom_features)

        return torch.tensor(np.array(all), dtype=torch.float)
    
    def _get_molecule_edge_features(self, molecule: Chem.Mol) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns a tuple made of:
            - Features per edge: matrix of size [Nb edges, Nb features per edge]
            - Edge indices: matrix of size [2, Nb edges] 
        """
        features = []
        edge_indices = []

        for bond in molecule.GetBonds():
            bond: Chem.Bond
            bond_features = []
            bond_features.append(bond.GetBondTypeAsDouble())
            bond_features.append(bond.IsInRing())

            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()

            edge_indices += [[begin, end], [end, begin]]

            # Same bond feature for both directions
            features += [bond_features, bond_features]

        return (
            torch.tensor(np.array(features), dtype=torch.float),
            torch.tensor(edge_indices).T.to(torch.long).view(2, -1)
        )

    def _load(self) -> pd.DataFrame:
        return pd.read_csv(self.raw_paths[0])

    def len(self):
        return self.data.shape[0]

    def get(self, idx):
        prefix = 'train' if self.training else 'test'
        data = torch.load(os.path.join(self.processed_dir, f'{prefix}_{idx}.pt'), weights_only=False)   
        return data

    def sample_summary(self, idx):
        x = self.get(idx)
        summary = ''
        summary += f'Number of nodes : {x.x.shape[1]}\n'
        summary += f'Number of features per node : {x.x.shape[1]}\n'

        summary += f'Number of edges : {x.edge_index.shape[1]}\n'
        summary += f'Number of features per edge : {x.edge_attr.shape[1]}\n'
        return summary
