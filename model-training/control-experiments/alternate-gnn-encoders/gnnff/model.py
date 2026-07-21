"""Script for training GNNFF on geometric GNN datasets for use in Libra-ML.

This includes dataset loading, model architecture, and training utilities. The GNNFF
encoder is from the PyTorch Geometric implementation
(:class:`torch_geometric.nn.models.GNNFF`).

Written by: Nicholas Hadler (nhadler@berkeley.edu)
"""

import itertools
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import pool, radius_graph
from torch_geometric.nn.models import GNNFF
from torch_geometric.nn.models.dimenet import triplets
from torch_geometric.nn.resolver import activation_resolver
from torchmetrics import R2Score

ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
    "Fr": 87,
    "Ra": 88,
    "Ac": 89,
    "Th": 90,
    "Pa": 91,
    "U": 92,
    "Np": 93,
    "Pu": 94,
    "Am": 95,
    "Cm": 96,
    "Bk": 97,
    "Cf": 98,
    "Es": 99,
    "Fm": 100,
    "Md": 101,
    "No": 102,
    "Lr": 103,
}


class GeoGNNDataset(Dataset):
    """This constructs a dataset for loading in XYZ files and optionally their topology files.

    This expects a data_dict with the following keys:
        - "catalyst_key": List of catalyst keys (str). These should match the filenames of the xyz and topology json files.
        - "reaction_conditions": List of reaction conditions (list of floats) corresponding to each datapoint.
        - "ddG": List of ddG values (float) corresponding to each catalyst key.

    The XYZ files should be in the standard turbomol format (with .xyz file format), and the topology files should be in JSON format
    with a "blist" key containing the bond list. These should generated using GFNFF-xTB:
        ```
            > xtb <xyz_file> --gfnff --wrtopo blist
        ```
    """

    def __init__(
        self,
        data_dict: dict[str, list],
        sample_dir: Path,
        topo_dir: None | Path,
        transform: None | list[torch.nn.Module] = None,
    ) -> None:
        """Initializes the GeoGNNDataset.

        Args:
            data_dict (dict[str, list]): Dictionary containing the data keys and labels with keys:
                - "catalyst_key": List of catalyst identifiers.
                - "reaction_conditions": List of reaction condition values.
                - "ddG": List of energy values.
            sample_dir (Path): Path to the directory containing the xyz files.
            topo_dir (None | Path): Path to the directory containing the topology files. Defaults to None.
            transform (None | list[torch.nn.Module]): Transformation to apply to the data. Defaults to None.
        """
        super().__init__(transform=transform)

        self.keys = data_dict["catalyst_key"]
        self.ddG = data_dict["ddG"]
        self.sample_dir = sample_dir
        self.topo_dir = topo_dir
        self.rxn_conds = data_dict["reaction_conditions"]

    @staticmethod
    def edge_index(topo_json) -> torch.Tensor:
        """Returns the edge index for the dataset."""
        with open(topo_json) as f:
            blist = json.load(f)["blist"]

        blist = np.array(blist)
        blist = (blist[:, :-1] - 1).T

        return torch.tensor(blist, dtype=torch.long)

    def len(self) -> int:
        """Returns the length of the dataset."""
        return len(self.keys)

    def get(self, idx: int) -> Data:
        """Returns the sample at the given index.

        Args:
            idx (int): Index of the sample.

        Returns:
            Data: Sample data.
        """
        xyz = self.sample_dir / f"{self.keys[idx]}.xyz"
        atom_list, xyz_coord = self.read_xyz(xyz)

        ddG = torch.tensor([self.ddG[idx]])
        rxn_cond = torch.tensor(self.rxn_conds[idx]).unsqueeze(0)

        if self.topo_dir:
            edge_index = self.edge_index(self.topo_dir / f"{self.keys[idx]}.json")
            return Data(
                z=atom_list,
                pos=xyz_coord,
                edge_index=edge_index,
                y=ddG,
                rxn_conds=rxn_cond,
            )
        else:
            return Data(
                z=atom_list,
                pos=xyz_coord,
                edge_index=None,
                y=ddG,
                rxn_conds=rxn_cond,
            )

    @staticmethod
    def read_xyz(xyz_file: Path | str | bytes) -> tuple[torch.Tensor, torch.Tensor]:
        """Reads an xyz file and returns the coordinates and atom list.

        Args:
            xyz_file (Path | str | bytes): Path to the xyz file.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tuple containing the atom list and coordinates.
        """
        # Read in the xyz file
        with open(xyz_file) as f:
            xyz_temp = f.read().splitlines()

        # Converts the xyz file into a list of lists
        xyz = []
        for line in xyz_temp:
            xyz += [line.split()]

        # Converts the xyz file into a numpy array of floats
        xyz_coord = np.array(xyz[2:]).T[1:].T.astype("float32")

        # Converts the xyz file into a list of atoms
        atom_list = np.array(xyz[2:]).T[:1].T.tolist()
        atom_list = [str(x) for x in itertools.chain.from_iterable(atom_list)]
        atom_array = np.array([int(ATOMIC_NUMBERS[x]) for x in atom_list])

        return torch.from_numpy(atom_array), torch.from_numpy(xyz_coord)


class GeoGNNDatamodule(L.LightningDataModule):
    """Datamodule for loading in geometric GNN datasets.

    This expects a literature JSON file with the following structure:
        {
            "train": [list of catalyst keys for training],
            "val": [list of catalyst keys for validation],
            "test": [list of catalyst keys for testing]
        }

    And an experiment JSON file with the same structure.
    """

    def __init__(
        self,
        literature_json: Path,
        experiment_json: Path,
        sample_dir: Path,
        topo_dir: None | Path = None,
        batch_size: int = 32,
        num_workers: int = 8,
        train_transform: None | list[torch.nn.Module] = None,
        val_transform: None | list[torch.nn.Module] = None,
        test_transform: None | list[torch.nn.Module] = None,
    ) -> None:
        """Initializes the GeoGNNDatamodule.

        Args:
            literature_json (Path): Path to the JSON file containing the dataset split.
            experiment_json (Path): Path to the JSON file containing the dataset split.
            sample_dir (Path): Path to the directory containing the xyz files.
            topo_dir (None | Path, optional): Path to the directory containing the topology files. Defaults to None.
            batch_size (int, optional): Batch size. Defaults to 32.
            num_workers (int, optional): Number of concurrent workers for data_loaders. Defaults to 8.
            train_transform (None | list[torch.nn.Module], optional): Transformations for training data.
                Defaults to None.
            val_transform (None | list[torch.nn.Module], optional): Transformations for validation data.
                Defaults to None.
            test_transform (None | list[torch.nn.Module], optional): Transformations for test data.
                Defaults to None.
        """
        super().__init__()

        self.sample_dir = sample_dir
        self.topo_dir = topo_dir

        with open(literature_json) as f:
            lit_data = json.load(f)

        self.train_data = lit_data["train"]
        self.val_data = lit_data["val"]
        self.test_data = lit_data["test"]

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

        with open(experiment_json) as f:
            self.exp_data = json.load(f)

    def setup(self, stage: None | str = None) -> None:
        """Prepares the data for training, validation, and testing."""
        self.train_dataset = GeoGNNDataset(
            self.train_data,
            self.sample_dir,
            self.topo_dir,
            self.train_transform,
        )
        self.validation_dataset = GeoGNNDataset(
            self.val_data,
            self.sample_dir,
            self.topo_dir,
            self.val_transform,
        )
        self.test_dataset = GeoGNNDataset(
            self.test_data,
            self.sample_dir,
            self.topo_dir,
            self.test_transform,
        )
        self.exp_dataset = GeoGNNDataset(
            self.exp_data,
            self.sample_dir,
            self.topo_dir,
            self.test_transform,
        )

    def train_dataloader(self) -> DataLoader:
        """Returns the training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Returns the validation dataloader."""
        return DataLoader(
            self.validation_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Returns the train, validation, and test dataloader."""
        return (
            DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
            DataLoader(
                self.validation_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
            DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
        )

    def predict_dataloader(self) -> tuple[DataLoader, DataLoader]:
        """Returns the test and experimental dataloader."""
        return (
            DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
            DataLoader(
                self.exp_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
        )


class GNNFFEncoder(GNNFF):
    """GNNFF encoder that exposes per-atom hidden representations.

    Subclasses :class:`torch_geometric.nn.models.GNNFF` and replaces the
    forward pass so that the node/edge message-passing stack is returned as
    per-atom node embeddings, without the direct-force readout head. This lets
    downstream pooling and MLPs operate on the learned per-atom features
    directly, repurposing GNNFF (originally a direct force-field architecture)
    as a scalar-property encoder.

    Note: the base GNNFF embeds atomic numbers with ``Embedding(95, ...)``, so
    atomic numbers must be < 95. This covers the organic/transition-metal
    catalysts in Libra-ML but would index-error on heavier elements.
    """

    def __init__(
        self,
        hidden_node_channels: int = 128,
        hidden_edge_channels: int = 128,
        num_layers: int = 6,
        cutoff: float = 5.0,
        max_num_neighbors: int = 32,
        data_aug_interaction_layers: bool = False,
    ) -> None:
        """Initialize the GNNFF encoder.

        Args:
            hidden_node_channels (int, optional): Hidden node embedding size.
                This is the per-atom feature width returned by the encoder.
                Defaults to 128.
            hidden_edge_channels (int, optional): Hidden edge embedding size.
                Defaults to 128.
            num_layers (int, optional): Number of node/edge message-passing
                blocks. Defaults to 6.
            cutoff (float, optional): Cutoff distance for interatomic
                interactions. Defaults to 5.0.
            max_num_neighbors (int, optional): The maximum number of neighbors
                to collect for each node within the cutoff distance.
                Defaults to 32.
            data_aug_interaction_layers (bool, optional): If True, additive
                Gaussian noise is injected into the node embeddings before each
                message-passing block as a regularizer (mirrors the SchNet
                wrapper). Defaults to False.
        """
        super().__init__(
            hidden_node_channels=hidden_node_channels,
            hidden_edge_channels=hidden_edge_channels,
            num_layers=num_layers,
            cutoff=cutoff,
            max_num_neighbors=max_num_neighbors,
        )

        # The base GNNFF defines a direct-force readout (force_predictor) that
        # maps the final edge embeddings to per-atom force vectors. We return
        # per-atom node features and let GeoGNN handle pooling, so this head
        # goes unused. Leaving it in place causes DDP to error because its
        # parameters never receive gradients.
        del self.force_predictor

        # The block loop interleaves node and edge updates: edge block k only
        # feeds node block k+1. Since we return the node embeddings (not the
        # force readout, which consumed the final edge embedding), the last
        # edge block's output is never used and its parameters would receive no
        # gradient -- another DDP hazard. Drop it so the encoder keeps
        # ``num_layers`` node blocks and ``num_layers - 1`` edge blocks.
        from torch.nn import ModuleList

        self.edge_blocks = ModuleList(list(self.edge_blocks)[:-1])

        self.data_aug_interaction_layers = data_aug_interaction_layers

    def reset_parameters(self) -> None:
        """Reset only the parameters that still exist on this encoder."""
        from torch_geometric.nn.inits import reset

        reset(self.node_emb)
        self.edge_emb.reset_parameters()
        for node_block in self.node_blocks:
            node_block.reset_parameters()
        for edge_block in self.edge_blocks:
            edge_block.reset_parameters()

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the GNNFF stack and return per-atom embeddings.

        Mirrors :meth:`torch_geometric.nn.models.GNNFF.forward` up to the final
        message-passing block, then returns the per-atom node embeddings
        instead of running the direct-force readout.

        Args:
            z (torch.Tensor): Atomic number of each atom with shape :obj:`[num_atoms]`.
            pos (torch.Tensor): Coordinates of each atom with shape :obj:`[num_atoms, 3]`.
            batch (torch.Tensor, optional): Batch indices assigning each atom to a
                separate molecule with shape :obj:`[num_atoms]`. Defaults to :obj:`None`.

        Returns:
            torch.Tensor: Per-atom embeddings with shape
            :obj:`[num_atoms, hidden_node_channels]`.
        """
        batch = torch.zeros_like(z) if batch is None else batch

        edge_index = radius_graph(
            pos, r=self.cutoff, batch=batch, max_num_neighbors=self.max_num_neighbors
        )

        i, j, idx_i, idx_j, idx_k, idx_kj, idx_ji = triplets(edge_index, num_nodes=z.size(0))

        # Interatomic distances feed the Gaussian edge expansion.
        dist = (pos[i] - pos[j]).pow(2).sum(dim=-1).sqrt()

        # Embedding blocks.
        node_emb = self.node_emb(z)
        edge_emb = self.edge_emb(dist)

        # Message-passing blocks. Each edge block feeds the next node block, so
        # the final node block runs without a trailing edge update (see
        # __init__: the last edge block is dropped).
        for k, node_block in enumerate(self.node_blocks):
            if self.data_aug_interaction_layers:
                noise = torch.normal(mean=0.0, std=0.025, size=node_emb.shape, device=node_emb.device)
                noise = torch.clamp(noise, min=-0.1, max=0.1)
                node_emb = node_emb + noise
            node_emb = node_block(node_emb, edge_emb, i)
            if k < len(self.edge_blocks):
                edge_emb = self.edge_blocks[k](
                    node_emb, edge_emb, i, j, idx_i, idx_j, idx_k, idx_ji, idx_kj
                )

        return node_emb


class MLP(torch.nn.Module):
    """Multi-layer perceptron used as the final output layer of the model."""

    def __init__(
        self,
        input_dim: int = 132,
        output_dim: int = 1,
        dropout: float = 0.2,
        act: str = "swish",
    ) -> None:
        """Initializes the MLP.

        Args:
            input_dim (int): The dimension of the input features. Default is 132.
            output_dim (int): The dimension of the output features. Default is 1.
            dropout (float): The dropout rate. Default is 0.5.
            act (str): The activation function to use. Default is "swish".
        """
        super().__init__()

        self.fc1 = torch.nn.Linear(input_dim, input_dim // 2)
        self.act_1 = activation_resolver(act)
        self.dropout_1 = torch.nn.Dropout(dropout)

        self.fc2 = torch.nn.Linear(input_dim // 2, input_dim // 2)
        self.act_2 = activation_resolver(act)
        self.dropout_2 = torch.nn.Dropout(dropout)

        self.fc3 = torch.nn.Linear(input_dim // 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP."""
        x = self.fc1(x)
        x = self.act_1(x)
        x = self.dropout_1(x)

        x = self.fc2(x)
        x = self.act_2(x)
        x = self.dropout_2(x)

        x = self.fc3(x)
        return x


class GeoGNN(L.LightningModule):
    """LightningModule for Geometric Graph Neural Networks."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        scheduler_patience: int = 5,
        readout: str = "sum",
        mlp_input_dim: int = 132,
        mlp_output_dim: int = 1,
        mlp_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initializes the GeoGNN module with GNNFF and an MLP.

        Args:
            learning_rate (float, optional): Learning rate for the optimizer. Defaults to 1e-3.
            scheduler_patience (int, optional): Patience for the learning rate scheduler. Defaults to 5.
            readout (str, optional): Graph readout method. Must be one of
                "sum", "mean", "max", "SAG", or "ASA". Defaults to "sum".
            mlp_input_dim (int, optional): Input dimension for the MLP. This should match
                the dimension of graph embeddings + reaction conditions. Defaults to 132
                (128 GNNFF hidden node channels + 4 reaction conditions).
            mlp_output_dim (int, optional): Output dimension for the MLP. Defaults to 1.
            mlp_dropout (float, optional): Dropout rate for the MLP. Defaults to 0.0.
            **kwargs: Additional arguments to pass to :class:`GNNFFEncoder`.
        """
        super().__init__()

        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.scheduler_patience = scheduler_patience

        self.gnn = GNNFFEncoder(
            hidden_node_channels=128,
            hidden_edge_channels=128,
            num_layers=6,
            cutoff=5.0,
            max_num_neighbors=32,
            **kwargs,
        )

        # Set the readout method
        if readout == "SAG":
            self.readout = pool.SAGPooling(mlp_input_dim, nonlinearity="swish")
        if readout == "ASA":
            self.readout = pool.ASAPooling(mlp_input_dim)
        if readout == "sum":
            self.readout = "sum"
        if readout == "mean":
            self.readout = "mean"
        if readout == "max":
            self.readout = "max"

        # Initialize the MLP
        self.mlp = MLP(input_dim=mlp_input_dim, output_dim=mlp_output_dim, dropout=mlp_dropout)

        self.loss = torch.nn.MSELoss()
        self.mae = torch.nn.L1Loss()
        self.r2 = R2Score()

    def forward(self, data: Data, mode: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the model.

        Args:
            data (Data): PyTorch Geometric Data object containing the graph data.
            mode (str | None, optional): The mode of operation ('train', 'val', 'test', 'predict').
                This can be used to modify behavior during different phases. Defaults to None.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - logits: The predicted values
                - y: The true target values
        """
        z, pos, y, batch, edge_index, rxn_conds = (
            data.z,
            data.pos,
            data.y,
            data.batch,
            data.edge_index,
            data.rxn_conds,
        )

        # Get per-atom embeddings (GNNFF builds its own radius graph internally).
        P = self.gnn(z=z, pos=pos, batch=batch)

        if self.readout == "sum":
            graph_embeddings = pool.global_add_pool(P, batch)

        if self.readout == "mean":
            graph_embeddings = pool.global_mean_pool(P, batch)

        if self.readout == "max":
            graph_embeddings = pool.global_max_pool(P, batch)

        if isinstance(self.readout, pool.SAGPooling):
            P, _, _, new_batch, _, _ = self.readout(x=P, edge_index=edge_index, batch=batch)
            graph_embeddings = pool.global_add_pool(P, new_batch)

        if isinstance(self.readout, pool.ASAPooling):
            P, _, _, new_batch, _ = self.readout(x=P, edge_index=edge_index, batch=batch)
            graph_embeddings = pool.global_add_pool(P, new_batch)

        # Pass the graph embeddings through the MLP
        embedding = torch.cat([graph_embeddings, rxn_conds], dim=-1)

        logits = self.mlp(embedding)

        return logits.squeeze(), y

    def training_step(self, batch: Data, batch_idx: int) -> torch.Tensor:
        """Training step.

        Args:
            batch (Data): Batch of data for training.
            batch_idx (int): Index of the batch.

        Returns:
            torch.Tensor: The calculated loss.
        """
        logits, y = self.forward(batch, mode="train")
        loss = self.loss(logits, y)
        self.log("train_loss", loss, batch_size=len(batch), sync_dist=True)
        return loss

    def validation_step(self, batch: Data, batch_idx: int) -> None:
        """Validation step.

        Args:
            batch (Data): Batch of data for validation.
            batch_idx (int): Index of the batch.
        """
        logits, y = self.forward(batch, mode="val")
        loss = self.loss(logits, y)
        self.log("val_loss", loss, prog_bar=True, batch_size=len(batch), sync_dist=True)

    def modified_forward(self, batch: Data, batch_idx: int, dataloader_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the logits, and true values.

        Args:
            batch (Data): Batch of data.
            batch_idx (int): Index of the batch.
            dataloader_idx (int): Index of the dataloader.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - logits: The predicted values
                - y: The true target values
        """
        logits, y = self.forward(batch, mode="test")
        return logits, y

    def test_step(self, batch: Data, batch_idx: int, dataloader_idx: int) -> torch.Tensor:
        """Test step. Calculates and returns MSE loss.

        Args:
            batch (Data): Batch of data for testing.
            batch_idx (int): Index of the batch.
            dataloader_idx (int): Index of the dataloader.

        Returns:
            torch.Tensor: The calculated MSE loss.
        """
        logits, y = self.forward(batch, mode="test")
        if logits.dim() == 0:
            logits = logits.unsqueeze(0)
        loss = self.loss(logits, y)
        self.log("test_loss", loss, batch_size=len(batch), sync_dist=True)
        return loss

    def test_step_mae(self, batch: Data, batch_idx: int, dataloader_idx: int) -> torch.Tensor:
        """Test step. Calculates and returns MAE loss.

        Args:
            batch (Data): Batch of data for testing.
            batch_idx (int): Index of the batch.
            dataloader_idx (int): Index of the dataloader.

        Returns:
            torch.Tensor: The calculated MAE loss.
        """
        logits, y = self.forward(batch, mode="test")
        if logits.dim() == 0:
            logits = logits.unsqueeze(0)
        loss = self.mae(logits, y)
        return loss

    def test_step_r2(self, batch: Data, batch_idx: int, dataloader_idx: int) -> torch.Tensor:
        """Test step. Calculates and returns R² score.

        Args:
            batch (Data): Batch of data for testing.
            batch_idx (int): Index of the batch.
            dataloader_idx (int): Index of the dataloader.

        Returns:
            torch.Tensor: The calculated R² score.
        """
        logits, y = self.forward(batch, mode="test")
        if logits.dim() == 0:
            logits = logits.unsqueeze(0)
        loss = self.r2(logits, y)
        return loss

    def predict_step(self, data: Data, batch_idx: int, dataloader_idx: int) -> torch.Tensor:
        """Prediction step. Returns the model predictions.

        Args:
            data (Data): Batch of data for prediction.
            batch_idx (int): Index of the batch.
            dataloader_idx (int): Index of the dataloader.

        Returns:
            torch.Tensor: The model predictions.
        """
        logits, _ = self(data, mode="predict")
        return logits

    def configure_optimizers(self) -> dict:
        """Configures the optimizer and learning rate scheduler for training.

        Returns:
            dict: A dictionary containing the optimizer, scheduler and monitored metric.
        """
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, amsgrad=True, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.75, patience=self.scheduler_patience
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_loss",
        }
