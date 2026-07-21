"""Script for training GemNet on geometric GNN datasets for use in Libra-ML.

This includes dataset loading, model architecture, and training utilities. The GemNet
encoder is the reference PyTorch implementation of GemNet-T by Gasteiger et al.
(https://github.com/TUM-DAML/gemnet_pytorch), vendored under ``gemnet_model/`` (MIT
License; see ``GEMNET_LICENSE``). PyTorch Geometric does not ship GemNet, so unlike the
SchNet/ViSNet encoders in this sweep the model code is bundled directly rather than
imported from :mod:`torch_geometric`.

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
from torch_geometric.nn import pool
from torch_geometric.nn.resolver import activation_resolver
from torchmetrics import R2Score

from gemnet_graph import build_triplet_inputs  # type: ignore
from gemnet_model.gemnet import GemNet  # type: ignore

# Path to the precomputed GemNet scaling factors (shared across all GemNet variants).
# Resolved relative to this file so it works regardless of the current directory.
SCALE_FILE = str(Path(__file__).parent / "scaling_factors.json")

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


class GemNetEncoder(GemNet):
    """GemNet-T encoder that exposes per-atom hidden representations.

    Subclasses the vendored :class:`gemnet_model.gemnet.GemNet` (triplets-only variant)
    and replaces the forward pass so that the per-atom embedding ``h`` produced by the
    embedding + interaction stack is returned directly, without the output blocks,
    per-molecule energy reduction, or force computation. This lets downstream pooling
    and MLPs operate on the learned per-atom features, mirroring the SchNet/ViSNet
    encoders used elsewhere in this sweep.

    The neighbour graph and triplet indices are constructed on the fly from atom
    positions via :func:`gemnet_graph.build_triplet_inputs`, so the encoder takes the
    same ``(z, pos, batch)`` signature as the other encoders.
    """

    def __init__(
        self,
        emb_size_atom: int = 128,
        emb_size_edge: int = 128,
        num_blocks: int = 4,
        num_spherical: int = 7,
        num_radial: int = 6,
        emb_size_trip: int = 64,
        emb_size_rbf: int = 16,
        emb_size_cbf: int = 16,
        emb_size_bil_trip: int = 64,
        num_before_skip: int = 1,
        num_after_skip: int = 1,
        num_concat: int = 1,
        num_atom: int = 2,
        cutoff: float = 5.0,
        envelope_exponent: int = 5,
        activation: str = "swish",
        scale_file: str | None = SCALE_FILE,
    ) -> None:
        """Initialize the GemNet-T encoder.

        Defaults follow the reference ``config.yaml`` of the GemNet repository, which
        is also the configuration the bundled ``scaling_factors.json`` was fit for. In
        particular ``num_blocks=4`` is required for the precomputed scaling factors
        (named ``TripInteraction_{1..4}_*`` / ``AtomUpdate_{1..4}_*``) to apply.

        Args:
            emb_size_atom (int, optional): Per-atom embedding size (the dimension of
                the returned features). Defaults to 128.
            emb_size_edge (int, optional): Edge embedding size. Defaults to 128.
            num_blocks (int, optional): Number of stacked interaction blocks.
                Defaults to 4.
            num_spherical (int, optional): Spherical-basis frequency count. Defaults to 7.
            num_radial (int, optional): Radial-basis frequency count. Defaults to 6.
            emb_size_trip (int, optional): Down-projected size in the triplet block.
                Defaults to 64.
            emb_size_rbf (int, optional): Radial-basis embedding size. Defaults to 16.
            emb_size_cbf (int, optional): Circular-basis embedding size. Defaults to 16.
            emb_size_bil_trip (int, optional): Triplet bilinear-layer size. Defaults to 64.
            num_before_skip (int, optional): Residual blocks before the skip
                connection. Defaults to 1.
            num_after_skip (int, optional): Residual blocks after the skip connection.
                Defaults to 1.
            num_concat (int, optional): Residual blocks after concatenation. Defaults to 1.
            num_atom (int, optional): Residual blocks in the atom-update block.
                Defaults to 2.
            cutoff (float, optional): Edge cutoff distance in Angstrom. Defaults to 5.0.
            envelope_exponent (int, optional): Envelope-function exponent controlling
                the smooth cutoff. Defaults to 5.
            activation (str, optional): Activation function. Defaults to "swish".
            scale_file (str | None, optional): Path to the GemNet scaling-factor JSON.
                Defaults to the bundled ``scaling_factors.json``.
        """
        super().__init__(
            num_spherical=num_spherical,
            num_radial=num_radial,
            num_blocks=num_blocks,
            emb_size_atom=emb_size_atom,
            emb_size_edge=emb_size_edge,
            emb_size_trip=emb_size_trip,
            emb_size_quad=0,
            emb_size_rbf=emb_size_rbf,
            emb_size_cbf=emb_size_cbf,
            emb_size_sbf=0,
            emb_size_bil_quad=0,
            emb_size_bil_trip=emb_size_bil_trip,
            num_before_skip=num_before_skip,
            num_after_skip=num_after_skip,
            num_concat=num_concat,
            num_atom=num_atom,
            triplets_only=True,
            num_targets=1,
            direct_forces=False,
            cutoff=cutoff,
            int_cutoff=cutoff,
            envelope_exponent=envelope_exponent,
            extensive=True,
            activation=activation,
            scale_file=scale_file,
            name="gemnet",
        )

        self.cutoff = cutoff

        # The base GemNet defines output blocks and a shared rbf->out projection that
        # produce the per-atom/per-graph energy and forces. We return per-atom
        # embeddings and let GeoGNN handle pooling, so these go unused. Leaving them in
        # place causes DDP to error because their parameters never receive gradients.
        del self.out_blocks
        del self.mlp_rbf_out

        # Within each interaction block, the edge-update tail (concat_layer + residual_m)
        # only feeds the block's *output* edge embedding ``m``. Since we return the
        # per-atom embedding ``h`` (computed by the atom-update step, before this tail),
        # the final block's ``m`` is discarded and these parameters never receive a
        # gradient. Freeze them so they neither waste optimizer state nor trip DDP's
        # unused-parameter check. Earlier blocks' tails remain trainable because their
        # ``m`` feeds the next block.
        last_block = self.int_blocks[self.num_blocks - 1]
        for param in last_block.concat_layer.parameters():
            param.requires_grad_(False)
        for param in last_block.residual_m.parameters():
            param.requires_grad_(False)

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the GemNet-T stack and return per-atom embeddings.

        Args:
            z (torch.Tensor): Atomic number of each atom with shape :obj:`[num_atoms]`.
            pos (torch.Tensor): Coordinates of each atom with shape :obj:`[num_atoms, 3]`.
            batch (torch.Tensor, optional): Batch indices assigning each atom to a
                separate molecule with shape :obj:`[num_atoms]`. Defaults to :obj:`None`.

        Returns:
            torch.Tensor: Per-atom embeddings with shape :obj:`[num_atoms, emb_size_atom]`.
        """
        batch = torch.zeros_like(z) if batch is None else batch

        # Build the GemNet neighbour/triplet indices from atom positions.
        idx = build_triplet_inputs(z, pos, batch, self.cutoff)
        id_c, id_a = idx["id_c"], idx["id_a"]
        id_swap = idx["id_swap"]
        id3_expand_ba, id3_reduce_ca = idx["id3_expand_ba"], idx["id3_reduce_ca"]
        Kidx3 = idx["Kidx3"]

        # Distances and triplet angles.
        D_ca, _ = self.calculate_interatomic_vectors(pos, id_c, id_a)
        rbf = self.rbf_basis(D_ca)
        angles3_cab = self.calculate_angles3(pos, id_c, id_a, id3_reduce_ca, id3_expand_ba)
        cbf3 = self.cbf_basis3(D_ca, angles3_cab, id3_reduce_ca, Kidx3)

        # Embedding block.
        h = self.atom_emb(z)
        m = self.edge_emb(h, rbf, id_c, id_a)

        # Shared down-projections.
        rbf3 = self.mlp_rbf3(rbf)
        cbf3 = self.mlp_cbf3(cbf3)
        rbf_h = self.mlp_rbf_h(rbf)

        # Interaction blocks (triplets-only ignores the quadruplet kwargs).
        for i in range(self.num_blocks):
            h, m = self.int_blocks[i](
                h=h,
                m=m,
                rbf4=None,
                cbf4=None,
                sbf4=None,
                Kidx4=None,
                rbf3=rbf3,
                cbf3=cbf3,
                Kidx3=Kidx3,
                id_swap=id_swap,
                id3_expand_ba=id3_expand_ba,
                id3_reduce_ca=id3_reduce_ca,
                id4_reduce_ca=None,
                id4_expand_intm_db=None,
                id4_expand_abd=None,
                rbf_h=rbf_h,
                id_c=id_c,
                id_a=id_a,
            )

        return h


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
        """Initializes the GeoGNN module with GemNet and an MLP.

        Args:
            learning_rate (float, optional): Learning rate for the optimizer. Defaults to 1e-3.
            scheduler_patience (int, optional): Patience for the learning rate scheduler. Defaults to 5.
            readout (str, optional): Graph readout method. Must be one of
                "sum", "mean", "max", "SAG", or "ASA". Defaults to "sum".
            mlp_input_dim (int, optional): Input dimension for the MLP. This should match
                the dimension of graph embeddings + reaction conditions. Defaults to 132
                (128 GemNet atom-embedding channels + 4 reaction conditions).
            mlp_output_dim (int, optional): Output dimension for the MLP. Defaults to 1.
            mlp_dropout (float, optional): Dropout rate for the MLP. Defaults to 0.0.
            **kwargs: Additional arguments to pass to :class:`GemNetEncoder`.
        """
        super().__init__()

        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.scheduler_patience = scheduler_patience

        self.gnn = GemNetEncoder(
            emb_size_atom=128,
            emb_size_edge=128,
            num_blocks=4,
            cutoff=5.0,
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

        # Get per-atom embeddings (GemNet builds its own radius graph internally).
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
