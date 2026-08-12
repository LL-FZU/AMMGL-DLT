"""Build molecular graph tensors from SMILES strings."""
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import torch

# --- RDKit 解析 ---
try:
    from rdkit import Chem
    from rdkit.Chem import rdchem
except Exception as e:
    raise ImportError("需要安装 RDKit。建议：conda install -c conda-forge rdkit 或 pip install rdkit-pypi")

# 常见元素表（one-hot）；未知元素 → 'Other'
ATOM_LIST = [
    'C','N','O','S','F','P','Cl','Br','I','B','Si','Se','As','Na','K','Ca','Mg','Fe','Cu','Zn'
]
# ATOM_LIST = [
#     'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As',
#     'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se',
#     'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr',
#     'Pt', 'Hg', 'Pb'
# ]

HYB_LIST = [rdchem.HybridizationType.SP, rdchem.HybridizationType.SP2,
            rdchem.HybridizationType.SP3, rdchem.HybridizationType.SP3D,
            rdchem.HybridizationType.SP3D2]


def one_hot(idx: int, size: int) -> List[int]:
    v = [0]*size
    if 0 <= idx < size:
        v[idx] = 1
    return v


def atom_features(atom: 'rdchem.Atom') -> List[float]:
    sym = atom.GetSymbol()
    sym_idx = ATOM_LIST.index(sym) if sym in ATOM_LIST else -1
    f_sym = one_hot(sym_idx, len(ATOM_LIST)) + ([1] if sym_idx < 0 else [0])  # +Other

    degree = atom.GetDegree()
    f_degree = one_hot(min(degree, 5), 6)  # 0..5

    formal = atom.GetFormalCharge()  # 通常在 -2..+2
    formal = int(max(-2, min(2, formal)))
    f_charge = one_hot(formal + 2, 5)  # -2..+2 → 0..4

    hyb = atom.GetHybridization()
    hyb_idx = HYB_LIST.index(hyb) if hyb in HYB_LIST else -1
    f_hyb = one_hot(hyb_idx, len(HYB_LIST)) + ([1] if hyb_idx < 0 else [0])

    f_arom = [1 if atom.GetIsAromatic() else 0]
    f_chiral = [1 if atom.HasProp('_ChiralityPossible') else 0]
    f_hcount = [int(atom.GetTotalNumHs(includeNeighbors=True))]

    return f_sym + f_degree + f_charge + f_hyb + f_arom + f_chiral + f_hcount


def bond_to_weight(bond: 'rdchem.Bond') -> float:
    btype = bond.GetBondType()
    if btype == rdchem.BondType.SINGLE:
        return 1.0
    if btype == rdchem.BondType.DOUBLE:
        return 2.0
    if btype == rdchem.BondType.TRIPLE:
        return 3.0
    if btype == rdchem.BondType.AROMATIC:
        return 1.5
    return 1.0


@dataclass
class MolGraph:
    name: str
    x: torch.Tensor         # [N, F] 原子特征
    A: torch.Tensor         # [N, N] 加权邻接（含自环）
    mask: torch.Tensor      # [N] 全 1（兼容后续可能的 padding）


class MolGraphBuilder:
    def __init__(self, add_self_loop: bool = True, norm: str = 'sym'):
        self.add_self_loop = add_self_loop
        assert norm in {'none','sym','rw'}
        self.norm = norm

    def mol_from_smiles(self, smi: str) -> Optional['rdchem.Mol']:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.Kekulize(mol, clearAromaticFlags=False)
        return mol

    def build_graph(self, name: str, smi: str) -> Optional[MolGraph]:
        mol = self.mol_from_smiles(smi)
        if mol is None:
            return None
        N = mol.GetNumAtoms()
        if N == 0:
            return None

        feats = [atom_features(mol.GetAtomWithIdx(i)) for i in range(N)]
        X = torch.tensor(np.asarray(feats, dtype=np.float32))  # [N,F]

        A = torch.zeros((N, N), dtype=torch.float32)
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            w = bond_to_weight(bond)
            A[i, j] = w
            A[j, i] = w
        if self.add_self_loop:
            A += torch.eye(N, dtype=torch.float32)

        # 归一化
        if self.norm != 'none':
            deg = A.sum(1)
            if self.norm == 'sym':
                d_inv_sqrt = torch.pow(torch.clamp(deg, min=1e-8), -0.5)
                D_hat = torch.diag(d_inv_sqrt)
                A = D_hat @ A @ D_hat
            else:  # random-walk
                d_inv = torch.pow(torch.clamp(deg, min=1e-8), -1.0)
                D_inv = torch.diag(d_inv)
                A = D_inv @ A

        mask = torch.ones(N, dtype=torch.float32)
        return MolGraph(name=name, x=X, A=A, mask=mask)


def load_graphs_from_csv(csv_path: str, smiles_col: str = 'Isomeric_SMILES', name_col: str = 'Drug',
                         add_self_loop: bool = True, norm: str = 'sym') -> List[MolGraph]:
    df = pd.read_csv(csv_path)
    names = df[name_col].astype(str).tolist() if name_col in df.columns else [str(i) for i in range(len(df))]
    smiles = df[smiles_col].fillna('').astype(str).tolist()

    builder = MolGraphBuilder(add_self_loop=add_self_loop, norm=norm)
    graphs = []
    bad = []
    for n, s in zip(names, smiles):
        g = builder.build_graph(n, s)
        if g is None:
            bad.append(n)
        else:
            graphs.append(g)
    if bad:
        print(f"Warning: 无法解析的 SMILES 共 {len(bad)} 条，将被跳过。如需排查：", bad[:8])
    return graphs