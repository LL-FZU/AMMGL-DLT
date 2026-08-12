from typing import List, Tuple, Optional

import numpy as np

import pandas as pd


try:

    from rdkit import Chem

    from rdkit.Chem import MACCSkeys

    from rdkit import DataStructs

except Exception as e:

    raise ImportError(
        "需要安装 RDKit。conda install -c conda-forge rdkit 或 pip install rdkit-pypi"
    )


def mol_from_smiles(smi: str) -> Optional["Chem.Mol"]:

    if not isinstance(smi, str) or not smi.strip():

        return None

    mol = Chem.MolFromSmiles(smi)

    if mol is None:

        return None

    Chem.Kekulize(mol, clearAromaticFlags=False)

    return mol


def maccs_bits(mol: "Chem.Mol", drop_first: bool = True) -> np.ndarray:

    fp = MACCSkeys.GenMACCSKeys(mol)

    arr = np.zeros((fp.GetNumBits(),), dtype=np.int32)

    DataStructs.ConvertToNumpyArray(fp, arr)

    if drop_first and arr.shape[0] == 167:

        arr = arr[1:]

    return arr.astype(np.float32, copy=False)


def df_to_maccs(
    df: pd.DataFrame,
    smiles_col: str = "Isomeric_SMILES",
    name_col: str = "Drug",
    drop_first: bool = True,
) -> Tuple[List[str], np.ndarray]:

    names_raw = (
        df[name_col].astype(str).tolist()
        if name_col in df.columns
        else [str(i) for i in range(len(df))]
    )

    smiles_raw = df[smiles_col].fillna("").astype(str).tolist()

    names, mats = [], []

    bad = []

    for n, s in zip(names_raw, smiles_raw):

        mol = mol_from_smiles(s)

        if mol is None:

            bad.append(n)

            continue

        N = mol.GetNumAtoms()

        if N == 0:

            bad.append(n)

            continue

        bits = maccs_bits(mol, drop_first=drop_first)

        names.append(n)

        mats.append(bits)

    if bad:

        print(f"Warning: 无法解析的 SMILES 共 {len(bad)} 条，将被跳过。如需排查：", bad[:8])

    if not mats:

        raise ValueError("没有成功解析任何 MACCS 指纹，请检查 SMILES 列")

    X = np.vstack(mats).astype(np.float32)

    return names, X
