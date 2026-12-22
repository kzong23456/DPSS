"""Optional structural preprocessing for an already assigned ligand chain."""
import hashlib

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds


def mol_graph(mol: Chem.Mol):
    import networkx as nx

    value = nx.Graph()
    for atom in mol.GetAtoms():
        value.add_node(atom.GetIdx(), element=atom.GetSymbol().title())
    value.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds())
    return value


def graph_assignment(template: Chem.Mol, coordinate_mol: Chem.Mol) -> dict[int, int]:
    import networkx as nx

    reference = Chem.Mol(template)
    Chem.AssignStereochemistry(reference, cleanIt=True, force=True)
    expected = dict(Chem.FindMolChiralCenters(reference, includeUnassigned=False, useLegacyImplementation=False))
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        mol_graph(template), mol_graph(coordinate_mol),
        node_match=lambda lhs, rhs: lhs["element"] == rhs["element"],
    )
    best: dict[int, int] | None = None
    best_score = -1
    conformer = coordinate_mol.GetConformer(0) if coordinate_mol.GetNumConformers() else None
    coords = None if conformer is None else np.asarray([
        [conformer.GetAtomPosition(i).x, conformer.GetAtomPosition(i).y, conformer.GetAtomPosition(i).z]
        for i in range(coordinate_mol.GetNumAtoms())
    ])
    for number, assignment in enumerate(matcher.isomorphisms_iter()):
        if best is None:
            best = assignment
        if not expected or conformer is None:
            return assignment
        assert coords is not None
        trial = mapped_template_from_assignment(template, coords, assignment)
        Chem.RemoveStereochemistry(trial)
        Chem.AssignAtomChiralTagsFromStructure(trial, confId=0, replaceExistingTags=True)
        Chem.AssignStereochemistry(trial, cleanIt=True, force=True)
        observed = dict(Chem.FindMolChiralCenters(trial, includeUnassigned=False, useLegacyImplementation=False))
        score = sum(observed.get(atom_idx) == label for atom_idx, label in expected.items())
        if score > best_score:
            best, best_score = assignment, score
        if score == len(expected) or number >= 1023:
            break
    if best is None:
        raise ValueError("prediction_graph_not_isomorphic_to_input_ligand")
    return best


def mapped_template_from_assignment(template: Chem.Mol, pred_coords: np.ndarray, assignment: dict[int, int]) -> Chem.Mol:
    mapped = Chem.Mol(template)
    mapped.RemoveAllConformers()
    mapped_conf = Chem.Conformer(mapped.GetNumAtoms())
    for template_idx, predicted_idx in assignment.items():
        mapped_conf.SetAtomPosition(template_idx, tuple(float(x) for x in pred_coords[predicted_idx]))
    mapped.AddConformer(mapped_conf)
    return mapped


def map_explicit_prediction_graph(template: Chem.Mol, prediction: Chem.Mol) -> Chem.Mol:
    template = Chem.RemoveHs(template, sanitize=False)
    prediction = Chem.RemoveHs(prediction, sanitize=False)
    assignment = graph_assignment(template, prediction)
    conf = prediction.GetConformer(0)
    coords = np.asarray([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(prediction.GetNumAtoms())])
    return mapped_template_from_assignment(template, coords, assignment)


def coordinate_graph_assignment(template: Chem.Mol, pred_elements: list[str], pred_coords: np.ndarray) -> dict[int, int]:
    """Infer adjacency across a fixed grid. Success requires exact element-labelled graph isomorphism."""

    template = Chem.RemoveHs(template, sanitize=False)
    if template.GetNumAtoms() != len(pred_elements):
        raise ValueError(f"atom_count_mismatch:{template.GetNumAtoms()}!={len(pred_elements)}")
    for use_vdw, cov_factor in [(False, 1.3)] + [(True, x) for x in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5)]:
        coordinate_rw = Chem.RWMol()
        for element in pred_elements:
            coordinate_rw.AddAtom(Chem.Atom(str(element).title()))
        coordinate_mol = coordinate_rw.GetMol()
        conf = Chem.Conformer(len(pred_elements))
        for i, xyz in enumerate(pred_coords):
            conf.SetAtomPosition(i, tuple(float(x) for x in xyz))
        coordinate_mol.AddConformer(conf)
        try:
            rdDetermineBonds.DetermineConnectivity(coordinate_mol, useVdw=use_vdw, covFactor=cov_factor)
            return graph_assignment(template, coordinate_mol)
        except Exception:
            continue
    raise ValueError("coordinate_graph_not_isomorphic_to_input_ligand_across_grid")


def map_coordinates_by_graph(template: Chem.Mol, pred_elements: list[str], pred_coords: np.ndarray) -> Chem.Mol:
    assignment = coordinate_graph_assignment(template, pred_elements, pred_coords)
    return mapped_template_from_assignment(template, pred_coords, assignment)


def specified_tetrahedral_chirality(template: Chem.Mol, predicted: Chem.Mol) -> tuple[bool, int]:
    """Compare only stereocentres explicitly specified by ligand_smiles."""

    reference = Chem.Mol(template)
    Chem.AssignStereochemistry(reference, cleanIt=True, force=True)
    observed = Chem.Mol(predicted)
    for atom in observed.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if atom.HasProp("_CIPCode"):
            atom.ClearProp("_CIPCode")
    Chem.AssignAtomChiralTagsFromStructure(observed, confId=0, replaceExistingTags=True)
    Chem.AssignStereochemistry(observed, cleanIt=True, force=True)
    specified = [
        atom.GetIdx() for atom in reference.GetAtoms()
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    ]
    for index in specified:
        expected = reference.GetAtomWithIdx(index)
        actual = observed.GetAtomWithIdx(index)
        expected_code = expected.GetProp("_CIPCode") if expected.HasProp("_CIPCode") else str(expected.GetChiralTag())
        actual_code = actual.GetProp("_CIPCode") if actual.HasProp("_CIPCode") else str(actual.GetChiralTag())
        if expected_code != actual_code:
            return False, len(specified)
    return True, len(specified)


def template_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid inference-time ligand_smiles")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.Mol(mol)


def independent_reference(smiles: str, external: bool = False) -> Chem.Mol:
    template = template_from_smiles(smiles)
    canonical = Chem.MolToSmiles(template, isomericSmiles=True, canonical=True)
    key = hashlib.sha256((canonical if external else "sanitized-kekulized-v3|" + canonical).encode()).hexdigest()
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError("canonical inference-time ligand graph is invalid")
    with_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(key[:7], 16)
    code = AllChem.EmbedMolecule(with_h, params)
    if code != 0:
        params.useRandomCoords = True
        code = AllChem.EmbedMolecule(with_h, params)
    if code != 0:
        if external:
            AllChem.Compute2DCoords(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            return mol
        raise ValueError("Independent reference embedding failed")
    try:
        AllChem.UFFOptimizeMolecule(with_h, maxIters=200)
    except Exception:
        pass
    result = Chem.RemoveHs(with_h, sanitize=True)
    Chem.AssignStereochemistry(result, cleanIt=True, force=True)
    return result
