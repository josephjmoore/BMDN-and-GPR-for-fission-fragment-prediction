from pathlib import Path

import numpy as np


def endf_float(text):
    """Convert an ENDF number such as '2.530000-2' to a float."""
    text = text.strip()
    if not text:
        return 0.0
    return float(text[0] + text[1:].replace("+", "e+").replace("-", "e-"))


def split_fields(line):
    """Split the first 66 characters into six fields of 11 characters."""
    return [line[i:i + 11] for i in range(0, 66, 11)]


def get_section(path, mf, mt):
    """Return only the lines of one ENDF section, e.g. MF=8, MT=454."""
    lines = []
    with open(path) as file:
        for line in file:
            if line[70:72].strip() == str(mf) and line[72:75].strip() == str(mt):
                lines.append(line)
    return lines


def read_yields(path, mt=454):
    """
    Read every yield table in one file.

    Returns Z and A of the target, and a list of (energy_eV, table).
    Each table row is: product ZA, isomer flag, yield, uncertainty.
    """
    lines = get_section(path, mf=8, mt=mt)

    za = round(endf_float(split_fields(lines[0])[0]))
    Z, A = divmod(za, 1000)

    tables = []
    row = 1
    while row < len(lines):
        header = split_fields(lines[row])
        energy_eV = endf_float(header[0])
        n_values = int(header[4])
        n_products = int(header[5])
        n_lines = (n_values + 5) // 6

        values = []
        for line in lines[row + 1 : row + 1 + n_lines]:
            values.extend(endf_float(field) for field in split_fields(line))

        table = np.array(values[:n_values]).reshape(n_products, 4)
        tables.append((energy_eV, table))
        row += 1 + n_lines

    return Z, A, tables


def mass_yield(table):
    """
    Add up all products with the same mass number.

    Returns three arrays of equal length: masses, yields, uncertainties.
    """
    za = np.rint(table[:, 0]).astype(int)
    Z, A = np.divmod(za, 1000)

    keep = Z >= 20
    A = A[keep]
    product_yields = table[keep, 2]
    product_errors = table[keep, 3]

    masses = np.unique(A)
    yields = np.array([product_yields[A == mass].sum() for mass in masses])
    errors = np.array([np.sqrt((product_errors[A == mass] ** 2).sum()) for mass in masses])
    return masses, yields, errors


def load_mass_excess(path):
    """Read the AME2020 mass table. Returns {(Z, A): mass excess in keV}."""
    mass_excess = {}
    with open(path) as file:
        for line in file:
            try:
                Z = int(line[9:14])
                A = int(line[14:19])
                value = float(line[28:42].replace("#", "."))
            except ValueError:
                continue
            mass_excess[(Z, A)] = value
    return mass_excess

NEUTRON_MASS_EXCESS = 8071.318  # keV

def separation_energy(Z, A, mass_excess):
    """Energy in MeV released when target (Z, A) absorbs a neutron."""
    target = mass_excess[(Z, A)]
    compound = mass_excess[(Z, A + 1)]
    return (target + NEUTRON_MASS_EXCESS - compound) / 1000


def excitation_energy(Z, A, energy_eV, mass_excess):
    """Excitation energy of the compound nucleus in MeV."""
    return energy_eV / 1e6 + separation_energy(Z, A, mass_excess)


def is_isomer(path):
    """True if the target nucleus is in an excited (isomeric) state."""
    lines = get_section(path, mf=1, mt=451)
    return int(split_fields(lines[1])[3]) > 0


def build_curves(folder, mass_excess):
    """Read every file in the folder. Returns one dictionary per yield curve."""
    curves = []
    for path in sorted(folder.glob("*.dat")):
        if is_isomer(path):
            print("Skipping isomer:", path.name)
            continue

        Z, A, tables = read_yields(path)
        for energy_eV, table in tables:
            masses, yields, errors = mass_yield(table)
            curves.append({
                "Z": Z,
                "A": A,
                "energy_eV": energy_eV,
                "excitation": excitation_energy(Z, A, energy_eV, mass_excess),
                "masses": masses,
                "yields": yields,
                "errors": errors,
                "file": path.name,
            })
    return curves


def save_curves(curves, path):
    """Join the curves end to end and save them in one .npz file."""
    lengths = [len(curve["masses"]) for curve in curves]
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    np.savez_compressed(
        path,
        target_Z=np.array([curve["Z"] for curve in curves]),
        target_A=np.array([curve["A"] for curve in curves]),
        incident_energy_eV=np.array([curve["energy_eV"] for curve in curves]),
        excitation_energy_MeV=np.array([curve["excitation"] for curve in curves]),
        source_file=np.array([curve["file"] for curve in curves]),
        offsets=offsets,
        fragment_A=np.concatenate([curve["masses"] for curve in curves]),
        yields=np.concatenate([curve["yields"] for curve in curves]),
        yield_uncertainties=np.concatenate([curve["errors"] for curve in curves]),
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    mass_excess = load_mass_excess(here / "mass_1.mas20.txt")
    curves = build_curves(here / "neutron induced", mass_excess)
    save_curves(curves, here / "yield_curves.npz")

    totals = [curve["yields"].sum() for curve in curves]
    nuclides = {(curve["Z"], curve["A"]) for curve in curves}
    print("Curves:", len(curves))
    print("Nuclides:", len(nuclides))
    print("Data points:", sum(len(curve["masses"]) for curve in curves))
    print(f"Total yields: {min(totals):.4f} to {max(totals):.4f}")