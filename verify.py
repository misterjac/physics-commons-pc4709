"""Verify the representation quotient, gapped image and open-boundary examples."""
from itertools import product
from math import pi
import numpy as np


SUBSETS = tuple(range(8))
MODULI = np.array([2**s.bit_count() for s in SUBSETS])
EYES = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1., -1.])
PAULI = (SX, SY, SZ)


def difference_table():
    return np.array([[(-1)**((t ^ s).bit_count()) if s & t == s else 0
                      for s in SUBSETS] for t in SUBSETS])


def parity_count(h, inversion):
    """Dimension of positive inversion parity in the negative spectral space."""
    zero = np.zeros_like(h)
    double = np.block([[zero, h], [h.conj().T, zero]])
    inv = np.block([[zero, inversion], [inversion, zero]])
    vals, vecs = np.linalg.eigh(double)
    assert np.min(abs(vals)) > 1e-8
    occupied = vecs[:, vals < 0]
    parities = np.linalg.eigvalsh(occupied.conj().T @ inv @ occupied)
    assert np.allclose(abs(parities), 1)
    return np.count_nonzero(parities > 0)


def h_dirac(k):
    return (2 + np.cos(k).sum())*EYES + 1j*sum(np.sin(k[i])*p for i,p in enumerate(PAULI))


def residues(model, inversion):
    reference = parity_count(np.eye(len(inversion)), inversion)
    f = []
    for s in SUBSETS:
        k = pi*np.array([(s >> i) & 1 for i in range(3)])
        f.append(parity_count(model(k), inversion) - reference)
    return (difference_table() @ f) % MODULI


def quotient():
    walsh = np.array([[(-1)**((s & v).bit_count()) for v in SUBSETS] for s in SUBSETS])
    d = difference_table()
    assert abs(round(np.linalg.det(d))) == 1
    assert np.all((d @ walsh) % MODULI[:, None] == 0)
    assert abs(round(np.linalg.det(walsh))) == np.prod(MODULI) == 4096
    good = []
    for c in product(*(range(mod) for mod in MODULI)):
        f = [sum(c[t] for t in SUBSETS if s & t == t) for s in SUBSETS]
        affine = all((f[s] - f[0] - sum(f[1<<i]-f[0] for i in range(3) if s & (1<<i))) % 2 == 0 for s in SUBSETS)
        expected = all(c[t] % 2 == 0 for t in SUBSETS if t.bit_count() >= 2)
        assert affine == expected
        if affine:
            assert sum(f) % 2 == 0 and sum(f)//2 % 2 == c[7]//2 % 2
            good.append(c)
    assert len(good) == 256
    generators = []
    for i in range(3):
        generators.append((1<<i,1,residues(lambda k: np.array([[np.exp(1j*k[i])]]), np.ones((1,1)))))
    for i,j in [(0,1),(0,2),(1,2)]:
        def layer(k):
            return np.sin(k[i])*SX+np.sin(k[j])*SY+(1+np.cos(k[i])+np.cos(k[j]))*SZ
        generators.append(((1<<i)|(1<<j),2,residues(layer,SZ)))
    generators.append((7,2,residues(h_dirac,EYES)))
    for slot,value,actual in generators:
        expected = np.zeros(8,dtype=int)
        expected[slot] = value
        assert np.array_equal(expected, actual)
    assert not np.any(residues(lambda k: h_dirac(k) @ h_dirac(k), EYES))
    print("Atomic quotient 4096 classes; affine determinant and finite-range generators give 256 point-gapped classes of labels.")
    print("Seven generators verified by diagonalizing the doubles at all eight corners.")


def strong_degree(n, squared):
    # Pull back the oriented volume form of the unit 3-sphere using raw
    # real quaternion coordinates (mass, s_x, s_y, s_z).
    k = (np.arange(n)+0.31)*2*pi/n
    angles = np.stack(np.meshgrid(k,k,k,indexing="ij"),axis=-1)
    s,c = np.sin(angles),np.cos(angles)
    m = 2+c.sum(axis=-1)
    if squared:
        raw = np.concatenate(((m*m-np.sum(s*s,axis=-1))[...,None],2*m[...,None]*s),axis=-1)
    else:
        raw = np.concatenate((m[...,None],s),axis=-1)
    columns = [raw]
    for i in range(3):
        dm = -s[...,i]
        ds = np.zeros_like(s)
        ds[...,i] = c[...,i]
        if squared:
            scalar = 2*m*dm-2*np.sum(s*ds,axis=-1)
            vector = 2*(dm[...,None]*s+m[...,None]*ds)
        else:
            scalar,vector = dm,ds
        columns.append(np.concatenate((scalar[...,None],vector),axis=-1))
    density = np.linalg.det(np.stack(columns,axis=-1))/np.linalg.norm(raw,axis=-1)**4
    return 4*pi*density.mean()


def winding(path):
    return np.sum(np.angle(np.roll(path,-1)/path))/(2*pi)


def boundary():
    tr,tl = 0.8,0.2
    k = np.arange(600)*2*pi/600
    h = tr*np.exp(2j*k)+tl*np.exp(-2j*k)
    assert np.isclose(np.min(abs(h)),tr-tl)
    assert np.isclose(winding(h),2) and np.isclose(winding(h.conj()),-2)
    assert np.isclose(winding(h*h.conj()),0)
    # Take the canonical open truncation explicitly, including both subchains.
    n = 22
    matrix = tr*np.diag(np.ones(n-2),-2)+tl*np.diag(np.ones(n-2),2)
    open_e = np.linalg.eigvals(matrix)
    predicted = np.repeat(2*np.sqrt(tr*tl)*np.cos(pi*np.arange(1,n//2+1)/(n//2+1)),2)
    assert np.max(abs(open_e.imag))<1e-8
    err = np.max(abs(np.sort(open_e.real)-np.sort(predicted)))
    assert err<1e-8 and np.min(abs(open_e))<1e-8
    print(f"Two uncoupled channels: individual windings +2 and -2, total zero; periodic min |E| = {np.min(abs(h)):.3f}.")
    print(f"Open chain of {n} cells: analytic spectral error < 1e-8, zero in spectrum; constant comparison remains at E=1.")


if __name__ == "__main__":
    quotient()
    for n in (24,48):
        w1,w2 = (strong_degree(n, squared) for squared in (False, True))
        assert abs(w1-1)<0.001 and abs(w2-2)<0.001
        print(f"Bulk winding integral, {n}^3 grid: D = {w1:.7f}, D squared = {w2:.7f}")
    boundary()
