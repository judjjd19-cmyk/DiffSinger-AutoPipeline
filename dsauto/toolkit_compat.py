"""Compatibility launcher for the pinned mVocalToolkit native assembly API.

DiffSinger exports phoneme-to-token dictionaries. mVocalToolkit 0.1.6's
component readers incorrectly require a list. Preserve explicit token IDs,
metadata fingerprints, the native assembler and the original ONNX files.
Run this script with the installed toolkit's own Python interpreter.
"""
import importlib.util
import sys
from pathlib import Path

def patch_source(source, indent):
    old = (
        indent+'if not isinstance(phones, list) or not phones or not all(isinstance(p, str) and p for p in phones) or len(set(phones)) != len(phones):\n'
    )
    marker = indent+'# dsauto: explicit DiffSinger token mapping\n'
    if marker in source:
        return source
    if source.count(old) != 1:
        raise RuntimeError("Unsupported toolkit phoneme reader; use a compatible native version")
    new = (
        marker+
        indent+'if isinstance(phones, dict):\n'+
        indent+'    if (not phones or any(not isinstance(p, str) or not p or type(i) is not int or i < 0 for p, i in phones.items())):\n'+
        indent+'        raise ValueError("Phoneme table must map symbols to non-negative integer token IDs")\n'+
        indent+'elif not isinstance(phones, list) or not phones or not all(isinstance(p, str) and p for p in phones) or len(set(phones)) != len(phones):\n'
    )
    return source.replace(old,new)

def install():
    spec=importlib.util.find_spec("mvocaltoolkit")
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError("Run with the installed mVocalToolkit interpreter")
    root=Path(next(iter(spec.submodule_search_locations)))/"training"
    changes=[]
    for name,indent in (("bank_compatibility.py","        "),("export_inventory.py","    ")):
        path=root/name
        source=path.read_text(encoding="utf-8")
        patched=patch_source(source,indent)
        compile(patched,str(path),"exec")
        changes.append((path,source,patched))
    for path,source,patched in changes:
        if patched!=source:
            temp=path.with_suffix(".dsauto-tmp")
            temp.write_text(patched,encoding="utf-8")
            temp.replace(path)
    print("Native phoneme mapping compatibility installed; original export files unchanged")

if __name__=="__main__":
    install()
