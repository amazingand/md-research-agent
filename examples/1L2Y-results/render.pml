# MD Research Agent: run in a writable directory (output: structure.png).
# Selected model coordinates and exact targets are embedded below.
python
import base64, json, zlib
data = json.loads(zlib.decompress(base64.b64decode(
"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"
"A/gwy0jerONksiBHVCEWRJkDmGVMqNT5ZCpmC9sykxoQI3rs86qzw6plY7bJQAtiQoU0rzp7MOtSufPftnkzL3MAX/zFqtFtZg3H"
"6q21q8wBfJlXnTFpxfq4+UmrjBU11yxjbNjHrp6iGSskLnFxkwQ1V1dEquI4bWPZHHx4tN0k8TIH8H5CvGlvnb2Y5rrdNoPkOQg/"
"zTIym9D0ZJSJa8Y4w0niywUiaU+C7+kVVciaLTzHQpkD+OpKRqmIWLOjTlQub2kMMsbtJsm4jzJ/K12+gmhrZOJ4k3CTZDxr9GfI"
"T2avdm6rC9lRv8hNknHVJVS156weeKXhA2JB5BplpB/18BBFtSfY5qSkYfm41Eepq9lWtKeZlxOVA2K76S2N6WQS/GIPmHWNtm6K"
"L/2mtzRGfRRSRLQHMhbbLJfn9B294e8Y0W/f6TEByF5M43VaThac7ZoNAr3hMyLXXA5RwYNVyLZOhWc1frqQkRlN+J5tLiUaWVcm"
"w14uEDk3KzfMDmuPfdlDOusjq8TjApEzeWh2V+6+2G7keE68Hu/DxckkyUQr2TP48LjspgyIkpvFi32Um3WMGHAyYdl3HRDrWXv8"
"K6JX34NJNjp7Y1So7aw9O2IJylMUINZljjucdT9rz4bIuQRspTloT1nWrmdEngN4uUTcWK4WwMTlbJpM9RyeHheIW+RKmI1jbm95"
"f+Z8Mi2ctedwMgU+R0j4m7ILFsR41p4dMTTlADqmFqut2yxtWtaeP35+EcTwuo8y1yNeDHxPXUbXs/awy2LtGRG5cwsmLkt/JuIG"
"o+WsC7RnRKyk0U1ZGjBIEuQsiBXaMyK2u5TecstF9XE5JzVoT0NOMa+66oRLbDpFu7y7N8jYkVOMiORpxYd7nXXlqthWX3P5w/X1"
"fNZR5ygwMU257pJLGRA94vW8arkxy0y7ztkH2/SsjPlxvL44a53M2JjhspxMHRAj4vWMmOM2cYWTMd6+kjSTK82Lk0l6M0y8Gcls"
"m7ITuo0rzRkxZr05W/SGk7Fi5xDKleZ81hJ4hSEGW5i9rdJkx8KV5ohI8Vo13CXoY7DdvvJd65lvPsrstd9mr7lGQB7e1a7Xcyln"
"39O1nhkRK2YJeWambvewTXFGRt6fLmVEvCavVhAVvG2WKzitZy5kFK65UrzZshRTHh6c1jMX+yjaU3XCQO/6WGTk3Oz5ClFmtzhL"
"Kbit0ZY57iCj5mYjIumfzPXQWXec9XqG/XFGzPA9IyL5cOUApLzlLqnNrqXtzb5nljF2rFoqd+5x2vrXci2Rfc+F9ki8buopIrpU"
"FsSGbsqsPdUhf5RbqdznsvlHuTx4tML0KmOROkbnHrn6iKYMQErcoxXuiJgOo/30WetEm81wMDla4YZYMXXMXQAHxGbLSAO7r5dL"
"RKfsjNdbvutZrrOG81EcrXBD1I6jaLjOfNiyFCktjla4I6YI3qxu8cb2hkbw+WyF+8lg4pzvioNr7jaONPhytsIDouQUdObb7HA1"
"8Y9y1e9ohfuq49YRj5i2i7bXJIJvZyvcEWtF/ih3z5i9tnF7wfezFW6IlIn6pKsG4jo3OyOGgQPQ+Ue+OatvPvSArC8s72merTAM"
"HMCG2GmVyKS83yb4TdleCAMHsMvYm75VoN3SuMwpBsSBA9hlxIwrz17j1vk6fzxreBg4gF3GXOPOwHF3z5alhDBwAIroeb4HtWvX"
"tx/W/OOAOHAA+6qbeLGI+UfpcZo4gBCUA3j/+VkQt2kcvoekswr6fk+xdUmFhBBmeEIMDTNI8p4CZ322ij0E5QBGRIqFWX2OTtG2"
"ZY57RozKAcyIoqrSE9bp2Wq6cxaizs7MiP5Va7aoYFt11NmZEZHv4OrJaJ299o8DYkQVNyJGneL2uHPPlZJtojJEuQswI5KtZMjW"
"PBgQGYs1aE/MuIk8Iza9h4SYmPHKiUVGngN4+It9DHpjsRUgrnvsg4xsM49wdTKakboO1rA50z1NuUIgfPhkM5i5JuurquE29lqe"
"InpcWGG7S2+da4QCfSzGeM2lmvDh06qLzu0VjYnr6YcBUe82zzaDDiTfZ3eCKDmvBTGgvp5lzFHfclEtcrbesBgt19ezPm7T8PC4"
"HlM5FsSE+nq2QqcTqbXCP1bbRKVce+f6ekaU29G8j0X10ljPyBzAhV1HzDvKyxdJ/7blZqneHg9/ZYXoCfNsJrpTORhPpjHi1VnX"
"Anamax7ZlrXCgNh5MHWWMWHOjPszOvsh95IMiLQ0QrzUR5m51hcauKuyvMU2IPoz66pzUuQppBEtjDD2sy5t5ux7WH2PrOuGSBW7"
"1qxOWYW4nC08e1wmkI+s64aY8S6cTPrq5JXt9afAicLLBSJZob6CIPwtW6PtdTx5rubIuu77KPeGuWbo8Gre9uaVPNhyZF13xKIv"
"zyV9lyvZbnTL5eAj67oj4i2SqN1Snty3Zc25nVnXg/Y49GXK1kOyvRMXcj+zrjuiU5YwxO0eu80Kizuzrhsi5eEyz5x0MpVvvdg8"
"BX/bkXXdNbzJT211Nu2jbXYmlHBmXY8yuhveLUSOJtyKBTGeWdd9H2MCF9XSvxYVSjqzrruMreqLIVoptWV3b0DMZ9+jcylb54xr"
"2Lh1zkysa+ClHH3Phkg5RNPXGiPuf5Rm03Au9o6+Z0MM+mYq+W631Qw2vofnAF4uECN8NtcM+gqC9L0MvoeD8tH37IiSPzLT3rGf"
"3tafkTHeo+/ZTybqS0AlY3K/GiskmQP4MCMqo8mZwKaXRt6shrPv2U9GJlNltTjrNQdw1scaz75nR5TaQN7bwxxAtE2cy48dfc9B"
"xobIJcSDcM22vEfmAJ5nGRPuE3K2EoC87l8PiOXse3bE7NU/aryp1WbXtZ59z4ZIml0wDf/a01zegRwQ29n37NpTFAnvK9B+2rrN"
"Eo6OvucwgyTZSX69hRWXPvzse+Q9gPdXiHg9q+BdXGYLbXMp8kDd0ffsE0Py4gpnAg73PsrSPw6I4ex79lkumSnk6BBwlzQvvdnZ"
"97R49j27jC7p24oaC4PRU7ATPPqew7yZx92epvcMk+3mZ5A5gA/X+1gEMehcczB2pbb3AOazlntwtGq5vSb3P2w5xfYewLxq6b1x"
"9lyRm1m55u09gHnV0tOUOtvdXt8usCD2s+/Zp+yEXJJ3uTQPX84WnhG39wBmRKdn7VV75JVlC6I/+57DqitioLAynJHa7s/IYx5H"
"33Owa/W0SW8PRVtHPGzvAShnH9wrIt7EoYxKWcM1B3D2Pdt7ACOig614+uGgqzb2hrf3AAZEtjqZlXH62iC/HWbzZtt7ADOizKP4"
"nXXNyzc0zr5new9g3scudkwQ+sZQsL24G5h8OPS5XhGj3rdm2YDYl9Pcg4x8f+Y/v51WzfcyPVbt9JW85Z3cE6JcgDp0zo6rlv5/"
"gw9in77s7j3OiP7UOTtoj8wc3TpefpY3DEw2I63kQ+fsFTHo1LEHI/y7HndAjKfO2WHVReKzxztnN4+3Py2I6dQ5O8jYIk7GJay6"
"LDl7QfyWAICo7ZMR8V/88/0vHz99+P6XN29vb/77f/708y/y/3Dgz/7y1x9/+vMPf/rtr3/5lf6NFkD/Jp/98Lef/v7D33/69ecf"
"//cn+so/3gT6r+/05UgfBE8fpO1fMn9Q6YPCX2KIun2p8b+Ef9JHv/38258Z6c0f+FfiafX/4/88sUC8OP38M37pr7fw9hbf3ggu"
"v72Vtzf6Be3NP/8f20aUrQ=="
)))

from collections import Counter
from pymol import cmd
cmd.reinitialize()
cmd.viewport(1200, 900)
cmd.set("max_threads", 1)
cmd.read_pdbstr(data["pdb"], "structure")
atoms = cmd.get_model("structure").atom
wanted = data["atoms_per_residue"]
target = [a for a in atoms if a.chain == data["chain"] and a.resi in wanted]
if len(atoms) != data["model_atoms"] or Counter(a.resi for a in target) != wanted:
    raise ValueError("PyMOL atom identities differ from the inspected input")
cmd.select_list("target", "structure", [a.index for a in target], mode="index")
cmd.hide("everything")
cmd.bg_color("white")
cmd.color("gray70", "structure")
cmd.show("cartoon", "structure and polymer")
cmd.show("lines", "structure and not polymer and not solvent")
cmd.color("marine", "target")
cmd.show("sticks", "target and not hydro")
cmd.show("spheres", "target and not hydro")
cmd.set("sphere_scale", 0.21, "target")
if not cmd.count_atoms("target and not hydro"):
    cmd.show("spheres", "target")
cmd.orient("structure")
cmd.zoom("structure", buffer=3)
cmd.set("float_labels", 1)
for name, message, tint, y in [("target_key", data["title"], "marine", 65),
                               ("context_key", "Blue: selected residues    |    Gray: model context", "gray30", 28)]:
    cmd.pseudoatom(name, pos=[0,0,0], label=message)
    cmd.hide("nonbonded", name)
    cmd.set("label_size", 20, name)
    cmd.set("label_color", tint, name)
    cmd.set("label_relative_mode", 2, name)
    cmd.set("label_screen_point", [600,y,0.6], name)
cmd.set("antialias", 2)
cmd.set("ray_opaque_background", 1)
cmd.png("structure.png", width=1200, height=900, dpi=150, ray=1)
print("MDRA_PYMOL " + json.dumps(dict(version=cmd.get_version()[0], atoms=len(atoms), selected=len(target))), flush=True)
python end
quit
