"""Extract only explicitly labelled movable props from the stock City Racing map."""
import collections
import json
import struct
import sys
import zlib
from pathlib import Path

assets, output = map(Path, sys.argv[1:])
catalog = json.loads((assets / "caption-catalog.json").read_text())["objects"]
masses = {"white traffic cone": 3.0, "black trash bag": 5.0}
def integers(stream, count):
    return struct.unpack("<%dI" % count, stream.read(4 * count))

with (assets / "caption-labels.bin").open("rb") as f:
    magic, map_crc, _, mesh_count, object_count = integers(f, 5)
    assert magic == 0x31504143
    labels = [integers(f, integers(f, 1)[0]) for _ in range(mesh_count)]
    classes = {i: struct.unpack("<II3f", f.read(20))[0] for i in range(1,object_count+1)}

path = assets / "small-city.bin"
assert map_crc == zlib.crc32(path.read_bytes())
remove = {}
parts = {}
with path.open("rb") as f:
    magic, count, *_ = integers(f, 8)
    assert magic == 0x32435459
    rendered = iter(labels)
    for chunk in range(count):
        f.read(24)
        flags, nv, ni, ne = integers(f, 4)
        vertices = list(struct.iter_unpack("<3f", f.read(12 * nv)))
        colors = integers(f, nv)
        indices = integers(f, ni)
        edges = set(tuple(sorted(e)) for e in struct.iter_unpack("<2I", f.read(8 * ne)))
        if not flags & 1: continue
        tokens = next(rendered)
        assert len(tokens)*3 == ni
        for tri, token in enumerate(tokens):
            short = catalog.get(str(classes.get(token)), {}).get("short")
            if short not in masses: continue
            assert flags == 3, "unexpected map surface for a movable prop"
            remove.setdefault(chunk, []).append(tri)
            part = parts.setdefault(token, dict(token=token, mass=masses[short], name=short,
                                         vertices=[], colors=[], indices=[], edges=[], index={}))
            ids = indices[3*tri:3*tri+3]
            local = []
            for j in ids:
                key = (vertices[j], colors[j])
                if key not in part["index"]:
                    part["index"][key] = len(part["vertices"])
                    part["vertices"].append(vertices[j])
                    part["colors"].append(colors[j])
                local.append(part["index"][key])
            part["indices"].extend(local)
            for a,b in ((0,1),(1,2),(2,0)):
                if tuple(sorted((ids[a],ids[b]))) in edges:
                    part["edges"].append(sorted((local[a],local[b])))
for part in parts.values():
    del part["index"]
    xyz = list(zip(*part["vertices"]))
    center = [(min(axis)+max(axis))*.5 for axis in xyz]
    part["center"] = center
    part["vertices"] = [[v-c for v,c in zip(vertex,center)] for vertex in part["vertices"]]
    part["edges"] = sorted({tuple(edge) for edge in part["edges"]})
output.write_text(json.dumps(dict(map_crc=map_crc, remove=remove, props=list(parts.values())), separators=(",",":")))
print(collections.Counter(p["name"] for p in parts.values()), "triangles", sum(map(len,remove.values())))
