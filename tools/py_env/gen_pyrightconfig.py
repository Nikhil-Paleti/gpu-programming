"""Write pyrightconfig.json and ty.toml pointing editors at Bazel's editor venv.

Run with the venv's own Python, so every .pth file has already been applied
to sys.path. Pyright and ty can't execute .pth code, so the extra folders are
listed for them explicitly. Bazel's rules_python leaves pyvenv.cfg empty (no
home key), which ty rejects as a venv, so ty.toml passes site-packages directly
via extra-paths.
"""
import json
import os
import sys

venv = sys.argv[1]  # venv folder, relative to the repo root
root = os.getcwd()
ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
site = os.path.join(root, venv, "lib", f"python{ver}", "site-packages")

# Folders inside site-packages that .pth files added to sys.path.
extra = []
for path in sys.path:
    rel = os.path.relpath(path, root)
    if path.startswith(site + os.sep) and rel not in extra:
        extra.append(rel)

config = {
    "venvPath": os.path.dirname(venv),
    "venv": os.path.basename(venv),
    "pythonVersion": ver,
    "extraPaths": extra,
}
with open("pyrightconfig.json", "w") as f:
    json.dump(config, f, indent=2)
    f.write("\n")

ty_paths = [os.path.relpath(site, root), *extra]
ty_lines = [
    "[environment]",
    f"python-version = {json.dumps(ver)}",
    "extra-paths = [",
    *[f"  {json.dumps(p)}," for p in ty_paths],
    "]",
    "",
    "[src]",
    'exclude = ["**/bazel-*"]',
    "",
]
with open("ty.toml", "w") as f:
    f.write("\n".join(ty_lines))

print(f"Wrote pyrightconfig.json and ty.toml ({len(extra)} extra path(s))")
