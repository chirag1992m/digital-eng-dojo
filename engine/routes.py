"""Route and level registry. Discovers self-contained routes under routes/<route_id>/."""
import importlib.util, json, pathlib


def _read_json(p, default):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except (OSError, ValueError):
        return default


def _load_py(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DEFAULT_RANKS = [
    [0.0, "Apprentice"],
    [0.15, "Builder"],
    [0.35, "Engineer"],
    [0.60, "Senior engineer"],
    [0.85, "Architect"],
]


class RouteRegistry:
    """Loads routes from routes/<id>/route.py and their levels from routes/<id>/missions/<level_id>/mission.py."""

    def __init__(self, root=None):
        self.root = pathlib.Path(root) if root else pathlib.Path(__file__).resolve().parent.parent
        self._routes = []
        self._routes_by_id = {}
        self._route_dirs = {}
        self._levels = []
        self._levels_by_id = {}
        self._level_dirs = {}
        self._route_levels = {}
        self._refs = {}
        self._gallery = {}
        self._snapshots = {}
        self._load_all()

    def _load_all(self):
        routes_root = self.root / "routes"
        if not routes_root.is_dir():
            return
        loaded = []
        for d in sorted(routes_root.iterdir()):
            rf = d / "route.py"
            if not rf.is_file():
                continue
            mod = _load_py(rf, f"route_{d.name}")
            meta = dict(mod.ROUTE)
            rid = meta.setdefault("id", d.name)
            meta.setdefault("order", 100)
            meta.setdefault("runtime", "python")
            meta.setdefault("acts", [])
            meta.setdefault("ranks", DEFAULT_RANKS)
            meta.setdefault("concept_names", {})
            meta.setdefault("sidebar", None)
            meta.setdefault("hero", {})
            lessons_dir = d / "lessons"
            if "lessons" not in meta:
                meta["lessons"] = sorted(p.name for p in lessons_dir.glob("*.js")) if lessons_dir.is_dir() else []
            loaded.append((meta["order"], rid, d, meta))

        loaded.sort(key=lambda x: (x[0], x[1]))
        for _, rid, d, meta in loaded:
            self._routes.append(meta)
            self._routes_by_id[rid] = meta
            self._route_dirs[rid] = d
            self._route_levels[rid] = []

            data_dir = d / "data"
            self._refs[rid] = _read_json(data_dir / "refs.json", {})
            self._gallery[rid] = _read_json(data_dir / "gallery.json", [])
            snaps = _read_json(data_dir / "snapshots.json", {})
            self._snapshots.update(snaps)

            mdir = d / "missions"
            levels = []
            if mdir.is_dir():
                for ld in sorted(mdir.iterdir()):
                    mf = ld / "mission.py"
                    if not mf.is_file():
                        continue
                    lmod = _load_py(mf, f"meta_{rid}_{ld.name}")
                    lvl = {**lmod.META, "id": ld.name, "route": rid}
                    levels.append(lvl)
                    self._levels_by_id[ld.name] = lvl
                    self._level_dirs[ld.name] = ld
            levels.sort(key=lambda m: (m.get("act", 0), m.get("n", 0), m["id"]))
            self._route_levels[rid] = levels
            self._levels.extend(levels)

    # -- routes -------------------------------------------------------------
    @property
    def routes(self):
        return self._routes

    def has_route(self, rid):
        return rid in self._routes_by_id

    def route(self, rid):
        return self._routes_by_id[rid]

    def route_dir(self, rid):
        return self._route_dirs[rid]

    def uses_torch(self):
        return any(r.get("runtime") == "torch" for r in self._routes)

    # -- levels -------------------------------------------------------------
    def levels(self, rid=None):
        return self._route_levels.get(rid, []) if rid is not None else self._levels

    def has_level(self, lid):
        return lid in self._levels_by_id

    def level(self, lid):
        return self._levels_by_id[lid]

    def level_dir(self, lid):
        return self._level_dirs[lid]

    def level_route(self, lid):
        return self._routes_by_id[self._levels_by_id[lid]["route"]]

    # -- route assets & data ------------------------------------------------
    def refs(self, rid=None):
        if rid is not None:
            return self._refs.get(rid, {})
        out = {}
        for r in self._refs.values():
            out.update(r)
        return out

    def gallery(self, rid):
        return self._gallery.get(rid, [])

    def snapshot_ids(self, rid=None):
        if rid is None:
            return sorted(self._snapshots.keys())
        ids = {m["id"] for m in self.levels(rid)}
        return sorted(k for k in self._snapshots if k in ids)

    def snapshot(self, lid):
        return self._snapshots.get(lid)

    def lesson_file(self, rid, filename):
        if rid not in self._route_dirs:
            return None
        base = (self._route_dirs[rid] / "lessons").resolve()
        target = (base / filename).resolve()
        if base in target.parents and target.is_file():
            return target
        return None
