const COLORS = { input: "#566e8c", refined: "#bc501c", native: "#138366" };
const C3 = new Set(["C3'", "C3*"]);

function residueIndex(structure, chain) {
  // NGL preserves mmCIF atom row order. Read its parsed label IDs to match the manifest,
  // while atom picking can still display the author's residue numbers.
  const table = structure.extraData.cif?.categories.atom_site;
  const labels = table?.getField("label_seq_id");
  const asym = table?.getField("label_asym_id");
  const atoms = [], residues = new Map(), labelsByAtom = new Map();
  structure.eachAtom(atom => {
    const chainId = asym?.str(atom.index) || atom.chainid;
    if (atom.modelIndex !== 0 || (chain && chainId !== chain)) return;
    const label = labels?.str(atom.index) || String(atom.resno);
    if (!label || label === "." || label === "?") return;
    const entry = residues.get(label) || { atoms: [], c3: null, author: String(atom.resno) + atom.inscode };
    entry.atoms.push(atom.index);
    if (C3.has(atom.atomname) && (!entry.c3 || atom.altloc === "A")) entry.c3 = [atom.x, atom.y, atom.z];
    labelsByAtom.set(atom.index, label);
    residues.set(label, entry);
    atoms.push(atom.index);
  });
  if (!atoms.length) throw new Error(`链 ${chain} 没有可显示的原子`);
  return { selection: "@" + atoms.join(","), residues, labelsByAtom };
}

export class MoleculeViewer {
  constructor(element, onPick, onHover, onStatus) {
    this.stage = new NGL.Stage(element, {
      backgroundColor: "#edf3f8", quality: "medium", sampleLevel: 2,
      tooltip: false, cameraType: "perspective", mousePreset: "default",
    });
    this.onStatus = onStatus;
    this.roles = {};
    this.version = 0;
    this.representation = "cartoon";
    this.colorMode = "role";
    this.measureMode = 0;
    this.picks = [];
    this.layers = { input: true, refined: true, native: true };
    this.stage.signals.clicked.add(pick => {
      const atom = pick?.atom || pick?.closestBondAtom;
      const role = this.roleOf(pick?.component);
      if (!atom || !role) return;
      if (this.measureMode) this.measure(role, atom.index);
      else {
        const label = this.roles[role].index.labelsByAtom.get(atom.index);
        if (label) onPick(role, label);
      }
    });
    this.stage.signals.hovered.add(pick => {
      const atom = pick?.atom || pick?.closestBondAtom;
      const role = this.roleOf(pick?.component);
      onHover(atom && role ? {role, name: atom.qualifiedName()} : null);
    });
    new ResizeObserver(() => this.stage.handleResize()).observe(element);
  }

  roleOf(component) {
    return Object.entries(this.roles).find(([, entry]) => entry.component === component)?.[0];
  }

  async load(target, paths, resetView) {
    const version = ++this.version;
    this.stage.removeAllComponents();
    this.roles = {};
    this.onStatus("正在加载结构");
    const results = await Promise.allSettled(Object.entries(paths).map(async ([role, path]) => {
      const component = await this.stage.loadFile(path, { ext: "cif", defaultRepresentation: false });
      if (version !== this.version) {
        if (this.stage.compList.includes(component)) this.stage.removeComponent(component);
        return;
      }
      try {
        const chain = role === "native" ? target.native_label_chain_id : target.predicted_chain_id;
        const index = residueIndex(component.structure, chain);
        this.roles[role] = {component, index};
        this.represent(role);
      } catch (error) {
        this.stage.removeComponent(component);
        throw error;
      }
    }));
    if (version !== this.version) return false;
    const failure = results.filter(entry => entry.status === "rejected");
    this.onStatus(failure.length ? failure.map(result => result.reason.message).join(" · ") : "");
    if (resetView) this.fit();
    return failure.length === 0;
  }

  represent(role) {
    const entry = this.roles[role];
    entry.main?.dispose();
    const useBfactor = this.colorMode === "bfactor" && role === "refined";
    const opts = {
      sele: entry.index.selection,
      opacity: this.representation === "surface" ? .55 : .92,
      radiusScale: this.representation === "cartoon" ? 1.15 : 1,
    };
    if (useBfactor) {
      opts.colorScheme = "bfactor";
      opts.colorScale = "rwb";
    } else {
      opts.color = COLORS[role];
    }
    entry.main = entry.component.addRepresentation(this.representation, opts);
    entry.component.setVisibility(this.layers[role]);
  }

  setColorMode(mode) {
    this.colorMode = mode === "bfactor" ? "bfactor" : "role";
    Object.keys(this.roles).forEach(role => this.represent(role));
  }

  setRepresentation(value) {
    this.representation = value;
    Object.keys(this.roles).forEach(role => this.represent(role));
  }

  toggle(role, value) {
    this.layers[role] = value;
    this.roles[role]?.component.setVisibility(value);
  }

  fit() {
    const entry = ["input", "refined", "native"].find(role => this.layers[role] && this.roles[role]);
    if (entry) this.roles[entry].component.autoView(this.roles[entry].index.selection, 250);
  }

  showResidue(mapping, zoom = false) {
    const local = {};
    for (const [role, entry] of Object.entries(this.roles)) {
      entry.highlight?.dispose();
      entry.highlight = null;
      const label = mapping?.[role === "native" ? "native_label_seq_id" : "predicted_label_seq_id"];
      const residue = label == null ? null : entry.index.residues.get(String(label));
      if (residue) {
        const selection = "@" + residue.atoms.join(",");
        entry.highlight = entry.component.addRepresentation("ball+stick", {
          sele: selection, color: COLORS[role], radiusScale: .9, multipleBond: false,
        });
        local[role] = {...residue, selection};
      }
    }
    if (zoom) {
      const key = ["native", "input", "refined"].find(role => this.layers[role] && local[role]);
      if (key) this.roles[key].component.autoView(local[key].selection, 280);
    }
    return local;
  }

  setMode(mode) {
    this.measureMode = Number(mode) || 0;
    this.picks = [];
  }

  measure(role, index) {
    if (this.picks.some(pick => pick.role !== role)) this.picks = [];
    if (this.picks.some(pick => pick.index === index)) return;
    this.picks.push({role, index});
    this.onStatus(`已选 ${this.picks.length} / ${this.measureMode} 个原子 · 在同一结构内继续点击`);
    if (this.picks.length === this.measureMode) {
      this.roles[role].component.addMeasurement(this.picks.map(pick => pick.index));
      this.picks = [];
      this.onStatus("");
    }
  }

  clearMeasurements() {
    this.picks = [];
    Object.values(this.roles).forEach(({component}) => component.removeAllMeasurements());
    this.onStatus("");
  }

  async image() {
    return this.stage.makeImage({ factor: 2, antialias: true, transparent: false, trim: false });
  }
}
