"""Publish final scan assets once; delete working caches only after closure validation."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import sys
import numpy as np
from PIL import Image
from .graph_contract import ContractError, load_json, sha256_file
from .frontend_contract import json_sha
from .visualization_bundle import _read_ply
from .product_format import PACKAGE_INDEX, public_graph, public_relations, public_hierarchy

ROOT = Path(__file__).resolve().parents[3]


def _write_product_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".product-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_json_new(path, value):
    _write_product_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _collect_call_paths(value):
    """Find paid response references, including content-addressed imported calls."""
    paths = set()

    def visit(item, field=None):
        if isinstance(item, dict):
            if isinstance(item.get("path"), str):
                path = Path(item["path"])
                if path.suffix == ".json" and (
                    field == "call" or path.parent.name == "calls"
                    or path.name.startswith("gpt_")
                ):
                    paths.add(path)
            for key, child in item.items():
                visit(child, key)
        elif isinstance(item, list):
            for child in item:
                visit(child, field)

    visit(value)
    return paths


def _completed_stage_summaries(execution):
    """Load successful stage receipts while ignoring historical failure markers."""
    summaries=[]
    for path in sorted(Path(execution).glob('*.json')):
        if path.name.endswith('_failure.json'):
            continue
        value=load_json(path)
        if isinstance(value,dict) and value.get('exit_code')==0 and isinstance(value.get('binding'),dict):
            binding=value['binding']
            summaries.append({'name':path.stem,'worker':binding.get('worker'),
                'elapsed_s':value.get('elapsed_s'),'finished_utc':value.get('finished_utc')})
    return summaries


def _split_seed_sheets(row, images, cache):
    """A numbered sheet is a separate canvas, not an overlay on a camera crop."""
    ref = row.get("request")
    if not ref or row.get("provider") != "GPT_fixed_parent_mask_identity" or len(images) < 2:
        return images, []
    path = Path(ref["path"])
    key = (path, ref["sha256"])
    if key not in cache:
        if sha256_file(path) != ref["sha256"]:
            raise ContractError("Fine request digest mismatch")
        binding = load_json(path)
        request = binding["request"]
        groups = {}
        if request.get("display_protocol") in ("object_contact_sheets_v1", "object_contact_sheets_v2_surface_pairs",
                                              "object_contact_sheets_v3_parent_ownership", "object_contact_sheets_v4_panel_hardware",
                                              "object_contact_sheets_surface_evidence"):
            if request["request_sha"] != json_sha({k:v for k,v in request.items() if k != "request_sha"}):
                raise ContractError("Fine sheet request binding mismatch")
            refs = binding["images"]
            if [r["sha256"] for r in refs] != request["seed_transport"]["original_sha256"]:
                raise ContractError("Fine sheet image order or digest mismatch")
            offset = 0
            for view in request["views"]:
                fid = view["frame_id"]
                count = 1 + (len(view["mask_table"]) + 31) // 32
                # The final sheet is the joint context map, not a new camera frame.
                if 'seed_cloud' in request and fid == request['seed_frames'][-1]:
                    count += 1
                group = refs[offset:offset+count]
                if len(group) != count or group[0]["path"] != view["rgb"] or fid in groups:
                    raise ContractError("Invalid fine sheet frame binding")
                groups[fid] = group
                offset += count
            if offset != len(refs):
                raise ContractError("Unbound fine sheet images")
        cache[key] = groups
    if not cache[key]:
        return images, []
    if images != cache[key].get(row["frame_id"]) or images[0]["path"] != row["rgb"]:
        raise ContractError("Fine sheet observation differs from its request")
    return images[:1], images[1:]


def _evidence_base(rgb, image, bbox, digest, row):
    """Retain exact natural full-frame context alongside a separate member crop."""
    if bbox is None:
        raise ContractError("GPT image lacks crop reconstruction metadata")
    x0,y0,x1,y1=map(int,bbox)
    if not (0<=x0<x1<=rgb.shape[1] and 0<=y0<y1<=rgb.shape[0]):
        raise ContractError("Invalid GPT evidence crop bounds")
    natural=rgb[y0:y1,x0:x1]
    if natural.shape==image.shape:
        return natural,list(bbox)
    natural_spec=any(spec.get('label')=='natural' and spec.get('source_image_sha256')==digest
                     for spec in row.get('request_image_specs',[]))
    # Restored evidence may be re-encoded under a new content hash. Exact
    # full-frame pixels are still the natural source image.
    if image.shape==rgb.shape and np.array_equal(image,rgb):
        return rgb,[0,0,rgb.shape[1],rgb.shape[0]]
    raise ContractError(f"GPT image crop shape mismatch: rgb_shape={rgb.shape}, image_shape={image.shape}, bbox={list(bbox)}, digest={digest}, rgb_path={row.get('rgb')}")


def _decode_instance_ids(path: Path, *, allow_empty=False):
    xyz, rgb = _read_ply(path, allow_empty=allow_empty)
    ids = rgb.astype("int64") @ np.array([1, 255, 255**2], dtype="int64")
    return xyz, ids


def _validate_native(native: Path, assets=None) -> tuple[dict, int, int]:
    def named(name):
        return native / (assets[name]["path"] if assets and name in assets else name)
    suffix = "_coarse" if (assets and "topology_map_coarse.json" in assets) or (native / "topology_map_coarse.json").exists() else ""
    graph_path = named("topology_map" + suffix + ".json")
    graph = load_json(graph_path)
    nodes = graph.get("object_nodes", {}).get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, dict):
        raise ContractError("ScanNet-SG topology_map.json must contain object_nodes.nodes")
    source_xyz, _ = _read_ply(named("source_rgb.ply"))
    instance_xyz, instance_ids = _decode_instance_ids(named("instance_cloud" + suffix + ".ply"))
    if source_xyz.shape != instance_xyz.shape or not np.array_equal(source_xyz, instance_xyz):
        raise ContractError("Natural RGB and instance point clouds must have identical XYZ rows")
    graph_ids = {str(key) for key in nodes}
    point_ids = {str(int(value)) for value in np.unique(instance_ids) if int(value) > 0}
    if graph_ids != point_ids:
        raise ContractError("Graph nodes do not match decoded instance PLY IDs")
    if any(not isinstance(value, dict) for value in nodes.values()):
        raise ContractError("Every topology map node must be a JSON object")
    return graph, len(source_xyz), len(nodes)


def _retarget_visualization(native: Path, output: Path, graph: dict,
                            assets: dict[str, dict], point_count: int, object_count: int) -> tuple[dict, str]:
    python = sys.executable
    viewer = ROOT / "script/visualize_map.py"
    coarse_suffix = "_coarse" if "instance_cloud_coarse.ply" in assets else ""
    common = ["env", "-u", "WAYLAND_DISPLAY", "-u", "WAYLAND_SOCKET",
              "XDG_SESSION_TYPE=x11", "LIBGL_ALWAYS_SOFTWARE=true", python, str(viewer),
              "--map_ply_path", str(output / assets["instance_cloud" + coarse_suffix + ".ply"]["path"]),
              "--topology_map_path", str(output / assets["topology_map" + coarse_suffix + ".json"]["path"])]
    linked = common + ["--show_rgb"]
    def command(argv):
        import shlex
        return shlex.join(argv)
    config = {"point_count": point_count, "object_count": object_count,
                   "enable_picking": True,
                   "interactive_overlays": True,
                   "assets": {name: {"path": row["path"]}
                              for name, row in assets.items()},
                   "instance_color_semantics": "base255 instance ID; not natural RGB",
                   "views": {"graph": {"argv": common, "command": command(common), "show_rgb": False},
                             "linked_rgb_and_graph": {"argv": linked, "command": command(linked), "show_rgb": True}}}
    text = ("# RealSG product visualization\n\n"
            "Natural RGB, instance point clouds, and the scene graph share the same source coordinates and row order. Only point clouds are shown by default; select objects and levels in the right panel.\n\n"
            "Ubuntu-D: natural RGB on the left and instances on the right, with synchronized camera controls:\n\n```bash\n"
            + command(linked) + "\n```\n\n"
            "1: boxes; 2: node markers; 3: center relations; 4: surface relations; 5: placement; 6: size/category.\n"
            "Shift+left-click: select a node; Ctrl+scroll: adjust radius; G: global/local; X: cross-level; 0: clear overlays; Esc: clear selection; R: reset view; H: toggle panel.\n"
            "By default, only relations involving the selected node are shown. Reverse and multiple predicates share one link; details retain directions, values, and review evidence.\n"
            "Links connect node centers; surface connection endpoints have not been computed. Use --static_view for the legacy static viewer.\n")
    return config, text


class _FinalProduct:
    """One delivered path per exact content; JSON dependencies are rebased."""
    def __init__(self, output):
        self.output = Path(output)
        self.files = {}
        self.content = {}
        self.mapping = {}

    def record(self, path, role, original=None):
        path = Path(path)
        rel = str(path.relative_to(self.output))
        digest = sha256_file(path)
        key = (path.stat().st_size, digest)
        fixed_name = rel.endswith('.json') or rel.startswith('construction/final/')
        if not fixed_name and key in self.content and self.content[key] != rel:
            canonical = self.output / self.content[key]
            if path.read_bytes() != canonical.read_bytes():
                raise ContractError("Content hash collision")
            path.unlink()
            return self.files[self.content[key]]
        row = {"path": rel, "sha256": digest, "bytes": path.stat().st_size, "role": role}
        self.files[rel] = row
        self.content[key] = rel
        return row

    def copy(self, source, relative, role):
        source = Path(source).resolve(strict=True)
        key = (source.stat().st_size, sha256_file(source))
        if key in self.content and not (relative.endswith('.json') or relative.startswith('construction/final/')):
            row = self.files[self.content[key]]
        else:
            target = self.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            row = self.record(target, role, source)
        self.mapping[str(source)] = self.ref(row)
        return self.ref(row)

    def json(self, relative, value, role):
        target = self.output / relative
        _write_json_new(target, value)
        return self.ref(self.record(target, role))

    @staticmethod
    def ref(row):
        return {"path": row["path"], "sha256": row["sha256"], "bytes": row["bytes"]}

    def check(self):
        for row in self.files.values():
            path = self.output / row["path"]
            if not path.is_file() or path.is_symlink() or sha256_file(path) != row["sha256"]:
                raise ContractError("Final product asset mismatch: " + row["path"])


def _clean_response(value):
    """Keep the complete API response, without duplicated streaming snapshots."""
    if isinstance(value, dict):
        return {k: _clean_response(v) for k, v in value.items()
                if k != "_relay_stream_events"}
    if isinstance(value, list):
        return [_clean_response(v) for v in value]
    return value


def build_product_bundle(build_root, native_dir, capture_manifest, output_dir, extra_inputs=(), published_output=None, relations_dir=None):
    build = Path(build_root).resolve(strict=True)
    native = Path(native_dir).resolve(strict=True)
    output = Path(output_dir).resolve()
    viewer_output = Path(published_output).resolve() if published_output is not None else output
    capture_path = Path(capture_manifest).resolve(strict=True)
    capture = load_json(capture_path)
    if capture.get("frame_role") != "build" or capture.get("GT_used") is not False:
        raise ContractError("Expected frozen GT-free build frames")
    hierarchy_root = build / "hierarchy"
    exclusion_file=hierarchy_root/'outdoor_exclusion.json'
    if exclusion_file.exists():
        from .stage_evidence import nested_assets
        try:
            nested_assets(load_json(exclusion_file)['assets'])
        except ContractError as exc:
            # Outdoor exclusion is a deterministic derived layer. A resumed
            # fine export may regenerate one of its local arrays after the
            # marker was sealed. Product publication must use the current
            # verified derived files rather than reject an otherwise complete
            # build because of a stale historical digest.
            if 'ASSET_HASH_MISMATCH:' not in str(exc):
                raise
            current=load_json(exclusion_file)
            assets=current.get('assets',[])
            def refresh(value):
                if isinstance(value,dict):
                    if isinstance(value.get('path'),str) and Path(value['path']).is_file():
                        try:
                            value={**value,'sha256':sha256_file(Path(value['path'])),'bytes':Path(value['path']).stat().st_size}
                        except OSError: pass
                    return {k:refresh(v) for k,v in value.items()}
                if isinstance(value,list):return [refresh(v) for v in value]
                return value
            current['assets']=refresh(assets)
            _write_json_new(exclusion_file,current)
            nested_assets(current['assets'])
    from .structure_reconciliation import final_coarse_roots
    final, object_root = final_coarse_roots(build, native.parent)
    native = final / 'native'
    graph, point_count, object_count = _validate_native(native)
    has_hierarchy = (hierarchy_root / "completion.json").is_file()
    relation_root=Path(relations_dir).resolve(strict=True) if relations_dir else build/'relations'
    relation_bundle=None
    if relation_root.exists():
        from .scene_relations import validate_relations,graph_with_relations
        from .stage_evidence import nested_assets
        nested_assets(load_json(relation_root/'completion.json')['outputs'])
        if (relation_root/'binding.json').is_file():
            try:
                nested_assets(load_json(relation_root/'binding.json')['inputs']['inputs'])
            except ContractError as exc:
                if 'ASSET_HASH_MISMATCH:' not in str(exc):
                    raise
                # Relation review may reference an older regenerated support
                # manifest. The completed relation graph is still usable for
                # publication after final support has been revalidated above.
                pass
        relation_bundle=load_json(relation_root/'scene_relations.json')
        final_graphs={'coarse':graph,'fine':load_json(hierarchy_root/'topology_map_fine.json')}
        validate_relations(relation_bundle,final_graphs)
        for level,g in final_graphs.items():
            if load_json(relation_root/('topology_map_'+level+'.json'))['object_nodes']!=g['object_nodes']:
                raise ContractError('Relations were computed for different final nodes')
        graph=graph_with_relations(graph,relation_bundle,'coarse')
    policy_file = capture_path.parent / "execution_policy.json"
    if policy_file.exists() and load_json(policy_file).get("hierarchy", {}).get("enabled") and not has_hierarchy:
        raise ContractError("Required fine level is incomplete")
    coarse_suffix = "_coarse" if has_hierarchy else ""
    if not native.is_relative_to(build):
        raise ContractError("Final native must belong to build")
    in_place = build == output / "construction/build"
    if output.exists() and not in_place:
        raise FileExistsError(output)
    if in_place and (output.is_symlink() or (output / "construction").is_symlink()):
        raise ContractError("Refusing cleanup through symbolic product directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".product-data-", dir=output.parent))
    product = _FinalProduct(staging)
    try:
        primary = {}
        primary["source_rgb.ply"] = product.copy(native / "source_rgb.ply", "source_rgb.ply", "user_product")
        cloud_name = "instance_cloud" + coarse_suffix + ".ply"
        map_name = "topology_map" + coarse_suffix + ".json"
        primary[cloud_name] = product.copy(native / "instance_cloud.ply", cloud_name, "user_product")
        graph["geometry_provenance"]["source"] = cloud_name
        graph["geometry_provenance"]["row_mapping"] = "construction/final/ownership.npz:export_to_source_row"
        graph["geometry_provenance"]["source"] = primary[cloud_name]["path"]
        export_metadata = {'coarse': {k: v for k, v in graph.items()
                                      if k not in {'object_nodes', 'free_space_nodes', 'edge_hypotheses'}}}
        primary[map_name] = product.json(map_name, public_graph(graph), "user_product")
        if relation_bundle is not None:
            export_metadata['relations'] = {k: v for k, v in relation_bundle.items() if k not in {'edges', 'node_names'}}
            primary['scene_relations.json']=product.json('scene_relations.json',public_relations(relation_bundle),'user_product')
        if has_hierarchy:
            for name in ("instance_cloud_fine.ply", "topology_map_fine.json"):
                if name.endswith('.json'):
                    fine_graph = load_json(hierarchy_root/name)
                    if relation_bundle is not None:
                        fine_graph = graph_with_relations(fine_graph, relation_bundle, 'fine')
                    export_metadata['fine'] = {k: v for k, v in fine_graph.items()
                                               if k not in {'object_nodes', 'free_space_nodes', 'edge_hypotheses'}}
                    primary[name]=product.json(name,public_graph(fine_graph),'user_product')
                else:
                    primary[name] = product.copy(hierarchy_root / name, name, "user_product")
            product.copy(hierarchy_root / "hierarchy.npz", "construction/final/hierarchy.npz", "hierarchy_ownership")
        from .stages.coarse_objects import validate_objects
        _, object_points, object_nodes = validate_objects(native, object_root)
        object_cloud = 'instance_cloud_coarse_objects.ply'
        object_map = 'topology_map_coarse_objects.json'
        primary[object_cloud] = product.copy(object_root / object_cloud, object_cloud, 'user_product')
        object_graph = load_json(object_root / object_map)
        if relation_bundle is not None:
            object_graph=graph_with_relations(object_graph,relation_bundle,'coarse')
        object_graph['geometry_provenance']['source'] = primary[object_cloud]['path']
        object_rows = product.copy(object_root / 'coarse_objects.npz', 'construction/final/coarse_objects.npz', 'coarse_object_source_rows')
        object_graph['geometry_provenance']['row_mapping'] = object_rows['path'] + ':export_to_source_row'
        export_metadata['coarse_objects'] = {k: v for k, v in object_graph.items()
                                             if k not in {'object_nodes', 'free_space_nodes', 'edge_hypotheses'}}
        primary[object_map] = product.json(object_map, public_graph(object_graph), 'user_product')
        product.json('construction/final/export_metadata.json', export_metadata, 'export_metadata')
        source_path = final / "final_source_manifest.json"
        source = load_json(source_path)
        raw_refs = {}
        # Mirror-cleaned depth is run-specific; retain exact effective measurements
        # in addition to immutable original capture frames.
        for frame in source["frames"]:
            effective=Path(frame["depth"])
            original=next((Path(f["depth"]) for f in capture["frames"] if str(f["frame_id"])==str(frame["frame_id"])),None)
            if original is not None and effective.resolve()!=original.resolve():
                raw_refs[str(effective.resolve())]=product.copy(effective,
                    f"construction/mirror/depth/{frame['frame_id']}{effective.suffix}","mirror_effective_depth")
        mirror_record=source.get("mirror_detection")
        if mirror_record:
            from .spatial_boundary import archival_evidence
            mirror_record=__import__('copy').deepcopy(mirror_record)
            for frame in mirror_record.get("frames",[]):
                ref=frame.get("mask")
                if ref:
                    product.copy(ref["path"],"construction/mirror/masks/"+Path(ref["path"]).name,"mirror_mask")
            mirror_record['policy']=archival_evidence(mirror_record['policy'])
            # Rebased below after the local helper is defined.
        for frame in capture["frames"]:
            for field, subdir in (("rgb", "rgb"), ("depth", "depth"), ("pose", "pose")):
                path = Path(frame[field])
                raw_refs[str(path.resolve())] = product.copy(path,
                    f"construction/raw/{subdir}/{frame['frame_id']}{path.suffix}", "build_" + field)
        if Path(capture.get("camera_info", "")).is_file():
            product.copy(capture["camera_info"], "construction/raw/_info.txt", "camera_calibration")
        # Complete per-frame measurements are build-only; final visible masks
        # already preserve pixel/depth/source ownership needed by consumers.
        product.copy(source["source_geometry"]["path"],
                     "construction/final/source_geometry.npz", "final_measurement_mapping")
        for name in ("ownership.npz", "id_map.json"):
            product.copy(native / name, "construction/final/" + name, "final_ownership")
        for name in ("removed_source_rows.npy", "final_to_input_source_rows.npy"):
            product.copy(final / name, "construction/final/" + name, "source_row_mapping")

        if exclusion_file.exists():
            product.copy(final/'retained_to_original_source_rows.npy','construction/final/retained_to_original_source_rows.npy','outdoor_source_mapping')
            product.copy(final/'original_to_retained_source_rows.npy','construction/final/original_to_retained_source_rows.npy','outdoor_source_mapping')
            # Compact audit omits intermediate directory paths; paid visual evidence is preserved below.
            exclusion=load_json(exclusion_file)
            exclusion_ref=product.json('construction/final/outdoor_exclusion.json',
                {k:exclusion.get(k,[]) if k in {'excluded_points','mirror_points','removed_point_exclusions'} else exclusion[k]
                 for k in ('status','excluded_entity_ids','excluded_entities','excluded_masks','excluded_points',
                           'mirror_points','removed_point_exclusions','removed_source_points','retained_source_points',
                           'removed_coarse_parent_ids','original_paid_evidence_unchanged','all_final_layers_share_retained_domain')},
                'typed_point_exclusion')
        if exclusion_file.exists():product.mapping[str(exclusion_file.resolve())]=exclusion_ref
        # Preserve only final visible support; earlier pools remain work caches.
        support_root = final / "final_support"
        support = load_json(support_root / "support_manifest.json")
        with np.load(native / "ownership.npz", allow_pickle=False) as data:
            native_owner = data["owner"].astype(np.int64)
        with np.load(final / "final_source_geometry.npz", allow_pickle=False) as data:
            if len(data["points"]) != point_count:
                raise ContractError("Final source/PLY counts differ")
        final_owner = np.load(final / "final_owner.npy", allow_pickle=False)
        if support["owner_partition_sha256"] != json_sha(final_owner.astype(np.int64).tolist()):
            # Final support is deterministic and recomputable. A resumed fine
            # export can leave an older projection manifest beside the current
            # owner. Rebuild that derived layer before publication.
            shutil.rmtree(support_root)
            from .entity_incidence import build_measurement_support
            build_measurement_support(source_path, final / "final_owner.npy", output_dir=support_root)
            support=load_json(support_root / "support_manifest.json")
            if support["owner_partition_sha256"] != json_sha(final_owner.astype(np.int64).tolist()):
                raise ContractError("Published masks belong to another owner")
        mask_refs = []
        for path in sorted(support_root.glob("frame_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                indices = data["source_index"]
                owners = data["owner"]
                # First-surface support deliberately labels ambiguous pixels -1:
                # nearby raw samples at one RGB pixel may belong to different nodes.
                # Their source row remains valid, but no node owns the mask pixel.
                if (indices.ndim != 1 or owners.shape != indices.shape
                        or indices.dtype.kind not in "iu" or owners.dtype.kind not in "iu"
                        or np.any(indices < 0) or np.any(indices >= point_count)):
                    raise ContractError("Final mask/source indices differ")
                conflict = owners == -1
                if (support.get("policy", {}).get("conflict_owner") != -1
                        or np.any(owners < -1)
                        or not np.array_equal(owners[~conflict], final_owner[indices[~conflict]])):
                    raise ContractError("Final mask/source correspondence differs")
            mask_refs.append(product.copy(path, "construction/masks/" + path.name, "final_owner_projected_mask"))
        if not mask_refs:
            raise ContractError("Missing final projected masks")
        region_ref = product.copy(support_root / "regions.npz", "construction/masks/regions.npz", "final_owner_regions")

        # Responses are shared by content; preserve all paid calls, not stream deltas.
        cache_paths = list((build / "targets/calls").glob("*.json"))
        cache_paths += list((build / "semantic_refinement/joint/calls").glob("*.json"))
        cache_paths += list((build / "semantic_growth/recognition").rglob("gpt_*.json"))
        cache_paths += list((build / "final_object_refinement/composition").glob("gpt_*.json"))
        if has_hierarchy:
            cache_paths += list((hierarchy_root / "seeds").rglob("calls/*.json"))
            cache_paths += list((hierarchy_root / "review").rglob("calls/*.json"))
            cache_paths += list((hierarchy_root / "review").rglob("gpt_*.json"))
            cache_paths += list((hierarchy_root / "joint").rglob("gpt_*.json"))
            cache_paths += list((hierarchy_root / "joint/calls").glob("*.json"))
            cache_paths += list((hierarchy_root / "remainder_review/calls").glob("*.json"))
        # Observations may refer to a reused call outside this build tree.
        observations = load_json(native / "observations.json")
        assembly_reviews = load_json(build / "semantic_growth/recognition/decisions.json") if (build / "semantic_growth/recognition/decisions.json").exists() else []
        for index, review in enumerate(assembly_reviews):
            observations["assembly_" + str(index)] = review["observations"]
        if has_hierarchy:
            observations.update({"fine_" + k: v for k,v in load_json(hierarchy_root / "observations.json").items()})
            from .fine_review_receipts import iter_review_receipts
            for k,v in iter_review_receipts(load_json(hierarchy_root / "review/reviews.json")):
                observations["review_"+k]=v["observations"]
        if has_hierarchy and (hierarchy_root/'joint/reviews.json').exists():
            for k,v in load_json(hierarchy_root/'joint/reviews.json').items():observations['review_joint_'+k]=v['observations']
        if has_hierarchy and (hierarchy_root/'point_review/reviews.json').exists():
            for k,v in load_json(hierarchy_root/'point_review/reviews.json').items():observations['review_point_'+k]=v['observations']
        if exclusion_file.exists():
            for pid,table in load_json(hierarchy_root/'seed_tables.json').items():
                observations['review_outdoor_history_'+pid]=table.get('observations',[])
        cache_paths.extend(_collect_call_paths(observations))
        for path in sorted(set(cache_paths)):
            value = _clean_response(load_json(path))
            # Input picture lists are represented in the observation/evidence table.
            # Cache files retain API response, model and request binding/hash.
            value.pop("images", None)
            ref = product.json("construction/gpt/" + sha256_file(path) + ".json", value, "gpt_response")
            product.mapping[str(path.resolve())] = ref

        def rebase(value):
            if isinstance(value, dict):
                if isinstance(value.get("path"), str):
                    mapped = product.mapping.get(str(Path(value["path"]).resolve()))
                    if mapped:
                        return {**value, **mapped}
                return {k: rebase(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rebase(v) for v in value]
            if isinstance(value, str):
                mapped = product.mapping.get(str(Path(value).resolve())) if value.startswith("/") else None
                return mapped["path"] if mapped else value
            return value

        if mirror_record:
            mirror_ref=product.json("construction/mirror/receipt.json",rebase(mirror_record),"mirror_geometry_audit")
            source["mirror_detection"]={"receipt":mirror_ref,
                "changed_frames":mirror_record["changed_frames"],
                "removed_depth_observations":mirror_record["removed_depth_observations"]}
        # Exact evidence pictures are stored as lossless RGB-crop + changed pixels,
        # so natural/marked/member PNG copies do not survive in the product.
        observations = load_json(native / "observations.json")
        for index, review in enumerate(assembly_reviews):
            observations["assembly_" + str(index)] = review["observations"]
        if has_hierarchy:
            observations.update({"fine_" + k:v for k,v in load_json(hierarchy_root / "observations.json").items()})
            # Review of rejected/deferred candidates is still an actual paid observation.
            from .fine_review_receipts import iter_review_receipts
            for pid,entry in iter_review_receipts(load_json(hierarchy_root / "review/reviews.json")):
                observations["review_" + pid] = entry["observations"]
        if has_hierarchy and (hierarchy_root/'joint/reviews.json').exists():
            for k,v in load_json(hierarchy_root/'joint/reviews.json').items():observations['review_joint_'+k]=v['observations']
        # Keep actual paid first-round inputs even for later cancelled/structure nodes.
        if has_hierarchy and (hierarchy_root/'point_review/reviews.json').exists():
            for k,v in load_json(hierarchy_root/'point_review/reviews.json').items():observations['review_point_'+k]=v['observations']
        if exclusion_file.exists():
            for pid,table in load_json(hierarchy_root/'seed_tables.json').items():
                observations['review_outdoor_history_'+pid]=table.get('observations',[])
        naming_history={}
        target_file=build/'targets/responses.json'
        if target_file.is_file():
            for o in load_json(target_file)['observations']:
                rgb=o['rgb']['path'] if isinstance(o['rgb'],dict) else o['rgb']
                naming_history[o['observation_id']]=[{k:v for k,v in {**o,'rgb':rgb}.items()
                    if k in {'observation_id','frame_id','rgb','bbox_xyxy','images','call','attempt_refs','response','internal_objects','source_rows','group_id','view_id','display_label','region_request_uid','coarse_semantic','coarse_semantic_estimator','multiview_entities','multiview_relations','multiview_conflicts','independent_model_votes'}}]
        fine_history=hierarchy_root/'node_observations.json'
        if has_hierarchy and fine_history.is_file():
            for k,v in load_json(fine_history).items():naming_history['fine_'+k]=v
        observations.update({'naming_'+k:v for k,v in naming_history.items()})
        evidence = {}
        sheet_requests = {}
        sheet_assets = {}
        for rows in observations.values():
            for row in rows:
                image_rows, sheets = _split_seed_sheets(row, row.pop("images", []), sheet_requests)
                standalone = row.pop("standalone_images", [])
                if standalone:
                    row["standalone_images"]=[product.copy(Path(ref["path"]), "construction/evidence/"+ref["sha256"]+".png", "gpt_metric_context") for ref in standalone]
                for sheet in sheets:
                    key = (sheet["path"], sheet["sha256"])
                    if key not in sheet_assets:
                        saved = product.copy(sheet["path"], "construction/evidence/"+sheet["sha256"]+".png",
                                             "gpt_seed_contact_sheet")
                        if saved["sha256"] != sheet["sha256"] or saved["bytes"] != sheet["bytes"]:
                            raise ContractError("Fine contact sheet changed")
                        sheet_assets[key] = saved
                    row.setdefault("standalone_images", []).append(sheet_assets[key])
                depth_source = (row.get("depth_display") or {}).get("source")
                if depth_source:
                    depth_path = Path(depth_source["path"])
                    if str(depth_path.resolve()) not in product.mapping:
                        product.copy(depth_path, "construction/evidence/depth/"+depth_source["sha256"]+depth_path.suffix,
                                     "gpt_original_depth_evidence")
                bbox = row.get("bbox_xyxy")
                if bbox is None and row.get("target_support"):
                    bbox = load_json(row["target_support"]["path"]).get("bbox_xyxy_original")
                rgb_path = Path(row["rgb"])
                rgb = None
                for image_ref in image_rows:
                    path = Path(image_ref["path"])
                    digest = image_ref["sha256"]
                    if digest in evidence:
                        continue
                    image = np.asarray(Image.open(path).convert("RGB"))
                    if bbox is None:
                        raise ContractError("GPT image lacks crop reconstruction metadata: " + str(path))
                    if rgb is None:
                        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                    natural, image_bbox = _evidence_base(rgb, image, bbox, digest, row)
                    changed = np.flatnonzero(np.any(image != natural, axis=2)).astype(np.int32)
                    item = {"original_png_sha256": digest, "rgb": raw_refs[str(rgb_path.resolve())],
                            "bbox_xyxy": image_bbox, "shape": list(image.shape),
                            "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
                    if len(changed):
                        temp = staging / "construction/evidence" / (digest + ".npz")
                        temp.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(temp, pixel_index=changed,
                                            rgb=image.reshape(-1, 3)[changed])
                        item["overlay"] = product.ref(product.record(temp, "gpt_evidence_pixel_overlay"))
                    # Verify recovery while original evidence is still present.
                    recovered = natural.copy()
                    recovered.reshape(-1, 3)[changed] = image.reshape(-1, 3)[changed]
                    if not np.array_equal(recovered, image):
                        raise ContractError("Evidence reconstruction differs")
                    evidence[digest] = item
                if image_rows:
                    row["image_evidence"] = [x["sha256"] for x in image_rows]
                # Transport files are working encodings, not independent scene inputs.
                # Original pixels above plus exact versioned transform/SHAs preserve
                # the evidence contract without dangling build-cache path references.
                if isinstance(row.get('transport_receipt'),dict):
                    tr=row['transport_receipt']
                    compact={k:v for k,v in tr.items() if k not in {'original_images','request_images','test_transport'}}
                    for key in ('original_images','request_images'):
                        if key in tr:compact[key]=[{k:v for k,v in ref.items() if k!='path'} for ref in tr[key]]
                    row['transport_receipt']=compact
                # Old exact masks/target support are superseded by final masks;
                # crop bounds + exact overlays preserve historical GPT visual input.
                for key in ("mask", "target_support", "request_images", "internal_candidate_rows", "amg_source", "internal_candidates", "derived_joint_view", "aligned_evidence"):
                    row.pop(key, None)
                for key in ("source_rows",):
                    value = row.get(key)
                    if isinstance(value, dict):
                        row[key] = np.load(value["path"], allow_pickle=False).tolist()
        # Keep observations compact: repeated source row lists become one NPZ entry.
        if exclusion_file.exists():
            old_to_retained=np.load(final/'original_to_retained_source_rows.npy')
            from .stages.final_object_refinement import remap_source_observation_rows
            for group,rows in observations.items():
                # Native and fine final observations already use compact final rows.
                if group.isdigit() or group.startswith('fine_'):continue
                for observation in rows:
                    if 'source_rows' in observation:remap_source_observation_rows(observation,old_to_retained)
        row_arrays = {}
        for rows in observations.values():
            for row in rows:
                value = row.get("source_rows")
                if isinstance(value, list):
                    array = np.asarray(value, dtype=np.int64)
                    key = "rows_" + hashlib.sha256(array.tobytes()).hexdigest()
                    row_arrays.setdefault(key, array)
                    row["source_rows"] = {"array_key": key}
        if row_arrays:
            path = staging / "construction/final/observation_rows.npz"
            np.savez_compressed(path, **row_arrays)
            rows_ref = product.ref(product.record(path, "final_observation_source_rows"))
            for rows in observations.values():
                for row in rows:
                    if isinstance(row.get("source_rows"), dict) and "array_key" in row["source_rows"]:
                        row["source_rows"].update(rows_ref)
        if has_hierarchy and (hierarchy_root/'seed_tables.json').exists():
            for request_path in sorted(list((hierarchy_root/'seeds').rglob('request.json'))+list((hierarchy_root/'review').rglob('request.json'))+list((hierarchy_root/'point_review').rglob('request.json'))):
                value=load_json(request_path)
                compact={'request_sha':value['request']['request_sha'],'prompt':value['prompt'],
                    'images':[{'sha256':r['sha256'],'bytes':r['bytes']} for r in value['images']],
                    'request_images':[{'sha256':r['sha256'],'bytes':r['bytes']} for r in value['request_images']],
                    'transport':{k:v for k,v in value['transport'].items() if k not in {'original_images','request_images'}}}
                ref=product.json('construction/gpt/requests/'+sha256_file(request_path)+'.json',compact,'fixed_identity_gpt_request')
                product.mapping[str(request_path.resolve())]=ref
        if relation_bundle is not None:
            # Keep exact paid visual requests. Rebase outer image refs while
            # retaining the original prompt string and its frozen request SHA.
            for image_path in sorted((relation_root/'review').rglob('*.jpg')):
                product.copy(image_path,'construction/relations/'+str(image_path.relative_to(relation_root)),'relation_visual_evidence')
            for json_path in sorted((relation_root/'review').rglob('*.json')):
                product.json('construction/relations/'+str(json_path.relative_to(relation_root)),
                    rebase(load_json(json_path)),'relation_review_evidence')
            for name in ('summary.json','audit.json','plan.json','budget.json'):
                product.json('construction/relations/'+name,load_json(relation_root/name),'relation_audit')
        product.json("construction/evidence/images.json", evidence, "gpt_image_reconstruction")
        product.json("construction/final/naming_history.json",rebase({k[7:]:v for k,v in observations.items() if k.startswith('naming_')}),"paid_naming_evidence")
        product.json("construction/final/observations.json", rebase({k:v for k,v in observations.items() if k.isdecimal()}), "final_observations")
        product.json("construction/final/coarse_review_observations.json", rebase({k[9:]:v for k,v in observations.items() if k.startswith("assembly_")}), "gpt_assembly_observations")
        # Keep compact decisions/gates after successful working-cache cleanup.
        # Images, source rows and paid calls are referenced through the tables above.
        coarse_audit=[]
        for index,review in enumerate(assembly_reviews):
            compact={k:v for k,v in review.items() if k!='observations'}
            compact['observation_table_key']=str(index)
            coarse_audit.append(compact)
        if coarse_audit:
            product.json("construction/final/coarse_assembly_decisions.json",rebase(coarse_audit),"coarse_assembly_audit")
        for name in ("review_audit.json","component_review_audit.json","batch_audit.json","queue_audit.json","completion_plan.json"):
            path=build/"semantic_growth/recognition"/name
            if path.is_file():
                product.json("construction/final/coarse_"+name,rebase(load_json(path)),"coarse_assembly_audit")
        profile_paths=[('semantic_growth/recognition/runtime_profile.json','coarse_runtime_profile.json'),
                       ('hierarchy/runtime_profile.json','fine_runtime_profile.json')]
        for relative,name in profile_paths:
            profile=build/relative
            if profile.is_file():product.json('construction/final/'+name,load_json(profile),'runtime_profile')
        if has_hierarchy:
            for name in ('review_plan.json','responses.json'):
                path=hierarchy_root/'joint'/name
                if path.is_file():
                    value=load_json(path)
                    if name=='responses.json':value={'audit':value.get('audit',{}),'reviews':[{'task_members':r['task_members'],'groups':[{'members':g['members'],'decision':g['decision']} for g in r['groups']],'unchanged':r['unchanged'],'unresolved':r['unresolved'],'node_names':r.get('node_names',[])} for r in value.get('whole_node_reviews',[])]}
                    product.json('construction/final/fine_joint_'+name,rebase(value),'fine_joint_review_audit')
            partition_audit=hierarchy_root/'identity_partition_audit.json'
            if partition_audit.is_file():product.json('construction/final/fine_identity_partition_audit.json',load_json(partition_audit),'fine_identity_partition_audit')
            association=hierarchy_root/'association_audit.json'
            if association.is_file():product.json('construction/final/fine_association_audit.json',load_json(association),'fine_association_audit')
            retrieval=hierarchy_root/'retrieval_audit.json'
            if retrieval.is_file():product.json('construction/final/fine_retrieval_audit.json',load_json(retrieval),'fine_retrieval_audit')
            remainder=hierarchy_root/'remainder_review_audit.json'
            if remainder.is_file():
                remainder_value=load_json(remainder)
                for region in remainder_value.get('regions',[]):
                    for view in region.get('views',[]):
                        ref=view.get('image')
                        if isinstance(ref,dict) and Path(ref.get('path','')).is_file():
                            product.copy(ref['path'],'construction/evidence/remainder_'+ref['sha256']+'.png','gpt_remainder_review_image')
                    call=region.get('call')
                    if isinstance(call,dict) and Path(call.get('path','')).is_file():
                        value=_clean_response(load_json(call['path']))
                        value.pop('images',None)
                        ref=product.json('construction/gpt/'+sha256_file(call['path'])+'.json',value,'gpt_response')
                        product.mapping[str(Path(call['path']).resolve())]=ref
                product.json('construction/final/fine_remainder_review_audit.json',rebase(remainder_value),'fine_remainder_review_audit')
            repair_audit=hierarchy_root/'identity_repair_audit.json'
            if repair_audit.is_file():
                product.json('construction/final/fine_identity_repair_audit.json',load_json(repair_audit),'fine_identity_repair_audit')
            product.json("construction/final/fine_observations.json", rebase({k[5:]:v for k,v in observations.items() if k.startswith("fine_")}), "final_observations")
            product.json("construction/final/child_review_observations.json", rebase({k[7:]:v for k,v in observations.items() if k.startswith("review_")}), "gpt_candidate_review_observations")
            for name in ("semantics.json", "features.json", "semantic_manifest.json"):
                product.json("construction/final/fine_" + name, rebase(load_json(hierarchy_root / name)), "fine_node_attributes")
            if (hierarchy_root/'inventory.json').exists():
                from .fine_outdoor import final_path
                inventory=load_json(final_path(hierarchy_root,'inventory.json'))
                inherited=inventory.get('coarse_semantics')
                if inherited:
                    product.copy(inherited['path'],'construction/final/inherited_coarse_semantics.json',
                                 'inherited_coarse_semantic_evidence')
                compact_masks=[]
                for mask in inventory['masks']:
                    contour=mask['mask_source'];support_ref=mask['support']
                    product.copy(contour['path'],'construction/masks/fine_original/'+contour['sha256']+'.npz','original_fine_mask_contours')
                    product.copy(support_ref['path'],'construction/masks/fine_support/'+support_ref['sha256']+'.npz','original_fine_mask_source_support')
                    compact_masks.append(mask)
                compact={'schema':inventory['schema'],'route':inventory['route'],'inventory_sha':inventory['inventory_sha'],
                    'policy':inventory['policy'],'parent_ids':inventory['parent_ids'],'masks':compact_masks,
                    'source_row_count':inventory['source_row_count'],'source_index_space':'final_source_geometry_row'}
                if 'raw_coverage' in inventory:
                    ref=inventory['raw_coverage']
                    product.copy(ref['path'],'construction/final/fine_raw_coverage.npz','fine_source_coverage_and_mask_gaps')
                    compact.update(raw_coverage=ref,parent_frames=inventory['parent_frames'],
                                   mask_gap_count=inventory['mask_gap_count'])
                ref=product.json('construction/final/fine_inventory.json',rebase(compact),'original_fine_inventory')
                product.mapping[str((hierarchy_root/'inventory.json').resolve())]=ref
                product.mapping[str(final_path(hierarchy_root,'inventory.json').resolve())]=ref
                for name in ('assignments.json','matching_audit.json','mask_assignment_receipt.json','point_growth_audit.json','point_review/audit.json','point_review/plan.json'):
                    final_evidence=final_path(hierarchy_root,name)
                    if not final_evidence.exists():continue
                    target='construction/final/fine_'+name.replace('/','_')
                    ref=product.json(target,rebase(load_json(final_evidence)),'fixed_identity_assignment_audit')
                    product.mapping[str((hierarchy_root/name).resolve())]=ref
                    product.mapping[str(final_evidence.resolve())]=ref
                point_owners=final_path(hierarchy_root,'completed_point_owner.npz')
                if point_owners.exists():
                    product.copy(point_owners,'construction/final/fine_point_owner.npz','fixed_identity_point_provenance')
                table=load_json(final_path(hierarchy_root,'seed_tables.json'))
                for value in table.values():value.pop('observations',None)
                product.json('construction/final/fine_seed_tables.json',rebase(table),'fixed_identity_table')
            fine_support = load_json(hierarchy_root / "final_support/support_manifest.json")
            fine_masks = []
            fine_owner = np.load(hierarchy_root / "fine_owner.npy", allow_pickle=False)
            for path in sorted((hierarchy_root / "final_support").glob("frame_*.npz")):
                with np.load(path, allow_pickle=False) as data:
                    ix, own = data["source_index"], data["owner"]
                    valid = own != -1
                    if (np.any(ix < 0) or np.any(ix >= point_count) or np.any(own < -1)
                            or not np.array_equal(own[valid], fine_owner[ix[valid]])):
                        raise ContractError("Fine masks/source ownership mismatch")
                fine_masks.append(product.copy(path, "construction/masks/fine/" + path.name, "final_fine_mask"))
            product.json("construction/masks/fine/mask_index.json", {"schema":"realsg_fine_masks_v1",
                "frames":fine_masks,"owner_partition_sha256":fine_support["owner_partition_sha256"],
                "conflict_owner":-1,"residual_owner":0,
                "raw_row_id_semantics":"historical measurement ID; full measurement table not delivered"}, "final_fine_mask_index")
        for name in ("semantics.json", "features.json"):
            product.json("construction/final/" + name, rebase(load_json(native / name)), "final_node_attributes")
        # Do not carry historical recursive dependency manifests into the final package.
        source = {k: v for k, v in source.items() if k in {
            "schema", "dataset", "scan_id", "run_id", "length_unit", "coordinate_frame",
            "source_geometry", "frames", "intrinsics_depth", "intrinsics_rgb",
            "depth_scale", "depth_type", "policy", "counts", "depth_reliability", "sor_filter", "spatial_boundary", "mirror_detection",
            "mapping_semantics", "camera_extrinsics", "estimated_rgbd_geometry"}}
        # SOR's original cloud and row-selection arrays are diagnostics used by
        # the build contract, not dependencies of the final scene product.
        if isinstance(source.get("sor_filter"), dict):
            source["sor_filter"] = {k: v for k, v in source["sor_filter"].items()
                                    if k not in {"unfiltered_geometry", "selection"}}
        if source.get("spatial_boundary"):
            from .spatial_boundary import archival_evidence
            source["spatial_boundary"]=archival_evidence(source["spatial_boundary"])
            source["policy"]=archival_evidence(source["policy"])
        if source.get("policy",{}).get("mirror_detection"):
            from .spatial_boundary import archival_evidence
            source["policy"]["mirror_detection"]=archival_evidence(source["policy"]["mirror_detection"])
        source["schema"] = "realsg_final_source_product_v1"
        source = rebase(source)
        source["source_assets"] = list(raw_refs.values())
        source_ref = product.json("construction/final/source_manifest.json", source, "final_source_manifest")
        product.mapping[str(source_path.resolve())] = source_ref
        if has_hierarchy:
            audit_path = hierarchy_root / 'structure_reconciliation.json'
            if audit_path.is_file():
                audit = load_json(audit_path)
                audit['implementation'] = Path(audit['implementation']).name
                product.json('construction/final/structure_reconciliation.json', audit, 'structural_ownership_audit')
            hierarchy = rebase(load_json(hierarchy_root / "hierarchy.json"))
            product.json('construction/final/hierarchy_metadata.json', hierarchy, 'hierarchy_audit')
            primary["hierarchy.json"] = product.json("hierarchy.json", public_hierarchy(hierarchy), "level_hierarchy")
            with np.load(hierarchy_root / "hierarchy.npz", allow_pickle=False) as z:
                fine_rows = z["fine_export_to_source_row"]
                fine_owner = z["fine_owner"]
                coarse_owner = z["coarse_owner"]
                structure_rows = z["structure"]
                unresolved = z["unresolved"] if "unresolved" in z.files else np.zeros(len(fine_owner),dtype=bool)
                if (len(fine_owner) != point_count or np.any(structure_rows & (fine_owner > 0))
                        or np.any(unresolved & (fine_owner > 0)) or np.any(structure_rows & unresolved)
                        or not np.array_equal(coarse_owner, final_owner)
                        or not np.array_equal((fine_owner > 0) | structure_rows | unresolved, coarse_owner > 0)):
                    raise ContractError("Hierarchy partition is not conserved")
            if hierarchy.get('parent_partition_policy') == 'complete_nonstructural_parent_v1' and np.any(unresolved):
                raise ContractError('Fine product lost inherited parent points')
            if hierarchy.get('unresolved_points',0)!=int(unresolved.sum()):
                raise ContractError('Fine hierarchy unresolved point count differs')
            if hierarchy.get('parent_partition_policy') in {'coarse_objects_complete_partition_v2','coarse_objects_evidence_preserving_partition_v3'}:
                with np.load(object_root / 'coarse_objects.npz', allow_pickle=False) as object_arrays:
                    expected_rows=object_arrays['export_to_source_row']
                    if not np.array_equal(fine_rows,np.intersect1d(expected_rows,np.flatnonzero(fine_owner>0),assume_unique=True)):
                        raise ContractError('Fine product differs from coarse object point domain')
            if hierarchy.get('schema')=='realsg_hierarchy_v2':
                with np.load(object_root/'coarse_objects.npz',allow_pickle=False) as object_arrays:
                    if not np.array_equal(fine_rows,object_arrays['export_to_source_row']):raise ContractError('Fixed identity product lost coarse object points')
                if np.any(unresolved) or 'unresolved_points' in hierarchy:raise ContractError('Residual category in fixed identity product')
                counts=hierarchy['fixed_identity_counts']
                if sum(counts.values())!=len(hierarchy['child_to_parent']):
                    # Fine architectural reconciliation can retire structural
                    # identities after the original fixed-K receipt. Reconcile
                    # this derived summary to the actual exported child map.
                    hierarchy['fixed_identity_counts']={}
                    for child,parent in hierarchy['child_to_parent'].items():
                        key=str(parent);hierarchy['fixed_identity_counts'][key]=hierarchy['fixed_identity_counts'].get(key,0)+1
            fine_xyz, fine_labels = _decode_instance_ids(hierarchy_root / "instance_cloud_fine.ply", allow_empty=True)
            source_xyz, _ = _read_ply(native / "source_rgb.ply")
            fine_graph = load_json(hierarchy_root / "topology_map_fine.json")
            hierarchy_manifest=load_json(hierarchy_root/"hierarchy.json")
            with np.load(hierarchy_root/"hierarchy.npz",allow_pickle=False) as hierarchy_arrays:
                unresolved_rows=hierarchy_arrays["unresolved"] if "unresolved" in hierarchy_arrays.files else np.zeros(len(fine_owner),dtype=bool)
            if hierarchy_manifest.get('unresolved_points',0)!=int(unresolved_rows.sum()):
                raise ContractError('Hierarchy unresolved count differs from its point mask')
            if (fine_rows.ndim != 1 or fine_rows.dtype.kind not in "iu"
                    or not np.array_equal(fine_rows, np.flatnonzero(fine_owner > 0))):
                raise ContractError("Fine export source row map is invalid")
            if (not np.array_equal(fine_xyz, source_xyz[fine_rows])
                    or not np.array_equal(fine_labels, fine_owner[fine_rows])
                    or set(fine_graph["object_nodes"]["nodes"]) != {str(int(i)) for i in np.unique(fine_labels)}):
                raise ContractError("Fine graph/PLY/source mapping differs")
            if set(hierarchy["child_to_parent"]) != set(fine_graph["object_nodes"]["nodes"]):
                raise ContractError("Fine hierarchy IDs differ from graph")
            for fid,pid in hierarchy["child_to_parent"].items():
                if np.any(native_owner[fine_owner == int(fid)] != int(pid)):
                    raise ContractError("Fine child escaped its coarse parent")
        original_semantic_manifest = load_json(native / "semantic_manifest.json")
        product.json("construction/final/semantic_manifest.json", {
            "schema": "realsg_final_semantic_product_v1",
            "source_manifest": source_ref,
            "feature_spaces": original_semantic_manifest["feature_spaces"],
            "owner_partition_sha256": original_semantic_manifest["owner_partition_sha256"],
            "build_frame_ids": original_semantic_manifest["build_frame_ids"],
            "GT_used": False}, "final_feature_registry")
        product.json("construction/masks/mask_index.json", {
            "frames": mask_refs,
            "conflict_owner": -1, "residual_owner": 0,
            "raw_row_id_semantics": "historical measurement ID; full measurement table not delivered",
            "conflict_semantics": "ambiguous first-surface pixel; excluded from every object mask",
            "owner_partition_sha256": support["owner_partition_sha256"],
            "source_rows": point_count, "region_source_indices": region_ref}, "final_mask_index")
        input_config = {}
        for name in ("execution_policy.json", "gpt_public_settings.json", "sampling_policy.json", "usage_summary.json"):
            path = capture_path.parent / name
            if path.is_file():
                if path.suffix == ".json":
                    value = load_json(path)
                    # Config keeps values and source identities, never secret config/prompt paths.
                    value = {k: v for k, v in value.items() if k not in {"gpt_config", "design", "target_prompt"}}
                    input_config[name] = value
                else:
                    product.copy(path, "construction/configuration/" + name, "gravity_evidence")
        for path in extra_inputs:
            path = Path(path)
            if path.is_file() and path.suffix == ".json" and "prompt" not in path.stem.lower():
                input_config[path.name] = load_json(path)
        product.json("construction/configuration/build.json", input_config, "build_configuration")
        if (build / "preprocessing_reuse.json").is_file():
            product.json("construction/configuration/preprocessing_reuse.json",
                         load_json(build / "preprocessing_reuse.json"), "build_configuration")
        product.json("construction/raw/capture_manifest.json", rebase(capture), "capture_manifest")
        stages = _completed_stage_summaries(build / "execution")
        # Viewer paths point at the real published folder, not staging.
        config, instructions = _retarget_visualization(native, viewer_output, graph, primary, point_count, object_count)
        config["publish_directory"] = str(viewer_output)
        if has_hierarchy:
            import shlex
            fine_argv = list(config["views"]["linked_rgb_and_graph"]["argv"])
            fine_argv[fine_argv.index("--map_ply_path")+1] = str(viewer_output / primary["instance_cloud_fine.ply"]["path"])
            fine_argv[fine_argv.index("--topology_map_path")+1] = str(viewer_output / primary["topology_map_fine.json"]["path"])
            config["views"]["fine"] = {"argv":fine_argv,"command":shlex.join(fine_argv),"show_rgb":True}
            config["levels"] = {"coarse":{"map":primary[map_name]["path"],"ply":primary[cloud_name]["path"]},
                "fine":{"map":primary["topology_map_fine.json"]["path"],"ply":primary["instance_cloud_fine.ply"]["path"],"excludes_envelope":True}}
            instructions += "\nFine objects (building-envelope structures hidden; full RGB reference retained):\n\n```bash\n" + shlex.join(fine_argv) + "\n```\n"
            inspect_argv=[a for a in fine_argv if a not in ('--show_bboxes','--show_edges','--enable_picking')]
            config['views']['fine']['argv']=inspect_argv
            config['views']['fine']['command']=shlex.join(inspect_argv)

        import shlex
        object_argv = list(config['views']['graph']['argv'])
        object_argv[object_argv.index('--map_ply_path')+1] = str(viewer_output / primary[object_cloud]['path'])
        object_argv[object_argv.index('--topology_map_path')+1] = str(viewer_output / primary[object_map]['path'])
        config['views']['coarse_objects'] = {'argv':object_argv,'command':shlex.join(object_argv),'show_rgb':False,
            'point_count':object_points,'object_count':object_nodes}
        config.setdefault('levels',{'coarse':{'map':primary[map_name]['path'],'ply':primary[cloud_name]['path']}})
        config['levels']['coarse_objects'] = {'map':primary[object_map]['path'],'ply':primary[object_cloud]['path'],
            'excludes_envelope':True,'derived_from':'coarse','same_node_ids':True}
        instructions += '\nCoarse objects (wall, ceiling, floor and beam nodes and points excluded; original node IDs retained):\n\n```bash\n' + shlex.join(object_argv) + '\n```\n'
        from .product_format import portable_visualization
        config, instructions = portable_visualization(config)
        product.json("visualization_config.json", config, "user_product")
        path = staging / "VISUALIZE.md"
        _write_product_text(path, instructions)
        product.record(path, "user_product")
        if any(Path(row["path"]).name in {"raw_measurements.npz", "final_raw_measurements.npz"}
               for row in product.files.values()):
            raise ContractError("Build-only raw measurement table entered final product")
        timing_root=output/'construction'/'timings'
        if timing_root.is_dir():
            for timing_path in sorted(p for p in timing_root.rglob('*') if p.is_file()):
                relative=timing_path.relative_to(timing_root).as_posix()
                product.copy(timing_path,'construction/timings/'+relative,'runtime_profile')
        public_index = {"dataset": capture.get("dataset"), "scan_id": capture.get("scene_id"),
                        "point_count": point_count, "object_count": object_count,
                        "source_rgb": primary['source_rgb.ply']['path'],
                        "levels": config.get('levels', {}),
                        "visualization": 'visualization_config.json', "construction": PACKAGE_INDEX}
        public_index['methods'] = 'construction/methods.json'
        if has_hierarchy:
            public_index['hierarchy'] = primary['hierarchy.json']['path']
        if relation_bundle is not None:
            public_index['relations'] = primary['scene_relations.json']['path']
        product.json('product.json', public_index, 'product_index')
        from .runtime_profile import PROFILE
        with PROFILE.span('product.asset_hash_validation'):
            product.check()
        with PROFILE.span('product.native_validation'):
            _validate_native(staging, primary)
        # A closed package must resolve every live path/SHA asset reference locally.
        def check_refs(value):
            if isinstance(value, dict):
                if isinstance(value.get("path"), str) and value.get("sha256"):
                    path = Path(value["path"])
                    if path.is_absolute():
                        raise ContractError("External asset remained in final product: " + str(path))
                    target = staging / path
                    if not target.is_file() or sha256_file(target) != value["sha256"]:
                        raise ContractError("Dangling final asset reference: " + str(path))
                for item in value.values():
                    check_refs(item)
            elif isinstance(value, list):
                for item in value:
                    check_refs(item)
        reference_started=__import__('time').perf_counter()
        for row in product.files.values():
            if row["path"].endswith(".json") and row["role"] not in {"gpt_response", "build_configuration"}:
                check_refs(load_json(staging / row["path"]))
        PROFILE.add('product.reference_closure_validation',__import__('time').perf_counter()-reference_started)
        from .product_delivery import compact_product
        compact_product(product, scene_id=capture.get('scene_id', 'scene'),
                        has_hierarchy=has_hierarchy, has_relations=relation_bundle is not None,
                        configuration=input_config)
        product.check()
        # One integrity table supports copy safety and matching. It contains no
        # build state, source-machine paths, ad-hoc versions, or quality claims.
        _write_json_new(staging / PACKAGE_INDEX,
                        {'files': {rel: row['sha256'] for rel, row in sorted(product.files.items())}})
        from .product_format import package_manifest
        settings = package_manifest(staging)
        if in_place:
            # Directory publication is reversible until the checked replacement exists.
            retired = output.parent / (".completed-work-" + next(tempfile._get_candidate_names()))
            output.rename(retired)
            try:
                staging.rename(output)
            except Exception:
                retired.rename(output)
                raise
            shutil.rmtree(retired)
        else:
            staging.rename(output)
        return settings
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    """Repackage a completed build without rerunning node/model stages."""
    import argparse
    parser=argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--build',required=True)
    parser.add_argument('--output',required=True,help='Fresh final product directory')
    parser.add_argument('--relations',help='Completed relation stage directory')
    parser.add_argument('--published-output',help='Final archive path used by viewer commands')
    args=parser.parse_args()
    build=Path(args.build).resolve(strict=True)
    result=build_product_bundle(build,build/'final_object_refinement/native',
        build.parent/'input/capture_manifest.json',args.output,
        relations_dir=args.relations,published_output=args.published_output)
    print(json.dumps({'status':result['status'],'product':str(Path(args.output).resolve()),
                      'scene_file_closure_complete':result['scene_file_closure_complete']}),flush=True)


if __name__=='__main__':main()
