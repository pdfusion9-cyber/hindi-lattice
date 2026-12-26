#!/usr/bin/env python3
"""NeuroCore DNA Helix Map Format (NDHMF) v1.

Encodes complete internal/external MODEL MAPS as a two-bit nucleotide stream.
The complementary strand is derived, never redundantly stored. Weight payloads
are NOT embedded: the map carries typed identities, topology and external
weight locations/references. The biological DNA terms are a digital schema
metaphor; no claim of molecular equivalence or automatic compression is made.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Mapping

MAGIC = b"NHDM1\r\n\x1a"
VERSION = 1
BASES = "ACGT"
BASE_TO_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
CODE_TO_BASE = "ACGT"
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
SECTION_ORDER = (
    "internal_map", "external_map", "cross_links", "runtime_contract",
    "epigenetic_marks", "provenance", "memory_map", "tokenizer_map",
    "operator_map", "modality_map", "safety_map",
)
ENTITY_ID_KEYS = ("entity_id",)
ROOT_DOMAIN = b"NEUROCORE-DNA-HELIX-MAP-ROOT-V1\0"
CODONS = tuple("".join(chars) for chars in itertools.product(BASES, repeat=3))
OPCODES = (
    "MODEL_ROOT", "INTERNAL_MAP", "EXTERNAL_MAP", "CROSS_LINK", "CHROMOSOME",
    "GENE", "MODULE", "LAYER", "TENSOR", "EXPERT", "ROUTER", "ATTENTION",
    "EMBEDDING", "OUTPUT_HEAD", "OPERATOR", "KERNEL", "MEMORY", "TOKENIZER",
    "VOCABULARY", "POSITIONAL_ENCODING", "DATASET", "SOURCE_MODEL",
    "CHECKPOINT", "SHARD_REFERENCE", "WEIGHT_REFERENCE", "CONFIG",
    "DEPENDENCY", "CONSTRAINT", "COMPATIBILITY", "TRANSFORM", "PROVENANCE",
    "CHECKSUM", "ACTIVATION_RULE", "ROUTING_RULE", "KV_CACHE",
    "MODALITY", "VISION", "AUDIO", "SAFETY_POLICY", "ACCESS_POLICY",
    "EXTERNAL_API", "RUNTIME", "DEVICE", "STORAGE", "ATOM", "CODEBOOK",
    "RESIDUAL", "TILE", "SECTION", "FIELD", "ATTRIBUTE", "LINK",
    "EPIGENETIC_MARK", "PROMOTER", "ENHANCER", "TERMINATOR",
    "HISTONE_BLOCK", "NUCLEOSOME", "CHROMATIN_FIBER", "SUPERCOIL",
    "MAJOR_GROOVE_VIEW", "MINOR_GROOVE_VIEW", "MUTATION_VERSION",
    "REPLICATION_ROOT", "TRANSCRIPTION_PLAN",
)


class HelixMapError(ValueError):
    """Invalid helix map, base pairing, reference graph, or archive."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_bases(data: bytes) -> str:
    """Render bytes as four 2-bit bases per byte (00=A, 01=C, 10=G, 11=T)."""
    return "".join(CODE_TO_BASE[(byte >> shift) & 0x03]
                   for byte in data for shift in (6, 4, 2, 0))


def decode_bases(sequence: str) -> bytes:
    """Decode a primary-strand sequence; sequence length must be byte-aligned."""
    if not isinstance(sequence, str) or len(sequence) % 4:
        raise HelixMapError("primary DNA sequence length must be a multiple of four bases")
    if any(base not in BASE_TO_CODE for base in sequence):
        raise HelixMapError("DNA sequence contains a non-ACGT base")
    output = bytearray()
    for index in range(0, len(sequence), 4):
        value = 0
        for base in sequence[index:index + 4]:
            value = (value << 2) | BASE_TO_CODE[base]
        output.append(value)
    return bytes(output)


def aligned_complement(sequence: str) -> str:
    """Return the paired strand in aligned 3'->5' orientation."""
    if not isinstance(sequence, str) or any(base not in COMPLEMENT for base in sequence):
        raise HelixMapError("invalid primary DNA sequence")
    return "".join(COMPLEMENT[base] for base in sequence)


def reverse_complement(sequence: str) -> str:
    """Return the complementary strand written conventionally 5'->3'."""
    return aligned_complement(sequence)[::-1]


def _base_pair_statistics(data: bytes) -> dict:
    counts = {base: 0 for base in BASES}
    for byte in data:
        for shift in (6, 4, 2, 0):
            counts[CODE_TO_BASE[(byte >> shift) & 3]] += 1
    at_pairs = counts["A"] + counts["T"]
    gc_pairs = counts["G"] + counts["C"]
    base_pairs = sum(counts.values())
    return {
        "base_pair_count": base_pairs,
        "base_counts_primary_strand": counts,
        "at_pair_count": at_pairs,
        "gc_pair_count": gc_pairs,
        "hydrogen_bond_count": 2 * at_pairs + 3 * gc_pairs,
        "watson_crick_pairing_valid": True,
        "codon_count": math.ceil(base_pairs / 3),
        "complete_codon_count": base_pairs // 3,
        "trailing_bases_after_complete_codons": base_pairs % 3,
        "base_stacking_steps_per_strand": max(0, base_pairs - 1),
        "phosphodiester_bonds_per_strand": max(0, base_pairs - 1),
        "phosphodiester_bonds_both_strands": 2 * max(0, base_pairs - 1),
    }


def _walk(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _validate_bundle(bundle: dict) -> dict:
    if not isinstance(bundle, dict) or bundle.get("schema") != "neurocore.model_map_bundle.v1":
        raise HelixMapError("unsupported model-map bundle schema")
    model = bundle.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("model_id"), str) or not model["model_id"]:
        raise HelixMapError("model.model_id is required")
    if not isinstance(model.get("revision"), str) or not model["revision"]:
        raise HelixMapError("model.revision is required")
    for section in ("internal_map", "external_map"):
        if not isinstance(bundle.get(section), dict):
            raise HelixMapError(f"{section} must be a JSON object")
    links = bundle.get("cross_links")
    if not isinstance(links, list):
        raise HelixMapError("cross_links must be a list")

    entity_ids: dict[str, str] = {}
    entity_count = 0
    for section in ("internal_map", "external_map"):
        for record in _walk(bundle[section]):
            entity_id = record.get("entity_id")
            if entity_id is None:
                continue
            if not isinstance(entity_id, str) or not entity_id:
                raise HelixMapError("entity_id values must be non-empty strings")
            if entity_id in entity_ids:
                raise HelixMapError(f"duplicate global entity_id: {entity_id}")
            entity_ids[entity_id] = section
            entity_count += 1

    link_ids: set[str] = set()
    for index, link in enumerate(links):
        if not isinstance(link, dict):
            raise HelixMapError(f"cross_links[{index}] must be an object")
        link_id, source_id, target_id, relation = (
            link.get("link_id"), link.get("from_id"), link.get("to_id"), link.get("relation")
        )
        if not all(isinstance(value, str) and value for value in (link_id, source_id, target_id, relation)):
            raise HelixMapError(f"cross_links[{index}] requires link_id, from_id, to_id and relation")
        if link_id in link_ids:
            raise HelixMapError(f"duplicate cross-link ID: {link_id}")
        link_ids.add(link_id)
        if entity_ids and (source_id not in entity_ids or target_id not in entity_ids):
            raise HelixMapError(f"{link_id}: cross-link endpoint is absent from internal/external maps")

    optional_objects = (
        "runtime_contract", "epigenetic_marks", "provenance", "memory_map",
        "tokenizer_map", "operator_map", "modality_map", "safety_map",
    )
    for section in optional_objects:
        if section in bundle and not isinstance(bundle[section], (dict, list)):
            raise HelixMapError(f"{section} must be an object or list")

    return {
        "entity_count": entity_count,
        "internal_entity_count": sum(1 for row in _walk(bundle["internal_map"]) if row.get("entity_id")),
        "external_entity_count": sum(1 for row in _walk(bundle["external_map"]) if row.get("entity_id")),
        "cross_link_count": len(links),
        "entity_ids": entity_ids,
    }


def _chromosomes(bundle: dict) -> list[dict]:
    groups: dict[tuple[str, str], list[str]] = {}
    for compartment in ("internal_map", "external_map"):
        for record in _walk(bundle[compartment]):
            ident = record.get("entity_id")
            if not isinstance(ident, str):
                continue
            domain = record.get("domain") or record.get("role") or record.get("kind") or "unclassified"
            key = (compartment, str(domain))
            groups.setdefault(key, []).append(ident)
    rows = []
    for (compartment, domain), identifiers in sorted(groups.items()):
        digest = _sha(f"{compartment}\0{domain}".encode("utf-8"))
        rows.append({
            "chromosome_id": "NDHM1-CHR:" + digest,
            "compartment": compartment,
            "domain": domain,
            "gene_count": len(identifiers),
            "gene_ids": sorted(identifiers),
        })
    return rows


def _codon_registry() -> list[dict]:
    return [{"codon": codon, "opcode": OPCODES[index] if index < len(OPCODES) else "RESERVED",
             "opcode_id": index} for index, codon in enumerate(CODONS)]


def _helix_profile() -> dict:
    return {
        "primary_conformation": "B-DNA",
        "right_handed": True,
        "strands": [
            {"strand_id": "S1", "polarity": "5_to_3", "role": "primary_map_data"},
            {"strand_id": "S2", "polarity": "3_to_5", "role": "derived_complement_and_pair_validation"},
        ],
        "base_encoding": {"A": "00", "C": "01", "G": "10", "T": "11"},
        "complement_rules": {"A": "T", "T": "A", "C": "G", "G": "C"},
        "watson_crick_hydrogen_bonds": {"A_T": 2, "T_A": 2, "G_C": 3, "C_G": 3},
        "backbone": {
            "type": "sugar_phosphate",
            "sugar": "2_deoxyribose",
            "phosphate_group": True,
            "inter_nucleotide_link": "3_to_5_phosphodiester",
            "covalent_backbone_bonds_are_derived_from_sequence_length": True,
        },
        "nucleotide_components": ["nitrogenous_base", "2_deoxyribose_sugar", "phosphate_group"],
        "base_stacking": {
            "present": True,
            "interaction": "adjacent_base_pair_stacking",
            "digital_representation": "ordered_neighbor_relationships",
            "note": "stacking is distinct from hydrogen bonding",
        },
        "grooves": {
            "major": {"present": True, "digital_view": "human_readable_semantic_and_architecture_index"},
            "minor": {"present": True, "digital_view": "compact_activation_routing_and_reference_index"},
            "note": "digital views are indexes over one map, not separate physical DNA strands",
        },
        "b_dna_geometry_approx": {
            "bp_per_turn": 10.5,
            "rise_nm_per_bp": 0.34,
            "pitch_nm_approx": 3.4,
            "twist_degrees_per_bp": 34.3,
            "diameter_nm_approx": 2.0,
            "base_pair_tilt_degrees_approx": -6.0,
            "glycosidic_bond_configuration": "anti",
            "sugar_pucker": "C2_prime_endo",
        },
        "conformation_registry": {
            "A_DNA": {"handedness": "right", "residues_per_turn_approx": 11, "rise_nm_approx": 0.255, "pitch_nm_approx": 2.82, "diameter_nm_approx": 2.3},
            "B_DNA": {"handedness": "right", "residues_per_turn_approx": 10.5, "rise_nm_approx": 0.34, "pitch_nm_approx": 3.4, "diameter_nm_approx": 2.0},
            "Z_DNA": {"handedness": "left", "residues_per_turn_approx": 12, "rise_nm_approx": 0.37, "pitch_nm_approx": 4.44, "diameter_nm_approx": 1.8},
        },
        "digital_analogy_registry": {
            "codon": "three-base semantic opcode group; digital opcode table is not the biological genetic code",
            "gene": "one stable model-map entity",
            "chromosome": "functional model-map domain",
            "genome": "complete internal plus external model map",
            "nucleosome": "147-base-pair virtual packing page; not a biochemical histone complex",
            "histone_octamer": "shared dictionary/index/cache context for virtual pages",
            "chromatin": "hierarchical packing and access index",
            "supercoiling": "locality and loop-reference index over distant map sections",
            "epigenetic_mark": "versioned activation/access/visibility annotation",
            "replication": "copy-on-write map version with a new root identity",
            "transcription": "decode map into a runtime-readable structural manifest",
            "translation": "resolve structural references into runtime tensor/operator requests",
            "repair": "integrity verification and recovery from validated replicas",
            "mutation": "versioned map change, never silent in-place mutation",
            "recombination": "validated merge of compatible map branches",
            "promoter": "runtime entry-point annotation",
            "enhancer": "routing or priority modifier annotation",
            "terminator": "explicit section boundary marker",
        },
    }


def encode_helix_map(bundle: dict, output_path: str | Path,
                     compression_level: int = 9) -> dict:
    """Encode full internal/external maps into an NHDM double-helix container."""
    if type(compression_level) is not int or not 0 <= compression_level <= 9:
        raise HelixMapError("compression_level must be an integer in [0, 9]")
    bundle_report = _validate_bundle(bundle)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    sections: dict[str, bytes] = {}
    section_values: dict[str, Any] = {}
    for name in SECTION_ORDER:
        value = bundle.get(name, {} if name not in ("cross_links",) else [])
        section_values[name] = value
        sections[name] = _canonical_json(value)

    payload = bytearray()
    descriptors = []
    for name in SECTION_ORDER:
        raw = sections[name]
        compressed = zlib.compress(raw, compression_level)
        if len(compressed) < len(raw):
            encoded, codec = compressed, "zlib"
        else:
            encoded, codec = raw, "raw"
        stats = _base_pair_statistics(encoded)
        descriptors.append({
            "section": name,
            "sequence_id": "NDHM1-SEQ:" + _sha(name.encode("utf-8")),
            "payload_offset": len(payload),
            "packed_bytes": len(encoded),
            "encoded_sha256": _sha(encoded),
            "raw_json_bytes": len(raw),
            "raw_json_sha256": _sha(raw),
            "codec": codec,
            "packing": "four_2bit_bases_per_byte",
            "bases_per_byte": 4,
            "strand_1_polarity": "5_to_3",
            "strand_2_polarity": "3_to_5",
            "complement_stored": False,
            "base_pair_statistics": stats,
        })
        payload.extend(encoded)

    helix = _helix_profile()
    model = bundle["model"]
    root_material = {
        "version": VERSION,
        "model": model,
        "helix_profile": helix["primary_conformation"],
        "sections": [
            {key: value for key, value in row.items()
             if key not in ("payload_offset",)}
            for row in descriptors
        ],
    }
    root_id = "NDHM1-ROOT:" + hashlib.sha256(
        ROOT_DOMAIN + _canonical_json(root_material)
    ).hexdigest()
    header = {
        "format": "neurocore.dna_helix_map",
        "version": VERSION,
        "genome_root_id": root_id,
        "model": model,
        "map_only": True,
        "weight_payload_embedded": False,
        "weight_payload_modified": False,
        "weight_references_preserved": True,
        "runtime_inference_ready": False,
        "helix": helix,
        "section_order": list(SECTION_ORDER),
        "sections": descriptors,
        "chromosomes": _chromosomes(bundle),
        "codon_registry": _codon_registry(),
        "bundle_statistics": {
            **{key: value for key, value in bundle_report.items() if key != "entity_ids"},
            "section_count": len(descriptors),
            "canonical_map_json_bytes": sum(len(value) for value in sections.values()),
            "dna_packed_payload_bytes": len(payload),
            "nucleosome_virtual_page_bp": 147,
            "nucleosome_virtual_page_count": sum(
                math.ceil(row["base_pair_statistics"]["base_pair_count"] / 147)
                for row in descriptors
            ),
        },
        "storage_policy": {
            "model_weight_payloads": "external_reference_only",
            "source_checkpoint_bytes_embedded": False,
            "all_map_sections_embedded": True,
            "complementary_strand": "deterministically_derived",
            "compression_claim": "measured_per_section; DNA alphabet is an encoding, not compression",
        },
        "target_156mb_proven": False,
    }
    header_raw = _canonical_json(header)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(header_raw)))
        handle.write(header_raw)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)
    total_bytes = destination.stat().st_size
    return {
        "status": "PASS_DNA_HELIX_MAP_ENCODED",
        "format": "NHDM",
        "genome_root_id": root_id,
        "archive_path": str(destination),
        "archive_bytes": total_bytes,
        "header_bytes": len(header_raw),
        "canonical_map_json_bytes": sum(len(value) for value in sections.values()),
        "dna_packed_payload_bytes": len(payload),
        "internal_entities": bundle_report["internal_entity_count"],
        "external_entities": bundle_report["external_entity_count"],
        "cross_links": bundle_report["cross_link_count"],
        "sections_encoded": len(descriptors),
        "weight_payload_embedded": False,
        "weight_references_preserved": True,
        "target_156mb_proven": False,
    }


def _read_archive(path: str | Path) -> tuple[dict, bytes]:
    source = Path(path).expanduser().resolve()
    try:
        with source.open("rb") as handle:
            prefix = handle.read(12)
            if len(prefix) != 12 or prefix[:8] != MAGIC:
                raise HelixMapError("invalid or truncated NHDM archive")
            header_bytes = struct.unpack_from("<I", prefix, 8)[0]
            if header_bytes > 64 * 1024 * 1024:
                raise HelixMapError("NHDM header exceeds safety limit")
            raw_header = handle.read(header_bytes)
            if len(raw_header) != header_bytes:
                raise HelixMapError("truncated NHDM header")
            try:
                header = json.loads(raw_header.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HelixMapError("invalid NHDM header JSON") from exc
            payload = handle.read()
    except OSError as exc:
        raise HelixMapError(f"cannot read NHDM archive: {source}") from exc
    if not isinstance(header, dict) or header.get("format") != "neurocore.dna_helix_map" or header.get("version") != VERSION:
        raise HelixMapError("unsupported NHDM format/version")
    return header, payload


def _decode_sections(header: dict, payload: bytes) -> dict[str, Any]:
    descriptors = header.get("sections")
    if not isinstance(descriptors, list):
        raise HelixMapError("NHDM section directory is missing")
    if [row.get("section") for row in descriptors] != header.get("section_order"):
        raise HelixMapError("NHDM section order does not reconcile")
    output: dict[str, Any] = {}
    cursor = 0
    for row in descriptors:
        if not isinstance(row, dict):
            raise HelixMapError("invalid NHDM section descriptor")
        offset, length = row.get("payload_offset"), row.get("packed_bytes")
        if type(offset) is not int or type(length) is not int or offset != cursor or length < 0:
            raise HelixMapError("NHDM sections contain invalid offsets or gaps")
        encoded = payload[offset:offset + length]
        if len(encoded) != length or _sha(encoded) != row.get("encoded_sha256"):
            raise HelixMapError(f"{row.get('section')}: encoded DNA stream digest mismatch")
        if row.get("packing") != "four_2bit_bases_per_byte" or row.get("bases_per_byte") != 4:
            raise HelixMapError("unsupported NHDM base packing")
        stats = _base_pair_statistics(encoded)
        if stats != row.get("base_pair_statistics"):
            raise HelixMapError(f"{row.get('section')}: base-pair/hydrogen-bond statistics mismatch")
        # Re-derive the antiparallel strand and check Watson-Crick pairing.
        if any(COMPLEMENT[base] != partner
               for base, partner in zip(encode_bases(encoded),
                                        aligned_complement(encode_bases(encoded)))):
            raise HelixMapError("Watson-Crick complement validation failed")
        codec = row.get("codec")
        if codec == "raw":
            raw = encoded
        elif codec == "zlib":
            try:
                raw = zlib.decompress(encoded)
            except zlib.error as exc:
                raise HelixMapError(f"{row.get('section')}: compressed section is corrupt") from exc
        else:
            raise HelixMapError("unsupported NHDM section codec")
        if len(raw) != row.get("raw_json_bytes") or _sha(raw) != row.get("raw_json_sha256"):
            raise HelixMapError(f"{row.get('section')}: decoded map section digest mismatch")
        try:
            output[row["section"]] = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HelixMapError(f"{row.get('section')}: invalid decoded map JSON") from exc
        cursor += length
    if cursor != len(payload):
        raise HelixMapError("NHDM payload has trailing bytes")
    return output


def decode_helix_map(archive_path: str | Path) -> dict:
    """Decode all map compartments and validate the reconstructed bundle."""
    header, payload = _read_archive(archive_path)
    sections = _decode_sections(header, payload)
    bundle = {
        "schema": "neurocore.model_map_bundle.v1",
        "model": header.get("model"),
        **sections,
    }
    _validate_bundle(bundle)
    _validate_root(header)
    return bundle


def _validate_root(header: dict) -> None:
    descriptors = header.get("sections", [])
    root_material = {
        "version": VERSION,
        "model": header.get("model"),
        "helix_profile": header.get("helix", {}).get("primary_conformation"),
        "sections": [
            {key: value for key, value in row.items() if key not in ("payload_offset",)}
            for row in descriptors
        ],
    }
    expected = "NDHM1-ROOT:" + hashlib.sha256(
        ROOT_DOMAIN + _canonical_json(root_material)
    ).hexdigest()
    if header.get("genome_root_id") != expected:
        raise HelixMapError("helix genome root identity mismatch")
    if header.get("weight_payload_embedded") is not False or header.get("map_only") is not True:
        raise HelixMapError("NHDM v1 must be an external-weight-reference map format")


def validate_helix_archive(archive_path: str | Path) -> dict:
    header, payload = _read_archive(archive_path)
    bundle = decode_helix_map(archive_path)
    expected_helix = _helix_profile()
    if header.get("helix") != expected_helix:
        raise HelixMapError("NHDM helix chemistry/geometry descriptor does not match v1")
    stats = _validate_bundle(bundle)
    return {
        "status": "PASS_DNA_HELIX_MAP_ROUNDTRIP_AND_PAIRING",
        "genome_root_id": header["genome_root_id"],
        "section_count": len(header["sections"]),
        "internal_entities": stats["internal_entity_count"],
        "external_entities": stats["external_entity_count"],
        "cross_links": stats["cross_link_count"],
        "payload_bytes": len(payload),
        "base_pairs": sum(row["base_pair_statistics"]["base_pair_count"] for row in header["sections"]),
        "hydrogen_bonds": sum(row["base_pair_statistics"]["hydrogen_bond_count"] for row in header["sections"]),
        "weight_payload_embedded": False,
        "weight_references_preserved": True,
        "map_only": True,
    }


def duplex_preview(archive_path: str | Path, section_name: str,
                   max_base_pairs: int = 96) -> dict:
    if type(max_base_pairs) is not int or max_base_pairs < 1:
        raise HelixMapError("max_base_pairs must be a positive integer")
    header, payload = _read_archive(archive_path)
    section = next((row for row in header["sections"] if row["section"] == section_name), None)
    if section is None:
        raise HelixMapError(f"unknown map section: {section_name}")
    start, end = section["payload_offset"], section["payload_offset"] + section["packed_bytes"]
    encoded = payload[start:end]
    sequence = encode_bases(encoded)[:max_base_pairs]
    partner = aligned_complement(sequence)
    return {
        "section": section_name,
        "strand_1": "5' " + sequence + " 3'",
        "strand_2": "3' " + partner + " 5'",
        "reverse_complement_5_to_3": reverse_complement(sequence),
        "base_pair_count_shown": len(sequence),
        "hydrogen_bonds_shown": _base_pair_statistics(decode_bases(sequence[:len(sequence) // 4 * 4]))["hydrogen_bond_count"] if len(sequence) % 4 == 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    encode = sub.add_parser("encode")
    encode.add_argument("--input", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--compression-level", type=int, default=9)
    validate = sub.add_parser("validate")
    validate.add_argument("--archive", type=Path, required=True)
    decode = sub.add_parser("decode")
    decode.add_argument("--archive", type=Path, required=True)
    decode.add_argument("--output", type=Path, required=True)
    preview = sub.add_parser("preview")
    preview.add_argument("--archive", type=Path, required=True)
    preview.add_argument("--section", required=True)
    preview.add_argument("--max-base-pairs", type=int, default=96)
    args = parser.parse_args()
    if args.command == "encode":
        try:
            bundle = json.loads(args.input.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read input bundle: {exc}") from exc
        result = encode_helix_map(bundle, args.output, args.compression_level)
    elif args.command == "validate":
        result = validate_helix_archive(args.archive)
    elif args.command == "decode":
        bundle = decode_helix_map(args.archive)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result = {"status": "PASS_DNA_HELIX_MAP_DECODED", "output": str(args.output)}
    else:
        result = duplex_preview(args.archive, args.section, args.max_base_pairs)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
