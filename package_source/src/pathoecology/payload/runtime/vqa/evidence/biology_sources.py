from __future__ import annotations

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_STORE = Path(os.environ["PATHOECO_BIOLOGY_SOURCES"])


def extract_section(data, source_format):
    text = data.decode("utf-8")
    if source_format == "reactome_pathway_json":
        record = json.loads(text)
        if record.get("schemaClass") != "Pathway" or record.get("speciesName") != "Homo sapiens":
            raise ValueError("BACKGROUND_SOURCE_NOT_HUMAN_PATHWAY")
        paragraphs = [
            str(row["text"]).strip() for row in record.get("summation", []) if row.get("text")
        ]
        if not paragraphs:
            raise ValueError("BACKGROUND_SOURCE_SECTION_MISSING")
        return (
            "\n\n".join(paragraphs),
            record.get("stIdVersion", record["stId"]),
            "Reactome pathway summation",
        )
    if source_format == "uniprot_function":
        if not re.search("^ID\\s+\\S+\\s+Reviewed;", text, re.M):
            raise ValueError("BACKGROUND_SOURCE_NOT_REVIEWED")
        version = re.search("^DT\\s+(.+entry version \\d+)\\.", text, re.M)
        gene = re.search("^GN   Name=([^ ;\\r\\n]+)", text, re.M).group(1)
        protein = re.search("^DE   RecName: Full=([^;]+);", text, re.M).group(1)
        sections = []
        for label in ("FUNCTION", "SUBCELLULAR LOCATION"):
            marker = "CC   -!- " + label + ":"
            start = text.find(marker)
            if start < 0:
                continue
            end = text.find("\nCC   -!-", start + 1)
            section = text[start : end if end >= 0 else text.index("\nDR ", start)]
            sections.append(
                " ".join(
                    (line[5:].strip() for line in section.splitlines() if line.startswith("CC"))
                )
            )
        if not sections:
            raise ValueError("BACKGROUND_SOURCE_SECTION_MISSING")
        excerpt = f"UniProt gene name: {gene}; protein name: {protein}. " + " ".join(sections)
        return (
            excerpt,
            version.group(1),
            "Gene/protein identity; FUNCTION; SUBCELLULAR LOCATION (reference, not case localization)",
        )
    if source_format == "pubmed_abstract":
        root = ET.fromstring(data)
        article = root.find(".//PubmedArticle")
        if article is None:
            raise ValueError("BACKGROUND_PUBMED_ARTICLE_MISSING")
        pmid = article.findtext("./MedlineCitation/PMID")
        title = "".join(article.find("./MedlineCitation/Article/ArticleTitle").itertext())
        abstracts = article.findall("./MedlineCitation/Article/Abstract/AbstractText")
        if not abstracts:
            raise ValueError("BACKGROUND_PUBMED_ABSTRACT_MISSING")
        abstract = " ".join(("".join(x.itertext()).strip() for x in abstracts))
        return (
            title + "\n" + abstract,
            "PMID " + pmid,
            "Primary research abstract; study findings, not patient-specific treatment evidence",
        )
    if source_format == "spl_mechanism":
        root = ET.fromstring(data)
        ns = {"s": "urn:hl7-org:v3"}
        sections = [
            s
            for s in root.findall(".//s:section", ns)
            if s.find("s:code", ns) is not None and s.find("s:code", ns).get("code") == "43679-0"
        ]
        if len(sections) != 1:
            raise ValueError("BACKGROUND_SOURCE_SECTION_AMBIGUOUS")
        section = sections[0].find("s:text", ns)
        excerpt = " ".join(" ".join(section.itertext()).split())
        version = root.find("s:versionNumber", ns).get("value")
        date = root.find("s:effectiveTime", ns).get("value")
        return (excerpt, f"SPL version {version}; effective {date}", "12.1 Mechanism of Action")
    raise ValueError("BACKGROUND_SOURCE_FORMAT_UNSUPPORTED")


def load_background_sources(identities, *, store=DEFAULT_STORE):
    store = Path(store)
    wanted = {v.casefold(): v for v in identities if isinstance(v, str) and v}
    index = store / "index.json"
    if not index.is_file():
        return (
            [],
            {"available_entities": [], "source_count": 0, "status": "source_store_unavailable"},
        )
    manifest_bytes = index.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest.get("format_version") != 1:
        raise ValueError("BACKGROUND_MANIFEST_VERSION_UNSUPPORTED")
    result = []
    for entry in manifest["records"]:
        entity = entry["entity"]
        if entity.casefold() not in wanted and (
            not any((str(t).casefold() in wanted for t in entry.get("topic_entities", [])))
        ):
            continue
        target = (store / entry["snapshot"]).resolve()
        if not target.is_relative_to(store.resolve()):
            raise ValueError("BACKGROUND_SNAPSHOT_OUTSIDE_STORE")
        data = target.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError("BACKGROUND_SNAPSHOT_HASH_MISMATCH")
        url = urlparse(entry["url"])
        expected_host = {
            "uniprot_function": "rest.uniprot.org",
            "spl_mechanism": "dailymed.nlm.nih.gov",
            "reactome_pathway_json": "reactome.org",
            "pubmed_abstract": "eutils.ncbi.nlm.nih.gov",
        }.get(entry["format"])
        if url.scheme != "https" or url.hostname != expected_host:
            raise ValueError("BACKGROUND_SOURCE_HOST_MISMATCH")
        (excerpt, version, section) = extract_section(data, entry["format"])
        if entry["format"] == "uniprot_function":
            gene = re.search(b"^GN   Name=([^ ;\\r\\n]+)", data, re.M)
            if not gene or gene.group(1).decode().casefold() != entity.casefold():
                raise ValueError("BACKGROUND_SOURCE_IDENTITY_MISMATCH")
        elif entry["format"] == "reactome_pathway_json":
            doc = json.loads(data)
            if (
                entity.casefold()
                not in {
                    str(v).casefold()
                    for v in [doc.get("displayName"), doc.get("stId"), *doc.get("name", [])]
                }
                or url.path != "/ContentService/data/query/" + doc["stId"]
            ):
                raise ValueError("BACKGROUND_SOURCE_IDENTITY_MISMATCH")
        elif entry["format"] == "pubmed_abstract":
            root = ET.fromstring(data)
            pmid = root.findtext(".//PubmedArticle/MedlineCitation/PMID")
            if pmid != str(entry.get("pmid")) or entity.casefold() not in excerpt.casefold():
                raise ValueError("BACKGROUND_SOURCE_IDENTITY_MISMATCH")
        elif entity.casefold() not in data.decode().casefold():
            raise ValueError("BACKGROUND_SOURCE_IDENTITY_MISMATCH")
        display_aliases = []
        identity_names = []
        if entry["format"] == "uniprot_function":
            identity_names.append(
                re.search("^DE   RecName: Full=([^;]+);", data.decode(), re.M).group(1)
            )
        alias_file = store / "display_aliases.json"
        if alias_file.is_file():
            annotations = json.loads(alias_file.read_text())
            for alias in annotations.get("identities", []):
                if alias.get("canonical") != entity or alias.get("snapshot") != entry["snapshot"]:
                    continue
                if alias.get("source_sha256") != digest:
                    raise ValueError("BACKGROUND_ALIAS_SOURCE_HASH_MISMATCH")
                source_text = (
                    " ".join("".join(ET.fromstring(data).itertext()).split())
                    if entry["format"] == "pubmed_abstract"
                    else " ".join(data.decode().split())
                )
                if alias["source_name"].casefold() not in source_text.casefold():
                    raise ValueError("BACKGROUND_ALIAS_IDENTITY_NOT_IN_SOURCE")
                display_aliases.extend(alias["display_aliases"])
                identity_names.append(alias["source_name"])
        result.append(
            {
                "scope": "reference_biology_excerpt",
                "record": {
                    "entity": wanted.get(entity.casefold(), entity),
                    "excerpt": excerpt,
                    "display_aliases": display_aliases,
                    "entity_identity": {"symbol": entity, "names": identity_names + display_aliases}
                    if identity_names
                    else None,
                    "section": section,
                    "source_version": version,
                    "meaning": (
                        "General reference biology; not a measurement in this case or an approval "
                        "applicability assessment."
                    ),
                },
                "source": {
                    "url": entry["url"],
                    "path": str(target),
                    "sha256": digest,
                    "manifest_sha256": manifest_sha256,
                    "retrieved_at": entry["retrieved_at"],
                },
            }
        )
    return (
        result,
        {
            "available_entities": [r["record"]["entity"] for r in result],
            "source_count": len(result),
            "status": "source_excerpts_available" if result else "no_matching_background_source",
        },
    )
