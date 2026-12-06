"""
Named entity recognition, relationship extraction and knowledge graph (Modules 5/8).

Midterm findings addressed here:
* The same person appeared under several names ("blair", "tony blair"), so
  entities are **linked**: a single-word PERSON is merged into the longer name
  that ends with it (the most frequent one in the corpus).
* The lowercased BBC text weakened spaCy NER, so the pipeline can **restore
  capitalization** for known entity names before running NER (truecasing).
* Pronoun-like false positives ("us" tagged as a country) are filtered.

Relationships are extracted with dependency patterns:
* subject -> verb -> object, when both arguments are entities
  ("Microsoft acquired Nuance" -> (Microsoft, acquire, Nuance))
* appositions and "of" phrases for roles
  ("Satya Nadella, chief executive of Microsoft" -> (Satya Nadella, chief executive of, Microsoft))
* co-occurrence in the same sentence as a weak, undirected relation.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import combinations, islice
from typing import Dict, Iterable, List, Optional

import networkx as nx

from ..utils.optional import load_spacy, logger

KEY_TYPES = ("PERSON", "ORG", "GPE", "LOC", "NORP", "EVENT", "PRODUCT", "DATE", "MONEY")
GRAPH_TYPES = ("PERSON", "ORG", "GPE", "LOC", "NORP", "EVENT", "PRODUCT")
_STOP_ENTITIES = {"us", "we", "i", "it", "he", "she", "they", "one", "first", "today", "the", "mr", "mrs"}
_TITLES = re.compile(r"^(mr|mrs|ms|dr|sir|lord|lady|president|prime minister|chancellor)\.?\s+", re.I)
_CAP_SEQ = re.compile(r"\b([A-Z][a-zA-Z&.\-]+(?:\s+(?:of|de|the|and|&)?\s*[A-Z][a-zA-Z&.\-]+)*)")


def normalize_entity(text: str) -> str:
    """Lowercase, strip titles, possessives and punctuation."""
    text = re.sub(r"'s$|’s$", "", str(text).strip())
    text = _TITLES.sub("", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s&.\-]", "", text)).strip().lower()


class EntityRelationshipMapper:
    """Entity extraction, entity linking, relationship extraction and knowledge graphs."""

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = load_spacy(spacy_model)
        self.backend = f"spaCy ({spacy_model})" if self.nlp else "regex fallback (capitalized phrases)"
        self.graph = nx.Graph()
        self.alias_map: Dict[str, str] = {}
        self.entity_types: Dict[str, str] = {}
        self.entity_counts: Counter = Counter()
        self.truecase_map: Dict[str, str] = {}
        self.doc_entities_: List[List[dict]] = []
        logger.info("EntityRelationshipMapper backend: %s", self.backend)

    # ------------------------------------------------------------ truecasing
    def learn_truecase(self, cased_texts: Iterable[str], min_count: int = 2) -> int:
        """Learn capitalization of multi-word names from correctly cased text."""
        counts = Counter()
        for text in cased_texts:
            for m in _CAP_SEQ.finditer(str(text)):
                phrase = m.group(1)
                if len(phrase) > 2 and " " in phrase:
                    counts[phrase] += 1
        self.truecase_map.update({p.lower(): p for p, c in counts.items() if c >= min_count})
        return len(self.truecase_map)

    def truecase(self, text: str) -> str:
        """Restore capitalization for known names and sentence starts in lowercased text."""
        out = str(text)
        for low, cased in sorted(self.truecase_map.items(), key=lambda kv: -len(kv[0])):
            out = re.sub(r"\b" + re.escape(low) + r"\b", cased, out)
        return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)

    # ------------------------------------------------------------ extraction
    def _doc(self, text: str):
        """Parse text with spaCy (None when spaCy is unavailable)."""
        return self.nlp(str(text)[:100000]) if self.nlp else None

    def extract_entities(self, article_text: str, types: Iterable[str] = KEY_TYPES, doc=None) -> List[dict]:
        """Return entities with label, normalized name and character offsets."""
        types = set(types)
        entities = []
        doc = doc if doc is not None else self._doc(article_text)
        if doc is not None:
            for ent in doc.ents:
                if ent.label_ not in types:
                    continue
                norm = normalize_entity(ent.text)
                if not norm or norm in _STOP_ENTITIES:
                    continue
                entities.append({"text": ent.text, "label": ent.label_, "normalized": norm,
                                 "start": ent.start_char, "end": ent.end_char})
        else:
            for m in _CAP_SEQ.finditer(str(article_text)):
                if m.start() == 0 or str(article_text)[max(0, m.start() - 2):m.start()].strip() in {".", "!", "?"}:
                    if " " not in m.group(1):
                        continue  # skip single capitalized sentence-initial words
                norm = normalize_entity(m.group(1))
                if norm and norm not in _STOP_ENTITIES and len(norm) > 1:
                    entities.append({"text": m.group(1), "label": "ENTITY", "normalized": norm,
                                     "start": m.start(), "end": m.end()})
        for e in entities:
            e["canonical"] = self.alias_map.get(e["normalized"], e["normalized"])
        return entities

    # ------------------------------------------------------------ relations
    def extract_relationships(self, article_text: str, doc=None) -> List[dict]:
        """Typed relations from dependency patterns plus sentence co-occurrence."""
        relations = []
        doc = doc if doc is not None else self._doc(article_text)
        if doc is None:
            ents = self.extract_entities(article_text)
            for a, b in combinations({e["canonical"] for e in ents}, 2):
                relations.append({"source": a, "relation": "co-occurs with", "target": b, "type": "cooccurrence"})
            return relations

        def ent_for(token):
            """Canonical entity name covering ``token``, if any."""
            for ent in doc.ents:
                if ent.start <= token.i < ent.end and ent.label_ in GRAPH_TYPES:
                    return self.alias_map.get(normalize_entity(ent.text), normalize_entity(ent.text))
            return None

        for sent in doc.sents:
            sent_ents = [e for e in sent.ents if e.label_ in GRAPH_TYPES]
            # 1. subject - verb - object between entities
            for token in sent:
                if token.pos_ != "VERB":
                    continue
                subjects = [c for c in token.children if c.dep_ in ("nsubj", "nsubjpass")]
                objects = [c for c in token.children if c.dep_ in ("dobj", "obj", "attr")]
                objects += [gc for c in token.children if c.dep_ == "prep" for gc in c.children if gc.dep_ == "pobj"]
                for s in subjects:
                    for o in objects:
                        es, eo = ent_for(s), ent_for(o)
                        if es and eo and es != eo:
                            relations.append({"source": es, "relation": token.lemma_.lower(), "target": eo,
                                              "type": "action", "sentence": sent.text[:200]})
            # 2. roles: "<PERSON>, <role> of <ORG>" and "<role> of <ORG>, <PERSON>"
            for token in sent:
                if token.dep_ == "appos":
                    head_ent, role_tok = ent_for(token.head), token
                    org = next((ent_for(gc) for c in role_tok.children if c.dep_ == "prep" and c.text.lower() in ("of", "at")
                                for gc in c.children if gc.dep_ == "pobj" and ent_for(gc)), None)
                    if head_ent and org and head_ent != org:
                        role = " ".join(t.text.lower() for t in role_tok.subtree
                                        if t.i <= role_tok.i and t.pos_ in ("NOUN", "ADJ", "PROPN"))
                        relations.append({"source": head_ent, "relation": f"{role or role_tok.text.lower()} of",
                                          "target": org, "type": "role", "sentence": sent.text[:200]})
            # 3. co-occurrence
            names = sorted({self.alias_map.get(normalize_entity(e.text), normalize_entity(e.text)) for e in sent_ents})
            for a, b in combinations([n for n in names if n not in _STOP_ENTITIES], 2):
                relations.append({"source": a, "relation": "co-occurs with", "target": b, "type": "cooccurrence"})
        return relations

    # --------------------------------------------------------- entity linking
    def build_alias_map(self, entity_lists: List[List[dict]]) -> Dict[str, str]:
        """Link short PERSON names to the most frequent full name ending with them."""
        counts = Counter(e["normalized"] for ents in entity_lists for e in ents
                         if e["label"] in ("PERSON", "ENTITY"))
        full_names = [n for n in counts if " " in n]
        alias = {}
        for name in counts:
            if " " in name:
                continue
            candidates = [f for f in full_names if f.split()[-1] == name]
            if candidates:
                alias[name] = max(candidates, key=lambda f: counts[f])
        self.alias_map.update(alias)
        return alias

    # --------------------------------------------------------- knowledge graph
    def build_knowledge_graph(self, articles: List[str], categories: Optional[List[str]] = None,
                              min_edge_weight: int = 2) -> nx.Graph:
        """Build an entity graph from many articles.

        Nodes carry type, mention count and categories; edges carry weight
        (number of articles), and any typed relation labels found.
        """
        texts = [str(t) for t in articles]
        if self.nlp is not None:
            # parse every article once and reuse the parse for entities and relations
            docs = list(self.nlp.pipe((t[:100000] for t in texts), batch_size=32))
            docs_ents = [self.extract_entities(t, GRAPH_TYPES, doc=d) for t, d in zip(texts, docs)]
        else:
            docs = [None] * len(texts)
            docs_ents = [self.extract_entities(t) for t in texts]
        self.build_alias_map(docs_ents)
        self.doc_entities_ = docs_ents

        node_cats = defaultdict(Counter)
        edge_weights = Counter()
        edge_relations = defaultdict(Counter)
        for i, (text, ents, doc) in enumerate(zip(texts, docs_ents, docs)):
            cat = categories[i] if categories is not None else None
            names = set()
            for e in ents:
                name = self.alias_map.get(e["normalized"], e["normalized"])
                if name in _STOP_ENTITIES:
                    continue
                names.add(name)
                self.entity_counts[name] += 1
                self.entity_types.setdefault(name, e["label"])
                if cat:
                    node_cats[name][cat] += 1
            for a, b in combinations(sorted(names), 2):
                edge_weights[(a, b)] += 1
            if doc is not None:
                for r in self.extract_relationships(text, doc=doc):
                    if r["type"] != "cooccurrence":
                        key = tuple(sorted((r["source"], r["target"])))
                        edge_relations[key][r["relation"]] += 1

        g = nx.Graph()
        for (a, b), w in edge_weights.items():
            if w >= min_edge_weight or (a, b) in edge_relations:
                for n in (a, b):
                    if n not in g:
                        g.add_node(n, type=self.entity_types.get(n, "ENTITY"), mentions=self.entity_counts[n],
                                   categories=dict(node_cats[n]))
                g.add_edge(a, b, weight=w, relations=dict(edge_relations.get((a, b), {})))
        self.graph = g
        logger.info("Knowledge graph: %d entities, %d relationships", g.number_of_nodes(), g.number_of_edges())
        return g

    def find_entity_connections(self, entity1: str, entity2: str, max_paths: int = 3) -> dict:
        """Explain how two entities are connected in the knowledge graph."""
        a = self.alias_map.get(normalize_entity(entity1), normalize_entity(entity1))
        b = self.alias_map.get(normalize_entity(entity2), normalize_entity(entity2))
        if a not in self.graph or b not in self.graph:
            missing = [x for x in (a, b) if x not in self.graph]
            return {"connected": False, "reason": f"not in knowledge graph: {', '.join(missing)}"}
        if self.graph.has_edge(a, b):
            data = self.graph[a][b]
            return {"connected": True, "direct": True, "shared_articles": data["weight"],
                    "relations": data.get("relations", {}), "paths": [[a, b]]}
        try:
            paths = list(islice(nx.shortest_simple_paths(self.graph, a, b), max_paths))
        except nx.NetworkXNoPath:
            return {"connected": False, "reason": "no path between the entities"}
        except Exception:
            paths = []
        if not paths:
            try:
                paths = [nx.shortest_path(self.graph, a, b)]
            except nx.NetworkXNoPath:
                return {"connected": False, "reason": "no path between the entities"}
        return {"connected": True, "direct": False, "paths": paths, "degrees_of_separation": len(paths[0]) - 1}

    def top_entities(self, n: int = 15, entity_type: Optional[str] = None) -> List[tuple]:
        """Most connected entities by weighted degree."""
        nodes = [x for x, d in self.graph.nodes(data=True) if entity_type is None or d.get("type") == entity_type]
        scores = {x: self.graph.degree(x, weight="weight") for x in nodes}
        return sorted(scores.items(), key=lambda kv: -kv[1])[:n]
