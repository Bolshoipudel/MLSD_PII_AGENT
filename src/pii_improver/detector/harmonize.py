import json
import re

PERSON_TYPES = {"FIRST_NAME", "LAST_NAME", "MIDDLE_NAME"}
ADDRESS_TYPES = {"COUNTRY", "REGION", "DISTRICT", "CITY", "STREET", "HOUSE"}
HIVE_NAMES = {"NAME"}
HOUSE_DETAILS = {
    "corpus": re.compile(r"^(?:к\.|корп\.|корпус)\s*[0-9]+[а-яa-z0-9/-]*$", re.IGNORECASE),
    "building": re.compile(r"^(?:стр\.|строение)\s*[0-9]+[а-яa-z0-9/-]*$", re.IGNORECASE),
    "flat": re.compile(r"^(?:кв\.|квартира)\s*[0-9]+[а-яa-z0-9/-]*$", re.IGNORECASE),
    "office": re.compile(r"^(?:офис|оф\.)\s*[0-9]+[а-яa-z0-9/-]*$", re.IGNORECASE),
}
HOUSE_BASE = re.compile(r"^(?:(?:д\.|дом)\s*)?[0-9]+[а-яa-z0-9/-]*(?=$|[,;])", re.IGNORECASE)


def _house_detail(entity: dict) -> str | None:
    surface = entity["text"].strip()
    return next(
        (name for name, pattern in HOUSE_DETAILS.items() if pattern.fullmatch(surface)), None
    )


def _house_details(entity: dict) -> set[str]:
    segments = re.split(r"[,;]", entity["text"])
    return {
        detail
        for segment in segments
        if (
            detail := next(
                (
                    name
                    for name, pattern in HOUSE_DETAILS.items()
                    if pattern.fullmatch(segment.strip())
                ),
                None,
            )
        )
    }


def _house_base(entity: dict) -> bool:
    surface = entity["text"].strip()
    return entity["type"] == "HOUSE" and bool(HOUSE_BASE.match(surface))


def _house_detail_continuation(text: str, group: list[dict], right: dict) -> bool:
    detail = _house_detail(right)
    gap = text[group[-1]["end"] : right["start"]]
    if group[-1]["type"] != "HOUSE" or detail is None or not _house_base_present(group):
        return False
    seen = set().union(*(_house_details(item) for item in group))
    return detail not in seen and bool(re.fullmatch(r"[ \t,]+", gap))


def _house_base_present(group: list[dict]) -> bool:
    return any(_house_base(item) for item in group)


def _group_kind(source: str, entity: dict) -> str | None:
    kind = entity["type"]
    if source == "hivetrace" and kind in HIVE_NAMES:
        return "PERSON"
    if source == "redmadrobot":
        if kind in PERSON_TYPES:
            return "PERSON"
        if kind in ADDRESS_TYPES:
            return "ADDRESS"
    return None


def _gap_allowed(text: str, left: dict, right: dict, kind: str) -> bool:
    gap = text[left["end"] : right["start"]]
    if "\n" in gap or "\r" in gap:
        return False
    if kind == "PERSON":
        return bool(re.fullmatch(r"\s+", gap))
    if bool(re.fullmatch(r"[ \t,]+", gap)) or gap == "":
        return True
    previous, following = left["type"], right["type"]
    markers = {
        "COUNTRY": r"(?:страна|country)\s*[:=]\s*",
        "REGION": r"(?:регион|область|region)\s*[:=]\s*",
        "DISTRICT": r"(?:район|district)\s*[:=]\s*",
        "CITY": r"(?:г\.|г|город|G\.)\s*[:, ]\s*",
        "STREET": r"(?:ул\.|улица)\s*",
        "HOUSE": r"(?:д\.|дом)\s*",
    }
    if following in markers and re.fullmatch(rf"[ \t,]*{markers[following]}", gap, re.IGNORECASE):
        return True
    if previous == "CITY" and re.fullmatch(r"[ \t]*г\.?[ \t]*[, ]+[ \t]*", gap, re.IGNORECASE):
        return True
    if re.fullmatch(r"[ \t,]*\d{5,6}[ \t,]*", gap):
        return True
    return previous == "STREET" and following == "HOUSE" and gap in {".,", "., "}


def _is_nondefault_gap(text: str, left: dict, right: dict, kind: str) -> bool:
    gap = text[left["end"] : right["start"]]
    if kind == "ADDRESS" and re.fullmatch(r"[ \t,]*\d{5,6}[ \t,]*", gap):
        return True
    return (
        kind == "ADDRESS"
        and _gap_allowed(text, left, right, kind)
        and not (gap == "" or bool(re.fullmatch(r"[ \t,]+", gap)))
    )


def _parenthetical_address_groups(
    text: str, entities: list[dict], source: str
) -> dict[int, tuple[int, int]]:
    groups = {}
    for left_index, left in enumerate(entities[:-1]):
        if _group_kind(source, left) != "ADDRESS":
            continue
        first_index = left_index + 1
        first = entities[first_index]
        opening_gap = text[left["end"] : first["start"]]
        if _group_kind(source, first) != "ADDRESS" or not re.fullmatch(
            r"[ \t]*\([ \t]*", opening_gap
        ):
            continue
        opening = left["end"] + opening_gap.index("(")
        cursor = first_index
        while cursor < len(entities) and _group_kind(source, entities[cursor]) == "ADDRESS":
            current = entities[cursor]
            if cursor != first_index and not _gap_allowed(
                text, entities[cursor - 1], current, "ADDRESS"
            ):
                break
            close_match = re.match(r"[ \t]*\)", text[current["end"] :])
            if close_match:
                close_end = current["end"] + close_match.end()
                close = close_end - 1
                next_entity = entities[cursor + 1] if cursor + 1 < len(entities) else None
                if next_entity is None or next_entity["start"] >= close_end:
                    inner = text[opening + 1 : close]
                    types = [item["type"] for item in entities[left_index : cursor + 1]]
                    repeats_ok = all(kind not in types[:index] for index, kind in enumerate(types))
                    if "(" not in inner and ")" not in inner and repeats_ok:
                        groups[first_index] = (cursor, close_end)
                    break
            cursor += 1
    return groups


def harmonize_record_with_audit(record: dict) -> tuple[dict, list[dict], list[dict]]:
    text, source = record["text"], record["source"]
    entities = sorted(record["entities"], key=lambda e: (e["start"], e["end"]))
    parenthetical = _parenthetical_address_groups(text, entities, source)
    parenthetical_end = {last: end for last, end in parenthetical.values()}
    parenthetical_starts = {start for start in parenthetical}
    entity_indices = {id(entity): index for index, entity in enumerate(entities)}
    groups: list[list[dict]] = []
    group_output_ends: dict[int, int] = {}
    sealed_group_starts: set[int] = set()
    review: list[dict] = []
    for entity_index, entity in enumerate(entities):
        kind = _group_kind(source, entity)
        if not kind:
            groups.append([entity])
            continue
        previous = groups[-1][-1] if groups else None
        prev_kind = _group_kind(source, previous) if previous else None
        reason = None
        house_detail_merge = False
        current_index = entity_index
        if prev_kind == kind and groups and id(groups[-1][0]) not in sealed_group_starts:
            prior_types = [item["type"] for item in groups[-1]]
            parenthetical_open = current_index in parenthetical_starts
            if not (_gap_allowed(text, previous, entity, kind) or parenthetical_open):
                reason = "gap_not_allowed"
            elif entity["type"] in prior_types and not (
                source == "redmadrobot"
                and entity["type"] == "HOUSE"
                and _house_detail_continuation(text, groups[-1], entity)
            ):
                reason = "repeated_component_type"
            elif any(
                other["start"] < entity["start"] and other["end"] > previous["end"]
                for other in entities
            ):
                reason = "intervening_annotation"
            else:
                house_detail_merge = entity["type"] == "HOUSE" and entity["type"] in prior_types
                groups[-1].append(entity)
                parenthetical_start = next(
                    (start for start, (last, _) in parenthetical.items() if last == current_index),
                    None,
                )
                group_indices = {entity_indices[id(item)] for item in groups[-1]}
                if parenthetical_start is not None and set(
                    range(parenthetical_start - 1, current_index + 1)
                ).issubset(group_indices):
                    group_start_id = id(groups[-1][0])
                    group_output_ends[group_start_id] = parenthetical_end[current_index]
                    sealed_group_starts.add(group_start_id)
                    review.append(
                        {
                            "source": source,
                            "id": record["id"],
                            "split": record.get("split", record.get("original_split")),
                            "start": previous["end"],
                            "end": entity["start"],
                            "gap": text[previous["end"] : entity["start"]],
                            "reason": "parenthetical_address",
                            "context": text[
                                max(0, previous["start"] - 40) : min(
                                    len(text), parenthetical_end[current_index] + 40
                                )
                            ],
                        }
                    )
                if _is_nondefault_gap(text, previous, entity, kind):
                    review.append(
                        {
                            "source": source,
                            "id": record["id"],
                            "split": record.get("split", record.get("original_split")),
                            "start": previous["end"],
                            "end": entity["start"],
                            "gap": text[previous["end"] : entity["start"]],
                            "reason": "house_detail"
                            if house_detail_merge
                            else "postal_code"
                            if re.fullmatch(
                                r"[ \t,]*\d{5,6}[ \t,]*", text[previous["end"] : entity["start"]]
                            )
                            else "explicit_address_marker",
                            "context": text[
                                max(0, previous["start"] - 40) : min(len(text), entity["end"] + 40)
                            ],
                        }
                    )
                elif house_detail_merge:
                    review.append(
                        {
                            "source": source,
                            "id": record["id"],
                            "split": record.get("split", record.get("original_split")),
                            "start": previous["end"],
                            "end": entity["start"],
                            "gap": text[previous["end"] : entity["start"]],
                            "reason": "house_detail",
                            "context": text[
                                max(0, previous["start"] - 40) : min(len(text), entity["end"] + 40)
                            ],
                        }
                    )
            if reason:
                groups.append([entity])
        else:
            groups.append([entity])
        if reason:
            review.append(
                {
                    "source": source,
                    "id": record["id"],
                    "split": record.get("split", record.get("original_split")),
                    "start": previous["end"],
                    "end": entity["start"],
                    "gap": text[previous["end"] : entity["start"]],
                    "reason": reason,
                    "context": text[
                        max(0, previous["start"] - 40) : min(len(text), entity["end"] + 40)
                    ],
                }
            )

    for index, entity in enumerate(entities):
        kind = _group_kind(source, entity)
        if not kind:
            continue
        following = next(
            (
                candidate
                for candidate in entities[index + 1 :]
                if _group_kind(source, candidate) == kind
            ),
            None,
        )
        if following is None or entities.index(following) == index + 1:
            continue
        if any(
            item["start"] == entity["end"] and item["end"] == following["start"] for item in review
        ):
            continue
        review.append(
            {
                "source": source,
                "id": record["id"],
                "split": record.get("split", record.get("original_split")),
                "start": entity["end"],
                "end": following["start"],
                "gap": text[entity["end"] : following["start"]],
                "reason": "intervening_annotation",
                "context": text[
                    max(0, entity["start"] - 40) : min(len(text), following["end"] + 40)
                ],
            }
        )

    output_entities, ledger = [], []
    for group in groups:
        originals = [dict(e) for e in group]
        kind = _group_kind(source, group[0])
        new_type = kind or group[0]["type"]
        merged = len(group) > 1
        start, end = group[0]["start"], group_output_ends.get(id(group[0]), group[-1]["end"])
        transformed = dict(group[0])
        transformed.update(start=start, end=end, text=text[start:end], type=new_type)
        if merged:
            transformed["native_type"] = None
            transformed["native_types"] = list(
                dict.fromkeys(e.get("native_type", e["type"]) for e in group)
            )
            transformed["components"] = originals
        elif new_type != group[0]["type"]:
            transformed["native_type"] = group[0].get("native_type", group[0]["type"])
        output_entities.append(transformed)
        for component in originals:
            ledger.append(
                {
                    "source": source,
                    "id": record["id"],
                    "split": record.get("split", record.get("original_split")),
                    "output_type": new_type,
                    "output_start": start,
                    "output_end": end,
                    "component": component,
                }
            )

    result = dict(record)
    result["original_entities"] = [dict(e) for e in entities]
    result["entities"] = output_entities
    result["label_scope"] = sorted(
        {
            "PERSON"
            if label in PERSON_TYPES or (source == "hivetrace" and label == "NAME")
            else "ADDRESS"
            if source == "redmadrobot" and label in ADDRESS_TYPES
            else label
            for label in record["label_scope"]
        }
    )
    result["has_entities"] = bool(output_entities)
    _validate_record(record, result, ledger)
    return result, ledger, review


def harmonize_record(record: dict) -> dict:
    return harmonize_record_with_audit(record)[0]


def _validate_record(original: dict, result: dict, ledger: list[dict]) -> None:
    if (
        original["id"] != result["id"]
        or original["text"] != result["text"]
        or original.get("split") != result.get("split")
    ):
        raise ValueError(f"Immutable fields changed: {original['id']}")
    if original.get("native_annotation") != result.get("native_annotation"):
        raise ValueError(f"Native annotation changed: {original['id']}")

    def canonical(rows):
        return sorted(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)

    expected = canonical(original["entities"])
    if expected != canonical(result["original_entities"]) or expected != canonical(
        [entry["component"] for entry in ledger]
    ):
        raise ValueError(f"Component ledger is incomplete: {original['id']}")
    previous_end = -1
    for e in result["entities"]:
        if (
            not (0 <= e["start"] < e["end"] <= len(result["text"]))
            or result["text"][e["start"] : e["end"]] != e["text"]
        ):
            raise ValueError(f"Invalid output span: {original['id']}")
        if e["start"] < previous_end:
            raise ValueError(f"Overlapping output spans: {original['id']}")
        if e["type"] not in result["label_scope"]:
            raise ValueError(f"Output entity outside label scope: {original['id']}")
        previous_end = e["end"]
