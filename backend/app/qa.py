"""Grounded Q&A over indexed frames, alerts, logs, and entity tracks."""

from __future__ import annotations

import re
from typing import Optional

from .config import ZONE_ALIASES
from .index import FrameIndex
from .llm import GeminiClient
from .models import AskResponse

STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "between", "by", "did", "do", "does",
    "for", "from", "had", "happen", "happened", "has", "have", "how", "in", "is", "it",
    "list", "many", "me", "of", "on", "or", "seen", "show", "tell", "that", "the", "there",
    "this", "times", "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "video", "footage", "frame", "frames", "recorded", "today", "property", "drone",
}


def _extract_time_window(question: str) -> tuple[Optional[str], Optional[str]]:
    matches = re.findall(r"\b(\d{1,2}:\d{2})\b", question)
    if len(matches) >= 2:
        t1 = matches[0].zfill(5)
        t2 = matches[1].zfill(5)
        return min(t1, t2), max(t1, t2)
    if len(matches) == 1:
        t = matches[0].zfill(5)
        return t, t
    return None, None


def _extract_zone(question: str) -> Optional[str]:
    lower = question.lower()
    for alias, canonical in ZONE_ALIASES.items():
        if alias in lower:
            return canonical
    return None


def _extract_keywords(question: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def answer_question(
    question: str,
    index: FrameIndex,
    scenario_id: Optional[str] = None,
    llm_client: Optional[GeminiClient] = None,
) -> AskResponse:
    """Retrieve relevant indexed frames/tracks/alerts and produce a grounded answer with citations."""
    latest_run = index.get_latest_run(scenario_id)
    target_scenario = scenario_id or (latest_run["scenario_id"] if latest_run else None)
    if not target_scenario:
        return AskResponse(
            question=question,
            answer="Not seen — no scenario footage has been indexed yet.",
            cited_frame_ids=[],
            matched_frames=[],
            mode="fallback",
            reasoning="No indexed scenario found in SQLite.",
        )

    lower_q = question.lower()
    from_ts, to_ts = _extract_time_window(question)
    zone_filter = _extract_zone(question)
    keywords = _extract_keywords(question)

    # Filter out zone words from object keywords if a zone filter was extracted
    zone_words = set((zone_filter or "").split("_"))
    search_keywords = [k for k in keywords if k not in zone_words and not re.fullmatch(r"\d+", k)]

    is_general_objects_q = bool(
        re.search(r"\b(what\s+objects|which\s+objects|all\s+objects|what\s+was\s+in|summarize|summary)\b", lower_q)
    )
    is_alerts_q = bool(re.search(r"\b(alerts?|warnings?|critical|incidents?|threats?|anomal|loiter)\b", lower_q))

    tracks = index.get_tracks(target_scenario)
    alerts = index.get_alerts(target_scenario)
    query_embedding = llm_client.embed_text(question) if (llm_client and llm_client.is_available) else None

    if is_general_objects_q or (is_alerts_q and not search_keywords):
        matched_frames = index.query_frames(
            scenario_id=target_scenario,
            from_ts=from_ts,
            to_ts=to_ts,
            zone=zone_filter,
            limit=30,
        )
    elif search_keywords:
        # Require exact AND match for multi-word entity probes (e.g. "red bicycle")
        matched_frames = index.query_frames(
            scenario_id=target_scenario,
            from_ts=from_ts,
            to_ts=to_ts,
            zone=zone_filter,
            q=" ".join(search_keywords),
            query_embedding=query_embedding,
            limit=12,
        )
        # Verify strict token presence when querying specific attributes so "red bicycle" doesn't match "blue truck"
        strict_matches = []
        for f in matched_frames:
            haystack = f"{f['description']} {f['object_labels']} {' '.join(f['events'])}".lower()
            if all(kw in haystack for kw in search_keywords):
                strict_matches.append(f)
        if strict_matches:
            matched_frames = strict_matches
        elif len(search_keywords) >= 2:
            # Check if ANY frame actually contains the noun/last keyword; if not, it's genuinely absent
            noun = search_keywords[-1]
            has_noun = any(
                noun in f"{f['description']} {f['object_labels']}".lower()
                for f in matched_frames
            )
            if not has_noun:
                matched_frames = []
    else:
        matched_frames = index.query_frames(
            scenario_id=target_scenario,
            from_ts=from_ts,
            to_ts=to_ts,
            zone=zone_filter,
            limit=12,
        )

    # Check if an entity/object probe found zero evidence in frames AND tracks AND alerts
    if not is_general_objects_q and not is_alerts_q and search_keywords and not matched_frames:
        matching_tracks = [
            t for t in tracks
            if all(kw in f"{t.label} {t.entity_type}".lower() for kw in search_keywords)
        ]
        if not matching_tracks:
            return AskResponse(
                question=question,
                answer=f"Not seen in the recorded footage (no indexed frames match '{' '.join(search_keywords)}').",
                cited_frame_ids=[],
                matched_frames=[],
                mode="llm" if (llm_client and llm_client.is_available) else "fallback",
                reasoning=f"FTS5 search for {search_keywords} in {target_scenario} returned 0 frames.",
            )

    cited_ids = [f["frame_id"] for f in matched_frames[:8]]

    # Use Gemini 2.5 Flash grounded on retrieved context when available
    if llm_client is not None and llm_client.is_available:
        context_frames = "\n".join(
            f"- [{f['frame_id']}] {f['timestamp']} zone={f['zone']} objects=({f['object_labels'] or 'none'}): {f['description']}"
            for f in matched_frames[:12]
        ) or "None"
        context_tracks = "\n".join(
            f"- {t.label}: entries={t.entry_count}, first={t.first_seen}, last={t.last_seen}, zones={t.zones_visited}, frames={t.frame_ids}"
            for t in tracks
        ) or "None"
        context_alerts = "\n".join(
            f"- [{a.severity.upper()}] {a.rule_id} at {a.timestamp} ({a.zone}): {a.message} evidence={a.evidence_frame_ids}"
            for a in alerts
        ) or "None"
        rolling = latest_run["rolling_summary"] if latest_run else ""

        prompt = (
            f"Question: {question}\n\n"
            f"Rolling Context Summary: {rolling}\n\n"
            f"Tracked Entities:\n{context_tracks}\n\n"
            f"Alerts:\n{context_alerts}\n\n"
            f"Retrieved Frames:\n{context_frames}\n\n"
            "Instructions: Answer using ONLY the retrieved data above. Cite specific frame IDs in square brackets "
            "(e.g. [nd_060]). If the asked-about object or event is absent from the data, say 'Not seen in the recorded footage.'"
        )
        reply = llm_client.generate_text(
            prompt,
            system_instruction="You are a grounded drone security analyst. Never invent facts outside the retrieved context.",
        )
        if reply:
            return AskResponse(
                question=question,
                answer=reply,
                cited_frame_ids=cited_ids,
                matched_frames=matched_frames[:8],
                mode="llm",
                reasoning=f"Retrieved {len(matched_frames)} frame(s), {len(tracks)} track(s), {len(alerts)} alert(s) for Gemini Flash synthesis.",
            )

    # Deterministic grounded fallback Q&A
    answer = _build_fallback_answer(
        question=question,
        lower_q=lower_q,
        is_general_objects_q=is_general_objects_q,
        is_alerts_q=is_alerts_q,
        from_ts=from_ts,
        to_ts=to_ts,
        matched_frames=matched_frames,
        tracks=tracks,
        alerts=alerts,
        latest_run=latest_run,
    )
    return AskResponse(
        question=question,
        answer=answer,
        cited_frame_ids=cited_ids,
        matched_frames=matched_frames[:8],
        mode="fallback",
        reasoning=f"Grounded fallback synthesis from {len(matched_frames)} retrieved frame(s) and {len(alerts)} alert(s).",
    )


def _build_fallback_answer(
    question: str,
    lower_q: str,
    is_general_objects_q: bool,
    is_alerts_q: bool,
    from_ts: Optional[str],
    to_ts: Optional[str],
    matched_frames: list[dict],
    tracks: list,
    alerts: list,
    latest_run: Optional[dict],
) -> str:
    if is_alerts_q:
        relevant_alerts = alerts
        if from_ts and to_ts:
            relevant_alerts = [
                a for a in alerts if from_ts <= a.timestamp[11:16] <= to_ts
            ]
        if not relevant_alerts:
            return "No alerts were raised for the queried scope in the recorded footage."
        lines = [
            f"[{a.severity.upper()}] {a.message} (evidence: {', '.join(a.evidence_frame_ids)})"
            for a in relevant_alerts[:5]
        ]
        return f"Raised {len(relevant_alerts)} alert(s): " + "; ".join(lines) + "."

    if is_general_objects_q:
        all_labels = []
        sample_frames = []
        for f in matched_frames:
            if f["object_labels"]:
                for lbl in f["object_labels"].split(","):
                    clean = lbl.strip()
                    if clean and clean not in all_labels:
                        all_labels.append(clean)
                        sample_frames.append(f["frame_id"])
        track_desc = (
            " Tracked vehicles: " + "; ".join(f"{t.label} ({t.entry_count} entry/entries)" for t in tracks) + "."
            if tracks
            else ""
        )
        cites = ", ".join(sample_frames[:6]) if sample_frames else ", ".join(f["frame_id"] for f in matched_frames[:4])
        return (
            f"Objects and people observed: {', '.join(all_labels) or 'none'}."
            f"{track_desc} Evidence frames: [{cites}]."
        )

    # Check if asking specifically about a tracked vehicle's count/visits
    for t in tracks:
        if any(word in lower_q for word in t.label.lower().split()):
            cites = ", ".join(t.frame_ids[:6])
            return (
                f"{t.label} was seen {t.entry_count} time(s) across zones {', '.join(t.zones_visited)} "
                f"(first seen {t.first_seen}, last seen {t.last_seen}). Frames: [{cites}]."
            )

    if not matched_frames:
        return "Not seen in the recorded footage."

    snippets = [
        f"[{f['frame_id']} @ {f['timestamp'][11:19]} {f['zone']}] {f['description']}"
        for f in matched_frames[:4]
    ]
    return "Relevant observations: " + " | ".join(snippets)
