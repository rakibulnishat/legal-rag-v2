"""
Layer 4: Improvement from Operator Edits
- SQLAlchemy ORM replaces raw SQL
- Conflict detection for contradictory patterns
- Edge case handling for duplicate edits and stale drafts
"""

import difflib
import json
import re
import uuid
from datetime import datetime
from typing import Optional

from openai import OpenAI
from sqlalchemy import create_engine, Column, String, Text, DateTime, ForeignKey, func
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session
from app.config import config

# ─────────────────────────────────────────────
# SQLAlchemy setup
# ─────────────────────────────────────────────

engine = create_engine(
    f"sqlite:///{config.EDIT_DB_PATH}",
    connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


# ─────────────────────────────────────────────
# ORM Models
# ─────────────────────────────────────────────

class Draft(Base):
    __tablename__ = "drafts"

    draft_id   = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    draft_type = Column(String, nullable=False)
    query      = Column(Text, nullable=False)
    draft_text = Column(Text, nullable=False)
    doc_ids    = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    edits = relationship("Edit", back_populates="draft", cascade="all, delete-orphan")


class Edit(Base):
    __tablename__ = "edits"

    edit_id       = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    draft_id      = Column(String, ForeignKey("drafts.draft_id"), nullable=False)
    original_text = Column(Text, nullable=False)
    edited_text   = Column(Text, nullable=False)
    diff_summary  = Column(Text)
    submitted_at  = Column(DateTime, default=datetime.utcnow)

    draft    = relationship("Draft", back_populates="edits")
    patterns = relationship("EditPattern", back_populates="edit", cascade="all, delete-orphan")


class EditPattern(Base):
    __tablename__ = "edit_patterns"

    pattern_id          = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    edit_id             = Column(String, ForeignKey("edits.edit_id"), nullable=False)
    draft_type          = Column(String, nullable=False)
    pattern_description = Column(Text, nullable=False)
    before_snippet      = Column(Text)
    after_snippet       = Column(Text)
    keywords            = Column(Text)  # JSON list
    created_at          = Column(DateTime, default=datetime.utcnow)

    edit = relationship("Edit", back_populates="patterns")


def init_db():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)


def get_session() -> Session:
    return SessionLocal()


# ─────────────────────────────────────────────
# Draft persistence
# ─────────────────────────────────────────────

def save_draft(draft_result: dict) -> str:
    draft_id = str(uuid.uuid4())
    doc_ids  = json.dumps([c["doc_id"] for c in draft_result.get("chunks_used", [])])

    with get_session() as session:
        draft = Draft(
            draft_id   = draft_id,
            draft_type = draft_result["draft_type"],
            query      = draft_result["query"],
            draft_text = draft_result["draft_text"],
            doc_ids    = doc_ids,
        )
        session.add(draft)
        session.commit()
    return draft_id


def get_draft(draft_id: str) -> Optional[dict]:
    with get_session() as session:
        draft = session.get(Draft, draft_id)
        if not draft:
            return None
        return {
            "draft_id":   draft.draft_id,
            "draft_type": draft.draft_type,
            "query":      draft.query,
            "draft_text": draft.draft_text,
            "doc_ids":    draft.doc_ids,
            "created_at": draft.created_at.isoformat() if draft.created_at else None,
        }


# ─────────────────────────────────────────────
# Diff utilities
# ─────────────────────────────────────────────

def compute_diff_summary(original: str, edited: str) -> dict:
    orig_lines = original.splitlines(keepends=True)
    edit_lines = edited.splitlines(keepends=True)
    diff       = list(difflib.unified_diff(orig_lines, edit_lines, lineterm=""))

    added   = [l[1:].strip() for l in diff if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:].strip() for l in diff if l.startswith("-") and not l.startswith("---")]

    section_re      = re.compile(r"^#{1,3}\s+.+", re.MULTILINE)
    changed_sections = [h for h in section_re.findall(original) if h not in edited]

    return {
        "added_lines":       added[:20],
        "removed_lines":     removed[:20],
        "changed_sections":  changed_sections,
        "diff_text":         "".join(diff)[:3000],
        "lines_added":       len(added),
        "lines_removed":     len(removed),
    }


# ─────────────────────────────────────────────
# Conflict detection
# ─────────────────────────────────────────────

def _detect_conflicts(new_patterns: list[dict], draft_type: str) -> list[dict]:
    """
    Check new patterns against existing ones for contradictions.
    Returns list of conflict warnings.
    """
    conflicts = []
    with get_session() as session:
        existing = session.query(EditPattern).filter_by(draft_type=draft_type).all()

    for new_p in new_patterns:
        new_desc  = new_p.get("description", "").lower()
        new_after = new_p.get("after_snippet", "").lower()

        for ex in existing:
            ex_desc  = ex.pattern_description.lower()
            ex_after = (ex.after_snippet or "").lower()

            # Simple heuristic: if one pattern says "always add X"
            # and another says "never include X", flag it
            new_words = set(new_desc.split())
            ex_words  = set(ex_desc.split())
            overlap   = new_words & ex_words

            if len(overlap) > 4:
                # High word overlap — likely same topic
                new_positive = any(w in new_desc for w in ["always", "include", "add", "use"])
                ex_positive  = any(w in ex_desc  for w in ["always", "include", "add", "use"])
                new_negative = any(w in new_desc for w in ["never", "remove", "exclude", "avoid"])
                ex_negative  = any(w in ex_desc  for w in ["never", "remove", "exclude", "avoid"])

                if (new_positive and ex_negative) or (new_negative and ex_positive):
                    conflicts.append({
                        "new_pattern":      new_p.get("description"),
                        "conflicting_with": ex.pattern_description,
                        "pattern_id":       ex.pattern_id,
                        "resolution":       "New pattern takes precedence — review manually if needed",
                    })

    return conflicts


def _is_duplicate_edit(draft_id: str) -> bool:
    """Check if this draft has already been edited."""
    with get_session() as session:
        count = session.query(Edit).filter_by(draft_id=draft_id).count()
    return count > 0


def _is_trivial_edit(diff_summary: dict) -> bool:
    """Detect trivial edits — punctuation or whitespace only."""
    all_changes = diff_summary["added_lines"] + diff_summary["removed_lines"]
    meaningful  = [
        line for line in all_changes
        if len(re.sub(r'[^\w]', '', line)) > 3
    ]
    return len(meaningful) == 0


# ─────────────────────────────────────────────
# Pattern extraction via LLM
# ─────────────────────────────────────────────

def extract_patterns_with_claude(
    original_text: str,
    edited_text:   str,
    diff_summary:  dict,
    draft_type:    str,
) -> list[dict]:
    client = OpenAI(
        api_key  = config.GROK_API_KEY,
        base_url = config.GROK_BASE_URL,
    )

    system = """You are an AI assistant that analyses edits made by legal professionals to AI-generated drafts.
Extract REUSABLE patterns — rules that should apply to ALL future drafts of the same type.

Return a JSON array. Each item must have:
- "description": one sentence rule
- "before_snippet": short excerpt of original (max 200 chars)
- "after_snippet": short excerpt of improved version (max 200 chars)
- "keywords": list of 2-5 topic keywords

Return ONLY valid JSON. No markdown fences. No explanation."""

    user = f"""Draft type: {draft_type}

ORIGINAL:
{original_text[:1500]}

EDITED:
{edited_text[:1500]}

DIFF:
Lines added: {diff_summary['lines_added']}
Lines removed: {diff_summary['lines_removed']}
Sample additions: {diff_summary['added_lines'][:5]}
Sample removals: {diff_summary['removed_lines'][:5]}

Extract 1-4 reusable patterns."""

    response = client.chat.completions.create(
        model      = config.GROK_MODEL,
        max_tokens = 1024,
        messages   = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()

    try:
        patterns = json.loads(raw)
        if isinstance(patterns, dict):
            patterns = [patterns]
        return patterns
    except json.JSONDecodeError:
        return [{
            "description":   "Apply operator editing style to future drafts",
            "before_snippet": diff_summary["removed_lines"][0] if diff_summary["removed_lines"] else "",
            "after_snippet":  diff_summary["added_lines"][0]   if diff_summary["added_lines"]   else "",
            "keywords":       ["general", draft_type],
        }]


# ─────────────────────────────────────────────
# Main edit submission
# ─────────────────────────────────────────────

def submit_edit(draft_id: str, edited_text: str) -> dict:
    """
    Full Layer 4 pipeline with edge case handling:
    - Duplicate edit detection
    - Trivial edit detection
    - Conflict detection between patterns
    """
    draft = get_draft(draft_id)
    if not draft:
        raise ValueError(f"Draft {draft_id} not found.")

    original_text = draft["draft_text"]
    draft_type    = draft["draft_type"]

    # Edge case 1: no actual changes
    if original_text.strip() == edited_text.strip():
        return {
            "edit_id":            None,
            "draft_id":           draft_id,
            "status":             "skipped",
            "reason":             "No changes detected between original and edited draft.",
            "patterns_extracted": 0,
            "patterns":           [],
            "conflicts":          [],
        }

    # Edge case 2: trivial edit (whitespace/punctuation only)
    diff_summary = compute_diff_summary(original_text, edited_text)
    if _is_trivial_edit(diff_summary):
        return {
            "edit_id":            None,
            "draft_id":           draft_id,
            "status":             "skipped",
            "reason":             "Edit contains only whitespace or punctuation changes — no pattern extracted.",
            "diff_summary":       diff_summary,
            "patterns_extracted": 0,
            "patterns":           [],
            "conflicts":          [],
        }

    # Edge case 3: duplicate edit warning
    is_duplicate = _is_duplicate_edit(draft_id)

    # Save edit record
    edit_id = str(uuid.uuid4())
    with get_session() as session:
        edit = Edit(
            edit_id       = edit_id,
            draft_id      = draft_id,
            original_text = original_text,
            edited_text   = edited_text,
            diff_summary  = json.dumps(diff_summary),
        )
        session.add(edit)
        session.commit()

    # Extract patterns
    patterns = extract_patterns_with_claude(
        original_text, edited_text, diff_summary, draft_type
    )

    # Conflict detection
    conflicts = _detect_conflicts(patterns, draft_type)

    # Save patterns
    saved_patterns = []
    with get_session() as session:
        for p in patterns:
            pattern = EditPattern(
                edit_id             = edit_id,
                draft_type          = draft_type,
                pattern_description = p.get("description", ""),
                before_snippet      = p.get("before_snippet", ""),
                after_snippet       = p.get("after_snippet", ""),
                keywords            = json.dumps(p.get("keywords", [])),
            )
            session.add(pattern)
            session.commit()
            saved_patterns.append({
                "pattern_id":  pattern.pattern_id,
                **p,
            })

    return {
        "edit_id":            edit_id,
        "draft_id":           draft_id,
        "status":             "success",
        "duplicate_warning":  is_duplicate,
        "diff_summary":       diff_summary,
        "patterns_extracted": len(saved_patterns),
        "patterns":           saved_patterns,
        "conflicts":          conflicts,
    }


# ─────────────────────────────────────────────
# Pattern retrieval
# ─────────────────────────────────────────────

def get_relevant_patterns(
    draft_type: str,
    query:      str,
    limit:      int = 3,
) -> list[dict]:
    with get_session() as session:
        rows = (
            session.query(EditPattern)
            .filter_by(draft_type=draft_type)
            .order_by(EditPattern.created_at.desc())
            .limit(20)
            .all()
        )

    if not rows:
        return []

    query_words = set(query.lower().split())
    scored = []
    for row in rows:
        kw_set  = set(k.lower() for k in json.loads(row.keywords or "[]"))
        overlap = len(query_words & kw_set)
        scored.append((overlap, {
            "pattern_id":          row.pattern_id,
            "draft_type":          row.draft_type,
            "pattern_description": row.pattern_description,
            "before_snippet":      row.before_snippet,
            "after_snippet":       row.after_snippet,
            "keywords":            json.loads(row.keywords or "[]"),
            "created_at":          row.created_at.isoformat() if row.created_at else None,
        }))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:limit]]


def list_patterns(draft_type: Optional[str] = None) -> list[dict]:
    with get_session() as session:
        q = session.query(EditPattern)
        if draft_type:
            q = q.filter_by(draft_type=draft_type)
        rows = q.order_by(EditPattern.created_at.desc()).all()

    return [{
        "pattern_id":          r.pattern_id,
        "edit_id":             r.edit_id,
        "draft_type":          r.draft_type,
        "pattern_description": r.pattern_description,
        "before_snippet":      r.before_snippet,
        "after_snippet":       r.after_snippet,
        "keywords":            json.loads(r.keywords or "[]"),
        "created_at":          r.created_at.isoformat() if r.created_at else None,
    } for r in rows]


# Initialise DB on import
init_db()
