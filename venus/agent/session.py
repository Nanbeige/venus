"""Recorded agent sessions and their text-level trajectory slices."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RecordedTurn:
    """One normalized model turn captured by a protocol adapter."""

    turn_id: str
    request_messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    response_message: dict[str, Any]
    finish_reason: str
    usage: dict[str, Any] = field(default_factory=dict)
    token_evidence: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecordedSession:
    """In-memory session record; persistence is owned by the caller.

    Recorded payloads reference large inline media as ``media://sha256/<hex>``;
    ``media`` maps each digest to its :class:`~venus.agent.media_store.MediaBlob`.
    """

    session_id: str
    turns: list[RecordedTurn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    media: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectorySlice:
    """One independently materializable linear slice of a session tree."""

    branch_id: str
    segment_index: int
    messages: list[dict[str, Any]]
    trainable_message_indices: list[int]
    turn_ids: list[str]
    token_evidence: list[Any]
    tools: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    _chain: Any = field(default=None, repr=False)


@dataclass
class SessionMaterialization:
    """All projections produced while finalizing one adapter session."""

    recorded_session: RecordedSession
    trajectory_slices: list[TrajectorySlice] = field(default_factory=list)
    trainable_samples: list[Any] | None = None


@dataclass
class _TurnTreeNode:
    role: str | None = None
    message: dict[str, Any] | None = None
    turn: RecordedTurn | None = None
    parent: _TurnTreeNode | None = None
    children: list[_TurnTreeNode] = field(default_factory=list)

    def path_from_root(self) -> list[_TurnTreeNode]:
        chain: list[_TurnTreeNode] = []
        cursor: _TurnTreeNode | None = self
        while cursor is not None:
            chain.append(cursor)
            cursor = cursor.parent
        chain.reverse()
        return chain

    def leaves(self) -> list[_TurnTreeNode]:
        result: list[_TurnTreeNode] = []
        stack: list[_TurnTreeNode] = [self]
        while stack:
            node = stack.pop()
            if not node.children:
                result.append(node)
            else:
                stack.extend(reversed(node.children))
        return result


def _latest_nonempty_tools(turns: Sequence[RecordedTurn]) -> list[dict[str, Any]]:
    for turn in reversed(turns):
        if turn.tools:
            return copy.deepcopy(turn.tools)
    return []


def _tools_for_turn_ids(
    turn_ids: Sequence[str],
    turns_by_id: dict[str, RecordedTurn],
    fallback_tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    for turn_id in reversed(turn_ids):
        recorded = turns_by_id.get(turn_id)
        if recorded is not None and recorded.tools:
            return copy.deepcopy(recorded.tools)
    return copy.deepcopy(fallback_tools)


def _mount_prefix(root: _TurnTreeNode, messages: Sequence[dict[str, Any]]) -> _TurnTreeNode:
    node = root
    depth = 0
    while depth < len(messages):
        msg = messages[depth]
        role = msg.get("role")
        match = next((c for c in node.children if c.role == role and c.message == msg), None)
        if match is None:
            break
        node = match
        depth += 1
    for msg in messages[depth:]:
        child = _TurnTreeNode(role=msg.get("role"), message=msg, parent=node)
        node.children.append(child)
        node = child
    return node


def slices_from_branch_chains(
    sid: str,
    chains: Sequence[Sequence[Any]],
    turns: Sequence[RecordedTurn] = (),
) -> list[TrajectorySlice]:
    """Project ``TrajectoryManager`` node chains into :class:`TrajectorySlice` objects."""
    turns_by_id = {turn.turn_id: turn for turn in turns}
    fallback_tools = _latest_nonempty_tools(turns)
    slices: list[TrajectorySlice] = []
    for branch_idx, chain in enumerate(chains):
        messages: list[dict[str, Any]] = []
        trainable_indices: list[int] = []
        turn_ids: list[str] = []
        token_evidence: list[Any] = []
        for node in chain:
            if node.message is None:
                continue
            idx = len(messages)
            messages.append(node.message)
            if node.turn is not None:
                trainable_indices.append(idx)
                turn_ids.append(str(node.metadata.get("turn_id") or node.turn_index or idx))
                token_evidence.append(node.turn)
        if not messages:
            continue
        slices.append(
            TrajectorySlice(
                branch_id=f"{sid}:branch-{branch_idx}",
                segment_index=0,
                messages=messages,
                trainable_message_indices=trainable_indices,
                turn_ids=turn_ids,
                token_evidence=token_evidence,
                tools=_tools_for_turn_ids(turn_ids, turns_by_id, fallback_tools),
                _chain=list(chain),
            )
        )
    return slices


def slices_from_recorded_turns(sid: str, turns: Sequence[RecordedTurn]) -> list[TrajectorySlice]:
    """Synthesize :class:`TrajectorySlice` projections directly from recorded turns.

    Used when a tokenizer-free :class:`~venus.agent.backend.ModelBackend` records turns
    without ``TurnRecord`` token evidence so ``TrajectoryManager`` holds no tree for ``sid``.
    Reconstructs linear and branched/reset histories via message-prefix mounting.
    """
    if not turns:
        return []
    root = _TurnTreeNode()
    for turn in turns:
        parent = _mount_prefix(root, turn.request_messages)
        response = (
            turn.response_message if isinstance(turn.response_message, dict) else {"role": "assistant", "content": ""}
        )
        leaf = _TurnTreeNode(role=response.get("role") or "assistant", message=response, turn=turn, parent=parent)
        parent.children.append(leaf)

    turns_by_id = {turn.turn_id: turn for turn in turns}
    fallback_tools = _latest_nonempty_tools(turns)
    slices: list[TrajectorySlice] = []
    for branch_idx, leaf in enumerate(root.leaves()):
        if leaf is root:
            continue
        messages: list[dict[str, Any]] = []
        trainable_indices: list[int] = []
        turn_ids: list[str] = []
        token_evidence: list[Any] = []
        for node in leaf.path_from_root():
            if node.message is None:
                continue
            idx = len(messages)
            messages.append(copy.deepcopy(node.message))
            if node.turn is not None:
                trainable_indices.append(idx)
                turn_ids.append(node.turn.turn_id)
                token_evidence.append(node.turn.token_evidence)
        slices.append(
            TrajectorySlice(
                branch_id=f"{sid}:branch-{branch_idx}",
                segment_index=0,
                messages=messages,
                trainable_message_indices=trainable_indices,
                turn_ids=turn_ids,
                token_evidence=token_evidence,
                tools=_tools_for_turn_ids(turn_ids, turns_by_id, fallback_tools),
            )
        )
    return slices


__all__ = [
    "RecordedSession",
    "RecordedTurn",
    "SessionMaterialization",
    "TrajectorySlice",
    "slices_from_branch_chains",
    "slices_from_recorded_turns",
]
