"""Marking a tool executor's failure so the agent sends it with is_error: true."""


class ToolFailure(str):
    """A tool result that reports a failure.

    It is a plain string to everything that reads it, so callers that show or join
    results are unchanged. ArchitectAgent sends it with is_error: true.
    """


def tool_error(message: str) -> ToolFailure:
    """Return `message` marked as a failed tool result."""
    return ToolFailure(message)
