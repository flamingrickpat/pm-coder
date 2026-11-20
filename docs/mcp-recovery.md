# Agent MCP recovery

Coding-agent sessions keep MCP connections open across model turns.
A failed connection can leave a transport exception in a background client task.
The session must replace that connection before it continues.
This page describes `pm_coder`, not the separate `pm_decision` client.

Parent: [distribution overview](index.md).
Related: [MCP request timeouts](mcp-timeouts.md).

## Recovery boundary

[`pm_coder.AgentConnection`][] owns the entered agent context.
[`pm_coder.open_session`][] and [`pm_coder.open_bash_machine_session`][] bind this owner to their transcript store.
The connection reference exists only at runtime; it is not part of saved messages.

[`pm_coder.run_turn`][] retains completed tool results when transport fails.
Unanswered calls receive an interrupted receipt with their original call IDs.
The receipt says that the tool outcome is unknown.
Read-only operations can be retried; writes require reconciliation against actual state.
The recovery code does not replay tools or start the whole task again.

The connection owner closes the failed agent context and enters it again.
The model continues with the same transcript.
Temporary connection failures retry with a visible delay until recovery or cancellation.
Programming errors and permanent provider failures still propagate.

```mermaid
flowchart TB
    Call[Model or MCP operation] -->|transport error| History[Keep completed results and interrupted call IDs]
    History --> Close[Close failed client context]
    Close --> Open[Open client context again]
    Open -->|transport unavailable: delayed retry| Open
    Open --> Resume[Continue the same transcript]
    Resume --> Call
    Close -. diagnostic .-> Receipt[agent-connection.jsonl]
    Open -. diagnostic .-> Receipt
```

## Completed answers and cleanup

A turn writes its answer before the session exits.
A transport-only exception from client cleanup is retained as a diagnostic.
It does not replace the completed answer or cause another model turn.
Other cleanup failures remain errors.
An interrupted or invalid model answer never becomes a successful result through this rule.

`agent-connection.jsonl` records connection, retry, cleanup-error, and close events.
It stores error types and timestamps, without headers or credentials.
Normal message and turn files retain the model and tool evidence.
Cancellation still propagates while a connection is unavailable.
